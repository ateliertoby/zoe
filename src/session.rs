use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

/// Strings longer than this many bytes are externalized from `.jsonl` into `.blobs`.
pub const BLOB_INLINE_THRESHOLD: usize = 512;
/// Hard cap on a single blob payload (head+tail truncated beyond this).
pub const BLOB_MAX_BYTES: usize = 256 * 1024;
/// `/clear` rolls over into a fresh chained session file once `.jsonl` reaches this size.
pub const ROLLOVER_THRESHOLD_BYTES: u64 = 2 * 1024 * 1024;

/// Location of an externalized string inside a `<session_id>.blobs` sidecar file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlobRef {
    pub offset: u64,
    pub len: u64,
    /// Optional owning session ID when a block originated from a parent session across rollover.
    /// When `None`, resolves to the current session's `<session_id>.blobs`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
    },
    Thinking {
        /// Empty when externalized and cold; see `text_blob`.
        #[serde(default)]
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text_blob: Option<BlobRef>,
        /// Character count of the full text (kept so cold blocks can still be sized).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text_chars: Option<usize>,
    },
    /// Opaque encrypted reasoning item returned by Codex Responses API; must be echoed back
    /// ahead of the assistant output/function_call items it produced.
    ReasoningItem {
        encrypted_content: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        summary: Vec<serde_json::Value>,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
        /// Provider-opaque call metadata (e.g. Gemini thought_signature on OpenAI-compat route).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        extra_content: Option<serde_json::Value>,
    },
    ToolResult {
        tool_use_id: String,
        name: String,
        /// Empty when externalized and cold; see `content_blob`.
        #[serde(default)]
        content: String,
        #[serde(default)]
        is_error: bool,
        /// Linked APFS snapshot step recorded after this tool ran (if any).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        snapshot_step: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content_blob: Option<BlobRef>,
    },
    Image {
        media_type: String,
        base64_data: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source_path: Option<String>,
    },
    /// Tool call executed internally by an ACP subprocess (stored structurally for TUI
    /// resume, history, and brief snapshots; omitted from direct-API tool_use arrays).
    AcpTool {
        id: String,
        name: String,
        summary: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        input: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        output: String,
        #[serde(default)]
        is_error: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        input_blob: Option<BlobRef>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_blob: Option<BlobRef>,
    },
}

impl ContentBlock {
    /// Every externalizable `(string, blob ref)` pair of this block.
    fn blob_fields_mut(&mut self) -> Vec<(&mut String, &mut Option<BlobRef>)> {
        match self {
            ContentBlock::Thinking {
                text, text_blob, ..
            } => vec![(text, text_blob)],
            ContentBlock::ToolResult {
                content,
                content_blob,
                ..
            } => vec![(content, content_blob)],
            ContentBlock::AcpTool {
                input,
                output,
                input_blob,
                output_blob,
                ..
            } => vec![(input, input_blob), (output, output_blob)],
            _ => Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentBlock>,
}

impl Message {
    pub fn user_text(text: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::Text { text: text.into() }],
        }
    }

    pub fn text_summary(&self) -> String {
        self.content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Header of the user message that carries the seamless `/clear` handoff (`.zoe/brief.md`,
/// a pointer to `.zoe/history.md`, and the verbatim recent conversation tail).
pub const CLEAR_BRIEF_HEADER: &str =
    "[Project brief (.zoe/brief.md) + recent conversation — seamless context reset]";

/// Header of the user message that carries a `/compact` summary.
pub const COMPACT_SUMMARY_HEADER: &str = "[Compacted conversation summary]";

/// Kind of context boundary appended by `/clear` or `/compact`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryKind {
    Clear,
    Compact,
}

/// One item of the continuous, human-visible session timeline (messages, context boundaries,
/// and operator notices).
#[derive(Debug, Clone, PartialEq)]
pub enum TimelineEntry {
    /// `ts_unix_ms` is the on-disk append time (`None` for in-memory-only messages).
    Message {
        message: Message,
        ts_unix_ms: Option<u64>,
        /// Conversation tree node (`None` for in-memory-only messages).
        node_id: Option<u64>,
        /// 1-based `(index, total)` among sibling branches, for a prompt at a fork point.
        branch: Option<(usize, usize)>,
    },
    Boundary {
        kind: BoundaryKind,
        summary: Option<String>,
    },
    /// UI-only line (operator shell result); never shown to the model.
    Notice {
        text: String,
        is_error: bool,
    },
}

impl From<Message> for TimelineEntry {
    /// A message with no recorded timestamp (in-memory only).
    fn from(message: Message) -> Self {
        Self::Message {
            message,
            ts_unix_ms: None,
            node_id: None,
            branch: None,
        }
    }
}

/// One message in the append-only conversation tree.
#[derive(Debug, Clone)]
struct MessageNode {
    id: u64,
    /// `0` is the virtual root; always smaller than `id`, so the tree cannot contain cycles.
    parent_id: u64,
    /// Externalized strings stay cold here; only the active-path view holds hot copies.
    message: Message,
    ts_unix_ms: Option<u64>,
    snapshot_step: Option<usize>,
    snapshot_store: Option<u64>,
}

impl MessageNode {
    /// An operator prompt, i.e. the start of a turn (not a tool-result message).
    fn is_prompt(&self) -> bool {
        let m = &self.message;
        m.role == Role::User
            && m.content.iter().any(|b| matches!(b, ContentBlock::Text { text } if !text.is_empty()))
            && !m.content.iter().any(|b| matches!(b, ContentBlock::ToolResult { .. }))
    }
}

/// Every message ever logged in a session; only `head_id` moves on rewind and branch switch.
#[derive(Debug, Default)]
struct MessageTree {
    /// Sorted by `id`.
    nodes: Vec<MessageNode>,
    head_id: u64,
    /// Most recently active child of each node, so stepping forward retraces it.
    preferred_child: HashMap<u64, u64>,
}

impl MessageTree {
    fn get(&self, id: u64) -> Option<&MessageNode> {
        self.nodes.binary_search_by_key(&id, |n| n.id).ok().map(|i| &self.nodes[i])
    }

    fn next_id(&self) -> u64 {
        self.nodes.last().map_or(1, |n| n.id + 1)
    }

    fn is_prompt(&self, id: u64) -> bool {
        self.get(id).is_some_and(MessageNode::is_prompt)
    }

    fn set_head(&mut self, id: u64) {
        let mut cur = id;
        while let Some(parent) = self.get(cur).map(|n| n.parent_id) {
            self.preferred_child.insert(parent, cur);
            cur = parent;
        }
        self.head_id = id;
    }

    /// Append a node and move the head to it.
    fn push(&mut self, node: MessageNode) {
        self.preferred_child.insert(node.parent_id, node.id);
        let contiguous = node.parent_id == self.head_id;
        let id = node.id;
        self.nodes.push(node);
        if contiguous {
            self.head_id = id;
        } else {
            self.set_head(id);
        }
    }

    /// Replay a logged message. Entries without an `id` (legacy) extend the current head; an
    /// `id` that does not increase (two processes appending to one log) is renumbered.
    fn replay(
        &mut self,
        message: Message,
        ts_unix_ms: u64,
        id: Option<u64>,
        parent_id: Option<u64>,
        snapshot_step: Option<usize>,
        snapshot_store: Option<u64>,
    ) {
        let parent_id = match id {
            None => self.head_id,
            Some(_) => parent_id
                .filter(|&p| p != 0)
                .map_or(0, |p| if self.get(p).is_some() { p } else { self.head_id }),
        };
        let next = self.next_id();
        self.push(MessageNode {
            // `u32::MAX` bounds corrupt IDs so `next_id` can never overflow.
            id: id.filter(|&i| i >= next && i <= u64::from(u32::MAX)).unwrap_or(next),
            parent_id,
            message,
            ts_unix_ms: Some(ts_unix_ms),
            snapshot_step,
            snapshot_store,
        });
    }

    /// Replay a legacy `Rewind` marker.
    fn replay_rewind(&mut self, keep_messages: usize) {
        let path = self.path_to(self.head_id);
        if keep_messages < path.len() {
            self.set_head(keep_messages.checked_sub(1).map_or(0, |i| path[i]));
        }
    }

    fn replay_checkout(&mut self, head_id: u64) {
        if head_id == 0 || self.get(head_id).is_some() {
            self.set_head(head_id);
        }
    }

    /// Node IDs from the first message through `id` (empty for the root).
    fn path_to(&self, id: u64) -> Vec<u64> {
        let mut path = Vec::new();
        let mut cur = id;
        while let Some(n) = self.get(cur) {
            path.push(cur);
            cur = n.parent_id;
        }
        path.reverse();
        path
    }

    /// Node IDs after `id` along the most recently active branch.
    fn forward_from(&self, id: u64) -> Vec<u64> {
        std::iter::successors(self.preferred_child.get(&id), |c| self.preferred_child.get(c))
            .copied()
            .collect()
    }

    fn full_path(&self, id: u64) -> Vec<u64> {
        let mut path = self.path_to(id);
        path.extend(self.forward_from(id));
        path
    }

    /// Sibling prompts (ascending) under every parent.
    fn prompt_children(&self) -> HashMap<u64, Vec<u64>> {
        let mut out: HashMap<u64, Vec<u64>> = HashMap::new();
        for n in self.nodes.iter().filter(|n| n.is_prompt()) {
            out.entry(n.parent_id).or_default().push(n.id);
        }
        out
    }
}

/// One operator prompt and its output, as navigated by the inline rewind mode.
#[derive(Debug, Clone, PartialEq)]
pub struct RewindTurn {
    pub user_node_id: u64,
    /// Head to check out to undo this prompt.
    pub parent_node_id: u64,
    /// Last message of this turn: head to check out to land right after it.
    pub turn_end_node_id: u64,
    pub prompt_text: String,
    pub pre_snapshot_step: Option<usize>,
    pub post_snapshot_step: Option<usize>,
    /// Not part of the active conversation (rewound past, or on a previewed sibling branch).
    pub is_ahead: bool,
    /// 1-based position among the sibling prompts at `parent_node_id`.
    pub branch_index: usize,
    pub branch_count: usize,
}

/// Ordered turns of one root-to-tip branch.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RewindChain {
    pub turns: Vec<RewindTurn>,
}

/// One row of the `git log --graph`-style branch tree.
#[derive(Debug, Clone, PartialEq)]
pub struct TreePromptRow {
    pub graph_prefix: String,
    pub user_node_id: u64,
    pub parent_node_id: u64,
    pub turn_end_node_id: u64,
    pub prompt_snippet: String,
    pub pre_snapshot_step: Option<usize>,
    pub post_snapshot_step: Option<usize>,
    /// On the active path.
    pub is_active: bool,
    /// The turn the conversation currently ends with.
    pub is_head: bool,
}

/// A boundary or notice anchored in the tree.
#[derive(Debug, Clone)]
struct Marker {
    /// Node it was recorded after (`0` = before any message).
    after_node: u64,
    /// Next node ID at that time: older children of `after_node` are branches that were
    /// already written, so the marker must not retroactively appear on them.
    next_id: u64,
    kind: MarkerKind,
}

#[derive(Debug, Clone)]
enum MarkerKind {
    Boundary { kind: BoundaryKind, summary: Option<String> },
    Notice { text: String, is_error: bool },
}

/// Boundaries and notices visible along the branch `path`, in display order.
fn markers_on_path(markers: &[Marker], path: &[u64]) -> (Vec<Boundary>, Vec<Notice>) {
    let position: HashMap<u64, usize> =
        path.iter().enumerate().map(|(i, &id)| (id, i + 1)).collect();
    let mut visible: Vec<(usize, &MarkerKind)> = markers
        .iter()
        .filter_map(|m| {
            let at = match m.after_node {
                0 => 0,
                id => *position.get(&id)?,
            };
            path.get(at).is_none_or(|&next| next >= m.next_id).then_some((at, &m.kind))
        })
        .collect();
    visible.sort_by_key(|&(at, _)| at);
    let (mut boundaries, mut notices) = (Vec::new(), Vec::new());
    for (at, kind) in visible {
        match kind.clone() {
            MarkerKind::Boundary { kind, summary } => {
                boundaries.push(Boundary { at, kind, summary })
            }
            MarkerKind::Notice { text, is_error } => notices.push(Notice {
                at,
                after_boundaries: boundaries.len(),
                text,
                is_error,
            }),
        }
    }
    (boundaries, notices)
}

/// Make blob refs self-describing so they still resolve after a rollover.
fn stamp_blobs(message: &mut Message, session_id: &str) {
    for b in &mut message.content {
        for (_, blob) in b.blob_fields_mut() {
            if let Some(r) = blob
                && r.session_id.is_none()
            {
                r.session_id = Some(session_id.to_string());
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Boundary {
    /// Number of messages that precede this boundary in the active timeline.
    at: usize,
    kind: BoundaryKind,
    summary: Option<String>,
}

/// UI-only notice, kept out of `messages` so it can never reach the model.
#[derive(Debug, Clone, PartialEq)]
struct Notice {
    /// Number of messages that precede this notice in the active timeline.
    at: usize,
    /// Number of boundaries that precede it, ordering it among boundaries with the same `at`.
    after_boundaries: usize,
    text: String,
    is_error: bool,
}

/// Last active track/model/effort recorded in a session so `--resume` restores the same
/// backend without requiring the operator to re-run `/model` or `/effort`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionModelState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
}

/// Remote ACP session holding this conversation, so `/reload` and `--resume` can reattach
/// to it with `session/resume` instead of replaying a truncated text handoff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionAcpState {
    pub session_id: String,
    /// Agent command line the session belongs to (`AcpClient::agent_key`).
    pub agent_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workdir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    /// Opaque fingerprint of the `agy` account that owns the session (never the raw scope).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account_fingerprint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SessionEntry {
    Meta {
        id: String,
        workdir: PathBuf,
        model: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        profile: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_effort: Option<String>,
        /// Session this one was rolled over from (`/clear` on an oversized log).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parent_session_id: Option<String>,
        created_unix_ms: u64,
    },
    ModelChange {
        ts_unix_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        profile: Option<String>,
        model: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_effort: Option<String>,
    },
    Message {
        ts_unix_ms: u64,
        message: Message,
        /// 1-based tree node ID (legacy entries have none and extend the current head).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<u64>,
        /// `None` or `0` = child of the virtual root.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parent_id: Option<u64>,
        /// Disk snapshot before the turn (prompt) or after it (final assistant reply).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        snapshot_step: Option<usize>,
        /// Snapshot store `snapshot_step` belongs to: `/cd` carries a session into another one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        snapshot_store: Option<u64>,
    },
    Rewind {
        ts_unix_ms: u64,
        keep_messages: usize,
        snapshot_step: usize,
    },
    /// Move the conversation head to any node of the message tree.
    Checkout {
        ts_unix_ms: u64,
        head_id: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        snapshot_step: Option<usize>,
    },
    /// Context boundary: the model only sees messages after the latest boundary
    /// (prefixed by `summary` for compaction). The full timeline is kept on disk.
    /// The field is `boundary` because `kind` is already the serde tag.
    ContextBoundary {
        ts_unix_ms: u64,
        boundary: BoundaryKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
    },
    /// Remote ACP session state after a turn; no `session_id` invalidates any prior one.
    AcpSession {
        ts_unix_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        agent_key: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        workdir: Option<PathBuf>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        context_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cached_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        account_fingerprint: Option<String>,
    },
    /// UI-only operator shell result, replayed into the timeline but never into model context.
    Notice {
        ts_unix_ms: u64,
        text: String,
        is_error: bool,
    },
}

#[derive(Debug, Clone)]
pub struct SessionSummary {
    pub id: String,
    pub path: PathBuf,
    pub model: String,
    pub message_count: usize,
    pub created_unix_ms: u64,
    pub updated_unix_ms: u64,
    pub first_prompt: String,
    /// Rolled over from a parent session (selected by `--resume latest` even with 0 messages).
    pub has_parent: bool,
}

/// Append-only JSONL conversation log. History is never rewritten; rewinds and
/// branch switches append a marker that moves the head of the message tree.
pub struct Session {
    id: String,
    path: PathBuf,
    tree: MessageTree,
    /// Every boundary and notice on any branch, in log order.
    markers: Vec<Marker>,
    /// Identity of the live snapshot store (see `set_snapshot_store`).
    snapshot_store: Option<u64>,
    // Active-path view (`root -> head`), kept in sync with `tree` and `markers`.
    messages: Vec<Message>,
    /// Node ID of each entry in `messages`.
    message_ids: Vec<u64>,
    /// Append time of each entry in `messages`, kept in lockstep with it.
    message_timestamps: Vec<Option<u64>>,
    boundaries: Vec<Boundary>,
    notices: Vec<Notice>,
    last_model: Option<SessionModelState>,
    last_acp_session: Option<SessionAcpState>,
    workdir: PathBuf,
    parent_session_id: Option<String>,
}

impl Session {
    pub fn create(sessions_dir: &Path, workdir: &Path, model: &str) -> Result<Self> {
        Self::create_with_model(sessions_dir, workdir, None, model, None)
    }

    pub fn create_with_model(
        sessions_dir: &Path,
        workdir: &Path,
        profile: Option<String>,
        model: &str,
        reasoning_effort: Option<String>,
    ) -> Result<Self> {
        fs::create_dir_all(sessions_dir)?;
        let now = now_unix_ms();
        let id = format!("s-{now}-{}", std::process::id());
        let path = sessions_dir.join(format!("{id}.jsonl"));
        let last_model = Some(SessionModelState {
            profile: profile.clone(),
            model: model.to_string(),
            reasoning_effort: reasoning_effort.clone(),
        });
        let session = Self {
            id: id.clone(),
            path,
            tree: MessageTree::default(),
            markers: Vec::new(),
            snapshot_store: None,
            messages: Vec::new(),
            message_ids: Vec::new(),
            message_timestamps: Vec::new(),
            boundaries: Vec::new(),
            notices: Vec::new(),
            last_model,
            last_acp_session: None,
            workdir: workdir.to_path_buf(),
            parent_session_id: None,
        };
        session.append_entry(&SessionEntry::Meta {
            id,
            workdir: workdir.to_path_buf(),
            model: model.to_string(),
            profile,
            reasoning_effort,
            parent_session_id: None,
            created_unix_ms: now,
        })?;
        Ok(session)
    }

    /// In-memory session that never writes a `.jsonl` file (used for one-shot `zoe ask`
    /// invocations so throwaway CLI prompts never hijack `--resume latest`).
    pub fn create_ephemeral(model: &str) -> Self {
        let now = now_unix_ms();
        Self {
            id: format!("ephemeral-{now}-{}", std::process::id()),
            path: PathBuf::new(),
            tree: MessageTree::default(),
            markers: Vec::new(),
            snapshot_store: None,
            messages: Vec::new(),
            message_ids: Vec::new(),
            message_timestamps: Vec::new(),
            boundaries: Vec::new(),
            notices: Vec::new(),
            last_model: Some(SessionModelState {
                profile: None,
                model: model.to_string(),
                reasoning_effort: None,
            }),
            last_acp_session: None,
            workdir: PathBuf::new(),
            parent_session_id: None,
        }
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = fs::File::open(&path)
            .with_context(|| format!("open session {}", path.display()))?;
        let reader = BufReader::new(file);
        let mut id = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let mut tree = MessageTree::default();
        let mut markers: Vec<Marker> = Vec::new();
        let mut last_model = None;
        let mut last_acp_session = None;
        let mut workdir = PathBuf::new();
        let mut parent_session_id = None;

        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let entry: SessionEntry = serde_json::from_str(&line)
                .with_context(|| format!("parse session line in {}", path.display()))?;
            match entry {
                SessionEntry::Meta {
                    id: meta_id,
                    workdir: meta_workdir,
                    model,
                    profile,
                    reasoning_effort,
                    parent_session_id: parent,
                    ..
                } => {
                    if is_safe_session_id(&meta_id) {
                        id = meta_id;
                    }
                    workdir = meta_workdir;
                    parent_session_id = parent;
                    if !model.is_empty() || profile.is_some() {
                        last_model = Some(SessionModelState {
                            profile,
                            model,
                            reasoning_effort,
                        });
                    }
                }
                SessionEntry::ModelChange {
                    profile,
                    model,
                    reasoning_effort,
                    ..
                } => {
                    last_model = Some(SessionModelState {
                        profile,
                        model,
                        reasoning_effort,
                    });
                }
                SessionEntry::Message {
                    ts_unix_ms,
                    message,
                    id,
                    parent_id,
                    snapshot_step,
                    snapshot_store,
                } => tree.replay(message, ts_unix_ms, id, parent_id, snapshot_step, snapshot_store),
                // The remote session still holds the rewound turns.
                SessionEntry::Rewind { keep_messages, .. } => {
                    tree.replay_rewind(keep_messages);
                    last_acp_session = None;
                }
                SessionEntry::Checkout { head_id, .. } => {
                    tree.replay_checkout(head_id);
                    last_acp_session = None;
                }
                SessionEntry::ContextBoundary {
                    boundary, summary, ..
                } => {
                    markers.push(Marker {
                        after_node: tree.head_id,
                        next_id: tree.next_id(),
                        kind: MarkerKind::Boundary { kind: boundary, summary },
                    });
                    last_acp_session = None;
                }
                SessionEntry::AcpSession {
                    session_id,
                    agent_key,
                    workdir,
                    context_tokens,
                    cached_tokens,
                    account_fingerprint,
                    ..
                } => {
                    last_acp_session = session_id.zip(agent_key).map(|(session_id, agent_key)| {
                        SessionAcpState {
                            session_id,
                            agent_key,
                            workdir,
                            context_tokens,
                            cached_tokens,
                            account_fingerprint,
                        }
                    });
                }
                SessionEntry::Notice { text, is_error, .. } => markers.push(Marker {
                    after_node: tree.head_id,
                    next_id: tree.next_id(),
                    kind: MarkerKind::Notice { text, is_error },
                }),
            }
        }

        // Externalized strings stay cold.
        for n in &mut tree.nodes {
            stamp_blobs(&mut n.message, &id);
        }

        let mut session = Self {
            id,
            path,
            tree,
            markers,
            snapshot_store: None,
            messages: Vec::new(),
            message_ids: Vec::new(),
            message_timestamps: Vec::new(),
            boundaries: Vec::new(),
            notices: Vec::new(),
            last_model,
            last_acp_session,
            workdir,
            parent_session_id,
        };
        session.rebuild_view();
        Ok(session)
    }

    /// Rebuild the active-path view from the tree.
    fn rebuild_view(&mut self) {
        self.message_ids = self.tree.path_to(self.tree.head_id);
        let (messages, timestamps) = self.path_messages(&self.message_ids);
        self.messages = messages;
        self.message_timestamps = timestamps;
        (self.boundaries, self.notices) = markers_on_path(&self.markers, &self.message_ids);
    }

    fn path_messages(&self, path: &[u64]) -> (Vec<Message>, Vec<Option<u64>>) {
        path.iter()
            .filter_map(|&id| self.tree.get(id))
            .map(|n| (n.message.clone(), n.ts_unix_ms))
            .unzip()
    }

    fn add_marker(&mut self, kind: MarkerKind) {
        self.markers.push(Marker {
            after_node: self.tree.head_id,
            next_id: self.tree.next_id(),
            kind,
        });
    }

    pub fn last_model(&self) -> Option<&SessionModelState> {
        self.last_model.as_ref()
    }

    pub fn record_model_change(
        &mut self,
        profile: Option<String>,
        model: String,
        reasoning_effort: Option<String>,
    ) -> Result<()> {
        let state = SessionModelState {
            profile: profile.clone(),
            model: model.clone(),
            reasoning_effort: reasoning_effort.clone(),
        };
        self.append_entry(&SessionEntry::ModelChange {
            ts_unix_ms: now_unix_ms(),
            profile,
            model,
            reasoning_effort,
        })?;
        self.last_model = Some(state);
        Ok(())
    }

    /// Remote ACP session to resume, unless a later rewind / boundary invalidated it.
    pub fn last_acp_session(&self) -> Option<&SessionAcpState> {
        self.last_acp_session.as_ref()
    }

    /// Persist the remote ACP session (`None` invalidates it). Unchanged state is not re-logged.
    pub fn record_acp_session(&mut self, state: Option<SessionAcpState>) -> Result<()> {
        if self.last_acp_session == state {
            return Ok(());
        }
        let s = state.as_ref();
        self.append_entry(&SessionEntry::AcpSession {
            ts_unix_ms: now_unix_ms(),
            session_id: s.map(|s| s.session_id.clone()),
            agent_key: s.map(|s| s.agent_key.clone()),
            workdir: s.and_then(|s| s.workdir.clone()),
            context_tokens: s.and_then(|s| s.context_tokens),
            cached_tokens: s.and_then(|s| s.cached_tokens),
            account_fingerprint: s.and_then(|s| s.account_fingerprint.clone()),
        })?;
        self.last_acp_session = state;
        Ok(())
    }

    /// Persist a UI-only notice at the current end of the timeline. It never enters the model
    /// context, so (unlike a boundary) any resumable remote ACP session stays valid.
    pub fn record_notice(&mut self, text: String, is_error: bool) -> Result<()> {
        self.append_entry(&SessionEntry::Notice {
            ts_unix_ms: now_unix_ms(),
            text: text.clone(),
            is_error,
        })?;
        self.add_marker(MarkerKind::Notice { text: text.clone(), is_error });
        self.notices.push(Notice {
            at: self.messages.len(),
            after_boundaries: self.boundaries.len(),
            text,
            is_error,
        });
        Ok(())
    }

    pub fn open_latest(sessions_dir: &Path) -> Result<Option<Self>> {
        let list = Self::list(sessions_dir)?;
        if list.is_empty() {
            return Ok(None);
        }
        // Prefer the most-recently-updated session that actually has messages so an accidental
        // open-and-quit never hijacks `--resume latest`.
        let chosen = list
            .iter()
            .find(|s| s.message_count > 0 || s.has_parent)
            .unwrap_or(&list[0]);
        Ok(Some(Self::open(&chosen.path)?))
    }

    pub fn list(sessions_dir: &Path) -> Result<Vec<SessionSummary>> {
        if !sessions_dir.exists() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for entry in fs::read_dir(sessions_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("jsonl") {
                continue;
            }
            let Ok(file) = fs::File::open(&path) else {
                continue;
            };
            let mtime_ms = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as u64);
            let mut id = path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let mut model = String::new();
            let mut created_unix_ms = 0u64;
            let mut has_parent = false;
            let mut tree = MessageTree::default();
            for line in BufReader::new(file).lines().map_while(Result::ok) {
                if let Ok(ev) = serde_json::from_str::<SessionEntry>(&line) {
                    match ev {
                        SessionEntry::Meta {
                            id: mid,
                            model: m,
                            created_unix_ms: ts,
                            parent_session_id,
                            ..
                        } => {
                            id = mid;
                            has_parent = parent_session_id.is_some();
                            model = m;
                            created_unix_ms = ts;
                        }
                        SessionEntry::ModelChange { model: m, .. } => model = m,
                        SessionEntry::Message { ts_unix_ms, message, id, parent_id, .. } => {
                            tree.replay(message, ts_unix_ms, id, parent_id, None, None)
                        }
                        SessionEntry::Rewind { keep_messages, .. } => {
                            tree.replay_rewind(keep_messages)
                        }
                        SessionEntry::Checkout { head_id, .. } => tree.replay_checkout(head_id),
                        SessionEntry::ContextBoundary { .. }
                        | SessionEntry::AcpSession { .. }
                        | SessionEntry::Notice { .. } => {}
                    }
                }
            }
            let path_ids = tree.path_to(tree.head_id);
            let first_prompt = path_ids
                .iter()
                .filter_map(|&id| tree.get(id).map(|n| &n.message))
                .find(|m| m.role == Role::User)
                .map(|m| m.text_summary().chars().take(60).collect())
                .unwrap_or_default();
            out.push(SessionSummary {
                id,
                path,
                model,
                message_count: path_ids.len(),
                created_unix_ms,
                updated_unix_ms: mtime_ms.unwrap_or(created_unix_ms),
                first_prompt,
                has_parent,
            });
        }
        out.sort_by(|a, b| {
            (b.updated_unix_ms, b.created_unix_ms, b.has_parent, &b.id).cmp(&(
                a.updated_unix_ms,
                a.created_unix_ms,
                a.has_parent,
                &a.id,
            ))
        });
        Ok(out)
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Directory holding this session's `.jsonl` / `.blobs` (`None` for ephemeral sessions).
    pub fn sessions_dir(&self) -> Option<&Path> {
        if self.path.as_os_str().is_empty() {
            None
        } else {
            self.path.parent()
        }
    }

    pub fn parent_session_id(&self) -> Option<&str> {
        self.parent_session_id.as_deref()
    }

    /// Read an externalized string from this (or, via `bref.session_id`, a parent) session.
    pub fn resolve_blob(&self, bref: &BlobRef) -> Result<String> {
        let dir = self
            .sessions_dir()
            .context("ephemeral session has no blob storage")?;
        read_blob(dir, &self.id, bref)
    }

    /// Open the session this one was rolled over from, if it still exists.
    pub fn open_parent(&self) -> Result<Option<Session>> {
        let (Some(parent), Some(dir)) = (self.parent_session_id.as_deref(), self.sessions_dir())
        else {
            return Ok(None);
        };
        Self::open_in_dir(dir, parent)
    }

    /// Every operator prompt ever sent, oldest first, for shell-style prompt history: up to
    /// four rolled-over ancestors, then this session; every branch of each conversation tree
    /// (including rewound ones), consecutive duplicates collapsed, newest 200 kept.
    pub fn all_user_prompts(&self) -> Vec<String> {
        const MAX_ANCESTORS: usize = 4;
        const MAX_PROMPTS: usize = 200;
        let mut ancestors = Vec::new();
        let mut next = self.open_parent().ok().flatten();
        while let Some(parent) = next {
            if ancestors.len() >= MAX_ANCESTORS {
                break;
            }
            next = parent.open_parent().ok().flatten();
            ancestors.push(parent);
        }
        let mut out: Vec<String> = Vec::new();
        let sessions = ancestors.iter().rev().chain(std::iter::once(self));
        for s in sessions {
            // `tree.nodes` is sorted by `id`, i.e. in send order across all branches.
            for n in s.tree.nodes.iter().filter(|n| n.is_prompt()) {
                let summary = n.message.text_summary();
                let text = summary.trim();
                if text.is_empty()
                    || text.starts_with(CLEAR_BRIEF_HEADER)
                    || text.starts_with(COMPACT_SUMMARY_HEADER)
                {
                    continue;
                }
                if out.last().map(String::as_str) != Some(text) {
                    out.push(text.to_string());
                }
            }
        }
        if out.len() > MAX_PROMPTS {
            out.drain(..out.len() - MAX_PROMPTS);
        }
        out
    }

    /// Open `<id>.jsonl` inside `sessions_dir` after validating the ID and refusing symlinks.
    /// `Ok(None)` if the session file does not exist.
    pub fn open_in_dir(sessions_dir: &Path, id: &str) -> Result<Option<Session>> {
        if !is_safe_session_id(id) {
            bail!("invalid session id {id:?}");
        }
        if has_symlink_in_session_dir(sessions_dir) {
            bail!("refusing session open: {} is a symlink", sessions_dir.display());
        }
        let path = sessions_dir.join(format!("{id}.jsonl"));
        if is_symlink(&path) || !path.exists() {
            return Ok(None);
        }
        Session::open(path).map(Some)
    }

    /// Restore cold externalized strings the model needs to see (tool results and thinking,
    /// including unsigned `reasoning_content` for OpenAI-compatible providers).
    fn hydrate(&self, message: &mut Message) {
        for block in &mut message.content {
            match block {
                ContentBlock::ToolResult {
                    content,
                    content_blob: Some(r),
                    ..
                } if content.is_empty() => {
                    *content = self
                        .resolve_blob(r)
                        .unwrap_or_else(|e| format!("[blob unavailable: {e:#}]"));
                }
                ContentBlock::Thinking {
                    text,
                    signature,
                    text_blob: Some(r),
                    ..
                } if text.is_empty() => match self.resolve_blob(r) {
                    Ok(s) => *text = s,
                    Err(e) => {
                        *text = format!("[blob unavailable: {e:#}]");
                        *signature = None;
                    }
                },
                _ => {}
            }
        }
    }

    /// Full active timeline (messages interleaved with context boundaries and notices) for UI hydration.
    pub fn timeline(&self) -> Vec<TimelineEntry> {
        self.render_timeline(
            &self.message_ids,
            &self.messages,
            &self.message_timestamps,
            &self.boundaries,
            &self.notices,
        )
    }

    /// Timeline as it would look on the branch through `head_id`, continued forward along its
    /// most recently active turns. Mutates neither the session nor the disk.
    pub fn timeline_preview_at(&self, head_id: u64) -> Vec<TimelineEntry> {
        let path = self.tree.full_path(head_id);
        let (messages, timestamps) = self.path_messages(&path);
        let (boundaries, notices) = markers_on_path(&self.markers, &path);
        self.render_timeline(&path, &messages, &timestamps, &boundaries, &notices)
    }

    fn render_timeline(
        &self,
        ids: &[u64],
        messages: &[Message],
        timestamps: &[Option<u64>],
        boundaries: &[Boundary],
        notices: &[Notice],
    ) -> Vec<TimelineEntry> {
        let siblings = self.tree.prompt_children();
        let mut out = Vec::with_capacity(messages.len() + boundaries.len() + notices.len());
        let mut boundaries = boundaries.iter().peekable();
        let mut notices = notices.iter().peekable();
        let mut boundaries_seen = 0;
        // Emit every boundary and notice preceding message `i`, in the order recorded.
        let mut push_markers = |i: usize, out: &mut Vec<TimelineEntry>| {
            loop {
                if let Some(n) =
                    notices.next_if(|n| n.at <= i && n.after_boundaries <= boundaries_seen)
                {
                    out.push(TimelineEntry::Notice {
                        text: n.text.clone(),
                        is_error: n.is_error,
                    });
                } else if let Some(b) = boundaries.next_if(|b| b.at <= i) {
                    boundaries_seen += 1;
                    out.push(TimelineEntry::Boundary {
                        kind: b.kind,
                        summary: b.summary.clone(),
                    });
                } else {
                    break;
                }
            }
        };
        for (i, m) in messages.iter().enumerate() {
            push_markers(i, &mut out);
            let node_id = ids.get(i).copied();
            out.push(TimelineEntry::Message {
                message: m.clone(),
                ts_unix_ms: timestamps.get(i).copied().flatten(),
                node_id,
                branch: node_id
                    .and_then(|id| self.branch_position(id, &siblings))
                    .filter(|&(_, total)| total > 1),
            });
        }
        push_markers(usize::MAX, &mut out);
        out
    }

    /// 1-based `(index, total)` of prompt `id` among its siblings.
    fn branch_position(
        &self,
        id: u64,
        siblings: &HashMap<u64, Vec<u64>>,
    ) -> Option<(usize, usize)> {
        let sibs = siblings.get(&self.tree.get(id)?.parent_id)?;
        let idx = sibs.iter().position(|&s| s == id)?;
        Some((idx + 1, sibs.len()))
    }

    /// Current head of the conversation (`0` = before any message).
    pub fn head_id(&self) -> u64 {
        self.tree.head_id
    }

    /// Whether `head_id` is a valid checkout target (`0` = root before any message).
    pub fn has_node(&self, head_id: u64) -> bool {
        head_id == 0 || self.tree.get(head_id).is_some()
    }

    /// Sibling-branch position of prompt `id` (`None` unless it sits at a fork).
    pub fn prompt_branch(&self, id: u64) -> Option<(usize, usize)> {
        self.branch_position(id, &self.tree.prompt_children())
            .filter(|&(_, total)| total > 1)
    }

    /// Prompts that can be stepped forward into after the head.
    pub fn ahead_turns(&self) -> usize {
        let ahead = self.tree.forward_from(self.tree.head_id);
        ahead.into_iter().filter(|&id| self.tree.is_prompt(id)).count()
    }

    /// Bind recorded snapshot steps to the live snapshot store. Steps recorded in another store
    /// (the session was moved by `/cd`) are ignored: they number unrelated disk states.
    pub fn set_snapshot_store(&mut self, store: u64) {
        self.snapshot_store = Some(store);
    }

    fn node_step(&self, n: &MessageNode) -> Option<usize> {
        match (n.snapshot_store, self.snapshot_store) {
            (Some(a), Some(b)) if a != b => None,
            _ => n.snapshot_step,
        }
    }

    /// Leaf `(head_id, snapshot_step)` of the branch `delta` (-1 / +1) siblings away from the
    /// prompt `user_node_id`.
    pub fn sibling_branch_target(
        &self,
        user_node_id: u64,
        delta: isize,
    ) -> Option<(u64, Option<usize>)> {
        let turn = self.sibling_turn(user_node_id, delta)?;
        let chain = self.turn_chain_at(turn);
        let leaf = chain.turns.last()?;
        Some((leaf.turn_end_node_id, leaf.post_snapshot_step))
    }

    /// Sibling prompt `delta` positions away from `user_node_id`.
    pub fn sibling_turn(&self, user_node_id: u64, delta: isize) -> Option<u64> {
        let siblings = self.tree.prompt_children();
        let sibs = siblings.get(&self.tree.get(user_node_id)?.parent_id)?;
        let idx = sibs.iter().position(|&s| s == user_node_id)?;
        sibs.get(idx.checked_add_signed(delta)?).copied()
    }

    /// Turns of the active branch, continuing forward past the head.
    pub fn turn_chain_for_rewind(&self) -> RewindChain {
        self.turn_chain_at(self.tree.head_id)
    }

    /// Turns of the branch through `node_id`, continuing forward past it.
    pub fn turn_chain_at(&self, node_id: u64) -> RewindChain {
        let siblings = self.tree.prompt_children();
        let active: HashSet<u64> = self.message_ids.iter().copied().collect();
        let mut turns: Vec<RewindTurn> = Vec::new();
        for id in self.tree.full_path(node_id) {
            let Some(n) = self.tree.get(id) else { continue };
            let step = self.node_step(n);
            if n.is_prompt() {
                let (branch_index, branch_count) =
                    self.branch_position(id, &siblings).unwrap_or((1, 1));
                turns.push(RewindTurn {
                    user_node_id: id,
                    parent_node_id: n.parent_id,
                    turn_end_node_id: id,
                    prompt_text: n.message.text_summary(),
                    pre_snapshot_step: step,
                    post_snapshot_step: step,
                    is_ahead: !active.contains(&id),
                    branch_index,
                    branch_count,
                });
            } else if let Some(t) = turns.last_mut() {
                t.turn_end_node_id = id;
                t.post_snapshot_step = step.or(t.post_snapshot_step);
            }
        }
        RewindChain { turns }
    }

    /// Depth-first tree of every prompt on every branch. Only forks indent.
    pub fn tree_overview(&self) -> Vec<TreePromptRow> {
        // Prompt whose turn each node belongs to (parents always precede children).
        let mut owner: HashMap<u64, u64> = HashMap::new();
        let mut children: HashMap<u64, Vec<u64>> = HashMap::new();
        for n in &self.tree.nodes {
            let parent_owner = owner.get(&n.parent_id).copied().unwrap_or(0);
            if n.is_prompt() {
                children.entry(parent_owner).or_default().push(n.id);
                owner.insert(n.id, n.id);
            } else {
                owner.insert(n.id, parent_owner);
            }
        }
        let active: HashSet<u64> = self.message_ids.iter().copied().collect();
        let head_owner = owner.get(&self.tree.head_id).copied().unwrap_or(0);

        let mut rows = Vec::new();
        // `(prompt, prefix of its row, prefix of the rows below it)`; a stack, not recursion,
        // because a session is usually one very long chain.
        let mut stack: Vec<(u64, String, String)> = Vec::new();
        let push_children = |stack: &mut Vec<(u64, String, String)>, of: u64, prefix: &str| {
            let kids = children.get(&of).map(Vec::as_slice).unwrap_or_default();
            for (i, &kid) in kids.iter().enumerate().rev() {
                stack.push(match (kids.len(), i + 1 == kids.len()) {
                    (1, _) => (kid, prefix.to_string(), prefix.to_string()),
                    (_, false) => (kid, format!("{prefix}├─ "), format!("{prefix}│  ")),
                    (_, true) => (kid, format!("{prefix}└─ "), format!("{prefix}   ")),
                });
            }
        };
        push_children(&mut stack, 0, "");
        while let Some((id, graph_prefix, below)) = stack.pop() {
            let Some(n) = self.tree.get(id) else { continue };
            let pre = self.node_step(n);
            let (mut end, mut post) = (id, pre);
            for next in self.tree.forward_from(id) {
                let Some(m) = self.tree.get(next).filter(|m| !m.is_prompt()) else { break };
                end = next;
                post = self.node_step(m).or(post);
            }
            let text = n.message.text_summary();
            rows.push(TreePromptRow {
                graph_prefix,
                user_node_id: id,
                parent_node_id: n.parent_id,
                turn_end_node_id: end,
                prompt_snippet: text.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(120).collect(),
                pre_snapshot_step: pre,
                post_snapshot_step: post,
                is_active: active.contains(&id),
                is_head: id == head_owner,
            });
            push_children(&mut stack, id, &below);
        }
        rows
    }

    /// Messages the model should see: everything after the latest context boundary,
    /// prefixed by the compaction summary (`Compact`) or project brief (`Clear` with a brief).
    /// A `Clear` without a brief is a truly empty context.
    pub fn context_messages(&self) -> Vec<Message> {
        let Some(b) = self.boundaries.last() else {
            let mut out = self.messages.clone();
            out.iter_mut().for_each(|m| self.hydrate(m));
            return out;
        };
        let tail = &self.messages[b.at.min(self.messages.len())..];
        let mut out = Vec::with_capacity(tail.len() + 1);
        match (b.kind, b.summary.as_deref()) {
            (BoundaryKind::Compact, summary) => out.push(Message::user_text(format!(
                "{COMPACT_SUMMARY_HEADER}\n{}",
                summary.unwrap_or_default()
            ))),
            (BoundaryKind::Clear, Some(brief)) => out.push(Message::user_text(format!(
                "{CLEAR_BRIEF_HEADER}\n{brief}"
            ))),
            (BoundaryKind::Clear, None) => {}
        }
        out.extend(tail.iter().map(|m| {
            let mut m = m.clone();
            self.hydrate(&mut m);
            m
        }));
        out
    }

    pub fn push_boundary(&mut self, kind: BoundaryKind, summary: Option<String>) -> Result<()> {
        self.append_entry(&SessionEntry::ContextBoundary {
            ts_unix_ms: now_unix_ms(),
            boundary: kind,
            summary: summary.clone(),
        })?;
        self.last_acp_session = None;
        let at = self.messages.len();
        self.add_marker(MarkerKind::Boundary { kind, summary: summary.clone() });
        self.boundaries.push(Boundary { at, kind, summary });
        // Pre-boundary turns are out of the model's view: drop their in-memory copies of
        // externalized strings (still resolvable from `.blobs` on demand).
        for m in &mut self.messages[..at] {
            for b in &mut m.content {
                for (text, blob) in b.blob_fields_mut() {
                    if blob.is_some() {
                        *text = String::new();
                    }
                }
            }
        }
        Ok(())
    }

    /// `/clear` entry point: append a boundary in place, or — once the `.jsonl` has grown to
    /// `threshold_bytes` — continue in a fresh child session chained via `parent_session_id`
    /// so a long-lived session never replays an unbounded log on resume.
    /// Returns the new session ID when a rollover happened.
    pub fn rollover_if_needed(
        &mut self,
        threshold_bytes: u64,
        kind: BoundaryKind,
        summary: Option<String>,
    ) -> Result<Option<String>> {
        let size = if self.path.as_os_str().is_empty() {
            0
        } else {
            fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0)
        };
        let dir = match self.sessions_dir() {
            Some(dir) if size >= threshold_bytes => dir.to_path_buf(),
            _ => {
                self.push_boundary(kind, summary)?;
                return Ok(None);
            }
        };

        let now = now_unix_ms();
        let base = format!("s-{now}-{}", std::process::id());
        let mut new_id = base.clone();
        let mut n = 0u32;
        while dir.join(format!("{new_id}.jsonl")).exists()
            || fs::symlink_metadata(blobs_path_for(&dir, &new_id)).is_ok()
        {
            n += 1;
            new_id = format!("{base}-{n}");
        }
        let new_path = dir.join(format!("{new_id}.jsonl"));
        let model = self.last_model.clone();
        let entries = [
            SessionEntry::Meta {
                id: new_id.clone(),
                workdir: self.workdir.clone(),
                model: model.as_ref().map(|m| m.model.clone()).unwrap_or_default(),
                profile: model.as_ref().and_then(|m| m.profile.clone()),
                reasoning_effort: model.as_ref().and_then(|m| m.reasoning_effort.clone()),
                parent_session_id: Some(self.id.clone()),
                created_unix_ms: now,
            },
            SessionEntry::ContextBoundary {
                ts_unix_ms: now,
                boundary: kind,
                summary: summary.clone(),
            },
        ];
        let mut body = String::new();
        for e in &entries {
            body.push_str(&serde_json::to_string(e)?);
            body.push('\n');
        }
        let tmp_path = dir.join(format!("{new_id}.jsonl.tmp"));
        let _ = fs::remove_file(&tmp_path);
        let write_res = (|| -> Result<()> {
            let mut f = nofollow(OpenOptions::new().write(true).create_new(true))
                .open(&tmp_path)
                .with_context(|| format!("create {}", tmp_path.display()))?;
            f.write_all(body.as_bytes())?;
            f.sync_all()?;
            drop(f);
            fs::rename(&tmp_path, &new_path)
                .with_context(|| format!("rename {} -> {}", tmp_path.display(), new_path.display()))?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }

        let old_id = std::mem::replace(&mut self.id, new_id);
        self.path = new_path;
        self.parent_session_id = Some(old_id);
        self.tree = MessageTree::default();
        self.markers.clear();
        self.add_marker(MarkerKind::Boundary { kind, summary });
        self.rebuild_view();
        self.last_acp_session = None;
        Ok(Some(self.id.clone()))
    }

    /// Append `message`. Long thinking / tool strings are externalized into the `.blobs`
    /// sidecar so `.jsonl` stays small; the in-memory copy stays hot until a boundary.
    pub fn push(&mut self, message: Message) -> Result<()> {
        self.push_with_snapshot(message, None).map(drop)
    }

    /// [`Self::push`], linking the message to a disk snapshot step (before the turn for a
    /// prompt, after it for a final reply). Returns the new node ID.
    pub fn push_with_snapshot(
        &mut self,
        mut message: Message,
        snapshot_step: Option<usize>,
    ) -> Result<u64> {
        let snapshot_store = self.snapshot_store.filter(|_| snapshot_step.is_some());
        let mut node = MessageNode {
            id: self.tree.next_id(),
            parent_id: self.tree.head_id,
            message: Message { role: message.role, content: Vec::new() },
            ts_unix_ms: None,
            snapshot_step,
            snapshot_store,
        };
        let Some(dir) = self.sessions_dir() else {
            node.message = message.clone();
            return Ok(self.push_node(node, message));
        };
        let blobs = is_safe_session_id(&self.id).then(|| blobs_path_for(dir, &self.id));
        let mut disk = message.clone();
        for (mem, dsk) in message.content.iter_mut().zip(disk.content.iter_mut()) {
            // Keep cryptographically signed thinking inline and verbatim so provider
            // signature verification never breaks on resume or truncation.
            if matches!(mem, ContentBlock::Thinking { signature: Some(_), .. }) {
                continue;
            }
            let Some(ref blobs) = blobs else {
                continue;
            };
            let total_chars = match mem {
                ContentBlock::Thinking { text, .. } if text.len() > BLOB_INLINE_THRESHOLD => {
                    Some(text.chars().count())
                }
                _ => None,
            };
            let mut externalized = false;
            for ((mem_text, mem_blob), (disk_text, disk_blob)) in
                mem.blob_fields_mut().into_iter().zip(dsk.blob_fields_mut())
            {
                if mem_text.len() <= BLOB_INLINE_THRESHOLD {
                    continue;
                }
                // On failure the string simply stays inline: never lose data.
                let Ok(bref) = append_blob(&blobs, mem_text) else {
                    continue;
                };
                *mem_blob = Some(BlobRef {
                    session_id: Some(self.id.clone()),
                    ..bref.clone()
                });
                *disk_blob = Some(bref);
                disk_text.clear();
                externalized = true;
            }
            if externalized && let Some(n) = total_chars {
                for b in [&mut *mem, &mut *dsk] {
                    if let ContentBlock::Thinking { text_chars, .. } = b {
                        *text_chars = Some(n);
                    }
                }
            }
        }
        let ts_unix_ms = now_unix_ms();
        self.append_entry(&SessionEntry::Message {
            ts_unix_ms,
            message: disk.clone(),
            id: Some(node.id),
            parent_id: (node.parent_id != 0).then_some(node.parent_id),
            snapshot_step,
            snapshot_store,
        })?;
        stamp_blobs(&mut disk, &self.id);
        node.message = disk;
        node.ts_unix_ms = Some(ts_unix_ms);
        Ok(self.push_node(node, message))
    }

    /// Extend the active path by `node`, whose fully loaded message is `hot`.
    fn push_node(&mut self, node: MessageNode, hot: Message) -> u64 {
        let id = node.id;
        self.messages.push(hot);
        self.message_ids.push(id);
        self.message_timestamps.push(node.ts_unix_ms);
        self.tree.push(node);
        id
    }

    /// Move the conversation to any node of the tree (`0` = before the first message). Nothing
    /// is deleted: every other branch stays reachable.
    pub fn checkout(&mut self, head_id: u64, snapshot_step: Option<usize>) -> Result<()> {
        if head_id != 0 && self.tree.get(head_id).is_none() {
            bail!("unknown conversation node {head_id}");
        }
        self.append_entry(&SessionEntry::Checkout {
            ts_unix_ms: now_unix_ms(),
            head_id,
            snapshot_step,
        })?;
        self.tree.set_head(head_id);
        self.rebuild_view();
        // The remote session still holds the turns left behind.
        self.last_acp_session = None;
        Ok(())
    }

    /// Keep only the first `keep_messages` messages of the active path.
    pub fn rewind(&mut self, keep_messages: usize, snapshot_step: usize) -> Result<()> {
        let keep = keep_messages.min(self.message_ids.len());
        let head = keep.checked_sub(1).map_or(0, |i| self.message_ids[i]);
        self.checkout(head, Some(snapshot_step))
    }

    fn append_entry(&self, entry: &SessionEntry) -> Result<()> {
        if self.path.as_os_str().is_empty() {
            return Ok(());
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        let line = serde_json::to_string(entry)?;
        writeln!(f, "{line}")?;
        Ok(())
    }
}

/// A session ID that can be safely joined onto `sessions_dir` (no traversal / separators).
pub fn is_safe_session_id(id: &str) -> bool {
    !id.is_empty()
        && !id.contains(['/', '\\', '\0'])
        && !id.contains("..")
}

pub fn blobs_path_for(sessions_dir: &Path, session_id: &str) -> PathBuf {
    sessions_dir.join(format!("{session_id}.blobs"))
}

/// `true` if `p` exists and is a symlink. `.zoe/` sits in the agent-writable workdir, so the
/// unconfined main process must never follow a link there.
fn is_symlink(p: &Path) -> bool {
    fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink())
}

fn has_symlink_in_session_dir(sessions_dir: &Path) -> bool {
    is_symlink(sessions_dir) || sessions_dir.parent().is_some_and(is_symlink)
}

fn nofollow(opts: &mut OpenOptions) -> &mut OpenOptions {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    opts
}

/// Head+tail truncate `text` to at most `BLOB_MAX_BYTES` bytes on UTF-8 boundaries.
fn cap_blob_text(text: &str) -> std::borrow::Cow<'_, str> {
    if text.len() <= BLOB_MAX_BYTES {
        return text.into();
    }
    // Reserve room for the marker so the result never exceeds the cap.
    let half = (BLOB_MAX_BYTES - 64) / 2;
    let mut head = half;
    while !text.is_char_boundary(head) {
        head -= 1;
    }
    let mut tail = text.len() - half;
    while !text.is_char_boundary(tail) {
        tail += 1;
    }
    format!(
        "{}\n… [truncated {} bytes] …\n{}",
        &text[..head],
        tail - head,
        &text[tail..]
    )
    .into()
}

/// Append `text` (capped at `BLOB_MAX_BYTES`) to the blob sidecar and return its location.
pub fn append_blob(blobs_path: &Path, text: &str) -> Result<BlobRef> {
    let parent = blobs_path.parent().unwrap_or(Path::new("."));
    if has_symlink_in_session_dir(parent) {
        bail!("refusing blob write: {} is a symlink", parent.display());
    }
    if is_symlink(blobs_path) {
        bail!("refusing blob write: {} is a symlink", blobs_path.display());
    }
    let capped = cap_blob_text(text);
    let bytes = capped.as_bytes();
    let mut f = nofollow(OpenOptions::new().create(true).write(true).append(false))
        .open(blobs_path)
        .with_context(|| format!("open {}", blobs_path.display()))?;
    if !f.metadata()?.is_file() {
        bail!("refusing blob write: {} is not a regular file", blobs_path.display());
    }
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        // Serialize EOF offset allocation + write across concurrent processes resuming the
        // same session; released automatically when `f` closes.
        if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } != 0 {
            return Err(std::io::Error::last_os_error())
                .with_context(|| format!("lock {}", blobs_path.display()));
        }
    }
    let offset = f.seek(SeekFrom::End(0))?;
    f.write_all(bytes)?;
    f.flush()?;
    Ok(BlobRef {
        offset,
        len: bytes.len() as u64,
        session_id: None,
    })
}

/// Read an externalized string; `bref.session_id` (if any) selects a parent session's sidecar.
pub fn read_blob(sessions_dir: &Path, default_session_id: &str, bref: &BlobRef) -> Result<String> {
    let sid = bref.session_id.as_deref().unwrap_or(default_session_id);
    if !is_safe_session_id(sid) {
        bail!("invalid blob session id {sid:?}");
    }
    if has_symlink_in_session_dir(sessions_dir) {
        bail!("refusing blob read: {} is a symlink", sessions_dir.display());
    }
    let path = blobs_path_for(sessions_dir, sid);
    let meta = fs::symlink_metadata(&path).with_context(|| format!("stat {}", path.display()))?;
    if !meta.file_type().is_file() {
        bail!("refusing blob read: {} is not a regular file", path.display());
    }
    if bref.len > BLOB_MAX_BYTES as u64 + 1024 {
        bail!("blob ref too large ({} bytes): corrupt session?", bref.len);
    }
    let mut f = nofollow(OpenOptions::new().read(true))
        .open(&path)
        .with_context(|| format!("open {}", path.display()))?;
    if !f.metadata()?.is_file() {
        bail!("refusing blob read: {} is not a regular file", path.display());
    }
    f.seek(SeekFrom::Start(bref.offset))?;
    let mut buf = vec![0u8; bref.len as usize];
    f.read_exact(&mut buf)
        .with_context(|| format!("read blob @{}+{} from {}", bref.offset, bref.len, path.display()))?;
    String::from_utf8(buf).context("blob is not valid UTF-8")
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn append_only_session_replays_and_rewinds_without_mutating_history() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("sessions");
        let mut s = Session::create(&dir, tmp.path(), "deepseek-reasoner").unwrap();
        s.push(Message::user_text("hi")).unwrap();
        s.push(Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::Thinking {
                    text: "let me think".into(),
                    signature: None,
                    text_blob: None,
                    text_chars: None,
                },
                ContentBlock::Text {
                    text: "hello!".into(),
                },
            ],
        })
        .unwrap();
        s.push(Message::user_text("oops")).unwrap();
        s.rewind(2, 0).unwrap();

        let reopened = Session::open(s.path()).unwrap();
        assert_eq!(reopened.messages().len(), 2);
        // Raw JSONL keeps all 5 entries (Meta + 3 Messages + Rewind)
        let lines = fs::read_to_string(s.path()).unwrap().lines().count();
        assert_eq!(lines, 5);
    }

    fn assistant(text: &str) -> Message {
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::Text { text: text.into() }],
        }
    }

    #[test]
    fn clear_boundary_empties_context_persists_and_rewinds() {
        let tmp = TempDir::new().unwrap();
        let mut s = Session::create(&tmp.path().join("sessions"), tmp.path(), "m").unwrap();
        s.push(Message::user_text("a")).unwrap();
        s.push(assistant("b")).unwrap();
        s.push_boundary(BoundaryKind::Clear, None).unwrap();

        assert!(s.context_messages().is_empty());
        assert_eq!(s.messages().len(), 2);
        let tl = s.timeline();
        assert_eq!(tl.len(), 3);
        assert_eq!(
            tl[2],
            TimelineEntry::Boundary { kind: BoundaryKind::Clear, summary: None }
        );

        s.push(Message::user_text("c")).unwrap();
        assert_eq!(s.context_messages(), vec![Message::user_text("c")]);

        let mut reopened = Session::open(s.path()).unwrap();
        assert_eq!(reopened.timeline(), s.timeline());
        assert_eq!(reopened.context_messages(), vec![Message::user_text("c")]);

        // Rewinding to the prompt after the boundary keeps the boundary.
        reopened.rewind(2, 0).unwrap();
        assert!(reopened.context_messages().is_empty());
        // Rewinding before the boundary restores the earlier context, also after reload.
        reopened.rewind(1, 0).unwrap();
        assert_eq!(reopened.context_messages(), vec![Message::user_text("a")]);
        let again = Session::open(s.path()).unwrap();
        assert_eq!(again.context_messages(), vec![Message::user_text("a")]);
        assert_eq!(again.timeline().len(), 1);
    }

    #[test]
    fn clear_with_brief_prepends_brief_and_blank_clear_stays_empty() {
        let tmp = TempDir::new().unwrap();
        let mut s = Session::create(&tmp.path().join("sessions"), tmp.path(), "m").unwrap();
        s.push(Message::user_text("a")).unwrap();
        s.push(assistant("b")).unwrap();
        s.push_boundary(BoundaryKind::Clear, Some("## Current Goal & Why\nship".into()))
            .unwrap();

        let brief_msg =
            Message::user_text(format!("{CLEAR_BRIEF_HEADER}\n## Current Goal & Why\nship"));
        assert_eq!(s.context_messages(), vec![brief_msg.clone()]);
        s.push(Message::user_text("c")).unwrap();
        let expected = vec![brief_msg, Message::user_text("c")];
        assert_eq!(s.context_messages(), expected);

        let reopened = Session::open(s.path()).unwrap();
        assert_eq!(reopened.context_messages(), expected);
        assert_eq!(reopened.timeline(), s.timeline());
        assert_eq!(
            reopened.timeline()[2],
            TimelineEntry::Boundary {
                kind: BoundaryKind::Clear,
                summary: Some("## Current Goal & Why\nship".into())
            }
        );

        // A later blank clear drops the brief entirely: 0-token context.
        s.push_boundary(BoundaryKind::Clear, None).unwrap();
        assert!(s.context_messages().is_empty());
        assert!(Session::open(s.path()).unwrap().context_messages().is_empty());

        // Legacy JSONL boundary lines (no summary field) still parse as blank clears.
        let legacy = tmp.path().join("legacy.jsonl");
        fs::write(
            &legacy,
            "{\"kind\":\"message\",\"ts_unix_ms\":1,\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"x\"}]}}\n\
             {\"kind\":\"context_boundary\",\"ts_unix_ms\":2,\"boundary\":\"clear\"}\n",
        )
        .unwrap();
        let old = Session::open(&legacy).unwrap();
        assert!(old.context_messages().is_empty());
        assert_eq!(old.messages().len(), 1);
    }

    #[test]
    fn compact_boundary_prepends_summary_and_persists() {
        let tmp = TempDir::new().unwrap();
        let mut s = Session::create(&tmp.path().join("sessions"), tmp.path(), "m").unwrap();
        s.push(Message::user_text("a")).unwrap();
        s.push(assistant("b")).unwrap();
        s.push_boundary(BoundaryKind::Clear, None).unwrap();
        s.push(Message::user_text("c")).unwrap();
        s.push_boundary(BoundaryKind::Compact, Some("goal: X".into())).unwrap();
        s.push(Message::user_text("d")).unwrap();
        s.push(assistant("e")).unwrap();

        let expected = vec![
            Message::user_text("[Compacted conversation summary]\ngoal: X"),
            Message::user_text("d"),
            assistant("e"),
        ];
        assert_eq!(s.context_messages(), expected);
        assert_eq!(s.timeline().len(), 7);

        let reopened = Session::open(s.path()).unwrap();
        assert_eq!(reopened.context_messages(), expected);
        assert_eq!(reopened.timeline(), s.timeline());
        assert_eq!(reopened.messages().len(), 5);
        // Listing still counts only messages.
        let list = Session::list(&tmp.path().join("sessions")).unwrap();
        assert_eq!(list[0].message_count, 5);
    }

    #[test]
    fn open_latest_prefers_most_recently_updated_non_empty_session() {
        let tmp = TempDir::new().unwrap();
        let sdir = tmp.path().join("sessions");

        let mut older_created = Session::create(&sdir, tmp.path(), "m").unwrap();
        older_created.push(Message::user_text("main turn 1")).unwrap();
        let older_id = older_created.id().to_string();

        std::thread::sleep(std::time::Duration::from_millis(20));
        let mut newer_created = Session::create(&sdir, tmp.path(), "m").unwrap();
        newer_created.push(Message::user_text("side test")).unwrap();

        // Continuing the older-created session updates its mtime so it becomes `latest`.
        std::thread::sleep(std::time::Duration::from_millis(20));
        older_created.push(Message::user_text("main turn 2")).unwrap();

        // An even newer but empty (0-message) session must not hijack `--resume latest`.
        std::thread::sleep(std::time::Duration::from_millis(20));
        let _empty = Session::create(&sdir, tmp.path(), "m").unwrap();

        let latest = Session::open_latest(&sdir).unwrap().unwrap();
        assert_eq!(latest.id(), older_id);
    }

    #[test]
    fn ephemeral_session_operates_in_memory_without_disk_writes() {
        let mut s = Session::create_ephemeral("m");
        assert!(s.path().as_os_str().is_empty());
        s.push(Message::user_text("hi")).unwrap();
        s.push(assistant("hello")).unwrap();
        s.push_boundary(BoundaryKind::Clear, Some("brief".into())).unwrap();
        assert_eq!(s.messages().len(), 2);
        assert_eq!(s.context_messages().len(), 1);
    }

    #[test]
    fn model_state_persists_across_switches_and_reopen() {
        let tmp = TempDir::new().unwrap();
        let sdir = tmp.path().join("sessions");
        let mut s = Session::create_with_model(
            &sdir,
            tmp.path(),
            Some("gemini".into()),
            "gemini-4-neon",
            Some("medium".into()),
        )
        .unwrap();
        assert_eq!(
            s.last_model(),
            Some(&SessionModelState {
                profile: Some("gemini".into()),
                model: "gemini-4-neon".into(),
                reasoning_effort: Some("medium".into()),
            })
        );

        s.record_model_change(
            Some("agy/claude-opus-5-5".into()),
            "claude-opus-5-5".into(),
            Some("high".into()),
        )
        .unwrap();

        let reopened = Session::open(s.path()).unwrap();
        assert_eq!(
            reopened.last_model(),
            Some(&SessionModelState {
                profile: Some("agy/claude-opus-5-5".into()),
                model: "claude-opus-5-5".into(),
                reasoning_effort: Some("high".into()),
            })
        );

        let list = Session::list(&sdir).unwrap();
        assert_eq!(list[0].model, "claude-opus-5-5");
    }

    fn acp_state(id: &str) -> SessionAcpState {
        SessionAcpState {
            session_id: id.into(),
            agent_key: r#"["agy",["acp"]]"#.into(),
            workdir: Some(PathBuf::from("/w")),
            context_tokens: Some(42_000),
            cached_tokens: Some(40_000),
            account_fingerprint: None,
        }
    }

    #[test]
    fn acp_session_persists_and_latest_record_wins() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("sessions");
        let mut s = Session::create(&dir, tmp.path(), "m").unwrap();
        assert_eq!(s.last_acp_session(), None);
        s.push(Message::user_text("hi")).unwrap();
        s.record_acp_session(Some(acp_state("r1"))).unwrap();
        // Absent optional fields round-trip as `None`.
        let bare = SessionAcpState {
            workdir: None,
            context_tokens: None,
            cached_tokens: None,
            account_fingerprint: None,
            ..acp_state("r2")
        };
        s.record_acp_session(Some(bare.clone())).unwrap();
        assert_eq!(Session::open(s.path()).unwrap().last_acp_session(), Some(&bare));
        s.record_acp_session(Some(acp_state("r3"))).unwrap();

        let reopened = Session::open(s.path()).unwrap();
        assert_eq!(reopened.last_acp_session(), Some(&acp_state("r3")));
        assert_eq!(s.last_acp_session(), reopened.last_acp_session());
        assert_eq!(reopened.messages().len(), 1, "ACP entries are not messages");
        assert_eq!(Session::list(&dir).unwrap()[0].message_count, 1);

        // Unchanged state does not grow the log.
        let len = fs::metadata(s.path()).unwrap().len();
        s.record_acp_session(Some(acp_state("r3"))).unwrap();
        assert_eq!(fs::metadata(s.path()).unwrap().len(), len);

        // An id without its agent is unusable and must not be resumed.
        s.append_entry(&SessionEntry::AcpSession {
            ts_unix_ms: 1,
            session_id: Some("r4".into()),
            agent_key: None,
            workdir: None,
            context_tokens: None,
            cached_tokens: None,
            account_fingerprint: None,
        })
        .unwrap();
        assert_eq!(Session::open(s.path()).unwrap().last_acp_session(), None);
    }

    #[test]
    fn acp_session_account_fingerprint_persists_and_legacy_is_none() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("sessions");
        let mut s = Session::create(&dir, tmp.path(), "m").unwrap();
        s.push(Message::user_text("hi")).unwrap();
        let tagged = SessionAcpState { account_fingerprint: Some("a1b2c3".into()), ..acp_state("r1") };
        s.record_acp_session(Some(tagged.clone())).unwrap();
        assert_eq!(Session::open(s.path()).unwrap().last_acp_session(), Some(&tagged));

        // A pre-fingerprint log line (no `account_fingerprint` key) still resumes, as `None`.
        let mut f = fs::OpenOptions::new().append(true).open(s.path()).unwrap();
        use std::io::Write as _;
        writeln!(
            f,
            r#"{{"kind":"acp_session","ts_unix_ms":5,"session_id":"legacy","agent_key":"[\"agy\",[\"acp\"]]"}}"#
        )
        .unwrap();
        drop(f);
        let reopened = Session::open(s.path()).unwrap();
        let st = reopened.last_acp_session().expect("legacy entry resumes");
        assert_eq!(st.session_id, "legacy");
        assert_eq!(st.account_fingerprint, None);
    }

    #[test]
    fn notices_persist_in_order_outside_context_and_rewind() {
        let tmp = TempDir::new().unwrap();
        let sdir = tmp.path().join("sessions");
        let mut s = Session::create(&sdir, tmp.path(), "m").unwrap();
        let shape = |s: &Session| -> Vec<String> {
            s.timeline()
                .iter()
                .map(|e| match e {
                    TimelineEntry::Message { message, .. } => message.text_summary(),
                    TimelineEntry::Boundary { .. } => "|".into(),
                    TimelineEntry::Notice { text, is_error } => {
                        format!("{text}{}", if *is_error { "!" } else { "" })
                    }
                })
                .collect()
        };
        s.record_notice("n0".into(), false).unwrap();
        s.push(Message::user_text("a")).unwrap();
        s.push(assistant("b")).unwrap();
        // Notices and boundaries sharing one message index keep their relative order.
        s.record_notice("n1".into(), true).unwrap();
        s.push_boundary(BoundaryKind::Clear, None).unwrap();
        s.record_notice("n2".into(), false).unwrap();
        s.record_notice("n3".into(), false).unwrap();
        s.push_boundary(BoundaryKind::Compact, Some("sum".into())).unwrap();
        s.push(Message::user_text("c")).unwrap();
        s.record_acp_session(Some(acp_state("r1"))).unwrap();
        let context = s.context_messages();
        s.record_notice("n4".into(), false).unwrap();

        let mut reopened = Session::open(s.path()).unwrap();
        for s in [&s, &reopened] {
            assert_eq!(shape(s), ["n0", "a", "b", "n1!", "|", "n2", "n3", "|", "c", "n4"]);
            assert_eq!(s.context_messages(), context);
            assert_eq!(s.messages().len(), 3);
            assert_eq!(s.last_acp_session(), Some(&acp_state("r1")));
        }
        assert_eq!(Session::list(&sdir).unwrap()[0].message_count, 3);

        // Like boundaries, notices exactly at the rewind point stay and later ones go.
        reopened.rewind(2, 0).unwrap();
        reopened.record_notice("n5".into(), false).unwrap();
        let kept = ["n0", "a", "b", "n1!", "|", "n2", "n3", "|", "n5"];
        assert_eq!(shape(&reopened), kept);
        assert_eq!(shape(&Session::open(s.path()).unwrap()), kept);
        reopened.rewind(1, 0).unwrap();
        assert_eq!(shape(&reopened), ["n0", "a"]);
        assert_eq!(shape(&Session::open(s.path()).unwrap()), ["n0", "a"]);

        // Rollover leaves notices behind in the parent.
        reopened.rollover_if_needed(0, BoundaryKind::Clear, None).unwrap().unwrap();
        assert_eq!(shape(&reopened), ["|"]);
        assert_eq!(shape(&reopened.open_parent().unwrap().unwrap()), ["n0", "a"]);
    }

    #[test]
    fn acp_session_is_invalidated_by_rewind_boundaries_rollover_and_none() {
        let cases: [(&str, fn(&mut Session)); 5] = [
            ("rewind", |s| s.rewind(1, 0).unwrap()),
            ("clear", |s| s.push_boundary(BoundaryKind::Clear, None).unwrap()),
            ("compact", |s| s.push_boundary(BoundaryKind::Compact, Some("sum".into())).unwrap()),
            ("rollover", |s| {
                s.rollover_if_needed(0, BoundaryKind::Clear, None).unwrap().unwrap();
            }),
            ("none", |s| s.record_acp_session(None).unwrap()),
        ];
        for (name, invalidate) in cases {
            let tmp = TempDir::new().unwrap();
            let mut s = Session::create(&tmp.path().join("sessions"), tmp.path(), "m").unwrap();
            s.push(Message::user_text("hi")).unwrap();
            s.record_acp_session(Some(acp_state("r1"))).unwrap();
            invalidate(&mut s);
            assert_eq!(s.last_acp_session(), None, "{name}: in memory");
            assert_eq!(Session::open(s.path()).unwrap().last_acp_session(), None, "{name}: reopened");
            // The same remote state recorded afterwards counts again.
            s.record_acp_session(Some(acp_state("r1"))).unwrap();
            assert_eq!(Session::open(s.path()).unwrap().last_acp_session(), Some(&acp_state("r1")), "{name}");
        }
    }

    #[test]
    fn legacy_meta_without_profile_still_loads_model_state() {
        let tmp = TempDir::new().unwrap();
        let legacy = tmp.path().join("legacy.jsonl");
        std::fs::write(
            &legacy,
            "{\"kind\":\"meta\",\"id\":\"legacy\",\"workdir\":\"/tmp\",\"model\":\"gpt-6.2-sol\",\"created_unix_ms\":1}\n",
        )
        .unwrap();
        let opened = Session::open(&legacy).unwrap();
        assert_eq!(
            opened.last_model(),
            Some(&SessionModelState {
                profile: None,
                model: "gpt-6.2-sol".into(),
                reasoning_effort: None,
            })
        );
    }

    fn big(tag: &str) -> String {
        format!("{tag}:{}", "x".repeat(BLOB_INLINE_THRESHOLD + 100))
    }

    fn thinking(text: &str, signature: Option<&str>) -> ContentBlock {
        ContentBlock::Thinking {
            text: text.into(),
            signature: signature.map(Into::into),
            text_blob: None,
            text_chars: None,
        }
    }

    fn tool_result(id: &str, content: &str) -> ContentBlock {
        ContentBlock::ToolResult {
            tool_use_id: id.into(),
            name: "Bash".into(),
            content: content.into(),
            is_error: false,
            snapshot_step: None,
            content_blob: None,
        }
    }

    fn acp_tool(input: &str, output: &str) -> ContentBlock {
        ContentBlock::AcpTool {
            id: "a1".into(),
            name: "execute".into(),
            summary: "run".into(),
            input: input.into(),
            output: output.into(),
            is_error: false,
            input_blob: None,
            output_blob: None,
        }
    }

    /// Push one assistant turn (unsigned thinking + ACP tool) and one tool-result turn.
    fn push_big_turn(s: &mut Session, tag: &str) {
        s.push(Message {
            role: Role::Assistant,
            content: vec![
                thinking(&big(&format!("{tag}-think")), None),
                acp_tool(&big(&format!("{tag}-in")), &big(&format!("{tag}-out"))),
                thinking("short", None),
            ],
        })
        .unwrap();
        s.push(Message {
            role: Role::User,
            content: vec![tool_result("t1", &big(&format!("{tag}-result"))), tool_result("t2", "ok")],
        })
        .unwrap();
    }

    #[test]
    fn push_externalizes_long_strings_into_blobs_and_keeps_short_inline() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("sessions");
        let mut s = Session::create(&dir, tmp.path(), "m").unwrap();
        push_big_turn(&mut s, "a");

        let jsonl = fs::read_to_string(s.path()).unwrap();
        assert!(!jsonl.contains("xxxxxxxxxx"), "long strings must not be inlined in .jsonl");
        assert!(jsonl.contains("\"text\":\"short\""));
        assert!(jsonl.contains("\"content\":\"ok\""));
        assert!(jsonl.contains("text_blob") && jsonl.contains("content_blob"));
        assert!(jsonl.contains("input_blob") && jsonl.contains("output_blob"));
        assert!(jsonl.len() < 2 * 1024, "jsonl stays small: {}", jsonl.len());
        let blobs = fs::read(blobs_path_for(&dir, s.id())).unwrap();
        assert_eq!(blobs.len(), big("a-think").len() + big("a-in").len() + big("a-out").len() + big("a-result").len());

        // In memory: hot strings retained, blob refs self-describing.
        let m = &s.messages()[0];
        match &m.content[0] {
            ContentBlock::Thinking { text, text_blob: Some(r), text_chars, .. } => {
                assert_eq!(text, &big("a-think"));
                assert_eq!(r.session_id.as_deref(), Some(s.id()));
                assert_eq!(*text_chars, Some(big("a-think").chars().count()));
                assert_eq!(s.resolve_blob(r).unwrap(), big("a-think"));
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(&m.content[2], ContentBlock::Thinking { text_blob: None, text_chars: None, .. }));
        assert!(matches!(
            &s.messages()[1].content[1],
            ContentBlock::ToolResult { content, content_blob: None, .. } if content == "ok"
        ));

        // Signed thinking stays inline verbatim (never truncated or externalized).
        s.push(Message {
            role: Role::Assistant,
            content: vec![thinking(&big("signed-think"), Some("sig-123"))],
        })
        .unwrap();
        let reopened = Session::open(s.path()).unwrap();
        assert!(matches!(
            &reopened.messages().last().unwrap().content[0],
            ContentBlock::Thinking { text, signature: Some(sig), text_blob: None, .. }
            if *text == big("signed-think") && sig == "sig-123"
        ));

        // Ephemeral sessions never touch disk.
        let mut e = Session::create_ephemeral("m");
        push_big_turn(&mut e, "e");
        assert!(matches!(&e.messages()[1].content[0], ContentBlock::ToolResult { content_blob: None, .. }));
    }

    #[test]
    fn reopen_keeps_blobs_cold_and_context_hydrates_active_window() {
        let tmp = TempDir::new().unwrap();
        let mut s = Session::create(&tmp.path().join("sessions"), tmp.path(), "m").unwrap();
        push_big_turn(&mut s, "a");
        let hot_ctx = s.context_messages();

        let r = Session::open(s.path()).unwrap();
        let m = &r.messages()[0];
        let ContentBlock::Thinking { text, text_blob: Some(tb), text_chars, .. } = &m.content[0] else {
            panic!()
        };
        assert!(text.is_empty());
        assert_eq!(tb.session_id.as_deref(), Some(r.id()));
        assert_eq!(*text_chars, Some(big("a-think").chars().count()));
        let ContentBlock::AcpTool { input, output, input_blob: Some(ib), output_blob: Some(ob), .. } =
            &m.content[1]
        else {
            panic!()
        };
        assert!(input.is_empty() && output.is_empty());
        assert_eq!(r.resolve_blob(ib).unwrap(), big("a-in"));
        assert_eq!(r.resolve_blob(ob).unwrap(), big("a-out"));
        let ContentBlock::ToolResult { content, content_blob: Some(cb), .. } = &r.messages()[1].content[0]
        else {
            panic!()
        };
        assert!(content.is_empty());
        assert_eq!(r.resolve_blob(cb).unwrap(), big("a-result"));

        // The model sees exactly what it saw before the reopen for results and signed thinking.
        let ctx = r.context_messages();
        assert!(matches!(&ctx[0].content[0], ContentBlock::Thinking { text, .. } if *text == big("a-think")));
        assert!(matches!(&ctx[1].content[0], ContentBlock::ToolResult { content, .. } if *content == big("a-result")));
        assert_eq!(text_of(&ctx[1].content[0]), text_of(&hot_ctx[1].content[0]));
        // ACP tool I/O is display-only and stays cold.
        assert!(matches!(&ctx[0].content[1], ContentBlock::AcpTool { output, .. } if output.is_empty()));

        // A missing sidecar degrades to a placeholder instead of failing.
        fs::remove_file(blobs_path_for(r.sessions_dir().unwrap(), r.id())).unwrap();
        let ctx = r.context_messages();
        assert!(matches!(&ctx[1].content[0], ContentBlock::ToolResult { content, .. } if content.starts_with("[blob unavailable:")));
    }

    fn text_of(b: &ContentBlock) -> &str {
        match b {
            ContentBlock::ToolResult { content, .. } => content,
            ContentBlock::Thinking { text, .. } => text,
            _ => "",
        }
    }

    #[test]
    fn push_boundary_evicts_pre_boundary_hot_strings() {
        let tmp = TempDir::new().unwrap();
        let mut s = Session::create(&tmp.path().join("sessions"), tmp.path(), "m").unwrap();
        push_big_turn(&mut s, "a");
        s.push_boundary(BoundaryKind::Compact, Some("sum".into())).unwrap();
        push_big_turn(&mut s, "b");

        let ContentBlock::ToolResult { content, content_blob: Some(cb), .. } = &s.messages()[1].content[0]
        else {
            panic!()
        };
        assert!(content.is_empty(), "pre-boundary string evicted");
        assert_eq!(s.resolve_blob(cb).unwrap(), big("a-result"));
        assert!(matches!(&s.messages()[0].content[1], ContentBlock::AcpTool { input, .. } if input.is_empty()));
        // Short inline strings without blobs are never evicted.
        assert!(matches!(&s.messages()[1].content[1], ContentBlock::ToolResult { content, .. } if content == "ok"));
        assert!(matches!(&s.messages()[0].content[2], ContentBlock::Thinking { text, .. } if text == "short"));
        // Post-boundary turns stay hot.
        assert!(matches!(&s.messages()[3].content[0], ContentBlock::ToolResult { content, .. } if *content == big("b-result")));

        // Rewinding behind the boundary rehydrates the restored context from disk.
        s.rewind(1, 0).unwrap();
        let ctx = s.context_messages();
        assert_eq!(ctx.len(), 1);
        assert!(matches!(&ctx[0].content[0], ContentBlock::Thinking { text, .. } if *text == big("a-think")));
    }

    #[test]
    fn legacy_jsonl_without_blob_fields_parses_unchanged() {
        let tmp = TempDir::new().unwrap();
        let legacy = tmp.path().join("legacy.jsonl");
        fs::write(
            &legacy,
            "{\"kind\":\"meta\",\"id\":\"legacy\",\"workdir\":\"/tmp\",\"model\":\"m\",\"created_unix_ms\":1}\n\
             {\"kind\":\"message\",\"ts_unix_ms\":2,\"message\":{\"role\":\"assistant\",\"content\":[\
               {\"type\":\"thinking\",\"text\":\"hm\",\"signature\":\"s\"},\
               {\"type\":\"acp_tool\",\"id\":\"a\",\"name\":\"n\",\"summary\":\"x\",\"output\":\"o\"}]}}\n\
             {\"kind\":\"message\",\"ts_unix_ms\":3,\"message\":{\"role\":\"user\",\"content\":[\
               {\"type\":\"tool_result\",\"tool_use_id\":\"t\",\"name\":\"Bash\",\"content\":\"done\"}]}}\n",
        )
        .unwrap();
        let s = Session::open(&legacy).unwrap();
        assert_eq!(s.parent_session_id(), None);
        assert_eq!(
            s.messages()[0].content,
            vec![
                thinking("hm", Some("s")),
                ContentBlock::AcpTool {
                    id: "a".into(),
                    name: "n".into(),
                    summary: "x".into(),
                    input: String::new(),
                    output: "o".into(),
                    is_error: false,
                    input_blob: None,
                    output_blob: None,
                },
            ]
        );
        assert_eq!(s.messages()[1].content, vec![tool_result("t", "done")]);
        assert_eq!(s.context_messages(), s.messages());
        // Inline blocks still serialize without any of the new fields.
        let json = serde_json::to_string(&s.messages()[1]).unwrap();
        assert!(!json.contains("blob") && !json.contains("text_chars"));
        assert!(!Session::list(tmp.path()).unwrap()[0].has_parent);
    }

    #[test]
    fn blob_cap_truncates_head_and_tail_on_char_boundaries() {
        let tmp = TempDir::new().unwrap();
        let path = blobs_path_for(tmp.path(), "s1");
        let text = format!("HEAD{}TAIL", "é".repeat(BLOB_MAX_BYTES));
        let r = append_blob(&path, &text).unwrap();
        assert!(r.len as usize <= BLOB_MAX_BYTES);
        let back = read_blob(tmp.path(), "s1", &r).unwrap();
        assert!(back.starts_with("HEADé") && back.ends_with("éTAIL"));
        assert!(back.contains("… [truncated "));
        // A second append lands after the first.
        let r2 = append_blob(&path, "second").unwrap();
        assert_eq!(r2.offset, r.len);
        assert_eq!(read_blob(tmp.path(), "s1", &r2).unwrap(), "second");
        // Oversized / out-of-range refs are rejected.
        let huge = BlobRef { offset: 0, len: BLOB_MAX_BYTES as u64 + 2048, session_id: None };
        assert!(read_blob(tmp.path(), "s1", &huge).is_err());
        let past_end = BlobRef { offset: r2.offset + 1, len: 100, session_id: None };
        assert!(read_blob(tmp.path(), "s1", &past_end).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn blob_io_rejects_symlinks_and_path_traversal() {
        use std::os::unix::fs::symlink;
        let tmp = TempDir::new().unwrap();
        let secret = tmp.path().join("secret");
        fs::write(&secret, "TOPSECRET").unwrap();
        let dir = tmp.path().join("sessions");
        fs::create_dir(&dir).unwrap();

        assert!(!is_safe_session_id(""));
        assert!(!is_safe_session_id("../secret"));
        assert!(!is_safe_session_id("a/b"));
        assert!(!is_safe_session_id("a\\b"));
        assert!(!is_safe_session_id("a\0b"));
        assert!(is_safe_session_id("s-1-2"));
        let r = BlobRef { offset: 0, len: 3, session_id: Some("../secret".into()) };
        assert!(read_blob(&dir, "s", &r).is_err());

        // Symlinked blob file: no read, no write through it.
        symlink(&secret, blobs_path_for(&dir, "evil")).unwrap();
        let r = BlobRef { offset: 0, len: 3, session_id: None };
        assert!(read_blob(&dir, "evil", &r).is_err());
        assert!(append_blob(&blobs_path_for(&dir, "evil"), "pwn").is_err());
        assert_eq!(fs::read_to_string(&secret).unwrap(), "TOPSECRET");

        // Symlinked sessions dir.
        let real = tmp.path().join("real");
        fs::create_dir(&real).unwrap();
        let r = append_blob(&blobs_path_for(&real, "ok"), "data").unwrap();
        let link = tmp.path().join("link");
        symlink(&real, &link).unwrap();
        assert!(read_blob(&link, "ok", &r).is_err());
        assert!(append_blob(&blobs_path_for(&link, "ok"), "x").is_err());
        assert_eq!(read_blob(&real, "ok", &r).unwrap(), "data");
    }

    #[test]
    fn rollover_chains_child_session_and_keeps_parent_blobs_readable() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("sessions");
        let mut s = Session::create_with_model(&dir, tmp.path(), Some("p".into()), "m", Some("high".into()))
            .unwrap();
        push_big_turn(&mut s, "a");
        let first_id = s.id().to_string();

        // Below threshold: plain boundary in the same file.
        assert_eq!(s.rollover_if_needed(u64::MAX, BoundaryKind::Clear, None).unwrap(), None);
        assert_eq!(s.id(), first_id);
        assert_eq!(s.messages().len(), 2);
        assert!(s.context_messages().is_empty());
        let carried = s.messages()[1].content[0].clone();

        // At threshold: chained child session.
        let size = fs::metadata(s.path()).unwrap().len();
        let new_id = s
            .rollover_if_needed(size, BoundaryKind::Clear, Some("brief".into()))
            .unwrap()
            .unwrap();
        assert_ne!(new_id, first_id);
        assert_eq!(s.id(), new_id);
        assert_eq!(s.parent_session_id(), Some(first_id.as_str()));
        assert!(s.messages().is_empty());
        assert_eq!(s.context_messages(), vec![Message::user_text(format!("{CLEAR_BRIEF_HEADER}\nbrief"))]);
        assert_eq!(s.last_model().unwrap().reasoning_effort.as_deref(), Some("high"));

        // Immediate second rollover in the same millisecond must not collide.
        let mut twin = Session::open(s.path()).unwrap();
        let twin_id = twin.rollover_if_needed(0, BoundaryKind::Clear, None).unwrap().unwrap();
        assert_ne!(twin_id, new_id);
        fs::remove_file(twin.path()).unwrap();

        // Reopen the child: parent chain, model, and brief survive.
        let child = Session::open(s.path()).unwrap();
        assert_eq!(child.parent_session_id(), Some(first_id.as_str()));
        assert_eq!(child.context_messages(), s.context_messages());
        assert_eq!(child.last_model(), s.last_model());
        let parent = child.open_parent().unwrap().unwrap();
        assert_eq!(parent.id(), first_id);
        assert_eq!(parent.messages().len(), 2);
        assert!(parent.open_parent().unwrap().is_none());

        // `--resume latest` picks the freshly rolled-over (0-message) child.
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::OpenOptions::new().append(true).open(s.path()).unwrap();
        let summaries = Session::list(&dir).unwrap();
        assert!(summaries.iter().any(|x| x.id == new_id && x.has_parent && x.message_count == 0));
        let latest = Session::open_latest(&dir).unwrap().unwrap();
        assert_eq!(latest.id(), new_id);

        // Parent blobs resolve from the child via the self-describing BlobRef.
        let ContentBlock::ToolResult { content_blob: Some(r), .. } = &carried else { panic!() };
        assert_eq!(r.session_id.as_deref(), Some(first_id.as_str()));
        assert_eq!(child.resolve_blob(r).unwrap(), big("a-result"));

        // A block carried into the child (cold, parent-owned ref) round-trips through push.
        s.push(Message { role: Role::User, content: vec![carried] }).unwrap();
        let again = Session::open(s.path()).unwrap();
        let ctx = again.context_messages();
        assert!(matches!(ctx.last().unwrap().content[0], ContentBlock::ToolResult { ref content, .. } if *content == big("a-result")));
        assert!(!blobs_path_for(&dir, &new_id).exists(), "cold parent ref re-used, not copied");
    }

    fn texts(s: &Session) -> Vec<String> {
        s.messages().iter().map(Message::text_summary).collect()
    }

    fn tl_texts(tl: &[TimelineEntry]) -> Vec<String> {
        tl.iter()
            .map(|e| match e {
                TimelineEntry::Message { message, .. } => message.text_summary(),
                TimelineEntry::Boundary { .. } => "|".into(),
                TimelineEntry::Notice { text, .. } => text.clone(),
            })
            .collect()
    }

    fn turn(s: &mut Session, n: &str, pre: usize) -> (u64, u64) {
        let q = s.push_with_snapshot(Message::user_text(format!("q{n}")), Some(pre)).unwrap();
        let a = s.push_with_snapshot(assistant(&format!("a{n}")), Some(pre + 1)).unwrap();
        (q, a)
    }

    /// `q1 a1` then two branches: `q2 a2 q3 a3` (older) and `q2b a2b` (active).
    fn forked(dir: &Path) -> Session {
        let mut s = Session::create(&dir.join("sessions"), dir, "m").unwrap();
        turn(&mut s, "1", 0);
        turn(&mut s, "2", 1);
        turn(&mut s, "3", 2);
        s.checkout(2, Some(1)).unwrap();
        turn(&mut s, "2b", 1);
        s
    }

    #[test]
    fn legacy_log_replays_as_a_linear_chain_and_keeps_rewound_nodes() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("old.jsonl");
        let msg = |t: &str, role: &str| {
            format!(
                r#"{{"kind":"message","ts_unix_ms":1,"message":{{"role":"{role}","content":[{{"type":"text","text":"{t}"}}]}}}}"#
            )
        };
        let lines = [
            msg("q1", "user"),
            msg("a1", "assistant"),
            msg("q2", "user"),
            msg("a2", "assistant"),
            r#"{"kind":"rewind","ts_unix_ms":2,"keep_messages":2,"snapshot_step":0}"#.into(),
        ];
        fs::write(&path, lines.join("\n") + "\n").unwrap();
        let mut s = Session::open(&path).unwrap();
        assert_eq!(texts(&s), ["q1", "a1"]);
        assert_eq!((s.head_id(), s.ahead_turns()), (2, 1));
        assert!(s.turn_chain_for_rewind().turns.iter().all(|t| t.pre_snapshot_step.is_none()));
        // Forward into what a legacy rewind used to drop for good.
        s.checkout(4, None).unwrap();
        assert_eq!(texts(&s), ["q1", "a1", "q2", "a2"]);

        fs::write(&path, format!("{}\n{}\n", lines.join("\n"), lines[4].replace(":2,\"snap", ":0,\"snap"))).unwrap();
        let mut s = Session::open(&path).unwrap();
        assert!(s.messages().is_empty());
        assert_eq!((s.head_id(), s.ahead_turns()), (0, 2));
        // A prompt pushed by a new build lands on a fresh root branch.
        s.push(Message::user_text("q9")).unwrap();
        let s = Session::open(&path).unwrap();
        assert_eq!(texts(&s), ["q9"]);
        assert_eq!(s.prompt_branch(5), Some((2, 2)));
        assert_eq!(Session::list(tmp.path()).unwrap()[0].message_count, 1);
    }

    #[test]
    fn replay_survives_bad_node_ids_and_unknown_checkouts() {
        let tmp = TempDir::new().unwrap();
        let mut s = Session::create(&tmp.path().join("sessions"), tmp.path(), "m").unwrap();
        turn(&mut s, "1", 0);
        for (id, parent_id) in [(1, 2), (u64::MAX, 99)] {
            s.append_entry(&SessionEntry::Message {
                ts_unix_ms: 1,
                message: Message::user_text("x"),
                id: Some(id),
                parent_id: Some(parent_id),
                snapshot_step: None,
                snapshot_store: None,
            })
            .unwrap();
        }
        s.append_entry(&SessionEntry::Checkout { ts_unix_ms: 1, head_id: 77, snapshot_step: None })
            .unwrap();
        let mut r = Session::open(s.path()).unwrap();
        assert_eq!(texts(&r), ["q1", "a1", "x", "x"]);
        assert_eq!(r.head_id(), 4);
        assert!(r.checkout(77, None).is_err());
        assert_eq!(r.head_id(), 4);
    }

    #[test]
    fn checkout_moves_between_branches_and_remembers_the_forward_path() {
        let tmp = TempDir::new().unwrap();
        let mut s = forked(tmp.path());
        assert_eq!(texts(&s), ["q1", "a1", "q2b", "a2b"]);
        assert_eq!((s.head_id(), s.ahead_turns()), (8, 0));
        let branches: Vec<_> = s
            .timeline()
            .iter()
            .map(|e| match e {
                TimelineEntry::Message { node_id, branch, .. } => (node_id.unwrap(), *branch),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(branches, [(1, None), (2, None), (7, Some((2, 2))), (8, None)]);

        // A sibling resolves to its leaf; there is no wrap-around.
        assert_eq!(s.sibling_branch_target(7, -1), Some((6, Some(3))));
        assert_eq!(s.sibling_branch_target(7, 1), None);
        assert_eq!(s.sibling_branch_target(3, -1), None);
        assert_eq!(s.sibling_branch_target(3, 1), Some((8, Some(2))));
        assert_eq!(s.sibling_branch_target(1, 1), None);
        assert_eq!(s.sibling_branch_target(99, 1), None);

        s.record_acp_session(Some(acp_state("r1"))).unwrap();
        s.checkout(6, Some(3)).unwrap();
        assert_eq!(s.last_acp_session(), None);
        assert_eq!(texts(&s), ["q1", "a1", "q2", "a2", "q3", "a3"]);

        // Back to the root: forward now retraces the branch just left.
        s.checkout(0, None).unwrap();
        assert!(s.messages().is_empty() && s.context_messages().is_empty());
        assert_eq!(s.ahead_turns(), 3);
        assert_eq!(tl_texts(&s.timeline_preview_at(0)), ["q1", "a1", "q2", "a2", "q3", "a3"]);
        assert_eq!(tl_texts(&s.timeline_preview_at(7)), ["q1", "a1", "q2b", "a2b"]);
        assert!(s.timeline().is_empty(), "previews mutate nothing");

        s.checkout(8, None).unwrap();
        s.checkout(2, None).unwrap();
        assert_eq!(s.ahead_turns(), 1, "q2b was active most recently");
        let r = Session::open(s.path()).unwrap();
        assert_eq!(r.timeline(), s.timeline());
        assert_eq!((r.head_id(), r.ahead_turns()), (2, 1));
        assert_eq!(r.tree_overview(), s.tree_overview());
        assert_eq!(r.turn_chain_for_rewind(), s.turn_chain_for_rewind());
        assert_eq!(r.last_acp_session(), None);
    }

    #[test]
    fn rewind_chain_spans_active_and_ahead_turns() {
        let tmp = TempDir::new().unwrap();
        let mut s = forked(tmp.path());
        s.checkout(6, None).unwrap();
        s.checkout(2, None).unwrap();
        let chain = s.turn_chain_for_rewind();
        let shape: Vec<_> = chain
            .turns
            .iter()
            .map(|t| (t.user_node_id, t.parent_node_id, t.turn_end_node_id, t.is_ahead))
            .collect();
        assert_eq!(shape, [(1, 0, 2, false), (3, 2, 4, true), (5, 4, 6, true)]);
        let t = &chain.turns[1];
        assert_eq!((t.prompt_text.as_str(), t.branch_index, t.branch_count), ("q2", 1, 2));
        assert_eq!((t.pre_snapshot_step, t.post_snapshot_step), (Some(1), Some(2)));

        // Tool-result messages belong to the turn instead of starting one.
        s.push(Message { role: Role::User, content: vec![
            tool_result("t", "ok"),
            ContentBlock::Text { text: "[harness] note".into() },
        ]})
        .unwrap();
        let turns = s.turn_chain_for_rewind().turns;
        assert_eq!((turns.len(), turns[0].turn_end_node_id), (1, 9));
    }

    #[test]
    fn steps_from_another_snapshot_store_are_ignored() {
        let tmp = TempDir::new().unwrap();
        let mut s = Session::create(&tmp.path().join("sessions"), tmp.path(), "m").unwrap();
        s.set_snapshot_store(11);
        turn(&mut s, "1", 4);
        let steps = |s: &Session| {
            let t = &s.turn_chain_for_rewind().turns[0];
            (t.pre_snapshot_step, t.post_snapshot_step)
        };
        let mut r = Session::open(s.path()).unwrap();
        r.set_snapshot_store(11);
        assert_eq!(steps(&r), (Some(4), Some(5)));
        // `/cd` moved the log next to a different store.
        r.set_snapshot_store(22);
        assert_eq!(steps(&r), (None, None));
        assert_eq!(r.tree_overview()[0].post_snapshot_step, None);
    }

    #[test]
    fn tree_overview_indents_only_forks() {
        let tmp = TempDir::new().unwrap();
        let s = forked(tmp.path());
        let rows: Vec<_> = s
            .tree_overview()
            .into_iter()
            .map(|r| {
                (format!("{}{}", r.graph_prefix, r.prompt_snippet), r.turn_end_node_id, r.is_active, r.is_head)
            })
            .collect();
        assert_eq!(
            rows,
            [
                ("q1".to_string(), 2, true, false),
                ("├─ q2".to_string(), 4, false, false),
                ("│  q3".to_string(), 6, false, false),
                ("└─ q2b".to_string(), 8, true, true),
            ]
        );
    }

    #[test]
    fn boundaries_and_notices_stay_on_their_branch() {
        let tmp = TempDir::new().unwrap();
        let mut s = Session::create(&tmp.path().join("sessions"), tmp.path(), "m").unwrap();
        turn(&mut s, "1", 0);
        s.record_notice("shared".into(), false).unwrap();
        turn(&mut s, "2", 1);
        s.record_notice("old".into(), false).unwrap();
        s.push_boundary(BoundaryKind::Compact, Some("sum".into())).unwrap();
        turn(&mut s, "3", 2);
        let old = ["q1", "a1", "shared", "q2", "a2", "old", "|", "q3", "a3"];
        assert_eq!(tl_texts(&s.timeline()), old);

        s.checkout(2, None).unwrap();
        assert_eq!(tl_texts(&s.timeline()), ["q1", "a1", "shared"]);
        s.push_boundary(BoundaryKind::Clear, None).unwrap();
        turn(&mut s, "2b", 1);
        let new = ["q1", "a1", "shared", "|", "q2b", "a2b"];
        let s2 = Session::open(s.path()).unwrap();
        for s in [&s, &s2] {
            assert_eq!(tl_texts(&s.timeline()), new);
            assert_eq!(s.context_messages().len(), 2, "cleared before q2b");
        }

        // The later /clear must not cut into the branch that was already written.
        s.checkout(6, None).unwrap();
        assert_eq!(tl_texts(&s.timeline()), old);
        assert_eq!(s.context_messages().len(), 3, "compact summary + q3 + a3");
        assert_eq!(tl_texts(&s.timeline_preview_at(8)), new);
        assert_eq!(tl_texts(&Session::open(s.path()).unwrap().timeline()), old);
    }

    #[test]
    fn checkout_reloads_externalized_strings_into_context() {
        let tmp = TempDir::new().unwrap();
        let mut s = Session::create(&tmp.path().join("sessions"), tmp.path(), "m").unwrap();
        push_big_turn(&mut s, "a");
        let before = s.context_messages();
        let head = s.head_id();
        s.checkout(0, None).unwrap();
        s.checkout(head, None).unwrap();
        let shown = |msgs: &[Message]| -> Vec<String> {
            msgs.iter()
                .flat_map(|m| &m.content)
                .filter_map(|b| match b {
                    ContentBlock::ToolResult { content, .. } => Some(content.clone()),
                    ContentBlock::Thinking { text, .. } => Some(text.clone()),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(shown(&s.context_messages()), shown(&before));
        // Ephemeral sessions keep everything in memory.
        let mut e = Session::create_ephemeral("m");
        turn(&mut e, "1", 0);
        e.checkout(0, None).unwrap();
        e.checkout(2, None).unwrap();
        assert_eq!(texts(&e), ["q1", "a1"]);
    }

    #[test]
    fn all_user_prompts_spans_branches_and_ancestors() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("sessions");
        let mut s = Session::create(&dir, tmp.path(), "m").unwrap();
        s.push(Message::user_text("A")).unwrap();
        s.push(assistant("a")).unwrap();
        s.push(Message::user_text("B")).unwrap();
        s.push(assistant("b")).unwrap();
        // Rewind to just after A's reply, then send C on a new branch.
        s.rewind(2, 0).unwrap();
        s.push(Message::user_text("  C  ")).unwrap();
        s.push(Message {
            role: Role::User,
            content: vec![tool_result("t1", "tool output")],
        })
        .unwrap();
        s.push(Message::user_text("C")).unwrap();
        s.push(Message::user_text(format!("{CLEAR_BRIEF_HEADER}\nbrief"))).unwrap();
        s.push(Message::user_text(format!("{COMPACT_SUMMARY_HEADER}\nsummary"))).unwrap();
        s.push(Message::user_text("   ")).unwrap();
        s.push(Message::user_text("D")).unwrap();
        assert_eq!(s.all_user_prompts(), ["A", "B", "C", "D"]);

        // Prompts from before a `/clear` rollover come first.
        s.rollover_if_needed(0, BoundaryKind::Clear, Some("brief".into())).unwrap().unwrap();
        s.push(Message::user_text("E")).unwrap();
        let reopened = Session::open(s.path()).unwrap();
        assert_eq!(reopened.all_user_prompts(), ["A", "B", "C", "D", "E"]);
    }
}
