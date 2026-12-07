use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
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
    },
    Rewind {
        ts_unix_ms: u64,
        keep_messages: usize,
        snapshot_step: usize,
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

/// Append-only JSONL conversation log. History is never rewritten; rewinds append a marker.
pub struct Session {
    id: String,
    path: PathBuf,
    messages: Vec<Message>,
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
            messages: Vec::new(),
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
            messages: Vec::new(),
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
        let mut messages = Vec::new();
        let mut message_timestamps = Vec::new();
        let mut boundaries = Vec::new();
        let mut notices: Vec<Notice> = Vec::new();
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
                } => {
                    messages.push(message);
                    message_timestamps.push(Some(ts_unix_ms));
                }
                SessionEntry::Rewind { keep_messages, .. } => {
                    messages.truncate(keep_messages);
                    message_timestamps.truncate(keep_messages);
                    truncate_boundaries(&mut boundaries, keep_messages);
                    truncate_notices(&mut notices, keep_messages);
                    // The remote session still holds the rewound turns.
                    last_acp_session = None;
                }
                SessionEntry::ContextBoundary {
                    boundary, summary, ..
                } => {
                    boundaries.push(Boundary {
                        at: messages.len(),
                        kind: boundary,
                        summary,
                    });
                    last_acp_session = None;
                }
                SessionEntry::AcpSession {
                    session_id,
                    agent_key,
                    workdir,
                    context_tokens,
                    cached_tokens,
                    ..
                } => {
                    last_acp_session = session_id.zip(agent_key).map(|(session_id, agent_key)| {
                        SessionAcpState {
                            session_id,
                            agent_key,
                            workdir,
                            context_tokens,
                            cached_tokens,
                        }
                    });
                }
                SessionEntry::Notice { text, is_error, .. } => notices.push(Notice {
                    at: messages.len(),
                    after_boundaries: boundaries.len(),
                    text,
                    is_error,
                }),
            }
        }

        // Make every loaded blob ref self-describing so it still resolves after being
        // carried across a rollover into a child session. Externalized strings stay cold.
        for m in &mut messages {
            for b in &mut m.content {
                for (_, blob) in b.blob_fields_mut() {
                    if let Some(r) = blob
                        && r.session_id.is_none()
                    {
                        r.session_id = Some(id.clone());
                    }
                }
            }
        }

        Ok(Self {
            id,
            path,
            messages,
            message_timestamps,
            boundaries,
            notices,
            last_model,
            last_acp_session,
            workdir,
            parent_session_id,
        })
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
            let mut msgs: Vec<Message> = Vec::new();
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
                        SessionEntry::Message { message, .. } => msgs.push(message),
                        SessionEntry::Rewind { keep_messages, .. } => msgs.truncate(keep_messages),
                        SessionEntry::ContextBoundary { .. }
                        | SessionEntry::AcpSession { .. }
                        | SessionEntry::Notice { .. } => {}
                    }
                }
            }
            let first_prompt = msgs
                .iter()
                .find(|m| m.role == Role::User)
                .map(|m| m.text_summary().chars().take(60).collect())
                .unwrap_or_default();
            out.push(SessionSummary {
                id,
                path,
                model,
                message_count: msgs.len(),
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
        let mut out = Vec::with_capacity(
            self.messages.len() + self.boundaries.len() + self.notices.len(),
        );
        let mut boundaries = self.boundaries.iter().peekable();
        let mut notices = self.notices.iter().peekable();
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
        for (i, m) in self.messages.iter().enumerate() {
            push_markers(i, &mut out);
            out.push(TimelineEntry::Message {
                message: m.clone(),
                ts_unix_ms: self.message_timestamps.get(i).copied().flatten(),
            });
        }
        push_markers(usize::MAX, &mut out);
        out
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
        self.messages.clear();
        self.message_timestamps.clear();
        self.boundaries = vec![Boundary { at: 0, kind, summary }];
        self.notices.clear();
        self.last_acp_session = None;
        Ok(Some(self.id.clone()))
    }

    /// Append `message`. Long thinking / tool strings are externalized into the `.blobs`
    /// sidecar so `.jsonl` stays small; the in-memory copy stays hot until a boundary.
    pub fn push(&mut self, mut message: Message) -> Result<()> {
        let Some(dir) = self.sessions_dir() else {
            self.messages.push(message);
            self.message_timestamps.push(None);
            return Ok(());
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
            message: disk,
        })?;
        self.messages.push(message);
        self.message_timestamps.push(Some(ts_unix_ms));
        Ok(())
    }

    pub fn rewind(&mut self, keep_messages: usize, snapshot_step: usize) -> Result<()> {
        let keep = keep_messages.min(self.messages.len());
        self.append_entry(&SessionEntry::Rewind {
            ts_unix_ms: now_unix_ms(),
            keep_messages: keep,
            snapshot_step,
        })?;
        self.messages.truncate(keep);
        self.message_timestamps.truncate(keep);
        truncate_boundaries(&mut self.boundaries, keep);
        truncate_notices(&mut self.notices, keep);
        self.last_acp_session = None;
        Ok(())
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

/// Drop boundaries recorded after message `keep`; a boundary sitting exactly at `keep`
/// stays, since rewinding to a prompt after it should not undo the boundary itself.
fn truncate_boundaries(boundaries: &mut Vec<Boundary>, keep: usize) {
    boundaries.retain(|b| b.at <= keep);
}

/// Same rule as `truncate_boundaries`.
fn truncate_notices(notices: &mut Vec<Notice>, keep: usize) {
    notices.retain(|n| n.at <= keep);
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
        let bare = SessionAcpState { workdir: None, context_tokens: None, cached_tokens: None, ..acp_state("r2") };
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
        })
        .unwrap();
        assert_eq!(Session::open(s.path()).unwrap().last_acp_session(), None);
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
}
