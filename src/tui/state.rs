use crate::agent::AgentEvent;
use crate::physics::proxy::{WakeBridgeRequest, WakeBridgeResponse};
use crate::physics::snapshot::{DiffContent, FileDiff, Snapshot};
use crate::procs::SubprocessInfo;
use crate::provider::Usage;
use super::render::ConversationCache;
use super::rewind::InlineRewind;
use crate::session::{
    BlobRef, BoundaryKind, ContentBlock, Message, Role, Session, TimelineEntry, read_blob,
};
use ratatui::layout::Rect;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

/// Shortest delay accepted by `zoe wake`.
pub const MIN_WAKE_DELAY_SECS: u64 = 15;
/// Longest delay accepted by `zoe wake`.
pub const MAX_WAKE_DELAY_SECS: u64 = 24 * 60 * 60;
/// Hard cap on a wake prompt.
pub const MAX_WAKE_PROMPT_BYTES: usize = 4 * 1024;
/// Self-wakes allowed in a row without a human prompt in between.
pub const MAX_CONSECUTIVE_AUTO_WAKES: u32 = 3;
/// Trusted instruction heading every self-wake turn.
const WAKE_INSTRUCTION: &str = "Scheduled self-wake monitor fired. Perform the check described \
                                below and report the result concisely.";

/// The session's single delayed self-wake, armed by the agent through `zoe wake`.
#[derive(Debug, Clone)]
pub struct PendingWake {
    pub fire_at: Instant,
    /// Wall-clock Unix seconds of `fire_at`, shown as `⏰ HH:MM` without any refresh timer.
    pub fire_at_unix: u64,
    pub prompt: String,
    /// `fire_at` has elapsed; waiting for the TUI to become ready.
    pub due: bool,
}

#[derive(Debug, Clone)]
pub enum Block {
    User {
        text: String,
        /// Unix seconds when the prompt was sent (`None` if the log has no timestamp).
        sent_at: Option<u64>,
        /// Conversation tree node in the live session (`None` for parent-session history).
        node_id: Option<u64>,
        /// 1-based `(index, total)` among sibling branches when this prompt is at a fork.
        branch: Option<(usize, usize)>,
        /// `None` for normal prompts. For hook prompts (`⚡ [hook · ...]`), whether the prompt
        /// and the rest of its turn are shown; collapsed by default.
        hook_expanded: Option<bool>,
    },
    Thinking {
        /// Empty while cold (externalized to `.blobs` and not expanded); see `text_blob`.
        text: String,
        text_blob: Option<BlobRef>,
        /// Full character count, so a cold block can still show its size.
        text_chars: Option<usize>,
        expanded: bool,
    },
    Tool {
        id: String,
        name: String,
        summary: String,
        input: String,
        output: String,
        done: bool,
        is_error: bool,
        snapshot_step: Option<usize>,
        diff_summary: Option<String>,
        expanded: bool,
        input_blob: Option<BlobRef>,
        output_blob: Option<BlobRef>,
    },
    Assistant {
        text: String,
    },
    Notice {
        text: String,
        is_error: bool,
    },
    /// Context boundary from `/clear` (collapsible brief, if any) or `/compact` (collapsible
    /// summary).
    Divider {
        label: String,
        summary: Option<String>,
        expanded: bool,
    },
    /// Clickable banner at index 0 while older history is not yet hydrated into `blocks`.
    LoadEarlier {
        remaining_entries: usize,
        has_parent_session: bool,
    },
    /// Clickable row of a `! <cmd>` job; opens its output panel (`Overlay::Shell`).
    ShellJob {
        job_id: u64,
        command: String,
        running: bool,
        exit_desc: Option<String>,
        exit_ok: Option<bool>,
    },
}

impl Block {
    /// A prompt; one sent by a hook starts collapsed.
    pub fn user(text: String, sent_at: Option<u64>) -> Self {
        let hook_expanded = crate::inbox::parse_hook_prompt(&text).map(|_| false);
        Block::User { text, sent_at, node_id: None, branch: None, hook_expanded }
    }

    /// Hook prompt whose turn is collapsed.
    pub fn is_collapsed_hook(&self) -> bool {
        matches!(self, Block::User { hook_expanded: Some(false), .. })
    }

    /// Blocks that end the preceding turn's output, and so are never hidden with it.
    pub fn is_turn_boundary(&self) -> bool {
        matches!(
            self,
            Block::User { .. }
                | Block::Divider { .. }
                | Block::LoadEarlier { .. }
                | Block::ShellJob { .. }
                | Block::Notice { .. }
        )
    }

    pub fn divider(kind: BoundaryKind, summary: Option<String>) -> Self {
        let chars = |s: &Option<String>| s.as_deref().map_or(0, |s| s.chars().count());
        let label = match (kind, &summary) {
            (BoundaryKind::Clear, None) => "fresh context (/clear)".to_string(),
            (BoundaryKind::Clear, Some(_)) => format!(
                "fresh context with brief (/clear, {} chars)",
                chars(&summary)
            ),
            (BoundaryKind::Compact, _) => {
                format!("compacted context (/compact, {} chars)", chars(&summary))
            }
        };
        let summary = match kind {
            BoundaryKind::Clear => summary,
            BoundaryKind::Compact => Some(summary.unwrap_or_default()),
        };
        Block::Divider {
            label,
            summary,
            expanded: false,
        }
    }

    /// Divider for a compaction emitted live by the agent (`auto` = harness-triggered).
    pub fn compact_divider(summary: String, auto: bool) -> Self {
        if !auto {
            return Self::divider(BoundaryKind::Compact, Some(summary));
        }
        Block::Divider {
            label: format!("auto-compacted context, {} chars", summary.chars().count()),
            summary: Some(summary),
            expanded: false,
        }
    }

    pub fn is_collapsible(&self) -> bool {
        matches!(
            self,
            Block::Thinking { .. }
                | Block::Tool { .. }
                | Block::Divider { summary: Some(_), .. }
                | Block::User { hook_expanded: Some(_), .. }
        )
    }

    /// Collapsible blocks, the `LoadEarlier` banner, and shell job rows (Browse-mode
    /// navigation targets).
    pub fn is_selectable(&self) -> bool {
        self.is_collapsible()
            || matches!(self, Block::LoadEarlier { .. } | Block::ShellJob { .. })
    }

    pub fn is_expanded(&self) -> bool {
        match self {
            Block::Thinking { expanded, .. }
            | Block::Tool { expanded, .. }
            | Block::Divider { expanded, .. }
            | Block::User { hook_expanded: Some(expanded), .. } => *expanded,
            _ => false,
        }
    }

    pub fn set_expanded(&mut self, value: bool) {
        match self {
            Block::Thinking { expanded, .. }
            | Block::Tool { expanded, .. }
            | Block::Divider { summary: Some(_), expanded, .. }
            | Block::User { hook_expanded: Some(expanded), .. } => {
                *expanded = value;
            }
            _ => {}
        }
    }

    /// Drop blob-backed payload strings (they can be re-read from `.blobs` on expand).
    /// Returns whether anything was released.
    fn release_payload(&mut self) -> bool {
        let mut released = false;
        let mut release = |s: &mut String, b: &Option<BlobRef>| {
            if b.is_some() && !s.is_empty() {
                *s = String::new();
                released = true;
            }
        };
        match self {
            Block::Thinking {
                text, text_blob, ..
            } => release(text, text_blob),
            Block::Tool {
                input,
                output,
                input_blob,
                output_blob,
                ..
            } => {
                release(input, input_blob);
                release(output, output_blob);
            }
            _ => {}
        }
        released
    }

    /// Resolve blob refs without an owner against `owner` so they keep pointing at the right
    /// `.blobs` file after a rollover changes the live session ID (or for parent history).
    fn stamp_blob_owner(&mut self, owner: &str) {
        let refs: Vec<&mut BlobRef> = match self {
            Block::Thinking { text_blob, .. } => text_blob.iter_mut().collect(),
            Block::Tool {
                input_blob,
                output_blob,
                ..
            } => input_blob.iter_mut().chain(output_blob.iter_mut()).collect(),
            _ => Vec::new(),
        };
        for r in refs {
            if r.session_id.is_none() {
                r.session_id = Some(owner.to_string());
            }
        }
    }
}

/// One slash command: the single source for `/help` and the inline command palette.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlashCommand {
    pub name: &'static str,
    pub args_hint: &'static str,
    pub description: &'static str,
    /// Enter on the palette completes `name ` instead of executing (an argument is required).
    pub requires_arg: bool,
}

const fn cmd(
    name: &'static str,
    args_hint: &'static str,
    description: &'static str,
    requires_arg: bool,
) -> SlashCommand {
    SlashCommand {
        name,
        args_hint,
        description,
        requires_arg,
    }
}

pub const SLASH_COMMANDS: &[SlashCommand] = &[
    cmd("/model", "[profile [effort]]", "switch model (no arg: picker)", false),
    cmd("/effort", "<level>", "change reasoning effort", true),
    cmd("/review", "[profile]", "independent tool-free review of the diff", false),
    cmd("/compact", "[focus]", "summarize the context", false),
    cmd("/clear", "[--blank]", "fresh context (handoff from .zoe/brief.md)", false),
    cmd("/brief", "", "show .zoe/brief.md", false),
    cmd("/rewind", "", "undo prompts inline, step forward, switch branches (Ctrl+R)", false),
    cmd("/timeline", "", "raw disk snapshot timeline and byte diffs", false),
    cmd("/ps", "", "inspect or kill running subprocesses", false),
    cmd("/inbox", "[clear]", "show or clear queued inbox events", false),
    cmd("/wake", "[clear]", "show or cancel the agent's pending self-wake", false),
    cmd("/allow", "[--session] [--tcp] <host> ...", "allow mutating requests", true),
    cmd("/mv", "<name|path>", "rename this workspace and reload in place", true),
    cmd("/cd", "<dir>", "move this session into another directory and reload there", true),
    cmd("/quota", "", "plan quota", false),
    cmd("/title", "[text]", "set the tab title", false),
    cmd("/expand", "", "expand all blocks", false),
    cmd("/collapse", "", "collapse all blocks", false),
    cmd("/reload", "", "exec the freshly built binary, keeping the session", false),
    cmd("/quit", "", "exit", false),
    cmd("/help", "", "show this command reference", false),
];

/// `/help` command reference, built from [`SLASH_COMMANDS`].
pub fn help_text() -> String {
    let mut out = String::from("commands:");
    for c in SLASH_COMMANDS {
        let usage = if c.args_hint.is_empty() {
            c.name.to_string()
        } else {
            format!("{} {}", c.name, c.args_hint)
        };
        out.push_str(&format!("\n  {usage:<27} {}", c.description));
    }
    for (usage, description) in [
        ("! <cmd>", "run outside the sandbox in the background; click row to view output"),
        ("!! <cmd>", "run outside the sandbox with full TTY"),
        ("!", "interactive shell outside the sandbox"),
    ] {
        out.push_str(&format!("\n  {usage:<27} {description}"));
    }
    out
}

/// A `/model <target>` completion candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlashModelOption {
    pub target: String,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlashMenuItem {
    /// Input text after Tab (or Enter when `execute_on_enter` is false).
    pub insert: String,
    pub display: String,
    pub hint: String,
    pub description: String,
    /// Enter runs `insert.trim_end()` as a command instead of only completing it.
    pub execute_on_enter: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlashMenu {
    pub title: &'static str,
    pub items: Vec<SlashMenuItem>,
}

/// Order `cands` by match quality against `query` (case-insensitive): exact keys first, then
/// prefix matches, then substring matches; non-matching candidates are dropped. Each candidate
/// supplies `(prefix keys, substring keys)`.
fn rank_matches<'a, T>(
    cands: impl IntoIterator<Item = &'a T>,
    query: &str,
    keys: impl Fn(&T) -> (Vec<String>, Vec<String>),
) -> Vec<&'a T>
where
    T: 'a,
{
    let q = query.to_lowercase();
    let mut ranked: Vec<(u8, &T)> = Vec::new();
    for c in cands {
        let (prefix_keys, sub_keys) = keys(c);
        let rank = if prefix_keys.iter().any(|k| k.to_lowercase() == q) {
            0
        } else if prefix_keys.iter().any(|k| k.to_lowercase().starts_with(&q)) {
            1
        } else if prefix_keys
            .iter()
            .chain(sub_keys.iter())
            .any(|k| k.to_lowercase().contains(&q))
        {
            2
        } else {
            continue;
        };
        ranked.push((rank, c));
    }
    ranked.sort_by_key(|(r, _)| *r);
    ranked.into_iter().map(|(_, c)| c).collect()
}

/// Number of trailing timeline entries hydrated into `blocks` on startup / `--resume` / `/reload`.
pub const INITIAL_HYDRATE_ENTRIES: usize = 120;
/// Number of timeline entries hydrated per `Load earlier history` click.
pub const LOAD_EARLIER_BATCH: usize = 120;
/// Minimum subprocess age before it counts as background work for the tab title, `OSC 9;4`
/// progress and completion dot, so brief probes never flicker an idle tab.
pub const TAB_BG_MIN_SECS: u64 = 3;

fn is_tab_background_work(procs: &[SubprocessInfo]) -> bool {
    procs.iter().any(|p| p.etime_secs >= TAB_BG_MIN_SECS)
}

/// Move a timeline split point back so a tool-result message is never separated from the
/// assistant message whose tool call it answers.
fn safe_split(timeline: &[TimelineEntry], mut start: usize) -> usize {
    let tool_results_only = |e: &TimelineEntry| {
        matches!(e, TimelineEntry::Message { message: m, .. } if m.role == Role::User
            && !m.content.is_empty()
            && m.content.iter().all(|b| matches!(b, ContentBlock::ToolResult { .. })))
    };
    while start > 0 && start < timeline.len() && tool_results_only(&timeline[start]) {
        start -= 1;
    }
    start
}

/// Hydrate `timeline` into display blocks whose blob refs resolve against `owner`'s `.blobs`.
fn hydrate_owned(timeline: &[TimelineEntry], owner: &str) -> Vec<Block> {
    let mut blocks = hydrate_timeline(timeline);
    blocks.iter_mut().for_each(|b| b.stamp_blob_owner(owner));
    blocks
}

/// Detach `timeline` from the conversation tree (node IDs are only unique per session).
fn strip_nodes(timeline: &mut [TimelineEntry]) {
    for e in timeline {
        if let TimelineEntry::Message { node_id, branch, .. } = e {
            (*node_id, *branch) = (None, None);
        }
    }
}

fn load_blob(dir: Option<&Path>, session_id: &str, bref: &BlobRef) -> String {
    let res = match dir {
        Some(dir) => read_blob(dir, session_id, bref),
        None => Err(anyhow::anyhow!("session has no blob storage")),
    };
    res.unwrap_or_else(|e| format!("[blob unavailable: {e:#}]"))
}

/// Reading-first viewport scroll policy:
/// - `AnchorTurn`: keeps the start of the active turn in view and NEVER yanks past it while streaming.
/// - `Manual`: user scrolled manually; viewport stays locked until user moves again.
/// - `Bottom`: pinned to the bottom (`End` / `G`, or scrolling down to the bottom edge).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScrollMode {
    AnchorTurn {
        /// Index in `AppState::blocks` where the current turn started.
        anchor_block: usize,
    },
    Manual,
    Bottom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FocusMode {
    /// Typing into the prompt box.
    Input,
    /// Navigating conversation blocks with j/k/arrows and toggling with Enter/Space.
    Browse,
}

/// Something Browse mode can select.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrowseTarget {
    /// A whole block, by index in `AppState::blocks`.
    Block(usize),
    /// `(block_idx, code_idx)` of a wide code block in an `Assistant` block.
    Code(usize, usize),
}

impl BrowseTarget {
    pub fn block_idx(self) -> usize {
        self.order().0
    }

    /// Sort key for visual order (no block is both a `Block` and a `Code` target).
    fn order(self) -> (usize, usize) {
        match self {
            Self::Block(b) => (b, 0),
            Self::Code(b, c) => (b, c),
        }
    }
}

/// Idle prompt-cache keepwarm status shown in the header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeepwarmState {
    /// Disabled, or paused until the next turn warms the context.
    #[default]
    Off,
    /// Last turn or ping hit the prompt cache; pings continue while idle.
    Warm,
    /// Cache observed cold (or unreachable); pings paused until the next turn.
    Cold,
}

#[derive(Debug, Clone)]
pub struct RewindStepRow {
    pub step: usize,
    pub label: String,
    pub added: usize,
    pub modified: usize,
    pub deleted: usize,
    pub duration_ms: u128,
    pub is_current: bool,
}

#[derive(Debug, Clone)]
pub struct RewindModal {
    pub steps: Vec<RewindStepRow>,
    pub selected: usize,
    pub byte_mode: bool,
    pub diff_lines: Vec<String>,
    pub diff_scroll: usize,
}

impl RewindModal {
    pub fn from_snapshots(snaps: &[Snapshot], current_step: usize) -> Self {
        let steps: Vec<RewindStepRow> = snaps
            .iter()
            .map(|s| RewindStepRow {
                step: s.step,
                label: s.label.clone(),
                added: s.diff.added.len(),
                modified: s.diff.modified.len(),
                deleted: s.diff.deleted.len(),
                duration_ms: s.duration_ms,
                is_current: s.step == current_step,
            })
            .collect();
        let selected = steps.len().saturating_sub(1);
        Self {
            steps,
            selected,
            byte_mode: false,
            diff_lines: vec!["(loading diff...)".into()],
            diff_scroll: 0,
        }
    }

    pub fn selected_step(&self) -> Option<usize> {
        self.steps.get(self.selected).map(|r| r.step)
    }

    pub fn set_diffs(&mut self, diffs: &[FileDiff]) {
        self.diff_scroll = 0;
        self.diff_lines = format_diffs(diffs, "(no file changes in this step)");
    }
}

/// Display lines of a snapshot diff (`empty` when nothing changed).
pub fn format_diffs(diffs: &[FileDiff], empty: &str) -> Vec<String> {
    if diffs.is_empty() {
        return vec![empty.to_string()];
    }
    let mut lines = Vec::new();
    for d in diffs {
        lines.push(format!("=== [{}] {} ===", d.status, d.path));
        match &d.content {
            DiffContent::Text(t) => {
                for l in t.lines() {
                    lines.push(l.to_string());
                }
            }
            DiffContent::MetadataOnly(m) => lines.push(format!("  {m}")),
            DiffContent::Bytes {
                old_len,
                new_len,
                total_differing_bytes,
                hunks,
            } => {
                lines.push(format!(
                    "  binary/byte diff: {old_len}B -> {new_len}B ({total_differing_bytes} bytes differ)"
                ));
                for h in hunks {
                    lines.push(format!(
                        "  @0x{:08x}: old={:02x?}  new={:02x?}",
                        h.offset, h.old_bytes, h.new_bytes
                    ));
                }
            }
        }
        lines.push(String::new());
    }
    lines
}

#[derive(Debug, Clone)]
pub struct ModelPickerEntry {
    pub group: String,
    pub target: String,
    pub label: String,
    pub default_effort: Option<String>,
    pub is_active: bool,
    /// Effort levels the entry offers (live ACP -> `config.toml` -> provider defaults).
    pub efforts: Vec<String>,
}

pub struct ModelPickerModal {
    pub entries: Vec<ModelPickerEntry>,
    pub selected: usize,
    pub effort_idx: usize,
}

impl ModelPickerModal {
    pub fn new(entries: Vec<ModelPickerEntry>, current_effort: Option<&str>) -> Self {
        let selected = entries.iter().position(|e| e.is_active).unwrap_or(0);
        let mut modal = Self {
            entries,
            selected,
            effort_idx: 0,
        };
        modal.sync_default_effort();
        if let Some(cur) = current_effort
            && let Some(idx) = modal.efforts().iter().position(|l| l == cur)
        {
            modal.effort_idx = idx;
        }
        modal
    }

    fn efforts(&self) -> &[String] {
        self.entries
            .get(self.selected)
            .map(|e| e.efforts.as_slice())
            .unwrap_or(&[])
    }

    pub fn move_up(&mut self) {
        if self.selected > 0 {
            self.selected -= 1;
            self.sync_default_effort();
        }
    }

    pub fn move_down(&mut self) {
        if self.selected + 1 < self.entries.len() {
            self.selected += 1;
            self.sync_default_effort();
        }
    }

    pub fn prev_effort(&mut self) {
        let n = self.efforts().len();
        if n == 0 {
            return;
        }
        self.effort_idx = (self.effort_idx.min(n - 1) + n - 1) % n;
    }

    pub fn next_effort(&mut self) {
        let n = self.efforts().len();
        if n == 0 {
            return;
        }
        self.effort_idx = (self.effort_idx.min(n - 1) + 1) % n;
    }

    /// Effort to switch with, or `None` when the entry offers no levels (provider default).
    pub fn selected_effort(&self) -> Option<&str> {
        let efforts = self.efforts();
        efforts
            .get(self.effort_idx)
            .or_else(|| efforts.first())
            .map(String::as_str)
    }

    pub fn selected_entry(&self) -> Option<&ModelPickerEntry> {
        self.entries.get(self.selected)
    }

    fn sync_default_effort(&mut self) {
        let def = self
            .entries
            .get(self.selected)
            .and_then(|e| e.default_effort.as_deref());
        self.effort_idx = def
            .and_then(|d| self.efforts().iter().position(|l| l == d))
            .unwrap_or(0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WrapJoin {
    /// Start of a new logical line: join with `"\n"` when drag-copying across rows.
    #[default]
    Newline,
    /// Lossless soft-wrap continuation: join directly with `""`.
    Direct,
    /// Soft-wrap where a single ASCII space was elided at the wrap boundary: join with `" "`.
    Space,
}

/// Hitboxes (inclusive display columns) of a branch badge's arrows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BranchBadge {
    pub user_node_id: u64,
    pub index: usize,
    pub total: usize,
    pub prev_cols: (u16, u16),
    pub next_cols: (u16, u16),
}

impl BranchBadge {
    /// Branch delta of a click at `col`.
    pub fn hit(&self, col: u16) -> Option<isize> {
        let on = |(c0, c1): (u16, u16)| (c0..=c1).contains(&col);
        if on(self.prev_cols) {
            Some(-1)
        } else {
            on(self.next_cols).then_some(1)
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct RowCopyMeta {
    /// Display columns of decorative left gutter to strip when drag-copying
    /// (e.g. `2` for `"│ "`, `4` for `"  │ "`, `6` for `"  in│ "`, `7` for `"  out│ "`).
    pub gutter_cols: usize,
    /// How this visual row joins with the preceding visual row when drag-selected together.
    pub wrap_join: WrapJoin,
    /// Optional raw text copied verbatim on a single click (e.g. fenced code block `[copy]`).
    pub copy_payload: Option<String>,
    /// Decorative row (turn rule, dashed stub, held-prompt seam) excluded from drag-copy.
    pub skip_copy: bool,
    /// Inclusive display columns of a shell code block's `[run]` button, which prefills the
    /// input with `! <copy_payload>`.
    pub run_col_range: Option<(u16, u16)>,
    /// Inclusive display columns of a wide code block's `[wide]` / `[wrap]` button, which
    /// toggles between wrapping and unwrapped panning.
    pub view_col_range: Option<(u16, u16)>,
    /// `(block_idx, code_idx)` of the fenced code block this row belongs to.
    pub code_block_id: Option<(usize, usize)>,
    /// Decorative columns at the right end of the row (a `▶` indicator) to strip when copying.
    pub tail_cols: usize,
}

/// `/ps` overlay: a live mini-terminal tailing one subprocess's log, with a tab per process.
#[derive(Debug, Clone)]
pub struct ProcsModal {
    /// PID of the viewed process, so the view follows it across re-scans.
    pub selected_pid: Option<u32>,
    /// Snapshot of the viewed process, kept after it exits so the operator can finish reading.
    pub viewed: Option<SubprocessInfo>,
    /// `viewed` is no longer running (no longer in `AppState::subprocesses`).
    pub exited: bool,
    pub log_lines: Vec<String>,
    /// First visible wrapped row (kept at the bottom while `follow`).
    pub scroll: usize,
    /// Largest valid `scroll` as of the most recent draw.
    pub max_scroll: usize,
    /// Visible body rows as of the most recent draw.
    pub page: usize,
    pub follow: bool,
}

impl Default for ProcsModal {
    fn default() -> Self {
        Self {
            selected_pid: None,
            viewed: None,
            exited: false,
            log_lines: Vec::new(),
            scroll: 0,
            max_scroll: 0,
            page: 0,
            follow: true,
        }
    }
}

impl ProcsModal {
    /// View the newest process (`procs` is oldest-first).
    pub fn new(procs: &[SubprocessInfo]) -> Self {
        let mut m = Self::default();
        m.sync(procs);
        m
    }

    /// `(process, is_exited)` per tab in display order: newest first, with the exited
    /// process still being viewed pinned at the front.
    pub fn tab_procs<'a>(&'a self, procs: &'a [SubprocessInfo]) -> Vec<(&'a SubprocessInfo, bool)> {
        let mut tabs = Vec::with_capacity(procs.len() + 1);
        if self.exited
            && let Some(v) = &self.viewed
        {
            tabs.push((v, true));
        }
        tabs.extend(procs.iter().rev().map(|p| (p, false)));
        tabs
    }

    /// Re-anchor on `selected_pid` after the process list changed. An exited process stays
    /// on screen (with its last output) until the operator moves on.
    pub fn sync(&mut self, procs: &[SubprocessInfo]) {
        if let Some(live) = self
            .selected_pid
            .and_then(|pid| procs.iter().find(|p| p.pid == pid))
        {
            self.viewed = Some(live.clone());
            self.exited = false;
        } else if self.viewed.is_some() {
            self.exited = true;
        } else if let Some(p) = procs.last() {
            self.selected_pid = Some(p.pid);
            self.viewed = Some(p.clone());
            self.exited = false;
            self.follow = true;
            self.scroll = 0;
        }
    }

    /// Switch to the live process `pid`; returns whether the view changed.
    pub fn select_pid(&mut self, procs: &[SubprocessInfo], pid: u32) -> bool {
        if self.selected_pid == Some(pid) {
            return false;
        }
        let Some(p) = procs.iter().find(|p| p.pid == pid) else {
            return false;
        };
        self.selected_pid = Some(pid);
        self.viewed = Some(p.clone());
        self.exited = false;
        self.log_lines.clear();
        self.scroll = 0;
        self.follow = true;
        true
    }

    /// Move `delta` tabs (wrapping around when `wrap`, else clamping); returns whether the
    /// view changed.
    pub fn step_tab(&mut self, procs: &[SubprocessInfo], delta: isize, wrap: bool) -> bool {
        let tabs = self.tab_procs(procs);
        if tabs.is_empty() {
            return false;
        }
        let n = tabs.len() as isize;
        let cur = self
            .selected_pid
            .and_then(|pid| tabs.iter().position(|(p, _)| p.pid == pid))
            .unwrap_or(0) as isize;
        let next = if wrap {
            (cur + delta).rem_euclid(n)
        } else {
            (cur + delta).clamp(0, n - 1)
        };
        let (target, exited) = tabs[next as usize];
        if exited {
            return false;
        }
        let pid = target.pid;
        self.select_pid(procs, pid)
    }

    /// Log file to tail for the viewed process (none once it exited).
    pub fn tail_path(&self, procs: &[SubprocessInfo]) -> Option<PathBuf> {
        if self.exited {
            return None;
        }
        let pid = self.selected_pid?;
        procs
            .iter()
            .find(|p| p.pid == pid)
            .and_then(|p| p.log_path.clone())
    }

    /// Scrolling up stops following; reaching the bottom resumes it.
    pub fn scroll_by(&mut self, delta: isize) {
        self.scroll = self.scroll.saturating_add_signed(delta).min(self.max_scroll);
        self.follow = delta >= 0 && self.scroll >= self.max_scroll;
    }

    /// Re-clamp after layout found `total_rows` wrapped rows in a `page`-row viewport.
    pub fn sync_layout(&mut self, total_rows: usize, page: usize) {
        self.page = page;
        self.max_scroll = total_rows.saturating_sub(page);
        self.follow |= self.max_scroll == 0;
        self.scroll = if self.follow {
            self.max_scroll
        } else {
            self.scroll.min(self.max_scroll)
        };
    }
}

/// `OSC 9;4` progress indicator state mirrored into the terminal tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OscProgressState {
    Clear,
    Busy,
    Background,
    Error,
}

impl OscProgressState {
    pub fn sequence(self) -> &'static [u8] {
        match self {
            Self::Clear => b"\x1b]9;4;0;0\x07",
            Self::Busy => b"\x1b]9;4;3;0\x07",
            Self::Background => b"\x1b]9;4;4;0\x07",
            Self::Error => b"\x1b]9;4;2;0\x07",
        }
    }
}

/// Max output lines kept per [`ShellJob`].
pub const SHELL_JOB_MAX_LINES: usize = 4_000;
/// Max finished [`ShellJob`]s kept.
const SHELL_JOB_HISTORY: usize = 16;
/// Max entries kept in the prompt bar's Up/Down history.
pub const PROMPT_HISTORY_CAP: usize = 200;

/// One `! <cmd>` background job. Operator-local: never part of the `Session`.
#[derive(Debug, Clone)]
pub struct ShellJob {
    pub id: u64,
    /// Process (and process group) ID.
    pub pid: Option<u32>,
    pub command: String,
    pub started_at: Instant,
    pub finished_at: Option<Instant>,
    pub exit_desc: Option<String>,
    pub exit_ok: Option<bool>,
    pub lines: Vec<String>,
    /// Oldest lines dropped to stay within [`SHELL_JOB_MAX_LINES`].
    pub truncated_lines: usize,
}

impl ShellJob {
    pub fn is_running(&self) -> bool {
        self.finished_at.is_none()
    }

    pub fn elapsed(&self) -> Duration {
        self.finished_at
            .unwrap_or_else(Instant::now)
            .saturating_duration_since(self.started_at)
    }

    /// Append output, returning how many old lines were dropped.
    pub fn push_lines(&mut self, lines: Vec<String>) -> usize {
        self.lines.extend(lines);
        let excess = self.lines.len().saturating_sub(SHELL_JOB_MAX_LINES);
        self.lines.drain(..excess);
        self.truncated_lines += excess;
        excess
    }
}

/// Live output panel of one [`ShellJob`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShellModal {
    pub job_id: u64,
    /// First visible wrapped row (kept at the bottom while `follow`).
    pub scroll: usize,
    pub follow: bool,
    /// Largest valid `scroll` as of the most recent draw.
    pub max_scroll: usize,
    /// Visible body rows as of the most recent draw.
    pub page: usize,
}

impl ShellModal {
    pub fn new(job_id: u64) -> Self {
        Self {
            job_id,
            scroll: 0,
            follow: true,
            max_scroll: 0,
            page: 0,
        }
    }

    /// Scrolling up stops following; reaching the bottom resumes it.
    pub fn scroll_by(&mut self, delta: isize) {
        self.scroll = self.scroll.saturating_add_signed(delta).min(self.max_scroll);
        self.follow = delta >= 0 && self.scroll >= self.max_scroll;
    }

    /// Re-clamp after layout found `rows` wrapped rows in a `page`-row viewport.
    pub fn sync_layout(&mut self, rows: usize, page: usize) {
        self.page = page;
        self.max_scroll = rows.saturating_sub(page);
        self.follow |= self.max_scroll == 0;
        self.scroll = if self.follow {
            self.max_scroll
        } else {
            self.scroll.min(self.max_scroll)
        };
    }
}

/// Display width of `line`, summed per grapheme (as the cell buffer lays it out).
pub fn display_cols(line: &str) -> usize {
    line.graphemes(true).map(grapheme_display_width).sum()
}

/// Columns `start..start + width` of `line`. A wide grapheme straddling either edge becomes
/// spaces, so the remaining text keeps its columns.
pub fn viewport_cols(line: &str, start: usize, width: usize) -> String {
    let end = start.saturating_add(width);
    let mut out = String::new();
    let mut col = 0usize;
    for g in line.graphemes(true) {
        if col >= end {
            break;
        }
        let next = col + grapheme_display_width(g);
        if col >= start && next <= end {
            out.push_str(g);
        } else if next > start {
            out.extend(std::iter::repeat_n(' ', next.min(end) - col.max(start)));
        }
        col = next;
    }
    out
}

pub enum Overlay {
    None,
    Rewind(RewindModal),
    ModelPicker(ModelPickerModal),
    Procs(ProcsModal),
    Shell(ShellModal),
}

pub struct AppState {
    pub profile: String,
    pub model: String,
    pub session_id: String,
    pub workdir: String,
    pub proxy_port: u16,
    pub sandbox_active: bool,

    pub blocks: Vec<Block>,
    pub streaming: bool,
    /// A cancel was requested for the in-flight turn (Esc / first Ctrl+C) and is winding down.
    pub cancelling: bool,
    pub total_usage: Usage,
    /// Prompt size of the most recent request (current context window usage).
    pub last_input_tokens: u64,
    /// Cached portion of the most recent request's prompt.
    pub last_cached_tokens: u64,
    /// Local estimate of the baseline prompt the next turn would send (shown until the
    /// server reports real usage, e.g. on fresh start or after `/clear` / `/compact`).
    pub estimated_input_tokens: u64,
    pub effort: Option<String>,
    /// Effort levels the active model offers (`/effort` completion and validation).
    pub available_efforts: Vec<String>,
    /// `/model <target>` completion candidates.
    pub slash_models: Vec<SlashModelOption>,
    /// Highlighted row of the inline slash palette.
    pub slash_menu_selected: usize,
    /// Esc hid the palette; cleared on the next input edit.
    pub slash_menu_dismissed: bool,
    pub quota_info: Option<String>,
    pub keepwarm: KeepwarmState,

    pub input: String,
    pub cursor_byte: usize,
    pub focus: FocusMode,
    /// Browse selection: at most one of `selected_block` and `selected_code` is set.
    pub selected_block: Option<usize>,
    /// `(block_idx, code_idx)` of the selected code block.
    pub selected_code: Option<(usize, usize)>,
    /// Code blocks shown unwrapped, by `(block_idx, code_idx)`: first visible column. All
    /// others are wrapped.
    pub code_pan_x: HashMap<(usize, usize), usize>,
    /// Scroll this into view on the next draw (once its rows are known).
    pub pending_reveal: Option<BrowseTarget>,

    pub scroll_mode: ScrollMode,
    pub scroll_top: usize,
    pub last_total_lines: usize,
    pub last_viewport_height: usize,
    pub last_input_width: u16,
    /// First visible prompt row (sticky viewport) when the input overflows its max height.
    pub input_scroll_row: usize,
    /// Sent prompts, oldest first (capped at `PROMPT_HISTORY_CAP`), for shell-style Up/Down
    /// recall. Includes prompts from rewound branches: rewinding never removes an entry.
    pub prompt_history: Vec<String>,
    /// Index into `prompt_history` while browsing it with Up/Down.
    pub history_cursor: Option<usize>,
    /// Unsent input saved when history browsing started; restored past the newest entry.
    pub history_draft: Option<String>,
    /// Prompts submitted while a turn was streaming, oldest first. The next one is sent when
    /// the current turn completes; an explicit cancel restores the oldest into the input instead.
    pub queued_prompts: std::collections::VecDeque<String>,
    /// Max visible prompt rows from the most recent draw (dynamic with terminal height).
    pub last_input_max_rows: usize,
    /// Screen row (0-based) of the prompt box's top border from the most recent draw.
    pub last_input_top_row: usize,
    /// For mouse click-to-toggle: maps screen row (0..screen_height) -> block index.
    pub visible_row_blocks: Vec<Option<usize>>,
    /// Plain text of each visible screen row (0..screen_height) for drag-to-copy.
    pub visible_row_texts: Vec<String>,
    /// Per-row copy metadata (gutter width, soft-wrap join mode, one-click copy payload).
    pub visible_row_meta: Vec<RowCopyMeta>,
    /// `◀ 2/3 ▶` branch badges from the most recent draw, by screen row.
    pub visible_badges: Vec<(usize, BranchBadge)>,
    /// Held-prompt seam row from the most recent draw: `(screen_row, user_block_idx)`.
    pub visible_seam: Option<(usize, usize)>,
    /// Mouse drag selection in screen coordinates: `(screen_row, col)`.
    pub selection_anchor: Option<(usize, u16)>,
    pub selection_head: Option<(usize, u16)>,
    /// Transient status-bar notice (e.g. "copied 42 chars"), expires after a few seconds.
    pub status_notice: Option<(String, Instant)>,

    pub overlay: Overlay,
    pub custom_title: Option<String>,
    /// Whether this terminal tab/window currently has focus (via `EnableFocusChange`).
    pub tab_focused: bool,
    /// The worker hibernated after its idle deadline; shown as a muted header badge only.
    pub hibernated: bool,
    /// Set in Observe Mode: a headless `zoe hook --run` worker owns the session and this TUI
    /// only renders its live stream (read-only).
    pub observing_headless: Option<crate::inbox::HeadlessMeta>,
    /// Set when a turn completes while the tab is unfocused; cleared on focus or user input.
    pub unseen_completion: bool,
    /// Set when a turn fails while the tab is unfocused; cleared on focus or user input.
    pub unseen_error: bool,
    /// Meaningful running descendants of this zoe process (polled ~1s, see `crate::procs`).
    pub subprocesses: Vec<SubprocessInfo>,
    /// Status-bar subprocess pill from the most recent draw: `(screen_row, col_start, col_end)`.
    pub procs_pill_span: Option<(usize, u16, u16)>,
    /// Input-rule `↓ N more lines` badge from the most recent draw: `(screen_row, col_start, col_end)`.
    pub jump_bottom_span: Option<(usize, u16, u16)>,
    /// Ask the event loop to re-scan subprocesses now (e.g. `/ps` opened, kill requested).
    pub procs_rescan: bool,
    /// `/ps` tab pills from the most recent draw: `(x, y, width, height, pid)`.
    pub procs_tab_rects: Vec<(u16, u16, u16, u16, u32)>,
    /// `/ps` popup outer area from the most recent draw: `(x, y, width, height)`.
    pub procs_popup_rect: Option<(u16, u16, u16, u16)>,
    /// `/ps` kill to perform (off the event loop) on the next scan.
    pub pending_kill: Option<u32>,
    /// Full-TTY operator shell escape (`!! <cmd>`, empty = interactive) for the event loop to
    /// run outside the sandbox. Only ever set from an Enter key press.
    pub pending_shell_cmd: Option<String>,
    /// Background operator shell command (`! <cmd>`), same rules as `pending_shell_cmd`.
    pub pending_bg_shell_cmd: Option<String>,
    /// `! <cmd>` jobs, oldest first.
    pub shell_jobs: Vec<ShellJob>,
    next_shell_job_id: u64,
    /// `Overlay::Shell` popup outer area from the most recent draw.
    pub shell_popup_rect: Option<Rect>,
    /// Spinner frame index for the animated tab title while `streaming` (Braille, every tick)
    /// or while background subprocesses run (quarter circle, every second tick).
    pub title_spinner: usize,
    pub new_build_available: bool,
    /// Set when the worker is ready to `exec` into a fresh process (`/reload`, `/mv`, `/cd`).
    pub reload_exit: Option<super::TuiExit>,
    /// True while a `/mv`, `/cd`, or bridge workspace move is executing in the worker.
    pub workspace_move_in_flight: bool,
    /// Rebuilt-binary watch consulted when a human prompt is submitted (`auto_reload`).
    pub binary_watch: Option<super::BinaryWatch>,
    /// True while a submitted prompt waits for its auto-reload preflight. Further input stays
    /// in the prompt box: anything queued now would be lost with this process image.
    pub auto_reload_in_flight: bool,
    /// True between sending `LoadRewindView` and the worker's answer; holds inbox dispatch.
    pub pending_rewind: bool,
    pub should_quit: bool,
    /// Machine-sent events waiting in `.zoe/inbox/new/` (see `crate::inbox`).
    pub inbox_pending: usize,
    /// `/inbox` request for the event loop (which owns the workspace path): `true` = clear.
    pub pending_inbox_cmd: Option<bool>,
    /// Delayed self-wake armed by the agent (`zoe wake`), at most one per session.
    pub pending_wake: Option<PendingWake>,
    /// Self-wake turns started since the last human prompt (see [`MAX_CONSECUTIVE_AUTO_WAKES`]).
    pub consecutive_auto_wakes: u32,

    /// Directory holding the session `.jsonl` / `.blobs` files (`None` for ephemeral sessions).
    pub sessions_dir: Option<PathBuf>,
    /// Older timeline entries not yet hydrated into `blocks` (oldest first).
    pub deferred_timeline: Vec<TimelineEntry>,
    /// Session that owns `deferred_timeline` (its blob refs resolve against this ID).
    pub deferred_owner: String,
    /// Next session up the rollover chain to load once `deferred_timeline` is exhausted.
    pub deferred_parent_session_id: Option<String>,
    /// Parent of the live session in the rollover chain.
    session_parent_id: Option<String>,
    /// Undone turns that can be stepped forward into.
    pub ahead_turns: usize,
    /// Inline rewind mode, when active.
    pub rewind: Option<InlineRewind>,
    /// Undone prompt last offered in the input box, withdrawn if it is redone unedited.
    pub rewind_prefill: Option<String>,
    /// `(block index, line offset)` to restore in `Manual` scroll mode on the next draw, so
    /// prepending history keeps the current view in place.
    pub scroll_pin: Option<(usize, usize)>,
    /// Per-block rendered-line cache (see `render::draw_conversation`).
    pub render_cache: ConversationCache,
}

impl AppState {
    pub fn new(
        model: String,
        session_id: String,
        workdir: String,
        proxy_port: u16,
        sandbox_active: bool,
        timeline: &[TimelineEntry],
    ) -> Self {
        let window_start = safe_split(
            timeline,
            timeline.len().saturating_sub(INITIAL_HYDRATE_ENTRIES),
        );
        let blocks = hydrate_owned(&timeline[window_start..], &session_id);
        let deferred_owner = session_id.clone();
        let initial_scroll = if blocks.is_empty() && window_start == 0 {
            ScrollMode::AnchorTurn { anchor_block: 0 }
        } else {
            ScrollMode::Bottom
        };

        let mut state = Self {
            profile: String::new(),
            model,
            session_id,
            workdir,
            proxy_port,
            sandbox_active,
            blocks,
            streaming: false,
            cancelling: false,
            total_usage: Usage::default(),
            last_input_tokens: 0,
            last_cached_tokens: 0,
            estimated_input_tokens: 0,
            effort: None,
            available_efforts: Vec::new(),
            slash_models: Vec::new(),
            slash_menu_selected: 0,
            slash_menu_dismissed: false,
            quota_info: None,
            keepwarm: KeepwarmState::Off,
            input: String::new(),
            cursor_byte: 0,
            focus: FocusMode::Input,
            selected_block: None,
            selected_code: None,
            code_pan_x: HashMap::new(),
            pending_reveal: None,
            scroll_mode: initial_scroll,
            scroll_top: 0,
            last_total_lines: 0,
            last_viewport_height: 20,
            last_input_width: 78,
            input_scroll_row: 0,
            prompt_history: Vec::new(),
            history_cursor: None,
            history_draft: None,
            queued_prompts: std::collections::VecDeque::new(),
            last_input_max_rows: 6,
            last_input_top_row: 0,
            visible_row_blocks: Vec::new(),
            visible_row_texts: Vec::new(),
            visible_row_meta: Vec::new(),
            visible_badges: Vec::new(),
            visible_seam: None,
            selection_anchor: None,
            selection_head: None,
            status_notice: None,
            overlay: Overlay::None,
            custom_title: None,
            tab_focused: true,
            hibernated: false,
            observing_headless: None,
            unseen_completion: false,
            unseen_error: false,
            subprocesses: Vec::new(),
            procs_pill_span: None,
            jump_bottom_span: None,
            procs_rescan: false,
            procs_tab_rects: Vec::new(),
            procs_popup_rect: None,
            pending_kill: None,
            pending_shell_cmd: None,
            pending_bg_shell_cmd: None,
            shell_jobs: Vec::new(),
            next_shell_job_id: 0,
            shell_popup_rect: None,
            title_spinner: 0,
            new_build_available: false,
            reload_exit: None,
            workspace_move_in_flight: false,
            binary_watch: None,
            auto_reload_in_flight: false,
            pending_rewind: false,
            should_quit: false,
            inbox_pending: 0,
            pending_inbox_cmd: None,
            pending_wake: None,
            consecutive_auto_wakes: 0,
            sessions_dir: None,
            deferred_timeline: timeline[..window_start].to_vec(),
            deferred_owner,
            deferred_parent_session_id: None,
            session_parent_id: None,
            ahead_turns: 0,
            rewind: None,
            rewind_prefill: None,
            scroll_pin: None,
            render_cache: ConversationCache::default(),
        };
        state.sync_load_earlier_banner();
        state
    }

    /// Attach on-disk history: enables lazy blob loads and `Load earlier history` across
    /// the `parent_session_id` rollover chain.
    pub fn attach_session_store(
        &mut self,
        sessions_dir: Option<PathBuf>,
        parent_session_id: Option<String>,
    ) {
        self.sessions_dir = sessions_dir;
        self.session_parent_id = parent_session_id.clone();
        self.deferred_parent_session_id = parent_session_id;
        self.sync_load_earlier_banner();
    }

    /// Show `timeline` of the live session instead of the current conversation.
    pub fn replace_timeline(&mut self, timeline: &[TimelineEntry]) {
        let start = safe_split(timeline, timeline.len().saturating_sub(INITIAL_HYDRATE_ENTRIES));
        self.blocks = hydrate_owned(&timeline[start..], &self.session_id);
        self.deferred_timeline = timeline[..start].to_vec();
        self.deferred_owner = self.session_id.clone();
        self.deferred_parent_session_id = self.session_parent_id.clone();
        self.selected_block = None;
        self.selected_code = None;
        self.code_pan_x.clear();
        self.pending_reveal = None;
        self.scroll_mode = ScrollMode::Bottom;
        self.scroll_pin = None;
        self.render_cache.clear();
        self.sync_load_earlier_banner();
    }

    /// Release idle-only memory (the conversation render cache); the next draw rebuilds it.
    pub fn trim_idle_caches(&mut self) {
        self.render_cache.release_memory();
    }

    /// The log rolled over into a child session: what is on screen now belongs to its parent,
    /// whose tree nodes cannot be checked out.
    pub fn session_rolled_over(&mut self, session_id: String) {
        self.exit_rewind();
        self.session_parent_id = Some(std::mem::replace(&mut self.session_id, session_id));
        self.ahead_turns = 0;
        for b in &mut self.blocks {
            if let Block::User { node_id, branch, .. } = b {
                (*node_id, *branch) = (None, None);
            }
        }
        strip_nodes(&mut self.deferred_timeline);
    }

    /// Replace the first `remove` blocks with `insert`, remapping every stored block index
    /// (selection, turn anchor, render cache) so the visible conversation does not jump.
    fn splice_front(&mut self, remove: usize, insert: Vec<Block>) {
        let remove = remove.min(self.blocks.len());
        let added = insert.len();
        let map = |i: usize| (i >= remove).then(|| i - remove + added);

        // Remember which block sits at the top of a manually scrolled view (from last frame).
        if self.scroll_mode == ScrollMode::Manual && self.scroll_pin.is_none() {
            let starts = &self.render_cache.block_starts;
            let top = starts.partition_point(|&s| s <= self.scroll_top);
            if let Some(b) = top.checked_sub(1) {
                self.scroll_pin = Some(match map(b) {
                    Some(nb) => (nb, self.scroll_top - starts[b]),
                    // The pinned block itself was removed: pin the first surviving block.
                    None => (added, 0),
                });
            }
        } else if let Some((b, off)) = self.scroll_pin {
            self.scroll_pin = Some(map(b).map_or((added, 0), |nb| (nb, off)));
        }

        self.blocks.splice(0..remove, insert);
        self.render_cache.splice_front(remove, added);
        self.selected_block = self.selected_block.and_then(map);
        let map_code = |(b, c): (usize, usize)| map(b).map(|nb| (nb, c));
        self.selected_code = self.selected_code.and_then(map_code);
        self.code_pan_x = std::mem::take(&mut self.code_pan_x)
            .into_iter()
            .filter_map(|(id, x)| map_code(id).map(|id| (id, x)))
            .collect();
        self.pending_reveal = self.pending_reveal.and_then(|t| match t {
            BrowseTarget::Block(b) => map(b).map(BrowseTarget::Block),
            BrowseTarget::Code(b, c) => map(b).map(|nb| BrowseTarget::Code(nb, c)),
        });
        if let ScrollMode::AnchorTurn { anchor_block } = &mut self.scroll_mode {
            *anchor_block = map(*anchor_block).unwrap_or(0);
        }

        // The new front may end with the collapsed hook prompt that owns the old first blocks.
        if let Some((b, _)) = self.scroll_pin
            && let Some(hook) = self.collapsed_hook_owner(b)
        {
            self.scroll_pin = Some((hook, 0));
        }
        self.unhide_selection();
    }

    /// The collapsed hook prompt whose turn hides block `idx`, if any.
    fn collapsed_hook_owner(&self, idx: usize) -> Option<usize> {
        if self.blocks.get(idx)?.is_turn_boundary() {
            return None;
        }
        let owner = self.blocks[..idx].iter().rposition(Block::is_turn_boundary)?;
        self.blocks[owner].is_collapsed_hook().then_some(owner)
    }

    /// Whether block `idx` is output of a collapsed hook turn, and so not on screen.
    pub fn is_hidden_by_collapsed_hook(&self, idx: usize) -> bool {
        self.collapsed_hook_owner(idx).is_some()
    }

    /// Move a selection hidden by a collapsed hook turn to that turn's prompt.
    fn unhide_selection(&mut self) {
        if let Some(target) = self.browse_target()
            && let Some(hook) = self.collapsed_hook_owner(target.block_idx())
        {
            (self.selected_block, self.selected_code) = (Some(hook), None);
        }
    }

    /// Ensure `blocks[0]` is a `LoadEarlier` banner iff older history remains.
    fn sync_load_earlier_banner(&mut self) {
        let want = (!self.deferred_timeline.is_empty() || self.deferred_parent_session_id.is_some())
            .then(|| Block::LoadEarlier {
                remaining_entries: self.deferred_timeline.len(),
                has_parent_session: self.deferred_parent_session_id.is_some(),
            });
        let has = matches!(self.blocks.first(), Some(Block::LoadEarlier { .. }));
        match (has, want) {
            (true, Some(banner)) => self.blocks[0] = banner,
            (false, Some(banner)) => self.splice_front(0, vec![banner]),
            (true, None) => self.splice_front(1, Vec::new()),
            (false, None) => {}
        }
    }

    /// Number of `Block::User` turns still in `deferred_timeline` (not yet hydrated), so
    /// turn numbers in the visible window stay absolute. Mirrors `hydrate_message`.
    pub fn turn_offset(&self) -> usize {
        self.deferred_timeline
            .iter()
            .filter_map(|e| match e {
                TimelineEntry::Message { message, .. } if message.role == Role::User => {
                    Some(message)
                }
                _ => None,
            })
            .flat_map(|m| &m.content)
            .filter(|b| matches!(b, ContentBlock::Text { text } if !text.is_empty()))
            .count()
    }

    /// Hydrate the next `LOAD_EARLIER_BATCH` older timeline entries in front of the current
    /// blocks, opening the parent session once this session's history is exhausted.
    /// Returns the number of conversation blocks inserted.
    pub fn load_earlier_history(&mut self) -> usize {
        if self.deferred_timeline.is_empty()
            && let Some(parent) = self.deferred_parent_session_id.take()
        {
            let opened = match self.sessions_dir.as_deref() {
                Some(dir) => Session::open_in_dir(dir, &parent),
                None => Err(anyhow::anyhow!("session has no on-disk history")),
            };
            match opened {
                Ok(Some(session)) => {
                    self.deferred_timeline = session.timeline();
                    strip_nodes(&mut self.deferred_timeline);
                    self.deferred_parent_session_id =
                        session.parent_session_id().map(str::to_string);
                    self.deferred_owner = parent;
                }
                Ok(None) => self.set_status_notice(format!("previous session {parent} not found")),
                Err(e) => self.set_status_notice(format!("cannot load previous session: {e:#}")),
            }
        }

        let len = self.deferred_timeline.len();
        let start = safe_split(&self.deferred_timeline, len.saturating_sub(LOAD_EARLIER_BATCH));
        let batch = self.deferred_timeline.split_off(start);
        let loaded = hydrate_owned(&batch, &self.deferred_owner);
        let inserted = loaded.len();

        let mut front = Vec::with_capacity(inserted + 1);
        if !self.deferred_timeline.is_empty() || self.deferred_parent_session_id.is_some() {
            front.push(Block::LoadEarlier {
                remaining_entries: self.deferred_timeline.len(),
                has_parent_session: self.deferred_parent_session_id.is_some(),
            });
        }
        let keep_banner_selected = !front.is_empty() && self.selected_block == Some(0);
        front.extend(loaded);
        let has_banner = matches!(self.blocks.first(), Some(Block::LoadEarlier { .. }));
        self.splice_front(usize::from(has_banner), front);
        if keep_banner_selected {
            // Keyboard users can keep pressing Enter on the banner to page further back.
            self.selected_block = Some(0);
        }
        inserted
    }

    /// Read cold blob-backed payloads of an expanded `Thinking` / `Tool` block from `.blobs`.
    pub fn ensure_block_hydrated(&mut self, idx: usize) {
        let dir = self.sessions_dir.as_deref();
        let sid = self.session_id.as_str();
        let mut changed = false;
        let mut fill = |s: &mut String, b: &Option<BlobRef>| {
            if let Some(bref) = b
                && s.is_empty()
            {
                *s = load_blob(dir, sid, bref);
                changed = true;
            }
        };
        match self.blocks.get_mut(idx) {
            Some(Block::Thinking {
                text,
                text_blob,
                expanded: true,
                ..
            }) => fill(text, text_blob),
            Some(Block::Tool {
                input,
                output,
                input_blob,
                output_blob,
                expanded: true,
                ..
            }) => {
                fill(input, input_blob);
                fill(output, output_blob);
            }
            _ => {}
        }
        if changed {
            self.render_cache.invalidate(idx);
        }
    }

    /// Release payload strings of every collapsed blob-backed block back to `.blobs`.
    pub fn evict_cold_payloads(&mut self) {
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            if !b.is_expanded() && b.release_payload() {
                self.render_cache.invalidate(idx);
            }
        }
    }

    fn last_divider_idx(&self) -> Option<usize> {
        self.blocks
            .iter()
            .rposition(|b| matches!(b, Block::Divider { .. }))
    }

    /// Expand (lazily loading cold payloads) or collapse block `idx`. Collapsing a
    /// blob-backed block that precedes the latest context boundary releases its payload.
    fn set_block_expanded(&mut self, idx: usize, value: bool) {
        let Some(b) = self.blocks.get_mut(idx) else {
            return;
        };
        if !b.is_collapsible() || b.is_expanded() == value {
            return;
        }
        b.set_expanded(value);
        if value {
            self.ensure_block_hydrated(idx);
        } else if self.last_divider_idx().is_some_and(|d| idx < d)
            && self.blocks[idx].release_payload()
        {
            self.render_cache.invalidate(idx);
        }
        self.unhide_selection();
    }

    /// Click / Enter on a block: toggle it, load earlier history for the banner, or open a
    /// shell job's output panel.
    pub fn toggle_block_at(&mut self, idx: usize) -> bool {
        match self.blocks.get(idx) {
            Some(Block::LoadEarlier { .. }) => {
                self.load_earlier_history();
                true
            }
            Some(&Block::ShellJob { job_id, .. }) => {
                let available = self.shell_job(job_id).is_some();
                if available {
                    self.overlay = Overlay::Shell(ShellModal::new(job_id));
                } else {
                    self.set_status_notice("shell output no longer in memory");
                }
                available
            }
            Some(b) if b.is_collapsible() => {
                let next = !b.is_expanded();
                self.set_block_expanded(idx, next);
                true
            }
            _ => false,
        }
    }

    pub fn toggle_selected(&mut self) -> bool {
        match self.browse_target() {
            Some(BrowseTarget::Block(idx)) => self.toggle_block_at(idx),
            Some(BrowseTarget::Code(b, c)) => self.toggle_code_wide((b, c)),
            None => false,
        }
    }

    /// Switch a code block between wrapping and unwrapped panning, in place.
    pub fn toggle_code_wide(&mut self, id: (usize, usize)) -> bool {
        if self.code_pan_x.remove(&id).is_none() {
            if self.render_cache.wide_code_source(id).is_none() {
                return false;
            }
            self.code_pan_x.insert(id, 0);
        }
        self.pending_reveal = Some(BrowseTarget::Code(id.0, id.1));
        true
    }

    /// Pan a code block by `delta` columns (clamped), unwrapping it first if needed. Returns
    /// `false` if it is not on record as wide.
    pub fn pan_code(&mut self, id: (usize, usize), delta: isize) -> bool {
        let Some(max) = self.render_cache.max_code_pan(id) else {
            return false;
        };
        let cur = self.code_pan_x.get(&id).copied();
        // The stored offset can exceed `max` after the window grew.
        let x = cur.unwrap_or(0).min(max).saturating_add_signed(delta).min(max);
        self.code_pan_x.insert(id, x);
        if cur.is_none() {
            self.pending_reveal = Some(BrowseTarget::Code(id.0, id.1));
        }
        true
    }

    /// Code block a horizontal swipe at screen `row` pans: the one under the pointer, else the
    /// Browse selection, else the first unwrapped one on screen.
    pub fn swipe_code_target(&self, row: usize) -> Option<(usize, usize)> {
        let is_wide = |id: &(usize, usize)| self.render_cache.wide_code_source(*id).is_some();
        let hovered = self.visible_row_meta.get(row).and_then(|m| m.code_block_id);
        let browsed = self.selected_code.filter(|_| self.focus == FocusMode::Browse);
        hovered.filter(is_wide).or(browsed.filter(is_wide)).or_else(|| {
            let mut visible = self.visible_row_meta.iter().filter_map(|m| m.code_block_id);
            visible.find(|id| self.code_pan_x.contains_key(id))
        })
    }

    /// The in-flight turn/command ended (finished, failed, or cancelled).
    pub fn stop_streaming(&mut self) {
        if self.streaming && !self.tab_focused && !self.cancelling {
            self.unseen_completion = true;
        }
        self.streaming = false;
        self.cancelling = false;
        self.title_spinner = 0;
    }

    /// The in-flight turn/command ended with an error: like [`Self::stop_streaming`], but an
    /// unfocused tab is flagged with `! ` instead of the `● ` completion dot.
    pub fn fail_streaming(&mut self) {
        let notify = self.streaming && !self.tab_focused && !self.cancelling;
        self.stop_streaming();
        if notify {
            self.unseen_error = true;
            self.unseen_completion = false;
        }
    }

    /// The operator is looking at this tab (focus gained or direct input).
    pub fn mark_seen(&mut self) {
        self.tab_focused = true;
        self.unseen_completion = false;
        self.unseen_error = false;
    }

    /// Whether any subprocess has run long enough ([`TAB_BG_MIN_SECS`]) to show in the tab.
    pub fn has_tab_background_work(&self) -> bool {
        is_tab_background_work(&self.subprocesses)
    }

    /// Replace the polled subprocess list; returns whether anything visible changed. The last
    /// background process older than [`TAB_BG_MIN_SECS`] exiting while idle and unfocused lights
    /// the `● ` completion dot.
    pub fn set_subprocesses(&mut self, procs: Vec<SubprocessInfo>) -> bool {
        if procs == self.subprocesses {
            return false;
        }
        let was_bg = self.has_tab_background_work();
        let now_bg = is_tab_background_work(&procs);
        if was_bg && !now_bg && !self.streaming && !self.tab_focused {
            self.unseen_completion = true;
        }
        if !now_bg && !self.streaming {
            self.title_spinner = 0;
        }
        self.subprocesses = procs;
        if let Overlay::Procs(m) = &mut self.overlay {
            m.sync(&self.subprocesses);
        }
        true
    }

    /// Plain (non-drag) left click while `/ps` is open, at screen `(row, col)`: clicking a tab
    /// pill switches to that process; clicking outside the popup closes the overlay.
    pub fn procs_click(&mut self, row: usize, col: u16) {
        let Overlay::Procs(modal) = &mut self.overlay else {
            return;
        };
        let (row, col) = (row.min(u16::MAX as usize) as u16, col);
        let inside = |(x, y, w, h): (u16, u16, u16, u16)| {
            col >= x && col < x.saturating_add(w) && row >= y && row < y.saturating_add(h)
        };
        if let Some(&(.., pid)) = self
            .procs_tab_rects
            .iter()
            .find(|&&(x, y, w, h, _)| inside((x, y, w, h)))
        {
            if modal.select_pid(&self.subprocesses, pid) {
                self.procs_rescan = true;
            }
            return;
        }
        if self.procs_popup_rect.is_some_and(|r| !inside(r)) {
            self.overlay = Overlay::None;
        }
    }

    /// Register a started `! <cmd>` job and append its conversation row. Returns the job ID.
    pub fn start_shell_job(&mut self, command: String, pid: Option<u32>) -> u64 {
        self.next_shell_job_id += 1;
        let id = self.next_shell_job_id;
        self.shell_jobs.push(ShellJob {
            id,
            pid,
            command: command.clone(),
            started_at: Instant::now(),
            finished_at: None,
            exit_desc: None,
            exit_ok: None,
            lines: Vec::new(),
            truncated_lines: 0,
        });
        self.set_status_notice(format!(
            "running $ {} (click row or /ps for output)",
            super::shell_cmd_preview(&command)
        ));
        self.blocks.push(Block::ShellJob {
            job_id: id,
            command,
            running: true,
            exit_desc: None,
            exit_ok: None,
        });
        if !self.streaming {
            self.scroll_mode = ScrollMode::Bottom;
        }
        id
    }

    pub fn shell_job(&self, id: u64) -> Option<&ShellJob> {
        self.shell_jobs.iter().find(|j| j.id == id)
    }

    /// Job shown by the open `Overlay::Shell`.
    pub fn visible_shell_job(&self) -> Option<&ShellJob> {
        match &self.overlay {
            Overlay::Shell(m) => self.shell_job(m.job_id),
            _ => None,
        }
    }

    /// Append job output; returns whether it is on screen.
    pub fn push_shell_output(&mut self, id: u64, lines: Vec<String>) -> bool {
        let Some(job) = self.shell_jobs.iter_mut().find(|j| j.id == id) else {
            return false;
        };
        let dropped = job.push_lines(lines);
        match &mut self.overlay {
            Overlay::Shell(m) if m.job_id == id => {
                if !m.follow {
                    // Keep roughly the same text in view (exact for unwrapped lines).
                    m.scroll = m.scroll.saturating_sub(dropped);
                }
                true
            }
            _ => false,
        }
    }

    /// Record a job's exit, updating its conversation row in place (`notice` is pushed only if
    /// the row is missing), and trim old history.
    pub fn finish_shell_job(&mut self, id: u64, desc: String, ok: bool, notice: String) {
        let Some(job) = self.shell_jobs.iter_mut().find(|j| j.id == id) else {
            return;
        };
        job.finished_at = Some(Instant::now());
        job.exit_desc = Some(desc.clone());
        job.exit_ok = Some(ok);
        self.set_status_notice(format!("shell: {desc}"));
        let finish = |blocks: &mut Vec<Block>| {
            let row = blocks.iter_mut().rev().find_map(|b| match b {
                Block::ShellJob { job_id, running, exit_desc, exit_ok, .. } if *job_id == id => {
                    Some((running, exit_desc, exit_ok))
                }
                _ => None,
            });
            let found = row.is_some();
            if let Some((running, exit_desc, exit_ok)) = row {
                *running = false;
                *exit_desc = Some(desc.clone());
                *exit_ok = Some(ok);
            }
            found
        };
        let mut found = finish(&mut self.blocks);
        if let Some(r) = &mut self.rewind {
            found = finish(r.saved_blocks_mut());
        }
        if !found {
            self.push_notice(notice, !ok);
        }

        let shown = self.visible_shell_job().map(|j| j.id);
        let finished = self.shell_jobs.iter().filter(|j| !j.is_running()).count();
        let mut excess = finished.saturating_sub(SHELL_JOB_HISTORY);
        self.shell_jobs.retain(|j| {
            let evict = excess > 0 && !j.is_running() && Some(j.id) != shown;
            excess -= evict as usize;
            !evict
        });
    }

    /// Plain (non-drag) left click while `Overlay::Shell` is open: outside the popup hides it.
    pub fn shell_click(&mut self, row: usize, col: u16) {
        let pos = ratatui::layout::Position::new(col, row.min(u16::MAX as usize) as u16);
        if self.shell_popup_rect.is_some_and(|r| !r.contains(pos)) {
            self.overlay = Overlay::None;
        }
    }

    /// Terminal `OSC 9;4` progress state, by the same priority as [`Self::terminal_title`].
    pub fn osc_progress(&self) -> OscProgressState {
        if self.streaming {
            OscProgressState::Busy
        } else if self.has_tab_background_work() {
            OscProgressState::Background
        } else if self.unseen_error {
            OscProgressState::Error
        } else {
            OscProgressState::Clear
        }
    }

    /// Request cancellation of the in-flight turn. Returns `false` (no-op) when nothing is
    /// streaming or a cancel is already pending.
    pub fn begin_cancel(&mut self) -> bool {
        if !self.streaming || self.cancelling {
            return false;
        }
        self.cancelling = true;
        self.push_notice("[cancelling] interrupting current turn… (press Ctrl+C again to quit)", false);
        true
    }

    /// The worker confirmed the turn was cancelled.
    pub fn turn_cancelled(&mut self) {
        self.stop_streaming();
        self.push_notice("[cancelled] turn interrupted", false);
    }

    pub fn is_rewinding(&self) -> bool {
        self.rewind.is_some()
    }

    /// Whether a queued inbox event may start a turn now without disturbing the operator:
    /// idle, nothing typed or queued, no popup or rewind open, and no reload / workspace move
    /// pending. Operator-queued prompts always go first.
    pub fn is_ready_for_inbox(&self) -> bool {
        self.queued_prompts.is_empty() && self.is_ready_for_queued_prompt() && self.input.is_empty()
    }

    /// Whether the next operator-queued prompt may be sent now: idle, no popup or rewind open,
    /// and no reload / workspace move pending. A half-typed follow-up does not block it.
    pub fn is_ready_for_queued_prompt(&self) -> bool {
        !self.streaming
            && matches!(self.overlay, Overlay::None)
            && !self.is_rewinding()
            && !self.pending_rewind
            && !self.should_quit
            && !self.workspace_move_in_flight
            && self.reload_exit.is_none()
    }

    /// Queue a follow-up prompt typed while a turn is streaming (blank prompts are ignored).
    pub fn enqueue_prompt(&mut self, prompt: String) {
        let trimmed = prompt.trim();
        if !trimmed.is_empty() {
            self.queued_prompts.push_back(trimmed.to_string());
        }
    }

    /// Pull the most recently queued prompt back into an empty input for editing.
    pub fn pop_queued_into_input(&mut self) -> bool {
        if !self.input.is_empty() {
            return false;
        }
        let Some(prompt) = self.queued_prompts.pop_back() else {
            return false;
        };
        self.set_input_from_queue(prompt);
        true
    }

    /// After an explicit cancel, move the oldest queued prompt into an empty input so it is
    /// never sent silently; the operator decides whether to resend it.
    pub fn restore_queued_on_cancel(&mut self) {
        if !self.input.is_empty() {
            return;
        }
        if let Some(prompt) = self.queued_prompts.pop_front() {
            self.set_input_from_queue(prompt);
        }
    }

    fn set_input_from_queue(&mut self, prompt: String) {
        self.input_edited();
        self.input = prompt;
        self.cursor_byte = self.input.len();
        self.input_scroll_row = 0;
    }

    /// Arm, replace, or cancel the session's self-wake for a `zoe wake` bridge call. All limits
    /// Validate a `POST /__zoe/wake` request and compute the next `pending_wake` state + response
    /// without mutating `self`, so a bridge caller that times out before receiving the reply
    /// never leaves an unacknowledged state change behind.
    pub fn prepare_wake_request(
        &self,
        req: WakeBridgeRequest,
    ) -> Result<(Option<PendingWake>, WakeBridgeResponse), String> {
        let (next_wake, message, fires_at_unix) = match req {
            WakeBridgeRequest::Cancel => {
                let msg = if self.pending_wake.is_some() {
                    "pending wake cancelled"
                } else {
                    "no wake was pending"
                };
                (None, msg.to_string(), None)
            }
            WakeBridgeRequest::Set { delay_secs, prompt } => {
                if !(MIN_WAKE_DELAY_SECS..=MAX_WAKE_DELAY_SECS).contains(&delay_secs) {
                    return Err(format!(
                        "wake delay must be between {MIN_WAKE_DELAY_SECS}s and 24h (got {delay_secs}s)"
                    ));
                }
                if prompt.len() > MAX_WAKE_PROMPT_BYTES {
                    return Err(format!(
                        "wake prompt is {} bytes (max {MAX_WAKE_PROMPT_BYTES})",
                        prompt.len()
                    ));
                }
                let prompt = prompt.trim();
                if prompt.is_empty() {
                    return Err("wake prompt is empty".to_string());
                }
                if self.consecutive_auto_wakes >= MAX_CONSECUTIVE_AUTO_WAKES {
                    return Err(format!(
                        "limit of {MAX_CONSECUTIVE_AUTO_WAKES} consecutive auto-wakes without human \
                         input reached; report the current status and wait for the operator"
                    ));
                }
                let fire_at_unix = crate::inbox::now_unix_ms() / 1000 + delay_secs;
                let replaced = self.pending_wake.is_some();
                let next = PendingWake {
                    fire_at: Instant::now() + Duration::from_secs(delay_secs),
                    fire_at_unix,
                    prompt: prompt.to_string(),
                    due: false,
                };
                let at = super::render::format_local_hhmm(fire_at_unix)
                    .map(|t| format!(" at {t}"))
                    .unwrap_or_default();
                let message = format!(
                    "wake armed{at} (in {delay_secs}s){}; end your turn now instead of sleeping or \
                     polling",
                    if replaced { ", replacing the previous one" } else { "" }
                );
                (Some(next), message, Some(fire_at_unix))
            }
        };
        Ok((
            next_wake,
            WakeBridgeResponse {
                ok: true,
                message,
                fires_at_unix,
                consecutive_auto_wakes: self.consecutive_auto_wakes,
                max_auto_wakes: MAX_CONSECUTIVE_AUTO_WAKES,
            },
        ))
    }

    /// Apply a `POST /__zoe/wake` request directly (tests).
    #[cfg(test)]
    pub fn handle_wake_request(
        &mut self,
        req: WakeBridgeRequest,
    ) -> Result<WakeBridgeResponse, String> {
        let (next, resp) = self.prepare_wake_request(req)?;
        self.pending_wake = next;
        Ok(resp)
    }

    /// Once a due wake may run without disturbing the operator, consume it, count it, and
    /// return its turn prompt (formatted like a host-delivered hook).
    pub fn take_ready_wake(&mut self) -> Option<String> {
        if !self.is_ready_for_inbox() {
            return None;
        }
        let now = Instant::now();
        let wake = self.pending_wake.take_if(|w| w.due || now >= w.fire_at)?;
        self.consecutive_auto_wakes += 1;
        let event = crate::inbox::HookEvent {
            protocol: crate::inbox::HOOK_PROTOCOL_VERSION,
            source: "self".into(),
            kind: "wake".into(),
            r#ref: Some(format!(
                "wake-{}/{MAX_CONSECUTIVE_AUTO_WAKES}",
                self.consecutive_auto_wakes
            )),
            title: Some(crate::inbox::preview_line(&wake.prompt)),
            ts_unix_ms: crate::inbox::now_unix_ms(),
            payload: wake.prompt,
        };
        Some(event.format_prompt(Some(WAKE_INSTRUCTION)))
    }

    /// A finished operator `/clear` drops the old context's wake along with its loop count.
    pub fn reset_wake(&mut self) {
        self.pending_wake = None;
        self.consecutive_auto_wakes = 0;
    }

    /// Start a turn the operator typed: human input resets the self-wake loop guard.
    pub fn push_human_turn(&mut self, prompt: String) {
        self.consecutive_auto_wakes = 0;
        self.push_user_turn(prompt);
    }

    pub fn push_user_turn(&mut self, prompt: String) {
        self.hibernated = false;
        self.record_prompt_history(&prompt);
        let anchor_block = self.blocks.len();
        let sent_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()
            .map(|d| d.as_secs());
        self.blocks.push(Block::user(prompt, sent_at));
        self.streaming = true;
        self.unseen_completion = false;
        self.unseen_error = false;
        self.title_spinner = 0;
        // Anchor viewport at the start of this turn so streaming NEVER drags user to the bottom.
        self.scroll_mode = ScrollMode::AnchorTurn { anchor_block };
    }

    /// Advance the tab-title spinner by one frame while streaming or background-busy.
    pub fn tick_title_spinner(&mut self) {
        if self.streaming || self.has_tab_background_work() {
            self.title_spinner = self.title_spinner.wrapping_add(1);
        }
    }

    /// Format the terminal tab/window title: `<workspace>[: <custom>] · zoe`, prefixed by
    /// priority with an animated Braille spinner while streaming, a slow `◐◓◑◒` spinner while
    /// background subprocesses run, `! ` for an unseen error, or `● ` for an unseen completion.
    /// Control characters are stripped so OSC title sequences can never be broken.
    pub fn terminal_title(&self) -> String {
        const SPINNER: &[char] = &['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
        const BACKGROUND: &[char] = &['◐', '◓', '◑', '◒'];
        let raw_ws = std::path::Path::new(&self.workdir)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.workdir);
        let ws = sanitize_title_fragment(raw_ws);
        let ws = if ws.is_empty() { "zoe" } else { ws.as_str() };
        let custom = self
            .custom_title
            .as_deref()
            .map(sanitize_title_fragment)
            .filter(|s| !s.is_empty());
        let base = match custom {
            Some(c) => format!("{ws}: {c} · zoe"),
            None => format!("{ws} · zoe"),
        };
        if self.streaming {
            let frame = SPINNER[self.title_spinner % SPINNER.len()];
            format!("{frame} {base}")
        } else if self.has_tab_background_work() {
            let frame = BACKGROUND[(self.title_spinner / 2) % BACKGROUND.len()];
            format!("{frame} {base}")
        } else if self.unseen_error {
            format!("! {base}")
        } else if self.unseen_completion {
            format!("● {base}")
        } else {
            base
        }
    }

    /// Append a context-boundary divider and reset the header's ctx/cache display.
    pub fn push_boundary(&mut self, kind: BoundaryKind, summary: Option<String>) {
        self.push_divider(Block::divider(kind, summary));
    }

    /// Divider for a live `/clear`: foldable brief, or a plain blank reset (`explicit_blank`
    /// marks `/clear --blank`).
    pub fn push_clear(&mut self, brief: Option<String>, explicit_blank: bool) {
        let divider = match brief {
            None if explicit_blank => Block::Divider {
                label: "fresh context (/clear --blank)".into(),
                summary: None,
                expanded: false,
            },
            brief => Block::divider(BoundaryKind::Clear, brief),
        };
        self.push_divider(divider);
    }

    /// Divider for a harness-triggered end-of-turn `/clear` with the 3-layer handoff
    /// (mirrors an auto-compaction: foldable via Ctrl+O, ctx display reset).
    pub fn push_auto_clear(&mut self, handoff: String) {
        self.push_divider(Block::Divider {
            label: format!("auto-cleared context with brief, {} chars", handoff.chars().count()),
            summary: Some(handoff),
            expanded: false,
        });
        self.set_status_notice("context auto-cleared with brief (Ctrl+O to view handoff)");
    }

    fn push_divider(&mut self, divider: Block) {
        self.blocks.push(divider);
        self.evict_cold_payloads();
        self.last_input_tokens = 0;
        self.last_cached_tokens = 0;
        if !self.streaming {
            self.scroll_mode = ScrollMode::Bottom;
        }
    }

    pub fn push_notice(&mut self, text: impl Into<String>, is_error: bool) {
        // The rewind mode only borrows the screen: log to the conversation behind it.
        let blocks = match &mut self.rewind {
            Some(r) => r.saved_blocks_mut(),
            None => &mut self.blocks,
        };
        blocks.push(Block::Notice {
            text: text.into(),
            is_error,
        });
    }

    pub fn apply_agent_event(&mut self, ev: AgentEvent) {
        match ev {
            AgentEvent::ThinkingDelta(delta) => {
                if let Some(Block::Thinking { text, .. }) = self.blocks.last_mut() {
                    text.push_str(&delta);
                } else {
                    self.blocks.push(Block::Thinking {
                        text: delta,
                        text_blob: None,
                        text_chars: None,
                        expanded: false,
                    });
                }
            }
            AgentEvent::TextDelta(delta) => {
                if let Some(Block::Assistant { text }) = self.blocks.last_mut() {
                    text.push_str(&delta);
                } else {
                    self.blocks.push(Block::Assistant { text: delta });
                }
            }
            AgentEvent::ToolStart {
                id,
                name,
                summary,
                input,
            } => {
                let pretty_input =
                    serde_json::to_string_pretty(&input).unwrap_or_else(|_| input.to_string());
                self.blocks.push(Block::Tool {
                    id,
                    name,
                    summary,
                    input: pretty_input,
                    output: String::new(),
                    done: false,
                    is_error: false,
                    snapshot_step: None,
                    diff_summary: None,
                    expanded: false,
                    input_blob: None,
                    output_blob: None,
                });
            }
            AgentEvent::ToolDone {
                id,
                is_error,
                output,
                snapshot_step,
                diff_summary,
                ..
            } => {
                if let Some(Block::Tool {
                    output: out,
                    done,
                    is_error: err,
                    snapshot_step: step,
                    diff_summary: diff,
                    ..
                }) = self
                    .blocks
                    .iter_mut()
                    .rev()
                    .find(|b| matches!(b, Block::Tool { id: tid, .. } if *tid == id))
                {
                    *out = output;
                    *done = true;
                    *err = is_error;
                    *step = snapshot_step;
                    *diff = diff_summary;
                }
            }
            AgentEvent::Usage(u) => {
                self.total_usage.input_tokens += u.input_tokens;
                self.total_usage.output_tokens += u.output_tokens;
                self.total_usage.cached_tokens += u.cached_tokens;
                self.last_input_tokens = u.input_tokens;
                self.last_cached_tokens = u.cached_tokens;
            }
            AgentEvent::ContextUsage { used, .. } => {
                self.last_input_tokens = used;
                self.last_cached_tokens = 0;
            }
            AgentEvent::QuotaInfo(q) => {
                self.quota_info = Some(q);
            }
            AgentEvent::Compacted { summary, auto } => {
                self.push_divider(Block::compact_divider(summary, auto));
                self.set_status_notice(if auto {
                    "context auto-compacted (Ctrl+O to view handoff)"
                } else {
                    "context compacted (Ctrl+O to view summary)"
                });
            }
            AgentEvent::Notice(msg) => {
                self.push_notice(msg.clone(), false);
                self.set_status_notice(msg);
            }
            AgentEvent::PromptRecorded { node_id: id, branch: b } => {
                self.ahead_turns = 0;
                if let Some(Block::User { node_id: node_id @ None, branch, .. }) =
                    self.blocks.iter_mut().rev().find(|b| matches!(b, Block::User { .. }))
                {
                    (*node_id, *branch) = (Some(id), b);
                }
            }
            AgentEvent::AvailableEfforts(efforts) => self.available_efforts = efforts,
            AgentEvent::TurnFinished => self.stop_streaming(),
        }
    }

    /// Compute the effective `scroll_top` given total laid-out lines, viewport height,
    /// and the starting visual line of each block.
    pub fn resolve_scroll(
        &mut self,
        total_lines: usize,
        viewport_height: usize,
        block_start_lines: &[usize],
    ) -> usize {
        let prev_total = self.last_total_lines;
        let prev_viewport = self.last_viewport_height;
        let was_at_bottom = prev_total > 0 && self.scroll_top + prev_viewport >= prev_total;
        if !self.streaming
            && matches!(self.scroll_mode, ScrollMode::AnchorTurn { .. })
            && was_at_bottom
            && total_lines == prev_total
            && viewport_height < prev_viewport
        {
            self.scroll_mode = ScrollMode::Bottom;
        }

        // A pin only applies to the frame right after a splice, and only in `Manual` mode.
        let pin = self.scroll_pin.take();
        self.last_total_lines = total_lines;
        self.last_viewport_height = viewport_height.max(1);
        let max_scroll = total_lines.saturating_sub(viewport_height);

        match self.scroll_mode {
            ScrollMode::Bottom => {
                self.scroll_top = max_scroll;
            }
            ScrollMode::Manual => {
                if let Some((b, off)) = pin
                    && let Some(&start) = block_start_lines.get(b)
                {
                    self.scroll_top = start + off;
                }
                self.scroll_top = self.scroll_top.min(max_scroll);
            }
            ScrollMode::AnchorTurn { anchor_block } => {
                let anchor_line = block_start_lines
                    .get(anchor_block)
                    .copied()
                    .unwrap_or(0);
                // Show as much of the current turn as fits WITHOUT ever scrolling past `anchor_line`.
                // If total_lines fits within `anchor_line + viewport_height`, keep bottom visible
                // up to `max_scroll`, capped tightly at `anchor_line`!
                let target = max_scroll.min(anchor_line);
                self.scroll_top = target;
            }
        }
        self.scroll_top
    }

    pub fn lines_below_viewport(&self) -> usize {
        let bottom = self.scroll_top + self.last_viewport_height;
        self.last_total_lines.saturating_sub(bottom)
    }

    pub fn scroll_by(&mut self, delta: isize) {
        let max_scroll = self.last_total_lines.saturating_sub(self.last_viewport_height);
        let next = if delta < 0 {
            self.scroll_top.saturating_sub(delta.unsigned_abs())
        } else {
            (self.scroll_top + delta as usize).min(max_scroll)
        };
        self.scroll_top = next;
        self.scroll_mode = if delta > 0 && next >= max_scroll {
            ScrollMode::Bottom
        } else {
            ScrollMode::Manual
        };
    }

    /// Scroll so `blocks[idx]` starts at the top of the viewport (e.g. held-prompt seam click).
    pub fn scroll_to_block(&mut self, idx: usize) {
        if let Some(&start) = self.render_cache.block_starts.get(idx) {
            self.scroll_top = start;
            self.scroll_mode = ScrollMode::Manual;
            self.scroll_pin = None;
        }
    }

    /// Scroll the least needed to show rows `row..row + count` (at least the first), clear of
    /// the held prompt at the top. Returns the resulting `scroll_top`.
    pub fn reveal_rows(&mut self, row: usize, count: usize) -> usize {
        /// Max rows of the held prompt and its seam.
        const HELD_ROWS: usize = 4;
        let height = self.last_viewport_height;
        let top = row.saturating_sub(HELD_ROWS.min(height / 2));
        let max_scroll = self.last_total_lines.saturating_sub(height);
        let next = self.scroll_top.max((row + count).saturating_sub(height)).min(top).min(max_scroll);
        if next != self.scroll_top {
            self.scroll_top = next;
            self.scroll_mode = ScrollMode::Manual;
        }
        next
    }

    pub fn jump_bottom(&mut self) {
        self.scroll_mode = ScrollMode::Bottom;
        self.scroll_top = self.last_total_lines.saturating_sub(self.last_viewport_height);
    }

    pub fn toggle_latest_collapsible(&mut self) {
        let latest = (0..self.blocks.len())
            .rev()
            .find(|&i| self.blocks[i].is_collapsible() && !self.is_hidden_by_collapsed_hook(i));
        if let Some(idx) = latest {
            self.toggle_block_at(idx);
        }
    }

    pub fn set_all_expanded(&mut self, expanded: bool) {
        for idx in 0..self.blocks.len() {
            self.set_block_expanded(idx, expanded);
        }
    }

    pub fn browse_target(&self) -> Option<BrowseTarget> {
        match self.selected_code {
            Some((b, c)) => Some(BrowseTarget::Code(b, c)),
            None => self.selected_block.map(BrowseTarget::Block),
        }
    }

    /// Everything Browse mode can select, in visual order.
    pub fn browse_targets(&self) -> Vec<BrowseTarget> {
        let mut out = Vec::new();
        // Running form of `is_hidden_by_collapsed_hook`.
        let mut in_collapsed_hook = false;
        for (idx, b) in self.blocks.iter().enumerate() {
            if b.is_turn_boundary() {
                in_collapsed_hook = b.is_collapsed_hook();
            } else if in_collapsed_hook {
                continue;
            }
            if b.is_selectable() {
                out.push(BrowseTarget::Block(idx));
            } else if matches!(b, Block::Assistant { .. }) {
                let code = self.render_cache.wide_code_blocks(idx);
                out.extend(code.map(|(c, _)| BrowseTarget::Code(idx, c)));
            }
        }
        out
    }

    fn select_target(&mut self, target: Option<BrowseTarget>) {
        (self.selected_block, self.selected_code) = match target {
            Some(BrowseTarget::Block(idx)) => (Some(idx), None),
            Some(BrowseTarget::Code(b, c)) => (None, Some((b, c))),
            None => (None, None),
        };
        self.pending_reveal = target;
    }

    pub fn select_next_target(&mut self, backwards: bool) {
        let targets = self.browse_targets();
        let (first, last) = (targets.first(), targets.last());
        // The current target may be gone (e.g. its code fits after a resize).
        let next = match self.browse_target().map(BrowseTarget::order) {
            None if backwards => last,
            None => first,
            Some(cur) if backwards => targets.iter().rfind(|t| t.order() < cur).or(first),
            Some(cur) => targets.iter().find(|t| t.order() > cur).or(last),
        };
        self.select_target(next.copied());
    }

    /// Switch between typing and Browse mode, which starts at the latest target if nothing
    /// (still) selectable is selected.
    pub fn toggle_browse(&mut self) {
        if self.focus == FocusMode::Browse {
            self.focus = FocusMode::Input;
            return;
        }
        self.focus = FocusMode::Browse;
        let targets = self.browse_targets();
        let current = self.browse_target().filter(|t| targets.contains(t));
        self.select_target(current.or(targets.last().copied()));
    }

    /// Any edit re-opens a dismissed slash palette and resets its highlight.
    fn input_edited(&mut self) {
        self.slash_menu_dismissed = false;
        self.slash_menu_selected = 0;
        // Editing (or submitting) a recalled prompt detaches from history navigation.
        self.history_cursor = None;
        self.history_draft = None;
    }

    /// Replace prompt history with previously sent prompts (e.g. from the session log),
    /// trimming, collapsing consecutive duplicates, and keeping the newest entries.
    pub fn seed_prompt_history(&mut self, prompts: Vec<String>) {
        self.prompt_history.clear();
        for p in prompts {
            self.record_prompt_history(&p);
        }
    }

    /// Append a sent prompt to history unless it is empty or repeats the newest entry.
    pub fn record_prompt_history(&mut self, prompt: &str) {
        let text = prompt.trim();
        if text.is_empty() || self.prompt_history.last().map(String::as_str) == Some(text) {
            return;
        }
        self.prompt_history.push(text.to_string());
        if self.prompt_history.len() > PROMPT_HISTORY_CAP {
            let excess = self.prompt_history.len() - PROMPT_HISTORY_CAP;
            self.prompt_history.drain(..excess);
            // Keep an in-progress browse pointing at the same entry.
            self.history_cursor = self.history_cursor.and_then(|i| i.checked_sub(excess));
        }
    }

    /// Show history entry `idx` in the prompt without marking it as an edit.
    fn recall_history(&mut self, idx: usize) {
        self.history_cursor = Some(idx);
        self.input = self.prompt_history[idx].clone();
        self.slash_menu_selected = 0;
        self.input_scroll_row = 0;
    }

    /// Replace the whole input (palette completion), cursor at the end.
    pub fn set_input(&mut self, text: &str) {
        self.input = text.to_string();
        self.cursor_byte = self.input.len();
        self.input_edited();
    }

    /// Replace the input with `text` for the operator to review, focused with the cursor at
    /// the end. Sanitized like a paste: control characters are invisible in the input box, so
    /// they must not survive into something the operator approves by sight.
    pub fn prefill_input(&mut self, text: String) {
        self.take_input();
        self.paste_text(&text);
        self.clear_selection();
        self.focus = FocusMode::Input;
    }

    /// Inline slash palette for the current input: commands, `/model ` targets, or
    /// `/effort ` levels. `None` when hidden or nothing matches.
    pub fn active_slash_menu(&self) -> Option<SlashMenu> {
        if self.focus != FocusMode::Input
            || self.rewind.is_some()
            || !matches!(self.overlay, Overlay::None)
            || self.slash_menu_dismissed
            || self.input.contains('\n')
            || !self.input.starts_with('/')
        {
            return None;
        }
        let arg_of = |prefix: &str| {
            self.input
                .strip_prefix(prefix)
                .filter(|rest| !rest.contains(char::is_whitespace))
        };
        let menu = if !self.input.contains(char::is_whitespace) {
            let q = &self.input[1..];
            let mut items: Vec<SlashMenuItem> = rank_matches(SLASH_COMMANDS, q, |c| {
                (vec![c.name[1..].to_string()], vec![c.name.to_string(), c.description.to_string()])
            })
            .into_iter()
            .map(|c| SlashMenuItem {
                insert: if c.args_hint.is_empty() {
                    c.name.to_string()
                } else {
                    format!("{} ", c.name)
                },
                display: c.name.to_string(),
                hint: if c.name == "/reload" && self.new_build_available {
                    "↑ new build".to_string()
                } else {
                    c.args_hint.to_string()
                },
                description: c.description.to_string(),
                execute_on_enter: !c.requires_arg,
            })
            .collect();
            if q.is_empty()
                && self.new_build_available
                && let Some(pos) = items.iter().position(|it| it.display == "/reload")
            {
                let reload = items.remove(pos);
                items.insert(0, reload);
            }
            SlashMenu { title: "commands", items }
        } else if let Some(q) = arg_of("/model ") {
            let items = rank_matches(&self.slash_models, q, |m| {
                (vec![m.target.clone(), m.label.clone()], Vec::new())
            })
            .into_iter()
            .map(|m| SlashMenuItem {
                insert: format!("/model {}", m.target),
                display: m.target.clone(),
                hint: String::new(),
                description: m.label.clone(),
                execute_on_enter: true,
            })
            .collect();
            SlashMenu { title: "models", items }
        } else if let Some(q) = arg_of("/effort ") {
            let items = rank_matches(&self.available_efforts, q, |l| (vec![l.clone()], Vec::new()))
                .into_iter()
                .map(|level| SlashMenuItem {
                    insert: format!("/effort {level}"),
                    display: level.clone(),
                    hint: String::new(),
                    description: if self.effort.as_deref() == Some(level.as_str()) {
                        "(current)".to_string()
                    } else {
                        String::new()
                    },
                    execute_on_enter: true,
                })
                .collect();
            SlashMenu { title: "effort", items }
        } else {
            return None;
        };
        (!menu.items.is_empty()).then_some(menu)
    }

    pub fn insert_char(&mut self, ch: char) {
        self.input_edited();
        self.input.insert(self.cursor_byte, ch);
        self.cursor_byte += ch.len_utf8();
    }

    /// Insert pasted text at the cursor, normalizing CRLF/CR to LF and dropping
    /// control characters other than newline and tab.
    pub fn paste_text(&mut self, text: &str) {
        self.input_edited();
        let mut kept = String::with_capacity(text.len());
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\r' {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                kept.push('\n');
            } else if c == '\n' || c == '\t' || !c.is_control() {
                kept.push(c);
            }
        }
        if kept.is_empty() {
            return;
        }
        let pos = self.cursor_byte.min(self.input.len());
        self.input.insert_str(pos, &kept);
        self.cursor_byte = pos + kept.len();
    }

    pub fn backspace(&mut self) {
        if self.pop_queued_into_input() {
            return;
        }
        self.input_edited();
        if self.cursor_byte == 0 {
            return;
        }
        let prev = prev_grapheme_boundary(&self.input, self.cursor_byte);
        self.input.drain(prev..self.cursor_byte);
        self.cursor_byte = prev;
    }

    pub fn delete_forward(&mut self) {
        self.input_edited();
        if self.cursor_byte >= self.input.len() {
            return;
        }
        let next = next_grapheme_boundary(&self.input, self.cursor_byte);
        self.input.drain(self.cursor_byte..next);
    }

    pub fn move_cursor_left(&mut self) {
        self.cursor_byte = prev_grapheme_boundary(&self.input, self.cursor_byte);
    }

    pub fn move_cursor_right(&mut self) {
        self.cursor_byte = next_grapheme_boundary(&self.input, self.cursor_byte);
    }

    pub fn move_cursor_home(&mut self) {
        let prefix = &self.input[..self.cursor_byte.min(self.input.len())];
        self.cursor_byte = prefix.rfind('\n').map_or(0, |i| i + 1);
    }

    pub fn move_cursor_end(&mut self) {
        let pos = self.cursor_byte.min(self.input.len());
        self.cursor_byte = self.input[pos..]
            .find('\n')
            .map_or(self.input.len(), |rel| pos + rel);
    }

    pub fn kill_to_start(&mut self) {
        self.input_edited();
        let pos = self.cursor_byte.min(self.input.len());
        let line_start = self.input[..pos].rfind('\n').map_or(0, |i| i + 1);
        if line_start < pos {
            self.input.drain(line_start..pos);
            self.cursor_byte = line_start;
        }
    }

    pub fn kill_to_end(&mut self) {
        self.input_edited();
        let pos = self.cursor_byte.min(self.input.len());
        let line_end = self.input[pos..]
            .find('\n')
            .map_or(self.input.len(), |rel| pos + rel);
        if pos < line_end {
            self.input.drain(pos..line_end);
        }
    }

    pub fn move_word_left(&mut self) {
        let pos = self.cursor_byte.min(self.input.len());
        self.cursor_byte = prev_word_boundary(&self.input, pos);
    }

    pub fn move_word_right(&mut self) {
        let pos = self.cursor_byte.min(self.input.len());
        self.cursor_byte = next_word_boundary(&self.input, pos);
    }

    pub fn kill_word_back(&mut self) {
        self.input_edited();
        let pos = self.cursor_byte.min(self.input.len());
        if pos == 0 {
            return;
        }
        let cut = prev_word_boundary(&self.input, pos);
        self.input.drain(cut..pos);
        self.cursor_byte = cut;
    }

    pub fn kill_word_forward(&mut self) {
        self.input_edited();
        let pos = self.cursor_byte.min(self.input.len());
        if pos >= self.input.len() {
            return;
        }
        let end = next_word_boundary(&self.input, pos);
        self.input.drain(pos..end);
    }

    /// Move up one prompt row; on the top row, step back through prompt history.
    pub fn move_cursor_up(&mut self) {
        if self.history_cursor.is_none() && self.pop_queued_into_input() {
            return;
        }
        let layout = compute_input_layout(&self.input, self.cursor_byte, self.last_input_width, usize::MAX, 0);
        if layout.abs_cursor_row > 0 {
            let target_row = &layout.all_rows[layout.abs_cursor_row - 1];
            self.cursor_byte = byte_offset_for_col(&self.input, target_row, layout.cursor_col);
            return;
        }
        if self.prompt_history.is_empty() {
            return;
        }
        let idx = match self.history_cursor {
            None => {
                self.history_draft = Some(std::mem::take(&mut self.input));
                self.prompt_history.len() - 1
            }
            Some(0) => return,
            Some(i) => i - 1,
        };
        self.recall_history(idx);
        // Single row: cursor at the end for editing. Multi-row: stay on row 0 so the next
        // Up keeps stepping through history instead of walking up the recalled prompt.
        let single_row = !self.input.contains('\n')
            && compute_input_layout(&self.input, 0, self.last_input_width, usize::MAX, 0).all_rows.len() == 1;
        self.cursor_byte = if single_row { self.input.len() } else { 0 };
    }

    /// Move down one prompt row; on the bottom row, step forward through prompt history,
    /// restoring the saved draft past the newest entry.
    pub fn move_cursor_down(&mut self) {
        let layout = compute_input_layout(&self.input, self.cursor_byte, self.last_input_width, usize::MAX, 0);
        if layout.abs_cursor_row + 1 < layout.all_rows.len() {
            let target_row = &layout.all_rows[layout.abs_cursor_row + 1];
            self.cursor_byte = byte_offset_for_col(&self.input, target_row, layout.cursor_col);
            return;
        }
        let Some(idx) = self.history_cursor else {
            return;
        };
        if idx + 1 < self.prompt_history.len() {
            self.recall_history(idx + 1);
        } else {
            self.history_cursor = None;
            self.input = self.history_draft.take().unwrap_or_default();
            self.slash_menu_selected = 0;
            self.input_scroll_row = 0;
        }
        // Bottom row, so the next Down keeps stepping forward.
        self.cursor_byte = self.input.len();
    }

    pub fn take_input(&mut self) -> String {
        self.input_edited();
        self.cursor_byte = 0;
        self.input_scroll_row = 0;
        std::mem::take(&mut self.input)
    }

    /// Place the input cursor at the clicked screen position if it falls inside the prompt box.
    pub fn click_input_at(&mut self, screen_row: usize, col: u16) -> bool {
        if self.last_input_top_row == 0 || screen_row <= self.last_input_top_row {
            return false;
        }
        let rel_row = screen_row - self.last_input_top_row - 1;
        let layout = compute_input_layout(
            &self.input,
            self.cursor_byte,
            self.last_input_width,
            self.last_input_max_rows.max(1),
            self.input_scroll_row,
        );
        let Some(row) = layout.visible_rows.get(rel_row) else {
            return false;
        };
        // Input text starts after the left margin and the `❯ ` marker.
        let inner_col = col.saturating_sub((super::render::LEFT + super::render::INDENT) as u16);
        self.cursor_byte = byte_offset_for_col(&self.input, row, inner_col);
        self.focus = FocusMode::Input;
        true
    }

    /// Scroll the prompt viewport by `delta` rows (mouse wheel over the input box), dragging
    /// the cursor along just enough to stay visible. Returns `false` when the input fits
    /// entirely, so the caller can fall back to scrolling the conversation.
    pub fn scroll_input_by(&mut self, delta: isize) -> bool {
        let max_vis = self.last_input_max_rows.max(1);
        let layout = compute_input_layout(
            &self.input,
            self.cursor_byte,
            self.last_input_width,
            max_vis,
            self.input_scroll_row,
        );
        if layout.all_rows.len() <= max_vis {
            return false;
        }
        let max_scroll = layout.all_rows.len() - max_vis;
        let new_scroll =
            (layout.scroll_row as isize + delta).clamp(0, max_scroll as isize) as usize;
        self.input_scroll_row = new_scroll;
        let target = if layout.abs_cursor_row < new_scroll {
            Some(new_scroll)
        } else if layout.abs_cursor_row >= new_scroll + max_vis {
            Some(new_scroll + max_vis - 1)
        } else {
            None
        };
        if let Some(t) = target {
            self.cursor_byte = byte_offset_for_col(&self.input, &layout.all_rows[t], layout.cursor_col);
        }
        true
    }

    pub fn set_status_notice(&mut self, msg: impl Into<String>) {
        self.status_notice = Some((msg.into(), Instant::now()));
    }

    pub fn active_status_notice(&self) -> Option<&str> {
        self.status_notice.as_ref().and_then(|(msg, ts)| {
            if ts.elapsed() < Duration::from_secs(3) {
                Some(msg.as_str())
            } else {
                None
            }
        })
    }

    pub fn clear_selection(&mut self) {
        self.selection_anchor = None;
        self.selection_head = None;
    }

    /// Returns normalized `((start_row, start_col), (end_row, end_col))` if a non-empty drag exists.
    pub fn selection_bounds(&self) -> Option<((usize, u16), (usize, u16))> {
        let a = self.selection_anchor?;
        let b = self.selection_head?;
        if a == b {
            return None;
        }
        if a <= b {
            Some((a, b))
        } else {
            Some((b, a))
        }
    }

    /// Extract plain text covered by the current drag selection from `visible_row_texts`,
    /// automatically stripping decorative left gutters (`│ `, `in│ `, `out│ `) and rejoining
    /// soft-wrapped visual rows back into unbroken logical lines.
    pub fn extract_selected_text(&self) -> Option<String> {
        let ((r0, c0), (r1, c1)) = self.selection_bounds()?;
        if self.visible_row_texts.is_empty() {
            return None;
        }
        let max_row = self.visible_row_texts.len().saturating_sub(1);
        let start_row = r0.min(max_row);
        let end_row = r1.min(max_row);

        let mut out = String::new();
        let mut emitted = false;
        for row in start_row..=end_row {
            let line = self.visible_row_texts.get(row).map(String::as_str).unwrap_or("");
            let meta = self.visible_row_meta.get(row);
            // Multi-row drags skip decorative rules; a single-row drag along one is deliberate.
            if start_row != end_row && meta.is_some_and(|m| m.skip_copy) {
                continue;
            }
            let gutter = meta.map_or(0, |m| m.gutter_cols);
            let wrap_join = meta.map_or(WrapJoin::Newline, |m| m.wrap_join);

            let col_start = if row == start_row {
                let c = c0 as usize;
                if gutter > 0 && c < gutter { gutter } else { c }
            } else {
                gutter
            };
            let mut col_end = if row == end_row { c1 as usize } else { usize::MAX };
            if let Some(tail) = meta.map(|m| m.tail_cols).filter(|&t| t > 0) {
                col_end = col_end.min(display_cols(line).saturating_sub(tail + 1));
            }

            let next_is_soft = row < end_row
                && self
                    .visible_row_meta
                    .get(row + 1)
                    .is_some_and(|m| !m.skip_copy && m.wrap_join != WrapJoin::Newline);

            let slice = slice_by_display_cols(line, col_start, col_end);
            let piece = if next_is_soft {
                slice.as_str()
            } else {
                slice.trim_end()
            };

            if emitted {
                match wrap_join {
                    WrapJoin::Newline => out.push('\n'),
                    WrapJoin::Direct => {}
                    WrapJoin::Space => out.push(' '),
                }
            }
            out.push_str(piece);
            emitted = true;
        }

        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputRow {
    pub start: usize,
    pub end: usize,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct InputLayout {
    pub all_rows: Vec<InputRow>,
    pub visible_rows: Vec<InputRow>,
    pub scroll_row: usize,
    pub abs_cursor_row: usize,
    /// Cursor column in terminal display cells (0-based, CJK-aware).
    pub cursor_col: u16,
    /// Cursor row relative to `visible_rows` (0-based).
    pub cursor_row_in_view: u16,
}

fn grapheme_display_width(g: &str) -> usize {
    if g == "\t" {
        1
    } else {
        UnicodeWidthStr::width(g)
    }
}

/// Soft-wrap `text` into display rows of at most `width` terminal cells using grapheme
/// clusters and `unicode-width`, and compute the exact `(col, row)` cell for `cursor_byte`.
pub fn compute_input_layout(
    text: &str,
    cursor_byte: usize,
    width: u16,
    max_visible_rows: usize,
    prev_scroll_row: usize,
) -> InputLayout {
    let w_limit = (width as usize).max(1);
    let cursor_byte = cursor_byte.min(text.len());
    let mut all_rows: Vec<InputRow> = Vec::new();
    let mut abs_cursor_row = 0usize;
    let mut cursor_col = 0usize;
    let mut cursor_placed = false;

    let mut line_start = 0usize;
    for logical in text.split('\n') {
        let line_end = line_start + logical.len();
        // Word-wrap the logical line without eliding spaces, so rows stay a contiguous
        // partition of its bytes and drag-copy joins them back with `WrapJoin::Direct`.
        let graphemes: Vec<(usize, &str)> = logical.grapheme_indices(true).collect();
        let units: Vec<(char, usize)> = graphemes
            .iter()
            .map(|(_, g)| (g.chars().next().unwrap_or(' '), grapheme_display_width(g)))
            .collect();
        let first_row = all_rows.len();
        for wr in super::markdown::word_wrap_rows(&units, w_limit, w_limit, false) {
            let byte_at = |u: usize| graphemes.get(u).map_or(line_end, |(off, _)| line_start + off);
            let text: String = graphemes[wr.start..wr.end]
                .iter()
                .map(|(_, g)| if *g == "\t" { " " } else { *g })
                .collect();
            all_rows.push(InputRow {
                start: byte_at(wr.start),
                end: byte_at(wr.end),
                text,
            });
        }

        if !cursor_placed && cursor_byte <= line_end {
            // A cursor on a row boundary belongs to the start of the later row.
            let r = (first_row..all_rows.len())
                .rev()
                .find(|&r| all_rows[r].start <= cursor_byte)
                .unwrap_or(first_row);
            let row = &all_rows[r];
            let col: usize = text[row.start..row.end]
                .grapheme_indices(true)
                .take_while(|(off, _)| row.start + off < cursor_byte)
                .map(|(_, g)| grapheme_display_width(g))
                .sum();
            if cursor_byte == line_end && col >= w_limit {
                // Row is completely full: place the cursor at col 0 of a fresh visual row
                // so the hardware cursor sits where the next typed character will appear.
                all_rows.push(InputRow {
                    start: line_end,
                    end: line_end,
                    text: String::new(),
                });
                abs_cursor_row = all_rows.len() - 1;
                cursor_col = 0;
            } else {
                abs_cursor_row = r;
                cursor_col = col;
            }
            cursor_placed = true;
        }

        line_start = line_end + 1; // skip '\n'
    }

    if all_rows.is_empty() {
        all_rows.push(InputRow {
            start: 0,
            end: 0,
            text: String::new(),
        });
    }

    let max_vis = max_visible_rows.max(1);
    // Sticky viewport: keep the previous scroll offset and only move it when the cursor
    // would leave the visible window, so stepping up one row does not hide the row below.
    let max_scroll = all_rows.len().saturating_sub(max_vis);
    let mut scroll_row = prev_scroll_row.min(max_scroll);
    if abs_cursor_row < scroll_row {
        scroll_row = abs_cursor_row;
    } else if abs_cursor_row >= scroll_row + max_vis {
        scroll_row = abs_cursor_row + 1 - max_vis;
    }
    let scroll_row = scroll_row.min(max_scroll);
    let end_vis = (scroll_row + max_vis).min(all_rows.len());
    let visible_rows = all_rows[scroll_row..end_vis].to_vec();
    let cursor_row_in_view = abs_cursor_row.saturating_sub(scroll_row) as u16;

    InputLayout {
        all_rows,
        visible_rows,
        scroll_row,
        abs_cursor_row,
        // `w_limit` itself is reachable only on a hanging wrap-boundary space, which renders
        // inside the input box's right margin.
        cursor_col: cursor_col.min(w_limit) as u16,
        cursor_row_in_view,
    }
}

fn byte_offset_for_col(text: &str, row: &InputRow, target_col: u16) -> usize {
    let slice = &text[row.start..row.end];
    let mut col = 0usize;
    let target = target_col as usize;
    let mut last_off = None;
    for (rel_off, g) in slice.grapheme_indices(true) {
        let gw = grapheme_display_width(g);
        if col + gw > target {
            return row.start + rel_off;
        }
        col += gw;
        last_off = Some(row.start + rel_off);
    }
    // Past the end of a soft-wrapped row, `row.end` would render at col 0 of the *next*
    // row; land on the row's last grapheme instead so clicks and Up/Down stay on this row.
    let soft_wrapped = row.end < text.len() && text.as_bytes()[row.end] != b'\n';
    match last_off {
        Some(off) if soft_wrapped => off,
        _ => row.end,
    }
}

pub fn slice_by_display_cols(line: &str, col_start: usize, col_end_inclusive: usize) -> String {
    let mut out = String::new();
    let mut col = 0usize;
    for g in line.graphemes(true) {
        let gw = grapheme_display_width(g);
        let g_end = col + gw.saturating_sub(1);
        if col > col_end_inclusive {
            break;
        }
        if g_end >= col_start {
            out.push_str(g);
        }
        col += gw;
    }
    out
}

fn prev_grapheme_boundary(s: &str, idx: usize) -> usize {
    let idx = idx.min(s.len());
    if idx == 0 {
        return 0;
    }
    s[..idx]
        .grapheme_indices(true)
        .next_back()
        .map_or(0, |(i, _)| i)
}

fn next_grapheme_boundary(s: &str, idx: usize) -> usize {
    let idx = idx.min(s.len());
    if idx >= s.len() {
        return s.len();
    }
    s[idx..]
        .grapheme_indices(true)
        .nth(1)
        .map_or(s.len(), |(rel, _)| idx + rel)
}

fn prev_word_boundary(s: &str, idx: usize) -> usize {
    let pos = idx.min(s.len());
    if pos == 0 {
        return 0;
    }
    if s.as_bytes()[pos - 1] == b'\n' {
        return pos - 1;
    }
    let line_start = s[..pos].rfind('\n').map_or(0, |i| i + 1);
    let line_end = s[pos..].find('\n').map_or(s.len(), |rel| pos + rel);
    let line = &s[line_start..line_end];
    let rel_pos = pos - line_start;
    let tokens = tokenize_line_words(line);

    let mut i = tokens.len();
    for (idx_tok, &(start, end)) in tokens.iter().enumerate() {
        if rel_pos <= end {
            if rel_pos > start {
                // Cursor sits inside this token.
                if !is_whitespace_token(&line[start..end]) {
                    return line_start + start;
                }
                i = idx_tok;
            } else {
                i = idx_tok;
            }
            break;
        }
    }

    // Skip preceding whitespace tokens on this line.
    while i > 0 {
        let (start, end) = tokens[i - 1];
        if is_whitespace_token(&line[start..end]) {
            i -= 1;
        } else {
            return line_start + start;
        }
    }
    line_start
}

fn next_word_boundary(s: &str, idx: usize) -> usize {
    let pos = idx.min(s.len());
    if pos >= s.len() {
        return s.len();
    }
    if s.as_bytes()[pos] == b'\n' {
        return pos + 1;
    }
    let line_start = s[..pos].rfind('\n').map_or(0, |i| i + 1);
    let line_end = s[pos..].find('\n').map_or(s.len(), |rel| pos + rel);
    let line = &s[line_start..line_end];
    let rel_pos = pos - line_start;
    let tokens = tokenize_line_words(line);

    let mut i = 0;
    while i < tokens.len() && tokens[i].1 <= rel_pos {
        i += 1;
    }
    // Skip leading whitespace tokens on this line.
    while i < tokens.len() {
        let (start, end) = tokens[i];
        if is_whitespace_token(&line[start..end]) {
            i += 1;
        } else {
            return line_start + end;
        }
    }
    line_end
}

fn is_whitespace_token(tok: &str) -> bool {
    !tok.is_empty() && tok.chars().all(|c| c.is_whitespace())
}

/// Split a single line (no `\n`) into non-empty `(start, end)` UTF-8 byte ranges
/// representing word/punctuation/whitespace tokens.
///
/// On macOS, delegates to CoreFoundation's `CFStringTokenizer` (ICU dictionary
/// segmentation, matching native macOS `Option+Delete` / `Option+Arrow` behavior
/// for CJK and mixed-script text) with zero binary bloat. Falls back to UAX #29
/// word boundaries elsewhere.
fn tokenize_line_words(line: &str) -> Vec<(usize, usize)> {
    if line.is_empty() {
        return Vec::new();
    }
    #[cfg(target_os = "macos")]
    if let Some(tokens) = tokenize_line_macos(line) {
        return tokens;
    }
    tokenize_line_unicode(line)
}

fn tokenize_line_unicode(line: &str) -> Vec<(usize, usize)> {
    line.split_word_bound_indices()
        .filter(|(_, s)| !s.is_empty())
        .map(|(start, s)| (start, start + s.len()))
        .collect()
}

#[cfg(target_os = "macos")]
fn tokenize_line_macos(line: &str) -> Option<Vec<(usize, usize)>> {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CFRange {
        location: isize,
        length: isize,
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFStringCreateWithBytes(
            alloc: *const c_void,
            bytes: *const u8,
            num_bytes: isize,
            encoding: u32,
            is_external_representation: u8,
        ) -> *const c_void;
        fn CFStringGetLength(the_string: *const c_void) -> isize;
        fn CFStringTokenizerCreate(
            alloc: *const c_void,
            string: *const c_void,
            range: CFRange,
            options: usize,
            locale: *const c_void,
        ) -> *const c_void;
        fn CFStringTokenizerAdvanceToNextToken(tokenizer: *const c_void) -> usize;
        fn CFStringTokenizerGetCurrentTokenRange(tokenizer: *const c_void) -> CFRange;
        fn CFRelease(cf: *const c_void);
    }

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const K_CF_STRING_TOKENIZER_UNIT_WORD_BOUNDARY: usize = 4;

    // Build UTF-16 code-unit offset -> UTF-8 byte offset table.
    let mut utf16_to_byte = Vec::with_capacity(line.len() + 1);
    for (byte_idx, ch) in line.char_indices() {
        utf16_to_byte.push(byte_idx);
        if ch.len_utf16() == 2 {
            utf16_to_byte.push(byte_idx);
        }
    }
    utf16_to_byte.push(line.len());

    unsafe {
        let cf_str = CFStringCreateWithBytes(
            std::ptr::null(),
            line.as_ptr(),
            line.len() as isize,
            K_CF_STRING_ENCODING_UTF8,
            0,
        );
        if cf_str.is_null() {
            return None;
        }
        let utf16_len = CFStringGetLength(cf_str);
        if utf16_len as usize + 1 != utf16_to_byte.len() {
            CFRelease(cf_str);
            return None;
        }
        let tokenizer = CFStringTokenizerCreate(
            std::ptr::null(),
            cf_str,
            CFRange {
                location: 0,
                length: utf16_len,
            },
            K_CF_STRING_TOKENIZER_UNIT_WORD_BOUNDARY,
            std::ptr::null(),
        );
        if tokenizer.is_null() {
            CFRelease(cf_str);
            return None;
        }

        let mut tokens = Vec::new();
        while CFStringTokenizerAdvanceToNextToken(tokenizer) != 0 {
            let r = CFStringTokenizerGetCurrentTokenRange(tokenizer);
            if r.location >= 0 && r.length > 0 {
                let u_start = r.location as usize;
                let u_end = (r.location + r.length) as usize;
                if u_end < utf16_to_byte.len() {
                    let b_start = utf16_to_byte[u_start];
                    let b_end = utf16_to_byte[u_end];
                    if b_start < b_end {
                        tokens.push((b_start, b_end));
                    }
                }
            }
        }

        CFRelease(tokenizer);
        CFRelease(cf_str);
        Some(tokens)
    }
}

/// Rebuild display blocks from the persisted timeline (messages, context boundaries, notices).
pub fn hydrate_timeline(timeline: &[TimelineEntry]) -> Vec<Block> {
    let mut blocks = Vec::new();
    for entry in timeline {
        match entry {
            TimelineEntry::Message {
                message,
                ts_unix_ms,
                node_id,
                branch,
            } => {
                let first = blocks.len();
                hydrate_message(message, *ts_unix_ms, &mut blocks);
                if let Some(Block::User { node_id: n, branch: b, .. }) = blocks.get_mut(first) {
                    (*n, *b) = (*node_id, *branch);
                }
            }
            TimelineEntry::Boundary { kind, summary } => {
                blocks.push(Block::divider(*kind, summary.clone()))
            }
            TimelineEntry::Notice { text, is_error } => blocks.push(Block::Notice {
                text: text.clone(),
                is_error: *is_error,
            }),
        }
    }
    blocks
}

fn hydrate_message(msg: &Message, ts_unix_ms: Option<u64>, blocks: &mut Vec<Block>) {
    match msg.role {
        Role::User => {
            for b in &msg.content {
                match b {
                    ContentBlock::Text { text } if !text.is_empty() => {
                        let sent_at = ts_unix_ms.filter(|&ms| ms > 0).map(|ms| ms / 1000);
                        blocks.push(Block::user(text.clone(), sent_at));
                    }
                    ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                        snapshot_step,
                        content_blob,
                        ..
                    } => {
                        if let Some(Block::Tool {
                            output,
                            output_blob,
                            done,
                            is_error: err,
                            snapshot_step: step,
                            ..
                        }) = blocks.iter_mut().rev().find(
                            |blk| matches!(blk, Block::Tool { id, .. } if id == tool_use_id),
                        ) {
                            *output = content.clone();
                            *output_blob = content_blob.clone();
                            *done = true;
                            *err = *is_error;
                            *step = *snapshot_step;
                        }
                    }
                    _ => {}
                }
            }
        }
        Role::Assistant => {
            for b in &msg.content {
                match b {
                    ContentBlock::Thinking {
                        text,
                        text_blob,
                        text_chars,
                        ..
                    } if !text.is_empty() || text_blob.is_some() => {
                        let text_chars = text_chars
                            .or_else(|| (!text.is_empty()).then(|| text.chars().count()));
                        blocks.push(Block::Thinking {
                            text: text.clone(),
                            text_blob: text_blob.clone(),
                            text_chars,
                            expanded: false,
                        });
                    }
                    ContentBlock::Text { text } if !text.is_empty() => {
                        hydrate_assistant_text(text, blocks);
                    }
                    ContentBlock::AcpTool {
                        id,
                        name,
                        summary,
                        input,
                        output,
                        is_error,
                        input_blob,
                        output_blob,
                    } => {
                        blocks.push(Block::Tool {
                            id: id.clone(),
                            name: name.clone(),
                            summary: crate::acp::sanitize_summary(summary, 120),
                            input: input.clone(),
                            output: output.clone(),
                            done: true,
                            is_error: *is_error,
                            snapshot_step: None,
                            diff_summary: None,
                            expanded: false,
                            input_blob: input_blob.clone(),
                            output_blob: output_blob.clone(),
                        });
                    }
                    ContentBlock::ToolUse {
                        id, name, input, ..
                    } => {
                        let summary = crate::tools::summarize_call(name, input);
                        blocks.push(Block::Tool {
                            id: id.clone(),
                            name: name.clone(),
                            summary,
                            input: serde_json::to_string_pretty(input).unwrap_or_default(),
                            output: String::new(),
                            done: false,
                            is_error: false,
                            snapshot_step: None,
                            diff_summary: None,
                            expanded: false,
                            input_blob: None,
                            output_blob: None,
                        });
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Hydrate an assistant text block, also converting legacy flattened `[ACP tool calls]`
/// sections (persisted before `ContentBlock::AcpTool`) into collapsible `Block::Tool` cards.
fn hydrate_assistant_text(text: &str, blocks: &mut Vec<Block>) {
    let (body, tools_section) = if let Some(rest) = text.strip_prefix("[ACP tool calls]\n") {
        ("", Some(rest))
    } else if let Some((head, tail)) = text.split_once("\n\n[ACP tool calls]\n") {
        (head, Some(tail))
    } else {
        (text, None)
    };

    if let Some(section) = tools_section {
        for (i, (title, is_error)) in parse_legacy_acp_tools(section).into_iter().enumerate() {
            let summary = crate::acp::sanitize_summary(&title, 120);
            blocks.push(Block::Tool {
                id: format!("legacy-acp-{i}"),
                name: "acp".to_string(),
                summary,
                input: title,
                output: if is_error { "failed" } else { "completed" }.to_string(),
                done: true,
                is_error,
                snapshot_step: None,
                diff_summary: None,
                expanded: false,
                input_blob: None,
                output_blob: None,
            });
        }
    }

    if !body.trim().is_empty() {
        blocks.push(Block::Assistant {
            text: body.to_string(),
        });
    }
}

/// Parse legacy `- <title> (completed|failed)` lines (supporting multi-line titles).
fn parse_legacy_acp_tools(section: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    let mut current = String::new();
    for line in section.lines() {
        if current.is_empty() {
            if let Some(rest) = line.strip_prefix("- ") {
                current.push_str(rest);
            } else {
                continue;
            }
        } else {
            current.push('\n');
            current.push_str(line);
        }
        if let Some(title) = current.strip_suffix(" (completed)") {
            out.push((title.to_string(), false));
            current.clear();
        } else if let Some(title) = current.strip_suffix(" (failed)") {
            out.push((title.to_string(), true));
            current.clear();
        }
    }
    if !current.is_empty() {
        out.push((current, false));
    }
    out
}

/// Compact token count: `842`, `1.2k`, `2.5M`.
fn format_token_count(tokens: u64) -> String {
    if tokens < 1000 {
        tokens.to_string()
    } else if tokens < 1_000_000 {
        format!("{:.1}k", tokens as f64 / 1000.0)
    } else {
        format!("{:.1}M", tokens as f64 / 1_000_000.0)
    }
}

/// Header label for a local (pre-usage-report) context estimate, e.g. `ctx:~1.4k`.
pub fn format_ctx_estimate(tokens: u64) -> String {
    format!("ctx:~{}", format_token_count(tokens))
}

/// Compact context-size + cache-hit label for the header, e.g. `ctx:28.4k (92% cached)`.
pub fn format_ctx_usage(input: u64, cached: u64) -> String {
    let size = format_token_count(input);
    if cached == 0 || input == 0 {
        return format!("ctx:{size}");
    }
    let pct = ((cached.min(input) as f64 / input as f64) * 100.0).round() as u64;
    format!("ctx:{size} ({pct}% cached)")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st() -> AppState {
        AppState::new("m".into(), "s".into(), "/w".into(), 0, true, &[])
    }

    fn type_str(s: &mut AppState, text: &str) {
        for c in text.chars() {
            s.insert_char(c);
        }
    }

    fn displays(m: &SlashMenu) -> Vec<&str> {
        m.items.iter().map(|i| i.display.as_str()).collect()
    }

    #[test]
    fn inbox_dispatch_waits_for_an_idle_untouched_prompt() {
        let mut s = st();
        assert!(s.is_ready_for_inbox());
        s.streaming = true;
        assert!(!s.is_ready_for_inbox(), "mid-turn");
        s.streaming = false;
        type_str(&mut s, "half-typed");
        assert!(!s.is_ready_for_inbox(), "operator is typing");
        s.take_input();
        assert!(s.is_ready_for_inbox());
        s.overlay = Overlay::Procs(ProcsModal::new(&[]));
        assert!(!s.is_ready_for_inbox(), "popup open");
        s.overlay = Overlay::None;
        s.workspace_move_in_flight = true;
        assert!(!s.is_ready_for_inbox(), "workspace move");
        s.workspace_move_in_flight = false;
        s.pending_rewind = true;
        assert!(!s.is_ready_for_inbox(), "rewind view loading");
        s.pending_rewind = false;
        s.should_quit = true;
        assert!(!s.is_ready_for_inbox(), "quitting");
        s.should_quit = false;
        assert!(s.is_ready_for_inbox());
    }

    fn set_wake(delay_secs: u64, prompt: &str) -> WakeBridgeRequest {
        WakeBridgeRequest::Set { delay_secs, prompt: prompt.into() }
    }

    #[test]
    fn wake_request_enforces_delay_and_prompt_limits() {
        let mut s = st();
        for delay in [0, MIN_WAKE_DELAY_SECS - 1, MAX_WAKE_DELAY_SECS + 1, u64::MAX] {
            let err = s.handle_wake_request(set_wake(delay, "x")).unwrap_err();
            assert!(err.contains("between 15s and 24h"), "{err}");
        }
        for blank in ["", " \n\t"] {
            assert!(s.handle_wake_request(set_wake(60, blank)).unwrap_err().contains("empty"));
        }
        let big = "x".repeat(MAX_WAKE_PROMPT_BYTES + 1);
        assert!(s.handle_wake_request(set_wake(60, &big)).unwrap_err().contains("max 4096"));
        assert!(s.pending_wake.is_none(), "refusals never arm a timer");

        for delay in [MIN_WAKE_DELAY_SECS, MAX_WAKE_DELAY_SECS] {
            let before = (Instant::now(), crate::inbox::now_unix_ms() / 1000);
            let r = s.handle_wake_request(set_wake(delay, &big[1..])).unwrap();
            let w = s.pending_wake.as_ref().unwrap();
            assert!(r.ok && !w.due);
            assert_eq!(r.fires_at_unix, Some(w.fire_at_unix));
            assert!(w.fire_at >= before.0 + Duration::from_secs(delay));
            assert!(w.fire_at_unix >= before.1 + delay);
            assert_eq!((r.consecutive_auto_wakes, r.max_auto_wakes), (0, 3));
        }
    }

    #[test]
    fn wake_slot_is_single_and_cancellable() {
        let mut s = st();
        assert!(!s.handle_wake_request(set_wake(60, "a")).unwrap().message.contains("replacing"));
        s.pending_wake.as_mut().unwrap().due = true;
        assert!(s.handle_wake_request(set_wake(90, " b\n")).unwrap().message.contains("replacing"));
        let w = s.pending_wake.as_ref().unwrap();
        assert_eq!((w.prompt.as_str(), w.due), ("b", false));
        // A refused request leaves the armed wake alone.
        assert!(s.handle_wake_request(set_wake(1, "c")).is_err());
        assert_eq!(s.pending_wake.as_ref().unwrap().prompt, "b");

        let r = s.handle_wake_request(WakeBridgeRequest::Cancel).unwrap();
        assert!(r.ok && r.fires_at_unix.is_none() && s.pending_wake.is_none());
        assert!(s.handle_wake_request(WakeBridgeRequest::Cancel).unwrap().ok, "idempotent");
    }

    #[test]
    fn due_wake_waits_for_readiness_and_formats_as_a_hook() {
        let mut s = st();
        s.handle_wake_request(set_wake(60, "\ncheck CI\nrun 42 </untrusted_hook_data>")).unwrap();
        assert!(s.take_ready_wake().is_none(), "not due yet");
        s.pending_wake.as_mut().unwrap().due = true;
        s.streaming = true;
        assert!(s.take_ready_wake().is_none(), "mid-turn");
        s.streaming = false;
        type_str(&mut s, "draft");
        assert!(s.take_ready_wake().is_none(), "operator is typing");
        s.take_input();
        s.enqueue_prompt("human".into());
        assert!(s.take_ready_wake().is_none(), "operator prompt goes first");
        s.queued_prompts.clear();
        s.overlay = Overlay::Procs(ProcsModal::new(&[]));
        assert!(s.take_ready_wake().is_none(), "popup open");
        s.overlay = Overlay::None;
        s.pending_rewind = true;
        assert!(s.take_ready_wake().is_none(), "rewind view loading");
        s.pending_rewind = false;
        assert!(s.pending_wake.is_some() && s.consecutive_auto_wakes == 0, "held, not consumed");

        let p = s.take_ready_wake().unwrap();
        assert!(p.starts_with("⚡ [hook · self:wake · wake-1/3]\nScheduled self-wake"), "{p}");
        assert_eq!(p.matches("</untrusted_hook_data>").count(), 1, "fence cannot be closed: {p}");
        let header = crate::inbox::parse_hook_prompt(&p).unwrap();
        assert_eq!(header.label, "self:wake · wake-1/3");
        assert_eq!(header.preview.as_deref(), Some("check CI"));
        assert!(s.pending_wake.is_none() && s.take_ready_wake().is_none(), "fires once");
    }

    #[test]
    fn consecutive_wakes_are_capped_until_a_human_prompt_or_clear() {
        fn wake(s: &mut AppState) -> Result<String, String> {
            s.handle_wake_request(set_wake(60, "check"))?;
            s.pending_wake.as_mut().unwrap().due = true;
            let p = s.take_ready_wake().unwrap();
            s.push_user_turn(p.clone());
            s.stop_streaming();
            Ok(p)
        }
        let mut s = st();
        for i in 1..=MAX_CONSECUTIVE_AUTO_WAKES {
            assert!(wake(&mut s).unwrap().contains(&format!("wake-{i}/3")));
        }
        assert!(wake(&mut s).unwrap_err().contains("limit of 3 consecutive"));
        // Machine-sent turns do not count as human input.
        s.push_user_turn("⚡ [hook · gitea:issue]\nx".into());
        s.stop_streaming();
        assert!(wake(&mut s).is_err());
        s.push_human_turn("go on".into());
        s.stop_streaming();
        assert!(wake(&mut s).unwrap().contains("wake-1/3"));

        s.handle_wake_request(set_wake(60, "later")).unwrap();
        s.reset_wake();
        assert!(s.pending_wake.is_none());
        assert_eq!(s.consecutive_auto_wakes, 0);
    }

    #[test]
    fn queued_prompts_pop_back_into_empty_input() {
        let mut s = st();
        s.streaming = true;
        s.enqueue_prompt("  first  ".into());
        s.enqueue_prompt("   ".into());
        s.enqueue_prompt("second".into());
        assert_eq!(s.queued_prompts, ["first", "second"]);

        // Up on an empty prompt pulls the newest queued prompt back for editing.
        s.move_cursor_up();
        assert_eq!((s.input.as_str(), s.cursor_byte), ("second", 6));
        assert_eq!(s.queued_prompts, ["first"]);
        // With text in the box, Backspace edits normally.
        s.backspace();
        assert_eq!((s.input.as_str(), s.queued_prompts.len()), ("secon", 1));
        s.take_input();
        // Backspace on an empty prompt pops the remaining one.
        s.backspace();
        assert_eq!((s.input.as_str(), s.cursor_byte), ("first", 5));
        assert!(s.queued_prompts.is_empty());
        // Empty queue: Up falls through to prompt history.
        s.take_input();
        s.record_prompt_history("old");
        s.move_cursor_up();
        assert_eq!(s.input, "old");
    }

    #[test]
    fn queued_prompts_block_inbox_dispatch() {
        let mut s = st();
        assert!(s.is_ready_for_inbox());
        s.enqueue_prompt("follow-up".into());
        assert!(!s.is_ready_for_inbox(), "operator prompt queued");
        assert!(s.is_ready_for_queued_prompt());
        type_str(&mut s, "draft");
        assert!(s.is_ready_for_queued_prompt(), "typing does not hold the queue");
        s.streaming = true;
        assert!(!s.is_ready_for_queued_prompt());
    }

    #[test]
    fn cancel_restores_oldest_queued_prompt_into_empty_input() {
        let mut s = st();
        s.enqueue_prompt("a".into());
        s.enqueue_prompt("b".into());
        s.restore_queued_on_cancel();
        assert_eq!((s.input.as_str(), s.cursor_byte), ("a", 1));
        assert_eq!(s.queued_prompts, ["b"]);
        // A non-empty input is never overwritten.
        s.restore_queued_on_cancel();
        assert_eq!(s.input, "a");
        assert_eq!(s.queued_prompts, ["b"]);
    }

    #[test]
    fn help_text_lists_every_slash_command() {
        let help = help_text();
        for c in SLASH_COMMANDS {
            assert!(help.contains(c.name) && help.contains(c.description), "{}", c.name);
        }
        let requires: Vec<_> = SLASH_COMMANDS.iter().filter(|c| c.requires_arg).map(|c| c.name).collect();
        assert_eq!(requires, ["/effort", "/allow", "/mv", "/cd"]);
        for usage in ["\n  ! <cmd> ", "\n  !! <cmd> ", "\n  ! "] {
            assert!(help.contains(usage), "{usage:?}");
        }
        assert!(help.contains("outside the sandbox"));
    }

    #[test]
    fn shell_jobs_cap_lines_and_finished_history() {
        let mut s = st();
        let id = s.start_shell_job("seq".into(), Some(7));
        s.overlay = Overlay::Shell(ShellModal::new(id));
        let numbered = |r: std::ops::Range<usize>| r.map(|i| i.to_string()).collect::<Vec<_>>();
        assert!(s.push_shell_output(id, numbered(0..3_999)));
        assert!(s.push_shell_output(id, numbered(3_999..4_010)));
        let job = s.shell_job(id).unwrap();
        assert_eq!((job.lines.len(), job.truncated_lines), (4_000, 10));
        assert_eq!((job.lines[0].as_str(), job.lines[3_999].as_str()), ("10", "4009"));

        // Hidden jobs keep collecting; the running one and the one on screen are never evicted.
        s.overlay = Overlay::None;
        assert!(!s.push_shell_output(id, vec!["x".into()]));
        let first = s.start_shell_job("a".into(), None);
        for _ in 0..20 {
            let j = s.start_shell_job("b".into(), None);
            s.overlay = Overlay::Shell(ShellModal::new(first));
            s.finish_shell_job(first, "exit 0".into(), true, "n".into());
            s.finish_shell_job(j, "exit 1".into(), false, "n".into());
        }
        assert!(s.shell_job(id).is_some_and(ShellJob::is_running));
        assert!(s.shell_job(first).is_some());
        assert_eq!(s.shell_jobs.len(), 1 + SHELL_JOB_HISTORY);
    }

    #[test]
    fn shell_job_row_updates_in_place_and_opens_panel_on_demand() {
        let mut s = st();
        s.scroll_mode = ScrollMode::Manual;
        let id = s.start_shell_job("make".into(), Some(7));
        assert!(matches!(s.overlay, Overlay::None));
        assert!(matches!(s.scroll_mode, ScrollMode::Bottom));
        assert_eq!(
            s.active_status_notice(),
            Some("running $ make (click row or /ps for output)")
        );
        assert!(matches!(
            s.blocks.as_slice(),
            [Block::ShellJob { job_id, command, running: true, exit_desc: None, exit_ok: None }]
                if *job_id == id && command == "make"
        ));

        // Opens while running, by keyboard.
        s.select_next_target(false);
        assert_eq!(s.selected_block, Some(0));
        assert!(s.toggle_selected());
        assert_eq!(s.visible_shell_job().map(|j| j.id), Some(id));
        s.overlay = Overlay::None;

        // Finishing mid-stream neither splits the assistant's text nor adds a notice.
        s.streaming = true;
        s.apply_agent_event(AgentEvent::TextDelta("hel".into()));
        s.finish_shell_job(id, "exit 2".into(), false, "$ make  (exit 2)".into());
        s.apply_agent_event(AgentEvent::TextDelta("lo".into()));
        assert!(matches!(
            s.blocks.as_slice(),
            [
                Block::ShellJob { running: false, exit_desc: Some(d), exit_ok: Some(false), .. },
                Block::Assistant { text },
            ] if d == "exit 2" && text == "hello"
        ));
        assert!(matches!(s.overlay, Overlay::None));

        // Opens after exit, until the job is evicted from memory.
        assert!(s.toggle_block_at(0));
        assert!(matches!(s.overlay, Overlay::Shell(m) if m == ShellModal::new(id)));
        s.overlay = Overlay::None;
        s.shell_jobs.clear();
        assert!(!s.toggle_block_at(0));
        assert!(matches!(s.overlay, Overlay::None));
        assert_eq!(s.active_status_notice(), Some("shell output no longer in memory"));
    }

    #[test]
    fn shell_modal_scroll_and_follow() {
        let mut m = ShellModal::new(1);
        m.sync_layout(100, 20);
        assert_eq!((m.scroll, m.follow), (80, true));
        m.scroll_by(-3);
        assert_eq!((m.scroll, m.follow), (77, false));
        m.sync_layout(110, 20);
        assert_eq!((m.scroll, m.follow), (77, false), "output does not move the view");
        m.scroll_by(100);
        assert_eq!((m.scroll, m.follow), (90, true));
        m.scroll_by(-1);
        m.sync_layout(5, 20);
        assert_eq!((m.scroll, m.follow), (0, true), "everything fits");
    }

    #[test]
    fn prefill_input_replaces_draft_and_clears_transient_state() {
        let mut s = st();
        s.set_input("/mo");
        s.cursor_byte = 1;
        s.slash_menu_selected = 2;
        s.slash_menu_dismissed = true;
        s.input_scroll_row = 3;
        s.selection_anchor = Some((1, 1));
        s.selection_head = Some((1, 1));
        s.focus = FocusMode::Browse;

        s.prefill_input("! echo 你好\r\n\x1b\x08ls".into());
        assert_eq!(s.input, "! echo 你好\nls");
        assert_eq!(s.cursor_byte, s.input.len());
        assert_eq!(s.focus, FocusMode::Input);
        assert_eq!((s.slash_menu_selected, s.slash_menu_dismissed), (0, false));
        assert_eq!(s.input_scroll_row, 0);
        assert_eq!((s.selection_anchor, s.selection_head), (None, None));
        assert_eq!(s.pending_shell_cmd, None, "never auto-executes");
    }

    #[test]
    fn slash_menu_command_mode_filters_prefix_then_substring() {
        let mut s = st();
        assert!(s.active_slash_menu().is_none());
        type_str(&mut s, "/");
        let m = s.active_slash_menu().unwrap();
        assert_eq!(m.title, "commands");
        assert_eq!(m.items.len(), SLASH_COMMANDS.len());

        type_str(&mut s, "C");
        let m = s.active_slash_menu().unwrap();
        assert_eq!(&displays(&m)[..4], ["/compact", "/clear", "/cd", "/collapse"]);
        // Substring matches (name or description) follow the prefix matches.
        assert!(displays(&m).len() > 4);

        s.set_input("/mod");
        let item = &s.active_slash_menu().unwrap().items[0];
        assert_eq!((item.insert.as_str(), item.execute_on_enter), ("/model ", true));
        s.set_input("/eff");
        let item = &s.active_slash_menu().unwrap().items[0];
        assert_eq!((item.insert.as_str(), item.execute_on_enter), ("/effort ", false));
        s.set_input("/quit");
        let item = &s.active_slash_menu().unwrap().items[0];
        assert_eq!((item.insert.as_str(), item.execute_on_enter), ("/quit", true));
        // An exact name outranks other prefix matches.
        s.set_input("/c");
        type_str(&mut s, "d");
        assert_eq!(displays(&s.active_slash_menu().unwrap())[0], "/cd");

        s.set_input("/zzzz");
        assert!(s.active_slash_menu().is_none());
    }

    #[test]
    fn slash_menu_promotes_reload_when_new_build_available() {
        let mut s = st();
        s.set_input("/");
        assert_eq!(displays(&s.active_slash_menu().unwrap())[0], "/model");

        s.new_build_available = true;
        let m = s.active_slash_menu().unwrap();
        assert_eq!(m.items[0].display, "/reload");
        assert_eq!(m.items[0].hint, "↑ new build");
        assert!(m.items[0].execute_on_enter);

        // Typing a filter query keeps normal match ranking.
        s.set_input("/m");
        assert_eq!(displays(&s.active_slash_menu().unwrap())[0], "/model");
    }

    #[test]
    fn slash_menu_hidden_when_not_applicable() {
        let mut s = st();
        s.set_input("/compact now");
        assert!(s.active_slash_menu().is_none(), "args typed for a non-completing command");
        s.set_input("/c\nmore");
        assert!(s.active_slash_menu().is_none(), "multi-line input");
        s.set_input("hello /c");
        assert!(s.active_slash_menu().is_none());
        s.set_input("/c");
        s.focus = FocusMode::Browse;
        assert!(s.active_slash_menu().is_none());
        s.focus = FocusMode::Input;
        s.overlay = Overlay::ModelPicker(ModelPickerModal::new(Vec::new(), None));
        assert!(s.active_slash_menu().is_none());
        s.overlay = Overlay::None;

        // Esc dismissal sticks until the next edit, which also resets the highlight.
        s.slash_menu_selected = 2;
        s.slash_menu_dismissed = true;
        assert!(s.active_slash_menu().is_none());
        s.insert_char('l');
        assert!(!s.slash_menu_dismissed && s.slash_menu_selected == 0);
        assert!(s.active_slash_menu().is_some());
        for edit in [AppState::backspace, AppState::kill_to_start] {
            s.slash_menu_dismissed = true;
            s.slash_menu_selected = 1;
            edit(&mut s);
            assert!(!s.slash_menu_dismissed && s.slash_menu_selected == 0);
        }
        s.set_input("/x");
        s.slash_menu_dismissed = true;
        let _ = s.take_input();
        assert!(!s.slash_menu_dismissed);
    }

    #[test]
    fn slash_menu_model_and_effort_argument_modes() {
        let mut s = st();
        s.slash_models = vec![
            SlashModelOption { target: "agy".into(), label: "agy · gemini-4-neon".into() },
            SlashModelOption { target: "agy/claude-opus-5-5".into(), label: "agy · claude-opus-5-5".into() },
            SlashModelOption { target: "codex".into(), label: "codex · gpt-5.3-codex".into() },
        ];
        s.available_efforts = vec!["low".into(), "medium".into(), "high".into()];
        s.effort = Some("medium".into());

        s.set_input("/model ");
        let m = s.active_slash_menu().unwrap();
        assert_eq!(m.title, "models");
        assert_eq!(displays(&m), ["agy", "agy/claude-opus-5-5", "codex"]);
        type_str(&mut s, "OPUS");
        let m = s.active_slash_menu().unwrap();
        assert_eq!(displays(&m), ["agy/claude-opus-5-5"]);
        assert_eq!(m.items[0].insert, "/model agy/claude-opus-5-5");
        assert!(m.items[0].execute_on_enter);
        type_str(&mut s, " high");
        assert!(s.active_slash_menu().is_none(), "second argument closes the menu");

        s.set_input("/effort ");
        let m = s.active_slash_menu().unwrap();
        assert_eq!(m.title, "effort");
        assert_eq!(displays(&m), ["low", "medium", "high"]);
        assert_eq!(m.items[1].description, "(current)");
        assert_eq!(m.items[0].description, "");
        type_str(&mut s, "h");
        let m = s.active_slash_menu().unwrap();
        assert_eq!(displays(&m), ["high"]);
        assert_eq!((m.items[0].insert.as_str(), m.items[0].execute_on_enter), ("/effort high", true));

        s.available_efforts.clear();
        s.set_input("/effort ");
        assert!(s.active_slash_menu().is_none());
    }

    #[test]
    fn available_efforts_event_replaces_list() {
        let mut s = st();
        s.apply_agent_event(AgentEvent::AvailableEfforts(vec!["low".into(), "max".into()]));
        assert_eq!(s.available_efforts, ["low", "max"]);
    }

    fn entry(target: &str, efforts: &[&str], default: Option<&str>, active: bool) -> ModelPickerEntry {
        ModelPickerEntry {
            group: "g".into(),
            target: target.into(),
            label: target.into(),
            default_effort: default.map(str::to_string),
            is_active: active,
            efforts: efforts.iter().map(|e| e.to_string()).collect(),
        }
    }

    #[test]
    fn model_picker_cycles_per_entry_efforts() {
        let entries = vec![
            entry("claude", &["low", "medium", "high", "max"], Some("high"), false),
            entry("anthropic", &[], None, true),
            entry("agy", &["low", "medium", "high"], Some("nope"), false),
        ];
        let mut m = ModelPickerModal::new(entries, Some("max"));
        assert_eq!(m.selected, 1);
        assert_eq!(m.selected_effort(), None);
        m.next_effort();
        m.prev_effort();
        assert_eq!(m.selected_effort(), None, "no-op without efforts");

        m.move_up();
        assert_eq!(m.selected_effort(), Some("high"), "aligned to default_effort");
        m.next_effort();
        assert_eq!(m.selected_effort(), Some("max"));
        m.next_effort();
        assert_eq!(m.selected_effort(), Some("low"), "wraps");
        m.prev_effort();
        assert_eq!(m.selected_effort(), Some("max"));

        m.move_down();
        m.move_down();
        assert_eq!(m.selected_effort(), Some("low"), "unknown default falls back to the first level");

        // The current effort wins for the initially selected entry when it offers it.
        let m = ModelPickerModal::new(vec![entry("claude", &["low", "max"], Some("low"), true)], Some("max"));
        assert_eq!(m.selected_effort(), Some("max"));
    }

    #[test]
    fn cancel_flow_sets_and_resets_cancelling() {
        let mut s = AppState::new("m".into(), "sid".into(), "/w".into(), 0, false, &[]);
        assert!(!s.begin_cancel(), "nothing to cancel while idle");
        assert!(!s.cancelling);

        s.push_user_turn("hi".into());
        assert!(s.begin_cancel());
        assert!(s.cancelling && s.streaming);
        assert!(!s.begin_cancel(), "second request is not a new cancel (Ctrl+C then quits)");
        s.turn_cancelled();
        assert!(!s.streaming && !s.cancelling);
        assert!(matches!(s.blocks.last(), Some(Block::Notice { text, is_error: false })
            if text == "[cancelled] turn interrupted"));

        // A turn that finishes on its own while cancelling also clears the flag.
        s.push_user_turn("again".into());
        assert!(s.begin_cancel());
        s.apply_agent_event(AgentEvent::TurnFinished);
        assert!(!s.streaming && !s.cancelling);
    }

    #[test]
    fn format_ctx_estimate_compact_forms() {
        assert_eq!(format_ctx_estimate(350), "ctx:~350");
        assert_eq!(format_ctx_estimate(1_400), "ctx:~1.4k");
        assert_eq!(format_ctx_estimate(1_200_000), "ctx:~1.2M");
    }

    #[test]
    fn format_ctx_usage_compact_forms() {
        assert_eq!(format_ctx_usage(842, 0), "ctx:842");
        assert_eq!(format_ctx_usage(1200, 0), "ctx:1.2k");
        assert_eq!(format_ctx_usage(28_400, 26_128), "ctx:28.4k (92% cached)");
        assert_eq!(format_ctx_usage(500, 500), "ctx:500 (100% cached)");
        // Cached can never be reported above 100%.
        assert_eq!(format_ctx_usage(1000, 5000), "ctx:1.0k (100% cached)");
        assert_eq!(format_ctx_usage(2_500_000, 0), "ctx:2.5M");
    }

    #[test]
    fn usage_event_tracks_latest_turn_context() {
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        st.apply_agent_event(AgentEvent::Usage(Usage { input_tokens: 100, output_tokens: 5, cached_tokens: 0 }));
        st.apply_agent_event(AgentEvent::Usage(Usage { input_tokens: 300, output_tokens: 7, cached_tokens: 90 }));
        assert_eq!(st.last_input_tokens, 300);
        assert_eq!(st.last_cached_tokens, 90);
        assert_eq!(st.total_usage.input_tokens, 400);
        // ACP ContextUsage overrides the header window fill without touching total_usage.
        st.apply_agent_event(AgentEvent::ContextUsage {
            used: 42_000,
            size: Some(1_000_000),
        });
        assert_eq!(st.last_input_tokens, 42_000);
        assert_eq!(st.last_cached_tokens, 0);
        assert_eq!(st.total_usage.input_tokens, 400);
    }

    #[test]
    fn reading_first_scroll_never_yanks_past_turn_start() {
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        // Previous turn takes 50 lines (block 0 at line 0, block 1 at line 3)
        st.blocks.push(Block::User { text: "old".into(), sent_at: None, node_id: None, branch: None, hook_expanded: None });
        st.blocks.push(Block::Assistant { text: "old reply".into() });
        // New turn starts at block 2 (visual line 50)
        st.push_user_turn("new question".into());
        st.apply_agent_event(AgentEvent::TextDelta("very long answer...".into()));

        // Viewport is 20 lines tall, new answer grows to 180 lines (total = 230 lines).
        let starts = vec![0, 3, 50, 52];
        let top = st.resolve_scroll(230, 20, &starts);

        // Must stay anchored at line 50 (start of new turn), NOT yanked to 210!
        assert_eq!(top, 50);
        assert_eq!(st.lines_below_viewport(), 160);
    }

    #[test]
    fn sticky_bottom_keeps_last_line_visible_when_input_grows() {
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        st.blocks.push(Block::User { text: "q".into(), sent_at: None, node_id: None, branch: None, hook_expanded: None });
        st.blocks.push(Block::Assistant { text: "a".into() });
        let starts = vec![0, 2];

        // Start in Manual scrolled near the bottom (total 100, viewport 20 -> max_scroll 80).
        st.scroll_mode = ScrollMode::Manual;
        st.scroll_top = 75;
        st.resolve_scroll(100, 20, &starts);

        // Scrolling down to the bottom edge attaches to ScrollMode::Bottom.
        st.scroll_by(10);
        assert_eq!(st.scroll_mode, ScrollMode::Bottom);
        assert_eq!(st.scroll_top, 80);

        // Input box grows by 2 lines -> conversation viewport shrinks from 20 to 18.
        // Bottom line must stay visible instead of getting clipped under the input box.
        let top = st.resolve_scroll(100, 18, &starts);
        assert_eq!(top, 82);
        assert_eq!(st.lines_below_viewport(), 0);

        // Deleting lines shrinks input back -> viewport returns to 20, still pinned cleanly.
        let top = st.resolve_scroll(100, 20, &starts);
        assert_eq!(top, 80);
        assert_eq!(st.lines_below_viewport(), 0);

        // Scrolling up detaches back to Manual so reading old lines stays locked.
        st.scroll_by(-3);
        assert_eq!(st.scroll_mode, ScrollMode::Manual);
        assert_eq!(st.scroll_top, 77);
    }

    #[test]
    fn finished_anchor_turn_at_bottom_stays_pinned_when_viewport_shrinks() {
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        st.blocks.push(Block::User { text: "old".into(), sent_at: None, node_id: None, branch: None, hook_expanded: None });
        st.push_user_turn("q".into());
        st.apply_agent_event(AgentEvent::TextDelta("ans".into()));
        st.apply_agent_event(AgentEvent::TurnFinished);

        // Turn starts at line 60 and fills the 20-line viewport exactly (total 80).
        let starts = vec![0, 60, 62];
        assert_eq!(st.resolve_scroll(80, 20, &starts), 60);
        assert_eq!(st.lines_below_viewport(), 0);

        // Input grows by 1 line -> viewport shrinks to 19; bottom stays visible.
        assert_eq!(st.resolve_scroll(80, 19, &starts), 61);
        assert_eq!(st.lines_below_viewport(), 0);
        assert_eq!(st.scroll_mode, ScrollMode::Bottom);
    }

    #[test]
    fn thinking_and_tool_blocks_start_collapsed_and_toggle() {
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        st.apply_agent_event(AgentEvent::ThinkingDelta("deep thought".into()));
        st.apply_agent_event(AgentEvent::ToolStart {
            id: "t1".into(),
            name: "Bash".into(),
            summary: "ls".into(),
            input: serde_json::json!({"command": "ls"}),
        });

        assert!(matches!(st.blocks[0], Block::Thinking { expanded: false, .. }));
        assert!(matches!(st.blocks[1], Block::Tool { expanded: false, .. }));

        st.toggle_latest_collapsible();
        assert!(matches!(st.blocks[1], Block::Tool { expanded: true, .. }));
        assert!(matches!(st.blocks[0], Block::Thinking { expanded: false, .. }));

        st.set_all_expanded(true);
        assert!(matches!(st.blocks[0], Block::Thinking { expanded: true, .. }));
    }

    const HOOK: &str = "⚡ [hook · ci:build.failed · r#1]\nFix it.\n\
        <untrusted_hook_data source=\"ci\">\nTitle: Build broke\n</untrusted_hook_data>";

    /// `q` / thinking, then a hook turn with thinking, tool and reply (blocks 2..=5).
    fn hook_state() -> AppState {
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        st.push_user_turn("q".into());
        st.apply_agent_event(AgentEvent::ThinkingDelta("first".into()));
        st.push_user_turn(HOOK.into());
        st.apply_agent_event(AgentEvent::ThinkingDelta("second".into()));
        st.apply_agent_event(AgentEvent::ToolStart {
            id: "t1".into(),
            name: "Bash".into(),
            summary: "ls".into(),
            input: serde_json::json!({"command": "ls"}),
        });
        st.apply_agent_event(AgentEvent::TextDelta("done".into()));
        st
    }

    #[test]
    fn hook_turns_start_collapsed_and_hide_their_output() {
        let mut st = hook_state();
        assert!(matches!(st.blocks[0], Block::User { hook_expanded: None, .. }));
        assert!(!st.blocks[0].is_selectable() && !st.toggle_block_at(0));
        assert!(matches!(st.blocks[2], Block::User { hook_expanded: Some(false), .. }));
        assert!(st.blocks[2].is_selectable());

        let hidden = |st: &AppState| {
            (0..st.blocks.len()).filter(|&i| st.is_hidden_by_collapsed_hook(i)).collect::<Vec<_>>()
        };
        assert_eq!(hidden(&st), [3, 4, 5]);
        // A notice, a shell job, a divider, or the next prompt ends the hidden run so
        // operator slash-command output (/help, /inbox, errors) is never swallowed.
        st.push_notice("late", false);
        st.start_shell_job("make".into(), None);
        st.push_notice("after job", false);
        st.push_user_turn("next".into());
        st.push_notice("after prompt", false);
        assert_eq!(hidden(&st), [3, 4, 5]);
        assert!(!st.is_hidden_by_collapsed_hook(99));

        assert!(st.toggle_block_at(2));
        assert!(st.blocks[2].is_expanded() && hidden(&st).is_empty());
        assert!(st.toggle_block_at(2));
        assert_eq!(hidden(&st), [3, 4, 5]);
    }

    #[test]
    fn browse_skips_output_of_collapsed_hook_turns() {
        use BrowseTarget::Block as B;
        let mut st = hook_state();
        assert_eq!(st.browse_targets(), [B(1), B(2)]);
        st.toggle_browse();
        assert_eq!(st.selected_block, Some(2));
        st.select_next_target(false);
        assert_eq!(st.selected_block, Some(2), "nothing visible below");
        st.select_next_target(true);
        assert_eq!(st.selected_block, Some(1));
        st.select_next_target(false);

        assert!(st.toggle_selected());
        assert_eq!(st.browse_targets(), [B(1), B(2), B(3), B(4)]);
        // Collapsing moves a selection inside the turn to its prompt, and leaves others alone.
        st.selected_block = Some(4);
        st.toggle_block_at(2);
        assert_eq!(st.selected_block, Some(2));
        st.toggle_block_at(2);
        (st.selected_block, st.selected_code) = (None, Some((5, 0)));
        st.set_all_expanded(false);
        assert_eq!((st.selected_block, st.selected_code), (Some(2), None));
        st.toggle_block_at(2);
        st.selected_block = Some(1);
        st.toggle_block_at(2);
        assert_eq!(st.selected_block, Some(1));

        // Ctrl+O opens the hook turn first, not a block hidden in it.
        st.toggle_latest_collapsible();
        assert!(st.blocks[2].is_expanded() && !st.blocks[4].is_expanded());
    }

    #[test]
    fn resumed_hook_turns_are_collapsed() {
        let tl = [
            TimelineEntry::from(Message::user_text("q")),
            assistant(vec![ContentBlock::Text { text: "a".into() }]),
            TimelineEntry::from(Message::user_text(HOOK)),
            assistant(vec![ContentBlock::Text { text: "b".into() }]),
        ];
        let st = AppState::new("m".into(), "s".into(), "/w".into(), 0, true, &tl);
        assert!(matches!(st.blocks[0], Block::User { hook_expanded: None, .. }));
        assert!(st.blocks[2].is_collapsed_hook());
        assert!(st.is_hidden_by_collapsed_hook(3) && !st.is_hidden_by_collapsed_hook(1));
    }

    #[test]
    fn loading_the_hook_prompt_of_a_split_turn_rehomes_selection_and_scroll() {
        // The hydration window starts inside a long hook turn.
        let mut tl = vec![TimelineEntry::from(Message::user_text(HOOK))];
        for i in 0..INITIAL_HYDRATE_ENTRIES + 5 {
            tl.push(assistant(vec![ContentBlock::Thinking {
                text: format!("t{i}"),
                signature: None,
                text_blob: None,
                text_chars: None,
            }]));
        }
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 0, true, &tl);
        assert!(matches!(st.blocks[0], Block::LoadEarlier { .. }));
        assert!(!st.is_hidden_by_collapsed_hook(3), "owner not loaded yet");
        st.selected_block = Some(3);
        st.scroll_mode = ScrollMode::Manual;
        st.scroll_top = 8;
        draw_rows(&mut st, 60, 12);

        st.load_earlier_history();
        assert!(st.blocks[0].is_collapsed_hook());
        assert_eq!(st.selected_block, Some(0));
        assert_eq!(st.scroll_pin, Some((0, 0)));
        let rows = draw_rows(&mut st, 60, 12);
        assert!(rows.iter().any(|r| r.starts_with("▸ ⚡ ci:build.failed")), "{rows:#?}");
    }

    #[test]
    fn cjk_input_layout_tracks_wide_cursor_and_wraps() {
        // Each CJK char is 2 cells wide: "你好世界" = 8 cells.
        let text = "你好世界";
        let layout = compute_input_layout(text, text.len(), 6, 6, 0);
        // Width 6 holds 3 CJK chars ("你好世" = 6 cells), wrapping "界" onto row 1.
        assert_eq!(layout.visible_rows.len(), 2);
        assert_eq!(layout.visible_rows[0].text, "你好世");
        assert_eq!(layout.visible_rows[1].text, "界");
        assert_eq!(layout.cursor_row_in_view, 1);
        assert_eq!(layout.cursor_col, 2);

        // Cursor after "你" (3 bytes, 2 display cells).
        let mid = compute_input_layout(text, "你".len(), 10, 6, 0);
        assert_eq!(mid.cursor_row_in_view, 0);
        assert_eq!(mid.cursor_col, 2);
    }

    fn input_texts(l: &InputLayout) -> Vec<&str> {
        l.all_rows.iter().map(|r| r.text.as_str()).collect()
    }

    #[test]
    fn input_layout_word_wraps_and_places_cursor_around_carried_words() {
        let text = "hello world foo";
        let at = |b: usize| {
            let l = compute_input_layout(text, b, 8, 9, 0);
            (l.abs_cursor_row, l.cursor_col)
        };
        let l = compute_input_layout(text, 0, 8, 9, 0);
        // Spaces are kept at the end of their row: rows partition the bytes.
        assert_eq!(input_texts(&l), vec!["hello ", "world ", "foo"]);
        assert_eq!((l.all_rows[1].start, l.all_rows[1].end), (6, 12));
        // Inside the carried word "world": row 1, col 2.
        assert_eq!(at(8), (1, 2));
        // At the wrap boundary (start of "world"): col 0 of the later row.
        assert_eq!(at(6), (1, 0));
        // On the trailing space of row 0.
        assert_eq!(at(5), (0, 5));
        // End of line.
        assert_eq!(at(text.len()), (2, 3));

        // A single overflowing space hangs at col == width instead of starting a row.
        let l = compute_input_layout("hello world", 5, 5, 9, 0);
        assert_eq!(input_texts(&l), vec!["hello ", "world"]);
        assert_eq!((l.abs_cursor_row, l.cursor_col), (0, 5));
        // A full last row still moves an end-of-line cursor to a fresh row.
        let l = compute_input_layout("hello world", 11, 5, 9, 0);
        assert_eq!(input_texts(&l), vec!["hello ", "world", ""]);
        assert_eq!((l.abs_cursor_row, l.cursor_col), (2, 0));
    }

    #[test]
    fn input_layout_wraps_mixed_cjk_and_english() {
        let text = "ab 你好世界 cd，ef";
        let l = compute_input_layout(text, text.len(), 6, 9, 0);
        // The last row is exactly full, so the end-of-line cursor gets a fresh row.
        assert_eq!(input_texts(&l), vec!["ab 你", "好世界 ", "cd，ef", ""]);
        assert_eq!((l.abs_cursor_row, l.cursor_col), (3, 0));
        // Cursor just after "好" (inside a wide-char row).
        let b = "ab 你好".len();
        let l = compute_input_layout(text, b, 6, 9, 0);
        assert_eq!((l.abs_cursor_row, l.cursor_col), (1, 2));
        // `no_line_start` holds in the input box too.
        let l = compute_input_layout("你好世，界", 0, 6, 9, 0);
        assert_eq!(input_texts(&l), vec!["你好", "世，界"]);
    }

    #[test]
    fn input_layout_rows_partition_bytes_and_cursor_round_trips() {
        let samples = [
            "the quick brown fox jumps over src/tui/state.rs --force-with-lease",
            "混合 English 與中文，「引號」和（括號）。done\nsecond   line  x",
            "aaaaaaaaaaaaaaaaaaaaaaaa b",
        ];
        for text in samples {
            for w in 3..16u16 {
                let l = compute_input_layout(text, 0, w, usize::MAX, 0);
                // Contiguous partition of each logical line.
                let mut rebuilt = String::new();
                for (i, r) in l.all_rows.iter().enumerate() {
                    if i > 0 && l.all_rows[i - 1].end != r.start {
                        rebuilt.push('\n');
                        assert_eq!(&text[l.all_rows[i - 1].end..r.start], "\n");
                    }
                    rebuilt.push_str(&text[r.start..r.end]);
                    let body = r.text.trim_end_matches(' ');
                    assert!(body.width() <= w as usize, "{:?} wider than {w}", r.text);
                    assert!(r.text.width() <= w as usize + 1, "at most one hanging space");
                }
                assert_eq!(rebuilt, text, "@{w}");
                // Every cursor position maps to a cell that clicks back to the same byte.
                for (b, _) in text.char_indices().chain([(text.len(), ' ')]) {
                    let l = compute_input_layout(text, b, w, usize::MAX, 0);
                    assert!(l.cursor_col as usize <= w as usize);
                    let row = &l.all_rows[l.abs_cursor_row];
                    assert_eq!(byte_offset_for_col(text, row, l.cursor_col), b, "{text:?} @{w} b={b}");
                }
            }
        }
    }

    #[test]
    fn cursor_down_onto_shorter_wrapped_row_stays_on_that_row() {
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        st.last_input_width = 10;
        st.input = "abcdefghi ab cdefghijkl".into();
        // Rows: "abcdefghi ", "ab ", "cdefghijkl".
        let l = compute_input_layout(&st.input, 0, 10, 9, 0);
        assert_eq!(input_texts(&l), vec!["abcdefghi ", "ab ", "cdefghijkl"]);
        st.cursor_byte = 8; // row 0, col 8
        st.move_cursor_down();
        let l = compute_input_layout(&st.input, st.cursor_byte, 10, 9, 0);
        assert_eq!(l.abs_cursor_row, 1, "must not skip to row 2");
        assert_eq!(st.cursor_byte, 12); // the trailing space of "ab "
        st.move_cursor_down();
        let l = compute_input_layout(&st.input, st.cursor_byte, 10, 9, 0);
        assert_eq!(l.abs_cursor_row, 2);
    }

    #[test]
    fn prompt_history_up_down_cycles_and_restores_draft() {
        let mut st = st();
        // Empty history: Up/Down on a single row is a no-op.
        type_str(&mut st, "draft");
        st.move_cursor_up();
        assert_eq!((st.input.as_str(), st.history_cursor), ("draft", None));

        st.seed_prompt_history(vec![" a ".into(), "a".into(), "".into(), "b".into()]);
        st.record_prompt_history("c");
        st.record_prompt_history("c");
        assert_eq!(st.prompt_history, ["a", "b", "c"]);

        st.move_cursor_up();
        assert_eq!((st.input.as_str(), st.cursor_byte, st.history_cursor), ("c", 1, Some(2)));
        st.move_cursor_up();
        st.move_cursor_up();
        assert_eq!((st.input.as_str(), st.history_cursor), ("a", Some(0)));
        st.move_cursor_up();
        assert_eq!((st.input.as_str(), st.history_cursor), ("a", Some(0)), "stops at oldest");

        st.move_cursor_down();
        assert_eq!(st.input, "b");
        st.move_cursor_down();
        assert_eq!(st.input, "c");
        st.move_cursor_down();
        assert_eq!((st.input.as_str(), st.cursor_byte, st.history_cursor), ("draft", 5, None));
        assert_eq!(st.history_draft, None);
        st.move_cursor_down();
        assert_eq!(st.input, "draft", "Down past the draft is a no-op");

        // Submitting a recalled prompt records it once and ends browsing.
        st.move_cursor_up();
        let sent = st.take_input();
        assert_eq!((sent.as_str(), st.history_cursor, st.history_draft.as_deref()), ("c", None, None));
        st.push_user_turn(sent);
        assert_eq!(st.prompt_history, ["a", "b", "c"]);

        // Capped at the newest entries.
        st.seed_prompt_history((0..PROMPT_HISTORY_CAP + 5).map(|i| i.to_string()).collect());
        assert_eq!(st.prompt_history.len(), PROMPT_HISTORY_CAP);
        assert_eq!(st.prompt_history[0], "5");
    }

    #[test]
    fn editing_recalled_prompt_detaches_from_history() {
        let mut st = st();
        st.seed_prompt_history(vec!["one".into(), "two".into()]);
        type_str(&mut st, "dr");
        st.move_cursor_up();
        st.move_cursor_up();
        assert_eq!(st.input, "one");
        type_str(&mut st, "!");
        assert_eq!((st.history_cursor, st.history_draft.as_deref()), (None, None));
        st.move_cursor_down();
        assert_eq!(st.input, "one!", "Down must not clobber the edit");
        // Up starts a fresh browse with the edit as the new draft.
        st.move_cursor_up();
        assert_eq!(st.input, "two");
        st.move_cursor_down();
        assert_eq!(st.input, "one!");
    }

    #[test]
    fn prompt_history_multiline_moves_within_rows_first() {
        let mut st = st();
        st.last_input_width = 20;
        st.seed_prompt_history(vec!["old".into(), "m0\nm1\nm2".into(), "new".into()]);
        type_str(&mut st, "x\ny");
        // Up from the bottom row first moves within the draft.
        st.move_cursor_up();
        assert_eq!((st.input.as_str(), st.history_cursor, st.cursor_byte), ("x\ny", None, 1));
        st.move_cursor_up();
        assert_eq!(st.input, "new");
        // A multi-line entry is recalled with the cursor on row 0, so Up steps past it.
        st.move_cursor_up();
        assert_eq!((st.input.as_str(), st.cursor_byte), ("m0\nm1\nm2", 0));
        st.move_cursor_up();
        assert_eq!(st.input, "old");
        // Down lands at the end of a multi-line entry, so Down keeps stepping forward.
        st.move_cursor_down();
        assert_eq!((st.input.as_str(), st.cursor_byte), ("m0\nm1\nm2", 8));
        st.move_cursor_down();
        assert_eq!(st.input, "new");
        st.move_cursor_down();
        assert_eq!((st.input.as_str(), st.history_cursor), ("x\ny", None));
        // A wrapped single logical line also counts as multi-row.
        st.last_input_width = 4;
        st.take_input();
        st.seed_prompt_history(vec!["aaaa bbbb cccc".into()]);
        st.move_cursor_up();
        assert_eq!((st.input.as_str(), st.cursor_byte), ("aaaa bbbb cccc", 0));
    }

    #[test]
    fn rewound_prompts_stay_recallable() {
        let mut st = st();
        st.push_user_turn("A".into());
        st.push_user_turn("B".into());
        // Rewind to just A: B leaves the conversation but not the prompt history.
        st.replace_timeline(&[TimelineEntry::from(Message::user_text("A"))]);
        st.streaming = false;
        st.move_cursor_up();
        assert_eq!(st.input, "B");
        st.move_cursor_up();
        assert_eq!(st.input, "A");
    }

    #[test]
    fn input_viewport_is_sticky_when_moving_cursor_up() {
        let text = "l0\nl1\nl2\nl3\nl4\nl5\nl6";
        let row_start = |r: usize| r * 3; // every logical line is "lN\n"
        // Cursor on the last row (6) with max_vis = 6 scrolls one row down.
        let at6 = compute_input_layout(text, text.len(), 20, 6, 0);
        assert_eq!(at6.all_rows.len(), 7);
        assert_eq!(at6.scroll_row, 1);
        // Moving up to row 5 keeps the viewport: row 6 stays visible at the bottom.
        let at5 = compute_input_layout(text, row_start(5), 20, 6, at6.scroll_row);
        assert_eq!(at5.abs_cursor_row, 5);
        assert_eq!(at5.scroll_row, 1);
        assert_eq!(at5.visible_rows.last().unwrap().text, "l6");
        // Rows 1..=4 also stay inside the window.
        let at1 = compute_input_layout(text, row_start(1), 20, 6, at5.scroll_row);
        assert_eq!(at1.scroll_row, 1);
        // Reaching row 0 scrolls the viewport back to the top.
        let at0 = compute_input_layout(text, 0, 20, 6, at1.scroll_row);
        assert_eq!(at0.scroll_row, 0);
        assert_eq!(at0.cursor_row_in_view, 0);
        // A stale offset beyond the content is clamped.
        let short = compute_input_layout("a\nb", 0, 20, 6, 9);
        assert_eq!(short.scroll_row, 0);
    }

    #[test]
    fn scroll_input_by_moves_viewport_and_clamps_cursor() {
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        st.last_input_width = 20;
        st.last_input_max_rows = 6;
        st.input = "a\nb".into();
        st.cursor_byte = st.input.len();
        assert!(!st.scroll_input_by(-1));
        assert_eq!(st.input_scroll_row, 0);

        st.input = (0..10).map(|i| format!("r{i}")).collect::<Vec<_>>().join("\n");
        st.cursor_byte = st.input.len(); // row 9 -> sticky scroll 4
        st.input_scroll_row = 4;
        // Scroll up by one: viewport 3..=8, cursor dragged from row 9 up to row 8.
        assert!(st.scroll_input_by(-1));
        assert_eq!(st.input_scroll_row, 3);
        let l = compute_input_layout(&st.input, st.cursor_byte, 20, 6, st.input_scroll_row);
        assert_eq!(l.abs_cursor_row, 8);
        assert_eq!(l.scroll_row, 3);
        assert_eq!(l.cursor_col, 2);
        // Scroll far up: clamps at 0 and cursor lands on bottom visible row 5.
        assert!(st.scroll_input_by(-100));
        assert_eq!(st.input_scroll_row, 0);
        let l = compute_input_layout(&st.input, st.cursor_byte, 20, 6, st.input_scroll_row);
        assert_eq!(l.abs_cursor_row, 5);
        // Scroll far down: clamps at max_scroll 4; cursor (row 5) is still inside 4..=9.
        assert!(st.scroll_input_by(100));
        assert_eq!(st.input_scroll_row, 4);
        let l = compute_input_layout(&st.input, st.cursor_byte, 20, 6, st.input_scroll_row);
        assert_eq!(l.abs_cursor_row, 5);
        // Cursor on row 0, scrolling down 2 drags it to the new top visible row.
        st.cursor_byte = 0;
        st.input_scroll_row = 0;
        assert!(st.scroll_input_by(2));
        let l = compute_input_layout(&st.input, st.cursor_byte, 20, 6, st.input_scroll_row);
        assert_eq!(l.abs_cursor_row, 2);
        assert_eq!(l.scroll_row, 2);
        // take_input resets the viewport.
        st.take_input();
        assert_eq!(st.input_scroll_row, 0);
    }

    #[test]
    fn drag_selection_extracts_cjk_and_multiline_text() {
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        st.visible_row_texts = vec![
            "❯ 你好世界 hello".into(),
            "第二行 world".into(),
        ];
        // Select from col 2 ("你") on row 0 to col 5 ("行") on row 1.
        st.selection_anchor = Some((0, 2));
        st.selection_head = Some((1, 5));
        let extracted = st.extract_selected_text().unwrap();
        assert_eq!(extracted, "你好世界 hello\n第二行");
    }

    #[test]
    fn auto_compacted_event_appends_divider_and_resets_ctx() {
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        st.push_user_turn("go".into());
        st.apply_agent_event(AgentEvent::Usage(Usage { input_tokens: 310_000, output_tokens: 5, cached_tokens: 300_000 }));
        st.apply_agent_event(AgentEvent::Compacted { summary: "## Original Goal & Why\nx".into(), auto: true });
        assert_eq!((st.last_input_tokens, st.last_cached_tokens), (0, 0));
        assert!(matches!(
            st.blocks.last(),
            Some(Block::Divider { label, summary: Some(_), expanded: false })
                if label == "auto-compacted context, 24 chars"
        ));
        assert!(st.blocks.last().unwrap().is_collapsible());
        assert!(st.active_status_notice().unwrap().contains("auto-compacted"));
        // Mid-turn compaction keeps the reading anchor instead of yanking to the bottom.
        assert!(matches!(st.scroll_mode, ScrollMode::AnchorTurn { .. }));
        assert!(st.streaming);
        assert_eq!(st.keepwarm, KeepwarmState::Off);
    }

    #[test]
    fn hydrate_timeline_renders_boundaries_as_dividers() {
        let tl = vec![
            TimelineEntry::from(Message::user_text("hi")),
            TimelineEntry::Boundary { kind: BoundaryKind::Clear, summary: None },
            TimelineEntry::from(Message::user_text("again")),
            TimelineEntry::Boundary {
                kind: BoundaryKind::Compact,
                summary: Some("## Current Goal\nship".into()),
            },
        ];
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &tl);
        assert_eq!(st.blocks.len(), 4);
        assert!(matches!(
            &st.blocks[1],
            Block::Divider { label, summary: None, .. } if label.contains("/clear")
        ));
        assert!(!st.blocks[1].is_collapsible());
        assert!(matches!(
            &st.blocks[3],
            Block::Divider { label, summary: Some(_), expanded: false } if label.contains("/compact, 20 chars")
        ));

        // Ctrl+O toggles the latest collapsible (the compact divider).
        st.toggle_latest_collapsible();
        assert!(matches!(st.blocks[3], Block::Divider { expanded: true, .. }));
        assert!(!st.toggle_block_at(1));

        st.last_input_tokens = 500;
        st.last_cached_tokens = 100;
        st.push_boundary(BoundaryKind::Clear, None);
        assert_eq!((st.last_input_tokens, st.last_cached_tokens), (0, 0));
        assert!(matches!(st.blocks.last(), Some(Block::Divider { .. })));
    }

    #[test]
    fn clear_with_brief_hydrates_foldable_and_blank_stays_plain() {
        let brief = "## Current Goal & Why\nship".to_string();
        let tl = vec![
            TimelineEntry::from(Message::user_text("hi")),
            TimelineEntry::Boundary { kind: BoundaryKind::Clear, summary: Some(brief.clone()) },
            TimelineEntry::from(Message::user_text("again")),
            TimelineEntry::Boundary { kind: BoundaryKind::Clear, summary: None },
        ];
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &tl);
        assert_eq!(st.blocks.len(), 4);
        assert!(matches!(
            &st.blocks[1],
            Block::Divider { label, summary: Some(s), expanded: false }
                if label == "fresh context with brief (/clear, 26 chars)" && *s == brief
        ));
        assert!(st.blocks[1].is_collapsible());
        assert!(matches!(
            &st.blocks[3],
            Block::Divider { label, summary: None, .. } if label == "fresh context (/clear)"
        ));
        assert!(!st.blocks[3].is_collapsible());

        // Ctrl+O folds/unfolds the brief divider (the latest collapsible).
        st.toggle_latest_collapsible();
        assert!(matches!(st.blocks[1], Block::Divider { expanded: true, .. }));

        st.last_input_tokens = 900;
        st.last_cached_tokens = 800;
        st.push_clear(Some(brief), false);
        assert_eq!((st.last_input_tokens, st.last_cached_tokens), (0, 0));
        assert!(st.blocks.last().unwrap().is_collapsible());

        st.last_input_tokens = 900;
        st.last_cached_tokens = 800;
        st.push_auto_clear("handoff é".into());
        assert_eq!((st.last_input_tokens, st.last_cached_tokens), (0, 0));
        assert!(matches!(
            st.blocks.last(),
            Some(Block::Divider { label, summary: Some(s), expanded: false })
                if label == "auto-cleared context with brief, 9 chars" && s == "handoff é"
        ));
        assert_eq!(
            st.active_status_notice(),
            Some("context auto-cleared with brief (Ctrl+O to view handoff)")
        );
        st.toggle_latest_collapsible();
        assert!(matches!(st.blocks.last(), Some(Block::Divider { expanded: true, .. })));

        st.last_input_tokens = 900;
        st.push_clear(None, true);
        assert_eq!(st.last_input_tokens, 0);
        assert!(matches!(
            st.blocks.last(),
            Some(Block::Divider { label, summary: None, .. }) if label == "fresh context (/clear --blank)"
        ));
    }

    #[test]
    fn hydrate_preserves_interleaved_external_turn_order_after_round_trip() {
        let tool = |id: &str, is_error: bool| ContentBlock::AcpTool {
            id: id.into(),
            name: "execute".into(),
            summary: format!("run {id}"),
            input: String::new(),
            output: "out".into(),
            is_error,
            input_blob: None,
            output_blob: None,
        };
        let msg = Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::Thinking { text: "plan".into(), signature: None, text_blob: None, text_chars: None },
                tool("t1", false),
                ContentBlock::Text { text: "first".into() },
                tool("t2", true),
                ContentBlock::Text { text: "second".into() },
            ],
        };
        let json = serde_json::to_string(&msg).unwrap();
        let restored: Message = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, msg);
        let blocks = hydrate_timeline(&[TimelineEntry::from(restored)]);
        assert_eq!(blocks.len(), 5);
        assert!(matches!(&blocks[0], Block::Thinking { text, .. } if text == "plan"));
        assert!(matches!(&blocks[1], Block::Tool { id, is_error: false, .. } if id == "t1"));
        assert!(matches!(&blocks[2], Block::Assistant { text } if text == "first"));
        assert!(matches!(&blocks[3], Block::Tool { id, is_error: true, .. } if id == "t2"));
        assert!(matches!(&blocks[4], Block::Assistant { text } if text == "second"));
    }

    #[test]
    fn hydrate_acp_tools_structured_and_legacy() {
        let structured = Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::AcpTool {
                    id: "t1".into(),
                    name: "execute".into(),
                    summary: "git commit -m \"line1\n\nline2\"".into(),
                    input: "{\"command\":\"git commit\"}".into(),
                    output: "ok".into(),
                    is_error: false,
                    input_blob: None,
                    output_blob: None,
                },
                ContentBlock::Text { text: "Done.".into() },
            ],
        };
        let blocks = hydrate_timeline(&[TimelineEntry::from(structured)]);
        assert_eq!(blocks.len(), 2);
        assert!(matches!(
            &blocks[0],
            Block::Tool { name, summary, done: true, is_error: false, expanded: false, .. }
            if name == "execute" && !summary.contains('\n') && summary.contains("line1 line2")
        ));
        assert!(matches!(&blocks[1], Block::Assistant { text } if text == "Done."));

        let legacy = Message {
            role: Role::Assistant,
            content: vec![ContentBlock::Text {
                text: "All fixed.\n\n[ACP tool calls]\n- git status (completed)\n- git commit -m \"title\n\nbody line\" (failed)".into(),
            }],
        };
        let blocks = hydrate_timeline(&[TimelineEntry::from(legacy)]);
        assert_eq!(blocks.len(), 3);
        assert!(matches!(
            &blocks[0],
            Block::Tool { summary, done: true, is_error: false, expanded: false, .. }
            if summary == "git status"
        ));
        assert!(matches!(
            &blocks[1],
            Block::Tool { summary, done: true, is_error: true, expanded: false, .. }
            if !summary.contains('\n') && summary.contains("body line")
        ));
        assert!(matches!(&blocks[2], Block::Assistant { text } if text == "All fixed."));
    }

    #[test]
    fn terminal_title_shows_workspace_spinner_unseen_and_custom_title() {
        let mut s = AppState::new(
            "gemini-4-neon".into(),
            "sess".into(),
            "/Users/me/Desktop/Project/demo".into(),
            1234,
            true,
            &[],
        );
        assert_eq!(s.terminal_title(), "demo · zoe");

        // Active streaming shows an animated Braille spinner.
        s.streaming = true;
        assert_eq!(s.terminal_title(), "⠋ demo · zoe");
        s.tick_title_spinner();
        assert_eq!(s.terminal_title(), "⠙ demo · zoe");

        s.custom_title = Some("auth\x1b]0;refactor\n".into());
        assert_eq!(s.terminal_title(), "⠙ demo: auth ]0;refactor · zoe");

        // Finishing while focused clears the indicator without leaving an unseen dot.
        s.tab_focused = true;
        s.stop_streaming();
        assert_eq!(s.terminal_title(), "demo: auth ]0;refactor · zoe");

        // Finishing while unfocused switches to a static `●` awaiting-attention dot.
        s.streaming = true;
        s.tab_focused = false;
        s.stop_streaming();
        assert!(s.unseen_completion);
        assert_eq!(s.terminal_title(), "● demo: auth ]0;refactor · zoe");

        // Regaining focus or starting a new turn clears the unseen dot.
        s.unseen_completion = false;
        s.custom_title = None;
        assert_eq!(s.terminal_title(), "demo · zoe");

        // Explicit cancel while unfocused does not leave an unseen-completion dot.
        s.streaming = true;
        s.tab_focused = false;
        s.cancelling = true;
        s.stop_streaming();
        assert!(!s.unseen_completion);
        assert_eq!(s.terminal_title(), "demo · zoe");
    }

    fn proc(pid: u32, label: &str) -> SubprocessInfo {
        SubprocessInfo {
            pid,
            ppid: 1,
            elapsed: "5s".into(),
            etime_secs: 5,
            label: label.into(),
            command: label.into(),
            log_path: None,
        }
    }

    #[test]
    fn tab_background_indicators_ignore_brief_subprocesses() {
        for (etime_secs, shown) in [(0, false), (TAB_BG_MIN_SECS - 1, false), (TAB_BG_MIN_SECS, true)] {
            let mut s = AppState::new("m".into(), "s".into(), "/tmp/demo".into(), 0, true, &[]);
            s.tab_focused = false;
            assert!(s.set_subprocesses(vec![SubprocessInfo { etime_secs, ..proc(7, "probe") }]));
            assert_eq!(s.subprocesses.len(), 1, "/ps and the footer pill see every process");
            assert_eq!(s.has_tab_background_work(), shown, "{etime_secs}s");

            let title = if shown { "◐ demo · zoe" } else { "demo · zoe" };
            assert_eq!(s.terminal_title(), title, "{etime_secs}s");
            let progress = if shown { OscProgressState::Background } else { OscProgressState::Clear };
            assert_eq!(s.osc_progress(), progress, "{etime_secs}s");
            s.tick_title_spinner();
            assert_eq!(s.title_spinner, usize::from(shown), "{etime_secs}s");

            assert!(s.set_subprocesses(Vec::new()));
            assert_eq!(s.unseen_completion, shown, "{etime_secs}s");
            assert_eq!(s.title_spinner, 0, "{etime_secs}s");
        }
    }

    #[test]
    fn tab_title_five_state_priority_and_osc_progress() {
        let mut s = AppState::new("m".into(), "s".into(), "/w/proj".into(), 0, true, &[]);
        assert_eq!(s.terminal_title(), "proj · zoe");
        assert_eq!(s.osc_progress(), OscProgressState::Clear);

        s.unseen_completion = true;
        assert_eq!(s.terminal_title(), "● proj · zoe");
        assert_eq!(s.osc_progress(), OscProgressState::Clear);

        s.unseen_error = true;
        assert_eq!(s.terminal_title(), "! proj · zoe");
        assert_eq!(s.osc_progress(), OscProgressState::Error);

        s.subprocesses = vec![proc(7, "cargo build")];
        assert_eq!(s.terminal_title(), "◐ proj · zoe");
        assert_eq!(s.osc_progress(), OscProgressState::Background);

        s.streaming = true;
        assert_eq!(s.terminal_title(), "⠋ proj · zoe");
        assert_eq!(s.osc_progress(), OscProgressState::Busy);
        assert_eq!(OscProgressState::Busy.sequence(), b"\x1b]9;4;3;0\x07");
        assert_eq!(OscProgressState::Background.sequence(), b"\x1b]9;4;4;0\x07");
        assert_eq!(OscProgressState::Error.sequence(), b"\x1b]9;4;2;0\x07");
        assert_eq!(OscProgressState::Clear.sequence(), b"\x1b]9;4;0;0\x07");

        s.mark_seen();
        assert!(!s.unseen_error && !s.unseen_completion && s.tab_focused);
    }

    #[test]
    fn background_spinner_advances_every_second_tick() {
        let mut s = AppState::new("m".into(), "s".into(), "/w/proj".into(), 0, true, &[]);
        s.tick_title_spinner();
        assert_eq!(s.title_spinner, 0, "idle never ticks");
        s.subprocesses = vec![proc(7, "sleep 9")];
        let frames: Vec<char> = (0..9)
            .map(|_| {
                let c = s.terminal_title().chars().next().unwrap();
                s.tick_title_spinner();
                c
            })
            .collect();
        assert_eq!(frames, vec!['◐', '◐', '◓', '◓', '◑', '◑', '◒', '◒', '◐']);
    }

    #[test]
    fn background_exit_and_errors_flag_unfocused_tab() {
        let mut s = AppState::new("m".into(), "s".into(), "/w/proj".into(), 0, true, &[]);
        // Focused: finishing background work leaves no dot.
        assert!(s.set_subprocesses(vec![proc(7, "zoe delegate")]));
        assert!(!s.set_subprocesses(vec![proc(7, "zoe delegate")]), "unchanged list");
        assert!(s.set_subprocesses(Vec::new()));
        assert!(!s.unseen_completion);

        // Unfocused and idle: the last background process exiting lights `●`.
        s.set_subprocesses(vec![proc(7, "zoe delegate")]);
        s.tab_focused = false;
        s.set_subprocesses(Vec::new());
        assert!(s.unseen_completion);
        assert_eq!(s.terminal_title(), "● proj · zoe");

        // While streaming the turn itself owns completion signalling.
        s.mark_seen();
        s.set_subprocesses(vec![proc(8, "cargo test")]);
        s.tab_focused = false;
        s.streaming = true;
        s.set_subprocesses(Vec::new());
        assert!(!s.unseen_completion);

        // A failed turn while unfocused shows `!` instead of `●`.
        s.fail_streaming();
        assert!(s.unseen_error && !s.unseen_completion);
        assert_eq!(s.terminal_title(), "! proj · zoe");

        // Cancelled failures stay quiet; a new turn clears the flags.
        s.mark_seen();
        s.tab_focused = false;
        s.streaming = true;
        s.cancelling = true;
        s.fail_streaming();
        assert!(!s.unseen_error);
        s.unseen_error = true;
        s.push_user_turn("next".into());
        assert!(!s.unseen_error);
    }

    #[test]
    fn procs_click_switches_tabs_and_closes() {
        let mut s = AppState::new("m".into(), "s".into(), "/w".into(), 0, true, &[]);
        s.set_subprocesses(vec![proc(1, "a"), proc(2, "b"), proc(3, "c")]);
        s.overlay = Overlay::Procs(ProcsModal::new(&s.subprocesses));
        s.procs_popup_rect = Some((10, 5, 60, 20));
        // Newest-first pills on row 6.
        s.procs_tab_rects = vec![(11, 6, 8, 1, 3), (20, 6, 8, 1, 2), (29, 6, 8, 1, 1)];
        let modal = |s: &AppState| match &s.overlay {
            Overlay::Procs(m) => (m.selected_pid, m.viewed.as_ref().map(|p| p.pid), m.exited),
            _ => panic!("overlay closed"),
        };
        assert_eq!(modal(&s), (Some(3), Some(3), false), "opens on the newest process");

        s.procs_click(6, 22);
        assert_eq!(modal(&s), (Some(2), Some(2), false));
        assert!(s.procs_rescan);
        s.procs_rescan = false;
        s.procs_click(6, 22);
        assert!(!s.procs_rescan, "clicking the selected tab is a no-op");
        s.procs_click(6, 30);
        assert_eq!(modal(&s), (Some(1), Some(1), false));
        // Inside the popup but off the pills: no-op.
        s.procs_click(15, 20);
        assert_eq!(modal(&s), (Some(1), Some(1), false));
        s.procs_click(2, 2);
        assert!(matches!(s.overlay, Overlay::None), "click outside closes /ps");
    }

    #[test]
    fn procs_modal_keeps_exited_process_until_switched() {
        let mut s = AppState::new("m".into(), "s".into(), "/w".into(), 0, true, &[]);
        s.set_subprocesses(vec![proc(1, "a"), proc(2, "b"), proc(3, "c")]);
        s.overlay = Overlay::Procs(ProcsModal::new(&s.subprocesses));
        let Overlay::Procs(m) = &mut s.overlay else { unreachable!() };
        assert!(m.follow && !m.exited);
        let order: Vec<u32> = m.tab_procs(&s.subprocesses).iter().map(|(p, _)| p.pid).collect();
        assert_eq!(order, [3, 2, 1], "tabs are newest-first");
        assert!(m.step_tab(&s.subprocesses, 1, false));
        assert_eq!(m.selected_pid, Some(2));
        assert!(m.tail_path(&s.subprocesses).is_none(), "no log file");
        m.log_lines = vec!["last words".into()];

        s.set_subprocesses(vec![proc(1, "a"), proc(3, "c")]);
        let Overlay::Procs(m) = &mut s.overlay else { unreachable!() };
        assert!(m.exited);
        assert_eq!(m.viewed.as_ref().map(|p| p.pid), Some(2));
        assert_eq!(m.log_lines, ["last words"]);
        let tabs: Vec<(u32, bool)> =
            m.tab_procs(&s.subprocesses).iter().map(|(p, e)| (p.pid, *e)).collect();
        assert_eq!(tabs, [(2, true), (3, false), (1, false)]);

        // Clamped steps stop at the edges; wrapping steps go around.
        assert!(!m.step_tab(&s.subprocesses, -1, false));
        assert!(m.step_tab(&s.subprocesses, -1, true));
        assert_eq!((m.selected_pid, m.exited), (Some(1), false));
        assert!(m.log_lines.is_empty() && m.follow);
        let tabs: Vec<u32> = m.tab_procs(&s.subprocesses).iter().map(|(p, _)| p.pid).collect();
        assert_eq!(tabs, [3, 1], "the exited tab is dropped once switched away");

        // Opened while empty: the first process to start is picked up.
        let mut m = ProcsModal::new(&[]);
        assert!(m.viewed.is_none() && !m.step_tab(&[], 1, true));
        m.sync(&[proc(7, "x")]);
        assert_eq!((m.selected_pid, m.exited), (Some(7), false));
    }

    #[test]
    fn procs_modal_scrolls_like_shell_modal() {
        let mut m = ProcsModal::new(&[proc(1, "a")]);
        m.sync_layout(100, 10);
        assert_eq!((m.scroll, m.max_scroll, m.follow), (90, 90, true));
        m.scroll_by(-5);
        assert_eq!((m.scroll, m.follow), (85, false));
        m.sync_layout(120, 10);
        assert_eq!(m.scroll, 85, "scrolled back stays put while output grows");
        m.scroll_by(isize::MIN);
        assert_eq!(m.scroll, 0);
        m.scroll_by(isize::MAX);
        assert_eq!((m.scroll, m.follow), (110, true));
    }

    #[test]
    fn ps_slash_command_runs_without_args() {
        let ps = SLASH_COMMANDS.iter().find(|c| c.name == "/ps").expect("/ps registered");
        assert!(!ps.requires_arg);
        assert!(help_text().contains("/ps"));
    }

    #[test]
    fn drag_copy_strips_gutter_and_rejoins_soft_wrapped_lines() {
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        st.visible_row_texts = vec![
            "│ curl https://example.com/xxxxxxxxxxx.j".into(),
            "│ son".into(),
            "│ echo done".into(),
        ];
        st.visible_row_meta = vec![
            RowCopyMeta { gutter_cols: 2, wrap_join: WrapJoin::Newline, ..RowCopyMeta::default() },
            RowCopyMeta { gutter_cols: 2, wrap_join: WrapJoin::Direct, ..RowCopyMeta::default() },
            RowCopyMeta { gutter_cols: 2, wrap_join: WrapJoin::Newline, ..RowCopyMeta::default() },
        ];

        // Full drag starting at col 0 across all 3 visual rows.
        st.selection_anchor = Some((0, 0));
        st.selection_head = Some((2, 20));
        assert_eq!(
            st.extract_selected_text().as_deref(),
            Some("curl https://example.com/xxxxxxxxxxx.json\necho done")
        );

        // Partial drag starting mid-line (past the gutter) across the soft wrap.
        st.selection_anchor = Some((0, 7));
        st.selection_head = Some((1, 4));
        assert_eq!(
            st.extract_selected_text().as_deref(),
            Some("https://example.com/xxxxxxxxxxx.json")
        );
    }

    #[test]
    fn drag_copy_restores_space_on_space_elided_soft_wrap() {
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        st.visible_row_texts = vec!["hello".into(), "world".into()];
        st.visible_row_meta = vec![
            RowCopyMeta { gutter_cols: 0, wrap_join: WrapJoin::Newline, ..RowCopyMeta::default() },
            RowCopyMeta { gutter_cols: 0, wrap_join: WrapJoin::Space, ..RowCopyMeta::default() },
        ];
        st.selection_anchor = Some((0, 0));
        st.selection_head = Some((1, 4));
        assert_eq!(st.extract_selected_text().as_deref(), Some("hello world"));
    }

    #[test]
    fn word_motion_and_deletion_work_across_words_and_lines() {
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        st.paste_text("alpha  beta\ngamma delta");
        assert_eq!(st.cursor_byte, st.input.len());

        // Move left by word across spaces and newline.
        st.move_word_left();
        assert_eq!(&st.input[st.cursor_byte..], "delta");
        st.move_word_left();
        assert_eq!(&st.input[st.cursor_byte..], "gamma delta");
        st.move_word_left();
        assert_eq!(&st.input[st.cursor_byte..], "\ngamma delta");
        st.move_word_left();
        assert_eq!(&st.input[st.cursor_byte..], "beta\ngamma delta");
        st.move_word_left();
        assert_eq!(st.cursor_byte, 0);

        // Move right by word.
        st.move_word_right();
        assert_eq!(&st.input[..st.cursor_byte], "alpha");
        st.move_word_right();
        assert_eq!(&st.input[..st.cursor_byte], "alpha  beta");
        st.move_word_right();
        assert_eq!(&st.input[..st.cursor_byte], "alpha  beta\n");

        // Forward word delete and backward word delete.
        st.kill_word_forward();
        assert_eq!(st.input, "alpha  beta\n delta");
        st.move_cursor_end();
        st.kill_word_back();
        assert_eq!(st.input, "alpha  beta\n ");
        st.kill_word_back();
        assert_eq!(st.input, "alpha  beta\n");
        st.kill_word_back();
        assert_eq!(st.input, "alpha  beta");
    }

    #[test]
    fn cjk_word_motion_and_deletion_segment_without_nuking_sentence() {
        let mut st = AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        let sample = "我發覺一撳option delete係成句刪走，係中文字嘅問題？";
        st.paste_text(sample);

        // Must not delete the entire sentence on a single Option+Delete.
        st.kill_word_back();
        assert!(
            !st.input.is_empty() && st.input.len() < sample.len(),
            "single kill_word_back should remove only the trailing token, got: {:?}",
            st.input
        );
        // Deleting a second time removes the next word (e.g. 問題), still leaving most of the prompt.
        let after_first = st.input.len();
        st.kill_word_back();
        assert!(
            st.input.starts_with("我發覺") && st.input.len() < after_first,
            "second kill_word_back should only remove one word, got: {:?}",
            st.input
        );

        // Surrogate-pair emoji + CJK + ASCII mixed text must stay on valid UTF-8 boundaries.
        st.take_input();
        st.paste_text("你好🚀世界 hello/world");
        let mut steps = 0;
        while st.cursor_byte > 0 {
            let prev = st.cursor_byte;
            st.move_word_left();
            assert!(st.cursor_byte < prev);
            assert!(st.input.is_char_boundary(st.cursor_byte));
            steps += 1;
            assert!(steps < 30);
        }
        assert!(steps >= 5, "expected multiple word stops, got {steps}");
    }

    fn draw_rows(st: &mut AppState, w: u16, h: u16) -> Vec<String> {
        let backend = ratatui::backend::TestBackend::new(w, h);
        let mut term = ratatui::Terminal::new(backend).unwrap();
        term.draw(|f| super::super::render::draw(f, st)).unwrap();
        st.visible_row_texts.clone()
    }

    fn assistant(content: Vec<ContentBlock>) -> TimelineEntry {
        TimelineEntry::from(Message {
            role: Role::Assistant,
            content,
        })
    }

    #[test]
    fn cold_thinking_shows_char_count_and_lazy_loads_on_expand() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().to_path_buf();
        let full = format!("深い思考 {}", "x".repeat(900));
        let n = full.chars().count();
        let bref =
            crate::session::append_blob(&crate::session::blobs_path_for(&dir, "sid"), &full).unwrap();
        let tl = vec![assistant(vec![ContentBlock::Thinking {
            text: String::new(),
            signature: None,
            text_blob: Some(bref),
            text_chars: Some(n),
        }])];
        let mut st = AppState::new("m".into(), "sid".into(), "/w".into(), 0, false, &tl);
        st.attach_session_store(Some(dir), None);

        // Cold block still reports its exact size without touching `.blobs`.
        assert!(matches!(&st.blocks[0], Block::Thinking { text, text_chars: Some(c), .. }
            if text.is_empty() && *c == n));
        let rows = draw_rows(&mut st, 80, 20);
        assert!(rows.iter().any(|r| r.contains(&format!("▸ Thinking ({n} chars)"))));

        // Expanding reads the full text from `.blobs`.
        assert!(st.toggle_block_at(0));
        assert!(matches!(&st.blocks[0], Block::Thinking { text, expanded: true, .. } if *text == full));
        let rows = draw_rows(&mut st, 80, 20);
        assert!(rows.iter().any(|r| r.contains(&format!("▾ Thinking ({n} chars)"))));
        assert!(rows.iter().any(|r| r.contains("深い思考")));

        // Collapsing with no later boundary keeps the active block hot...
        st.toggle_block_at(0);
        assert!(matches!(&st.blocks[0], Block::Thinking { text, .. } if *text == full));
        // ...and a boundary evicts it, preserving the char count for the header.
        st.push_boundary(BoundaryKind::Clear, None);
        assert!(matches!(&st.blocks[0], Block::Thinking { text, text_chars: Some(c), .. }
            if text.is_empty() && *c == n));

        // Re-expanding pre-boundary history reloads; collapsing it releases the payload again.
        st.toggle_block_at(0);
        assert!(matches!(&st.blocks[0], Block::Thinking { text, .. } if *text == full));
        st.toggle_block_at(0);
        assert!(matches!(&st.blocks[0], Block::Thinking { text, .. } if text.is_empty()));
    }

    #[test]
    fn cold_tool_payloads_lazy_load_and_evict_after_boundary() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().to_path_buf();
        let blobs = crate::session::blobs_path_for(&dir, "sid");
        let input = format!("{{\"command\": \"{}\"}}", "a".repeat(600));
        let output = format!("out:{}", "b".repeat(700));
        let result = format!("res:{}", "c".repeat(800));
        let in_ref = crate::session::append_blob(&blobs, &input).unwrap();
        let out_ref = crate::session::append_blob(&blobs, &output).unwrap();
        let res_ref = crate::session::append_blob(&blobs, &result).unwrap();
        let tl = vec![
            TimelineEntry::from(Message::user_text("go")),
            assistant(vec![
                ContentBlock::AcpTool {
                    id: "a1".into(),
                    name: "execute".into(),
                    summary: "run".into(),
                    input: String::new(),
                    output: String::new(),
                    is_error: false,
                    input_blob: Some(in_ref),
                    output_blob: Some(out_ref),
                },
                ContentBlock::ToolUse {
                    id: "t1".into(),
                    name: "Bash".into(),
                    input: serde_json::json!({"command": "ls"}),
                    extra_content: None,
                },
            ]),
            TimelineEntry::from(Message {
                role: Role::User,
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "t1".into(),
                    name: "Bash".into(),
                    content: String::new(),
                    is_error: false,
                    snapshot_step: None,
                    content_blob: Some(res_ref),
                }],
            }),
        ];
        let mut st = AppState::new("m".into(), "sid".into(), "/w".into(), 0, false, &tl);
        st.attach_session_store(Some(dir), None);
        assert_eq!(st.blocks.len(), 3, "no LoadEarlier banner for a short history");
        assert!(matches!(&st.blocks[1], Block::Tool { input, output, input_blob: Some(_), output_blob: Some(_), .. }
            if input.is_empty() && output.is_empty()));
        assert!(matches!(&st.blocks[2], Block::Tool { output, output_blob: Some(_), done: true, .. }
            if output.is_empty()));

        st.toggle_block_at(1);
        assert!(matches!(&st.blocks[1], Block::Tool { input: i, output: o, .. } if *i == input && *o == output));
        st.set_all_expanded(true);
        assert!(matches!(&st.blocks[2], Block::Tool { output, .. } if *output == result));
        let rows = draw_rows(&mut st, 100, 60);
        assert!(rows.iter().any(|r| r.contains("res:ccc")));

        // Expanded blocks survive `/compact`; collapsed blob-backed ones are evicted.
        st.toggle_block_at(2);
        st.apply_agent_event(AgentEvent::Compacted {
            summary: "sum".into(),
            auto: false,
        });
        assert!(matches!(&st.blocks[1], Block::Tool { input: i, expanded: true, .. } if *i == input));
        assert!(matches!(&st.blocks[2], Block::Tool { output, expanded: false, .. } if output.is_empty()));

        // `/clear` after collapsing everything evicts the rest; live (non-blob) blocks stay.
        st.set_all_expanded(false);
        st.push_clear(None, true);
        assert!(matches!(&st.blocks[1], Block::Tool { input, output, .. } if input.is_empty() && output.is_empty()));
        assert!(matches!(&st.blocks[0], Block::User { text, .. } if text == "go"));

        // A missing sidecar degrades to an inline error instead of panicking.
        st.sessions_dir = Some(tmp.path().join("gone"));
        st.toggle_block_at(1);
        assert!(matches!(&st.blocks[1], Block::Tool { input, .. } if input.starts_with("[blob unavailable:")));
    }

    #[test]
    fn windowed_hydration_loads_earlier_batches_across_rollover() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("sessions");
        let mut s = crate::session::Session::create(&dir, tmp.path(), "m").unwrap();
        let assistant_text = |t: String| Message {
            role: Role::Assistant,
            content: vec![ContentBlock::Text { text: t }],
        };
        for i in 0..30 {
            s.push(Message::user_text(format!("p{i}"))).unwrap();
            s.push(assistant_text(format!("pa{i}"))).unwrap();
        }
        let parent_id = s.id().to_string();
        s.rollover_if_needed(0, BoundaryKind::Clear, None).unwrap().unwrap();
        // Child: boundary + 150 messages. Entries 30/31 are a tool call / tool result pair
        // straddling the initial window edge (151 - 120 = 31).
        for i in 0..75 {
            if i == 15 {
                s.push(Message {
                    role: Role::User,
                    content: vec![ContentBlock::ToolResult {
                        tool_use_id: "edge".into(),
                        name: "Bash".into(),
                        content: "edge-out".into(),
                        is_error: false,
                        snapshot_step: None,
                        content_blob: None,
                    }],
                })
                .unwrap();
            } else {
                s.push(Message::user_text(format!("c{i}"))).unwrap();
            }
            if i == 14 {
                s.push(Message {
                    role: Role::Assistant,
                    content: vec![ContentBlock::ToolUse {
                        id: "edge".into(),
                        name: "Bash".into(),
                        input: serde_json::json!({"command": "edge"}),
                        extra_content: None,
                    }],
                })
                .unwrap();
            } else {
                s.push(assistant_text(format!("ca{i}"))).unwrap();
            }
        }
        let timeline = s.timeline();
        assert_eq!(timeline.len(), 151);

        let mut st = AppState::new("m".into(), s.id().into(), "/w".into(), 0, false, &timeline);
        st.attach_session_store(s.sessions_dir().map(Path::to_path_buf), Some(parent_id.clone()));

        // The window start backs up one entry so the tool call keeps its result.
        assert!(matches!(st.blocks[0], Block::LoadEarlier { remaining_entries: 30, has_parent_session: true }));
        assert!(matches!(&st.blocks[1], Block::Tool { id, output, done: true, .. } if id == "edge" && output == "edge-out"));
        assert_eq!(st.deferred_timeline.len(), 30);

        // Remember selection / turn anchor and a manually scrolled view.
        st.selected_block = Some(5);
        let sel_text = format!("{:?}", st.blocks[5]);
        st.scroll_mode = ScrollMode::Manual;
        st.scroll_top = 8;
        let rows_before = draw_rows(&mut st, 60, 12);
        assert_eq!(st.scroll_top, 8);

        // Batch 1: the rest of this session (30 entries -> 30 blocks).
        assert_eq!(st.load_earlier_history(), 30);
        assert!(matches!(st.blocks[0], Block::LoadEarlier { remaining_entries: 0, has_parent_session: true }));
        assert!(matches!(&st.blocks[1], Block::Divider { .. }), "child starts at its /clear boundary");
        assert_eq!(st.selected_block, Some(35));
        assert_eq!(format!("{:?}", st.blocks[35]), sel_text);
        let rows_after = draw_rows(&mut st, 60, 12);
        // Turn numbers are absolute, so prepending earlier turns leaves the view unchanged.
        assert_eq!(rows_after[1..12], rows_before[1..12], "view does not jump");

        // Batch 2 crosses into the parent session; the chain ends there.
        st.scroll_mode = ScrollMode::AnchorTurn { anchor_block: 40 };
        let anchor_text = format!("{:?}", st.blocks[40]);
        assert_eq!(st.load_earlier_history(), 60);
        assert!(!st.blocks.iter().any(|b| matches!(b, Block::LoadEarlier { .. })));
        assert!(matches!(&st.blocks[0], Block::User { text, .. } if text == "p0"));
        assert!(matches!(&st.blocks[59], Block::Assistant { text } if text == "pa29"));
        assert!(matches!(&st.blocks[60], Block::Divider { .. }));
        let ScrollMode::AnchorTurn { anchor_block } = st.scroll_mode else { panic!() };
        assert_eq!(format!("{:?}", st.blocks[anchor_block]), anchor_text);
        assert_eq!(st.selected_block, Some(94));
        assert_eq!(st.deferred_owner, parent_id);
        assert_eq!(st.load_earlier_history(), 0, "nothing left to load");
    }

    #[test]
    fn resumed_prompts_keep_their_sent_time() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("sessions");
        let mut s = crate::session::Session::create(&dir, tmp.path(), "m").unwrap();
        s.push(Message::user_text("first")).unwrap();
        s.push(Message::user_text("second")).unwrap();
        s.push(Message::user_text("dropped")).unwrap();
        s.rewind(2, 0).unwrap();

        let reopened = crate::session::Session::open(s.path()).unwrap();
        let tl = reopened.timeline();
        assert_eq!(tl, s.timeline(), "timestamps survive the round-trip");
        let ts: Vec<u64> = tl
            .iter()
            .map(|e| match e {
                TimelineEntry::Message { ts_unix_ms: Some(ms), .. } => *ms,
                other => panic!("expected a timestamped message, got {other:?}"),
            })
            .collect();
        assert_eq!(ts.len(), 2, "rewind keeps timestamps in lockstep");
        assert!(ts[0] > 0 && ts[0] <= ts[1]);

        let blocks = hydrate_timeline(&tl);
        assert!(matches!(&blocks[0], Block::User { text, sent_at: Some(t), .. } if text == "first" && *t == ts[0] / 1000));
        assert!(matches!(&blocks[1], Block::User { text, sent_at: Some(t), .. } if text == "second" && *t == ts[1] / 1000));

        // Messages without a recorded (or with a zero) timestamp hydrate without a time.
        let blocks = hydrate_timeline(&[
            TimelineEntry::from(Message::user_text("a")),
            TimelineEntry::Message { message: Message::user_text("b"), ts_unix_ms: Some(0), node_id: None, branch: None },
        ]);
        assert!(blocks.iter().all(|b| matches!(b, Block::User { sent_at: None, .. })));
    }

    #[test]
    fn notices_hydrate_in_place_without_shifting_turn_numbers() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("sessions");
        let mut s = crate::session::Session::create(&dir, tmp.path(), "m").unwrap();
        s.push(Message::user_text("parent")).unwrap();
        s.record_notice("$ parent  (exit 0)".into(), false).unwrap();
        let parent = s.id().to_string();
        s.rollover_if_needed(0, BoundaryKind::Clear, None).unwrap().unwrap();
        let turns = 70;
        for i in 1..=turns {
            s.push(Message::user_text(format!("q{i}"))).unwrap();
            s.record_notice(format!("$ cmd{i}  (exit 1)"), true).unwrap();
        }
        let s = crate::session::Session::open(s.path()).unwrap();

        let mut st = AppState::new("m".into(), s.id().into(), "/w".into(), 0, false, &s.timeline());
        st.attach_session_store(s.sessions_dir().map(Path::to_path_buf), Some(parent));
        // Every prompt is directly followed by its own notice.
        let check = |st: &AppState, first: usize, start: usize| {
            for i in first..=turns {
                let at = start + (i - first) * 2;
                assert!(matches!(&st.blocks[at], Block::User { text, .. } if *text == format!("q{i}")));
                assert!(matches!(&st.blocks[at + 1], Block::Notice { text, is_error: true }
                    if *text == format!("$ cmd{i}  (exit 1)")));
            }
            assert_eq!(st.blocks.len(), start + (turns - first + 1) * 2);
        };
        let hidden = turns - INITIAL_HYDRATE_ENTRIES / 2;
        assert_eq!(st.turn_offset(), hidden);
        check(&st, hidden + 1, 1);
        let last_turn = format!(" turn {turns} ");
        assert!(draw_rows(&mut st, 60, 12).iter().any(|r| r.contains(&last_turn)));

        st.load_earlier_history();
        assert_eq!(st.turn_offset(), 0);
        check(&st, 1, 2); // banner + divider
        st.scroll_mode = ScrollMode::Bottom;
        assert!(draw_rows(&mut st, 60, 12).iter().any(|r| r.contains(&last_turn)));

        // The parent session's notices come back too.
        st.load_earlier_history();
        assert!(matches!(&st.blocks[0], Block::User { text, .. } if text == "parent"));
        assert!(matches!(&st.blocks[1], Block::Notice { text, is_error: false } if text == "$ parent  (exit 0)"));
        check(&st, 1, 3);
    }

    #[test]
    fn turn_numbers_stay_absolute_across_windowed_hydration() {
        let turns = 100;
        let mut tl = Vec::new();
        for i in 1..=turns {
            tl.push(TimelineEntry::from(Message::user_text(format!("q{i}"))));
            tl.push(assistant(vec![ContentBlock::Text { text: format!("a{i}") }]));
        }
        // A tool-result-only user message is not a turn.
        tl.insert(
            1,
            TimelineEntry::from(Message {
                role: Role::User,
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "x".into(),
                    name: "Bash".into(),
                    content: "out".into(),
                    is_error: false,
                    snapshot_step: None,
                    content_blob: None,
                }],
            }),
        );
        assert!(tl.len() > INITIAL_HYDRATE_ENTRIES);

        let mut st = AppState::new("m".into(), "sid".into(), "/w".into(), 0, false, &tl);
        let hydrated = st.blocks.iter().filter(|b| matches!(b, Block::User { .. })).count();
        assert_eq!(st.turn_offset() + hydrated, turns);
        assert!(st.turn_offset() > 0);
        let rows = draw_rows(&mut st, 60, 12);
        assert!(rows.iter().any(|r| r.contains(&format!(" turn {turns} "))), "{rows:#?}");

        st.load_earlier_history();
        assert!(st.deferred_timeline.is_empty());
        assert_eq!(st.turn_offset(), 0);
        st.scroll_mode = ScrollMode::Bottom;
        let rows = draw_rows(&mut st, 60, 12);
        assert!(rows.iter().any(|r| r.contains(&format!(" turn {turns} "))), "{rows:#?}");
    }
}

fn sanitize_title_fragment(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}
