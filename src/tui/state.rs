use crate::agent::AgentEvent;
use crate::physics::snapshot::{DiffContent, FileDiff, Snapshot};
use crate::provider::Usage;
use crate::session::{BoundaryKind, ContentBlock, Message, Role, TimelineEntry};
use std::time::{Duration, Instant};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

#[derive(Debug, Clone)]
pub enum Block {
    User {
        text: String,
    },
    Thinking {
        text: String,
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
}

impl Block {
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
            Block::Thinking { .. } | Block::Tool { .. } | Block::Divider { summary: Some(_), .. }
        )
    }

    pub fn toggle_expanded(&mut self) -> bool {
        match self {
            Block::Thinking { expanded, .. }
            | Block::Tool { expanded, .. }
            | Block::Divider { summary: Some(_), expanded, .. } => {
                *expanded = !*expanded;
                true
            }
            _ => false,
        }
    }

    pub fn set_expanded(&mut self, value: bool) {
        match self {
            Block::Thinking { expanded, .. }
            | Block::Tool { expanded, .. }
            | Block::Divider { summary: Some(_), expanded, .. } => {
                *expanded = value;
            }
            _ => {}
        }
    }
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
        if diffs.is_empty() {
            self.diff_lines = vec!["(no file changes in this step)".into()];
            return;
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
        self.diff_lines = lines;
    }
}

#[derive(Debug, Clone)]
pub struct ModelPickerEntry {
    pub group: String,
    pub target: String,
    pub label: String,
    pub default_effort: Option<String>,
    pub is_active: bool,
}

pub const PICKER_EFFORTS: &[&str] = &["low", "medium", "high", "xhigh"];

pub struct ModelPickerModal {
    pub entries: Vec<ModelPickerEntry>,
    pub selected: usize,
    pub effort_idx: usize,
}

impl ModelPickerModal {
    pub fn new(entries: Vec<ModelPickerEntry>, current_effort: Option<&str>) -> Self {
        let selected = entries.iter().position(|e| e.is_active).unwrap_or(0);
        let init_effort = current_effort
            .or_else(|| entries.get(selected).and_then(|e| e.default_effort.as_deref()))
            .unwrap_or("medium");
        let effort_idx = PICKER_EFFORTS
            .iter()
            .position(|&l| l == init_effort)
            .unwrap_or(1);
        Self {
            entries,
            selected,
            effort_idx,
        }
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
        self.effort_idx = if self.effort_idx == 0 {
            PICKER_EFFORTS.len() - 1
        } else {
            self.effort_idx - 1
        };
    }

    pub fn next_effort(&mut self) {
        self.effort_idx = (self.effort_idx + 1) % PICKER_EFFORTS.len();
    }

    pub fn selected_effort(&self) -> &'static str {
        PICKER_EFFORTS[self.effort_idx]
    }

    pub fn selected_entry(&self) -> Option<&ModelPickerEntry> {
        self.entries.get(self.selected)
    }

    fn sync_default_effort(&mut self) {
        if let Some(def) = self
            .entries
            .get(self.selected)
            .and_then(|e| e.default_effort.as_deref())
            && let Some(idx) = PICKER_EFFORTS.iter().position(|&l| l == def)
        {
            self.effort_idx = idx;
        }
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

#[derive(Debug, Clone, Default)]
pub struct RowCopyMeta {
    /// Display columns of decorative left gutter to strip when drag-copying
    /// (e.g. `2` for `"│ "`, `4` for `"  │ "`, `6` for `"  in│ "`, `7` for `"  out│ "`).
    pub gutter_cols: usize,
    /// How this visual row joins with the preceding visual row when drag-selected together.
    pub wrap_join: WrapJoin,
    /// Optional raw text copied verbatim on a single click (e.g. fenced code block `[copy]`).
    pub copy_payload: Option<String>,
}

pub enum Overlay {
    None,
    Rewind(RewindModal),
    ModelPicker(ModelPickerModal),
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
    pub quota_info: Option<String>,
    pub keepwarm: KeepwarmState,

    pub input: String,
    pub cursor_byte: usize,
    pub focus: FocusMode,
    pub selected_block: Option<usize>,

    pub scroll_mode: ScrollMode,
    pub scroll_top: usize,
    pub last_total_lines: usize,
    pub last_viewport_height: usize,
    pub last_input_width: u16,
    /// Screen row (0-based) of the prompt box's top border from the most recent draw.
    pub last_input_top_row: usize,
    /// For mouse click-to-toggle: maps screen row (0..screen_height) -> block index.
    pub visible_row_blocks: Vec<Option<usize>>,
    /// Plain text of each visible screen row (0..screen_height) for drag-to-copy.
    pub visible_row_texts: Vec<String>,
    /// Per-row copy metadata (gutter width, soft-wrap join mode, one-click copy payload).
    pub visible_row_meta: Vec<RowCopyMeta>,
    /// Mouse drag selection in screen coordinates: `(screen_row, col)`.
    pub selection_anchor: Option<(usize, u16)>,
    pub selection_head: Option<(usize, u16)>,
    /// Transient status-bar notice (e.g. "copied 42 chars"), expires after a few seconds.
    pub status_notice: Option<(String, Instant)>,

    pub overlay: Overlay,
    pub custom_title: Option<String>,
    pub new_build_available: bool,
    pub reload_session_id: Option<String>,
    pub should_quit: bool,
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
        let blocks = hydrate_timeline(timeline);
        let initial_scroll = if blocks.is_empty() {
            ScrollMode::AnchorTurn { anchor_block: 0 }
        } else {
            ScrollMode::Bottom
        };

        Self {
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
            quota_info: None,
            keepwarm: KeepwarmState::Off,
            input: String::new(),
            cursor_byte: 0,
            focus: FocusMode::Input,
            selected_block: None,
            scroll_mode: initial_scroll,
            scroll_top: 0,
            last_total_lines: 0,
            last_viewport_height: 20,
            last_input_width: 78,
            last_input_top_row: 0,
            visible_row_blocks: Vec::new(),
            visible_row_texts: Vec::new(),
            visible_row_meta: Vec::new(),
            selection_anchor: None,
            selection_head: None,
            status_notice: None,
            overlay: Overlay::None,
            custom_title: None,
            new_build_available: false,
            reload_session_id: None,
            should_quit: false,
        }
    }

    /// The in-flight turn/command ended (finished, failed, or cancelled).
    pub fn stop_streaming(&mut self) {
        self.streaming = false;
        self.cancelling = false;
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

    pub fn push_user_turn(&mut self, prompt: String) {
        let anchor_block = self.blocks.len();
        self.blocks.push(Block::User { text: prompt });
        self.streaming = true;
        // Anchor viewport at the start of this turn so streaming NEVER drags user to the bottom.
        self.scroll_mode = ScrollMode::AnchorTurn { anchor_block };
    }

    /// Format the terminal tab/window title: `<workspace>[: <custom>] · zoe`, prefixed with `● `
    /// while streaming so active tabs stand out at a glance. Control characters are stripped so
    /// OSC title sequences can never be broken.
    pub fn terminal_title(&self) -> String {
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
        self.last_input_tokens = 0;
        self.last_cached_tokens = 0;
        if !self.streaming {
            self.scroll_mode = ScrollMode::Bottom;
        }
    }

    pub fn push_notice(&mut self, text: impl Into<String>, is_error: bool) {
        self.blocks.push(Block::Notice {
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

        self.last_total_lines = total_lines;
        self.last_viewport_height = viewport_height.max(1);
        let max_scroll = total_lines.saturating_sub(viewport_height);

        match self.scroll_mode {
            ScrollMode::Bottom => {
                self.scroll_top = max_scroll;
            }
            ScrollMode::Manual => {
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

    pub fn jump_bottom(&mut self) {
        self.scroll_mode = ScrollMode::Bottom;
        self.scroll_top = self.last_total_lines.saturating_sub(self.last_viewport_height);
    }

    pub fn toggle_latest_collapsible(&mut self) {
        if let Some(b) = self.blocks.iter_mut().rev().find(|b| b.is_collapsible()) {
            b.toggle_expanded();
        }
    }

    pub fn set_all_collapsible(&mut self, expanded: bool) {
        for b in &mut self.blocks {
            b.set_expanded(expanded);
        }
    }

    pub fn select_next_collapsible(&mut self, backwards: bool) {
        let indices: Vec<usize> = self
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.is_collapsible())
            .map(|(i, _)| i)
            .collect();
        if indices.is_empty() {
            self.selected_block = None;
            return;
        }
        let next = match self.selected_block {
            None => {
                if backwards {
                    *indices.last().unwrap()
                } else {
                    indices[0]
                }
            }
            Some(cur) => {
                let pos = indices.iter().position(|&i| i == cur).unwrap_or(0);
                if backwards {
                    indices[pos.saturating_sub(1)]
                } else {
                    indices[(pos + 1).min(indices.len() - 1)]
                }
            }
        };
        self.selected_block = Some(next);
    }

    pub fn insert_char(&mut self, ch: char) {
        self.input.insert(self.cursor_byte, ch);
        self.cursor_byte += ch.len_utf8();
    }

    /// Insert pasted text at the cursor, normalizing CRLF/CR to LF and dropping
    /// control characters other than newline and tab.
    pub fn paste_text(&mut self, text: &str) {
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
        if self.cursor_byte == 0 {
            return;
        }
        let prev = prev_grapheme_boundary(&self.input, self.cursor_byte);
        self.input.drain(prev..self.cursor_byte);
        self.cursor_byte = prev;
    }

    pub fn delete_forward(&mut self) {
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
        let pos = self.cursor_byte.min(self.input.len());
        let line_start = self.input[..pos].rfind('\n').map_or(0, |i| i + 1);
        if line_start < pos {
            self.input.drain(line_start..pos);
            self.cursor_byte = line_start;
        }
    }

    pub fn kill_to_end(&mut self) {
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
        let pos = self.cursor_byte.min(self.input.len());
        if pos == 0 {
            return;
        }
        let cut = prev_word_boundary(&self.input, pos);
        self.input.drain(cut..pos);
        self.cursor_byte = cut;
    }

    pub fn kill_word_forward(&mut self) {
        let pos = self.cursor_byte.min(self.input.len());
        if pos >= self.input.len() {
            return;
        }
        let end = next_word_boundary(&self.input, pos);
        self.input.drain(pos..end);
    }

    pub fn move_cursor_up(&mut self) {
        let layout = compute_input_layout(&self.input, self.cursor_byte, self.last_input_width, usize::MAX);
        if layout.abs_cursor_row == 0 {
            return;
        }
        let target_row = &layout.all_rows[layout.abs_cursor_row - 1];
        self.cursor_byte = byte_offset_for_col(&self.input, target_row, layout.cursor_col);
    }

    pub fn move_cursor_down(&mut self) {
        let layout = compute_input_layout(&self.input, self.cursor_byte, self.last_input_width, usize::MAX);
        if layout.abs_cursor_row + 1 >= layout.all_rows.len() {
            return;
        }
        let target_row = &layout.all_rows[layout.abs_cursor_row + 1];
        self.cursor_byte = byte_offset_for_col(&self.input, target_row, layout.cursor_col);
    }

    pub fn take_input(&mut self) -> String {
        self.cursor_byte = 0;
        std::mem::take(&mut self.input)
    }

    /// Place the input cursor at the clicked screen position if it falls inside the prompt box.
    pub fn click_input_at(&mut self, screen_row: usize, col: u16) -> bool {
        if self.last_input_top_row == 0 || screen_row <= self.last_input_top_row {
            return false;
        }
        let rel_row = screen_row - self.last_input_top_row - 1;
        let layout = compute_input_layout(&self.input, self.cursor_byte, self.last_input_width, 6);
        let Some(row) = layout.visible_rows.get(rel_row) else {
            return false;
        };
        let inner_col = col.saturating_sub(1);
        self.cursor_byte = byte_offset_for_col(&self.input, row, inner_col);
        self.focus = FocusMode::Input;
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
        for row in start_row..=end_row {
            let line = self.visible_row_texts.get(row).map(String::as_str).unwrap_or("");
            let meta = self.visible_row_meta.get(row);
            let gutter = meta.map_or(0, |m| m.gutter_cols);
            let wrap_join = meta.map_or(WrapJoin::Newline, |m| m.wrap_join);

            let col_start = if row == start_row {
                let c = c0 as usize;
                if gutter > 0 && c < gutter { gutter } else { c }
            } else {
                gutter
            };
            let col_end = if row == end_row { c1 as usize } else { usize::MAX };

            let next_is_soft = row < end_row
                && self
                    .visible_row_meta
                    .get(row + 1)
                    .is_some_and(|m| m.wrap_join != WrapJoin::Newline);

            let slice = slice_by_display_cols(line, col_start, col_end);
            let piece = if next_is_soft {
                slice.as_str()
            } else {
                slice.trim_end()
            };

            if row > start_row {
                match wrap_join {
                    WrapJoin::Newline => out.push('\n'),
                    WrapJoin::Direct => {}
                    WrapJoin::Space => out.push(' '),
                }
            }
            out.push_str(piece);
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
        let mut row_start = line_start;
        let mut row_text = String::new();
        let mut col = 0usize;

        for (rel_off, g) in logical.grapheme_indices(true) {
            let abs_off = line_start + rel_off;
            let gw = grapheme_display_width(g);

            if col > 0 && col + gw > w_limit {
                all_rows.push(InputRow {
                    start: row_start,
                    end: abs_off,
                    text: std::mem::take(&mut row_text),
                });
                row_start = abs_off;
                col = 0;
            }

            if !cursor_placed && cursor_byte <= abs_off {
                abs_cursor_row = all_rows.len();
                cursor_col = col;
                cursor_placed = true;
            }

            if g == "\t" {
                row_text.push(' ');
            } else {
                row_text.push_str(g);
            }
            col += gw;
        }

        if !cursor_placed && cursor_byte <= line_end {
            if col >= w_limit {
                // Row is completely full: push it and place cursor at col 0 of the next visual row
                // so the hardware cursor sits cleanly where the next typed character will appear.
                all_rows.push(InputRow {
                    start: row_start,
                    end: line_end,
                    text: std::mem::take(&mut row_text),
                });
                row_start = line_end;
                col = 0;
            }
            abs_cursor_row = all_rows.len();
            cursor_col = col;
            cursor_placed = true;
        }

        all_rows.push(InputRow {
            start: row_start,
            end: line_end,
            text: row_text,
        });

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
    let scroll_row = if all_rows.len() <= max_vis {
        0
    } else if abs_cursor_row >= max_vis {
        (abs_cursor_row + 1 - max_vis).min(all_rows.len().saturating_sub(max_vis))
    } else {
        0
    };
    let end_vis = (scroll_row + max_vis).min(all_rows.len());
    let visible_rows = all_rows[scroll_row..end_vis].to_vec();
    let cursor_row_in_view = abs_cursor_row.saturating_sub(scroll_row) as u16;

    InputLayout {
        all_rows,
        visible_rows,
        scroll_row,
        abs_cursor_row,
        cursor_col: cursor_col.min(w_limit.saturating_sub(1)) as u16,
        cursor_row_in_view,
    }
}

fn byte_offset_for_col(text: &str, row: &InputRow, target_col: u16) -> usize {
    let slice = &text[row.start..row.end];
    let mut col = 0usize;
    let target = target_col as usize;
    for (rel_off, g) in slice.grapheme_indices(true) {
        let gw = grapheme_display_width(g);
        if col + gw > target {
            return row.start + rel_off;
        }
        col += gw;
    }
    row.end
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

/// Rebuild display blocks from the persisted timeline (messages + context boundaries).
pub fn hydrate_timeline(timeline: &[TimelineEntry]) -> Vec<Block> {
    let mut blocks = Vec::new();
    for entry in timeline {
        match entry {
            TimelineEntry::Message(msg) => hydrate_message(msg, &mut blocks),
            TimelineEntry::Boundary { kind, summary } => {
                blocks.push(Block::divider(*kind, summary.clone()))
            }
        }
    }
    blocks
}

fn hydrate_message(msg: &Message, blocks: &mut Vec<Block>) {
    match msg.role {
        Role::User => {
            for b in &msg.content {
                match b {
                    ContentBlock::Text { text } if !text.is_empty() => {
                        blocks.push(Block::User { text: text.clone() });
                    }
                    ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                        snapshot_step,
                        ..
                    } => {
                        if let Some(Block::Tool {
                            output,
                            done,
                            is_error: err,
                            snapshot_step: step,
                            ..
                        }) = blocks.iter_mut().rev().find(
                            |blk| matches!(blk, Block::Tool { id, .. } if id == tool_use_id),
                        ) {
                            *output = content.clone();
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
                    ContentBlock::Thinking { text, .. } if !text.is_empty() => {
                        blocks.push(Block::Thinking {
                            text: text.clone(),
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
                        ..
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
        st.blocks.push(Block::User { text: "old".into() });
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
        st.blocks.push(Block::User { text: "q".into() });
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
        st.blocks.push(Block::User { text: "old".into() });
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

        st.set_all_collapsible(true);
        assert!(matches!(st.blocks[0], Block::Thinking { expanded: true, .. }));
    }

    #[test]
    fn cjk_input_layout_tracks_wide_cursor_and_wraps() {
        // Each CJK char is 2 cells wide: "你好世界" = 8 cells.
        let text = "你好世界";
        let layout = compute_input_layout(text, text.len(), 6, 6);
        // Width 6 holds 3 CJK chars ("你好世" = 6 cells), wrapping "界" onto row 1.
        assert_eq!(layout.visible_rows.len(), 2);
        assert_eq!(layout.visible_rows[0].text, "你好世");
        assert_eq!(layout.visible_rows[1].text, "界");
        assert_eq!(layout.cursor_row_in_view, 1);
        assert_eq!(layout.cursor_col, 2);

        // Cursor after "你" (3 bytes, 2 display cells).
        let mid = compute_input_layout(text, "你".len(), 10, 6);
        assert_eq!(mid.cursor_row_in_view, 0);
        assert_eq!(mid.cursor_col, 2);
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
            TimelineEntry::Message(Message::user_text("hi")),
            TimelineEntry::Boundary { kind: BoundaryKind::Clear, summary: None },
            TimelineEntry::Message(Message::user_text("again")),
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
        assert!(!st.blocks[1].toggle_expanded());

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
            TimelineEntry::Message(Message::user_text("hi")),
            TimelineEntry::Boundary { kind: BoundaryKind::Clear, summary: Some(brief.clone()) },
            TimelineEntry::Message(Message::user_text("again")),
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
        let blocks = hydrate_timeline(&[TimelineEntry::Message(restored)]);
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
        let blocks = hydrate_timeline(&[TimelineEntry::Message(structured)]);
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
        let blocks = hydrate_timeline(&[TimelineEntry::Message(legacy)]);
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
    fn terminal_title_shows_workspace_streaming_and_custom_title() {
        let mut s = AppState::new(
            "gemini-4-neon".into(),
            "sess".into(),
            "/Users/me/Desktop/Project/demo".into(),
            1234,
            true,
            &[],
        );
        assert_eq!(s.terminal_title(), "demo · zoe");

        s.streaming = true;
        assert_eq!(s.terminal_title(), "● demo · zoe");

        s.custom_title = Some("auth\x1b]0;refactor\n".into());
        assert_eq!(s.terminal_title(), "● demo: auth ]0;refactor · zoe");

        s.streaming = false;
        assert_eq!(s.terminal_title(), "demo: auth ]0;refactor · zoe");

        s.custom_title = None;
        assert_eq!(s.terminal_title(), "demo · zoe");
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
            RowCopyMeta { gutter_cols: 2, wrap_join: WrapJoin::Newline, copy_payload: None },
            RowCopyMeta { gutter_cols: 2, wrap_join: WrapJoin::Direct, copy_payload: None },
            RowCopyMeta { gutter_cols: 2, wrap_join: WrapJoin::Newline, copy_payload: None },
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
            RowCopyMeta { gutter_cols: 0, wrap_join: WrapJoin::Newline, copy_payload: None },
            RowCopyMeta { gutter_cols: 0, wrap_join: WrapJoin::Space, copy_payload: None },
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
}

fn sanitize_title_fragment(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}
