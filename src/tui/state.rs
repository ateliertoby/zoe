use crate::agent::AgentEvent;
use crate::physics::proxy::{Decision, OutboundRequest};
use crate::physics::snapshot::{DiffContent, FileDiff, Snapshot};
use crate::provider::Usage;
use crate::session::{ContentBlock, Message, Role};
use tokio::sync::oneshot;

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
}

impl Block {
    pub fn is_collapsible(&self) -> bool {
        matches!(self, Block::Thinking { .. } | Block::Tool { .. })
    }

    pub fn toggle_expanded(&mut self) -> bool {
        match self {
            Block::Thinking { expanded, .. } | Block::Tool { expanded, .. } => {
                *expanded = !*expanded;
                true
            }
            _ => false,
        }
    }

    pub fn set_expanded(&mut self, value: bool) {
        match self {
            Block::Thinking { expanded, .. } | Block::Tool { expanded, .. } => {
                *expanded = value;
            }
            _ => {}
        }
    }
}

/// Reading-first viewport scroll policy:
/// - `AnchorTurn`: keeps the start of the active turn in view and NEVER yanks past it while streaming.
/// - `Manual`: user scrolled manually; viewport stays locked until user moves again.
/// - `Bottom`: user explicitly jumped to bottom (`End` / `G`).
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

pub struct PendingGuard {
    pub request: OutboundRequest,
    pub reply: oneshot::Sender<Decision>,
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

pub enum Overlay {
    None,
    Guard(PendingGuard),
    Rewind(RewindModal),
}

pub struct AppState {
    pub model: String,
    pub session_id: String,
    pub workdir: String,
    pub proxy_port: u16,
    pub sandbox_active: bool,

    pub blocks: Vec<Block>,
    pub streaming: bool,
    pub total_usage: Usage,
    pub quota_info: Option<String>,

    pub input: String,
    pub cursor_byte: usize,
    pub focus: FocusMode,
    pub selected_block: Option<usize>,

    pub scroll_mode: ScrollMode,
    pub scroll_top: usize,
    pub last_total_lines: usize,
    pub last_viewport_height: usize,
    /// For mouse click-to-toggle: maps visible row index (0..viewport_height) -> block index.
    pub visible_row_blocks: Vec<Option<usize>>,

    pub overlay: Overlay,
    /// Queued guard requests if multiple outbound requests arrive concurrently.
    pub guard_queue: Vec<PendingGuard>,
    pub should_quit: bool,
}

impl AppState {
    pub fn new(
        model: String,
        session_id: String,
        workdir: String,
        proxy_port: u16,
        sandbox_active: bool,
        existing_messages: &[Message],
    ) -> Self {
        let mut blocks = Vec::new();
        hydrate_blocks(existing_messages, &mut blocks);
        let initial_scroll = if blocks.is_empty() {
            ScrollMode::AnchorTurn { anchor_block: 0 }
        } else {
            ScrollMode::Bottom
        };

        Self {
            model,
            session_id,
            workdir,
            proxy_port,
            sandbox_active,
            blocks,
            streaming: false,
            total_usage: Usage::default(),
            quota_info: None,
            input: String::new(),
            cursor_byte: 0,
            focus: FocusMode::Input,
            selected_block: None,
            scroll_mode: initial_scroll,
            scroll_top: 0,
            last_total_lines: 0,
            last_viewport_height: 20,
            visible_row_blocks: Vec::new(),
            overlay: Overlay::None,
            guard_queue: Vec::new(),
            should_quit: false,
        }
    }

    pub fn push_user_turn(&mut self, prompt: String) {
        let anchor_block = self.blocks.len();
        self.blocks.push(Block::User { text: prompt });
        self.streaming = true;
        // Anchor viewport at the start of this turn so streaming NEVER drags user to the bottom.
        self.scroll_mode = ScrollMode::AnchorTurn { anchor_block };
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
            }
            AgentEvent::QuotaInfo(q) => {
                self.quota_info = Some(q);
            }
            AgentEvent::TurnFinished => {
                self.streaming = false;
            }
        }
    }

    pub fn enqueue_guard(&mut self, pending: PendingGuard) {
        if matches!(self.overlay, Overlay::None) {
            self.overlay = Overlay::Guard(pending);
        } else {
            self.guard_queue.push(pending);
        }
    }

    pub fn resolve_active_guard(&mut self, decision: Decision) {
        let prev = std::mem::replace(&mut self.overlay, Overlay::None);
        if let Overlay::Guard(g) = prev {
            let label = match decision {
                Decision::AllowOnce => "allowed once",
                Decision::AllowHostSession => "allowed host for session",
                Decision::Deny => "denied",
            };
            let _ = g.reply.send(decision);
            self.push_notice(
                format!(
                    "[guard] {} {} -> {label}",
                    g.request.method,
                    g.request.display_url()
                ),
                decision == Decision::Deny,
            );
        }
        if !self.guard_queue.is_empty() && matches!(self.overlay, Overlay::None) {
            let next = self.guard_queue.remove(0);
            self.overlay = Overlay::Guard(next);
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
        self.scroll_mode = ScrollMode::Manual;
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

    pub fn backspace(&mut self) {
        if self.cursor_byte == 0 {
            return;
        }
        let prev = prev_char_boundary(&self.input, self.cursor_byte);
        self.input.drain(prev..self.cursor_byte);
        self.cursor_byte = prev;
    }

    pub fn move_cursor_left(&mut self) {
        self.cursor_byte = prev_char_boundary(&self.input, self.cursor_byte);
    }

    pub fn move_cursor_right(&mut self) {
        self.cursor_byte = next_char_boundary(&self.input, self.cursor_byte);
    }

    pub fn take_input(&mut self) -> String {
        self.cursor_byte = 0;
        std::mem::take(&mut self.input)
    }
}

fn prev_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    if idx == 0 {
        return 0;
    }
    idx -= 1;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn next_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    if idx >= s.len() {
        return s.len();
    }
    idx += 1;
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn hydrate_blocks(messages: &[Message], blocks: &mut Vec<Block>) {
    for msg in messages {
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
                            blocks.push(Block::Assistant { text: text.clone() });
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
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
