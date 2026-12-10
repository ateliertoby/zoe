//! Inline rewind mode (`Ctrl+R` / `/rewind`): pick a prompt in the conversation to undo, step
//! forward into undone turns, or switch between sibling branches.

use super::state::{AppState, Block, Overlay, ScrollMode, format_diffs};
use crate::agent::{Agent, CheckoutReport, RewindScope};
use crate::physics::snapshot::FileDiff;
use crate::session::{RewindChain, RewindTurn, TimelineEntry, TreePromptRow};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::collections::HashMap;

/// `(added, modified, deleted)` file counts.
pub type FileDelta = (usize, usize, usize);

/// Everything the rewind UI shows, loaded by the worker. Read-only: nothing is checked out.
#[derive(Debug, Clone)]
pub struct RewindView {
    pub session_id: String,
    pub head_id: u64,
    pub chain: RewindChain,
    pub tree: Vec<TreePromptRow>,
    pub current_step: usize,
    /// File changes from the current disk step to each step a turn can restore.
    pub deltas: HashMap<usize, FileDelta>,
    /// Timeline of `chain`, including turns ahead of the head.
    pub preview: Vec<TimelineEntry>,
}

impl RewindView {
    /// View of the branch through node `through`.
    pub fn load(agent: &Agent, through: u64) -> Self {
        let session = agent.session();
        let snapshots = agent.physics().snapshots();
        let current_step = snapshots.timeline().current_step;
        let chain = session.turn_chain_at(through);
        let tree = session.tree_overview();
        let mut deltas = HashMap::new();
        let steps = chain
            .turns
            .iter()
            .flat_map(|t| [t.pre_snapshot_step, t.post_snapshot_step])
            .chain(tree.iter().map(|r| r.post_snapshot_step))
            .flatten();
        for step in steps {
            if !deltas.contains_key(&step)
                && let Some(d) = snapshots.change_summary(current_step, step)
            {
                deltas.insert(step, (d.added.len(), d.modified.len(), d.deleted.len()));
            }
        }
        Self {
            session_id: session.id().to_string(),
            head_id: session.head_id(),
            preview: session.timeline_preview_at(through),
            chain,
            tree,
            current_step,
            deltas,
        }
    }
}

/// A checkout for the worker to run.
#[derive(Debug, Clone)]
pub struct CheckoutRequest {
    /// Session the node IDs belong to; a rollover in between voids the request.
    pub session_id: String,
    pub head_id: u64,
    pub step: Option<usize>,
    pub scope: RewindScope,
    pub restored_prompt: Option<String>,
    /// Past-tense outcome for the status notice.
    pub label: String,
}

/// A finished checkout.
#[derive(Debug)]
pub struct CheckedOut {
    pub timeline: Vec<TimelineEntry>,
    pub ahead_turns: usize,
    pub report: CheckoutReport,
    pub label: String,
}

/// Run `req` on the agent.
pub fn run_checkout(agent: &mut Agent, req: CheckoutRequest) -> anyhow::Result<CheckedOut> {
    if agent.session().id() != req.session_id {
        anyhow::bail!("the session rolled over meanwhile; press Ctrl+R again");
    }
    let report = agent.checkout_node(req.head_id, req.step, req.scope, req.restored_prompt)?;
    Ok(CheckedOut {
        timeline: agent.session().timeline(),
        ahead_turns: report.ahead_turns,
        report,
        label: req.label,
    })
}

#[derive(Debug, Clone)]
pub struct DiffPane {
    pub step: usize,
    pub lines: Vec<String>,
    pub scroll: usize,
    pub byte_mode: bool,
}

impl DiffPane {
    fn scroll_by(&mut self, delta: isize) {
        let max = self.lines.len().saturating_sub(1);
        self.scroll = self.scroll.saturating_add_signed(delta).min(max);
    }
}

/// Popup on top of the inline rewind mode.
#[derive(Debug, Clone)]
pub enum RewindPane {
    None,
    Diff(DiffPane),
    /// Branch tree with the selected row.
    Tree(usize),
}

/// The live conversation view, set aside while the rewind mode is showing its own.
struct SavedView {
    blocks: Vec<Block>,
    deferred_timeline: Vec<TimelineEntry>,
    deferred_owner: String,
    deferred_parent_session_id: Option<String>,
    scroll_mode: ScrollMode,
    scroll_top: usize,
    selected_block: Option<usize>,
    selected_code: Option<(usize, usize)>,
    code_pan_x: HashMap<(usize, usize), usize>,
}

pub struct InlineRewind {
    pub view: RewindView,
    /// Index into `view.chain.turns`, or `None` when parked at the live prompt bar (current HEAD).
    pub selected: Option<usize>,
    pub scope: RewindScope,
    pub pane: RewindPane,
    /// Prompt of the inactive sibling branch being previewed.
    previewed_fork: Option<u64>,
    saved: SavedView,
}

/// What Enter would do to the selected turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RewindIntent {
    Undo,
    StepForward,
    SwitchBranch,
}

/// Work for the caller to hand to the worker.
#[derive(Debug)]
pub enum RewindAction {
    PreviewBranch { user_node_id: u64, delta: isize },
    LoadDiff { from: usize, to: usize, bytes: bool },
    Checkout(CheckoutRequest),
}

impl InlineRewind {
    /// Number of active (non-ahead) turns before the current HEAD boundary.
    pub fn active_count(&self) -> usize {
        self.view.chain.turns.iter().take_while(|t| !t.is_ahead).count()
    }

    pub fn turn(&self) -> Option<&RewindTurn> {
        self.selected.and_then(|i| self.view.chain.turns.get(i))
    }

    pub fn intent(&self) -> Option<RewindIntent> {
        let turn = self.turn()?;
        Some(if !turn.is_ahead {
            RewindIntent::Undo
        } else if self.previewed_fork == Some(turn.user_node_id) {
            RewindIntent::SwitchBranch
        } else {
            RewindIntent::StepForward
        })
    }

    /// `(head, disk step)` Enter would check out, or `None` when parked at current HEAD.
    pub fn target(&self) -> Option<(u64, Option<usize>)> {
        let turn = self.turn()?;
        let landing = match self.intent()? {
            RewindIntent::Undo => return Some((turn.parent_node_id, turn.pre_snapshot_step)),
            RewindIntent::StepForward => turn,
            RewindIntent::SwitchBranch => self.view.chain.turns.last().unwrap_or(turn),
        };
        Some((landing.turn_end_node_id, landing.post_snapshot_step))
    }

    /// Effect on the disk of restoring `step`, e.g. `files: +0 ~2 -0`.
    pub fn files_label(&self, step: Option<usize>) -> String {
        match step {
            _ if self.scope == RewindScope::ConversationOnly => "files unchanged".into(),
            None => "no disk snapshot, files unchanged".into(),
            Some(s) => match self.view.deltas.get(&s) {
                Some((a, m, d)) => format!("files: +{a} ~{m} -{d}"),
                None => format!("files: step #{s}"),
            },
        }
    }

    fn request(&self, head_id: u64, step: Option<usize>, label: String) -> CheckoutRequest {
        CheckoutRequest {
            session_id: self.view.session_id.clone(),
            head_id,
            step,
            scope: self.scope,
            restored_prompt: None,
            label: format!("{label} ({})", self.files_label(step)),
        }
    }

    pub fn saved_blocks_mut(&mut self) -> &mut Vec<Block> {
        &mut self.saved.blocks
    }
}

impl AppState {
    /// Enter the inline rewind mode (no-op while busy or when there is nothing to rewind).
    pub fn enter_rewind(&mut self, view: RewindView) {
        if self.streaming || self.rewind.is_some() || !matches!(self.overlay, Overlay::None) {
            return;
        }
        let turns = &view.chain.turns;
        if turns.is_empty() {
            self.set_status_notice("nothing to rewind yet");
            return;
        }
        // The live view lacks turns ahead of the head (and prompts it never displayed).
        let needs_preview = turns.iter().any(|t| t.is_ahead || !self.knows_node(t.user_node_id));
        let saved = SavedView {
            blocks: self.blocks.clone(),
            deferred_timeline: self.deferred_timeline.clone(),
            deferred_owner: self.deferred_owner.clone(),
            deferred_parent_session_id: self.deferred_parent_session_id.clone(),
            scroll_mode: self.scroll_mode,
            scroll_top: self.scroll_top,
            selected_block: self.selected_block,
            selected_code: self.selected_code,
            code_pan_x: self.code_pan_x.clone(),
        };
        self.clear_selection();
        if needs_preview {
            self.replace_timeline(&view.preview);
        }
        // Start parked at the live prompt bar (current HEAD); the first ↑ selects the latest turn.
        self.rewind = Some(InlineRewind {
            view,
            selected: None,
            scope: RewindScope::Both,
            pane: RewindPane::None,
            previewed_fork: None,
            saved,
        });
    }

    /// Show a sibling branch, selecting its prompt `select`.
    pub fn preview_branch(&mut self, view: RewindView, select: u64) {
        let Some(selected) = view.chain.turns.iter().position(|t| t.user_node_id == select) else {
            return;
        };
        if self.rewind.is_none() {
            return;
        }
        self.replace_timeline(&view.preview);
        if let Some(r) = &mut self.rewind {
            r.previewed_fork = view.chain.turns[selected].is_ahead.then_some(select);
            r.selected = Some(selected);
            r.view = view;
        }
        self.focus_rewind_turn();
    }

    /// Leave the rewind mode, restoring the live view exactly as it was.
    pub fn exit_rewind(&mut self) {
        let Some(r) = self.rewind.take() else { return };
        let v = r.saved;
        self.blocks = v.blocks;
        self.deferred_timeline = v.deferred_timeline;
        self.deferred_owner = v.deferred_owner;
        self.deferred_parent_session_id = v.deferred_parent_session_id;
        self.scroll_mode = v.scroll_mode;
        self.scroll_top = v.scroll_top;
        self.selected_block = v.selected_block;
        self.selected_code = v.selected_code;
        self.code_pan_x = v.code_pan_x;
        self.pending_reveal = None;
        self.scroll_pin = None;
        self.render_cache.clear();
    }

    /// Apply a finished checkout to the screen.
    pub fn apply_checked_out(&mut self, out: CheckedOut) {
        self.exit_rewind();
        if out.report.scope != RewindScope::DiskOnly {
            // Rows of `!` jobs that are still running are not in the log yet.
            let running: Vec<Block> = self
                .blocks
                .iter()
                .filter(|b| matches!(b, Block::ShellJob { running: true, .. }))
                .cloned()
                .collect();
            self.replace_timeline(&out.timeline);
            self.blocks.extend(running);
            self.ahead_turns = out.ahead_turns;
            if self.rewind_prefill.take().is_some_and(|p| p == self.input) {
                self.take_input();
            }
            if let Some(prompt) = out.report.restored_prompt {
                self.prefill_input(prompt);
                self.rewind_prefill = Some(self.input.clone());
            }
        }
        self.set_status_notice(format!("[rewind] {}", out.label));
    }

    pub fn set_rewind_diff(&mut self, res: Result<Vec<FileDiff>, String>) {
        if let Some(RewindPane::Diff(d)) = self.rewind.as_mut().map(|r| &mut r.pane) {
            d.scroll = 0;
            d.lines = match res {
                Ok(diffs) => format_diffs(&diffs, "(no file changes)"),
                Err(e) => vec![format!("diff error: {e}")],
            };
        }
    }

    fn knows_node(&self, id: u64) -> bool {
        self.block_of_node(id).is_some()
            || self.deferred_timeline.iter().any(
                |e| matches!(e, TimelineEntry::Message { node_id: Some(n), .. } if *n == id),
            )
    }

    fn block_of_node(&self, id: u64) -> Option<usize> {
        self.blocks
            .iter()
            .position(|b| matches!(b, Block::User { node_id: Some(n), .. } if *n == id))
    }

    /// Block highlighted by the rewind mode.
    pub fn rewind_block(&self) -> Option<usize> {
        self.block_of_node(self.rewind.as_ref()?.turn()?.user_node_id)
    }

    /// Scroll the selected turn to the top of the viewport, loading older history as needed.
    fn focus_rewind_turn(&mut self) {
        let Some(id) = self.rewind.as_ref().and_then(|r| r.turn()).map(|t| t.user_node_id) else {
            return;
        };
        while self.block_of_node(id).is_none() && !self.deferred_timeline.is_empty() {
            self.load_earlier_history();
        }
        if let Some(idx) = self.block_of_node(id) {
            self.scroll_mode = ScrollMode::Manual;
            self.scroll_pin = Some((idx, 0));
        }
    }

    /// Turn number of the selected turn as shown on its turn rule.
    pub fn rewind_turn_number(&self) -> usize {
        match self.rewind_block() {
            Some(idx) => {
                let shown = &self.blocks[..=idx];
                let users = shown.iter().filter(|b| matches!(b, Block::User { .. })).count();
                self.turn_offset() + users
            }
            None => self.rewind.as_ref().and_then(|r| r.selected).map_or(0, |s| s + 1),
        }
    }

    /// Mouse wheel in the rewind mode.
    pub fn rewind_scroll(&mut self, delta: isize) {
        match self.rewind.as_mut().map(|r| &mut r.pane) {
            Some(RewindPane::Diff(d)) => d.scroll_by(delta),
            Some(RewindPane::Tree(_)) => self.move_tree_row(delta.signum()),
            _ => self.scroll_by(delta),
        }
    }

    fn move_tree_row(&mut self, delta: isize) {
        if let Some(r) = &mut self.rewind
            && let RewindPane::Tree(row) = &mut r.pane
        {
            *row = row.saturating_add_signed(delta).min(r.view.tree.len().saturating_sub(1));
        }
    }

    fn move_rewind_turn(&mut self, delta: isize) {
        let Some(r) = &mut self.rewind else { return };
        let len = r.view.chain.turns.len();
        let active = r.active_count();
        let on_live_chain = r.previewed_fork.is_none();
        let next = match (r.selected, delta.signum()) {
            (None, -1) => active.checked_sub(1),
            (None, 1) => (active < len).then_some(active),
            (Some(i), -1) if on_live_chain && i == active => None,
            (Some(i), -1) => Some(i.saturating_sub(1)),
            (Some(i), 1) if on_live_chain && i + 1 == active => None,
            (Some(i), 1) => Some((i + 1).min(len - 1)),
            (cur, _) => cur,
        };
        if next == r.selected {
            return;
        }
        r.selected = next;
        if next.is_some() {
            self.focus_rewind_turn();
        } else {
            let (mode, top) = {
                let r = self.rewind.as_ref().unwrap();
                (r.saved.scroll_mode, r.saved.scroll_top)
            };
            self.scroll_mode = mode;
            self.scroll_top = top;
            self.scroll_pin = None;
        }
    }

    /// Leave the rewind mode and hand `req` to the worker, unless it would do nothing.
    fn confirm_rewind(&mut self, req: CheckoutRequest) -> Option<RewindAction> {
        if req.scope == RewindScope::DiskOnly && req.step.is_none() {
            self.set_status_notice("no disk snapshot recorded for this turn");
            return None;
        }
        self.exit_rewind();
        self.streaming = true;
        self.set_status_notice("rewinding...");
        Some(RewindAction::Checkout(req))
    }

    /// Handle a key in the inline rewind mode.
    pub fn handle_rewind_key(&mut self, key: KeyEvent) -> Option<RewindAction> {
        if key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT | KeyModifiers::SUPER) {
            return None;
        }
        let code = match key.code {
            KeyCode::Char(c) if c.is_ascii_uppercase() => KeyCode::Char(c.to_ascii_lowercase()),
            other => other,
        };
        let number = self.rewind_turn_number();
        let r = self.rewind.as_mut()?;
        let current_step = r.view.current_step;
        match &mut r.pane {
            RewindPane::Diff(d) => {
                match code {
                    KeyCode::Esc | KeyCode::Char('d' | 'q') => r.pane = RewindPane::None,
                    KeyCode::Up | KeyCode::Char('k') => d.scroll_by(-1),
                    KeyCode::Down | KeyCode::Char('j') => d.scroll_by(1),
                    KeyCode::PageUp => d.scroll_by(-10),
                    KeyCode::PageDown => d.scroll_by(10),
                    KeyCode::Char('b') => {
                        d.byte_mode = !d.byte_mode;
                        return Some(RewindAction::LoadDiff {
                            from: current_step,
                            to: d.step,
                            bytes: d.byte_mode,
                        });
                    }
                    _ => {}
                }
                return None;
            }
            RewindPane::Tree(row) => {
                match code {
                    KeyCode::Esc | KeyCode::Char('t' | 'q') => r.pane = RewindPane::None,
                    KeyCode::Up | KeyCode::Char('k') => self.move_tree_row(-1),
                    KeyCode::Down | KeyCode::Char('j') => self.move_tree_row(1),
                    KeyCode::PageUp => self.move_tree_row(-10),
                    KeyCode::PageDown => self.move_tree_row(10),
                    KeyCode::Enter => {
                        let row = r.view.tree.get(*row)?;
                        let snippet: String = row.prompt_snippet.chars().take(40).collect();
                        let req = r.request(
                            row.turn_end_node_id,
                            row.post_snapshot_step,
                            format!("jumped to \"{snippet}\""),
                        );
                        return self.confirm_rewind(req);
                    }
                    _ => {}
                }
                return None;
            }
            RewindPane::None => {}
        }
        match code {
            KeyCode::Esc | KeyCode::Char('q') => self.exit_rewind(),
            KeyCode::Up | KeyCode::Char('k') => self.move_rewind_turn(-1),
            KeyCode::Down | KeyCode::Char('j') => self.move_rewind_turn(1),
            KeyCode::PageUp => self.scroll_by(-10),
            KeyCode::PageDown => self.scroll_by(10),
            KeyCode::Left | KeyCode::Char('h') | KeyCode::Right | KeyCode::Char('l') => {
                let Some(t) = r.turn() else { return None };
                let back = matches!(code, KeyCode::Left | KeyCode::Char('h'));
                let edge = if back { 1 } else { t.branch_count };
                if t.branch_index != edge {
                    return Some(RewindAction::PreviewBranch {
                        user_node_id: t.user_node_id,
                        delta: if back { -1 } else { 1 },
                    });
                }
            }
            KeyCode::Char('m') => r.scope = r.scope.next(),
            KeyCode::Char('t') => {
                let at = r
                    .turn()
                    .or_else(|| r.active_count().checked_sub(1).and_then(|i| r.view.chain.turns.get(i)))
                    .map(|t| t.user_node_id);
                let row = at
                    .and_then(|id| r.view.tree.iter().position(|t| t.user_node_id == id))
                    .unwrap_or(0);
                r.pane = RewindPane::Tree(row);
            }
            KeyCode::Char('d') => {
                let Some((_, step)) = r.target() else {
                    self.set_status_notice("press ↑/↓ to pick a turn first");
                    return None;
                };
                let Some(step) = step else {
                    self.set_status_notice("no disk snapshot recorded for this turn");
                    return None;
                };
                r.pane = RewindPane::Diff(DiffPane {
                    step,
                    lines: vec!["(loading diff...)".into()],
                    scroll: 0,
                    byte_mode: false,
                });
                return Some(RewindAction::LoadDiff { from: current_step, to: step, bytes: false });
            }
            KeyCode::Enter => {
                let Some((head_id, step)) = r.target() else {
                    self.exit_rewind();
                    return None;
                };
                let Some(t) = r.turn() else { return None };
                let Some(intent) = r.intent() else { return None };
                let label = match intent {
                    RewindIntent::Undo => format!("restored to before turn #{number}"),
                    RewindIntent::StepForward => format!("stepped forward to turn #{number}"),
                    RewindIntent::SwitchBranch => {
                        format!("switched to branch {}/{}", t.branch_index, t.branch_count)
                    }
                };
                let prefill = intent == RewindIntent::Undo && r.scope != RewindScope::DiskOnly;
                let restored_prompt = prefill.then(|| t.prompt_text.clone());
                let req = CheckoutRequest { restored_prompt, ..r.request(head_id, step, label) };
                return self.confirm_rewind(req);
            }
            _ => {}
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::AgentEvent;
    use crate::session::{ContentBlock, Message, Role, Session};
    use crate::tui::state::FocusMode;

    fn say(s: &mut Session, n: &str, pre: usize) {
        s.push_with_snapshot(Message::user_text(format!("q{n}")), Some(pre)).unwrap();
        let content = vec![ContentBlock::Text { text: format!("a{n}") }];
        s.push_with_snapshot(Message { role: Role::Assistant, content }, Some(pre + 1)).unwrap();
    }

    /// `q1 a1`, then `q2 a2 q3 a3` (nodes 3..=6) and the active `q2b a2b` (7, 8).
    fn forked() -> Session {
        let mut s = Session::create_ephemeral("m");
        say(&mut s, "1", 0);
        say(&mut s, "2", 1);
        say(&mut s, "3", 2);
        s.checkout(2, None).unwrap();
        say(&mut s, "2b", 1);
        s
    }

    fn view(s: &Session, through: u64) -> RewindView {
        RewindView {
            session_id: s.id().into(),
            head_id: s.head_id(),
            chain: s.turn_chain_at(through),
            tree: s.tree_overview(),
            current_step: 2,
            deltas: HashMap::from([(0, (0, 2, 0)), (1, (1, 0, 0))]),
            preview: s.timeline_preview_at(through),
        }
    }

    fn app(s: &Session) -> AppState {
        let mut st = AppState::new("m".into(), s.id().into(), "/w".into(), 0, true, &s.timeline());
        st.ahead_turns = s.ahead_turns();
        st
    }

    fn press(st: &mut AppState, code: KeyCode) -> Option<RewindAction> {
        st.handle_rewind_key(KeyEvent::new(code, KeyModifiers::NONE))
    }

    fn checkout(st: &mut AppState) -> CheckoutRequest {
        match press(st, KeyCode::Enter) {
            Some(RewindAction::Checkout(req)) => req,
            other => panic!("expected a checkout, got {other:?}"),
        }
    }

    fn prompts(st: &AppState) -> Vec<&str> {
        st.blocks
            .iter()
            .filter_map(|b| match b {
                Block::User { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    fn draw(st: &mut AppState, w: u16, h: u16) -> Vec<String> {
        let mut term = ratatui::Terminal::new(ratatui::backend::TestBackend::new(w, h)).unwrap();
        term.draw(|f| crate::tui::render::draw(f, st)).unwrap();
        st.visible_row_texts.clone()
    }

    #[test]
    fn undo_prefills_the_prompt_and_replaces_the_conversation() {
        let mut s = forked();
        let mut st = app(&s);
        st.enter_rewind(view(&s, s.head_id()));
        assert_eq!(st.rewind.as_ref().unwrap().selected, None, "starts parked at current prompt bar");
        let rows = draw(&mut st, 100, 24);
        assert!(rows.iter().any(|r| r.contains("[both] current — press ↑ to pick a turn")), "{rows:#?}");
        assert!(!rows.iter().any(|r| r.starts_with("▶ ─")), "no turn highlighted yet: {rows:#?}");

        // First Up selects the latest active turn; Down returns to current.
        press(&mut st, KeyCode::Up);
        assert_eq!(st.rewind.as_ref().unwrap().selected, Some(1), "latest active turn");
        let rows = draw(&mut st, 100, 24);
        assert!(rows.iter().any(|r| r.contains("[both] undo turn #2  files: +1 ~0 -0")), "{rows:#?}");
        assert!(rows.iter().any(|r| r.starts_with("▶ ─") && r.contains("turn 2")), "{rows:#?}");

        press(&mut st, KeyCode::Down);
        assert_eq!(st.rewind.as_ref().unwrap().selected, None, "back to current");
        press(&mut st, KeyCode::Up);
        press(&mut st, KeyCode::Up);
        press(&mut st, KeyCode::Up);
        let req = checkout(&mut st);
        assert_eq!((req.head_id, req.step, req.scope), (0, Some(0), RewindScope::Both));
        assert_eq!(req.restored_prompt.as_deref(), Some("q1"));
        assert_eq!(req.label, "restored to before turn #1 (files: +0 ~2 -0)");
        assert!(st.rewind.is_none() && st.streaming);

        s.checkout(0, None).unwrap();
        st.stop_streaming();
        st.start_shell_job("sleep 9".into(), None);
        st.apply_checked_out(CheckedOut {
            timeline: s.timeline(),
            ahead_turns: s.ahead_turns(),
            report: CheckoutReport {
                head_id: 0,
                disk: None,
                scope: req.scope,
                ahead_turns: 2,
                restored_prompt: req.restored_prompt,
            },
            label: req.label,
        });
        assert!(prompts(&st).is_empty());
        assert!(matches!(st.blocks[..], [Block::ShellJob { running: true, .. }]));
        assert_eq!((st.input.as_str(), st.focus), ("q1", FocusMode::Input));
        st.status_notice = None;
        let rows = draw(&mut st, 100, 24);
        assert!(rows.iter().any(|r| r.contains("⎇ 2 ahead")), "{rows:#?}");

        // Redoing the turn withdraws the untouched prefill but never an edited draft.
        let redo = |s: &Session| CheckedOut {
            timeline: s.timeline(),
            ahead_turns: 0,
            report: CheckoutReport {
                head_id: 8,
                disk: None,
                scope: RewindScope::Both,
                ahead_turns: 0,
                restored_prompt: None,
            },
            label: String::new(),
        };
        s.checkout(8, None).unwrap();
        st.apply_checked_out(redo(&s));
        assert_eq!((st.input.as_str(), prompts(&st)), ("", vec!["q1", "q2b"]));
        st.prefill_input("draft".into());
        st.apply_checked_out(redo(&s));
        assert_eq!(st.input, "draft");
    }

    #[test]
    fn stepping_forward_lands_after_the_selected_turn() {
        let mut s = forked();
        s.checkout(6, None).unwrap();
        s.checkout(2, None).unwrap();
        let mut st = app(&s);
        st.enter_rewind(view(&s, 2));
        assert_eq!(prompts(&st), ["q1", "q2", "q3"], "ahead turns are shown");
        assert_eq!(st.rewind.as_ref().unwrap().selected, None);
        press(&mut st, KeyCode::Down);
        assert_eq!(st.rewind.as_ref().unwrap().intent(), Some(RewindIntent::StepForward));
        let req = checkout(&mut st);
        assert_eq!((req.head_id, req.step), (4, Some(2)));
        assert_eq!(req.restored_prompt, None);
        assert_eq!(prompts(&st), ["q1"], "live view until the worker confirms");

        // Everything undone: starts at current; Up is a no-op, Down steps forward.
        s.checkout(0, None).unwrap();
        let mut st = app(&s);
        st.enter_rewind(view(&s, 0));
        assert_eq!(st.rewind.as_ref().unwrap().selected, None);
        press(&mut st, KeyCode::Up);
        assert_eq!(st.rewind.as_ref().unwrap().selected, None);
        press(&mut st, KeyCode::Down);
        let r = st.rewind.as_ref().unwrap();
        assert_eq!((r.selected, r.target()), (Some(0), Some((2, Some(1)))));
    }

    #[test]
    fn branch_preview_switches_to_the_tip_and_esc_restores_everything() {
        let s = forked();
        let mut st = app(&s);
        st.scroll_mode = ScrollMode::Manual;
        st.scroll_top = 3;
        st.push_notice("ui only", false);
        st.enter_rewind(view(&s, s.head_id()));
        // Still parked at current: scroll is preserved until the user moves up.
        assert_eq!((st.scroll_mode, st.scroll_top), (ScrollMode::Manual, 3));
        press(&mut st, KeyCode::Up);
        assert!(press(&mut st, KeyCode::Right).is_none(), "already the last branch");
        let Some(RewindAction::PreviewBranch { user_node_id: 7, delta: -1 }) =
            press(&mut st, KeyCode::Left)
        else {
            panic!("expected a preview request");
        };
        st.preview_branch(view(&s, 3), 3);
        assert_eq!(prompts(&st), ["q1", "q2", "q3"]);
        let r = st.rewind.as_ref().unwrap();
        assert_eq!((r.intent(), r.target()), (Some(RewindIntent::SwitchBranch), Some((6, Some(3)))));
        // A specific later turn of that branch, or undoing a shared one.
        press(&mut st, KeyCode::Down);
        assert_eq!(st.rewind.as_ref().unwrap().intent(), Some(RewindIntent::StepForward));
        press(&mut st, KeyCode::Up);
        press(&mut st, KeyCode::Up);
        assert_eq!(st.rewind.as_ref().unwrap().target(), Some((0, Some(0))));

        // Notices that arrive meanwhile belong to the live conversation.
        st.push_notice("late", false);
        assert!(press(&mut st, KeyCode::Esc).is_none());
        assert!(st.rewind.is_none() && !st.streaming);
        assert_eq!(prompts(&st), ["q1", "q2b"]);
        let n = st.blocks.len();
        assert!(matches!(&st.blocks[n - 2], Block::Notice { text, .. } if text == "ui only"));
        assert!(matches!(&st.blocks[n - 1], Block::Notice { text, .. } if text == "late"));
        assert_eq!((st.scroll_mode, st.scroll_top), (ScrollMode::Manual, 3));
        // A preview that arrives after Esc is dropped.
        st.preview_branch(view(&s, 3), 3);
        assert_eq!(prompts(&st), ["q1", "q2b"]);
    }

    #[test]
    fn scope_diff_and_tree_panes() {
        let s = forked();
        let mut st = app(&s);
        st.enter_rewind(view(&s, s.head_id()));
        // Enter while parked at current exits cleanly with no checkout.
        assert!(press(&mut st, KeyCode::Enter).is_none());
        assert!(st.rewind.is_none() && !st.streaming);

        st.enter_rewind(view(&s, s.head_id()));
        press(&mut st, KeyCode::Up);
        press(&mut st, KeyCode::Char('m'));
        let req = checkout(&mut st);
        assert_eq!(req.scope, RewindScope::ConversationOnly);
        assert!(req.label.ends_with("(files unchanged)") && req.restored_prompt.is_some());

        st.streaming = false;
        st.enter_rewind(view(&s, s.head_id()));
        press(&mut st, KeyCode::Up);
        press(&mut st, KeyCode::Char('m'));
        press(&mut st, KeyCode::Char('m'));
        let req = checkout(&mut st);
        assert_eq!((req.scope, req.restored_prompt), (RewindScope::DiskOnly, None));

        st.streaming = false;
        st.enter_rewind(view(&s, s.head_id()));
        press(&mut st, KeyCode::Up);
        assert!(matches!(
            press(&mut st, KeyCode::Char('d')),
            Some(RewindAction::LoadDiff { from: 2, to: 1, bytes: false })
        ));
        st.set_rewind_diff(Err("boom".into()));
        assert!(matches!(
            press(&mut st, KeyCode::Char('b')),
            Some(RewindAction::LoadDiff { bytes: true, .. })
        ));
        draw(&mut st, 80, 20);
        press(&mut st, KeyCode::Esc);
        assert!(matches!(st.rewind.as_ref().unwrap().pane, RewindPane::None));

        press(&mut st, KeyCode::Char('t'));
        assert!(matches!(st.rewind.as_ref().unwrap().pane, RewindPane::Tree(3)));
        press(&mut st, KeyCode::Char('k'));
        for (w, h) in [(80, 20), (12, 8)] {
            draw(&mut st, w, h);
        }
        let req = checkout(&mut st);
        assert_eq!((req.head_id, req.step), (6, Some(3)), "q3's end");
    }

    #[test]
    fn rewind_mode_needs_an_idle_screen_and_at_least_one_turn() {
        let s = forked();
        let mut st = app(&s);
        st.streaming = true;
        st.enter_rewind(view(&s, s.head_id()));
        assert!(st.rewind.is_none());
        st.streaming = false;
        assert!(st.is_ready_for_inbox());
        st.enter_rewind(view(&s, s.head_id()));
        assert!(st.is_rewinding() && !st.is_ready_for_inbox(), "inbox waits out rewind");
        let empty = Session::create_ephemeral("m");
        let mut st = app(&empty);
        st.enter_rewind(view(&empty, 0));
        assert!(st.rewind.is_none());

        // Without a recorded snapshot (legacy log), disk-only has nothing to do.
        let mut legacy = Session::create_ephemeral("m");
        legacy.push(Message::user_text("q")).unwrap();
        let mut st = app(&legacy);
        st.enter_rewind(view(&legacy, 1));
        press(&mut st, KeyCode::Up);
        assert!(press(&mut st, KeyCode::Char('d')).is_none());
        press(&mut st, KeyCode::Char('m'));
        press(&mut st, KeyCode::Char('m'));
        assert!(press(&mut st, KeyCode::Enter).is_none());
        assert!(st.rewind.is_some());
    }

    #[test]
    fn selecting_a_deferred_turn_loads_it() {
        let mut s = Session::create_ephemeral("m");
        for i in 1..=100 {
            say(&mut s, &i.to_string(), i);
        }
        let mut st = app(&s);
        let before = st.blocks.len();
        st.enter_rewind(view(&s, s.head_id()));
        for _ in 0..100 {
            press(&mut st, KeyCode::Up);
        }
        assert_eq!(st.rewind_turn_number(), 1);
        let rows = draw(&mut st, 60, 20);
        assert!(rows.iter().any(|r| r == "❯ q1"), "{rows:#?}");
        press(&mut st, KeyCode::Esc);
        assert_eq!(st.blocks.len(), before);
    }

    #[test]
    fn branch_badge_renders_with_clickable_arrows() {
        let s = forked();
        let mut st = app(&s);
        let rows = draw(&mut st, 60, 20);
        let &[(row, badge)] = st.visible_badges.as_slice() else {
            panic!("one badge expected: {:?}", st.visible_badges);
        };
        assert!(rows[row].contains("◀ 2/2 ▶"), "{:?}", rows[row]);
        assert_eq!(unicode_width::UnicodeWidthStr::width(rows[row].as_str()), 60);
        let col = |c: char| rows[row].chars().position(|x| x == c).unwrap() as u16;
        assert_eq!(badge.hit(col('◀')), Some(-1));
        assert_eq!(badge.hit(col('▶')), Some(1));
        assert_eq!(badge.hit(col('/')), None);
        assert_eq!(badge.hit(0), None);
        assert_eq!(badge.user_node_id, 7);

        // A live prompt gets its badge once it is logged.
        st.ahead_turns = 1;
        st.push_user_turn("again".into());
        st.apply_agent_event(AgentEvent::PromptRecorded { node_id: 9, branch: Some((3, 3)) });
        assert_eq!(st.ahead_turns, 0);
        draw(&mut st, 60, 20);
        assert!(st.visible_badges.iter().any(|(_, b)| (b.user_node_id, b.index) == (9, 3)));

        // After a rollover the prompts on screen belong to the parent session.
        st.session_rolled_over("child".into());
        draw(&mut st, 60, 20);
        assert!(st.visible_badges.is_empty());
    }

    #[test]
    fn inline_rewind_keys_ignore_capslock_case() {
        let s = forked();
        let mut st = app(&s);
        st.enter_rewind(view(&s, s.head_id()));

        press(&mut st, KeyCode::Char('M'));
        assert_eq!(st.rewind.as_ref().unwrap().scope, RewindScope::ConversationOnly);

        press(&mut st, KeyCode::Char('T'));
        assert!(matches!(st.rewind.as_ref().unwrap().pane, RewindPane::Tree(_)));

        press(&mut st, KeyCode::Char('T'));
        assert!(matches!(st.rewind.as_ref().unwrap().pane, RewindPane::None));

        press(&mut st, KeyCode::Char('Q'));
        assert!(st.rewind.is_none());
    }
}
