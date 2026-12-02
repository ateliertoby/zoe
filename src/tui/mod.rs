pub mod clip;
pub mod render;
pub mod state;

use crate::agent::{Agent, AgentEvent};
use crate::physics::proxy::{ApprovalCallback, Decision, OutboundRequest};
use crate::physics::snapshot::{FileDiff, RewindReport, Snapshot};
use anyhow::Result;
use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, Event,
    EventStream, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, KeyboardEnhancementFlags,
    MouseButton, MouseEventKind, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use futures_util::StreamExt;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use state::{AppState, FocusMode, Overlay, PendingGuard, RewindModal};
use std::io;
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};

enum WorkerCmd {
    SendTurn(String),
    LoadTimeline,
    LoadDiff {
        from: usize,
        to: usize,
        bytes: bool,
    },
    Rewind(usize),
}

enum WorkerEvent {
    Agent(AgentEvent),
    TurnError(String),
    Timeline {
        snaps: Vec<Snapshot>,
        current_step: usize,
    },
    Diff(Result<Vec<FileDiff>, String>),
    Rewound(Result<RewindReport, String>),
}

/// Build an `ApprovalCallback` that forwards outbound guard requests into the TUI event loop.
pub fn tui_approver() -> (ApprovalCallback, mpsc::UnboundedReceiver<PendingGuard>) {
    let (tx, rx) = mpsc::unbounded_channel::<PendingGuard>();
    let cb: ApprovalCallback = Arc::new(move |request: OutboundRequest| {
        let tx = tx.clone();
        Box::pin(async move {
            let (reply_tx, reply_rx) = oneshot::channel();
            if tx.send(PendingGuard { request, reply: reply_tx }).is_err() {
                return Decision::Deny;
            }
            reply_rx.await.unwrap_or(Decision::Deny)
        })
    });
    (cb, rx)
}

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode()?;
        execute!(
            io::stdout(),
            EnterAlternateScreen,
            EnableMouseCapture,
            EnableBracketedPaste
        )?;
        // Best-effort Kitty keyboard protocol so Shift+Enter is distinguishable from Enter
        // on Ghostty / iTerm2 / Kitty / WezTerm; terminals that do not support it ignore it.
        let _ = execute!(
            io::stdout(),
            PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
        );
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = execute!(io::stdout(), PopKeyboardEnhancementFlags);
        let _ = disable_raw_mode();
        let _ = execute!(
            io::stdout(),
            DisableBracketedPaste,
            DisableMouseCapture,
            LeaveAlternateScreen
        );
    }
}

pub async fn run_tui(
    agent: Agent,
    workdir: String,
    sandbox_active: bool,
    mut guard_rx: mpsc::UnboundedReceiver<PendingGuard>,
) -> Result<()> {
    let mut state = AppState::new(
        agent.model_name().to_string(),
        agent.session().id().to_string(),
        workdir,
        agent.physics().proxy_port(),
        sandbox_active,
        agent.session().messages(),
    );

    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<WorkerCmd>();
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<WorkerEvent>();

    // Dedicated background worker owns `Agent` so the TUI stays 100% responsive during turns.
    tokio::spawn(async move {
        let mut agent = agent;
        while let Some(cmd) = cmd_rx.recv().await {
            match cmd {
                WorkerCmd::SendTurn(prompt) => {
                    let (atx, mut arx) = mpsc::unbounded_channel::<AgentEvent>();
                    let ev_fwd = ev_tx.clone();
                    let fwd = tokio::spawn(async move {
                        while let Some(aev) = arx.recv().await {
                            let _ = ev_fwd.send(WorkerEvent::Agent(aev));
                        }
                    });
                    let res = agent.send_turn(&prompt, atx).await;
                    let _ = fwd.await;
                    if let Err(e) = res {
                        let _ = ev_tx.send(WorkerEvent::TurnError(format!("{e:#}")));
                    }
                }
                WorkerCmd::LoadTimeline => {
                    let tl = agent.physics().snapshots().timeline();
                    let _ = ev_tx.send(WorkerEvent::Timeline {
                        snaps: tl.snapshots.clone(),
                        current_step: tl.current_step,
                    });
                }
                WorkerCmd::LoadDiff { from, to, bytes } => {
                    let res = agent
                        .physics()
                        .snapshots()
                        .diff(from, to, bytes)
                        .map_err(|e| format!("{e:#}"));
                    let _ = ev_tx.send(WorkerEvent::Diff(res));
                }
                WorkerCmd::Rewind(step) => {
                    let res = agent
                        .physics_mut()
                        .snapshots_mut()
                        .rewind(step)
                        .map_err(|e| format!("{e:#}"));
                    let _ = ev_tx.send(WorkerEvent::Rewound(res));
                }
            }
        }
    });

    let _guard = TerminalGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let mut term_events = EventStream::new();
    let mut all_expanded = false;

    loop {
        terminal.draw(|f| render::draw(f, &mut state))?;
        if state.should_quit {
            break;
        }

        tokio::select! {
            maybe_guard = guard_rx.recv() => {
                if let Some(pending) = maybe_guard {
                    state.enqueue_guard(pending);
                }
            }
            maybe_wev = ev_rx.recv() => {
                if let Some(wev) = maybe_wev {
                    handle_worker_event(&mut state, wev, &cmd_tx);
                }
            }
            maybe_tev = term_events.next() => {
                if let Some(Ok(ev)) = maybe_tev {
                    handle_term_event(&mut state, ev, &cmd_tx, &mut all_expanded);
                }
            }
        }
    }

    Ok(())
}

fn handle_worker_event(
    state: &mut AppState,
    ev: WorkerEvent,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
) {
    match ev {
        WorkerEvent::Agent(aev) => state.apply_agent_event(aev),
        WorkerEvent::TurnError(err) => {
            state.streaming = false;
            state.push_notice(format!("[error] {err}"), true);
        }
        WorkerEvent::Timeline {
            snaps,
            current_step,
        } => {
            let modal = RewindModal::from_snapshots(&snaps, current_step);
            if let Some(step) = modal.selected_step() {
                let _ = cmd_tx.send(WorkerCmd::LoadDiff {
                    from: step.saturating_sub(1),
                    to: step,
                    bytes: modal.byte_mode,
                });
            }
            state.overlay = Overlay::Rewind(modal);
        }
        WorkerEvent::Diff(res) => {
            if let Overlay::Rewind(ref mut modal) = state.overlay {
                match res {
                    Ok(diffs) => modal.set_diffs(&diffs),
                    Err(e) => modal.diff_lines = vec![format!("diff error: {e}")],
                }
            }
        }
        WorkerEvent::Rewound(res) => {
            state.overlay = Overlay::None;
            match res {
                Ok(rep) => state.push_notice(
                    format!(
                        "[rewind] restored workspace to step #{} (restored={}, removed={}, {}ms)",
                        rep.target_step, rep.restored, rep.removed, rep.duration_ms
                    ),
                    false,
                ),
                Err(e) => state.push_notice(format!("[rewind error] {e}"), true),
            }
        }
    }
}

fn handle_term_event(
    state: &mut AppState,
    ev: Event,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
    all_expanded: &mut bool,
) {
    match ev {
        Event::Mouse(m) => match m.kind {
            MouseEventKind::ScrollUp => {
                state.clear_selection();
                match &mut state.overlay {
                    Overlay::Rewind(r) => r.diff_scroll = r.diff_scroll.saturating_sub(3),
                    _ => state.scroll_by(-3),
                }
            }
            MouseEventKind::ScrollDown => {
                state.clear_selection();
                match &mut state.overlay {
                    Overlay::Rewind(r) => {
                        r.diff_scroll =
                            (r.diff_scroll + 3).min(r.diff_lines.len().saturating_sub(1))
                    }
                    _ => state.scroll_by(3),
                }
            }
            MouseEventKind::Down(MouseButton::Left) if matches!(state.overlay, Overlay::None) => {
                // Header occupies row 0, conversation starts at row 1.
                if m.row >= 1 {
                    let vis_row = (m.row - 1) as usize;
                    if vis_row < state.last_viewport_height {
                        state.selection_anchor = Some((vis_row, m.column));
                        state.selection_head = Some((vis_row, m.column));
                    } else {
                        state.clear_selection();
                    }
                } else {
                    state.clear_selection();
                }
            }
            MouseEventKind::Drag(MouseButton::Left) if matches!(state.overlay, Overlay::None) => {
                if state.selection_anchor.is_some() && state.last_viewport_height > 0 {
                    let vis_row = m
                        .row
                        .saturating_sub(1)
                        .min(state.last_viewport_height.saturating_sub(1) as u16)
                        as usize;
                    state.selection_head = Some((vis_row, m.column));
                }
            }
            MouseEventKind::Up(MouseButton::Left) if matches!(state.overlay, Overlay::None) => {
                if let Some((anchor_row, _)) = state.selection_anchor {
                    if let Some(selected) = state.extract_selected_text() {
                        let chars = selected.chars().count();
                        let res = clip::copy(&selected, &mut io::stdout());
                        let label = match res {
                            clip::Copied::Local => format!("copied {chars} chars"),
                            clip::Copied::Osc52 => format!("sent {chars} chars to clipboard"),
                        };
                        state.set_status_notice(label);
                    } else if let Some(Some(block_idx)) =
                        state.visible_row_blocks.get(anchor_row).copied()
                    {
                        // Single click without dragging toggles collapsible thinking/tool blocks.
                        if let Some(blk) = state.blocks.get_mut(block_idx) {
                            blk.toggle_expanded();
                        }
                    }
                    state.clear_selection();
                }
            }
            _ => {}
        },
        Event::Paste(text) => {
            if matches!(state.overlay, Overlay::None) {
                state.clear_selection();
                state.focus = FocusMode::Input;
                state.paste_text(&text);
            }
        }
        Event::Key(key) => {
            state.clear_selection();
            handle_key(state, key, cmd_tx, all_expanded);
        }
        _ => {}
    }
}

fn handle_key(
    state: &mut AppState,
    key: KeyEvent,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
    all_expanded: &mut bool,
) {
    if key.kind == KeyEventKind::Release {
        return;
    }

    // Global quit on Ctrl+C / Ctrl+D
    if key.modifiers.contains(KeyModifiers::CONTROL)
        && matches!(key.code, KeyCode::Char('c') | KeyCode::Char('d'))
    {
        state.should_quit = true;
        return;
    }

    // 1. Active Guard Overlay has absolute priority
    if matches!(state.overlay, Overlay::Guard(_)) {
        match key.code {
            KeyCode::Char('a') | KeyCode::Char('y') => {
                state.resolve_active_guard(Decision::AllowOnce)
            }
            KeyCode::Char('s') => state.resolve_active_guard(Decision::AllowHostSession),
            KeyCode::Char('d') | KeyCode::Char('n') | KeyCode::Esc => {
                state.resolve_active_guard(Decision::Deny)
            }
            _ => {}
        }
        return;
    }

    // 2. Active Rewind Modal
    if let Overlay::Rewind(ref mut modal) = state.overlay {
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => {
                state.overlay = Overlay::None;
            }
            KeyCode::Up | KeyCode::Char('k') => {
                if modal.selected > 0 {
                    modal.selected -= 1;
                    request_modal_diff(modal, cmd_tx);
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if modal.selected + 1 < modal.steps.len() {
                    modal.selected += 1;
                    request_modal_diff(modal, cmd_tx);
                }
            }
            KeyCode::Char('b') => {
                modal.byte_mode = !modal.byte_mode;
                request_modal_diff(modal, cmd_tx);
            }
            KeyCode::PageUp => {
                modal.diff_scroll = modal.diff_scroll.saturating_sub(10);
            }
            KeyCode::PageDown => {
                modal.diff_scroll =
                    (modal.diff_scroll + 10).min(modal.diff_lines.len().saturating_sub(1));
            }
            KeyCode::Enter => {
                if let Some(step) = modal.selected_step() {
                    let _ = cmd_tx.send(WorkerCmd::Rewind(step));
                }
            }
            _ => {}
        }
        return;
    }

    // 3. Global shortcuts available in both Input & Browse modes
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        match key.code {
            KeyCode::Char('o') => {
                state.toggle_latest_collapsible();
                return;
            }
            KeyCode::Char('t') => {
                *all_expanded = !*all_expanded;
                state.set_all_collapsible(*all_expanded);
                return;
            }
            KeyCode::Char('r') if !state.streaming => {
                let _ = cmd_tx.send(WorkerCmd::LoadTimeline);
                return;
            }
            _ => {}
        }
    }

    match key.code {
        KeyCode::PageUp => {
            state.scroll_by(-10);
            return;
        }
        KeyCode::PageDown => {
            state.scroll_by(10);
            return;
        }
        _ => {}
    }

    // 4. Mode-specific keys
    match state.focus {
        FocusMode::Browse => match key.code {
            KeyCode::Esc | KeyCode::Char('i') => {
                state.focus = FocusMode::Input;
            }
            KeyCode::Up | KeyCode::Char('k') => state.select_next_collapsible(true),
            KeyCode::Down | KeyCode::Char('j') => state.select_next_collapsible(false),
            KeyCode::Enter | KeyCode::Char(' ') => {
                if let Some(idx) = state.selected_block {
                    if let Some(b) = state.blocks.get_mut(idx) {
                        b.toggle_expanded();
                    }
                }
            }
            KeyCode::Char('g') => {
                state.scroll_top = 0;
                state.scroll_mode = state::ScrollMode::Manual;
            }
            KeyCode::Char('G') | KeyCode::End => state.jump_bottom(),
            _ => {}
        },
        FocusMode::Input => match key.code {
            KeyCode::Esc => {
                state.focus = FocusMode::Browse;
                if state.selected_block.is_none() {
                    state.select_next_collapsible(true);
                }
            }
            KeyCode::Enter
                if key.modifiers.contains(KeyModifiers::SHIFT)
                    || key.modifiers.contains(KeyModifiers::ALT) =>
            {
                state.insert_char('\n');
            }
            KeyCode::Char('j') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                state.insert_char('\n');
            }
            KeyCode::Char('a') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                state.move_cursor_home();
            }
            KeyCode::Char('e') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                state.move_cursor_end();
            }
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                state.kill_to_start();
            }
            KeyCode::Char('w') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                state.kill_word_back();
            }
            KeyCode::Enter => {
                if state.streaming {
                    return;
                }
                let raw = state.take_input();
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return;
                }
                match trimmed {
                    "/quit" | "/exit" => state.should_quit = true,
                    "/rewind" | "/timeline" => {
                        let _ = cmd_tx.send(WorkerCmd::LoadTimeline);
                    }
                    "/expand" => {
                        *all_expanded = true;
                        state.set_all_collapsible(true);
                    }
                    "/collapse" => {
                        *all_expanded = false;
                        state.set_all_collapsible(false);
                    }
                    _ => {
                        state.push_user_turn(trimmed.to_string());
                        let _ = cmd_tx.send(WorkerCmd::SendTurn(trimmed.to_string()));
                    }
                }
            }
            KeyCode::Backspace => state.backspace(),
            KeyCode::Delete => state.delete_forward(),
            KeyCode::Left => state.move_cursor_left(),
            KeyCode::Right => state.move_cursor_right(),
            KeyCode::Up => state.move_cursor_up(),
            KeyCode::Down => state.move_cursor_down(),
            KeyCode::Home => state.move_cursor_home(),
            KeyCode::End => state.move_cursor_end(),
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                state.insert_char(c);
            }
            _ => {}
        },
    }
}

fn request_modal_diff(modal: &RewindModal, cmd_tx: &mpsc::UnboundedSender<WorkerCmd>) {
    if let Some(step) = modal.selected_step() {
        let _ = cmd_tx.send(WorkerCmd::LoadDiff {
            from: step.saturating_sub(1),
            to: step,
            bytes: modal.byte_mode,
        });
    }
}
