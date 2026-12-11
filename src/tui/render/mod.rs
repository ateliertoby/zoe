//! TUI rendering: the top-level frame layout plus helpers shared by the UI layers.

mod chrome;
mod conversation;
mod overlays;

pub use conversation::ConversationCache;

use super::markdown;
use super::state::{AppState, Overlay, RowCopyMeta, WrapJoin, compute_input_layout};
use chrome::{build_header_rows, build_rewind_bar, build_status_rows, draw_bar, draw_input};
use conversation::draw_conversation;
pub(super) use conversation::format_local_hhmm;
use overlays::{
    draw_model_picker_overlay, draw_procs_overlay, draw_rewind_overlay, draw_rewind_pane,
    draw_shell_overlay, draw_slash_menu,
};
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::Modifier;
use ratatui::text::Span;
use unicode_width::UnicodeWidthChar;

/// Left margin of the conversation pane (turn rules, prompts, banners).
pub(super) const LEFT: usize = 0;
/// Indent of body text past `LEFT`: the `❯ ` marker column for prompts, and the indent of
/// output blocks (thinking, tools, assistant, notices, dividers).
pub(super) const INDENT: usize = 2;
/// Right margin of body text, mirroring `LEFT + INDENT`.
const RIGHT: usize = 2;
/// Width of the dashed stub under a sent prompt.
const STUB_LEN: usize = 12;

const SPINNER_FRAMES: &[char] = &['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

/// Max visible prompt rows for a terminal of `terminal_height` rows: grows to ~1/3 of the
/// screen (6..=12) while always reserving 9 rows for header, a minimal conversation
/// viewport, status bar and the input's top/bottom rules.
pub(super) fn max_input_rows(terminal_height: u16) -> usize {
    let avail = (terminal_height as usize).saturating_sub(9).max(1);
    ((terminal_height as usize) / 3).clamp(6, 12).min(avail)
}

pub fn draw(frame: &mut Frame, state: &mut AppState) {
    let area = frame.area();
    // `❯ ` marker + 2-col right margin: identical to `Block::User` wrap width, so a sent
    // prompt looks like the input row pushed straight up.
    let input_inner_width = area.width.saturating_sub((LEFT + INDENT + RIGHT) as u16).max(1);
    state.last_input_width = input_inner_width;
    let max_rows = max_input_rows(area.height);
    state.last_input_max_rows = max_rows;
    let input_layout = compute_input_layout(
        &state.input,
        state.cursor_byte,
        input_inner_width,
        max_rows,
        state.input_scroll_row,
    );
    state.input_scroll_row = input_layout.scroll_row;
    let input_lines = input_layout.visible_rows.len().clamp(1, max_rows) as u16;
    let rewind_bar = build_rewind_bar(state, area.width as usize);
    let input_height = rewind_bar.as_ref().map_or(input_lines + 2, |bar| bar.len() as u16);

    // Only expand the header to 2 rows when the terminal is tall enough that the extra row
    // won't starve the conversation viewport. The footer is always 1 row, so the input box
    // never jumps when notices, procs or scroll state change.
    let max_bar_rows = if area.height >= 16 { 2 } else { 1 };
    let header_rows = build_header_rows(state, area.width as usize, max_bar_rows);
    let header_height = header_rows.len().max(1) as u16;
    let status_height = 1;

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(header_height), // Header (1 row wide, up to 2 rows narrow)
            Constraint::Min(5),                // Conversation viewport
            Constraint::Length(input_height),  // Input box (top rule separates conversation)
            Constraint::Length(status_height), // Status footer (always 1 row)
        ])
        .split(area);

    let screen_h = area.height as usize;
    state.visible_row_texts.clear();
    state.visible_row_texts.resize(screen_h, String::new());
    state.visible_row_meta.clear();
    state.visible_row_meta.resize(screen_h, RowCopyMeta::default());
    state.visible_row_blocks.clear();
    state.visible_row_blocks.resize(screen_h, None);
    state.visible_seam = None;
    state.visible_badges.clear();
    state.procs_pill_span = None;
    state.jump_bottom_span = None;
    state.last_input_top_row = chunks[2].y as usize;

    draw_bar(frame, chunks[0], state, header_rows);
    draw_conversation(frame, chunks[1], state);
    match rewind_bar {
        Some(bar) => draw_bar(frame, chunks[2], state, bar),
        None => draw_input(frame, chunks[2], state, &input_layout),
    }
    let (status_rows, procs_pill_rel) = build_status_rows(state, chunks[3].width as usize, 1);
    state.procs_pill_span = procs_pill_rel.and_then(|(row_idx, c0, c1)| {
        (row_idx < chunks[3].height as usize)
            .then_some((chunks[3].y as usize + row_idx, c0, c1))
    });
    draw_bar(frame, chunks[3], state, status_rows);
    draw_rewind_pane(frame, area, state);
    if let Some(menu) = state.active_slash_menu() {
        draw_slash_menu(frame, chunks[0], chunks[2], state, &menu);
    }

    state.procs_tab_rects.clear();
    state.procs_popup_rect = None;
    state.shell_popup_rect = None;
    match &mut state.overlay {
        Overlay::None => {}
        Overlay::Rewind(r) => draw_rewind_overlay(frame, area, r),
        Overlay::ModelPicker(m) => draw_model_picker_overlay(frame, area, m),
        Overlay::Procs(m) => {
            let mut m = std::mem::take(m);
            draw_procs_overlay(frame, area, state, &mut m);
            state.overlay = Overlay::Procs(m);
        }
        Overlay::Shell(m) => {
            let mut m = *m;
            draw_shell_overlay(frame, area, state, &mut m);
            state.overlay = Overlay::Shell(m);
        }
    }

    // Highlight the active mouse drag selection across the full screen (header, output, status,
    // prompt) — after overlays, so a drag inside `/ps` or a shell panel is visible on top of the popup.
    if matches!(
        state.overlay,
        Overlay::None | Overlay::Procs(_) | Overlay::Shell(_)
    ) && let Some(((r0, c0), (r1, c1))) = state.selection_bounds()
    {
        let buf = frame.buffer_mut();
        let max_row = (area.height as usize).saturating_sub(1);
        let max_col = area.width.saturating_sub(1);
        for screen_row in r0.min(max_row)..=r1.min(max_row) {
            let start_c = if screen_row == r0 { c0 } else { 0 }.min(max_col);
            let end_c = if screen_row == r1 { c1 } else { max_col }.min(max_col);
            let y = area.y + screen_row as u16;
            for col in start_c..=end_c {
                let x = area.x + col;
                if let Some(cell) = buf.cell_mut((x, y)) {
                    cell.set_style(cell.style().add_modifier(Modifier::REVERSED));
                }
            }
        }
    }
}

fn spinner_frame(state: &AppState) -> char {
    SPINNER_FRAMES[state.title_spinner % SPINNER_FRAMES.len()]
}

fn margin_span(cols: usize) -> Span<'static> {
    Span::raw(" ".repeat(cols))
}

/// Trim `s` so that `s + "…"` fits in `width` columns.
fn truncate_with_ellipsis(s: &str, width: usize) -> String {
    let budget = width.saturating_sub(1);
    let mut out = String::new();
    let mut w = 0usize;
    for ch in s.chars() {
        let cw = ch.width().unwrap_or(0);
        if w + cw > budget {
            break;
        }
        out.push(ch);
        w += cw;
    }
    out.push('…');
    out
}

/// Expand tabs to 8-column stops (a raw tab has no width in the cell buffer).
pub(super) fn expand_tabs(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut col = 0;
    for ch in s.chars() {
        if ch == '\t' {
            let n = 8 - col % 8;
            out.extend(std::iter::repeat_n(' ', n));
            col += n;
        } else {
            out.push(ch);
            col += ch.width().unwrap_or(0);
        }
    }
    out
}

/// Character-wrap `s` (honoring embedded newlines) to `max_width` display columns using
/// `unicode-width`, never starting a wrapped row with closing punctuation (`no_line_start`).
fn wrap_text(s: &str, max_width: usize) -> Vec<String> {
    if max_width == 0 {
        return s.split('\n').map(str::to_string).collect();
    }
    let mut out = Vec::new();
    for raw in s.split('\n') {
        if raw.is_empty() {
            out.push(String::new());
        } else {
            out.extend(markdown::wrap_plain(raw, max_width));
        }
    }
    out
}

/// Word-wrap prose `s` (honoring embedded newlines) to `max_width` display columns with the
/// shared CJK + English rules, returning each row with its drag-copy `WrapJoin`.
fn wrap_prose(s: &str, max_width: usize) -> Vec<(String, WrapJoin)> {
    if max_width == 0 {
        return s.split('\n').map(|l| (l.to_string(), WrapJoin::Newline)).collect();
    }
    let mut out = Vec::new();
    for raw in s.split('\n') {
        if raw.is_empty() {
            out.push((String::new(), WrapJoin::Newline));
        } else {
            out.extend(markdown::wrap_plain_words(raw, max_width));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::state::{Block, FocusMode, KeepwarmState, ProcsModal, ShellModal};
    use ratatui::style::Color;
    use unicode_width::UnicodeWidthStr;

    fn screen_row(buf: &ratatui::buffer::Buffer, y: u16) -> String {
        (0..buf.area.width).map(|x| buf.cell((x, y)).map_or(" ", |c| c.symbol())).collect()
    }

    #[test]
    fn header_shows_idle_badge_only_while_hibernated() {
        let mut st = AppState::new("test-model".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        let text = |st: &AppState| {
            build_header_rows(st, 200, 2)
                .iter()
                .flat_map(|l| l.spans.iter().map(|s| s.content.to_string()))
                .collect::<String>()
        };
        assert!(!text(&st).contains("☾ idle"));
        st.hibernated = true;
        assert!(text(&st).contains("☾ idle"), "{}", text(&st));
    }

    #[test]
    fn header_and_footer_show_observe_mode() {
        let mut st = AppState::new("test-model".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        let header = |st: &AppState| {
            build_header_rows(st, 200, 2)
                .iter()
                .flat_map(|l| l.spans.iter().map(|s| s.content.to_string()))
                .collect::<String>()
        };
        let footer = |st: &AppState| {
            build_status_rows(st, 200, 1)
                .0
                .iter()
                .flat_map(|l| l.spans.iter().map(|s| s.content.to_string()))
                .collect::<String>()
        };
        assert!(!header(&st).contains("◉ observing"));
        assert!(!footer(&st).contains("Esc stop headless"));
        st.observing_headless = Some(crate::inbox::HeadlessMeta {
            pid: 42,
            source: "gitea".into(),
            kind: "issue.needs_fix".into(),
            r#ref: Some("scope#42".into()),
            title: None,
            started_unix_ms: 0,
        });
        assert!(
            header(&st).contains("◉ observing gitea:issue.needs_fix · scope#42"),
            "{}",
            header(&st)
        );
        assert!(footer(&st).contains("Esc stop headless"), "{}", footer(&st));
    }

    #[test]
    fn footer_shows_queued_prompt_preview() {
        let mut st = AppState::new("test-model".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        let text = |st: &AppState| {
            build_status_rows(st, 120, 1)
                .0
                .iter()
                .flat_map(|l| l.spans.iter().map(|s| s.content.to_string()))
                .collect::<String>()
        };
        assert!(!text(&st).contains("queued"));
        st.enqueue_prompt("run the tests\nthen fix them".into());
        assert!(text(&st).contains("↳ queued: run the tests then fix them"), "{}", text(&st));
        st.enqueue_prompt("x".repeat(80));
        let t = text(&st);
        assert!(t.contains("↳ 2 queued: run the tests then fix them"), "{t}");
        st.queued_prompts.pop_front();
        let t = text(&st);
        assert!(t.contains(&format!("↳ queued: {}…", "x".repeat(35))), "{t}");
        assert!(!t.contains(&"x".repeat(36)), "{t}");
    }

    #[test]
    fn footer_shows_queued_inbox_pill() {
        let mut st = AppState::new("test-model".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        let text = |st: &AppState, w: usize| {
            build_status_rows(st, w, 1)
                .0
                .iter()
                .flat_map(|l| l.spans.iter().map(|s| s.content.to_string()))
                .collect::<String>()
        };
        assert!(!text(&st, 120).contains('✉'));
        st.inbox_pending = 2;
        st.input = "typing".into();
        assert!(text(&st, 120).contains("✉ 2 queued"), "{}", text(&st, 120));
        assert!(text(&st, 8).contains("✉ 2") && !text(&st, 8).contains("queued"));
    }

    #[test]
    fn footer_shows_wake_badge() {
        use crate::physics::proxy::WakeBridgeRequest;
        let mut st = AppState::new("test-model".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        let text = |st: &AppState, w: usize| {
            build_status_rows(st, w, 1)
                .0
                .iter()
                .flat_map(|l| l.spans.iter().map(|s| s.content.to_string()))
                .collect::<String>()
        };
        assert!(!text(&st, 120).contains('⏰'));
        let req = WakeBridgeRequest::Set { delay_secs: 300, prompt: "check CI".into() };
        st.handle_wake_request(req).unwrap();
        let hhmm = format_local_hhmm(st.pending_wake.as_ref().unwrap().fire_at_unix).unwrap();
        st.inbox_pending = 2;
        let t = text(&st, 120);
        assert!(t.contains(&format!("⏰ {hhmm}")) && t.contains("✉ 2 queued"), "{t}");
        st.inbox_pending = 0;
        st.pending_wake.as_mut().unwrap().due = true;
        let t = text(&st, 120);
        assert!(t.contains("⏰ wake queued") && !t.contains(&hhmm), "{t}");
        assert!(text(&st, 8).contains('⏰') && !text(&st, 8).contains("queued"));
    }

    #[test]
    fn max_input_rows_scales_with_terminal_height() {
        assert_eq!(max_input_rows(45), 12);
        assert_eq!(max_input_rows(60), 12);
        assert_eq!(max_input_rows(24), 8);
        assert_eq!(max_input_rows(18), 6);
        assert_eq!(max_input_rows(12), 3);
        assert_eq!(max_input_rows(5), 1);
    }

    #[test]
    fn overflowing_input_shows_scroll_cues_on_rule_and_gutter() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut st = AppState::new("test-model".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        // 11 logical rows; height 18 -> max 6 visible input rows.
        st.input = (0..11).map(|i| format!("row{i}")).collect::<Vec<_>>().join("\n");
        // Cursor on row 5 with viewport scrolled to 2: rows 2..=7 visible, 2 above, 3 below.
        st.cursor_byte = 5 * 5;
        st.input_scroll_row = 2;
        let mut terminal = Terminal::new(TestBackend::new(50, 18)).unwrap();
        terminal.draw(|f| draw(f, &mut st)).unwrap();
        assert_eq!(st.last_input_max_rows, 6);
        assert_eq!(st.input_scroll_row, 2);

        let buf = terminal.backend().buffer().clone();
        let top = st.last_input_top_row as u16;
        let rule = screen_row(&buf, top);
        assert!(rule.trim_end().ends_with("─ ↑2 ↓3 · 6/11 [copy]"), "{rule}");
        assert_eq!(UnicodeWidthStr::width(rule.as_str()), 50);
        assert!(screen_row(&buf, top + 1).starts_with("↑ row2"));
        assert!(screen_row(&buf, top + 2).starts_with("  row3"));
        assert!(screen_row(&buf, top + 6).starts_with("↓ row7"));
        // Drag-copy strips the gutter arrows.
        assert_eq!(st.visible_row_meta[top as usize + 1].gutter_cols, LEFT + INDENT);
        st.selection_anchor = Some((top as usize + 1, 0));
        st.selection_head = Some((top as usize + 1, 10));
        assert_eq!(st.extract_selected_text().as_deref(), Some("row2"));

        // Viewport at top: row 0 keeps the `❯ ` marker, only `↓` shown.
        st.cursor_byte = 0;
        terminal.draw(|f| draw(f, &mut st)).unwrap();
        assert_eq!(st.input_scroll_row, 0);
        let buf = terminal.backend().buffer().clone();
        let rule = screen_row(&buf, top);
        assert!(rule.trim_end().ends_with("─ ↓5 · 1/11 [copy]"), "{rule}");
        assert!(screen_row(&buf, top + 1).starts_with("❯ row0"));
        assert!(screen_row(&buf, top + 6).starts_with("↓ row5"));

        // Too narrow for the indicator: rule degrades to plain `─…[copy]`.
        let mut narrow = Terminal::new(TestBackend::new(14, 18)).unwrap();
        narrow.draw(|f| draw(f, &mut st)).unwrap();
        let buf = narrow.backend().buffer().clone();
        let rule = screen_row(&buf, st.last_input_top_row as u16);
        assert_eq!(rule, "────── [copy] ");
    }

    #[test]
    fn single_visible_input_row_with_hidden_both_ways_shows_updown_gutter() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut st = AppState::new("test-model".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.input = "a\nb\nc".into();
        st.cursor_byte = 2; // row 1
        // Height 9 -> max_input_rows = 1.
        let mut terminal = Terminal::new(TestBackend::new(40, 9)).unwrap();
        terminal.draw(|f| draw(f, &mut st)).unwrap();
        assert_eq!(st.last_input_max_rows, 1);
        assert_eq!(st.input_scroll_row, 1);
        let buf = terminal.backend().buffer().clone();
        assert!(screen_row(&buf, st.last_input_top_row as u16 + 1).starts_with("↕ b"));
    }

    #[test]
    fn wrap_text_preserves_embedded_newlines() {
        let input = "[quota] agy plan:\n  Gemini Models (active)\n    5h  27% used";
        let lines = wrap_text(input, 80);
        assert_eq!(
            lines,
            vec![
                "[quota] agy plan:",
                "  Gemini Models (active)",
                "    5h  27% used",
            ]
        );
    }

    #[test]
    fn procs_overlay_is_a_tabbed_mini_terminal_and_drag_copyable() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        let long_cmd = format!("/usr/bin/python3 -m pytest -q {} --tail-marker", "tests/x".repeat(12));
        st.subprocesses = vec![
            crate::procs::SubprocessInfo {
                pid: 4242,
                ppid: 7,
                elapsed: "1m12s".into(),
                etime_secs: 72,
                label: "python3 -m pytest".into(),
                command: long_cmd.clone(),
                log_path: None,
            },
            crate::procs::SubprocessInfo {
                pid: 4343,
                ppid: 7,
                elapsed: "5s".into(),
                etime_secs: 5,
                label: "sleep 30".into(),
                command: "sleep 30".into(),
                log_path: Some("/nonexistent/4343.log".into()),
            },
        ];
        st.overlay = Overlay::Procs(ProcsModal::new(&st.subprocesses));

        let mut terminal = Terminal::new(TestBackend::new(100, 40)).unwrap();
        terminal.draw(|f| draw(f, &mut st)).unwrap();
        let find = |st: &AppState, needle: &str| {
            st.visible_row_texts
                .iter()
                .position(|r| r.contains(needle))
                .unwrap_or_else(|| panic!("{needle:?} not in {:#?}", st.visible_row_texts))
        };

        // Opens on the newest process, live tail first; tabs are newest-first pills.
        find(&st, "$ sleep 30");
        find(&st, "PID 4343 · ● 5s");
        find(&st, "(waiting for output…)");
        find(&st, "←/→ switch · ↑↓/Space/b scroll · G follow · c copy · k kill · Esc close");
        let pids: Vec<u32> = st.procs_tab_rects.iter().map(|r| r.4).collect();
        assert_eq!(pids, [4343, 4242]);
        let tab_row = st.procs_tab_rects[0].1 as usize;
        assert!(st.visible_row_texts[tab_row].contains("[● sleep 30 5s] [● python3 -m pytest 1m12s]"));

        // Log output is tailed with follow; scrolling up shows the indicator.
        let Overlay::Procs(m) = &mut st.overlay else { panic!() };
        m.log_lines = (0..200).map(|i| format!("line{i}")).collect();
        terminal.draw(|f| draw(f, &mut st)).unwrap();
        find(&st, "line199");
        let Overlay::Procs(m) = &mut st.overlay else { panic!() };
        m.scroll_by(-3);
        terminal.draw(|f| draw(f, &mut st)).unwrap();
        find(&st, "↓ 3 more · G to follow");
        assert!(!st.visible_row_texts.iter().any(|r| r.contains("line199")));

        // The process exits: its output stays on screen with an exited tab.
        st.subprocesses.pop();
        if let Overlay::Procs(m) = &mut st.overlay {
            m.sync(&st.subprocesses);
            m.scroll_by(isize::MAX);
        }
        terminal.draw(|f| draw(f, &mut st)).unwrap();
        find(&st, "PID 4343 · ✓ exited (5s)");
        find(&st, "line199");
        find(&st, "[✓ sleep 30]");
        assert!(!st.visible_row_texts.iter().any(|r| r.contains("k kill")));

        // Clicking the other tab drops the exited snapshot and shows details.
        let (x, y, ..) = st.procs_tab_rects[1];
        st.procs_click(y as usize, x);
        assert!(st.procs_rescan);
        terminal.draw(|f| draw(f, &mut st)).unwrap();
        assert!(st.procs_tab_rects.is_empty(), "single process hides the tab bar");
        find(&st, " Subprocess ");
        find(&st, "PID 4242 · PPID 7 · 1m12s");
        find(&st, "(no live log — only ! commands and zoe delegate/review stream logs)");
        // The full command is wrapped (not truncated) and drag-copies as one line.
        let first = find(&st, "  /usr/bin/python3 -m pytest");
        let last = find(&st, "--tail-marker");
        assert!(last > first, "command wraps over several rows");
        st.selection_anchor = Some((first, 0));
        st.selection_head = Some((last, 99));
        assert_eq!(st.extract_selected_text().as_deref(), Some(long_cmd.as_str()));

        // The drag highlight is painted on top of the popup.
        terminal.draw(|f| draw(f, &mut st)).unwrap();
        let (px, ..) = st.procs_popup_rect.unwrap();
        let cell = terminal.backend().buffer().cell((px + 2, first as u16)).unwrap().clone();
        assert!(cell.modifier.contains(Modifier::REVERSED));

        // Tiny terminals must not panic.
        for (w, h) in [(1, 1), (5, 3), (12, 9), (30, 10)] {
            let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
            t.draw(|f| draw(f, &mut st)).unwrap();
        }

        // Closing the overlay clears the geometry.
        st.overlay = Overlay::None;
        st.clear_selection();
        terminal.draw(|f| draw(f, &mut st)).unwrap();
        assert!(st.procs_tab_rects.is_empty() && st.procs_popup_rect.is_none());
    }

    #[test]
    fn shell_overlay_renders_states_and_drag_copies_verbatim() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        let mut terminal = Terminal::new(TestBackend::new(120, 30)).unwrap();
        let mut render = |st: &mut AppState| {
            terminal.draw(|f| draw(f, st)).unwrap();
            let buf = terminal.backend().buffer().clone();
            (0..30).map(|y| screen_row(&buf, y)).collect::<Vec<_>>()
        };
        let has = |rows: &[String], s: &str| rows.iter().any(|r| r.contains(s));

        // Conversation text beside the popup must not leak into copies.
        st.push_notice("N".repeat(3_000), false);
        let id = st.start_shell_job("make all\necho two".into(), Some(4242));
        st.overlay = Overlay::Shell(ShellModal::new(id));
        let rows = render(&mut st);
        let popup = st.shell_popup_rect.expect("popup rect");
        for s in ["$ make all…", "● running · 0s", "(running…)", "Esc hide (keeps running) · k / Ctrl+C stop"] {
            assert!(has(&rows, s), "{s:?} not in {rows:#?}");
        }

        let long = "abcdefghij ".repeat(20);
        let long = long.trim_end();
        st.push_shell_output(id, vec!["a\tb".into(), "  你好 x".into(), long.into(), "end".into()]);
        render(&mut st);
        let pos = |st: &AppState, s: &str| {
            st.visible_row_texts.iter().position(|r| r.contains(s)).unwrap()
        };
        let (r0, r1) = (pos(&st, "a       b"), pos(&st, "end"));
        st.selection_anchor = Some((r0, 0));
        st.selection_head = Some((r1, 119));
        assert_eq!(
            st.extract_selected_text().unwrap(),
            format!("a       b\n  你好 x\n{long}\nend")
        );
        // The highlight is drawn on top of the popup.
        assert_highlighted(&mut st, r0 as u16, popup.x + 2);
        st.clear_selection();

        // Follows the tail; scrolling up shows an indicator and holds still.
        st.push_shell_output(id, (0..5_000).map(|i| format!("line{i}")).collect());
        let rows = render(&mut st);
        assert!(has(&rows, "line4999") && !has(&rows, "more · G"));
        let Overlay::Shell(m) = &mut st.overlay else { panic!() };
        m.scroll_by(-3);
        let rows = render(&mut st);
        assert!(!has(&rows, "line4999") && has(&rows, "line4996") && has(&rows, "↓ 3 more"));
        let Overlay::Shell(m) = &mut st.overlay else { panic!() };
        m.scroll_by(-100_000);
        let rows = render(&mut st);
        assert!(has(&rows, "(… 1004 earlier lines trimmed)") && has(&rows, "line1000 "));

        st.finish_shell_job(id, "exit 2".into(), false, "n".into());
        let rows = render(&mut st);
        assert!(has(&rows, "✗ exit 2 · 0s") && has(&rows, "Esc close · c copy"));

        let quiet = st.start_shell_job("true".into(), None);
        st.finish_shell_job(quiet, "exit 0".into(), true, "n".into());
        st.overlay = Overlay::Shell(ShellModal::new(quiet));
        let rows = render(&mut st);
        assert!(has(&rows, "✓ exit 0 · 0s") && has(&rows, "(no output)"));

        // Tiny terminals must not panic.
        for (w, h) in [(1, 1), (5, 3), (12, 9), (30, 10)] {
            let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
            t.draw(|f| draw(f, &mut st)).unwrap();
        }
        st.shell_popup_rect = Some(popup);
        st.shell_click(popup.y as usize, popup.x);
        assert!(matches!(st.overlay, Overlay::Shell(_)));
        st.shell_click(0, 0);
        assert!(matches!(st.overlay, Overlay::None));
        render(&mut st);
        assert!(st.shell_popup_rect.is_none());
    }

    fn assert_highlighted(st: &mut AppState, y: u16, x: u16) {
        let backend = ratatui::backend::TestBackend::new(120, 30);
        let mut t = ratatui::Terminal::new(backend).unwrap();
        t.draw(|f| draw(f, st)).unwrap();
        let cell = t.backend().buffer().cell((x, y)).unwrap().clone();
        assert!(cell.modifier.contains(Modifier::REVERSED));
    }

    #[test]
    fn full_screen_copy_covers_header_status_and_wrapped_prompt() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut st = AppState::new("test-model".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.input = "abcdefghij1234567890\nsecond".into();
        st.cursor_byte = st.input.len();
        st.focus = FocusMode::Browse;

        // Narrow width (14 cols -> inner prompt width 10) forces soft-wrap on line 1.
        let backend = TestBackend::new(14, 14);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| draw(f, &mut st)).unwrap();

        assert_eq!(st.visible_row_texts.len(), 14);

        // 1. Header (row 0) is drag-copyable.
        st.selection_anchor = Some((0, 1));
        st.selection_head = Some((0, 3));
        assert_eq!(st.extract_selected_text().as_deref(), Some("zoe"));

        // 2. Status bar (bottom row, below the prompt box) is drag-copyable.
        let status_row = st.visible_row_texts.len() - 1;
        st.selection_anchor = Some((status_row, 0));
        st.selection_head = Some((status_row, 5));
        assert_eq!(st.extract_selected_text().as_deref(), Some("BROWSE"));

        // 3. Prompt top rule has one-click copy_payload for the full prompt.
        let top = st.last_input_top_row;
        assert_eq!(
            st.visible_row_meta[top].copy_payload.as_deref(),
            Some("abcdefghij1234567890\nsecond")
        );
        assert!(st.visible_row_meta[top].skip_copy);

        // 4. Prompt rows start at col 2 behind `❯ ` / 2-space continuation.
        assert_eq!(st.visible_row_texts[top + 1], "❯ abcdefghij");
        assert_eq!(st.visible_row_texts[top + 2], "  1234567890");
        assert_eq!(st.visible_row_texts[top + 3], "  second");

        // 5. Dragging across soft-wrapped prompt rows strips the gutter and rejoins cleanly.
        let p0 = top + 1;
        let p3 = top + 3;
        st.selection_anchor = Some((p0, 0));
        st.selection_head = Some((p3, 13));
        assert_eq!(
            st.extract_selected_text().as_deref(),
            Some("abcdefghij1234567890\nsecond")
        );

        // 6. Clicking inside the prompt focuses Input and moves the cursor (text at col 2).
        assert!(st.click_input_at(p0, 5));
        assert_eq!(st.focus, FocusMode::Input);
        assert_eq!(st.cursor_byte, 3);
        assert!(!st.click_input_at(top, 7), "the top rule is not a text row");
    }

    pub(super) fn draw_once(st: &mut AppState, w: u16, h: u16) -> ratatui::buffer::Buffer {
        let mut t = ratatui::Terminal::new(ratatui::backend::TestBackend::new(w, h)).unwrap();
        t.draw(|f| draw(f, st)).unwrap();
        t.backend().buffer().clone()
    }

    fn row_of(st: &AppState, pred: impl Fn(&str) -> bool) -> usize {
        st.visible_row_texts
            .iter()
            .position(|r| pred(r))
            .unwrap_or_else(|| panic!("row not found in {:#?}", st.visible_row_texts))
    }

    fn finished_tool(st: &mut AppState, id: &str) {
        use crate::agent::AgentEvent;
        st.apply_agent_event(AgentEvent::ToolStart {
            id: id.into(),
            name: "Bash".into(),
            summary: "ls".into(),
            input: serde_json::json!({"command": "ls"}),
        });
        st.apply_agent_event(AgentEvent::ToolDone {
            id: id.into(),
            name: "Bash".into(),
            is_error: false,
            output: "ok".into(),
            snapshot_step: None,
            diff_summary: None,
        });
    }

    #[test]
    fn sent_prompt_is_normal_weight_and_aligned_with_input() {
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.push_user_turn("hello world".into());
        st.input = "hello world".into();
        st.cursor_byte = st.input.len();
        let buf = draw_once(&mut st, 40, 20);

        let sent = row_of(&st, |r| r.starts_with("❯ hello world"));
        let input_row = st.last_input_top_row + 1;
        assert_eq!(st.visible_row_texts[input_row], st.visible_row_texts[sent]);
        assert_eq!(st.visible_row_meta[sent].gutter_cols, 2);
        assert_eq!(st.visible_row_meta[input_row].gutter_cols, 2);
        for y in [sent, input_row] {
            let marker = &buf[(0u16, y as u16)];
            assert_eq!(marker.symbol(), "❯");
            assert!(!marker.modifier.contains(Modifier::BOLD));
            let text = &buf[(2u16, y as u16)];
            assert_eq!(text.symbol(), "h");
            assert!(!text.modifier.contains(Modifier::BOLD));
            assert_eq!(text.fg, Color::Reset, "no forced foreground color");
        }
    }

    #[test]
    fn input_and_sent_prompt_share_symmetric_two_col_margins() {
        let w: u16 = 30;
        let prompt = "the quick brown fox jumps over the lazy dog again and again";
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.push_user_turn(prompt.into());
        st.input = prompt.into();
        st.cursor_byte = 0;
        draw_once(&mut st, w, 24);

        assert_eq!(st.last_input_width as usize, w as usize - (LEFT + INDENT + RIGHT));
        let sent = row_of(&st, |r| r.starts_with("❯ the quick"));
        let input = st.last_input_top_row + 1;
        let mut n = 0;
        while st.visible_row_meta[input + n].gutter_cols == 2
            && !st.visible_row_texts[input + n].is_empty()
        {
            let (a, b) = (&st.visible_row_texts[sent + n], &st.visible_row_texts[input + n]);
            // The input keeps the wrap-boundary space (contiguous byte rows); the sent
            // prompt elides it. Both render identically.
            assert_eq!(a.trim_end(), b.trim_end(), "wrapped row {n} matches");
            assert_eq!(st.visible_row_meta[sent + n].gutter_cols, 2);
            assert_eq!(st.visible_row_meta[input + n].gutter_cols, 2);
            assert!(a.width() <= w as usize - 2, "2-col right margin: {a:?}");
            if n > 0 {
                assert!(a.starts_with("  ") && !a.starts_with("   "), "body at col 2: {a:?}");
            }
            n += 1;
            if input + n >= st.visible_row_texts.len() {
                break;
            }
        }
        assert!(n >= 2, "prompt wrapped");
        // Before any reply arrives, the area below the prompt stays clean: no dashed stub and
        // no inline spinner, even while streaming or cancelling.
        for (streaming, cancelling) in [(false, false), (true, false), (true, true)] {
            (st.streaming, st.cancelling) = (streaming, cancelling);
            draw_once(&mut st, w, 24);
            for row in sent + n..st.last_input_top_row {
                assert_eq!(st.visible_row_texts[row].trim(), "", "row {row} below prompt");
            }
        }
        (st.streaming, st.cancelling) = (true, false);

        // Once the assistant starts replying, the dashed stub appears to separate prompt & reply.
        st.apply_agent_event(crate::agent::AgentEvent::TextDelta("reply".into()));
        draw_once(&mut st, w, 24);
        let sent2 = row_of(&st, |r| r.starts_with("❯ the quick"));
        assert_eq!(st.visible_row_texts[sent2 + n], format!("  {}", "╌".repeat(STUB_LEN)));
    }

    #[test]
    fn turn_rule_stub_indent_and_vertical_rhythm() {
        use crate::agent::AgentEvent;
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.push_user_turn("q".into());
        finished_tool(&mut st, "t1");
        finished_tool(&mut st, "t2");
        st.apply_agent_event(AgentEvent::TextDelta("answer".into()));
        st.apply_agent_event(AgentEvent::TurnFinished);
        st.scroll_mode = super::super::state::ScrollMode::Bottom;
        draw_once(&mut st, 50, 30);

        let rule = row_of(&st, |r| r.contains("turn 1"));
        let text = &st.visible_row_texts[rule];
        assert!(text.starts_with("─"), "rule at col 0: {text:?}");
        assert!(text.ends_with(" ─"));
        assert!(text.contains(" · "), "live turn shows HH:MM: {text:?}");
        assert_eq!(text.width(), 50, "rule spans the full width");
        assert!(st.visible_row_meta[rule].skip_copy);

        assert_eq!(st.visible_row_texts[rule + 1], "❯ q");
        assert_eq!(st.visible_row_texts[rule + 2], format!("  {}", "╌".repeat(12)));
        assert!(st.visible_row_meta[rule + 2].skip_copy);

        // Output directly under the stub, indented 2, consecutive tools packed tight.
        let t1 = rule + 3;
        assert!(st.visible_row_texts[t1].starts_with("  ▸ Bash ls"));
        assert!(st.visible_row_texts[t1 + 1].starts_with("  ▸ Bash ls"));
        assert_eq!(st.visible_row_meta[t1].gutter_cols, 2);
        // Tool -> Assistant: exactly one blank line.
        assert_eq!(st.visible_row_texts[t1 + 2], "");
        assert_eq!(st.visible_row_texts[t1 + 3], "  answer");
        assert_eq!(st.visible_row_meta[t1 + 3].gutter_cols, 2);
    }

    #[test]
    fn tool_name_is_not_bold_unless_selected() {
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.push_user_turn("q".into());
        finished_tool(&mut st, "t1");
        let buf = draw_once(&mut st, 50, 20);
        let y = row_of(&st, |r| r.contains("Bash ls")) as u16;
        assert!(!buf[(4u16, y)].modifier.contains(Modifier::BOLD));

        st.focus = FocusMode::Browse;
        st.selected_block = Some(1);
        let buf = draw_once(&mut st, 50, 20);
        assert!(buf[(4u16, y)].modifier.contains(Modifier::BOLD));
    }

    #[test]
    fn run_button_columns_match_the_screen() {
        use crate::agent::AgentEvent;
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.push_user_turn("q".into());
        st.apply_agent_event(AgentEvent::TextDelta("hi\n\n```bash\nls\n```\n".into()));
        st.apply_agent_event(AgentEvent::TurnFinished);
        // The second frame is served from the render cache: the shift must not accumulate.
        for _ in 0..2 {
            let buf = draw_once(&mut st, 50, 30);
            let row = row_of(&st, |r| r.contains("[run]"));
            let (c0, c1) = st.visible_row_meta[row].run_col_range.expect("run range");
            let on_screen: String =
                (c0..=c1).map(|x| buf[(x, row as u16)].symbol().to_string()).collect();
            assert_eq!(on_screen, "[run]");
            let text = &st.visible_row_texts[row];
            assert_eq!(c0 as usize, text[..text.find("[run]").unwrap()].width());
        }
    }

    #[test]
    fn drag_copy_skips_turn_rules_and_stubs() {
        use crate::agent::AgentEvent;
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.push_user_turn("first".into());
        st.apply_agent_event(AgentEvent::TextDelta("one".into()));
        st.apply_agent_event(AgentEvent::TurnFinished);
        st.push_user_turn("second".into());
        st.apply_agent_event(AgentEvent::TextDelta("two".into()));
        st.apply_agent_event(AgentEvent::TurnFinished);
        st.scroll_mode = super::super::state::ScrollMode::Bottom;
        draw_once(&mut st, 50, 30);

        let r0 = row_of(&st, |r| r.contains("turn 1"));
        let r1 = row_of(&st, |r| r == "  two");
        st.selection_anchor = Some((r0, 0));
        st.selection_head = Some((r1, 49));
        assert_eq!(
            st.extract_selected_text().as_deref(),
            Some("first\none\n\nsecond\ntwo")
        );
    }

    #[test]
    fn held_prompt_pins_long_turn_and_bottom_shows_last_line() {
        use crate::agent::AgentEvent;
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.push_user_turn("the question".into());
        let body: String = (0..60).map(|i| format!("line {i}\n\n")).collect();
        st.apply_agent_event(AgentEvent::TextDelta(format!("{body}THE END")));
        st.apply_agent_event(AgentEvent::TurnFinished);
        st.scroll_mode = super::super::state::ScrollMode::Bottom;
        let buf = draw_once(&mut st, 50, 24);

        let convo_top = 1usize;
        assert!(
            st.visible_row_texts[convo_top].starts_with("─")
                && st.visible_row_texts[convo_top].contains(" turn 1 "),
            "sticky top pins the turn rule: {:?}",
            st.visible_row_texts[convo_top]
        );
        assert!(st.visible_row_meta[convo_top].skip_copy);
        assert_eq!(st.visible_row_texts[convo_top + 1], "❯ the question");
        let (seam_row, seam_block) = st.visible_seam.expect("seam drawn");
        assert_eq!(seam_row, convo_top + 2);
        assert_eq!(seam_block, 0);
        let seam_text = &st.visible_row_texts[seam_row];
        assert!(seam_text.starts_with("┄"), "full-width dashed seam: {seam_text:?}");
        assert!(seam_text.contains(" ↑ ") && seam_text.ends_with(" rows ┄"), "{seam_text:?}");
        assert_eq!(seam_text.width(), 50);
        assert!(st.visible_row_meta[seam_row].skip_copy);
        // The `↑ N rows` badge is accented in Cyan so it doesn't blend into DarkGray Thinking rows.
        let arrow_col = seam_text[..seam_text.find('↑').unwrap()].width() as u16;
        assert_eq!(buf[(arrow_col, seam_row as u16)].fg, Color::Cyan);

        // The final line is still on screen, directly above the input box's top rule.
        assert_eq!(st.visible_row_texts[st.last_input_top_row - 1], "  THE END");
        assert_eq!(st.lines_below_viewport(), 0);

        // Hidden-row count matches the scroll geometry: total minus what is visible.
        let n: usize = seam_text
            .split(" ↑ ")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let viewport = st.last_viewport_height;
        // Held header takes 3 rows (turn rule + 1-line prompt + seam); turn head is 3 rows.
        assert_eq!(n, st.last_total_lines - (viewport - 3) - 3);

        // Clicking the seam jumps to the prompt; the held prompt then disappears.
        st.scroll_to_block(seam_block);
        draw_once(&mut st, 50, 24);
        assert!(st.visible_seam.is_none());
        assert!(st.visible_row_texts[convo_top].contains("turn 1"));
    }

    #[test]
    fn wrap_text_never_starts_a_row_with_closing_punctuation() {
        // Width 6 = three CJK chars; the comma would start row 2 without the rule.
        let rows = wrap_text("你好世，界。", 6);
        assert_eq!(rows, vec!["你好", "世，", "界。"]);
        for r in &rows {
            assert!(!r.starts_with(['，', '。']));
            assert!(r.width() <= 6);
        }
        assert_eq!(wrap_text("abc)", 3), vec!["ab", "c)"]);
    }

    #[test]
    fn render_cache_reuses_blocks_and_invalidates_on_change() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        use crate::agent::AgentEvent;

        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.push_user_turn("question".into());
        st.apply_agent_event(AgentEvent::ThinkingDelta("hmm".into()));
        st.apply_agent_event(AgentEvent::ToolStart {
            id: "t1".into(),
            name: "Bash".into(),
            summary: "ls".into(),
            input: serde_json::json!({"command": "ls"}),
        });
        st.apply_agent_event(AgentEvent::TextDelta("**answer**".into()));
        let n = st.blocks.len() as u64;
        let draw_at = |st: &mut AppState, w: u16| {
            let mut t = Terminal::new(TestBackend::new(w, 30)).unwrap();
            t.draw(|f| draw(f, st)).unwrap();
            (st.render_cache.hits, st.render_cache.misses)
        };

        assert_eq!(draw_at(&mut st, 80), (0, n), "cold cache renders every block");
        assert_eq!(draw_at(&mut st, 80), (n, n), "same width: all hits, no re-render");

        // Width change re-renders everything.
        assert_eq!(draw_at(&mut st, 60).1, 2 * n);
        let base = draw_at(&mut st, 60).1;
        assert_eq!(base, 2 * n);

        // Expand toggle re-renders only that block.
        st.toggle_block_at(2);
        assert_eq!(draw_at(&mut st, 60).1, base + 1);
        assert!(st.visible_row_texts.iter().any(|r| r.contains("ls")));

        // Selection change in Browse mode re-renders the newly selected block, then the old one.
        st.focus = FocusMode::Browse;
        st.selected_block = Some(1);
        assert_eq!(draw_at(&mut st, 60).1, base + 2);
        st.selected_block = Some(2);
        assert_eq!(draw_at(&mut st, 60).1, base + 4);

        // A streaming delta re-renders only the growing block, and the new text is visible.
        st.apply_agent_event(AgentEvent::TextDelta(" more text".into()));
        assert_eq!(draw_at(&mut st, 60).1, base + 5);
        assert!(st.visible_row_texts.iter().any(|r| r.contains("answer more text")));

        // Tool completion flips `done` and fills output: re-rendered, not stale.
        st.apply_agent_event(AgentEvent::ToolDone {
            id: "t1".into(),
            name: "Bash".into(),
            is_error: false,
            output: "file.txt".into(),
            snapshot_step: None,
            diff_summary: None,
        });
        assert_eq!(draw_at(&mut st, 60).1, base + 6);
        assert!(st.visible_row_texts.iter().any(|r| r.contains("[ok]")));
        assert!(st.visible_row_texts.iter().any(|r| r.contains("file.txt")));
    }

    #[test]
    fn wrap_prose_word_wraps_and_honors_newlines() {
        let rows = wrap_prose("hello brave new world\n\n你好世界", 11);
        let texts: Vec<&str> = rows.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(texts, vec!["hello brave", "new world", "", "你好世界"]);
        let joins: Vec<WrapJoin> = rows.iter().map(|(_, j)| *j).collect();
        assert_eq!(
            joins,
            vec![WrapJoin::Newline, WrapJoin::Space, WrapJoin::Newline, WrapJoin::Newline]
        );
        // `wrap_text` (used by `/ps`) is still a plain character wrap.
        assert_eq!(wrap_text("hello brave new", 11), vec!["hello brave", " new"]);
    }

    /// Drag-select every row from `first` through `last` and return the copied text.
    fn drag_copy(st: &mut AppState, first: usize, last: usize) -> String {
        st.selection_anchor = Some((first, 0));
        st.selection_head = Some((last, 200));
        st.extract_selected_text().unwrap_or_default()
    }

    #[test]
    fn prose_blocks_word_wrap_and_drag_copy_restores_spaces() {
        let w: u16 = 20; // out_width 16; Thinking/Divider body width 12
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.push_user_turn("alpha beta gamma delta epsilon".into());
        st.blocks.push(Block::Thinking {
            text: "think about words carefully".into(),
            text_blob: None,
            text_chars: None,
            expanded: true,
        });
        st.blocks.push(Block::Divider {
            label: "compacted".into(),
            summary: Some("summary keeps words intact".into()),
            expanded: true,
        });
        st.push_notice("notice text wraps on word boundaries", false);
        draw_once(&mut st, w, 40);

        // User prompt (text width 16).
        let p0 = row_of(&st, |r| r.starts_with("❯ alpha"));
        assert_eq!(st.visible_row_texts[p0], "❯ alpha beta gamma");
        assert_eq!(st.visible_row_texts[p0 + 1], "  delta epsilon");
        assert_eq!(st.visible_row_meta[p0 + 1].wrap_join, WrapJoin::Space);
        assert_eq!(drag_copy(&mut st, p0, p0 + 1), "alpha beta gamma delta epsilon");

        // Expanded thinking.
        let t0 = row_of(&st, |r| r.contains("│ think"));
        let rows: Vec<&str> = (t0..t0 + 3).map(|r| st.visible_row_texts[r].trim_start()).collect();
        assert_eq!(rows, vec!["│ think about", "│ words", "│ carefully"]);
        assert_eq!(drag_copy(&mut st, t0, t0 + 2), "think about words carefully");

        // Expanded boundary summary.
        let d0 = row_of(&st, |r| r.contains("│ summary"));
        assert_eq!(st.visible_row_texts[d0].trim_start(), "│ summary");
        assert_eq!(drag_copy(&mut st, d0, d0 + 2), "summary keeps words intact");

        // Notice (full out_width 16).
        let n0 = row_of(&st, |r| r.contains("notice text"));
        assert_eq!(st.visible_row_texts[n0].trim(), "notice text");
        assert_eq!(st.visible_row_texts[n0 + 1].trim(), "wraps on word");
        assert_eq!(drag_copy(&mut st, n0, n0 + 2), "notice text wraps on word boundaries");
    }

    #[test]
    fn input_box_word_wraps_and_drag_copy_is_lossless() {
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.input = "hello world foo 你好世界".into();
        st.cursor_byte = 0;
        st.focus = FocusMode::Browse;
        draw_once(&mut st, 12, 14); // inner input width 8
        let top = st.last_input_top_row;
        assert_eq!(st.visible_row_texts[top + 1], "❯ hello ");
        assert_eq!(st.visible_row_texts[top + 2], "  world ");
        assert_eq!(st.visible_row_texts[top + 3], "  foo 你好");
        assert_eq!(st.visible_row_texts[top + 4], "  世界");
        assert_eq!(drag_copy(&mut st, top + 1, top + 4), "hello world foo 你好世界");
    }

    #[test]
    fn header_wraps_to_two_rows_on_narrow_tall_windows_while_footer_stays_one_row() {
        let mut st = AppState::new(
            "gemini-4-neon".into(),
            "s1".into(),
            "/tmp".into(),
            0,
            true,
            &[],
        );
        st.profile = "neon".into();
        st.effort = Some("medium".into());
        st.last_input_tokens = 135_200;
        st.last_cached_tokens = 124_000;
        st.keepwarm = KeepwarmState::Warm;
        st.quota_info = Some("5h: 12%".into());
        st.streaming = true;
        st.new_build_available = true;
        st.subprocesses = vec![crate::procs::SubprocessInfo {
            pid: 99,
            ppid: 1,
            elapsed: "12s".into(),
            etime_secs: 12,
            label: "cargo build --release".into(),
            command: "cargo build --release".into(),
            log_path: None,
        }];

        // Wide window: 1-row header + 1-row status bar at bottom (3 input rows: top rule, line, bottom rule).
        draw_once(&mut st, 200, 30);
        assert!(st.visible_row_texts[0].contains("shield:on"));
        assert!(st.visible_row_texts[0].contains("5h: 12%"));
        assert_eq!(st.last_input_top_row, 26); // 30 - 1 status row - 3 input rows

        // Narrow-and-tall window: the header expands to 2 rows.
        let buf = draw_once(&mut st, 64, 30);
        let hdr = format!("{}\n{}", st.visible_row_texts[0], st.visible_row_texts[1]);
        assert!(hdr.contains("zoe") && hdr.contains("neon · gemini-4-neon (medium)"));
        assert!(hdr.contains("shield:on") && hdr.contains("5h: 12%"));
        assert!(!st.visible_row_texts[0].contains("5h: 12%"), "wrapped onto row 2");
        assert!(st.visible_row_texts[1].contains("5h: 12%"));

        // The footer stays on 1 row and right-aligned procs_pill_span matches exact screen coords.
        let (pill_row, c0, c1) = st.procs_pill_span.expect("procs pill span");
        let on_screen: String = (c0..=c1)
            .map(|x| buf[(x, pill_row as u16)].symbol().to_string())
            .collect();
        assert!(on_screen.starts_with("⚙ cargo build") && on_screen.ends_with("12s"), "{on_screen:?}");
        assert_eq!(st.last_input_top_row, 26);
        assert_eq!(pill_row, 29);
        assert_eq!(c1, 63, "procs indicator anchored flush-right");
        assert!(st.visible_row_texts[29].contains("/reload"));
        // Streaming indicator embeds in-place on the input top rule (no status-bar jump).
        let input_rule = screen_row(&buf, st.last_input_top_row as u16);
        assert!(
            input_rule.contains("⠋ streaming") && input_rule.contains("Esc cancel"),
            "expected streaming badge on input top rule, got: {input_rule:?}"
        );
        let top_while_streaming = st.last_input_top_row;
        st.streaming = false;
        draw_once(&mut st, 64, 30);
        assert_eq!(
            st.last_input_top_row, top_while_streaming,
            "toggling streaming must not shift input box position"
        );
        st.streaming = true;

        // Short window (< 16 rows): stays 1 row each so conversation viewport isn't starved.
        draw_once(&mut st, 64, 12);
        assert_eq!(st.last_input_top_row, 8); // 12 - 1 status row - 3 input rows
        assert!(st.visible_row_texts[0].contains("zoe"));
        assert!(!st.visible_row_texts[1].contains("5h: 12%"));
    }

    fn proc(label: &str) -> crate::procs::SubprocessInfo {
        crate::procs::SubprocessInfo {
            pid: 99,
            ppid: 1,
            elapsed: "1m12s".into(),
            etime_secs: 72,
            label: label.into(),
            command: label.into(),
            log_path: None,
        }
    }

    fn scrolled_up_state() -> AppState {
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        let text = (0..60).map(|i| format!("line {i}\n\n")).collect::<String>();
        st.apply_agent_event(crate::agent::AgentEvent::TextDelta(text));
        st.apply_agent_event(crate::agent::AgentEvent::TurnFinished);
        st.streaming = false;
        st.scroll_mode = crate::tui::state::ScrollMode::Manual;
        st.scroll_top = 5;
        st
    }

    #[test]
    fn input_rule_shows_one_slot_by_priority() {
        let mut st = scrolled_up_state();
        let rule = |st: &mut AppState, w: u16| {
            let buf = draw_once(st, w, 24);
            screen_row(&buf, st.last_input_top_row as u16)
        };

        // Scrolled up and idle: lines below, on the rule and not in the footer.
        let row = rule(&mut st, 60);
        let below = st.lines_below_viewport();
        assert!(below > 1);
        assert!(row.ends_with(&format!("─ ↓ {below} more lines · click ──")), "{row:?}");
        assert!(!st.visible_row_texts[23].contains('↓'), "{:?}", st.visible_row_texts[23]);
        // Browse mode advertises the `G` key instead.
        st.focus = FocusMode::Browse;
        let row = rule(&mut st, 60);
        assert!(row.ends_with(&format!("─ ↓ {below} more lines · G ──")), "{row:?}");
        st.focus = FocusMode::Input;
        // Narrow: degrades to the bare count.
        let row = rule(&mut st, 16);
        let below = st.lines_below_viewport();
        assert!(row.ends_with(&format!("─ ↓ {below} ")), "{row:?}");

        // Streaming wins over lines below; a non-empty prompt keeps [copy] on the right and
        // a compact streaming spinner on the left.
        st.streaming = true;
        let row = rule(&mut st, 60);
        assert!(row.contains("streaming · Esc cancel") && !row.contains("more line"), "{row:?}");
        st.input = "hi".into();
        let row = rule(&mut st, 60);
        assert!(row.contains("[copy]") && row.contains("streaming"), "{row:?}");

        // At the bottom: plain rule.
        st.input.clear();
        st.streaming = false;
        st.scroll_mode = crate::tui::state::ScrollMode::Bottom;
        assert_eq!(rule(&mut st, 60), "─".repeat(60));
    }

    #[test]
    fn input_rule_badge_copies_on_single_row_drag_only() {
        let mut st = scrolled_up_state();
        draw_once(&mut st, 60, 24);
        let rule = st.last_input_top_row;
        let below = st.lines_below_viewport();
        let badge = format!("↓ {below} more lines · click");
        assert!(st.visible_row_meta[rule].skip_copy);
        let text = &st.visible_row_texts[rule];
        let c0 = text[..text.find('↓').unwrap()].width() as u16;
        let c1 = c0 + badge.width() as u16 - 1;

        // Single-row drag along the rule copies the selected badge text.
        st.selection_anchor = Some((rule, c0));
        st.selection_head = Some((rule, c1));
        assert_eq!(st.extract_selected_text().as_deref(), Some(badge.as_str()));

        // A multi-row drag crossing the rule still skips it.
        st.selection_anchor = Some((rule - 1, 0));
        st.selection_head = Some((rule + 1, 59));
        let got = st.extract_selected_text().unwrap_or_default();
        assert!(!got.contains('↓') && !got.contains('─'), "{got:?}");
    }

    #[test]
    fn clicking_input_rule_badge_jumps_to_bottom() {
        use crossterm::event::{Event, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
        let mut st = scrolled_up_state();
        draw_once(&mut st, 60, 24);
        assert!(st.lines_below_viewport() > 0);
        let (row, c0, c1) = st.jump_bottom_span.expect("jump span");
        assert_eq!(row, st.last_input_top_row);
        let text = &st.visible_row_texts[row];
        assert_eq!(c0 as usize, text[..text.find('↓').unwrap()].width() - 1);
        let below = st.lines_below_viewport();
        assert_eq!(c1 - c0 + 1, format!(" ↓ {below} more lines · click ").width() as u16);

        let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let (cancel_tx, _cancel_rx) = tokio::sync::watch::channel(false);
        let col = (c0 + c1) / 2;
        for kind in [MouseEventKind::Down(MouseButton::Left), MouseEventKind::Up(MouseButton::Left)] {
            let ev = MouseEvent { kind, column: col, row: row as u16, modifiers: KeyModifiers::NONE };
            crate::tui::handle_term_event(&mut st, Event::Mouse(ev), &cmd_tx, &cancel_tx, &mut false);
        }
        assert_eq!(st.scroll_mode, crate::tui::state::ScrollMode::Bottom);

        // At the bottom the badge (and its click target) disappears.
        draw_once(&mut st, 60, 24);
        assert_eq!(st.lines_below_viewport(), 0);
        assert!(st.jump_bottom_span.is_none());
    }

    #[test]
    fn footer_is_one_row_and_input_never_shifts() {
        for w in [24u16, 40, 64, 80, 200] {
            for mask in 0u32..64 {
                let on = |bit: u32| mask & (1 << bit) != 0;
                let mut st = scrolled_up_state();
                st.streaming = on(0);
                if on(1) {
                    st.set_status_notice("copied 42 chars to the clipboard just now");
                }
                if on(2) {
                    st.subprocesses = vec![proc("cargo build --release --workspace"), proc("agy")];
                }
                if !on(3) {
                    st.scroll_mode = crate::tui::state::ScrollMode::Bottom;
                }
                if on(4) {
                    st.new_build_available = true;
                    st.ahead_turns = 3;
                }
                if on(5) {
                    st.focus = FocusMode::Browse;
                }
                let buf = draw_once(&mut st, w, 30);
                let ctx = format!("w={w} mask={mask:06b} footer={:?}", st.visible_row_texts[29]);
                assert_eq!(st.last_input_top_row, 26, "{ctx}");
                assert!(st.visible_row_texts[29].width() <= w as usize, "clipped: {ctx}");
                if on(1) {
                    assert!(st.visible_row_texts[29].contains("✓ c"), "{ctx}");
                }
                assert_eq!(st.procs_pill_span.is_some(), on(2), "{ctx}");
                if let Some((row, c0, c1)) = st.procs_pill_span {
                    assert_eq!(row, 29, "{ctx}");
                    assert_eq!(c1, w - 1, "procs anchored flush-right: {ctx}");
                    let pill: String = (c0..=c1).map(|x| buf[(x, 29)].symbol()).collect();
                    assert!(pill.starts_with("⚙ 2"), "{pill:?} {ctx}");
                    assert!((c0..=c1).all(|x| buf[(x, 29)].fg == Color::Cyan && buf[(x, 29)].bg == Color::Reset), "{ctx}");
                }
            }
        }
    }

    #[test]
    fn notice_replaces_footer_hints_in_place() {
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        draw_once(&mut st, 80, 24);
        assert!(st.visible_row_texts[23].contains("/help"));

        st.set_status_notice("copied 42 chars");
        let buf = draw_once(&mut st, 80, 24);
        assert_eq!(st.visible_row_texts[23], "✓ copied 42 chars");
        assert_eq!(buf[(0, 23)].fg, Color::Green);
        assert_eq!(buf[(0, 23)].bg, Color::Reset);

        st.status_notice = None;
        draw_once(&mut st, 80, 24);
        assert!(st.visible_row_texts[23].contains("/help"));
    }
}
