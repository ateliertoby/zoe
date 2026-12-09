//! Floating overlays: slash palette, rewind, model picker, `/ps` and shell panels.

use super::{expand_tabs, truncate_with_ellipsis, wrap_text};
use crate::tui::rewind::RewindPane;
use crate::tui::state::{
    AppState, ModelPickerModal, ProcsModal, RowCopyMeta, ShellModal, SlashMenu, WrapJoin,
};
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block as RBlock, Borders, Clear, Paragraph, Wrap};
use unicode_width::UnicodeWidthStr;

/// Max item rows of the inline slash palette.
const SLASH_MENU_MAX_ROWS: usize = 8;

/// Borderless inline slash palette drawn directly above the prompt's top rule, between the
/// header and the input. Covered rows are re-registered for drag-copy as the palette text.
pub(super) fn draw_slash_menu(frame: &mut Frame, header: Rect, input: Rect, state: &mut AppState, menu: &SlashMenu) {
    let top = header.y + header.height;
    let avail = input.y.saturating_sub(top) as usize;
    let rows = menu.items.len().min(SLASH_MENU_MAX_ROWS).min(avail.saturating_sub(1));
    if rows == 0 {
        return;
    }
    let height = rows + 1;
    let rect = Rect {
        x: input.x,
        y: input.y - height as u16,
        width: input.width,
        height: height as u16,
    };
    let width = rect.width as usize;
    let dim = Style::default().fg(Color::DarkGray);
    let accent = Style::default().fg(Color::Cyan);

    let sel = state.slash_menu_selected.min(menu.items.len() - 1);
    let start = (sel + 1).saturating_sub(rows);
    let shown = &menu.items[start..start + rows];
    let label_w = shown
        .iter()
        .map(|it| {
            let hint = if it.hint.is_empty() { 0 } else { it.hint.width() + 1 };
            it.display.width() + hint
        })
        .max()
        .unwrap_or(0)
        .min(width.saturating_sub(8) / 2);

    let mut lines: Vec<Line<'static>> = Vec::with_capacity(height);
    let mut texts: Vec<String> = Vec::with_capacity(height);
    let head = format!("─ {} · ↑/↓ Tab Enter Esc ", menu.title);
    let head_text = format!("{head}{}", "─".repeat(width.saturating_sub(head.width())));
    lines.push(Line::from(Span::styled(head_text.clone(), dim)));
    texts.push(head_text);
    for (i, it) in shown.iter().enumerate() {
        let selected = start + i == sel;
        let used = it.display.width() + if it.hint.is_empty() { 0 } else { it.hint.width() + 1 };
        let pad = " ".repeat(label_w.saturating_sub(used) + 2);
        let mut spans = vec![if selected {
            Span::styled("▸ ", accent)
        } else {
            Span::raw("  ")
        }];
        spans.push(if selected {
            Span::styled(it.display.clone(), accent.add_modifier(Modifier::BOLD))
        } else {
            Span::raw(it.display.clone())
        });
        let mut text = format!("  {}", it.display);
        if !it.hint.is_empty() {
            spans.push(Span::styled(format!(" {}", it.hint), dim));
            text.push(' ');
            text.push_str(&it.hint);
        }
        if !it.description.is_empty() {
            spans.push(Span::styled(format!("{pad}{}", it.description), dim));
            text.push_str(&pad);
            text.push_str(&it.description);
        }
        lines.push(Line::from(spans));
        texts.push(text);
    }

    frame.render_widget(Clear, rect);
    frame.render_widget(Paragraph::new(lines), rect);
    for (i, text) in texts.into_iter().enumerate() {
        let row = rect.y as usize + i;
        if row < state.visible_row_texts.len() {
            state.visible_row_texts[row] = text;
            state.visible_row_meta[row] = RowCopyMeta::default();
            state.visible_row_blocks[row] = None;
        }
    }
    state.visible_badges.retain(|&(r, _)| r < rect.y as usize);
    if state.visible_seam.is_some_and(|(r, _)| r >= rect.y as usize && r < input.y as usize) {
        state.visible_seam = None;
    }
}

/// Diff or branch tree popup of the inline rewind mode.
pub(super) fn draw_rewind_pane(frame: &mut Frame, area: Rect, state: &AppState) {
    let Some(r) = &state.rewind else { return };
    let (size, title) = match &r.pane {
        RewindPane::None => return,
        RewindPane::Diff(d) => (
            (90, 80),
            format!(
                " Disk #{} → #{} — b:{}  PgUp/PgDn:scroll  d/Esc:close ",
                r.view.current_step,
                d.step,
                if d.byte_mode { "text diff" } else { "byte diff" }
            ),
        ),
        RewindPane::Tree(_) => (
            (80, 70),
            format!(" Branches [{}] — ↑/↓:select  Enter:jump  t/Esc:back ", r.scope.label()),
        ),
    };
    let popup = centered_rect(size.0, size.1, area);
    let outer = RBlock::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Cyan))
        .title(title);
    let inner = outer.inner(popup);
    frame.render_widget(Clear, popup);
    frame.render_widget(outer, popup);
    let height = inner.height as usize;

    let lines: Vec<Line> = match &r.pane {
        RewindPane::None => return,
        RewindPane::Diff(d) => {
            d.lines.iter().skip(d.scroll).take(height).map(|l| diff_line(l)).collect()
        }
        RewindPane::Tree(selected) => r
            .view
            .tree
            .iter()
            .enumerate()
            .skip((selected + 1).saturating_sub(height))
            .take(height)
            .map(|(i, row)| {
                let (marker, color) = match (row.is_head, row.is_active) {
                    (true, _) => ("●", Color::Green),
                    (_, true) => ("○", Color::Reset),
                    _ => ("·", Color::DarkGray),
                };
                let style = if i == *selected {
                    Style::default().fg(Color::Black).bg(Color::Cyan).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(color)
                };
                Line::from(vec![
                    Span::styled(row.graph_prefix.as_str(), Style::default().fg(Color::DarkGray)),
                    Span::styled(format!("{marker} {}", row.prompt_snippet), style),
                ])
            })
            .collect(),
    };
    frame.render_widget(Paragraph::new(lines), inner);
}

fn diff_line(l: &str) -> Line<'_> {
    let style = if l.starts_with('+') && !l.starts_with("+++") {
        Style::default().fg(Color::Green)
    } else if l.starts_with('-') && !l.starts_with("---") {
        Style::default().fg(Color::Red)
    } else if l.starts_with("===") || l.starts_with("@@") {
        Style::default().fg(Color::Cyan)
    } else {
        Style::default()
    };
    Line::from(Span::styled(l, style))
}

pub(super) fn draw_rewind_overlay(frame: &mut Frame, area: Rect, r: &crate::tui::state::RewindModal) {
    let popup = centered_rect(90, 80, area);
    frame.render_widget(Clear, popup);

    let outer = RBlock::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Cyan))
        .title(format!(
            " Rewind Timeline — ↑/↓:select  b:{}  Enter:rewind  Esc:close ",
            if r.byte_mode { "text diff" } else { "byte diff" }
        ));
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);

    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(38), Constraint::Percentage(62)])
        .split(inner);

    let step_lines: Vec<Line> = r
        .steps
        .iter()
        .enumerate()
        .map(|(idx, row)| {
            let cur = if row.is_current { "*" } else { " " };
            let txt = format!(
                "{cur} #{:<2} (+{} ~{} -{}) {}",
                row.step, row.added, row.modified, row.deleted, row.label
            );
            let style = if idx == r.selected {
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            Line::from(Span::styled(txt, style))
        })
        .collect();
    frame.render_widget(
        Paragraph::new(step_lines).block(RBlock::default().borders(Borders::RIGHT).title(" Steps ")),
        cols[0],
    );

    let diff_lines: Vec<Line> = r
        .diff_lines
        .iter()
        .skip(r.diff_scroll)
        .map(|l| diff_line(l))
        .collect();
    frame.render_widget(
        Paragraph::new(diff_lines)
            .block(RBlock::default().title(if r.byte_mode {
                " Byte Diff "
            } else {
                " Diff "
            }))
            .wrap(Wrap { trim: false }),
        cols[1],
    );
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vert[1])[1]
}

pub(super) fn draw_model_picker_overlay(frame: &mut Frame, area: Rect, m: &ModelPickerModal) {
    let popup = centered_rect(64, 70, area);
    frame.render_widget(Clear, popup);

    let outer = RBlock::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Cyan))
        .title(" Model Picker (/model <profile>[/<model>] [effort]) ");
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(3), Constraint::Length(1)])
        .split(inner);

    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut selected_line = 0usize;
    let mut last_group: Option<&str> = None;
    for (idx, entry) in m.entries.iter().enumerate() {
        if last_group != Some(entry.group.as_str()) {
            if !lines.is_empty() {
                lines.push(Line::from(""));
            }
            lines.push(Line::from(Span::styled(
                format!(" {} ", entry.group),
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            )));
            last_group = Some(entry.group.as_str());
        }
        let is_sel = idx == m.selected;
        if is_sel {
            selected_line = lines.len();
        }
        let cursor = if is_sel { "▸" } else { " " };
        let active = if entry.is_active { "●" } else { " " };
        let style = if is_sel {
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        } else if entry.is_active {
            Style::default().fg(Color::Green)
        } else {
            Style::default().fg(Color::White)
        };
        lines.push(Line::from(Span::styled(
            format!(" {cursor} {active} {}", entry.label),
            style,
        )));
    }

    let view_h = chunks[0].height as usize;
    let scroll = if selected_line + 2 > view_h {
        (selected_line + 2).saturating_sub(view_h)
    } else {
        0
    };
    frame.render_widget(
        Paragraph::new(lines).scroll((scroll as u16, 0)),
        chunks[0],
    );

    let footer = Line::from(vec![
        Span::styled(" ↑/↓ ", Style::default().fg(Color::Cyan)),
        Span::raw("select  "),
        Span::styled("←/→ ", Style::default().fg(Color::Cyan)),
        Span::raw("effort: "),
        Span::styled(
            m.selected_effort().unwrap_or("(default)").to_string(),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled("Enter ", Style::default().fg(Color::Green)),
        Span::raw("apply  "),
        Span::styled("Esc ", Style::default().fg(Color::DarkGray)),
        Span::raw("close"),
    ]);
    frame.render_widget(Paragraph::new(footer), chunks[1]);
}

/// Max display columns of a process label inside a `/ps` tab pill.
const PROC_TAB_LABEL_MAX: usize = 24;

/// Wrap log lines into `(row, join, style)` body rows `width` columns wide.
fn wrap_log_rows(lines: &[String], width: usize, rows: &mut Vec<(String, WrapJoin, Style)>) {
    for line in lines {
        let line = expand_tabs(line);
        if line.len() <= width {
            // Display width never exceeds the byte length.
            rows.push((line, WrapJoin::Newline, Style::default()));
            continue;
        }
        for (i, row) in wrap_text(&line, width).into_iter().enumerate() {
            let join = if i == 0 { WrapJoin::Newline } else { WrapJoin::Direct };
            rows.push((row, join, Style::default()));
        }
    }
}

/// `$ <first command line>` on the left and `status` on the right, `width` columns wide.
fn command_header(command: &str, status: String, color: Color, width: usize) -> Line<'static> {
    let status_w = UnicodeWidthStr::width(status.as_str());
    let cmd_w = width.saturating_sub(status_w + 2);
    let first = expand_tabs(command.lines().next().unwrap_or(""));
    let mut cmd = format!("$ {first}");
    if UnicodeWidthStr::width(cmd.as_str()) > cmd_w || command.lines().count() > 1 {
        cmd = truncate_with_ellipsis(&cmd, cmd_w);
    }
    let gap = width.saturating_sub(UnicodeWidthStr::width(cmd.as_str()) + status_w);
    Line::from(vec![
        Span::styled(cmd, Style::default().fg(Color::White).add_modifier(Modifier::BOLD)),
        Span::raw(" ".repeat(gap)),
        Span::styled(status, Style::default().fg(color)),
    ])
}

/// `/ps`: a live mini-terminal tailing the viewed subprocess, with a tab bar when there are
/// several processes.
pub(super) fn draw_procs_overlay(frame: &mut Frame, area: Rect, state: &mut AppState, m: &mut ProcsModal) {
    let popup = centered_rect(88, 75, area);
    frame.render_widget(Clear, popup);
    let muted = Style::default().fg(Color::DarkGray);

    // Owned tab data so `state` can be mutated below.
    let tabs: Vec<(u32, String, String, bool)> = m
        .tab_procs(&state.subprocesses)
        .into_iter()
        .map(|(p, exited)| (p.pid, p.label.clone(), p.elapsed.clone(), exited))
        .collect();
    let live = state.subprocesses.len();
    let title = match tabs.len() {
        0 => " No running subprocesses (/ps) ".to_string(),
        1 => " Subprocess ".to_string(),
        _ => format!(" Subprocesses ({live}) "),
    };
    let outer = RBlock::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Cyan))
        .title(title);
    let inner = outer.inner(popup);
    let tabs_h = u16::from(tabs.len() >= 2);
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(tabs_h), // Tab bar
            Constraint::Length(1),      // Header
            Constraint::Length(1),      // Divider
            Constraint::Min(1),         // Output
            Constraint::Length(1),      // Footer
        ])
        .horizontal_margin(1)
        .split(inner);
    let (tab_bar, header, divider, body, footer) =
        (chunks[0], chunks[1], chunks[2], chunks[3], chunks[4]);
    let width = body.width as usize;

    // Tab bar: `[● label elapsed]` pills, labels shrunk until they all fit.
    let mut pills: Vec<(u32, String, Style)> = Vec::new();
    if tabs_h == 1 {
        let text = |label_w: usize, (_, label, elapsed, exited): &(u32, String, String, bool)| {
            let label = if UnicodeWidthStr::width(label.as_str()) > label_w {
                truncate_with_ellipsis(label, label_w)
            } else {
                label.clone()
            };
            if *exited { format!("[✓ {label}]") } else { format!("[● {label} {elapsed}]") }
        };
        let total = |label_w: usize| -> usize {
            tabs.iter()
                .map(|t| UnicodeWidthStr::width(text(label_w, t).as_str()) + 1)
                .sum()
        };
        let label_w = (4..=PROC_TAB_LABEL_MAX)
            .rev()
            .find(|&w| total(w) <= tab_bar.width as usize + 1)
            .unwrap_or(4);
        for t in &tabs {
            let style = if Some(t.0) == m.selected_pid {
                Style::default().fg(Color::Black).bg(Color::Cyan).add_modifier(Modifier::BOLD)
            } else if t.3 {
                muted
            } else {
                Style::default().fg(Color::White)
            };
            pills.push((t.0, text(label_w, t), style));
        }
        // Still too wide: start the bar late enough that the selected pill is visible.
        let sel = pills.iter().position(|(pid, ..)| Some(*pid) == m.selected_pid).unwrap_or(0);
        let mut start = 0;
        let span = |a: usize, b: usize| -> usize {
            pills[a..=b].iter().map(|(_, t, _)| UnicodeWidthStr::width(t.as_str()) + 1).sum()
        };
        while start < sel && span(start, sel) > tab_bar.width as usize + 1 {
            start += 1;
        }
        let mut x = tab_bar.x;
        let right = tab_bar.x + tab_bar.width;
        for (pid, text, style) in pills.drain(start..) {
            let w = UnicodeWidthStr::width(text.as_str()) as u16;
            if x + w > right {
                break;
            }
            let rect = Rect { x, y: tab_bar.y, width: w, height: 1 };
            frame.render_widget(Paragraph::new(Span::styled(text, style)), rect);
            state.procs_tab_rects.push((x, tab_bar.y, w, 1, pid));
            x += w + 1;
        }
    }

    let mut rows: Vec<(String, WrapJoin, Style)> = Vec::new();
    let header_line = match m.viewed.as_ref() {
        Some(p) => {
            let (status, color) = if m.exited {
                (format!("PID {} · ✓ exited ({})", p.pid, p.elapsed), Color::Green)
            } else {
                (format!("PID {} · ● {}", p.pid, p.elapsed), Color::Cyan)
            };
            if p.log_path.is_some() {
                wrap_log_rows(&m.log_lines, width, &mut rows);
                if rows.is_empty() {
                    let text = if m.exited { "(no output)" } else { "(waiting for output…)" };
                    rows.push((text.into(), WrapJoin::Newline, muted));
                }
            } else {
                let info = format!("PID {} · PPID {} · {}", p.pid, p.ppid, p.elapsed);
                rows.push((info, WrapJoin::Newline, muted));
                let bold = Style::default().fg(Color::White).add_modifier(Modifier::BOLD);
                for (i, row) in wrap_text(&p.command, width.max(1)).into_iter().enumerate() {
                    let join = if i == 0 { WrapJoin::Newline } else { WrapJoin::Direct };
                    rows.push((row, join, bold));
                }
                rows.push((
                    "(no live log — only ! commands and zoe delegate/review stream logs)".into(),
                    WrapJoin::Newline,
                    muted,
                ));
            }
            command_header(&p.command, status, color, header.width as usize)
        }
        None => Line::from(Span::styled("(nothing running under this zoe)", muted)),
    };

    m.sync_layout(rows.len(), body.height as usize);
    let below = m.max_scroll - m.scroll;
    let outer = if below > 0 {
        outer.title_bottom(Line::from(format!(" ↓ {below} more · G to follow ")).right_aligned())
    } else {
        outer
    };
    frame.render_widget(outer, popup);
    frame.render_widget(Paragraph::new(header_line), header);
    frame.render_widget(
        Paragraph::new(Span::styled("─".repeat(divider.width as usize), muted)),
        divider,
    );
    let visible: Vec<(String, WrapJoin, Style)> =
        rows.into_iter().skip(m.scroll).take(m.page).collect();
    let lines: Vec<Line<'_>> = visible
        .iter()
        .map(|(text, _, style)| Line::from(Span::styled(text.as_str(), *style)))
        .collect();
    frame.render_widget(Paragraph::new(lines), body);

    let mut hint = String::new();
    if tabs.len() >= 2 {
        hint.push_str("←/→ switch · ");
    }
    hint.push_str("↑↓/Space/b scroll · G follow · c copy");
    if m.viewed.is_some() && !m.exited {
        hint.push_str(" · k kill");
    }
    hint.push_str(" · Esc close");
    frame.render_widget(Paragraph::new(Span::styled(hint, muted)), footer);

    state.procs_popup_rect = Some((popup.x, popup.y, popup.width, popup.height));
    capture_rows_for_copy(frame, area, state, popup.y, popup.y + popup.height);
    register_body_rows_for_copy(state, area, popup, header, body, &visible);
}

/// Live output panel of a `! <cmd>` job.
pub(super) fn draw_shell_overlay(frame: &mut Frame, area: Rect, state: &mut AppState, m: &mut ShellModal) {
    let popup = centered_rect(88, 75, area);
    frame.render_widget(Clear, popup);
    state.shell_popup_rect = Some(popup);

    let muted = Style::default().fg(Color::DarkGray);
    let outer = RBlock::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Cyan))
        .title(" Shell (outside sandbox) ");
    let inner = outer.inner(popup);
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // Header
            Constraint::Length(1), // Gap
            Constraint::Min(1),    // Output
            Constraint::Length(1), // Footer
        ])
        .horizontal_margin(1)
        .split(inner);
    let (header, body, footer) = (chunks[0], chunks[2], chunks[3]);
    let width = body.width as usize;

    let mut rows: Vec<(String, WrapJoin, Style)> = Vec::new();
    let mut header_line = Line::default();
    let mut running = false;
    match state.shell_job(m.job_id) {
        None => rows.push(("(output no longer available)".into(), WrapJoin::Newline, muted)),
        Some(job) => {
            running = job.is_running();
            let desc = job.exit_desc.as_deref().unwrap_or("exited");
            let elapsed = crate::procs::format_elapsed(job.elapsed().as_secs());
            let (status, color) = match job.exit_ok {
                _ if running => (format!("● running · {elapsed}"), Color::Cyan),
                Some(true) => (format!("✓ {desc} · {elapsed}"), Color::Green),
                _ => (format!("✗ {desc} · {elapsed}"), Color::Red),
            };
            header_line = command_header(&job.command, status, color, header.width as usize);

            if job.truncated_lines > 0 {
                let banner = format!("(… {} earlier lines trimmed)", job.truncated_lines);
                rows.push((banner, WrapJoin::Newline, muted));
            }
            wrap_log_rows(&job.lines, width, &mut rows);
            if rows.is_empty() {
                let text = if running { "(running…)" } else { "(no output)" };
                rows.push((text.into(), WrapJoin::Newline, muted));
            }
        }
    }

    m.sync_layout(rows.len(), body.height as usize);
    let below = m.max_scroll - m.scroll;
    let outer = if below > 0 {
        outer.title_bottom(Line::from(format!(" ↓ {below} more · G to follow ")).right_aligned())
    } else {
        outer
    };
    frame.render_widget(outer, popup);
    frame.render_widget(Paragraph::new(header_line), header);
    let visible: Vec<(String, WrapJoin, Style)> =
        rows.into_iter().skip(m.scroll).take(m.page).collect();
    let lines: Vec<Line<'_>> = visible
        .iter()
        .map(|(text, _, style)| Line::from(Span::styled(text.as_str(), *style)))
        .collect();
    frame.render_widget(Paragraph::new(lines), body);
    let hint = if running {
        "Esc hide (keeps running) · k / Ctrl+C stop · c copy · ↑↓/Space/b scroll · G follow"
    } else {
        "Esc close · c copy · ↑↓/Space/b scroll · G follow · drag copy"
    };
    frame.render_widget(Paragraph::new(Span::styled(hint, muted)), footer);

    // Drag-copy yields the output verbatim: no borders, no text beside the popup, no soft wraps.
    capture_rows_for_copy(frame, area, state, popup.y, popup.y + popup.height);
    register_body_rows_for_copy(state, area, popup, header, body, &visible);
}

/// After [`capture_rows_for_copy`], make drag-copy over a terminal-style popup yield the body
/// rows verbatim (original soft-wrap joins), keep the header row, and skip all other rows.
fn register_body_rows_for_copy(
    state: &mut AppState,
    area: Rect,
    popup: Rect,
    header: Rect,
    body: Rect,
    visible: &[(String, WrapJoin, Style)],
) {
    let gutter = (body.x - area.x) as usize;
    for y in popup.y..popup.y + popup.height {
        let row = (y - area.y) as usize;
        let (Some(text), Some(meta)) =
            (state.visible_row_texts.get_mut(row), state.visible_row_meta.get_mut(row))
        else {
            break;
        };
        let body_row = y.checked_sub(body.y).and_then(|i| visible.get(i as usize));
        if let Some((line, join, _)) = body_row {
            *text = format!("{}{line}", " ".repeat(gutter));
            meta.gutter_cols = gutter;
            meta.wrap_join = *join;
        } else if y == header.y {
            *text = crate::tui::state::slice_by_display_cols(
                text,
                0,
                gutter + (header.width as usize).saturating_sub(1),
            );
            meta.gutter_cols = gutter;
        } else {
            meta.skip_copy = true;
        }
    }
}

/// Re-read screen rows `y0..y1` from the frame buffer into `visible_row_texts` (plain text,
/// one char per display column) so drag-to-copy over an overlay lines up exactly with mouse
/// columns. Rows lose their conversation copy metadata / click targets.
fn capture_rows_for_copy(frame: &mut Frame, area: Rect, state: &mut AppState, y0: u16, y1: u16) {
    let buf = frame.buffer_mut();
    for y in y0..y1.min(area.y + area.height) {
        let row = (y - area.y) as usize;
        if row >= state.visible_row_texts.len() {
            break;
        }
        let mut text = String::new();
        let mut skip = 0usize;
        for x in area.x..area.x + area.width {
            if skip > 0 {
                // Trailing cell(s) of a wide glyph.
                skip -= 1;
                continue;
            }
            let sym = buf.cell((x, y)).map_or(" ", |c| c.symbol());
            skip = UnicodeWidthStr::width(sym).saturating_sub(1);
            text.push_str(if sym.is_empty() { " " } else { sym });
        }
        text.truncate(text.trim_end().len());
        state.visible_row_texts[row] = text;
        if let Some(meta) = state.visible_row_meta.get_mut(row) {
            *meta = RowCopyMeta::default();
        }
        if let Some(b) = state.visible_row_blocks.get_mut(row) {
            *b = None;
        }
        if state.visible_seam.is_some_and(|(r, _)| r == row) {
            state.visible_seam = None;
        }
    }
}
