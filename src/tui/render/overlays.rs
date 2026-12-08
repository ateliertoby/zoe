//! Floating overlays: slash palette, rewind, model picker, `/ps`, shell and code panels.

use super::{expand_tabs, truncate_with_ellipsis, wrap_text};
use crate::tui::rewind::RewindPane;
use crate::tui::state::{
    AppState, CodeModal, ModelPickerModal, ProcsModal, RowCopyMeta, ShellModal, SlashMenu, WrapJoin,
    display_cols, viewport_cols,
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

pub(super) fn draw_procs_overlay(frame: &mut Frame, area: Rect, state: &mut AppState, m: &ProcsModal) {
    let procs = &state.subprocesses;
    let popup = centered_rect(80, 70, area);
    frame.render_widget(Clear, popup);

    let title = if procs.is_empty() {
        " No running subprocesses (/ps) ".to_string()
    } else {
        format!(" Running subprocesses ({}) ", procs.len())
    };
    let outer = RBlock::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Cyan))
        .title(title);
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);

    let detail_h = if m.log_open {
        (inner.height * 3 / 5).clamp(4, 24)
    } else {
        0
    };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(2),
            Constraint::Length(detail_h),
            Constraint::Length(1),
        ])
        .split(inner);

    let muted = Style::default().fg(Color::DarkGray);
    let mut lines: Vec<Line<'static>> = Vec::new();
    if procs.is_empty() {
        lines.push(Line::from(Span::styled(
            "  (nothing running under this zoe)",
            muted,
        )));
    }
    for (idx, p) in procs.iter().enumerate() {
        let is_sel = idx == m.selected;
        let cursor = if is_sel { "▸" } else { " " };
        let style = if is_sel {
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::White)
        };
        let mut spans = vec![Span::styled(
            format!(" {cursor} [{}]  {:>6}  {}", p.pid, p.elapsed, p.label),
            style,
        )];
        if p.log_path.is_some() {
            spans.push(Span::styled("  [log]", Style::default().fg(Color::Cyan)));
        }
        lines.push(Line::from(spans));
    }
    let list = chunks[0];
    let scroll = (m.selected + 1).saturating_sub(list.height as usize);
    frame.render_widget(Paragraph::new(lines).scroll((scroll as u16, 0)), list);

    if m.log_open && detail_h > 0 {
        let selected = procs.get(m.selected);
        let kind = if selected.is_some_and(|p| p.log_path.is_some()) {
            "live log"
        } else {
            "details"
        };
        let pane = RBlock::default()
            .borders(Borders::TOP)
            .border_style(muted)
            .title(format!(
                " {kind}{} ",
                selected.map(|p| format!(" · PID {}", p.pid)).unwrap_or_default()
            ));
        let pane_inner = pane.inner(chunks[1]);
        frame.render_widget(pane, chunks[1]);
        let mut body: Vec<Line<'static>> = Vec::new();
        if let Some(p) = selected {
            body.push(Line::from(Span::styled(
                format!("  PID {} · PPID {} · {}", p.pid, p.ppid, p.elapsed),
                muted,
            )));
            let wrap_w = (pane_inner.width as usize).saturating_sub(4).max(1);
            for row in wrap_text(&p.command, wrap_w) {
                body.push(Line::from(Span::styled(
                    format!("  {row}"),
                    Style::default().fg(Color::White).add_modifier(Modifier::BOLD),
                )));
            }
            if p.log_path.is_none() {
                body.push(Line::from(Span::styled(
                    "  (no live log — only ! commands and zoe delegate/review stream logs)",
                    muted,
                )));
            } else if m.log_lines.is_empty() {
                body.push(Line::from(Span::styled("  (log is empty so far)", muted)));
            } else {
                // Keep the command visible and show the newest log lines in the remaining rows.
                let room = (pane_inner.height as usize).saturating_sub(body.len()).max(1);
                let skip = m.log_lines.len().saturating_sub(room);
                body.extend(
                    m.log_lines[skip..]
                        .iter()
                        .map(|l| Line::from(Span::raw(format!("  {l}")))),
                );
            }
        }
        frame.render_widget(Paragraph::new(body), pane_inner);
    }

    let footer = Line::from(vec![
        Span::styled(" ↑/↓ ", Style::default().fg(Color::Cyan)),
        Span::raw("select  "),
        Span::styled("Enter ", Style::default().fg(Color::Green)),
        Span::raw(if m.log_open { "hide details  " } else { "details/log  " }),
        Span::styled("c ", Style::default().fg(Color::Cyan)),
        Span::raw("copy  "),
        Span::styled("k ", Style::default().fg(Color::Red)),
        Span::raw("kill (SIGTERM)  "),
        Span::styled("Esc/q ", Style::default().fg(Color::DarkGray)),
        Span::raw("close"),
    ]);
    frame.render_widget(Paragraph::new(footer), chunks[2]);

    state.procs_list_rect = Some((list.x, list.y, list.width, list.height, scroll));
    state.procs_popup_rect = Some((popup.x, popup.y, popup.width, popup.height));
    capture_rows_for_copy(frame, area, state, popup.y, popup.y + popup.height);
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
            let status_w = UnicodeWidthStr::width(status.as_str());
            let cmd_w = (header.width as usize).saturating_sub(status_w + 2);
            let first: String = expand_tabs(job.command.lines().next().unwrap_or(""));
            let mut cmd = format!("$ {first}");
            if UnicodeWidthStr::width(cmd.as_str()) > cmd_w || job.command.lines().count() > 1 {
                cmd = truncate_with_ellipsis(&cmd, cmd_w);
            }
            let gap = (header.width as usize)
                .saturating_sub(UnicodeWidthStr::width(cmd.as_str()) + status_w);
            header_line = Line::from(vec![
                Span::styled(
                    cmd,
                    Style::default().fg(Color::White).add_modifier(Modifier::BOLD),
                ),
                Span::raw(" ".repeat(gap)),
                Span::styled(status, Style::default().fg(color)),
            ]);

            if job.truncated_lines > 0 {
                let banner = format!("(… {} earlier lines trimmed)", job.truncated_lines);
                rows.push((banner, WrapJoin::Newline, muted));
            }
            for line in &job.lines {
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
            if rows.is_empty() {
                let text = if running { "(running…)" } else { "(no output)" };
                rows.push((text.into(), WrapJoin::Newline, muted));
            }
        }
    }

    m.sync_layout(rows.len(), body.height as usize);
    let below = m.max_scroll - m.scroll;
    let outer = if below > 0 {
        outer.title_bottom(Line::from(format!(" ↓ {below} more · End to follow ")).right_aligned())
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
        "Esc hide (keeps running) · k / Ctrl+C stop · c copy · ↑↓/wheel scroll · drag copy"
    } else {
        "Esc close · c copy · ↑↓/wheel scroll · drag copy"
    };
    frame.render_widget(Paragraph::new(Span::styled(hint, muted)), footer);

    // Drag-copy yields the output verbatim: no borders, no text beside the popup, no soft wraps.
    capture_rows_for_copy(frame, area, state, popup.y, popup.y + popup.height);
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

/// Unwrapped code block panned by `m.scroll_x` / `m.scroll_y`.
pub(super) fn draw_code_overlay(frame: &mut Frame, area: Rect, state: &mut AppState, m: &mut CodeModal) {
    let popup = centered_rect(94, 82, area);
    frame.render_widget(Clear, popup);
    state.code_popup_rect = Some(popup);

    let muted = Style::default().fg(Color::DarkGray);
    let outer = RBlock::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Cyan))
        .title(format!(" {} ", m.title));
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(1), Constraint::Length(1)])
        .split(inner);
    // One column on each side is reserved for the `◀` / `▶` indicators.
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Length(1), Constraint::Min(0), Constraint::Length(1)])
        .split(rows[0]);
    let (left, body, right) = (cols[0], cols[1], cols[2]);
    let footer = Rect { x: body.x, width: body.width, ..rows[1] };

    m.sync_layout(body.height as usize, body.width as usize);
    let end_x = m.scroll_x + m.page_x;
    let mut visible: Vec<String> = Vec::with_capacity(m.page_y);
    let (mut lefts, mut rights) = (Vec::new(), Vec::new());
    for line in m.lines.iter().skip(m.scroll_y).take(m.page_y) {
        let width = display_cols(line);
        visible.push(viewport_cols(line, m.scroll_x, m.page_x));
        lefts.push(Line::styled(if m.scroll_x > 0 && width > 0 { "◀" } else { "" }, muted));
        rights.push(Line::styled(if width > end_x { "▶" } else { "" }, muted));
    }
    frame.render_widget(Paragraph::new(lefts), left);
    frame.render_widget(Paragraph::new(rights), right);
    let code_style = Style::default().fg(Color::Gray);
    let lines: Vec<Line<'_>> =
        visible.iter().map(|l| Line::styled(l.as_str(), code_style)).collect();
    frame.render_widget(Paragraph::new(lines), body);
    let hint = format!(
        "line {}/{} · col {}  ←/→:pan  ↑/↓:scroll  c:copy  Esc:close",
        m.scroll_y + 1,
        m.lines.len(),
        m.scroll_x + 1,
    );
    frame.render_widget(Paragraph::new(Span::styled(hint, muted)), footer);

    // Drag-copy yields the visible code only: no borders, indicators or text beside the popup.
    capture_rows_for_copy(frame, area, state, popup.y, popup.y + popup.height);
    let gutter = (body.x - area.x) as usize;
    for y in popup.y..popup.y + popup.height {
        let row = (y - area.y) as usize;
        let (Some(text), Some(meta)) =
            (state.visible_row_texts.get_mut(row), state.visible_row_meta.get_mut(row))
        else {
            break;
        };
        match y.checked_sub(body.y).and_then(|i| visible.get(i as usize)) {
            Some(line) => {
                *text = format!("{}{line}", " ".repeat(gutter));
                meta.gutter_cols = gutter;
            }
            None => meta.skip_copy = true,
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
