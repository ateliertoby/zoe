use super::markdown;
use super::state::{
    AppState, Block, FocusMode, InputLayout, KeepwarmState, ModelPickerModal, Overlay, RowCopyMeta,
    WrapJoin, compute_input_layout,
};
use super::tool_view;
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block as RBlock, Borders, Clear, Paragraph, Wrap};

/// Visual line paired with click/copy metadata.
struct VisualLine<'a> {
    line: Line<'a>,
    clickable_block: Option<usize>,
    meta: RowCopyMeta,
}

pub fn draw(frame: &mut Frame, state: &mut AppState) {
    let area = frame.area();
    let input_inner_width = area.width.saturating_sub(2).max(1);
    state.last_input_width = input_inner_width;
    let input_layout = compute_input_layout(&state.input, state.cursor_byte, input_inner_width, 6);
    let input_lines = input_layout.visible_rows.len().clamp(1, 6) as u16;
    let input_height = input_lines + 2;

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),            // Header
            Constraint::Min(5),               // Conversation viewport
            Constraint::Length(1),            // Status / scroll hint line
            Constraint::Length(input_height), // Input box
        ])
        .split(area);

    let screen_h = area.height as usize;
    state.visible_row_texts.clear();
    state.visible_row_texts.resize(screen_h, String::new());
    state.visible_row_meta.clear();
    state.visible_row_meta.resize(screen_h, RowCopyMeta::default());
    state.visible_row_blocks.clear();
    state.visible_row_blocks.resize(screen_h, None);
    state.last_input_top_row = chunks[3].y as usize;

    draw_header(frame, chunks[0], state);
    draw_conversation(frame, chunks[1], state);
    draw_status_bar(frame, chunks[2], state);
    draw_input(frame, chunks[3], state, &input_layout);

    // Highlight active mouse drag selection across the full screen (header, output, status, prompt).
    if matches!(state.overlay, Overlay::None)
        && let Some(((r0, c0), (r1, c1))) = state.selection_bounds()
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

    match &state.overlay {
        Overlay::None => {}
        Overlay::Rewind(r) => draw_rewind_overlay(frame, area, r),
        Overlay::ModelPicker(m) => draw_model_picker_overlay(frame, area, m),
    }
}

fn draw_header(frame: &mut Frame, area: Rect, state: &mut AppState) {
    let shield = if state.sandbox_active {
        Span::styled("shield:on", Style::default().fg(Color::Green))
    } else {
        Span::styled("shield:off", Style::default().fg(Color::Yellow))
    };
    let model = match state.effort.as_deref() {
        Some(e) if !e.is_empty() => format!("{} ({e})", state.model),
        _ => state.model.clone(),
    };
    let mut spans = vec![
        Span::styled(
            " zoe ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
    ];
    if !state.profile.is_empty() && state.profile != state.model {
        spans.push(Span::styled(
            format!("  {}", state.profile),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(" · ", Style::default().fg(Color::DarkGray)));
        spans.push(Span::raw(model));
    } else {
        spans.push(Span::raw(format!("  {model}")));
    }
    if state.last_input_tokens > 0 {
        let ctx =
            super::state::format_ctx_usage(state.last_input_tokens, state.last_cached_tokens);
        spans.push(Span::styled(
            format!("  {ctx}"),
            Style::default().fg(Color::Cyan),
        ));
    } else if state.estimated_input_tokens > 0 {
        let ctx = super::state::format_ctx_estimate(state.estimated_input_tokens);
        spans.push(Span::styled(
            format!("  {ctx}"),
            Style::default().fg(Color::DarkGray),
        ));
    }
    if let Some(pill) = keepwarm_pill(state.keepwarm) {
        spans.push(Span::raw(" "));
        spans.push(pill);
    }
    spans.push(Span::raw("  "));
    spans.push(shield);
    if let Some(q) = state.quota_info.as_deref() {
        spans.push(Span::styled(
            format!("  {q}"),
            Style::default().fg(Color::DarkGray),
        ));
    }
    let line = Line::from(spans);
    if let Some(slot) = state.visible_row_texts.get_mut(area.y as usize) {
        *slot = line.spans.iter().map(|s| s.content.as_ref()).collect();
    }
    frame.render_widget(Paragraph::new(line), area);
}

/// Compact prompt-cache keepwarm indicator: green `warm`, yellow `cold`, nothing when off.
fn keepwarm_pill(state: KeepwarmState) -> Option<Span<'static>> {
    let (label, color) = match state {
        KeepwarmState::Off => return None,
        KeepwarmState::Warm => (" warm ", Color::Green),
        KeepwarmState::Cold => (" cold ", Color::Yellow),
    };
    Some(Span::styled(
        label,
        Style::default().fg(Color::Black).bg(color).add_modifier(Modifier::BOLD),
    ))
}

fn draw_conversation(frame: &mut Frame, area: Rect, state: &mut AppState) {
    let width = area.width.saturating_sub(2).max(10) as usize;
    let mut vlines: Vec<VisualLine> = Vec::new();
    let mut block_start_lines: Vec<usize> = Vec::with_capacity(state.blocks.len());

    if state.blocks.is_empty() {
        vlines.push(VisualLine {
            line: Line::from(Span::styled(
                format!("Workspace: {}", state.workdir),
                Style::default().fg(Color::DarkGray),
            )),
            clickable_block: None,
            meta: RowCopyMeta::default(),
        });
        vlines.push(VisualLine {
            line: Line::from(Span::styled(
                "Type a message below. Thinking & tool outputs stay folded until you click or toggle them.",
                Style::default().fg(Color::DarkGray),
            )),
            clickable_block: None,
            meta: RowCopyMeta::default(),
        });
    }

    for (idx, blk) in state.blocks.iter().enumerate() {
        block_start_lines.push(vlines.len());
        let is_selected = state.focus == FocusMode::Browse && state.selected_block == Some(idx);

        match blk {
            Block::User { text } => {
                if !vlines.is_empty() {
                    vlines.push(blank_line());
                }
                for (i, raw_line) in text.lines().enumerate() {
                    let prefix = if i == 0 { "❯ " } else { "  " };
                    for (w_idx, wrapped) in wrap_text(raw_line, width.saturating_sub(2))
                        .into_iter()
                        .enumerate()
                    {
                        let row_prefix = if w_idx == 0 { prefix } else { "  " };
                        vlines.push(VisualLine {
                            line: Line::from(vec![
                                Span::styled(
                                    row_prefix,
                                    Style::default()
                                        .fg(Color::Green)
                                        .add_modifier(Modifier::BOLD),
                                ),
                                Span::styled(
                                    wrapped,
                                    Style::default()
                                        .fg(Color::White)
                                        .add_modifier(Modifier::BOLD),
                                ),
                            ]),
                            clickable_block: None,
                            meta: RowCopyMeta {
                                gutter_cols: 2,
                                wrap_join: if w_idx == 0 {
                                    WrapJoin::Newline
                                } else {
                                    WrapJoin::Direct
                                },
                                copy_payload: None,
                            },
                        });
                    }
                }
            }
            Block::Thinking { text, expanded } => {
                let arrow = if *expanded { "▾" } else { "▸" };
                let chars = text.chars().count();
                let hdr_style = if is_selected {
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Yellow)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                        .fg(Color::DarkGray)
                        .add_modifier(Modifier::ITALIC)
                };
                vlines.push(VisualLine {
                    line: Line::from(Span::styled(
                        format!("{arrow} Thinking ({chars} chars)"),
                        hdr_style,
                    )),
                    clickable_block: Some(idx),
                    meta: RowCopyMeta::default(),
                });
                if *expanded {
                    for raw_line in text.lines() {
                        for (w_idx, wrapped) in wrap_text(raw_line, width.saturating_sub(4))
                            .into_iter()
                            .enumerate()
                        {
                            vlines.push(VisualLine {
                                line: Line::from(vec![
                                    Span::styled("  │ ", Style::default().fg(Color::DarkGray)),
                                    Span::styled(wrapped, Style::default().fg(Color::Gray)),
                                ]),
                                clickable_block: Some(idx),
                                meta: RowCopyMeta {
                                    gutter_cols: 4,
                                    wrap_join: if w_idx == 0 {
                                        WrapJoin::Newline
                                    } else {
                                        WrapJoin::Direct
                                    },
                                    copy_payload: None,
                                },
                            });
                        }
                    }
                }
            }
            Block::Tool {
                name,
                summary,
                input,
                output,
                done,
                is_error,
                snapshot_step,
                diff_summary,
                expanded,
                ..
            } => {
                let arrow = if *expanded { "▾" } else { "▸" };
                let status_span = if !*done {
                    Span::styled(" [running...]", Style::default().fg(Color::Yellow))
                } else if *is_error {
                    Span::styled(" [err]", Style::default().fg(Color::Red))
                } else {
                    Span::styled(" [ok]", Style::default().fg(Color::Green))
                };
                let snap_span = match (snapshot_step, diff_summary) {
                    (Some(s), Some(d)) => Span::styled(
                        format!(" snap #{s} ({d})"),
                        Style::default().fg(Color::DarkGray),
                    ),
                    (Some(s), None) => {
                        Span::styled(format!(" snap #{s}"), Style::default().fg(Color::DarkGray))
                    }
                    _ => Span::raw(""),
                };
                let name_style = if is_selected {
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Cyan)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD)
                };

                vlines.push(VisualLine {
                    line: Line::from(vec![
                        Span::styled(format!("{arrow} {name}"), name_style),
                        Span::raw(format!(" {summary}")),
                        status_span,
                        snap_span,
                    ]),
                    clickable_block: Some(idx),
                    meta: RowCopyMeta::default(),
                });

                if *expanded {
                    for tl in tool_view::render_tool_input(name, input, width) {
                        vlines.push(VisualLine {
                            line: tl.line,
                            clickable_block: Some(idx),
                            meta: tl.meta,
                        });
                    }
                    if !output.is_empty() {
                        for tl in tool_view::render_tool_output(output, *is_error, width) {
                            vlines.push(VisualLine {
                                line: tl.line,
                                clickable_block: Some(idx),
                                meta: tl.meta,
                            });
                        }
                    }
                }
            }
            Block::Assistant { text } => {
                for ml in markdown::render_markdown_with_meta(text, width) {
                    vlines.push(VisualLine {
                        line: ml.line,
                        clickable_block: None,
                        meta: ml.meta,
                    });
                }
            }
            Block::Divider {
                label,
                summary,
                expanded,
            } => {
                if !vlines.is_empty() {
                    vlines.push(blank_line());
                }
                let title = match summary {
                    Some(_) => format!(" {} {label} ", if *expanded { "▾" } else { "▸" }),
                    None => format!(" {label} "),
                };
                let text = format!("───{title}───");
                let style = if is_selected {
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Magenta)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(Color::Magenta)
                };
                vlines.push(VisualLine {
                    line: Line::from(Span::styled(text, style)),
                    clickable_block: summary.as_ref().map(|_| idx),
                    meta: RowCopyMeta::default(),
                });
                if let (Some(sum), true) = (summary, *expanded) {
                    for raw_line in sum.lines() {
                        for (w_idx, wrapped) in wrap_text(raw_line, width.saturating_sub(4))
                            .into_iter()
                            .enumerate()
                        {
                            vlines.push(VisualLine {
                                line: Line::from(vec![
                                    Span::styled("  │ ", Style::default().fg(Color::Magenta)),
                                    Span::styled(wrapped, Style::default().fg(Color::Gray)),
                                ]),
                                clickable_block: Some(idx),
                                meta: RowCopyMeta {
                                    gutter_cols: 4,
                                    wrap_join: if w_idx == 0 {
                                        WrapJoin::Newline
                                    } else {
                                        WrapJoin::Direct
                                    },
                                    copy_payload: None,
                                },
                            });
                        }
                    }
                }
            }
            Block::Notice { text, is_error } => {
                let color = if *is_error { Color::Red } else { Color::Yellow };
                for raw_line in text.split('\n') {
                    for (w_idx, wrapped) in wrap_text(raw_line, width).into_iter().enumerate() {
                        vlines.push(VisualLine {
                            line: Line::from(Span::styled(wrapped, Style::default().fg(color))),
                            clickable_block: None,
                            meta: RowCopyMeta {
                                gutter_cols: 0,
                                wrap_join: if w_idx == 0 {
                                    WrapJoin::Newline
                                } else {
                                    WrapJoin::Direct
                                },
                                copy_payload: None,
                            },
                        });
                    }
                }
            }
        }
    }

    let viewport_height = area.height as usize;
    let total_lines = vlines.len();
    let scroll_top = state.resolve_scroll(total_lines, viewport_height, &block_start_lines);

    let end = (scroll_top + viewport_height).min(total_lines);
    let mut visible_lines: Vec<Line> = Vec::with_capacity(viewport_height);

    for (idx, vl) in vlines
        .into_iter()
        .skip(scroll_top)
        .take(end - scroll_top)
        .enumerate()
    {
        let screen_y = area.y as usize + idx;
        let plain: String = vl.line.spans.iter().map(|s| s.content.as_ref()).collect();
        if let Some(slot) = state.visible_row_texts.get_mut(screen_y) {
            *slot = plain;
        }
        if let Some(slot) = state.visible_row_blocks.get_mut(screen_y) {
            *slot = vl.clickable_block;
        }
        if let Some(slot) = state.visible_row_meta.get_mut(screen_y) {
            *slot = vl.meta;
        }
        visible_lines.push(vl.line);
    }

    let para = Paragraph::new(visible_lines).block(RBlock::default().borders(Borders::NONE));
    frame.render_widget(para, area);
}

fn draw_status_bar(frame: &mut Frame, area: Rect, state: &mut AppState) {
    let below = state.lines_below_viewport();
    let mut spans: Vec<Span> = Vec::new();

    if state.streaming {
        spans.push(Span::styled(
            " ● streaming ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::raw(" "));
        let (hint, color) = if state.cancelling {
            ("cancelling…  ", Color::Red)
        } else {
            ("Esc cancel  ", Color::Yellow)
        };
        spans.push(Span::styled(hint, Style::default().fg(color).add_modifier(Modifier::BOLD)));
    } else if state.focus == FocusMode::Browse {
        spans.push(Span::styled(
            " BROWSE ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::raw(" "));
    }

    if state.new_build_available {
        spans.push(Span::styled(
            " ↑ new build · /reload ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Magenta)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::raw(" "));
    }

    if let Some(notice) = state.active_status_notice() {
        spans.push(Span::styled(
            format!(" {notice} "),
            Style::default()
                .fg(Color::Black)
                .bg(Color::Green)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::raw(" "));
    }

    if below > 0 {
        spans.push(Span::styled(
            format!("↓ {below} more lines [End/PgDn]  "),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ));
    }

    let hints = match state.focus {
        FocusMode::Input => {
            "Enter:send  Shift+Enter/Ctrl+J:newline  Drag:copy  Ctrl+O:toggle  Esc:browse  Ctrl+R:rewind  Ctrl+C:quit"
        }
        FocusMode::Browse => {
            "↑/↓:select block  Enter/Space:toggle  PgUp/PgDn:scroll  End:bottom  Esc/i:input"
        }
    };
    spans.push(Span::styled(hints, Style::default().fg(Color::DarkGray)));
    let line = Line::from(spans);
    if let Some(slot) = state.visible_row_texts.get_mut(area.y as usize) {
        *slot = line.spans.iter().map(|s| s.content.as_ref()).collect();
    }
    frame.render_widget(Paragraph::new(line), area);
}

fn draw_input(frame: &mut Frame, area: Rect, state: &mut AppState, layout: &InputLayout) {
    let border_style = match state.focus {
        FocusMode::Input => Style::default().fg(Color::Cyan),
        FocusMode::Browse => Style::default().fg(Color::DarkGray),
    };
    let title = if state.streaming {
        " Prompt (waiting for turn...) "
    } else {
        " Prompt (/model · /review · /compact · /clear · /brief · /rewind) "
    };
    let mut block = RBlock::default()
        .borders(Borders::ALL)
        .border_style(border_style)
        .title(title);
    if !state.input.is_empty() {
        block = block.title(
            Line::from(Span::styled(" [copy] ", Style::default().fg(Color::DarkGray)))
                .right_aligned(),
        );
        if let Some(meta) = state.visible_row_meta.get_mut(area.y as usize) {
            meta.copy_payload = Some(state.input.clone());
        }
    }

    for (idx, row) in layout.visible_rows.iter().enumerate() {
        let screen_y = area.y as usize + 1 + idx;
        if let Some(slot) = state.visible_row_texts.get_mut(screen_y) {
            // Leading space aligns text with col 1 (after left border `│`) and omits right border.
            *slot = format!(" {}", row.text);
        }
        if let Some(meta) = state.visible_row_meta.get_mut(screen_y) {
            let is_logical_start = row.start == 0
                || state.input.as_bytes().get(row.start - 1) == Some(&b'\n');
            *meta = RowCopyMeta {
                gutter_cols: 1,
                wrap_join: if is_logical_start {
                    WrapJoin::Newline
                } else {
                    WrapJoin::Direct
                },
                copy_payload: None,
            };
        }
    }

    let lines: Vec<Line> = layout
        .visible_rows
        .iter()
        .map(|r| Line::from(r.text.as_str()))
        .collect();
    let para = Paragraph::new(lines).block(block);
    frame.render_widget(para, area);

    if state.focus == FocusMode::Input && matches!(state.overlay, Overlay::None) {
        let cx = (area.x + 1 + layout.cursor_col).min(area.x + area.width.saturating_sub(2));
        let cy = (area.y + 1 + layout.cursor_row_in_view).min(area.y + area.height.saturating_sub(2));
        frame.set_cursor_position((cx, cy));
    }
}

fn draw_rewind_overlay(frame: &mut Frame, area: Rect, r: &super::state::RewindModal) {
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
        .map(|l| {
            let style = if l.starts_with('+') && !l.starts_with("+++") {
                Style::default().fg(Color::Green)
            } else if l.starts_with('-') && !l.starts_with("---") {
                Style::default().fg(Color::Red)
            } else if l.starts_with("===") || l.starts_with("@@") {
                Style::default().fg(Color::Cyan)
            } else {
                Style::default()
            };
            Line::from(Span::styled(l.as_str(), style))
        })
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

fn draw_model_picker_overlay(frame: &mut Frame, area: Rect, m: &ModelPickerModal) {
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
            m.selected_effort(),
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

fn blank_line<'a>() -> VisualLine<'a> {
    VisualLine {
        line: Line::from(""),
        clickable_block: None,
        meta: RowCopyMeta::default(),
    }
}

fn wrap_text(s: &str, max_width: usize) -> Vec<String> {
    if max_width == 0 {
        return s.split('\n').map(str::to_string).collect();
    }
    let mut out = Vec::new();
    for raw in s.split('\n') {
        if raw.is_empty() {
            out.push(String::new());
            continue;
        }
        let mut cur = String::new();
        let mut cur_w = 0usize;
        for ch in raw.chars() {
            // Rough CJK/wide character width estimate (2 cols for non-ASCII wide ranges, 1 otherwise).
            let w = char_display_width(ch);
            if cur_w + w > max_width && !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
                cur_w = 0;
            }
            cur.push(ch);
            cur_w += w;
        }
        if !cur.is_empty() {
            out.push(cur);
        }
    }
    out
}

fn char_display_width(ch: char) -> usize {
    let cp = ch as u32;
    if (0x1100..=0x115F).contains(&cp)
        || (0x2E80..=0xA4CF).contains(&cp)
        || (0xAC00..=0xD7A3).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0xFE10..=0xFE6F).contains(&cp)
        || (0xFF00..=0xFF60).contains(&cp)
        || (0x20000..=0x2FFFD).contains(&cp)
    {
        2
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn full_screen_copy_covers_header_status_and_wrapped_prompt() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut st = AppState::new("test-model".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.input = "abcdefghij1234567890\nsecond".into();
        st.cursor_byte = st.input.len();
        st.focus = FocusMode::Browse;

        // Narrow width (14 cols -> inner prompt width 12) forces soft-wrap on line 1.
        let backend = TestBackend::new(14, 14);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| draw(f, &mut st)).unwrap();

        assert_eq!(st.visible_row_texts.len(), 14);

        // 1. Header (row 0) is drag-copyable.
        st.selection_anchor = Some((0, 1));
        st.selection_head = Some((0, 3));
        assert_eq!(st.extract_selected_text().as_deref(), Some("zoe"));

        // 2. Status bar (row right above prompt box) is drag-copyable.
        let status_row = st.last_input_top_row - 1;
        st.selection_anchor = Some((status_row, 1));
        st.selection_head = Some((status_row, 6));
        assert_eq!(st.extract_selected_text().as_deref(), Some("BROWSE"));

        // 3. Prompt top border has one-click copy_payload for the full prompt.
        assert_eq!(
            st.visible_row_meta[st.last_input_top_row].copy_payload.as_deref(),
            Some("abcdefghij1234567890\nsecond")
        );

        // 4. Dragging across soft-wrapped prompt rows strips left border and rejoins cleanly.
        let p0 = st.last_input_top_row + 1;
        let p2 = st.last_input_top_row + 3;
        st.selection_anchor = Some((p0, 0));
        st.selection_head = Some((p2, 13));
        assert_eq!(
            st.extract_selected_text().as_deref(),
            Some("abcdefghij1234567890\nsecond")
        );

        // 5. Clicking inside prompt box focuses Input and moves cursor.
        assert!(st.click_input_at(p0, 4));
        assert_eq!(st.focus, FocusMode::Input);
        assert_eq!(st.cursor_byte, 3);
    }
}
