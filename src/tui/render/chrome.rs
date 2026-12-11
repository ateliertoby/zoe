//! Top/bottom chrome: header and status bars, the prompt box and the inline rewind bar.

use super::{INDENT, LEFT, format_local_hhmm, margin_span, spinner_frame, truncate_with_ellipsis};
use crate::tui::rewind::RewindIntent;
use crate::tui::state::{AppState, FocusMode, InputLayout, KeepwarmState, Overlay, RowCopyMeta, WrapJoin};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use unicode_width::UnicodeWidthStr;

/// One atomic segment placed into a header/status bar.
struct BarItem {
    spans: Vec<Span<'static>>,
    /// Separator inserted before this item when it is not first on its row.
    sep: &'static str,
    /// When true, drop the item instead of overflowing past `max_rows` (hints, secondary badges).
    optional: bool,
    /// Record this item's `(row_idx, start_col, end_col)` for mouse click hit-testing.
    is_procs_pill: bool,
}

impl BarItem {
    fn new(spans: Vec<Span<'static>>, sep: &'static str) -> Self {
        Self {
            spans,
            sep,
            optional: false,
            is_procs_pill: false,
        }
    }

    fn width(&self) -> usize {
        self.spans.iter().map(|s| s.content.width()).sum()
    }
}

/// Greedily pack atomic bar items into `1..=max_rows` visual lines without splitting an item
/// mid-token. Optional items (such as keyboard hints) are omitted once the last row is full.
fn pack_bar_rows(
    items: Vec<BarItem>,
    max_width: usize,
    max_rows: usize,
) -> (Vec<Line<'static>>, Option<(usize, u16, u16)>) {
    let max_rows = max_rows.max(1);
    let mut rows: Vec<(Vec<Span<'static>>, usize)> = vec![(Vec::new(), 0)];
    let mut procs_pill = None;

    for item in items {
        let item_w = item.width();
        let sep_w = item.sep.width();
        let cur_w = rows.last().map_or(0, |(_, w)| *w);

        let place_on_current = cur_w == 0 || cur_w + sep_w + item_w <= max_width;
        if !place_on_current {
            if rows.len() < max_rows {
                rows.push((Vec::new(), 0));
            } else if item.optional {
                continue;
            }
        }

        let row_idx = rows.len() - 1;
        let (row_spans, row_w) = rows.last_mut().expect("at least one row");
        if *row_w > 0 && !item.sep.is_empty() {
            row_spans.push(Span::raw(item.sep));
            *row_w += sep_w;
        }
        let start = *row_w;
        row_spans.extend(item.spans);
        *row_w += item_w;
        if item.is_procs_pill && item_w > 0 {
            // Clamp to the visible columns when the pill itself is clipped.
            let end = (*row_w).min(max_width);
            procs_pill = (start < end).then(|| (row_idx, start as u16, (end - 1) as u16));
        }
    }

    let lines = rows.into_iter().map(|(spans, _)| Line::from(spans)).collect();
    (lines, procs_pill)
}

pub(super) fn draw_bar(frame: &mut Frame, area: Rect, state: &mut AppState, rows: Vec<Line<'static>>) {
    for (idx, line) in rows.iter().take(area.height as usize).enumerate() {
        if let Some(slot) = state.visible_row_texts.get_mut(area.y as usize + idx) {
            *slot = line.spans.iter().map(|s| s.content.as_ref()).collect();
        }
    }
    frame.render_widget(Paragraph::new(rows), area);
}

pub(super) fn build_header_rows(state: &AppState, max_width: usize, max_rows: usize) -> Vec<Line<'static>> {
    let shield = if state.sandbox_active {
        Span::styled("shield:on", Style::default().fg(Color::Green))
    } else {
        Span::styled("shield:off", Style::default().fg(Color::Yellow))
    };
    let model = match state.effort.as_deref() {
        Some(e) if !e.is_empty() => format!("{} ({e})", state.model),
        _ => state.model.clone(),
    };
    let mut brand = vec![Span::styled(
        " zoe ",
        Style::default()
            .fg(Color::Black)
            .bg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    )];
    if !state.profile.is_empty() && state.profile != state.model {
        brand.push(Span::styled(
            format!("  {}", state.profile),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ));
        brand.push(Span::styled(" · ", Style::default().fg(Color::DarkGray)));
        brand.push(Span::raw(model));
    } else {
        brand.push(Span::raw(format!("  {model}")));
    }
    if state.hibernated {
        brand.push(Span::styled(" · ☾ idle", Style::default().fg(Color::DarkGray)));
    }
    if let Some(meta) = &state.observing_headless {
        let mut badge = format!(" · ◉ observing {}:{}", meta.source, meta.kind);
        if let Some(r) = meta.r#ref.as_deref() {
            badge.push_str(&format!(" · {r}"));
        }
        brand.push(Span::styled(
            badge,
            Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
        ));
    }

    let mut items = vec![BarItem::new(brand, "")];
    if state.last_input_tokens > 0 {
        let ctx =
            crate::tui::state::format_ctx_usage(state.last_input_tokens, state.last_cached_tokens);
        items.push(BarItem::new(
            vec![Span::styled(ctx, Style::default().fg(Color::Cyan))],
            "  ",
        ));
    } else if state.estimated_input_tokens > 0 {
        let ctx = crate::tui::state::format_ctx_estimate(state.estimated_input_tokens);
        items.push(BarItem::new(
            vec![Span::styled(ctx, Style::default().fg(Color::DarkGray))],
            "  ",
        ));
    }
    if let Some(pill) = keepwarm_pill(state.keepwarm) {
        items.push(BarItem::new(vec![pill], " "));
    }
    items.push(BarItem::new(vec![shield], "  "));
    if let Some(q) = state.quota_info.as_deref() {
        items.push(BarItem::new(
            vec![Span::styled(q.to_string(), Style::default().fg(Color::DarkGray))],
            "  ",
        ));
    }

    pack_bar_rows(items, max_width, max_rows).0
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

/// Build the locked 1-row bottom footer using a fixed left/right anchor layout:
/// - **Left (col 0, never shifts horizontally)**: mode / transient notice (`✓`/`✗`) / quiet hints.
/// - **Right (flush-right, low-contrast text, no solid background flash)**: dynamic background
///   state (`⎇ N ahead`, `↑ /reload`, clickable `⚙` subprocess indicator).
pub(super) fn build_status_rows(
    state: &AppState,
    max_width: usize,
    _max_rows: usize,
) -> (Vec<Line<'static>>, Option<(usize, u16, u16)>) {
    if max_width == 0 {
        return (vec![Line::from("")], None);
    }

    let browse_badge = state.focus == FocusMode::Browse;
    let notice = state.active_status_notice().map(|n| {
        let is_err = n.contains("failed") || n.contains("error");
        let (prefix, color) = if is_err { ("✗", Color::Red) } else { ("✓", Color::Green) };
        (format!("{prefix} {n}"), color)
    });

    // Reserve minimum left space when a notice or BROWSE mode is active so dynamic right badges
    // compact gracefully instead of crowding out feedback.
    let min_left = if notice.is_some() {
        24usize.min(max_width / 2)
    } else if browse_badge {
        "BROWSE".width()
    } else {
        0
    };
    let right_budget = max_width.saturating_sub(if min_left > 0 { min_left + 2 } else { 0 });

    // --- 1. Build right-aligned dynamic status group (low-contrast text, no solid fill) ---
    let mut right_items: Vec<(String, Style, bool)> = Vec::new();
    let mut right_w = 0usize;
    let push_right = |items: &mut Vec<(String, Style, bool)>,
                      total_w: &mut usize,
                      text: String,
                      style: Style,
                      is_procs: bool,
                      budget: usize|
     -> bool {
        let sep = if items.is_empty() { 0 } else { 2 };
        let w = text.width();
        if *total_w + sep + w <= budget {
            *total_w += sep + w;
            items.push((text, style, is_procs));
            true
        } else {
            false
        }
    };

    // Procs indicator (highest priority on the right; always clickable when present).
    if !state.subprocesses.is_empty() {
        let procs_style = Style::default().fg(Color::Cyan);
        let pill = procs_pill_text(&state.subprocesses, right_budget.min(44))
            .filter(|p| p.width() <= right_budget)
            .unwrap_or_else(|| format!("⚙ {}", state.subprocesses.len()));
        if pill.width() <= max_width {
            right_w = pill.width();
            right_items.push((pill, procs_style, true));
        }
    }

    // Queued machine-sent events (stays visible while typing or mid-turn).
    if state.inbox_pending > 0 {
        let style = Style::default().fg(Color::Cyan);
        let label = format!("✉ {} queued", state.inbox_pending);
        if !push_right(&mut right_items, &mut right_w, label, style, false, right_budget) {
            let short = format!("✉ {}", state.inbox_pending);
            let _ = push_right(&mut right_items, &mut right_w, short, style, false, right_budget);
        }
    }

    // Pending `zoe wake`: a fixed wall-clock time, so it never needs a redraw timer.
    if let Some(w) = &state.pending_wake {
        let style = Style::default().fg(Color::Cyan);
        let (label, style) = if w.due {
            ("⏰ wake queued".to_string(), style)
        } else {
            let at = format_local_hhmm(w.fire_at_unix).unwrap_or_else(|| "wake".into());
            (format!("⏰ {at}"), style.add_modifier(Modifier::DIM))
        };
        if !push_right(&mut right_items, &mut right_w, label, style, false, right_budget) {
            let _ = push_right(&mut right_items, &mut right_w, "⏰".into(), style, false, right_budget);
        }
    }

    // New build indicator (secondary).
    if state.new_build_available {
        let style = Style::default().fg(Color::Magenta);
        if !push_right(
            &mut right_items,
            &mut right_w,
            "↑ /reload".into(),
            style,
            false,
            right_budget,
        ) {
            let _ = push_right(&mut right_items, &mut right_w, "↑".into(), style, false, right_budget);
        }
    }

    // Turns-ahead indicator (tertiary).
    if state.ahead_turns > 0 && state.rewind.is_none() {
        let label = format!("⎇ {} ahead", state.ahead_turns);
        let style = Style::default().fg(Color::Cyan).add_modifier(Modifier::DIM);
        let _ = push_right(&mut right_items, &mut right_w, label, style, false, right_budget);
    }

    // Display order on the right: [ahead]  [↑ /reload]  [⚙ procs] (procs anchored rightmost).
    right_items.reverse();

    // --- 2. Build left-anchored static/feedback group (always starts at col 0) ---
    let left_budget = max_width.saturating_sub(if right_w > 0 { right_w + 2 } else { 0 });
    let mut left_spans: Vec<Span<'static>> = Vec::new();
    let mut left_w = 0usize;

    if browse_badge && left_budget > 0 {
        let label = if "BROWSE".width() <= left_budget {
            "BROWSE".to_string()
        } else {
            truncate_with_ellipsis("BROWSE", left_budget)
        };
        left_w += label.width();
        left_spans.push(Span::styled(
            label,
            Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
        ));
    }

    // Operator-queued follow-ups: always shown so the operator knows what will be sent next.
    if let Some(label) = queued_prompt_label(&state.queued_prompts) {
        let sep = if left_w > 0 { 2 } else { 0 };
        let room = left_budget.saturating_sub(left_w + sep);
        if room > 0 {
            if sep > 0 {
                left_spans.push(Span::raw("  "));
                left_w += sep;
            }
            let text = if label.width() > room { truncate_with_ellipsis(&label, room) } else { label };
            left_w += text.width();
            left_spans.push(Span::styled(
                text,
                Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
            ));
        }
    }

    if let Some((msg, color)) = notice {
        let sep = if left_w > 0 { 2 } else { 0 };
        let room = left_budget.saturating_sub(left_w + sep);
        if room > 0 {
            if sep > 0 {
                left_spans.push(Span::raw("  "));
                left_w += sep;
            }
            let text = if msg.width() > room { truncate_with_ellipsis(&msg, room) } else { msg };
            left_w += text.width();
            left_spans.push(Span::styled(text, Style::default().fg(color)));
        }
    } else if state.rewind.is_none() {
        let hint_style = Style::default().fg(Color::DarkGray);
        let hints: &[&str] = match state.focus {
            FocusMode::Input if state.observing_headless.is_some() => {
                &["Esc stop headless", "type + Enter to queue", "Ctrl+C exit"]
            }
            FocusMode::Input => &["Shift+Tab:browse", "Ctrl+R:rewind", "Ctrl+O:toggle", "/help"],
            FocusMode::Browse if state.selected_code.is_some() => {
                &["↑/↓:select", "←/→:pan", "w:wrap", "c:copy", "Esc:input"]
            }
            FocusMode::Browse => &["↑/↓:select", "Enter:toggle", "End:bottom", "Esc:input"],
        };
        for &h in hints {
            let sep = if left_w > 0 { 2 } else { 0 };
            let w = h.width();
            if left_w + sep + w > left_budget {
                break;
            }
            if sep > 0 {
                left_spans.push(Span::raw("  "));
                left_w += sep;
            }
            left_spans.push(Span::styled(h, hint_style));
            left_w += w;
        }
    }

    // --- 3. Combine left + padding + right and record exact clickable procs span ---
    let mut spans = left_spans;
    let mut col = left_w;
    let mut procs_pill = None;
    if !right_items.is_empty() {
        let right_start = max_width.saturating_sub(right_w);
        if right_start > col {
            spans.push(Span::raw(" ".repeat(right_start - col)));
            col = right_start;
        }
        for (i, (text, style, is_procs)) in right_items.into_iter().enumerate() {
            if i > 0 {
                spans.push(Span::raw("  "));
                col += 2;
            }
            let w = text.width();
            if is_procs && w > 0 {
                let end = (col + w).min(max_width);
                if col < end {
                    procs_pill = Some((0, col as u16, (end - 1) as u16));
                }
            }
            spans.push(Span::styled(text, style));
            col += w;
        }
    }

    (vec![Line::from(spans)], procs_pill)
}

/// `↳ queued: <preview>` / `↳ N queued: <preview>` for the next queued prompt, single-line.
fn queued_prompt_label(queue: &std::collections::VecDeque<String>) -> Option<String> {
    let next = queue.front()?;
    let flat = next.split_whitespace().collect::<Vec<_>>().join(" ");
    let preview = |max: usize| if flat.width() > max { truncate_with_ellipsis(&flat, max) } else { flat.clone() };
    Some(if queue.len() == 1 {
        format!("↳ queued: {}", preview(36))
    } else {
        format!("↳ {} queued: {}", queue.len(), preview(32))
    })
}

/// Compact low-contrast text for running subprocesses (`None` when there are none).
fn procs_pill_text(procs: &[crate::procs::SubprocessInfo], max_width: usize) -> Option<String> {
    const PILL_LABEL_CHARS: usize = 32;
    let first = procs.first()?;
    let overhead = if procs.len() == 1 {
        "⚙  · ".width() + first.elapsed.width()
    } else {
        format!("⚙ {} procs ( · {}) · /ps", procs.len(), first.elapsed).width()
    };
    if max_width < overhead + 4 {
        return Some(format!("⚙ {}", procs.len()));
    }
    let cap = max_width.saturating_sub(overhead).clamp(6, PILL_LABEL_CHARS);
    let label = if first.label.chars().count() > cap {
        let cut: String = first.label.chars().take(cap.saturating_sub(1)).collect();
        format!("{}…", cut.trim_end())
    } else {
        first.label.clone()
    };
    Some(if procs.len() == 1 {
        format!("⚙ {label} · {}", first.elapsed)
    } else {
        format!("⚙ {} procs ({label} · {}) · /ps", procs.len(), first.elapsed)
    })
}

pub(super) fn draw_input(frame: &mut Frame, area: Rect, state: &mut AppState, layout: &InputLayout) {
    let focused = state.focus == FocusMode::Input;
    let rule_color = if focused { Color::Cyan } else { Color::DarkGray };
    let full_w = area.width as usize;

    let hidden_above = layout.scroll_row;
    let hidden_below = layout
        .all_rows
        .len()
        .saturating_sub(layout.scroll_row + layout.visible_rows.len());

    // Top rule (borderless input area) with a single right-aligned slot, so it never shifts
    // layout. By priority: `[copy]` + overflow indicator (`↑2 ↓3 · 6/11`) when the prompt is
    // non-empty, streaming status, lines hidden below the conversation viewport.
    let copy_label = " [copy] ";
    let copy_w = copy_label.width();
    let rule_style = Style::default().fg(rule_color);
    let mut right_spans: Vec<Span> = Vec::new();
    let mut right_w = 0usize;
    let below = state.lines_below_viewport();

    if !state.input.is_empty() && full_w > copy_w + 2 {
        let mut indicator: Option<(String, String)> = None;
        if hidden_above > 0 || hidden_below > 0 {
            let mut arrows: Vec<String> = Vec::new();
            if hidden_above > 0 {
                arrows.push(format!("↑{hidden_above}"));
            }
            if hidden_below > 0 {
                arrows.push(format!("↓{hidden_below}"));
            }
            let arrows = format!(" {}", arrows.join(" "));
            let pos = format!(" · {}/{}", layout.abs_cursor_row + 1, layout.all_rows.len());
            if full_w >= arrows.width() + pos.width() + copy_w + 2 {
                indicator = Some((arrows, pos));
            }
        }
        if let Some((arrows, pos)) = indicator {
            right_w += arrows.width() + pos.width();
            right_spans.push(Span::styled(arrows, Style::default().fg(Color::Yellow)));
            right_spans.push(Span::styled(pos, Style::default().fg(Color::DarkGray)));
        }
        right_w += copy_w;
        right_spans.push(Span::styled(copy_label, Style::default().fg(Color::DarkGray)));
    } else if state.streaming {
        let frame = spinner_frame(state);
        let (full_badge, short_badge) = if state.cancelling {
            (
                vec![
                    Span::styled(
                        format!(" {frame} cancelling… "),
                        Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled("──", rule_style),
                ],
                vec![
                    Span::styled(
                        format!(" {frame} cancelling… "),
                        Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                    ),
                ],
            )
        } else {
            (
                vec![
                    Span::styled(format!(" {frame} streaming"), Style::default().fg(Color::Cyan)),
                    // In Browse mode Esc returns to the input instead.
                    Span::styled(
                        if focused { " · Esc cancel " } else { " · Ctrl+C cancel " },
                        Style::default().fg(Color::DarkGray),
                    ),
                    Span::styled("──", rule_style),
                ],
                vec![
                    Span::styled(format!(" {frame} streaming "), Style::default().fg(Color::Cyan)),
                ],
            )
        };
        let full_bw: usize = full_badge.iter().map(|s| s.content.width()).sum();
        let short_bw: usize = short_badge.iter().map(|s| s.content.width()).sum();
        if full_w >= full_bw + 2 {
            right_w = full_bw;
            right_spans = full_badge;
        } else if full_w >= short_bw + 2 {
            right_w = short_bw;
            right_spans = short_badge;
        }
    } else if below > 0 {
        let yellow = Style::default().fg(Color::Yellow);
        let s = if below == 1 { "" } else { "s" };
        // Clickable jump-to-bottom badge; Browse mode also advertises the `G` key.
        let hint = if focused { "click" } else { "G" };
        let full = format!(" ↓ {below} more line{s} · {hint} ");
        let short = format!(" ↓ {below} ");
        let mut badge_w = 0usize;
        if full_w >= full.width() + 4 {
            right_w = full.width() + 2;
            badge_w = full.width();
            right_spans = vec![Span::styled(full, yellow), Span::styled("──", rule_style)];
        } else if full_w >= short.width() + 2 {
            right_w = short.width();
            badge_w = short.width();
            right_spans = vec![Span::styled(short, yellow)];
        }
        if badge_w > 0 {
            let c0 = area.x as usize + full_w - right_w;
            state.jump_bottom_span =
                Some((area.y as usize, c0 as u16, (c0 + badge_w.saturating_sub(1)) as u16));
        }
    }

    let mut left_spans: Vec<Span> = Vec::new();
    let mut left_w = 0usize;
    // When drafting a prompt while streaming, keep a compact spinner on the left of the rule
    // so `[copy]` on the right never hides active streaming/cancelling status.
    if state.streaming && !state.input.is_empty() {
        let frame = spinner_frame(state);
        let badge = if state.cancelling {
            Span::styled(
                format!(" {frame} cancelling… "),
                Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
            )
        } else {
            Span::styled(format!(" {frame} streaming "), Style::default().fg(Color::Cyan))
        };
        let bw = 2 + badge.content.width();
        if full_w >= bw + right_w + 2 {
            left_w = bw;
            left_spans = vec![Span::styled("──", rule_style), badge];
        }
    }

    let mut rule_spans: Vec<Span> = left_spans;
    rule_spans.push(Span::styled(
        "─".repeat(full_w.saturating_sub(left_w + right_w)),
        rule_style,
    ));
    rule_spans.extend(right_spans);
    // Plain rule text lets a single-row drag copy badge text (multi-row drags still skip it).
    if let Some(slot) = state.visible_row_texts.get_mut(area.y as usize) {
        *slot = rule_spans.iter().map(|s| s.content.as_ref()).collect();
    }
    if let Some(meta) = state.visible_row_meta.get_mut(area.y as usize) {
        meta.skip_copy = true;
        if !state.input.is_empty() {
            meta.copy_payload = Some(state.input.clone());
        }
    }

    let marker_color = if focused { Color::Green } else { Color::DarkGray };
    let mut lines: Vec<Line> = vec![Line::from(rule_spans)];
    let n_vis = layout.visible_rows.len();
    for (idx, row) in layout.visible_rows.iter().enumerate() {
        let screen_y = area.y as usize + 1 + idx;
        // Gutter doubles as an overflow cue: `↑`/`↓` mark rows hidden above/below the box.
        let dim = Style::default().fg(Color::DarkGray);
        let (prefix, prefix_style) = if n_vis == 1 && hidden_above > 0 && hidden_below > 0 {
            ("↕ ", dim)
        } else if idx == 0 {
            if hidden_above == 0 {
                ("❯ ", Style::default().fg(marker_color))
            } else {
                ("↑ ", dim)
            }
        } else if idx + 1 == n_vis && hidden_below > 0 {
            ("↓ ", dim)
        } else {
            ("  ", Style::default())
        };
        if let Some(slot) = state.visible_row_texts.get_mut(screen_y) {
            *slot = format!("{prefix}{}", row.text);
        }
        if let Some(meta) = state.visible_row_meta.get_mut(screen_y) {
            let is_logical_start = row.start == 0
                || state.input.as_bytes().get(row.start - 1) == Some(&b'\n');
            *meta = RowCopyMeta {
                gutter_cols: LEFT + INDENT,
                wrap_join: if is_logical_start {
                    WrapJoin::Newline
                } else {
                    WrapJoin::Direct
                },
                ..RowCopyMeta::default()
            };
        }
        let marker = Span::styled(prefix, prefix_style);
        lines.push(Line::from(vec![
            margin_span(LEFT),
            marker,
            Span::styled(row.text.as_str(), Style::default()),
        ]));
    }
    // Bottom rule closes the input box cleanly so the footer below never bleeds into the cursor.
    let bottom_y = area.y as usize + 1 + n_vis;
    if let Some(meta) = state.visible_row_meta.get_mut(bottom_y) {
        meta.skip_copy = true;
    }
    lines.push(Line::from(Span::styled("─".repeat(full_w), rule_style)));
    frame.render_widget(Paragraph::new(lines), area);

    if focused && matches!(state.overlay, Overlay::None) {
        let cx = (area.x + (LEFT + INDENT) as u16 + layout.cursor_col)
            .min(area.x + area.width.saturating_sub(1));
        let cy = (area.y + 1 + layout.cursor_row_in_view).min(area.y + area.height.saturating_sub(1));
        frame.set_cursor_position((cx, cy));
    }
}

/// Inline rewind bar shown in place of the prompt box (`None` outside the rewind mode).
pub(super) fn build_rewind_bar(state: &AppState, width: usize) -> Option<Vec<Line<'static>>> {
    let r = state.rewind.as_ref()?;
    let dim = Style::default().fg(Color::DarkGray);
    let mut lines = vec![Line::from(Span::styled(
        format!("─ rewind {}", "─".repeat(width.saturating_sub(9))),
        Style::default().fg(Color::Yellow),
    ))];
    let mode = format!("[{}]", r.scope.label());

    let Some(turn) = r.turn() else {
        let active = r.active_count();
        let ahead = r.view.chain.turns.len().saturating_sub(active);
        let action = match (active > 0, ahead > 0) {
            (true, true) => "current — ↑ to undo, ↓ to redo",
            (true, false) => "current — press ↑ to pick a turn",
            (false, true) => "current — press ↓ to step forward",
            (false, false) => "current",
        };
        lines.push(Line::from(vec![
            Span::styled(
                mode,
                Style::default().fg(Color::Black).bg(Color::Yellow).add_modifier(Modifier::BOLD),
            ),
            Span::raw(" "),
            Span::styled(action, Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
        ]));
        let hints = ["↑/↓:turn", "t:tree", "m:mode", "Esc:cancel"]
            .map(|h| BarItem::new(vec![Span::styled(h, dim)], "  "));
        lines.extend(pack_bar_rows(hints.into(), width, 2).0);
        return Some(lines);
    };

    let n = state.rewind_turn_number();
    let intent = r.intent()?;
    let action = match intent {
        RewindIntent::Undo => format!("undo turn #{n}"),
        RewindIntent::StepForward => format!("step forward to #{n}"),
        RewindIntent::SwitchBranch => {
            format!("switch to branch {}/{}", turn.branch_index, turn.branch_count)
        }
    };

    let mut detail = format!("  {}", r.files_label(r.target().and_then(|(_, s)| s)));
    if turn.branch_count > 1 && intent != RewindIntent::SwitchBranch {
        detail.push_str(&format!("  branch {}/{}", turn.branch_index, turn.branch_count));
    }
    let used = mode.width() + 1 + action.width() + detail.width();
    let prompt = turn.prompt_text.split_whitespace().collect::<Vec<_>>().join(" ");
    let room = width.saturating_sub(used + 4);
    let prompt = if prompt.width() > room { truncate_with_ellipsis(&prompt, room) } else { prompt };
    lines.push(Line::from(vec![
        Span::styled(
            mode,
            Style::default().fg(Color::Black).bg(Color::Yellow).add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(action, Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
        Span::styled(detail, Style::default().fg(Color::Cyan)),
        Span::styled(format!("  ❯ {prompt}"), dim),
    ]));

    let hints = ["↑/↓:turn", "←/→:branch", "d:diff", "t:tree", "m:mode", "Enter:apply", "Esc:cancel"]
        .map(|h| BarItem::new(vec![Span::styled(h, dim)], "  "));
    lines.extend(pack_bar_rows(hints.into(), width, 2).0);
    Some(lines)
}
