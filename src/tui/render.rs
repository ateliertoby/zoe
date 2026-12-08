use super::markdown;
use super::state::{
    AppState, Block, BranchBadge, FocusMode, InputLayout, KeepwarmState, ModelPickerModal, Overlay, ProcsModal,
    RowCopyMeta, ShellModal, SlashMenu, WrapJoin, compute_input_layout,
};
use super::rewind::{RewindIntent, RewindPane};
use super::tool_view;
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block as RBlock, Borders, Clear, Paragraph, Wrap};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// Max item rows of the inline slash palette.
const SLASH_MENU_MAX_ROWS: usize = 8;

/// Borderless inline slash palette drawn directly above the prompt's top rule, between the
/// header and the input. Covered rows are re-registered for drag-copy as the palette text.
fn draw_slash_menu(frame: &mut Frame, header: Rect, input: Rect, state: &mut AppState, menu: &SlashMenu) {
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

/// Max visible prompt rows for a terminal of `terminal_height` rows: grows to ~1/3 of the
/// screen (6..=12) while always reserving 8 rows for header, a minimal conversation
/// viewport, status bar and the input's top rule.
pub(super) fn max_input_rows(terminal_height: u16) -> usize {
    let avail = (terminal_height as usize).saturating_sub(8).max(1);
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
    let input_height = rewind_bar.as_ref().map_or(input_lines + 1, |bar| bar.len() as u16);

    // Only expand bars to 2 rows when the terminal is tall enough that 1–2 extra rows of
    // chrome won't starve the conversation viewport.
    let max_bar_rows = if area.height >= 16 { 2 } else { 1 };
    let header_rows = build_header_rows(state, area.width as usize, max_bar_rows);
    let est_status_rows = build_status_rows(state, area.width as usize, max_bar_rows).0.len();
    let header_height = header_rows.len().max(1) as u16;
    let status_height = est_status_rows.max(1) as u16;

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(header_height), // Header (1 row wide, up to 2 rows narrow)
            Constraint::Min(5),                // Conversation viewport
            Constraint::Length(input_height),  // Input box (top rule separates conversation)
            Constraint::Length(status_height), // Status / scroll hint (bottom-most bar)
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
    state.last_input_top_row = chunks[2].y as usize;

    draw_bar(frame, chunks[0], state, header_rows);
    draw_conversation(frame, chunks[1], state);
    match rewind_bar {
        Some(bar) => draw_bar(frame, chunks[2], state, bar),
        None => draw_input(frame, chunks[2], state, &input_layout),
    }
    // Build the status bar *after* `draw_conversation` so `lines_below_viewport()` is fresh
    // on the current frame (no 1-frame lag).
    let (status_rows, procs_pill_rel) =
        build_status_rows(state, chunks[3].width as usize, chunks[3].height.max(1) as usize);
    state.procs_pill_span = procs_pill_rel.and_then(|(row_idx, c0, c1)| {
        (row_idx < chunks[3].height as usize)
            .then_some((chunks[3].y as usize + row_idx, c0, c1))
    });
    draw_bar(frame, chunks[3], state, status_rows);
    draw_rewind_pane(frame, area, state);
    if let Some(menu) = state.active_slash_menu() {
        draw_slash_menu(frame, chunks[0], chunks[2], state, &menu);
    }

    state.procs_list_rect = None;
    state.procs_popup_rect = None;
    state.shell_popup_rect = None;
    match &state.overlay {
        Overlay::None => {}
        Overlay::Rewind(r) => draw_rewind_overlay(frame, area, r),
        Overlay::ModelPicker(m) => draw_model_picker_overlay(frame, area, m),
        Overlay::Procs(m) => {
            let m = m.clone();
            draw_procs_overlay(frame, area, state, &m);
        }
        Overlay::Shell(m) => {
            let mut m = *m;
            draw_shell_overlay(frame, area, state, &mut m);
            state.overlay = Overlay::Shell(m);
        }
    }

    // Highlight the active mouse drag selection across the full screen (header, output, status,
    // prompt) — after overlays, so a drag inside `/ps` or a shell panel is visible on top of the popup.
    if matches!(state.overlay, Overlay::None | Overlay::Procs(_) | Overlay::Shell(_))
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
}

/// One atomic segment placed into a 1- or 2-row header/status bar.
struct BarItem {
    spans: Vec<Span<'static>>,
    /// Separator inserted before this item when it is not first on its row.
    sep: &'static str,
    /// When true, drop the item instead of overflowing past `max_rows` (used for hint text).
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
            procs_pill = Some((row_idx, start as u16, (*row_w).saturating_sub(1) as u16));
        }
    }

    let lines = rows.into_iter().map(|(spans, _)| Line::from(spans)).collect();
    (lines, procs_pill)
}

fn draw_bar(frame: &mut Frame, area: Rect, state: &mut AppState, rows: Vec<Line<'static>>) {
    for (idx, line) in rows.iter().take(area.height as usize).enumerate() {
        if let Some(slot) = state.visible_row_texts.get_mut(area.y as usize + idx) {
            *slot = line.spans.iter().map(|s| s.content.as_ref()).collect();
        }
    }
    frame.render_widget(Paragraph::new(rows), area);
}

fn build_header_rows(state: &AppState, max_width: usize, max_rows: usize) -> Vec<Line<'static>> {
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

    let mut items = vec![BarItem::new(brand, "")];
    if state.last_input_tokens > 0 {
        let ctx =
            super::state::format_ctx_usage(state.last_input_tokens, state.last_cached_tokens);
        items.push(BarItem::new(
            vec![Span::styled(ctx, Style::default().fg(Color::Cyan))],
            "  ",
        ));
    } else if state.estimated_input_tokens > 0 {
        let ctx = super::state::format_ctx_estimate(state.estimated_input_tokens);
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

/// Rendered visual line of one block, cached across frames.
struct CachedLine {
    line: Line<'static>,
    clickable: bool,
    meta: RowCopyMeta,
}

/// Everything that can change how a block renders. Content is fingerprinted by length:
/// in-place edits only ever append (streaming) or swap empty <-> full (lazy blob loads),
/// and splices/hydration explicitly invalidate the affected entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlockCacheKey {
    variant: u8,
    expanded: bool,
    is_selected: bool,
    flags: u8,
    lens: [usize; 5],
    aux: Option<usize>,
}

struct CachedBlock {
    key: BlockCacheKey,
    /// Branch badge on the first line (a forked prompt's turn rule).
    badge: Option<BranchBadge>,
    lines: Vec<CachedLine>,
}

/// Left margin of the conversation pane (turn rules, prompts, banners).
pub(super) const LEFT: usize = 0;
/// Indent of body text past `LEFT`: the `❯ ` marker column for prompts, and the indent of
/// output blocks (thinking, tools, assistant, notices, dividers).
pub(super) const INDENT: usize = 2;
/// Right margin of body text, mirroring `LEFT + INDENT`.
const RIGHT: usize = 2;
/// Width of the dashed stub under a sent prompt.
const STUB_LEN: usize = 12;

/// Per-block render cache for the conversation pane, parallel to `AppState::blocks`.
#[derive(Default)]
pub struct ConversationCache {
    width: usize,
    entries: Vec<Option<CachedBlock>>,
    /// First visual row of each block from the most recent draw.
    pub block_starts: Vec<usize>,
    /// Lifetime hit/miss counters (observability + tests).
    pub hits: u64,
    pub misses: u64,
}

impl ConversationCache {
    pub fn invalidate(&mut self, idx: usize) {
        if let Some(e) = self.entries.get_mut(idx) {
            *e = None;
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Mirror `blocks.splice(0..remove, <added new blocks>)`.
    pub fn splice_front(&mut self, remove: usize, added: usize) {
        let remove = remove.min(self.entries.len());
        self.entries
            .splice(0..remove, std::iter::repeat_with(|| None).take(added));
    }
}

fn len_of(s: &Option<String>) -> usize {
    s.as_ref().map_or(usize::MAX, String::len)
}

const SPINNER_FRAMES: &[char] = &['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

fn spinner_frame(state: &AppState) -> char {
    SPINNER_FRAMES[state.title_spinner % SPINNER_FRAMES.len()]
}

fn block_key(blk: &Block, is_selected: bool, turn: usize, has_reply: bool) -> BlockCacheKey {
    let mut key = BlockCacheKey {
        variant: 0,
        expanded: blk.is_expanded(),
        is_selected,
        flags: 0,
        lens: [0; 5],
        aux: None,
    };
    match blk {
        Block::User { text, sent_at, node_id, branch } => {
            key.variant = 1;
            key.flags = u8::from(has_reply);
            let (index, total) = branch.unwrap_or_default();
            key.lens = [
                text.len(),
                sent_at.map_or(usize::MAX, |t| t as usize),
                node_id.unwrap_or(0) as usize,
                index,
                total,
            ];
            // Turn numbers shift when `LoadEarlier` prepends older turns.
            key.aux = Some(turn);
        }
        Block::Thinking {
            text, text_chars, ..
        } => {
            key.variant = 2;
            key.lens[0] = text.len();
            key.aux = *text_chars;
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
            ..
        } => {
            key.variant = 3;
            key.flags = u8::from(*done) | (u8::from(*is_error) << 1);
            key.lens = [
                name.len(),
                summary.len(),
                input.len(),
                output.len(),
                len_of(diff_summary),
            ];
            key.aux = *snapshot_step;
        }
        Block::Assistant { text } => {
            key.variant = 4;
            key.lens[0] = text.len();
        }
        Block::Notice { text, is_error } => {
            key.variant = 5;
            key.flags = u8::from(*is_error);
            key.lens[0] = text.len();
        }
        Block::Divider { label, summary, .. } => {
            key.variant = 6;
            key.lens = [label.len(), len_of(summary), 0, 0, 0];
        }
        Block::LoadEarlier {
            remaining_entries,
            has_parent_session,
        } => {
            key.variant = 7;
            key.flags = u8::from(*has_parent_session);
            key.lens[0] = *remaining_entries;
        }
        Block::ShellJob {
            job_id,
            command,
            running,
            exit_desc,
            exit_ok,
        } => {
            key.variant = 8;
            key.flags = u8::from(*running)
                | (u8::from(exit_ok.is_some()) << 1)
                | (u8::from(*exit_ok == Some(true)) << 2);
            key.lens[0] = *job_id as usize;
            key.lens[1] = command.len();
            key.lens[2] = exit_desc.as_ref().map_or(0, String::len);
        }
    }
    key
}

fn margin_span(cols: usize) -> Span<'static> {
    Span::raw(" ".repeat(cols))
}

/// Decorative, non-copyable row.
fn deco_line(line: Line<'static>) -> CachedLine {
    CachedLine {
        line,
        clickable: false,
        meta: RowCopyMeta {
            skip_copy: true,
            ..RowCopyMeta::default()
        },
    }
}

/// Move a row's `[run]` hit range right along with its text.
fn shift_run_cols(meta: &mut RowCopyMeta, cols: u16) {
    if let Some((c0, c1)) = &mut meta.run_col_range {
        *c0 += cols;
        *c1 += cols;
    }
}

/// Prepend `cols` spaces to every line and widen its copy gutter to match.
fn indent_lines(lines: &mut [CachedLine], cols: usize) {
    if cols == 0 {
        return;
    }
    for cl in lines {
        cl.line.spans.insert(0, margin_span(cols));
        cl.meta.gutter_cols += cols;
        shift_run_cols(&mut cl.meta, cols as u16);
    }
}

/// Local `HH:MM` for a unix timestamp (via `localtime_r`, no extra crates).
fn format_local_hhmm(ts: u64) -> Option<String> {
    let t = libc::time_t::try_from(ts).ok()?;
    // SAFETY: `tm` is a plain C struct; `localtime_r` fills it and is thread-safe.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let res = unsafe { libc::localtime_r(&t, &mut tm) };
    (!res.is_null()).then(|| format!("{:02}:{:02}", tm.tm_hour, tm.tm_min))
}

/// `──── turn N · HH:MM · ◀ 1/2 ▶ ─` spanning `width` columns; the branch badge only appears at
/// forks, and `selected` is the inline rewind highlight.
fn turn_rule_line(
    turn: usize,
    sent_at: Option<u64>,
    node_id: Option<u64>,
    branch: Option<(usize, usize)>,
    selected: bool,
    width: usize,
) -> (CachedLine, Option<BranchBadge>) {
    let label = match sent_at.and_then(format_local_hhmm) {
        Some(hm) => format!(" turn {turn} · {hm}"),
        None => format!(" turn {turn}"),
    };
    let badge = node_id.zip(branch).filter(|&(_, (_, total))| total > 1);
    let count = badge.map_or(String::new(), |(_, (index, total))| format!("{index}/{total}"));
    // ` · ◀ {count} ▶`
    let badge_w = if badge.is_some() { 7 + count.width() } else { 0 };
    let marker = if selected { "▶ " } else { "" };
    let used = LEFT + marker.width() + label.width() + badge_w + 2;
    let fill = width.saturating_sub(used).max(1);

    let rule = if selected {
        Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(Color::DarkGray)
    };
    let mut spans = vec![
        margin_span(LEFT),
        Span::styled(format!("{marker}{}{label}", "─".repeat(fill)), rule),
    ];
    let mut hitbox = None;
    if let Some((user_node_id, (index, total))) = badge {
        let arrow = |enabled: bool| {
            Style::default().fg(if enabled { Color::Cyan } else { Color::DarkGray })
        };
        let prev = LEFT + marker.width() + fill + label.width() + 3;
        let next = prev + 2 + count.width();
        spans.push(Span::styled(" · ", rule));
        spans.push(Span::styled("◀ ", arrow(index > 1)));
        spans.push(Span::styled(count, Style::default().fg(Color::Cyan)));
        spans.push(Span::styled(" ▶", arrow(index < total)));
        hitbox = Some(BranchBadge {
            user_node_id,
            index,
            total,
            prev_cols: (prev as u16, prev as u16 + 1),
            next_cols: (next as u16, next as u16 + 1),
        });
    }
    spans.push(Span::styled(" ─", rule));
    (deco_line(Line::from(spans)), hitbox)
}

fn dashed_stub() -> String {
    format!("{}{}", " ".repeat(LEFT + INDENT), "╌".repeat(STUB_LEN))
}

/// Wrapped prompt rows (`(text, wrap_join)`) at `text_width`, the same wrap as the input box.
fn user_prompt_rows(text: &str, text_width: usize) -> Vec<(String, WrapJoin)> {
    let mut rows = Vec::new();
    for raw_line in text.lines() {
        rows.extend(wrap_prose(raw_line, text_width));
    }
    if rows.is_empty() {
        rows.push((String::new(), WrapJoin::Newline));
    }
    rows
}

/// `❯ text` (first row) / `  text` (continuation), normal weight, gutter `LEFT + INDENT`.
fn user_prompt_line(first: bool, text: String, wrap_join: WrapJoin) -> CachedLine {
    let marker = if first { "❯ " } else { "  " };
    CachedLine {
        line: Line::from(vec![
            margin_span(LEFT),
            Span::styled(marker, Style::default().fg(Color::Green)),
            Span::styled(text, Style::default()),
        ]),
        clickable: false,
        meta: RowCopyMeta {
            gutter_cols: LEFT + INDENT,
            wrap_join,
            ..RowCopyMeta::default()
        },
    }
}

/// Render one block at full conversation width `width`, margins included.
fn render_block(
    blk: &Block,
    is_selected: bool,
    width: usize,
    turn: usize,
    has_reply: bool,
    key: BlockCacheKey,
) -> CachedBlock {
    let out_width = width.saturating_sub(LEFT + INDENT + RIGHT).max(10);
    let mut lines: Vec<CachedLine> = Vec::new();
    let mut margin = LEFT + INDENT;
    let mut badge = None;
    match blk {
        Block::User { text, sent_at, node_id, branch } => {
            margin = 0;
            let (rule, b) =
                turn_rule_line(turn, *sent_at, *node_id, *branch, is_selected, width);
            badge = b;
            lines.push(rule);
            for (i, (wrapped, join)) in user_prompt_rows(text, out_width).into_iter().enumerate() {
                lines.push(user_prompt_line(i == 0, wrapped, join));
            }
            if has_reply {
                lines.push(deco_line(Line::from(Span::styled(
                    dashed_stub(),
                    Style::default().fg(Color::DarkGray),
                ))));
            }
        }
        Block::Thinking {
            text,
            text_chars,
            expanded,
            ..
        } => {
            let arrow = if *expanded { "▾" } else { "▸" };
            let chars = text_chars.unwrap_or_else(|| text.chars().count());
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
            lines.push(CachedLine {
                line: Line::from(Span::styled(
                    format!("{arrow} Thinking ({chars} chars)"),
                    hdr_style,
                )),
                clickable: true,
                meta: RowCopyMeta::default(),
            });
            if *expanded {
                for raw_line in text.lines() {
                    for (wrapped, wrap_join) in wrap_prose(raw_line, out_width.saturating_sub(4)) {
                        lines.push(CachedLine {
                            line: Line::from(vec![
                                Span::styled("  │ ", Style::default().fg(Color::DarkGray)),
                                Span::styled(wrapped, Style::default().fg(Color::Gray)),
                            ]),
                            clickable: true,
                            meta: RowCopyMeta {
                                gutter_cols: 4,
                                wrap_join,
                                ..RowCopyMeta::default()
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
                Style::default().fg(Color::Cyan)
            };

            lines.push(CachedLine {
                line: Line::from(vec![
                    Span::styled(format!("{arrow} {name}"), name_style),
                    Span::raw(format!(" {summary}")),
                    status_span,
                    snap_span,
                ]),
                clickable: true,
                meta: RowCopyMeta::default(),
            });

            if *expanded {
                for tl in tool_view::render_tool_input(name, input, out_width) {
                    lines.push(CachedLine {
                        line: tl.line,
                        clickable: true,
                        meta: tl.meta,
                    });
                }
                if !output.is_empty() {
                    for tl in tool_view::render_tool_output(output, *is_error, out_width) {
                        lines.push(CachedLine {
                            line: tl.line,
                            clickable: true,
                            meta: tl.meta,
                        });
                    }
                }
            }
        }
        Block::Assistant { text } => {
            for ml in markdown::render_markdown_with_meta(text, out_width) {
                lines.push(CachedLine {
                    line: ml.line,
                    clickable: false,
                    meta: ml.meta,
                });
            }
        }
        Block::Divider {
            label,
            summary,
            expanded,
        } => {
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
            lines.push(CachedLine {
                line: Line::from(Span::styled(text, style)),
                clickable: summary.is_some(),
                meta: RowCopyMeta::default(),
            });
            if let (Some(sum), true) = (summary, *expanded) {
                for raw_line in sum.lines() {
                    for (wrapped, wrap_join) in wrap_prose(raw_line, out_width.saturating_sub(4)) {
                        lines.push(CachedLine {
                            line: Line::from(vec![
                                Span::styled("  │ ", Style::default().fg(Color::Magenta)),
                                Span::styled(wrapped, Style::default().fg(Color::Gray)),
                            ]),
                            clickable: true,
                            meta: RowCopyMeta {
                                gutter_cols: 4,
                                wrap_join,
                                ..RowCopyMeta::default()
                            },
                        });
                    }
                }
            }
        }
        Block::Notice { text, is_error } => {
            let color = if *is_error { Color::Red } else { Color::Yellow };
            for raw_line in text.split('\n') {
                for (wrapped, wrap_join) in wrap_prose(raw_line, out_width) {
                    lines.push(CachedLine {
                        line: Line::from(Span::styled(wrapped, Style::default().fg(color))),
                        clickable: false,
                        meta: RowCopyMeta {
                            wrap_join,
                            ..RowCopyMeta::default()
                        },
                    });
                }
            }
        }
        Block::LoadEarlier {
            remaining_entries,
            has_parent_session,
        } => {
            margin = LEFT;
            let label = match (*remaining_entries, *has_parent_session) {
                (0, _) => "▸ Load earlier history (previous session)".to_string(),
                (n, false) => format!("▸ Load earlier history ({n} older entries)"),
                (n, true) => format!("▸ Load earlier history ({n} older entries + previous session)"),
            };
            let style = if is_selected {
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(Color::Cyan)
            };
            lines.push(CachedLine {
                line: Line::from(Span::styled(label, style)),
                clickable: true,
                meta: RowCopyMeta::default(),
            });
        }
        Block::ShellJob {
            command,
            running,
            exit_desc,
            exit_ok,
            ..
        } => {
            let desc = exit_desc.as_deref().unwrap_or("exited");
            let (status, color) = match exit_ok {
                _ if *running => ("● running".to_string(), Color::Cyan),
                Some(true) => (format!("✓ {desc}"), Color::Green),
                _ => (format!("✗ {desc}"), Color::Red),
            };
            // Keep the status on screen: the command gets what `▸ $ ` and `  <status>` leave.
            let preview_w = out_width.saturating_sub(status.width() + 6).clamp(1, 72);
            let mut cmd_lines = command.lines();
            let mut preview = expand_tabs(cmd_lines.next().unwrap_or(""));
            if preview.width() > preview_w || cmd_lines.next().is_some() {
                preview = truncate_with_ellipsis(&preview, preview_w);
            }
            let cmd_style = if is_selected {
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            lines.push(CachedLine {
                line: Line::from(vec![
                    Span::styled("▸ ", Style::default().fg(color)),
                    Span::styled(format!("$ {preview}"), cmd_style),
                    Span::raw("  "),
                    Span::styled(status, Style::default().fg(color)),
                ]),
                clickable: true,
                meta: RowCopyMeta::default(),
            });
        }
    }
    if margin > 0 {
        indent_lines(&mut lines, margin);
    }
    CachedBlock { key, badge, lines }
}

/// Blank rows between two adjacent blocks (leka-style vertical rhythm).
fn block_gap(prev: Option<&Block>, cur: &Block) -> usize {
    let Some(prev) = prev else { return 0 };
    match (prev, cur) {
        (_, Block::User { .. }) | (_, Block::Divider { .. }) => 1,
        // The dashed stub already separates the prompt from its output.
        (Block::User { .. }, _) => 0,
        (Block::Assistant { .. }, _) | (_, Block::Assistant { .. }) => 1,
        // Consecutive thinking/tool rows form one compact group.
        _ => 0,
    }
}

/// Sticky prompt pinned at the top of the viewport while scrolled inside a long turn.
struct HeldPrompt {
    user_idx: usize,
    /// Branch badge on the first row.
    badge: Option<BranchBadge>,
    rows: Vec<CachedLine>,
}

impl HeldPrompt {
    /// Viewport rows taken by the held prompt plus its seam row.
    fn height(&self) -> usize {
        self.rows.len() + 1
    }
}

/// Decide whether the prompt owning `scroll_top` should be held at the top of the viewport.
#[allow(clippy::too_many_arguments)]
fn compute_held_prompt(
    state: &AppState,
    starts: &[usize],
    gaps: &[usize],
    scroll_top: usize,
    viewport_height: usize,
    width: usize,
    out_width: usize,
    turn_offset: usize,
) -> Option<HeldPrompt> {
    if viewport_height < 6 || state.blocks.is_empty() {
        return None;
    }
    let cover = starts.partition_point(|&s| s <= scroll_top).checked_sub(1)?;
    let user_idx = (0..=cover)
        .rev()
        .find(|&i| matches!(state.blocks[i], Block::User { .. }))?;
    let Block::User { text, sent_at, node_id, branch } = &state.blocks[user_idx] else {
        return None;
    };
    let include_turn_rule = viewport_height >= 12;
    let turn_rule_row = starts[user_idx] + gaps[user_idx];
    let trigger_row = if include_turn_rule {
        turn_rule_row
    } else {
        turn_rule_row + 1
    };
    if scroll_top <= trigger_row {
        return None;
    }

    let mut wrapped = user_prompt_rows(text, out_width);
    if wrapped.len() > 2 {
        wrapped.truncate(2);
        let (second, _) = &mut wrapped[1];
        *second = truncate_with_ellipsis(second, out_width);
    }
    let mut rows: Vec<CachedLine> = Vec::with_capacity(wrapped.len() + usize::from(include_turn_rule));
    let mut badge = None;
    if include_turn_rule {
        let user_turn = turn_offset
            + state.blocks[..=user_idx]
                .iter()
                .filter(|b| matches!(b, Block::User { .. }))
                .count();
        let selected = state.rewind_block() == Some(user_idx);
        let (rule, b) =
            turn_rule_line(user_turn, *sent_at, *node_id, *branch, selected, width);
        badge = b;
        rows.push(rule);
    }
    for (i, (t, j)) in wrapped.into_iter().enumerate() {
        rows.push(user_prompt_line(i == 0, t, j));
    }
    let held = HeldPrompt { user_idx, badge, rows };

    // Don't hold a prompt whose turn ends before the first body row below the seam.
    let body_start = scroll_top + held.height();
    if let Some(next) = (user_idx + 1..state.blocks.len())
        .find(|&i| matches!(state.blocks[i], Block::User { .. }))
        && starts[next] <= body_start
    {
        return None;
    }
    Some(held)
}

/// Full-width dashed separator below the sticky prompt, with an accented hidden-row badge.
fn held_prompt_seam(hidden: usize, width: usize) -> CachedLine {
    let rule_w = width.saturating_sub(LEFT);
    let mut spans = vec![margin_span(LEFT)];
    if hidden == 0 {
        spans.push(Span::styled(
            "┄".repeat(rule_w),
            Style::default().fg(Color::DarkGray),
        ));
    } else {
        let label = if hidden == 1 {
            " ↑ 1 row ".to_string()
        } else {
            format!(" ↑ {hidden} rows ")
        };
        let tail = "┄";
        let label_w = label.width() + tail.width();
        if rule_w > label_w {
            spans.push(Span::styled(
                "┄".repeat(rule_w - label_w),
                Style::default().fg(Color::DarkGray),
            ));
            spans.push(Span::styled(label, Style::default().fg(Color::Cyan)));
            spans.push(Span::styled(tail, Style::default().fg(Color::DarkGray)));
        } else {
            spans.push(Span::styled(label, Style::default().fg(Color::Cyan)));
        }
    }
    deco_line(Line::from(spans))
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

fn draw_conversation(frame: &mut Frame, area: Rect, state: &mut AppState) {
    let width = (area.width as usize).max(10);
    let out_width = width.saturating_sub(LEFT + INDENT + RIGHT).max(10);
    let browse = state.focus == FocusMode::Browse;
    let selected = state.selected_block;
    let rewind_block = state.rewind_block();

    // Turns still deferred (not hydrated) precede the window, so numbering stays absolute.
    let turn_offset = state.turn_offset();

    // 1. Refresh stale cache entries and lay out block start rows (no line cloning).
    let cache = &mut state.render_cache;
    if cache.width != width {
        cache.clear();
        cache.width = width;
    }
    cache.entries.resize_with(state.blocks.len(), || None);
    let mut block_start_lines: Vec<usize> = Vec::with_capacity(state.blocks.len());
    let mut gaps: Vec<usize> = Vec::with_capacity(state.blocks.len());
    let mut total_lines = 0usize;
    let mut turn = turn_offset;
    for (idx, blk) in state.blocks.iter().enumerate() {
        if matches!(blk, Block::User { .. }) {
            turn += 1;
        }
        let is_selected = match rewind_block {
            Some(b) => b == idx,
            None => browse && selected == Some(idx),
        };
        let has_reply = idx + 1 < state.blocks.len();
        let key = block_key(blk, is_selected, turn, has_reply);
        let entry = &mut cache.entries[idx];
        match entry {
            Some(c) if c.key == key => cache.hits += 1,
            _ => {
                *entry = Some(render_block(blk, is_selected, width, turn, has_reply, key));
                cache.misses += 1;
            }
        }
        let c = entry.as_ref().expect("cache entry just filled");
        let gap = block_gap(idx.checked_sub(1).map(|p| &state.blocks[p]), blk);
        block_start_lines.push(total_lines);
        gaps.push(gap);
        total_lines += gap + c.lines.len();
    }

    let placeholder: Vec<CachedLine> = if state.blocks.is_empty() {
        [
            format!("Workspace: {}", state.workdir),
            "Type a message below. Thinking & tool outputs stay folded until you click or toggle them."
                .to_string(),
        ]
        .into_iter()
        .map(|t| CachedLine {
            line: Line::from(vec![
                margin_span(LEFT),
                Span::styled(t, Style::default().fg(Color::DarkGray)),
            ]),
            clickable: false,
            meta: RowCopyMeta {
                gutter_cols: LEFT,
                ..RowCopyMeta::default()
            },
        })
        .collect()
    } else {
        Vec::new()
    };
    total_lines += placeholder.len();

    // While waiting for the first reply chunk after a sent prompt, show a quiet inline
    // thinking indicator right below the prompt instead of a dangling dashed stub.
    let waiting: Option<CachedLine> = if state.streaming
        && matches!(state.blocks.last(), Some(Block::User { .. }))
    {
        let label = if state.cancelling {
            format!("{} cancelling…", spinner_frame(state))
        } else {
            format!("{} thinking…", spinner_frame(state))
        };
        let style = if state.cancelling {
            Style::default().fg(Color::Red).add_modifier(Modifier::ITALIC)
        } else {
            Style::default().fg(Color::DarkGray).add_modifier(Modifier::ITALIC)
        };
        Some(deco_line(Line::from(vec![
            margin_span(LEFT + INDENT),
            Span::styled(label, style),
        ])))
    } else {
        None
    };
    if waiting.is_some() {
        total_lines += 1;
    }

    // 2. Resolve the viewport. A held prompt overlays the top rows, so the body below it
    //    starts at `scroll_top + held_height` and still ends at `total_lines` at the bottom.
    let viewport_height = area.height as usize;
    let scroll_top = state.resolve_scroll(total_lines, viewport_height, &block_start_lines);
    let held = compute_held_prompt(
        state,
        &block_start_lines,
        &gaps,
        scroll_top,
        viewport_height,
        width,
        out_width,
        turn_offset,
    );
    let held_height = held.as_ref().map_or(0, HeldPrompt::height);
    let body_start = (scroll_top + held_height).min(total_lines);
    let end = (scroll_top + viewport_height).min(total_lines);

    // (line, clickable block, copy meta) per screen row.
    let mut rows: Vec<(Line<'static>, Option<usize>, RowCopyMeta)> =
        Vec::with_capacity(viewport_height);
    if let Some(h) = &held {
        state.visible_badges.extend(h.badge.map(|b| (area.y as usize, b)));
        for cl in &h.rows {
            rows.push((cl.line.clone(), None, cl.meta.clone()));
        }
        // Rows of this turn hidden between the end of the prompt (incl. stub) and the body.
        let user_lines = state.render_cache.entries[h.user_idx]
            .as_ref()
            .map_or(0, |c| c.lines.len());
        let prompt_end =
            block_start_lines[h.user_idx] + gaps[h.user_idx] + user_lines;
        let hidden = body_start.saturating_sub(prompt_end);
        let seam = held_prompt_seam(hidden, width);
        state.visible_seam = Some((area.y as usize + rows.len(), h.user_idx));
        rows.push((seam.line, None, seam.meta));
    }

    for row in body_start..end {
        let (cl, block): (Option<&CachedLine>, Option<usize>) = if state.blocks.is_empty() {
            (placeholder.get(row), None)
        } else if waiting.is_some() && row + 1 == total_lines {
            (waiting.as_ref(), None)
        } else {
            let b = block_start_lines.partition_point(|&s| s <= row) - 1;
            let c = state.render_cache.entries[b]
                .as_ref()
                .expect("cache filled above");
            let local = row - block_start_lines[b];
            if local == gaps[b]
                && let Some(badge) = c.badge
            {
                state.visible_badges.push((area.y as usize + rows.len(), badge));
            }
            match local.checked_sub(gaps[b]) {
                Some(l) => (c.lines.get(l), Some(b)),
                None => (None, Some(b)),
            }
        };
        rows.push(match cl {
            Some(cl) => (
                cl.line.clone(),
                block.filter(|_| cl.clickable),
                cl.meta.clone(),
            ),
            None => (Line::from(""), None, RowCopyMeta::default()),
        });
    }

    let mut visible_lines: Vec<Line> = Vec::with_capacity(rows.len());
    for (screen_idx, (line, clickable_block, mut meta)) in rows.into_iter().enumerate() {
        let screen_y = area.y as usize + screen_idx;
        if let Some(slot) = state.visible_row_texts.get_mut(screen_y) {
            *slot = line.spans.iter().map(|s| s.content.as_ref()).collect();
        }
        if let Some(slot) = state.visible_row_blocks.get_mut(screen_y) {
            *slot = clickable_block;
        }
        if let Some(slot) = state.visible_row_meta.get_mut(screen_y) {
            shift_run_cols(&mut meta, area.x);
            *slot = meta;
        }
        visible_lines.push(line);
    }
    state.render_cache.block_starts = block_start_lines;

    let para = Paragraph::new(visible_lines).block(RBlock::default().borders(Borders::NONE));
    frame.render_widget(para, area);
}

fn build_status_rows(
    state: &AppState,
    max_width: usize,
    max_rows: usize,
) -> (Vec<Line<'static>>, Option<(usize, u16, u16)>) {
    let below = state.lines_below_viewport();
    let mut items: Vec<BarItem> = Vec::new();

    if state.focus == FocusMode::Browse && !state.streaming {
        items.push(BarItem::new(
            vec![Span::styled(
                " BROWSE ",
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )],
            " ",
        ));
    }

    if let Some(pill) = procs_pill_text(&state.subprocesses, max_width) {
        let mut item = BarItem::new(
            vec![Span::styled(
                pill,
                Style::default().fg(Color::Black).bg(Color::Cyan),
            )],
            " ",
        );
        item.is_procs_pill = true;
        items.push(item);
    }

    if state.new_build_available {
        items.push(BarItem::new(
            vec![Span::styled(
                " ↑ new build · /reload ",
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Magenta)
                    .add_modifier(Modifier::BOLD),
            )],
            " ",
        ));
    }

    if let Some(notice) = state.active_status_notice() {
        items.push(BarItem::new(
            vec![Span::styled(
                format!(" {notice} "),
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            )],
            " ",
        ));
    }

    if below > 0 {
        items.push(BarItem::new(
            vec![Span::styled(
                format!("↓ {below} more lines [End/PgDn]"),
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            )],
            "  ",
        ));
    }

    if state.ahead_turns > 0 && state.rewind.is_none() {
        let n = state.ahead_turns;
        let s = if n == 1 { "" } else { "s" };
        items.push(BarItem::new(
            vec![Span::styled(
                format!("⎇ {n} turn{s} ahead · Ctrl+R to step forward"),
                Style::default().fg(Color::Cyan),
            )],
            "  ",
        ));
    }

    let hint_style = Style::default().fg(Color::DarkGray);
    let hints: &[&str] = match state.focus {
        // The rewind bar carries its own hints.
        _ if state.rewind.is_some() => &[],
        FocusMode::Input => &[
            "Esc:browse",
            "Ctrl+R:rewind",
            "Ctrl+O:toggle",
            "/help",
        ],
        FocusMode::Browse => &[
            "↑/↓:select",
            "Enter:toggle",
            "End:bottom",
            "Esc:input",
        ],
    };
    for &h in hints {
        let mut item = BarItem::new(vec![Span::styled(h, hint_style)], "  ");
        item.optional = true;
        items.push(item);
    }

    pack_bar_rows(items, max_width, max_rows)
}

/// Status-bar pill for running subprocesses (`None` when there are none).
fn procs_pill_text(procs: &[crate::procs::SubprocessInfo], max_width: usize) -> Option<String> {
    const PILL_LABEL_CHARS: usize = 40;
    let first = procs.first()?;
    let overhead = if procs.len() == 1 {
        " ⚙  ·  ".width() + first.elapsed.width()
    } else {
        format!(" ⚙ {} procs ( · {}) · /ps ", procs.len(), first.elapsed).width()
    };
    let cap = max_width
        .saturating_sub(overhead)
        .clamp(8, PILL_LABEL_CHARS);
    let label = if first.label.chars().count() > cap {
        let cut: String = first.label.chars().take(cap.saturating_sub(1)).collect();
        format!("{}…", cut.trim_end())
    } else {
        first.label.clone()
    };
    Some(if procs.len() == 1 {
        format!(" ⚙ {label} · {} ", first.elapsed)
    } else {
        format!(" ⚙ {} procs ({label} · {}) · /ps ", procs.len(), first.elapsed)
    })
}

fn draw_input(frame: &mut Frame, area: Rect, state: &mut AppState, layout: &InputLayout) {
    let focused = state.focus == FocusMode::Input;
    let rule_color = if focused { Color::Cyan } else { Color::DarkGray };
    let full_w = area.width as usize;

    let hidden_above = layout.scroll_row;
    let hidden_below = layout
        .all_rows
        .len()
        .saturating_sub(layout.scroll_row + layout.visible_rows.len());

    // Top rule (borderless input area). Embeds calm in-place streaming status when active
    // (zero layout shift, no yellow flash) and right-aligned `[copy]` + overflow indicator
    // (`↑2 ↓3 · 6/11`) when the prompt is non-empty.
    let copy_label = " [copy] ";
    let copy_w = copy_label.width();
    let rule_style = Style::default().fg(rule_color);
    let mut right_spans: Vec<Span> = Vec::new();
    let mut right_w = 0usize;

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
                    Span::styled(" · Esc cancel ", Style::default().fg(Color::DarkGray)),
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
    }

    let mut rule_spans: Vec<Span> = Vec::new();
    rule_spans.push(Span::styled("─".repeat(full_w.saturating_sub(right_w)), rule_style));
    rule_spans.extend(right_spans);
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
    frame.render_widget(Paragraph::new(lines), area);

    if focused && matches!(state.overlay, Overlay::None) {
        let cx = (area.x + (LEFT + INDENT) as u16 + layout.cursor_col)
            .min(area.x + area.width.saturating_sub(1));
        let cy = (area.y + 1 + layout.cursor_row_in_view).min(area.y + area.height.saturating_sub(1));
        frame.set_cursor_position((cx, cy));
    }
}

/// Inline rewind bar shown in place of the prompt box (`None` outside the rewind mode).
fn build_rewind_bar(state: &AppState, width: usize) -> Option<Vec<Line<'static>>> {
    let r = state.rewind.as_ref()?;
    let turn = r.turn();
    let n = state.rewind_turn_number();
    let action = match r.intent() {
        RewindIntent::Undo => format!("undo turn #{n}"),
        RewindIntent::StepForward => format!("step forward to #{n}"),
        RewindIntent::SwitchBranch => {
            format!("switch to branch {}/{}", turn.branch_index, turn.branch_count)
        }
    };
    let dim = Style::default().fg(Color::DarkGray);
    let mut lines = vec![Line::from(Span::styled(
        format!("─ rewind {}", "─".repeat(width.saturating_sub(9))),
        Style::default().fg(Color::Yellow),
    ))];

    let mode = format!("[{}]", r.scope.label());
    let mut detail = format!("  {}", r.files_label(r.target().1));
    if turn.branch_count > 1 && r.intent() != RewindIntent::SwitchBranch {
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

/// Diff or branch tree popup of the inline rewind mode.
fn draw_rewind_pane(frame: &mut Frame, area: Rect, state: &AppState) {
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

fn draw_procs_overlay(frame: &mut Frame, area: Rect, state: &mut AppState, m: &ProcsModal) {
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

/// Expand tabs to 8-column stops (a raw tab has no width in the cell buffer).
fn expand_tabs(s: &str) -> String {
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

/// Live output panel of a `! <cmd>` job.
fn draw_shell_overlay(frame: &mut Frame, area: Rect, state: &mut AppState, m: &mut ShellModal) {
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
            *text = super::state::slice_by_display_cols(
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

    fn screen_row(buf: &ratatui::buffer::Buffer, y: u16) -> String {
        (0..buf.area.width).map(|x| buf.cell((x, y)).map_or(" ", |c| c.symbol())).collect()
    }

    #[test]
    fn max_input_rows_scales_with_terminal_height() {
        assert_eq!(max_input_rows(45), 12);
        assert_eq!(max_input_rows(60), 12);
        assert_eq!(max_input_rows(24), 8);
        assert_eq!(max_input_rows(18), 6);
        assert_eq!(max_input_rows(12), 4);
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
    fn procs_overlay_shows_full_command_and_is_drag_copyable() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        let long_cmd = format!("/usr/bin/python3 -m pytest -q {} --tail-marker", "tests/x".repeat(12));
        st.subprocesses = vec![
            crate::procs::SubprocessInfo {
                pid: 4242,
                ppid: 7,
                elapsed: "1m12s".into(),
                label: "python3 -m pytest".into(),
                command: long_cmd.clone(),
                log_path: None,
            },
            crate::procs::SubprocessInfo {
                pid: 4343,
                ppid: 7,
                elapsed: "5s".into(),
                label: "sleep 30".into(),
                command: "sleep 30".into(),
                log_path: None,
            },
        ];
        let mut modal = ProcsModal::new(&st.subprocesses);
        modal.log_open = true;
        st.overlay = Overlay::Procs(modal);

        let mut terminal = Terminal::new(TestBackend::new(100, 40)).unwrap();
        terminal.draw(|f| draw(f, &mut st)).unwrap();

        let rows = &st.visible_row_texts;
        let find = |needle: &str| {
            rows.iter()
                .position(|r| r.contains(needle))
                .unwrap_or_else(|| panic!("{needle:?} not in {rows:#?}"))
        };
        find(" details · PID 4242 ");
        find("PID 4242 · PPID 7 · 1m12s");
        find("(no live log — only ! commands and zoe delegate/review stream logs)");
        find("c copy");
        // The full command is wrapped (not truncated) inside the detail pane.
        let first = find("/usr/bin/python3 -m pytest");
        let last = find("--tail-marker");
        assert!(last > first, "command wraps over several rows");
        let joined: String = rows[first..=last]
            .iter()
            .map(|r| r.trim_matches(|c: char| c == ' ' || c == '│'))
            .collect();
        assert_eq!(joined.replace(' ', ""), long_cmd.replace(' ', ""));

        // Geometry is recorded for mouse hit-testing; the list row maps to its process.
        let (lx, ly, _, _, scroll) = st.procs_list_rect.expect("list rect");
        assert_eq!(scroll, 0);
        assert!(rows[ly as usize + 1].contains("[4343]"));
        assert!(st.procs_popup_rect.is_some());

        // Drag-copy columns line up with the buffer: select `4343` on the second list row.
        let row = ly as usize + 1;
        let byte = rows[row].find("4343").unwrap();
        let col = UnicodeWidthStr::width(&rows[row][..byte]) as u16;
        assert!(col > lx);
        st.selection_anchor = Some((row, col));
        st.selection_head = Some((row, col + 3));
        assert_eq!(st.extract_selected_text().as_deref(), Some("4343"));

        // The drag highlight is painted on top of the popup.
        terminal.draw(|f| draw(f, &mut st)).unwrap();
        let cell = terminal.backend().buffer().cell((col, row as u16)).unwrap().clone();
        assert!(cell.modifier.contains(Modifier::REVERSED));

        // Closing the overlay clears the geometry.
        st.overlay = Overlay::None;
        st.clear_selection();
        terminal.draw(|f| draw(f, &mut st)).unwrap();
        assert!(st.procs_list_rect.is_none() && st.procs_popup_rect.is_none());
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
        assert!(has(&rows, "line4999") && !has(&rows, "more · End"));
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

    #[test]
    fn shell_job_row_renders_each_state_across_cache_hits() {
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        let ok = st.start_shell_job("make all\necho two".into(), None);
        let err = st.start_shell_job("x".repeat(200), None);
        let row = |st: &AppState, idx: usize| {
            let r = st.visible_row_blocks.iter().position(|b| *b == Some(idx)).expect("clickable");
            st.visible_row_texts[r].trim_end().to_string()
        };
        let indent = " ".repeat(LEFT + INDENT);
        let long = format!("{}…", "x".repeat(71));

        draw_once(&mut st, 120, 20);
        assert_eq!(row(&st, 0), format!("{indent}▸ $ make all…  ● running"));
        assert_eq!(row(&st, 1), format!("{indent}▸ $ {long}  ● running"));
        let misses = st.render_cache.misses;
        draw_once(&mut st, 120, 20);
        assert_eq!(st.render_cache.misses, misses, "unchanged rows are cached");

        st.finish_shell_job(ok, "exit 0".into(), true, "n".into());
        st.finish_shell_job(err, "exit 1".into(), false, "n".into());
        draw_once(&mut st, 120, 20);
        assert_eq!(st.render_cache.misses, misses + 2);
        assert_eq!(row(&st, 0), format!("{indent}▸ $ make all…  ✓ exit 0"));
        assert_eq!(row(&st, 1), format!("{indent}▸ $ {long}  ✗ exit 1"));

        // Narrow windows shorten the command, not the status.
        draw_once(&mut st, 30, 20);
        assert!(row(&st, 1).ends_with("x…  ✗ exit 1"), "{:?}", row(&st, 1));

        for (idx, selected, color) in
            [(0, false, Color::Green), (0, true, Color::Green), (1, false, Color::Red)]
        {
            let blk = &st.blocks[idx];
            let cb = render_block(blk, selected, 80, 0, true, block_key(blk, selected, 0, true));
            assert_eq!(cb.lines.len(), 1);
            assert!(cb.lines[0].clickable);
            let spans = &cb.lines[0].line.spans; // margin, arrow, command, gap, status
            assert_eq!((spans[1].style.fg, spans[4].style.fg), (Some(color), Some(color)));
            assert_eq!(spans[2].style.add_modifier.contains(Modifier::BOLD), selected);
        }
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
        st.selection_anchor = Some((status_row, 1));
        st.selection_head = Some((status_row, 6));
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

    fn draw_once(st: &mut AppState, w: u16, h: u16) -> ratatui::buffer::Buffer {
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
        // Before any reply arrives, a quiet inline spinner replaces the dangling dashed stub.
        assert_eq!(st.visible_row_texts[sent + n], "  ⠋ thinking…");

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
    fn header_and_status_bar_wrap_to_two_rows_on_narrow_tall_windows() {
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
            label: "cargo build --release".into(),
            command: "cargo build --release".into(),
            log_path: None,
        }];

        // Wide window: 1-row header + 1-row status bar at bottom (2 input rows sit above it).
        draw_once(&mut st, 200, 30);
        assert!(st.visible_row_texts[0].contains("shield:on"));
        assert!(st.visible_row_texts[0].contains("5h: 12%"));
        assert_eq!(st.last_input_top_row, 27); // 30 - 1 status row - 2 input rows

        // Narrow-and-tall window: header and status bar each expand to 2 rows.
        let buf = draw_once(&mut st, 64, 30);
        let hdr = format!("{}\n{}", st.visible_row_texts[0], st.visible_row_texts[1]);
        assert!(hdr.contains("zoe") && hdr.contains("neon · gemini-4-neon (medium)"));
        assert!(hdr.contains("shield:on") && hdr.contains("5h: 12%"));
        assert!(!st.visible_row_texts[0].contains("5h: 12%"), "wrapped onto row 2");
        assert!(st.visible_row_texts[1].contains("5h: 12%"));

        // Status bar wraps onto 2 rows at bottom and procs_pill_span matches exact screen coords.
        let (pill_row, c0, c1) = st.procs_pill_span.expect("procs pill span");
        let on_screen: String = (c0..=c1)
            .map(|x| buf[(x, pill_row as u16)].symbol().to_string())
            .collect();
        assert!(on_screen.starts_with(" ⚙ cargo build") && on_screen.ends_with("12s "), "{on_screen:?}");
        let status_start = st.visible_row_texts.len() - 2;
        assert_eq!(st.last_input_top_row, status_start - 2);
        assert!(pill_row == status_start || pill_row == status_start + 1);
        let status_joined = format!(
            "{}\n{}",
            st.visible_row_texts[status_start],
            st.visible_row_texts[status_start + 1]
        );
        assert!(status_joined.contains("/reload"));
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
        assert_eq!(st.last_input_top_row, 9); // 12 - 1 status row - 2 input rows
        assert!(st.visible_row_texts[0].contains("zoe"));
        assert!(!st.visible_row_texts[1].contains("5h: 12%"));
    }
}
