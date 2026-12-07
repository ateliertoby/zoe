//! Lightweight, zero-extra-dependency terminal Markdown renderer for assistant output.
//!
//! Renders headings, fenced code blocks, CJK-aware wrapped/aligned tables, bullet/numbered lists
//! with hanging indents, blockquotes, horizontal rules, and inline styles (`**bold**`, `*italic*`,
//! `` `code` ``, `[label](url)`) into `ratatui::text::Line<'static>`. Safe for partial streaming
//! chunks (unclosed fences or inline delimiters fall back cleanly to literal text).

use super::state::{RowCopyMeta, WrapJoin};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// A rendered Markdown visual line paired with copy metadata (gutter width, soft-wrap join,
/// and optional one-click copy payload for fenced code blocks).
pub struct MarkdownLine {
    pub line: Line<'static>,
    pub meta: RowCopyMeta,
}

impl MarkdownLine {
    fn plain(line: Line<'static>) -> Self {
        Self {
            line,
            meta: RowCopyMeta::default(),
        }
    }
}

/// Render Markdown text into terminal-wrapped `ratatui` lines fitting within `width` columns.
#[cfg_attr(not(test), allow(dead_code))]
pub fn render_markdown(text: &str, width: usize) -> Vec<Line<'static>> {
    render_markdown_with_meta(text, width)
        .into_iter()
        .map(|m| m.line)
        .collect()
}

/// Render Markdown text into wrapped lines with per-row copy metadata.
pub fn render_markdown_with_meta(text: &str, width: usize) -> Vec<MarkdownLine> {
    let width = width.max(1);
    let raw_lines: Vec<&str> = text.lines().collect();
    let mut out: Vec<MarkdownLine> = Vec::new();
    let mut i = 0usize;

    while i < raw_lines.len() {
        let line = raw_lines[i];
        let trimmed = line.trim();

        if trimmed.is_empty() {
            out.push(MarkdownLine::plain(Line::from("")));
            i += 1;
            continue;
        }

        // 1. Fenced code block (``` or ~~~)
        if let Some((fence_ch, fence_len, lang)) = parse_fence_open(trimmed) {
            i += 1;
            let mut code_lines: Vec<&str> = Vec::new();
            while i < raw_lines.len() {
                if is_fence_close(raw_lines[i].trim(), fence_ch, fence_len) {
                    i += 1;
                    break;
                }
                code_lines.push(raw_lines[i]);
                i += 1;
            }
            render_code_block(&code_lines, lang, width, &mut out);
            continue;
        }

        // 2. Markdown table (header row + separator row `| --- | --- |`)
        if i + 1 < raw_lines.len()
            && looks_like_table_row(trimmed)
            && is_table_separator(raw_lines[i + 1].trim())
        {
            let header = split_table_cells(trimmed);
            let aligns = parse_table_alignments(raw_lines[i + 1].trim());
            i += 2;
            let mut body: Vec<Vec<String>> = Vec::new();
            while i < raw_lines.len() {
                let row_trimmed = raw_lines[i].trim();
                if row_trimmed.is_empty() || !looks_like_table_row(row_trimmed) {
                    break;
                }
                body.push(split_table_cells(row_trimmed));
                i += 1;
            }
            let mut table_lines = Vec::new();
            render_table(&header, &aligns, &body, width, &mut table_lines);
            out.extend(table_lines.into_iter().map(MarkdownLine::plain));
            continue;
        }

        // 3. Horizontal rule (---, ***, ___)
        if is_horizontal_rule(trimmed) {
            let rule_w = width.min(60);
            out.push(MarkdownLine::plain(Line::from(Span::styled(
                "─".repeat(rule_w),
                Style::default().fg(Color::DarkGray),
            ))));
            i += 1;
            continue;
        }

        // 4. ATX Heading (# .. ######)
        if let Some((level, content)) = parse_heading(trimmed) {
            let base = match level {
                1 => Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
                2 => Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
                _ => Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            };
            let spans = parse_inline(content, base);
            for (wrapped, wrap_join) in wrap_spans_with_join(&spans, width, width) {
                out.push(MarkdownLine {
                    line: Line::from(wrapped),
                    meta: RowCopyMeta {
                        gutter_cols: 0,
                        wrap_join,
                        copy_payload: None,
                        skip_copy: false,
                        run_col_range: None,
                    },
                });
            }
            i += 1;
            continue;
        }

        // 5. Blockquote (> ...)
        if let Some(rest) = parse_blockquote(line) {
            let prefix = Span::styled("▎ ", Style::default().fg(Color::DarkGray));
            let base = Style::default().fg(Color::Gray).add_modifier(Modifier::ITALIC);
            let spans = parse_inline(rest, base);
            let inner_w = width.saturating_sub(2).max(1);
            for (wrapped, wrap_join) in wrap_spans_with_join(&spans, inner_w, inner_w) {
                let mut row = Vec::with_capacity(wrapped.len() + 1);
                row.push(prefix.clone());
                row.extend(wrapped);
                out.push(MarkdownLine {
                    line: Line::from(row),
                    meta: RowCopyMeta {
                        gutter_cols: 2,
                        wrap_join,
                        copy_payload: None,
                        skip_copy: false,
                        run_col_range: None,
                    },
                });
            }
            i += 1;
            continue;
        }

        // 6. Bullet or ordered list item
        if let Some((indent, marker, content)) = parse_list_item(line) {
            let indent_spaces = " ".repeat(indent.min(width / 3));
            let prefix_w = indent_spaces.width() + marker.width();
            let first_w = width.saturating_sub(prefix_w).max(1);
            let cont_pad = " ".repeat(prefix_w.min(width.saturating_sub(1)));
            let cont_gutter = cont_pad.width();
            let spans = parse_inline(content, Style::default());
            let wrapped_lines = wrap_spans_with_join(&spans, first_w, first_w);
            for (idx, (wrapped, wrap_join)) in wrapped_lines.into_iter().enumerate() {
                let mut row = Vec::with_capacity(wrapped.len() + 2);
                let gutter_cols = if idx == 0 {
                    if !indent_spaces.is_empty() {
                        row.push(Span::raw(indent_spaces.clone()));
                    }
                    row.push(Span::styled(
                        marker.clone(),
                        Style::default().fg(Color::Cyan),
                    ));
                    0
                } else {
                    if !cont_pad.is_empty() {
                        row.push(Span::raw(cont_pad.clone()));
                    }
                    cont_gutter
                };
                row.extend(wrapped);
                out.push(MarkdownLine {
                    line: Line::from(row),
                    meta: RowCopyMeta {
                        gutter_cols,
                        wrap_join,
                        copy_payload: None,
                        skip_copy: false,
                        run_col_range: None,
                    },
                });
            }
            i += 1;
            continue;
        }

        // 7. Regular paragraph line with inline markdown
        let spans = parse_inline(line, Style::default());
        for (wrapped, wrap_join) in wrap_spans_with_join(&spans, width, width) {
            out.push(MarkdownLine {
                line: Line::from(wrapped),
                meta: RowCopyMeta {
                    gutter_cols: 0,
                    wrap_join,
                    copy_payload: None,
                    skip_copy: false,
                    run_col_range: None,
                },
            });
        }
        i += 1;
    }

    out
}

fn parse_fence_open(trimmed: &str) -> Option<(char, usize, &str)> {
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|&c| c == first).count();
    if count < 3 {
        return None;
    }
    let rest = trimmed[count..].trim();
    // Backtick info strings cannot contain backticks (otherwise it's inline code like ```foo```).
    if first == '`' && rest.contains('`') {
        return None;
    }
    Some((first, count, rest))
}

fn is_fence_close(trimmed: &str, fence_ch: char, min_len: usize) -> bool {
    let count = trimmed.chars().take_while(|&c| c == fence_ch).count();
    count >= min_len && trimmed[count..].trim().is_empty()
}

/// Fence languages whose blocks get a one-click `[run]` prefill.
fn is_shell_lang(lang: &str) -> bool {
    ["bash", "sh", "zsh", "shell", "console"]
        .iter()
        .any(|l| lang.eq_ignore_ascii_case(l))
}

fn render_code_block(
    code_lines: &[&str],
    lang: &str,
    width: usize,
    out: &mut Vec<MarkdownLine>,
) {
    let border = Style::default().fg(Color::DarkGray);
    let raw_payload = if code_lines.is_empty() {
        None
    } else {
        Some(code_lines.join("\n"))
    };

    if !lang.is_empty() || raw_payload.is_some() {
        let mut hdr = vec![Span::styled("┌─ ", border)];
        let mut run_col_range = None;
        if !lang.is_empty() {
            hdr.push(Span::styled(lang.to_string(), Style::default().fg(Color::Cyan)));
            if raw_payload.is_some() {
                hdr.push(Span::raw("  "));
            }
        }
        if raw_payload.is_some() {
            hdr.push(Span::styled(
                "[copy]",
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::DIM),
            ));
            if is_shell_lang(lang) {
                const RUN: &str = "[run]";
                hdr.push(Span::raw("  "));
                let start: usize = hdr.iter().map(|s| s.content.width()).sum();
                run_col_range = Some((start as u16, (start + RUN.width() - 1) as u16));
                hdr.push(Span::styled(
                    RUN,
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::DIM),
                ));
            }
        }
        out.push(MarkdownLine {
            line: Line::from(hdr),
            meta: RowCopyMeta {
                gutter_cols: 0,
                wrap_join: WrapJoin::Newline,
                copy_payload: raw_payload,
                skip_copy: false,
                run_col_range,
            },
        });
    }

    let inner_w = width.saturating_sub(2).max(1);
    let code_style = Style::default().fg(Color::Gray);
    for raw in code_lines {
        if raw.is_empty() {
            out.push(MarkdownLine {
                line: Line::from(Span::styled("│ ", border)),
                meta: RowCopyMeta {
                    gutter_cols: 2,
                    wrap_join: WrapJoin::Newline,
                    copy_payload: None,
                    skip_copy: false,
                    run_col_range: None,
                },
            });
            continue;
        }
        for (chunk_idx, chunk) in wrap_plain(raw, inner_w).into_iter().enumerate() {
            out.push(MarkdownLine {
                line: Line::from(vec![
                    Span::styled("│ ", border),
                    Span::styled(chunk, code_style),
                ]),
                meta: RowCopyMeta {
                    gutter_cols: 2,
                    wrap_join: if chunk_idx == 0 {
                        WrapJoin::Newline
                    } else {
                        WrapJoin::Direct
                    },
                    copy_payload: None,
                    skip_copy: false,
                    run_col_range: None,
                },
            });
        }
    }
}

fn is_horizontal_rule(trimmed: &str) -> bool {
    let non_ws: Vec<char> = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    if non_ws.len() < 3 {
        return false;
    }
    let first = non_ws[0];
    (first == '-' || first == '*' || first == '_') && non_ws.iter().all(|&c| c == first)
}

fn parse_heading(trimmed: &str) -> Option<(usize, &str)> {
    let hashes = trimmed.chars().take_while(|&c| c == '#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = trimmed.get(hashes..)?;
    if !rest.starts_with(' ') {
        return None;
    }
    let content = rest.trim().trim_end_matches('#').trim();
    if content.is_empty() {
        return None;
    }
    Some((hashes, content))
}

fn parse_blockquote(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix('>')?;
    Some(rest.strip_prefix(' ').unwrap_or(rest))
}

fn parse_list_item(line: &str) -> Option<(usize, String, &str)> {
    let indent = line.chars().take_while(|&c| c == ' ').count();
    let rest = &line[indent..];
    // Unordered: `- `, `* `, `+ `
    for bullet in ["- ", "* ", "+ "] {
        if let Some(content) = rest.strip_prefix(bullet) {
            return Some((indent, "• ".to_string(), content));
        }
    }
    // Ordered: `1. `, `12. `, `1) `
    let digits = rest.chars().take_while(|c| c.is_ascii_digit()).count();
    if digits > 0 && digits <= 4 {
        let after = &rest[digits..];
        if let Some(content) = after.strip_prefix(". ").or_else(|| after.strip_prefix(") ")) {
            let delim = after.chars().next().unwrap_or('.');
            return Some((indent, format!("{}{delim} ", &rest[..digits]), content));
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Align {
    Left,
    Center,
    Right,
}

fn looks_like_table_row(trimmed: &str) -> bool {
    trimmed.contains('|')
}

fn is_table_separator(trimmed: &str) -> bool {
    if !trimmed.contains('|') || !trimmed.contains('-') {
        return false;
    }
    let cells = split_table_cells(trimmed);
    if cells.is_empty() {
        return false;
    }
    cells.iter().all(|c| {
        let t = c.trim();
        if t.is_empty() {
            return false;
        }
        let core = t.trim_start_matches(':').trim_end_matches(':');
        !core.is_empty() && core.chars().all(|ch| ch == '-')
    })
}

fn parse_table_alignments(trimmed: &str) -> Vec<Align> {
    split_table_cells(trimmed)
        .into_iter()
        .map(|c| {
            let t = c.trim();
            let left = t.starts_with(':');
            let right = t.ends_with(':');
            match (left, right) {
                (true, true) => Align::Center,
                (false, true) => Align::Right,
                _ => Align::Left,
            }
        })
        .collect()
}

fn split_table_cells(trimmed: &str) -> Vec<String> {
    let mut s = trimmed;
    if let Some(rest) = s.strip_prefix('|') {
        s = rest;
    }
    if let Some(rest) = s.strip_suffix('|')
        && !rest.ends_with('\\')
    {
        s = rest;
    }
    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' && chars.peek() == Some(&'|') {
            chars.next();
            cur.push('|');
        } else if ch == '|' {
            cells.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    cells.push(cur.trim().to_string());
    cells
}

fn render_table(
    header: &[String],
    aligns: &[Align],
    body: &[Vec<String>],
    width: usize,
    out: &mut Vec<Line<'static>>,
) {
    let ncols = header
        .len()
        .max(body.iter().map(Vec::len).max().unwrap_or(0));
    if ncols == 0 {
        return;
    }

    let header_base = Style::default()
        .fg(Color::Cyan)
        .add_modifier(Modifier::BOLD);
    let body_base = Style::default();

    let header_spans: Vec<Vec<Span<'static>>> = (0..ncols)
        .map(|c| {
            let text = header.get(c).map(String::as_str).unwrap_or("");
            parse_inline(text, header_base)
        })
        .collect();

    let body_spans: Vec<Vec<Vec<Span<'static>>>> = body
        .iter()
        .map(|row| {
            (0..ncols)
                .map(|c| {
                    let text = row.get(c).map(String::as_str).unwrap_or("");
                    parse_inline(text, body_base)
                })
                .collect()
        })
        .collect();

    // Compute natural display width of each column using the widest explicit line in each cell.
    let mut natural = vec![3usize; ncols];
    for c in 0..ncols {
        natural[c] = natural[c].max(spans_max_line_width(&header_spans[c]));
        for row in &body_spans {
            natural[c] = natural[c].max(spans_max_line_width(&row[c]));
        }
    }

    // Reserve 3 cols (" │ ") between adjacent columns.
    let sep_total = 3 * ncols.saturating_sub(1);
    let avail = width.saturating_sub(sep_total).max(ncols);
    let col_widths = fit_column_widths(&natural, avail);

    let sep_style = Style::default().fg(Color::DarkGray);
    let sep_span = Span::styled(" │ ", sep_style);

    // Render header row
    render_table_row(&header_spans, &col_widths, aligns, &sep_span, out);

    // Header separator line: ────┼────┼────
    let mut div = String::new();
    for (c, &w) in col_widths.iter().enumerate() {
        if c > 0 {
            div.push_str("─┼─");
        }
        div.push_str(&"─".repeat(w));
    }
    out.push(Line::from(Span::styled(div, sep_style)));

    // Pre-wrap body rows so we know whether any row wraps across multiple visual lines.
    let wrapped_rows: Vec<Vec<Vec<Vec<Span<'static>>>>> = body_spans
        .iter()
        .map(|row| {
            (0..ncols)
                .map(|c| wrap_spans(&row[c], col_widths[c], col_widths[c]))
                .collect()
        })
        .collect();
    let has_multiline_rows = wrapped_rows
        .iter()
        .any(|row| row.iter().any(|cell| cell.len() > 1));

    let faint_div = if has_multiline_rows {
        let mut s = String::new();
        for (c, &w) in col_widths.iter().enumerate() {
            if c > 0 {
                s.push_str(" · ");
            }
            s.push_str(&"·".repeat(w));
        }
        Some(s)
    } else {
        None
    };

    for (r_idx, row) in wrapped_rows.into_iter().enumerate() {
        if r_idx > 0
            && let Some(ref d) = faint_div
        {
            out.push(Line::from(Span::styled(d.clone(), sep_style)));
        }
        emit_wrapped_table_row(row, &col_widths, aligns, &sep_span, out);
    }
}

fn render_table_row(
    cells: &[Vec<Span<'static>>],
    col_widths: &[usize],
    aligns: &[Align],
    sep_span: &Span<'static>,
    out: &mut Vec<Line<'static>>,
) {
    let wrapped: Vec<Vec<Vec<Span<'static>>>> = cells
        .iter()
        .enumerate()
        .map(|(c, spans)| wrap_spans(spans, col_widths[c], col_widths[c]))
        .collect();
    emit_wrapped_table_row(wrapped, col_widths, aligns, sep_span, out);
}

fn emit_wrapped_table_row(
    wrapped: Vec<Vec<Vec<Span<'static>>>>,
    col_widths: &[usize],
    aligns: &[Align],
    sep_span: &Span<'static>,
    out: &mut Vec<Line<'static>>,
) {
    let height = wrapped.iter().map(|c| c.len().max(1)).max().unwrap_or(1);
    for line_idx in 0..height {
        let mut line_spans: Vec<Span<'static>> = Vec::new();
        for (c, &w) in col_widths.iter().enumerate() {
            if c > 0 {
                line_spans.push(sep_span.clone());
            }
            let cell_line = wrapped[c].get(line_idx);
            let used = cell_line.map(|s| spans_display_width(s)).unwrap_or(0);
            let pad = w.saturating_sub(used);
            let align = aligns.get(c).copied().unwrap_or(Align::Left);
            let (left_pad, right_pad) = match align {
                Align::Left => (0, pad),
                Align::Right => (pad, 0),
                Align::Center => (pad / 2, pad - pad / 2),
            };
            if left_pad > 0 {
                line_spans.push(Span::raw(" ".repeat(left_pad)));
            }
            if let Some(spans) = cell_line {
                line_spans.extend(spans.iter().cloned());
            }
            if right_pad > 0 {
                line_spans.push(Span::raw(" ".repeat(right_pad)));
            }
        }
        out.push(Line::from(line_spans));
    }
}

/// Fit column widths into `avail` display columns while preserving proportions and avoiding
/// overly narrow columns when space permits.
fn fit_column_widths(natural: &[usize], avail: usize) -> Vec<usize> {
    let ncols = natural.len();
    let total: usize = natural.iter().sum();
    if total <= avail {
        return natural.to_vec();
    }
    let min_col = (avail / ncols).clamp(1, 8);
    let mut widths = vec![min_col; ncols];
    let mut remaining = avail.saturating_sub(min_col * ncols);

    // Give columns that are already <= min_col only what they need, freeing space for wide cols.
    for c in 0..ncols {
        if natural[c] < widths[c] {
            remaining += widths[c] - natural[c];
            widths[c] = natural[c].max(1);
        }
    }

    // Distribute remaining width proportionally to excess demand (`natural[c] - widths[c]`).
    let demands: Vec<usize> = (0..ncols)
        .map(|c| natural[c].saturating_sub(widths[c]))
        .collect();
    let total_demand: usize = demands.iter().sum();
    if total_demand > 0 && remaining > 0 {
        let mut given = 0usize;
        for c in 0..ncols {
            let extra = (remaining * demands[c]) / total_demand;
            let capped = extra.min(demands[c]);
            widths[c] += capped;
            given += capped;
        }
        let mut leftover = remaining.saturating_sub(given);
        // Distribute rounding remainder to widest still-hungry columns.
        while leftover > 0 {
            let mut best = None;
            for c in 0..ncols {
                if widths[c] < natural[c] {
                    match best {
                        None => best = Some(c),
                        Some(b) if natural[c] - widths[c] > natural[b] - widths[b] => best = Some(c),
                        _ => {}
                    }
                }
            }
            let Some(c) = best else { break };
            widths[c] += 1;
            leftover -= 1;
        }
    }
    widths
}

/// Parse inline markdown (`**bold**`, `*italic*`, `` `code` ``, `[label](url)`) into styled spans.
fn parse_inline(text: &str, base: Style) -> Vec<Span<'static>> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut buf = String::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    let flush = |buf: &mut String, spans: &mut Vec<Span<'static>>| {
        if !buf.is_empty() {
            spans.push(Span::styled(std::mem::take(buf), base));
        }
    };

    while i < len {
        // Inline code: `...`
        if bytes[i] == b'`' {
            if let Some(rel_end) = text[i + 1..].find('`') {
                let code = &text[i + 1..i + 1 + rel_end];
                if !code.is_empty() {
                    flush(&mut buf, &mut spans);
                    spans.push(Span::styled(
                        code.to_string(),
                        base.fg(Color::Yellow),
                    ));
                    i = i + 1 + rel_end + 1;
                    continue;
                }
            }
        }

        // HTML line break: <br>, <br/>, <br /> (case-insensitive)
        if bytes[i] == b'<'
            && let Some(next_i) = parse_html_br(text, i)
        {
            while buf.ends_with(' ') {
                buf.pop();
            }
            buf.push('\n');
            flush(&mut buf, &mut spans);
            i = next_i;
            while i < len && bytes[i] == b' ' {
                i += 1;
            }
            continue;
        }

        // Bold + Italic: ***...***
        if i + 2 < len
            && bytes[i] == b'*'
            && bytes[i + 1] == b'*'
            && bytes[i + 2] == b'*'
            && bytes.get(i + 3).is_some_and(|&b| b != b'*' && b != b' ')
        {
            if let Some(rel_end) = find_closing_triple_star(&text[i + 3..]) {
                let inner = &text[i + 3..i + 3 + rel_end];
                if !inner.is_empty() && !inner.ends_with(' ') {
                    flush(&mut buf, &mut spans);
                    let style = base.add_modifier(Modifier::BOLD | Modifier::ITALIC);
                    spans.extend(parse_inline(inner, style));
                    i = i + 3 + rel_end + 3;
                    continue;
                }
            }
        }

        // Bold: **...**
        if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'*' {
            if let Some(rel_end) = find_closing_double_star(&text[i + 2..]) {
                let inner = &text[i + 2..i + 2 + rel_end];
                if !inner.is_empty() {
                    flush(&mut buf, &mut spans);
                    let bold_style = base.add_modifier(Modifier::BOLD);
                    spans.extend(parse_inline(inner, bold_style));
                    i = i + 2 + rel_end + 2;
                    continue;
                }
            }
        }

        // Italic: *...* (single asterisk, not followed by whitespace or another *)
        if bytes[i] == b'*'
            && bytes.get(i + 1).is_some_and(|&b| b != b'*' && b != b' ')
        {
            if let Some(rel_end) = find_closing_single_star(&text[i + 1..]) {
                let inner = &text[i + 1..i + 1 + rel_end];
                if !inner.is_empty() && !inner.ends_with(' ') {
                    flush(&mut buf, &mut spans);
                    let italic_style = base.add_modifier(Modifier::ITALIC);
                    spans.extend(parse_inline(inner, italic_style));
                    i = i + 1 + rel_end + 1;
                    continue;
                }
            }
        }

        // Markdown link: [label](url)
        if bytes[i] == b'[' {
            if let Some((label, url, next_i)) = parse_link(text, i) {
                flush(&mut buf, &mut spans);
                spans.push(Span::styled(
                    label.to_string(),
                    base.fg(Color::Cyan).add_modifier(Modifier::UNDERLINED),
                ));
                // Local `file://` links already carry the readable basename in `label`;
                // suppress the verbose absolute URI so tables and paragraphs stay crisp.
                if !url.starts_with("file://") && url != label {
                    spans.push(Span::styled(
                        format!(" ({url})"),
                        Style::default().fg(Color::DarkGray),
                    ));
                }
                i = next_i;
                continue;
            }
        }

        let ch = text[i..].chars().next().unwrap();
        buf.push(ch);
        i += ch.len_utf8();
    }

    flush(&mut buf, &mut spans);
    spans
}

fn parse_html_br(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if bytes.get(start) != Some(&b'<') {
        return None;
    }
    if !bytes.get(start + 1).is_some_and(|b| b.eq_ignore_ascii_case(&b'b'))
        || !bytes.get(start + 2).is_some_and(|b| b.eq_ignore_ascii_case(&b'r'))
    {
        return None;
    }
    let mut j = start + 3;
    while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
        j += 1;
    }
    if bytes.get(j) == Some(&b'/') {
        j += 1;
        while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
            j += 1;
        }
    }
    if bytes.get(j) == Some(&b'>') {
        Some(j + 1)
    } else {
        None
    }
}

fn find_closing_triple_star(rest: &str) -> Option<usize> {
    let bytes = rest.as_bytes();
    let len = bytes.len();
    let mut j = 0usize;
    while j < len {
        if bytes[j] == b'`'
            && let Some(rel) = rest[j + 1..].find('`')
        {
            j = j + 1 + rel + 1;
            continue;
        }
        if bytes[j] == b'*' {
            let run = bytes[j..].iter().take_while(|&&b| b == b'*').count();
            if run >= 3 && j > 0 && bytes[j - 1] != b' ' {
                return Some(j);
            }
            j += run;
            continue;
        }
        j += rest[j..].chars().next().map_or(1, char::len_utf8);
    }
    None
}

fn find_closing_double_star(rest: &str) -> Option<usize> {
    let bytes = rest.as_bytes();
    let len = bytes.len();
    let mut j = 0usize;
    let mut in_single = false;
    while j < len {
        if bytes[j] == b'`'
            && let Some(rel) = rest[j + 1..].find('`')
        {
            j = j + 1 + rel + 1;
            continue;
        }
        if bytes[j] == b'*' {
            let run = bytes[j..].iter().take_while(|&&b| b == b'*').count();
            if run == 1 {
                in_single = !in_single;
                j += 1;
            } else if run == 2 {
                return Some(j);
            } else {
                // `***`: when an inner `*...*` is open, leave the first `*` for italic
                // and close `**` on the trailing two asterisks.
                return Some(if in_single { j + 1 } else { j });
            }
            continue;
        }
        j += rest[j..].chars().next().map_or(1, char::len_utf8);
    }
    None
}

fn find_closing_single_star(rest: &str) -> Option<usize> {
    let bytes = rest.as_bytes();
    let len = bytes.len();
    let mut j = 0usize;
    let mut in_double = false;
    while j < len {
        if bytes[j] == b'`'
            && let Some(rel) = rest[j + 1..].find('`')
        {
            j = j + 1 + rel + 1;
            continue;
        }
        if bytes[j] == b'*' {
            let run = bytes[j..].iter().take_while(|&&b| b == b'*').count();
            if run == 1 {
                if !in_double && j > 0 && bytes[j - 1] != b' ' {
                    return Some(j);
                }
                j += 1;
            } else if run == 2 {
                in_double = !in_double;
                j += 2;
            } else if run == 3 && in_double {
                // Inner `**...**` closes on the first two `*`; the 3rd `*` closes `*...*`.
                return Some(j + 2);
            } else {
                j += run;
            }
            continue;
        }
        j += rest[j..].chars().next().map_or(1, char::len_utf8);
    }
    None
}

fn parse_link(text: &str, start: usize) -> Option<(&str, &str, usize)> {
    let rest = &text[start + 1..];
    let close_bracket = rest.find("](")?;
    let label = &rest[..close_bracket];
    if label.is_empty() || label.contains('\n') {
        return None;
    }
    let after_open = &rest[close_bracket + 2..];
    let close_paren = after_open.find(')')?;
    let url = &after_open[..close_paren];
    if url.is_empty() || url.contains(char::is_whitespace) {
        return None;
    }
    let next_i = start + 1 + close_bracket + 2 + close_paren + 1;
    Some((label, url, next_i))
}

fn spans_display_width(spans: &[Span<'_>]) -> usize {
    spans.iter().map(|s| s.content.as_ref().width()).sum()
}

fn spans_max_line_width(spans: &[Span<'_>]) -> usize {
    let mut max_w = 0usize;
    let mut cur_w = 0usize;
    for span in spans {
        for ch in span.content.chars() {
            if ch == '\n' {
                max_w = max_w.max(cur_w);
                cur_w = 0;
            } else {
                cur_w += ch.width().unwrap_or(0);
            }
        }
    }
    max_w.max(cur_w)
}

/// Wrap styled spans into visual lines using `unicode-width` so CJK wide characters and
/// multi-span inline formatting stay aligned without dropping styles.
fn wrap_spans(
    spans: &[Span<'static>],
    first_width: usize,
    cont_width: usize,
) -> Vec<Vec<Span<'static>>> {
    wrap_spans_with_join(spans, first_width, cont_width)
        .into_iter()
        .map(|(line, _)| line)
        .collect()
}

/// Closing punctuation that must not begin a wrapped visual line (CJK `no_line_start` rule).
pub(super) fn is_no_line_start(ch: char) -> bool {
    matches!(
        ch,
        '，' | '。' | '、' | '：' | '；' | '？' | '！' | '）' | '」' | '』' | '】' | '》'
            | ',' | '.' | ';' | ':' | '!' | '?' | ')'
    )
}

/// Index in `cur` where a carried tail should start so that `next` (closing punctuation)
/// does not begin a line: the last char that is not itself closing punctuation, as long as
/// at least one char stays on the current line.
fn carry_start<T>(cur: &[(char, T)], next: char) -> Option<usize> {
    if !is_no_line_start(next) || cur.len() < 2 {
        return None;
    }
    let k = cur.iter().rposition(|(c, _)| !is_no_line_start(*c))?;
    (k >= 1).then_some(k)
}

/// Opening punctuation that should not be left orphaned at the end of a wrapped visual line
/// (CJK `no_line_end` rule).
pub(super) fn is_no_line_end(ch: char) -> bool {
    matches!(ch, '（' | '「' | '『' | '【' | '《' | '(')
}

/// Wide CJK ideographs, kana, hangul, CJK symbols and fullwidth forms: a line may break
/// before or after any of them without a separating space.
pub(super) fn is_cjk_breakable(ch: char) -> bool {
    matches!(
        ch as u32,
        0x1100..=0x11FF       // Hangul Jamo
            | 0x2E80..=0x2FDF // CJK radicals, Kangxi radicals
            | 0x3000..=0x303F // CJK symbols and punctuation
            | 0x3040..=0x30FF // Hiragana, Katakana
            | 0x3100..=0x31FF // Bopomofo, Hangul compatibility Jamo, Katakana ext.
            | 0x3200..=0x4DBF // Enclosed CJK, compatibility, CJK ext. A
            | 0x4E00..=0x9FFF // CJK unified ideographs
            | 0xA960..=0xA97F // Hangul Jamo ext. A
            | 0xAC00..=0xD7FF // Hangul syllables, Jamo ext. B
            | 0xF900..=0xFAFF // CJK compatibility ideographs
            | 0xFE30..=0xFE4F // CJK compatibility forms
            | 0xFF00..=0xFFEF // Halfwidth and fullwidth forms
            | 0x20000..=0x3FFFF // CJK ext. B and beyond
    )
}

/// Whether a line may break between `a` and `b` (`prev` is the char before `a` on the same
/// row, if any).
fn is_break_between(prev: Option<char>, a: char, b: char) -> bool {
    if b == ' ' || is_no_line_start(b) || is_no_line_end(a) {
        return false;
    }
    if a == ' ' || is_cjk_breakable(a) || is_cjk_breakable(b) {
        return true;
    }
    // Soft break after `/` or `-` inside a path or flag (`src/|tui/`, `--force-|with`),
    // but never inside a run like `://` or `--`.
    matches!(a, '/' | '-')
        && !matches!(b, '/' | '-')
        && prev.is_some_and(|p| !matches!(p, ' ' | '/' | '-'))
}

/// One wrapped visual row: unit range `start..end` plus how it joins the previous row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WrapRow {
    pub start: usize,
    pub end: usize,
    pub join: WrapJoin,
}

/// Greedy word-aware wrap over `(char, display_width)` units (a grapheme is represented by
/// its first char). Rows never exceed their width unless a single unit is wider than it.
///
/// Breaks prefer, from the right: after an ASCII space, around CJK chars (honoring
/// `no_line_start` / `no_line_end`), and after `/` or `-` inside a token. A word is only
/// carried to the next row if it fits there; otherwise (or with no break opportunity) the
/// row is character-wrapped. `'\n'` units force a `WrapJoin::Newline` row break.
///
/// With `elide_spaces`, the single space at a wrap boundary is dropped and recorded as
/// `WrapJoin::Space`; without it, rows are a contiguous partition of the units (spaces stay
/// at the end of the row they follow, one of them possibly hanging one column past the
/// limit) and every soft row joins with `WrapJoin::Direct`.
pub(super) fn word_wrap_rows(
    units: &[(char, usize)],
    first_width: usize,
    cont_width: usize,
    elide_spaces: bool,
) -> Vec<WrapRow> {
    let first_width = first_width.max(1);
    let cont_width = cont_width.max(1);
    let mut rows: Vec<WrapRow> = Vec::new();
    let mut start = 0usize;
    let mut join = WrapJoin::Newline;
    let mut cur_w = 0usize;

    for (i, &(c, w)) in units.iter().enumerate() {
        if c == '\n' {
            rows.push(WrapRow { start, end: i, join });
            start = i + 1;
            join = WrapJoin::Newline;
            cur_w = 0;
            continue;
        }
        let limit = if rows.is_empty() { first_width } else { cont_width };
        if cur_w + w > limit && i > start {
            if c == ' ' {
                if !elide_spaces && cur_w == limit {
                    // Keep-spaces mode: a single space may hang one column past the limit
                    // (like a textarea), so the next word starts its row at column 0.
                    cur_w += w;
                    continue;
                }
                // Overflowing right on a space: break here.
                rows.push(WrapRow { start, end: i, join });
                cur_w = 0;
                if elide_spaces {
                    start = i + 1;
                    join = WrapJoin::Space;
                    continue;
                }
                start = i;
                join = WrapJoin::Direct;
            } else {
                let k = word_break_at(units, start, i, cont_width).unwrap_or_else(|| {
                    carry_start(&units[start..i], c).map_or(i, |k| start + k)
                });
                let mut end = k;
                let mut next_join = WrapJoin::Direct;
                // Elide exactly one separating space (never a run of spaces, never the
                // whole row) so drag-copy can restore it losslessly via `WrapJoin::Space`.
                if elide_spaces && k >= start + 2 && units[k - 1].0 == ' ' && units[k - 2].0 != ' ' {
                    end = k - 1;
                    next_join = WrapJoin::Space;
                }
                rows.push(WrapRow { start, end, join });
                start = k;
                join = next_join;
                cur_w = units[k..i].iter().map(|u| u.1).sum();
            }
        }
        cur_w += w;
    }
    if start < units.len() || rows.is_empty() {
        rows.push(WrapRow { start, end: units.len(), join });
    }
    rows
}

/// Rightmost break opportunity `k` in `start + 1..=i` (row `start..k`, carried tail `k..i`)
/// for overflowing unit `i`, provided the carried tail plus unit `i` fits in `cont_width`.
fn word_break_at(units: &[(char, usize)], start: usize, i: usize, cont_width: usize) -> Option<usize> {
    for k in (start + 1..=i).rev() {
        let prev = (k >= start + 2).then(|| units[k - 2].0);
        if is_break_between(prev, units[k - 1].0, units[k].0) {
            let carried: usize = units[k..=i].iter().map(|u| u.1).sum();
            return (carried <= cont_width).then_some(k);
        }
    }
    None
}

fn wrap_spans_with_join(
    spans: &[Span<'static>],
    first_width: usize,
    cont_width: usize,
) -> Vec<(Vec<Span<'static>>, WrapJoin)> {
    let chars: Vec<(char, Style)> = spans
        .iter()
        .flat_map(|span| span.content.chars().map(move |c| (c, span.style)))
        .collect();
    let units: Vec<(char, usize)> = chars
        .iter()
        .map(|&(c, _)| (c, c.width().unwrap_or(0)))
        .collect();

    word_wrap_rows(&units, first_width, cont_width, true)
        .into_iter()
        .map(|row| {
            let mut line: Vec<Span<'static>> = Vec::new();
            let mut text = String::new();
            let mut style: Option<Style> = None;
            for &(ch, st) in &chars[row.start..row.end] {
                if style != Some(st) {
                    if !text.is_empty() {
                        line.push(Span::styled(std::mem::take(&mut text), style.unwrap_or_default()));
                    }
                    style = Some(st);
                }
                text.push(ch);
            }
            if !text.is_empty() {
                line.push(Span::styled(text, style.unwrap_or_default()));
            }
            (line, row.join)
        })
        .collect()
}

/// Word-wrap plain text to `max_width` display columns (same rules as Markdown prose),
/// returning each row with the `WrapJoin` that restores the original text on drag-copy.
pub(super) fn wrap_plain_words(s: &str, max_width: usize) -> Vec<(String, WrapJoin)> {
    let chars: Vec<char> = s.chars().collect();
    let units: Vec<(char, usize)> = chars.iter().map(|&c| (c, c.width().unwrap_or(0))).collect();
    word_wrap_rows(&units, max_width, max_width, true)
        .into_iter()
        .map(|row| (chars[row.start..row.end].iter().collect(), row.join))
        .collect()
}

/// Character-wrap plain text to `max_width` display columns, honoring `no_line_start`.
pub(super) fn wrap_plain(s: &str, max_width: usize) -> Vec<String> {
    let max_width = max_width.max(1);
    let mut out = Vec::new();
    let mut cur: Vec<(char, usize)> = Vec::new();
    let mut cur_w = 0usize;
    for ch in s.chars() {
        let w = ch.width().unwrap_or(0);
        if cur_w + w > max_width && !cur.is_empty() {
            let carried = match carry_start(&cur, ch) {
                Some(k) => cur.split_off(k),
                None => Vec::new(),
            };
            out.push(cur.iter().map(|(c, _)| *c).collect());
            cur_w = carried.iter().map(|(_, w)| *w).sum();
            cur = carried;
        }
        cur.push((ch, w));
        cur_w += w;
    }
    if !cur.is_empty() {
        out.push(cur.iter().map(|(c, _)| *c).collect());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain_lines(lines: &[Line<'_>]) -> Vec<String> {
        lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect()
    }

    #[test]
    fn renders_cjk_table_aligned_and_wrapped_within_width() {
        let md = "\
| 情況 | 做法 | 原因 |
| :--- | :--- | :--- |
| **1–3 個檔案** | 自己落手 | `agy` 平時快，唔使等 worker 啟動 |
| **4+ 檔案功能** | 派 `claude -p` | 保持主對話乾淨 |";

        let lines = render_markdown(md, 44);
        let rendered = plain_lines(&lines);
        // Header + divider + body rows, every rendered line fits within width 44.
        assert!(rendered.len() >= 4);
        assert!(rendered[0].contains("情況") && rendered[0].contains(" │ "));
        assert!(rendered[1].contains("─┼─"));
        for l in &rendered {
            assert!(
                l.width() <= 44,
                "line exceeded width 44 ({}): {l}",
                l.width()
            );
            assert!(!l.contains("**"), "raw bold markers leaked: {l}");
            assert!(!l.contains('`'), "raw backticks leaked: {l}");
        }
    }

    #[test]
    fn renders_headings_lists_code_blocks_and_file_links() {
        let md = "\
### 1. [config.toml](file:///Users/me/.config/zoe/config.toml)

- **重點**：用 `allow_hosts` 控制外發
- 參考 [Docs](https://example.com)

```rust
let x = 1;
```

---";

        let lines = render_markdown(md, 60);
        let rendered = plain_lines(&lines);
        assert_eq!(rendered[0], "1. config.toml");
        assert!(rendered.iter().any(|l| l.starts_with("• 重點：用 allow_hosts")));
        assert!(rendered.iter().any(|l| l.contains("Docs (https://example.com)")));
        assert!(rendered.iter().any(|l| l == "┌─ rust  [copy]"));
        assert!(rendered.iter().any(|l| l == "│ let x = 1;"));
        assert!(rendered.iter().any(|l| l.starts_with("───")));
        // `file://` URI must not leak into rendered output.
        assert!(!rendered.iter().any(|l| l.contains("file://")));
    }

    #[test]
    fn streaming_unclosed_fence_and_markers_never_panic() {
        let md = "正在輸出 **未閉合同 `未閉合\n```rust\nfn partial(";
        let lines = render_markdown(md, 30);
        let rendered = plain_lines(&lines);
        assert!(rendered.iter().any(|l| l.contains("**未閉合")));
        assert!(rendered.iter().any(|l| l == "│ fn partial("));
    }

    #[test]
    fn code_block_emits_copy_payload_gutter_and_soft_wrap_meta() {
        let md = "```\nxxxxxxxxxxx.json\necho ok\n```";
        let lines = render_markdown_with_meta(md, 15);
        // Header row has `[copy]` and exact raw payload without borders or wrap breaks.
        let hdr: String = lines[0].line.spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(hdr, "┌─ [copy]");
        assert_eq!(
            lines[0].meta.copy_payload.as_deref(),
            Some("xxxxxxxxxxx.json\necho ok")
        );

        // First logical code line wraps at width 15 - 2 = 13: "xxxxxxxxxxx.j" + "son".
        assert_eq!(lines[1].meta.gutter_cols, 2);
        assert_eq!(lines[1].meta.wrap_join, WrapJoin::Newline);
        assert_eq!(lines[2].meta.gutter_cols, 2);
        assert_eq!(lines[2].meta.wrap_join, WrapJoin::Direct);
        // Second logical code line starts a new line.
        assert_eq!(lines[3].meta.gutter_cols, 2);
        assert_eq!(lines[3].meta.wrap_join, WrapJoin::Newline);
    }

    #[test]
    fn shell_code_blocks_offer_run_with_exact_columns() {
        for lang in ["bash", "sh", "zsh", "shell", "console", "BASH"] {
            let lines = render_markdown_with_meta(&format!("```{lang}\nls -la\n```"), 60);
            let hdr: String = lines[0].line.spans.iter().map(|s| s.content.as_ref()).collect();
            assert_eq!(hdr, format!("┌─ {lang}  [copy]  [run]"));
            let start = hdr[..hdr.find("[run]").unwrap()].width() as u16;
            assert_eq!(lines[0].meta.run_col_range, Some((start, start + 4)), "{lang}");
            assert_eq!(lines[0].meta.copy_payload.as_deref(), Some("ls -la"));
            assert!(lines[1..].iter().all(|l| l.meta.run_col_range.is_none()));
        }
        // Non-shell languages, untagged fences, and empty shell blocks have nothing to run.
        for md in ["```rust\nx\n```", "```python\nx\n```", "```\nx\n```", "```bash\n```"] {
            for l in render_markdown_with_meta(md, 60) {
                assert_eq!(l.meta.run_col_range, None, "{md}");
                assert!(l.line.spans.iter().all(|s| s.content != "[run]"), "{md}");
            }
        }
    }

    #[test]
    fn table_cells_render_html_br_and_nested_emphasis_cleanly() {
        let md = "\
| 聯絡人 | 備註 |
| :--- | :--- |
| **2. 名和 靖**<br>`nawayawan@icloud.com`<br>*(35條對話，最近至 **2024-04**)* | 保留 `<br>` 字面值<br />第二行 |";

        let lines = render_markdown(md, 70);
        let rendered = plain_lines(&lines);
        let joined = rendered.join("\n");

        // No raw `<br>` or `<br />` outside inline code, and no stray `*` markers.
        assert!(!joined.contains("靖<br>"), "raw <br> leaked:\n{joined}");
        assert!(!joined.contains("<br />"), "raw <br /> leaked:\n{joined}");
        assert!(!joined.contains('*'), "raw * leaked:\n{joined}");
        // Inline code `<br>` must remain literal.
        assert!(joined.contains("保留 <br> 字面值"), "code <br> mangled:\n{joined}");
        // Explicit `<br>` breaks put the name, email, and italic note on distinct rows.
        assert!(
            rendered.iter().any(|l| l.contains("2. 名和 靖") && !l.contains("nawayawan")),
            "expected <br> line break after name:\n{joined}"
        );
        assert!(
            rendered
                .iter()
                .any(|l| l.contains("nawayawan@icloud.com") && !l.contains("35條對話")),
            "expected <br> line break after email:\n{joined}"
        );
        assert!(
            rendered.iter().any(|l| l.contains("(35條對話，最近至 2024-04)")),
            "expected clean italic+bold note:\n{joined}"
        );
    }

    #[test]
    fn nested_bold_and_italic_markers_do_not_leak_asterisks() {
        let cases = [
            ("**bold *italic***", "bold italic"),
            ("*italic **bold***", "italic bold"),
            ("***both***", "both"),
            ("*(count **2024-04**)*", "(count 2024-04)"),
        ];
        for (input, expected) in cases {
            let lines = render_markdown(input, 40);
            let rendered = plain_lines(&lines).join("");
            assert_eq!(rendered, expected, "failed for input: {input}");
        }
    }

    #[test]
    fn markdown_wrap_respects_no_line_start() {
        let lines = plain_lines(&render_markdown("你好世，界。", 6));
        assert_eq!(lines, vec!["你好", "世，", "界。"]);
        let lines = plain_lines(&render_markdown("- 一二三。", 6));
        assert!(lines.iter().all(|l| !l.trim_start().starts_with('。')), "{lines:?}");
        let lines = plain_lines(&render_markdown("> 一二三，四", 6));
        assert!(lines.iter().all(|l| !l.trim_start_matches("▎ ").starts_with('，')), "{lines:?}");
    }

    /// Rejoin wrapped rows the way drag-copy does.
    fn rejoin(rows: &[(String, WrapJoin)]) -> String {
        let mut out = String::new();
        for (i, (text, join)) in rows.iter().enumerate() {
            if i > 0 {
                match join {
                    WrapJoin::Newline => out.push('\n'),
                    WrapJoin::Direct => {}
                    WrapJoin::Space => out.push(' '),
                }
            }
            out.push_str(text);
        }
        out
    }

    fn texts(rows: &[(String, WrapJoin)]) -> Vec<&str> {
        rows.iter().map(|(t, _)| t.as_str()).collect()
    }

    #[test]
    fn english_word_wrap_keeps_words_whole_and_restores_spaces() {
        let rows = wrap_plain_words("the quick brown fox jumps", 10);
        assert_eq!(texts(&rows), vec!["the quick", "brown fox", "jumps"]);
        assert_eq!(rows[1].1, WrapJoin::Space);
        assert_eq!(rows[2].1, WrapJoin::Space);
        assert_eq!(rejoin(&rows), "the quick brown fox jumps");

        // Overflowing exactly on a space drops it and records `WrapJoin::Space`.
        let rows = wrap_plain_words("hello world", 5);
        assert_eq!(rows, vec![("hello".into(), WrapJoin::Newline), ("world".into(), WrapJoin::Space)]);

        // Runs of spaces are never collapsed: copy stays lossless.
        let input = "a  b  c  d  e";
        assert_eq!(rejoin(&wrap_plain_words(input, 4)), input);

        // Markdown prose uses the same rules and copy metadata.
        let lines = render_markdown_with_meta("the quick brown fox", 10);
        assert_eq!(plain_lines(&lines.iter().map(|m| m.line.clone()).collect::<Vec<_>>()), vec!["the quick", "brown fox"]);
        assert_eq!(lines[0].meta.wrap_join, WrapJoin::Newline);
        assert_eq!(lines[1].meta.wrap_join, WrapJoin::Space);
    }

    #[test]
    fn mixed_cjk_english_wrap_honors_line_start_and_end_rules() {
        let rows = wrap_plain_words("我們用Rust寫程式，很好。", 10);
        assert_eq!(texts(&rows), vec!["我們用Rust", "寫程式，很", "好。"]);
        assert!(rows[1..].iter().all(|(_, j)| *j == WrapJoin::Direct));
        assert_eq!(rejoin(&rows), "我們用Rust寫程式，很好。");

        // `no_line_start`: closing punctuation never begins a row.
        let rows = wrap_plain_words("你好世，界。", 6);
        assert_eq!(texts(&rows), vec!["你好", "世，", "界。"]);

        // `no_line_end`: opening punctuation moves down with the char it opens.
        let rows = wrap_plain_words("請看（設定）檔案", 6);
        assert_eq!(texts(&rows), vec!["請看", "（設", "定）檔", "案"]);
        assert!(rows.iter().all(|(t, _)| !t.ends_with('（')));

        // An English word next to CJK text is not split.
        let rows = wrap_plain_words("中文English", 8);
        assert_eq!(texts(&rows), vec!["中文", "English"]);
    }

    #[test]
    fn long_paths_and_flags_soft_break_after_slash_or_dash() {
        let rows = wrap_plain_words("edit src/tui/markdown.rs now", 12);
        assert_eq!(texts(&rows), vec!["edit src/", "tui/", "markdown.rs", "now"]);
        assert_eq!(rows[1].1, WrapJoin::Direct);
        assert_eq!(rows[2].1, WrapJoin::Direct);
        assert_eq!(rejoin(&rows), "edit src/tui/markdown.rs now");

        let rows = wrap_plain_words("git push --force-with-lease origin", 14);
        assert_eq!(texts(&rows), vec!["git push", "--force-with-", "lease origin"]);
        assert_eq!(rows[2].1, WrapJoin::Direct);

        // Never inside `://` or a leading `--`.
        let rows = wrap_plain_words("see https://example.com/aaaaaaaaaaaaaaaaaa ok", 12);
        assert!(rows.iter().all(|(t, _)| !t.ends_with("https:/") && t != "/"), "{rows:?}");
        assert_eq!(rejoin(&rows), "see https://example.com/aaaaaaaaaaaaaaaaaa ok");
    }

    #[test]
    fn overlong_token_falls_back_to_char_wrap_losslessly() {
        let rows = wrap_plain_words("abcdefghijklmnop", 5);
        assert_eq!(texts(&rows), vec!["abcde", "fghij", "klmno", "p"]);
        assert!(rows[1..].iter().all(|(_, j)| *j == WrapJoin::Direct));

        let rows = wrap_plain_words("ab 0123456789abcdef", 8);
        assert_eq!(texts(&rows), vec!["ab", "01234567", "89abcdef"]);
        assert_eq!(rejoin(&rows), "ab 0123456789abcdef");

        // A tail that would not fit on the (narrower) continuation row is not carried:
        // the row character-wraps instead.
        let units: Vec<(char, usize)> = "a bcdefghij".chars().map(|c| (c, 1)).collect();
        let rows = word_wrap_rows(&units, 10, 4, true);
        assert_eq!(
            rows,
            vec![
                WrapRow { start: 0, end: 10, join: WrapJoin::Newline },
                WrapRow { start: 10, end: 11, join: WrapJoin::Direct },
            ]
        );

        // Width 1 with wide chars and tiny widths never panic or drop text (an overflowing
        // space at the very end of a line is trailing whitespace and may be elided).
        for w in 0..6 {
            for s in ["你好，世界。", "a-b/c d", "x", "", "  ", "(（a）)"] {
                assert_eq!(rejoin(&wrap_plain_words(s, w)).trim_end(), s.trim_end(), "{s:?} @{w}");
            }
        }
    }

    #[test]
    fn wrapped_rows_fit_width_and_round_trip() {
        let samples = [
            "The quick brown fox jumps over the lazy dog, then runs to src/tui/render.rs.",
            "混合 English 與中文的句子，包含「引號」和（括號）。Also --some-long-flag here!",
            "https://example.com/a/b/c?d=e-f-g plus 一二三四五六七八九十",
        ];
        for s in samples {
            for w in 4..30 {
                let rows = wrap_plain_words(s, w);
                assert_eq!(rejoin(&rows), s, "@{w}");
                for (i, (t, _)) in rows.iter().enumerate() {
                    assert!(t.width() <= w, "{t:?} wider than {w}");
                    if i > 0 {
                        let c = t.chars().next().unwrap();
                        assert!(!is_no_line_start(c) || t.chars().all(is_no_line_start), "{t:?} @{w}");
                    }
                }
            }
        }
    }

    #[test]
    fn styled_word_crossing_wrap_keeps_its_style() {
        let lines = render_markdown_with_meta("hello **bold world** end", 12);
        assert_eq!(lines.len(), 2);
        let bold = Style::default().add_modifier(Modifier::BOLD);
        let row0: Vec<(&str, bool)> = lines[0]
            .line
            .spans
            .iter()
            .map(|s| (s.content.as_ref(), s.style == bold))
            .collect();
        assert_eq!(row0, vec![("hello ", false), ("bold", true)]);
        let row1: Vec<(&str, bool)> = lines[1]
            .line
            .spans
            .iter()
            .map(|s| (s.content.as_ref(), s.style == bold))
            .collect();
        assert_eq!(row1, vec![("world", true), (" end", false)]);
        assert_eq!(lines[1].meta.wrap_join, WrapJoin::Space);
    }

    #[test]
    fn fenced_code_blocks_still_character_wrap() {
        let lines = render_markdown_with_meta("```\nabc defghij\n```", 7);
        let rendered = plain_lines(&lines.iter().map(|m| m.line.clone()).collect::<Vec<_>>());
        assert_eq!(rendered[1..], ["│ abc d", "│ efghi", "│ j"]);
        assert_eq!(lines[2].meta.wrap_join, WrapJoin::Direct);
        assert_eq!(wrap_plain("abc defghij", 5), vec!["abc d", "efghi", "j"]);
    }
}
