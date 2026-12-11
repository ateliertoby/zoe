//! Lightweight, zero-extra-dependency terminal Markdown renderer for assistant output.
//!
//! Renders headings, fenced code blocks, CJK-aware wrapped/aligned tables, bullet/numbered lists
//! with hanging indents, blockquotes, horizontal rules, and inline styles (`**bold**`, `*italic*`,
//! `` `code` ``, `[label](url)`, LaTeX math) into `ratatui::text::Line<'static>`. Safe for partial
//! streaming chunks (unclosed fences or inline delimiters fall back cleanly to literal text).

use super::math;
use super::state::{RowCopyMeta, WrapJoin, display_cols, viewport_cols};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use std::collections::HashMap;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

const MATH_COLOR: Color = Color::LightCyan;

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
#[cfg_attr(not(test), allow(dead_code))]
pub fn render_markdown_with_meta(text: &str, width: usize) -> Vec<MarkdownLine> {
    let pan_x = HashMap::new();
    render_markdown_with_code_pan(text, width, CodeView { block_idx: 0, pan_x: &pan_x, selected: None })
}

/// How the fenced code blocks of one conversation block are shown. Code blocks are identified
/// by `(block_idx, code_idx)`, `code_idx` counting the fences within the block.
#[derive(Clone, Copy)]
pub struct CodeView<'a> {
    pub block_idx: usize,
    /// First visible column of each code block shown unwrapped; the others are wrapped.
    pub pan_x: &'a HashMap<(usize, usize), usize>,
    /// Code block selected in Browse mode.
    pub selected: Option<(usize, usize)>,
}

/// [`render_markdown_with_meta`] with some code blocks unwrapped and panned.
pub fn render_markdown_with_code_pan(
    text: &str,
    width: usize,
    code: CodeView<'_>,
) -> Vec<MarkdownLine> {
    let mut code_idx = 0usize;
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
            let id = (code.block_idx, code_idx);
            code_idx += 1;
            let pan_x = code.pan_x.get(&id).copied();
            let selected = code.selected == Some(id);
            render_code_block(&code_lines, lang, width, id, pan_x, selected, &mut out);
            continue;
        }

        // 2. Display math block ($$...$$ or \[...\]); an unclosed one stays literal text.
        if let Some((body, tail, consumed)) = parse_display_math(&raw_lines[i..]) {
            render_math_block(&body, &tail, width, &mut out);
            i += consumed;
            continue;
        }

        // 3. Markdown table (header row + separator row `| --- | --- |`)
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

        // 4. Horizontal rule (---, ***, ___)
        if is_horizontal_rule(trimmed) {
            let rule_w = width.min(60);
            out.push(MarkdownLine::plain(Line::from(Span::styled(
                "─".repeat(rule_w),
                Style::default().fg(Color::DarkGray),
            ))));
            i += 1;
            continue;
        }

        // 5. ATX Heading (# .. ######)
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
                        ..RowCopyMeta::default()
                    },
                });
            }
            i += 1;
            continue;
        }

        // 6. Blockquote (> ...)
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
                        ..RowCopyMeta::default()
                    },
                });
            }
            i += 1;
            continue;
        }

        // 7. Bullet or ordered list item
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
                        ..RowCopyMeta::default()
                    },
                });
            }
            i += 1;
            continue;
        }

        // 8. Regular paragraph line with inline markdown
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
                    ..RowCopyMeta::default()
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
    id: (usize, usize),
    pan_x: Option<usize>,
    selected: bool,
    out: &mut Vec<MarkdownLine>,
) {
    let border = Style::default().fg(Color::DarkGray);
    let raw_payload = if code_lines.is_empty() {
        None
    } else {
        Some(code_lines.join("\n"))
    };

    let inner_w = width.saturating_sub(2).max(1);
    let any_overflow = code_lines.iter().any(|l| l.width() > inner_w);
    // Unwrapped display lines and the clamped pan offset.
    let panned = pan_x.map(|x| {
        let lines: Vec<String> = code_lines.iter().map(|l| pan_line(l)).collect();
        let widest = lines.iter().map(|l| display_cols(l)).max().unwrap_or(0);
        (lines, x.min(widest.saturating_sub(pan_body_width(width))))
    });

    if !lang.is_empty() || raw_payload.is_some() {
        let mut hdr = vec![Span::styled("┌─ ", border)];
        let mut run_col_range = None;
        let mut view_col_range = None;
        if !lang.is_empty() {
            hdr.push(Span::styled(lang.to_string(), Style::default().fg(Color::Cyan)));
            if raw_payload.is_some() {
                hdr.push(Span::raw("  "));
            }
        }
        if raw_payload.is_some() {
            let mut has_btn = false;
            let mut push_button = |label: &'static str, style: Style| {
                if has_btn {
                    hdr.push(Span::raw("  "));
                }
                has_btn = true;
                let start: usize = hdr.iter().map(|s| s.content.width()).sum();
                hdr.push(Span::styled(label, style));
                Some((start as u16, (start + label.width() - 1) as u16))
            };
            // Inside-to-outside order: in-block view (`[wide]`/`[wrap]`) -> `[copy]` -> `[run]`.
            if panned.is_some() {
                view_col_range = push_button(
                    "[wrap]",
                    Style::default().fg(Color::Cyan).add_modifier(Modifier::DIM),
                );
            } else if any_overflow {
                view_col_range = push_button("[wide]", Style::default().fg(Color::DarkGray));
            }
            push_button(
                "[copy]",
                Style::default().fg(Color::Yellow).add_modifier(Modifier::DIM),
            );
            if is_shell_lang(lang) {
                run_col_range = push_button(
                    "[run]",
                    Style::default().fg(Color::Green).add_modifier(Modifier::DIM),
                );
            }
            if let Some((_, x)) = &panned
                && (any_overflow || *x > 0)
            {
                hdr.push(Span::styled(
                    format!("  col {}", x + 1),
                    Style::default().fg(Color::DarkGray),
                ));
            }
        }
        if selected {
            let highlight = Style::default()
                .fg(Color::Black)
                .bg(Color::Yellow)
                .add_modifier(Modifier::BOLD);
            hdr.iter_mut().for_each(|s| s.style = highlight);
        }
        out.push(MarkdownLine {
            line: Line::from(hdr),
            meta: RowCopyMeta {
                gutter_cols: 0,
                wrap_join: WrapJoin::Newline,
                copy_payload: raw_payload,
                skip_copy: false,
                run_col_range,
                view_col_range,
                code_block_id: Some(id),
                ..RowCopyMeta::default()
            },
        });
    }

    let code_style = Style::default().fg(Color::Gray);
    if let Some((lines, x)) = panned {
        let body_w = pan_body_width(width);
        for line in &lines {
            let line_w = display_cols(line);
            // The indicators sit in the gutter and the reserved last column, never over code.
            let left = if x > 0 && line_w > 0 { "◀" } else { " " };
            let mut spans = vec![
                Span::styled("│", border),
                Span::styled(left, border),
                Span::styled(viewport_cols(line, x, body_w), code_style),
            ];
            let clipped = line_w > x + body_w;
            if clipped {
                spans.push(Span::styled("▶", border));
            }
            out.push(MarkdownLine {
                line: Line::from(spans),
                meta: RowCopyMeta {
                    gutter_cols: 2,
                    tail_cols: usize::from(clipped),
                    code_block_id: Some(id),
                    ..RowCopyMeta::default()
                },
            });
        }
        return;
    }

    let is_text = lang.is_empty()
        || lang.eq_ignore_ascii_case("text")
        || lang.eq_ignore_ascii_case("txt");
    for raw in code_lines {
        let compacted = (is_text && raw.width() > inner_w)
            .then(|| compact_comment_gap(raw))
            .flatten();
        let text = compacted.as_deref().unwrap_or(raw);
        let cont_prefix = code_cont_prefix(text, inner_w);
        let cont_w = inner_w.saturating_sub(cont_prefix.width());
        for (idx, (chunk, wrap_join)) in
            wrap_code_line(text, inner_w, cont_w).into_iter().enumerate()
        {
            let mut spans = vec![Span::styled("│ ", border)];
            let mut gutter_cols = 2;
            if idx > 0 {
                gutter_cols += cont_prefix.width();
                spans.push(Span::styled(
                    cont_prefix.clone(),
                    Style::default().fg(Color::DarkGray),
                ));
            }
            spans.push(Span::styled(chunk, code_style));
            out.push(MarkdownLine {
                line: Line::from(spans),
                meta: RowCopyMeta {
                    gutter_cols,
                    wrap_join,
                    code_block_id: Some(id),
                    ..RowCopyMeta::default()
                },
            });
        }
    }
}

/// Code columns visible per unwrapped row: all but the `│◀` gutter and the `▶` column.
fn pan_body_width(width: usize) -> usize {
    width.saturating_sub(3).max(1)
}

/// Display form of an unwrapped code line: tabs expanded, control chars dropped.
fn pan_line(line: &str) -> String {
    super::render::expand_tabs(line).replace(char::is_control, "")
}

/// Largest useful pan offset of `code` rendered unwrapped at `width`.
pub fn max_code_pan(code: &str, width: usize) -> usize {
    let widest = code.split('\n').map(|l| display_cols(&pan_line(l))).max().unwrap_or(0);
    widest.saturating_sub(pan_body_width(width))
}

/// Length in chars of a code line's leading indentation and tree guides (`│   ├── `).
fn code_prefix_len(line: &str) -> usize {
    let is_prefix = |c: char| matches!(c, ' ' | '\t' | '│' | '|' | '├' | '└' | '╰' | '─');
    line.chars().take_while(|&c| is_prefix(c)).count()
}

/// Collapse the first run of 3+ alignment spaces before a trailing `#` comment to two spaces.
/// Display only. Indentation before a line that is itself a comment is kept.
fn compact_comment_gap(line: &str) -> Option<String> {
    let prefix: usize = line.chars().take(code_prefix_len(line)).map(char::len_utf8).sum();
    line.match_indices("   #").find_map(|(at, _)| {
        let head = line[..at].trim_end_matches(' ');
        (head.len() > prefix).then(|| format!("{head}  {}", &line[at + 3..]))
    })
}

/// Decorative lead-in of a code line's continuation rows: its indentation and tree guides
/// (capped so narrow windows keep room for text), then `↳ `.
fn code_cont_prefix(line: &str, inner_w: usize) -> String {
    // The marker plus one wide char must fit.
    if inner_w < 4 {
        return String::new();
    }
    let cap = (inner_w / 3).min(12).min(inner_w - 4);
    let mut out: String = line
        .chars()
        .take(code_prefix_len(line))
        .filter(|&c| c != '\t')
        .take(cap)
        .map(|c| match c {
            '│' | '├' => '│',
            '|' => '|',
            _ => ' ',
        })
        .collect();
    out.push_str("↳ ");
    out
}

/// Whether a code line may break between `a` and `b` (`prev` is the char before `a`).
fn is_code_break(prev: Option<char>, a: char, b: char) -> bool {
    let is_space = |c: char| matches!(c, ' ' | '\t');
    if is_space(b) {
        return false;
    }
    if is_space(a) {
        return true;
    }
    if is_no_line_start(b) || is_no_line_end(a) {
        return false;
    }
    if is_cjk_breakable(a) || is_cjk_breakable(b) {
        return true;
    }
    match a {
        ',' | ';' => true,
        // Inside a path (`src/|tui`), but not `//`, `://`, `</` or a leading `/`.
        '/' => b != '/' && prev.is_some_and(|p| !is_space(p) && !matches!(p, '/' | '<')),
        _ => false,
    }
}

/// Word-aware wrap of one code line. Never breaks inside the leading indentation, and only
/// splits a token that is itself wider than `cont_w`.
///
/// A single space at a break is elided (`WrapJoin::Space`). A longer run stays at the end of
/// its row, where it may hang (clipped) past the width, so drag-copy stays lossless.
fn wrap_code_line(line: &str, first_w: usize, cont_w: usize) -> Vec<(String, WrapJoin)> {
    let chars: Vec<char> = line.chars().collect();
    let width_of = |cs: &[char]| cs.iter().map(|c| c.width().unwrap_or(0)).sum::<usize>();
    let prefix_len = code_prefix_len(line);
    let mut rows: Vec<(String, WrapJoin)> = Vec::new();
    let mut start = 0usize;
    let mut join = WrapJoin::Newline;
    loop {
        let limit = if rows.is_empty() { first_w } else { cont_w };
        // First char that overflows this row.
        let mut i = start;
        let mut w = 0usize;
        while let Some(c) = chars.get(i) {
            w += c.width().unwrap_or(0);
            if w > limit && i > start {
                break;
            }
            i += 1;
        }
        if chars[i..].iter().all(|&c| c == ' ') {
            rows.push((chars[start..].iter().collect(), join));
            return rows;
        }

        let floor = start.max(prefix_len);
        let k = if chars[i] == ' ' && i > floor {
            i + chars[i..].iter().take_while(|&&c| c == ' ').count()
        } else {
            (floor + 1..=i)
                .rev()
                .find(|&k| {
                    let prev = (k >= start + 2).then(|| chars[k - 2]);
                    is_code_break(prev, chars[k - 1], chars[k])
                })
                .filter(|&k| width_of(&chars[k..=i]) <= cont_w)
                .unwrap_or(i)
        };
        let spaces = chars[start..k].iter().rev().take_while(|&&c| c == ' ').count();
        let (end, next_join) = if spaces == 1 && k > start + 1 {
            (k - 1, WrapJoin::Space)
        } else {
            (k, WrapJoin::Direct)
        };
        rows.push((chars[start..end].iter().collect(), join));
        start = k;
        join = next_join;
    }
}

/// Byte offset of the first unescaped `close` delimiter (`$$`, `\]` or `\)`) in `s`.
fn find_math_close(s: &str, close: &str) -> Option<usize> {
    let mut j = 0usize;
    while j < s.len() {
        if s[j..].starts_with(close) {
            return Some(j);
        }
        if s.as_bytes()[j] == b'\\' {
            j += 1;
        }
        j += s[j..].chars().next().map_or(1, char::len_utf8);
    }
    None
}

/// Recognize a closed display math block starting at `lines[0]`, returning its raw LaTeX body,
/// any punctuation trailing the closer, and the number of source lines consumed.
///
/// A block cannot span a fenced code block, or a blank line other than directly inside its
/// delimiters, so a stray opener never swallows the paragraphs that follow it.
fn parse_display_math(lines: &[&str]) -> Option<(String, String, usize)> {
    let first = lines.first()?.trim();
    let (first, close) = if let Some(rest) = first.strip_prefix("$$") {
        (rest, "$$")
    } else {
        (first.strip_prefix("\\[")?, "\\]")
    };

    let mut body: Vec<&str> = Vec::new();
    for (idx, raw) in lines.iter().enumerate() {
        let line = if idx == 0 { first } else { raw.trim() };
        if let Some(end) = find_math_close(line, close) {
            // Only sentence punctuation may trail the closer; prose makes it inline math.
            let tail = line[end + close.len()..].trim();
            if !matches!(tail, "" | "." | "," | ";" | ":" | "。" | "，" | "；" | "：") {
                return None;
            }
            body.push(&line[..end]);
            let body = body.join("\n").trim().to_string();
            return (!body.is_empty()).then(|| (body, tail.to_string(), idx + 1));
        }
        if idx > 0 {
            if parse_fence_open(line).is_some() {
                return None;
            }
            let has_body = body.iter().any(|l| !l.trim().is_empty());
            let closes_next = || {
                let next = lines[idx + 1..].iter().find(|l| !l.trim().is_empty());
                next.is_some_and(|l| l.trim().starts_with(close))
            };
            if line.is_empty() && has_body && !closes_next() {
                return None;
            }
        }
        body.push(if idx == 0 { line } else { *raw });
    }
    None
}

fn render_math_block(body: &str, tail: &str, width: usize, out: &mut Vec<MarkdownLine>) {
    let border = Style::default().fg(Color::DarkGray);
    out.push(MarkdownLine {
        line: Line::from(vec![
            Span::styled("┌─ ", border),
            Span::styled("math", Style::default().fg(Color::Cyan)),
            Span::raw("  "),
            Span::styled(
                "[copy]",
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::DIM),
            ),
        ]),
        meta: RowCopyMeta {
            copy_payload: Some(body.to_string()),
            ..RowCopyMeta::default()
        },
    });

    let inner_w = width.saturating_sub(2).max(1);
    let style = Style::default().fg(MATH_COLOR);
    if let Some(rows) = math::render_math_display(&format!("{body}{tail}"), style, inner_w) {
        for spans in rows {
            let mut row = vec![Span::styled("│ ", border)];
            row.extend(spans);
            out.push(MarkdownLine {
                line: Line::from(row),
                meta: RowCopyMeta {
                    gutter_cols: 2,
                    ..RowCopyMeta::default()
                },
            });
        }
        return;
    }
    let mut spans = math::render_math_spans(body, style);
    spans.push(Span::styled(tail.to_string(), style));
    for (wrapped, wrap_join) in wrap_spans_by(&spans, inner_w, inner_w, math::is_math_break) {
        let mut row = vec![Span::styled("│ ", border)];
        row.extend(wrapped);
        out.push(MarkdownLine {
            line: Line::from(row),
            meta: RowCopyMeta {
                gutter_cols: 2,
                wrap_join,
                ..RowCopyMeta::default()
            },
        });
    }
}

/// Match inline math opening at byte `start`, returning its LaTeX and the offset past the
/// closing delimiter.
fn parse_inline_math(text: &str, start: usize) -> Option<(&str, usize)> {
    let rest = &text[start..];
    if rest.starts_with("\\(") || rest.starts_with("\\[") || rest.starts_with("$$") {
        let close = match &rest[..2] {
            "\\(" => "\\)",
            "\\[" => "\\]",
            dollars => dollars,
        };
        let inner = &rest[2..2 + find_math_close(&rest[2..], close)?];
        if inner.trim().is_empty() || inner.contains('`') {
            return None;
        }
        // Mid-line `\[x\]` may be escaped brackets and `$$` a shell PID, so ask for evidence.
        let mathy = inner.contains(['\\', '^', '_']);
        let ok = match close {
            "\\)" => true,
            "\\]" => mathy || inner.contains('='),
            _ => mathy || inner.trim() == inner,
        };
        return ok.then_some((inner, start + 2 + inner.len() + 2));
    }

    // `$...$`
    let rest = rest.strip_prefix('$')?;
    if rest.starts_with(char::is_whitespace) {
        return None;
    }
    let bytes = rest.as_bytes();
    let mut nest = 0usize;
    let mut j = 0usize;
    let end = loop {
        match *bytes.get(j)? {
            b'\\' => j += 1,
            b'{' => nest += 1,
            b'}' => nest = nest.checked_sub(1)?,
            b'`' | b'\n' => return None,
            b'$' if nest == 0 => break j,
            _ => {}
        }
        j += rest.get(j..)?.chars().next()?.len_utf8();
    };
    let inner = &rest[..end];
    if inner.is_empty()
        || inner.ends_with(char::is_whitespace)
        || looks_like_prose_dollars(inner, rest[end + 1..].chars().next())
    {
        return None;
    }
    Some((inner, start + 1 + end + 1))
}

/// Whether `$inner$` followed by `next` is really currency, shell variables, or prose.
fn looks_like_prose_dollars(inner: &str, next: Option<char>) -> bool {
    let first = inner.chars().next().unwrap_or(' ');
    if inner.contains("**") || next.is_some_and(|c| c.is_ascii_digit() || c == '$') {
        return true;
    }
    // `$PATH:$HOME`, `${A}/${B}`, `$(a):$(b)`
    let ident_len = inner
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .count();
    if next.is_some_and(|c| c.is_ascii_alphabetic() || c == '_') && ident_len >= 2
        || matches!(first, '(' | '{') && next == Some(first)
    {
        return true;
    }
    // `$5 (or 5$)`: an amount followed by words rather than math.
    first.is_ascii_digit()
        && inner.contains(' ')
        && !inner.contains(['\\', '^', '_', '='])
        && (inner.chars().any(is_cjk_breakable)
            || inner
                .split(|c: char| !c.is_alphabetic())
                .any(|word| word.len() >= 2))
}

/// End offset of a code span, escaped `\$`, or math span at `j`, whose contents must not be
/// scanned for emphasis markers.
fn skip_verbatim(text: &str, j: usize) -> Option<usize> {
    match text.as_bytes()[j] {
        b'`' => text[j + 1..].find('`').map(|rel| j + 1 + rel + 1),
        b'\\' if text[j..].starts_with("\\$") => Some(j + 2),
        b'$' | b'\\' => parse_inline_math(text, j).map(|(_, end)| end),
        _ => None,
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

/// Parse inline markdown (`**bold**`, `*italic*`, `` `code` ``, `[label](url)`, `$math$`) into
/// styled spans.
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

        // Escaped dollar: \$
        if text[i..].starts_with("\\$") {
            buf.push('$');
            i += 2;
            continue;
        }

        // Inline math: $...$, \(...\), and mid-line $$...$$ / \[...\]
        if matches!(bytes[i], b'$' | b'\\') {
            if let Some((inner, next_i)) = parse_inline_math(text, i) {
                flush(&mut buf, &mut spans);
                let style = if base.fg.is_some() { base } else { base.fg(MATH_COLOR) };
                for mut span in math::render_math_spans(inner, style) {
                    // Inline math stays on its line: rows read as `[1  2; 3  4]`.
                    if span.content.contains('\n') {
                        span.content = span.content.replace('\n', "; ").into();
                    }
                    spans.push(span);
                }
                i = next_i;
                continue;
            }
            // An unmatched `$$` is literal as a unit, never half of a `$...$` span.
            if text[i..].starts_with("$$") {
                buf.push_str("$$");
                i += 2;
                continue;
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
        if let Some(end) = skip_verbatim(rest, j) {
            j = end;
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
        if let Some(end) = skip_verbatim(rest, j) {
            j = end;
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
        if let Some(end) = skip_verbatim(rest, j) {
            j = end;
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
    word_wrap_rows_by(units, first_width, cont_width, elide_spaces, is_break_between)
}

/// Break rule `(prev, a, b)`: whether a line may break between `a` and `b`.
type BreakRule = fn(Option<char>, char, char) -> bool;

/// `word_wrap_rows` with a custom break rule.
fn word_wrap_rows_by(
    units: &[(char, usize)],
    first_width: usize,
    cont_width: usize,
    elide_spaces: bool,
    can_break: BreakRule,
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
                let k = word_break_at(units, start, i, cont_width, can_break).unwrap_or_else(|| {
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
fn word_break_at(
    units: &[(char, usize)],
    start: usize,
    i: usize,
    cont_width: usize,
    can_break: BreakRule,
) -> Option<usize> {
    for k in (start + 1..=i).rev() {
        let prev = (k >= start + 2).then(|| units[k - 2].0);
        if can_break(prev, units[k - 1].0, units[k].0) {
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
    wrap_spans_by(spans, first_width, cont_width, is_break_between)
}

fn wrap_spans_by(
    spans: &[Span<'static>],
    first_width: usize,
    cont_width: usize,
    can_break: BreakRule,
) -> Vec<(Vec<Span<'static>>, WrapJoin)> {
    let chars: Vec<(char, Style)> = spans
        .iter()
        .flat_map(|span| span.content.chars().map(move |c| (c, span.style)))
        .collect();
    let units: Vec<(char, usize)> = chars
        .iter()
        .map(|&(c, _)| (c, c.width().unwrap_or(0)))
        .collect();

    word_wrap_rows_by(&units, first_width, cont_width, true, can_break)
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
        // Header row has `[wide]`, `[copy]` (the first line overflows) and the exact raw payload without borders or wrap breaks.
        let hdr: String = lines[0].line.spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(hdr, "┌─ [wide]  [copy]");
        assert_eq!(
            lines[0].meta.copy_payload.as_deref(),
            Some("xxxxxxxxxxx.json\necho ok")
        );

        // First logical code line wraps at width 15 - 2 = 13: "xxxxxxxxxxx.j" + "son".
        assert_eq!(lines[1].meta.gutter_cols, 2);
        assert_eq!(lines[1].meta.wrap_join, WrapJoin::Newline);
        // The continuation's `↳ ` is part of the stripped gutter.
        assert_eq!(lines[2].meta.gutter_cols, 4);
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
    fn fenced_code_blocks_word_wrap_and_split_only_overlong_tokens() {
        let lines = render_markdown_with_meta("```\nabc defghij\n```", 7);
        let rendered = plain_lines(&lines.iter().map(|m| m.line.clone()).collect::<Vec<_>>());
        assert_eq!(rendered[1..], ["│ abc", "│ ↳ def", "│ ↳ ghi", "│ ↳ j"]);
        assert_eq!(lines[2].meta.wrap_join, WrapJoin::Space);
        assert_eq!(lines[3].meta.wrap_join, WrapJoin::Direct);
        assert_eq!(wrap_plain("abc defghij", 5), vec!["abc d", "efghi", "j"]);
    }

    const TREE: &str = "example.com/\n\
├── content/\n\
│   ├── work/               # alpha.md, projects.md, zoe.md\n\
│   └── about.md            # frontmatter 與 中文說明，很長\n\
└── layouts/                # masthead, footer, frontmatter";

    /// Code text of every logical line as drag-copy would rebuild it.
    fn rejoin_code(lines: &[MarkdownLine]) -> String {
        let rows: Vec<(String, WrapJoin)> = lines
            .iter()
            .map(|l| {
                let text: String = l.line.spans.iter().map(|s| s.content.as_ref()).collect();
                let body = crate::tui::state::slice_by_display_cols(&text, l.meta.gutter_cols, usize::MAX);
                (body, l.meta.wrap_join)
            })
            .collect();
        rejoin(&rows).trim_start_matches('\n').to_string()
    }

    #[test]
    fn narrow_ascii_tree_wraps_readably() {
        let src = format!("```text\n{TREE}\n```");
        let lines = render_markdown_with_meta(&src, 36);
        let rendered = plain_lines(&lines.iter().map(|m| m.line.clone()).collect::<Vec<_>>());
        let trimmed: Vec<&str> = rendered.iter().map(|r| r.trim_end()).collect();
        assert_eq!(
            trimmed[..6],
            [
                "┌─ text  [wide]  [copy]",
                "│ example.com/",
                "│ ├── content/",
                "│ │   ├── work/  # alpha.md,",
                "│ │   │   ↳ projects.md, zoe.md",
                "│ │   └── about.md  # frontmatter 與",
            ]
        );
        assert_eq!(lines[4].meta.gutter_cols, 2 + 8 + 2);
        assert_eq!(lines[4].meta.wrap_join, WrapJoin::Space);
        let marker = &lines[4].line.spans[1];
        assert_eq!((marker.content.as_ref(), marker.style.fg), ("│   │   ↳ ", Some(Color::DarkGray)));

        for width in 1..90 {
            let lines = render_markdown_with_meta(&src, width);
            let rendered = plain_lines(&lines.iter().map(|m| m.line.clone()).collect::<Vec<_>>());
            assert_eq!(lines[0].meta.copy_payload.as_deref(), Some(TREE));
            let inner = width.saturating_sub(2).max(1);
            let overflow = TREE.lines().any(|l| l.width() > inner);
            assert_eq!(lines[0].meta.view_col_range.is_some(), overflow, "@{width}");
            assert_eq!(rendered[0].contains("[wide]"), overflow, "@{width}");
            assert!(lines[1..].iter().all(|l| l.meta.view_col_range.is_none()));
            if width >= 4 {
                assert!(rendered[1..].iter().all(|r| r.trim_end().width() <= width), "@{width} {rendered:#?}");
            }
            if width >= 26 {
                for word in ["alpha.md", "projects.md", "zoe.md", "frontmatter", "masthead"] {
                    assert!(rendered.iter().any(|r| r.contains(word)), "{word} @{width} {rendered:#?}");
                }
            }
            // Drag-copy rebuilds each line, modulo the compacted comment gap.
            let squeeze = |s: &str| s.split(' ').filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ");
            assert_eq!(squeeze(&rejoin_code(&lines[1..])), squeeze(TREE), "@{width}");
        }
    }

    #[test]
    fn wide_button_follows_run_and_only_text_blocks_compact_gaps() {
        let long = "cargo run      # comment padded out";
        let lines = render_markdown_with_meta(&format!("```bash\n{long}\n```"), 24);
        let hdr: String = lines[0].line.spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(hdr, "┌─ bash  [wide]  [copy]  [run]");
        assert_eq!(lines[0].meta.view_col_range, Some((9, 14)));
        assert_eq!(lines[0].meta.run_col_range, Some((25, 29)));
        assert_eq!(rejoin_code(&lines[1..]), long);

        assert_eq!(compact_comment_gap("a/     # x   # y").as_deref(), Some("a/  # x   # y"));
        assert_eq!(compact_comment_gap("a/  # x"), None);
        assert_eq!(compact_comment_gap("│       # whole-line comment"), None);
    }

    #[test]
    fn unwrapped_code_pans_cjk_on_exact_columns() {
        // 1 + 2 * 30 columns: wide chars straddle an edge at every other offset.
        let md = format!("```text\na{}\n\n{}\n```", "中".repeat(30), "0123456789".repeat(6));
        let render = |width: usize, x: usize| {
            let pan_x = HashMap::from([((0, 0), x)]);
            let code = CodeView { block_idx: 0, pan_x: &pan_x, selected: None };
            render_markdown_with_code_pan(&md, width, code)
        };
        let max = 61 - 17;
        for x in 0..=max + 5 {
            let lines = render(20, x);
            let x = x.min(max);
            let rows = plain_lines(&lines.iter().map(|m| m.line.clone()).collect::<Vec<_>>());
            assert_eq!(rows.len(), 4);
            assert!(rows[0].ends_with(&format!("[wrap]  [copy]  col {}", x + 1)), "{}", rows[0]);
            assert!(rows[1..].iter().all(|r| r.width() <= 20), "{rows:#?}");
            let arrow = |on: bool, s| if on { s } else { "" };
            assert_eq!(rows[1].starts_with("│◀"), x > 0);
            assert_eq!(rows[1].ends_with('▶'), x < max);
            assert_eq!(rows[2].trim_end(), "│", "blank lines get no indicator");
            let digits = &"0123456789".repeat(6)[x..(x + 17).min(60)];
            let left = if x > 0 { "◀" } else { " " };
            assert_eq!(rows[3], format!("│{left}{digits}{}", arrow(60 > x + 17, "▶")));
            for l in &lines {
                assert_eq!(l.meta.code_block_id, Some((0, 0)));
            }
        }
        for width in 1..8 {
            render(width, 3);
        }
    }

    #[test]
    fn code_wrap_is_lossless_and_never_panics() {
        for s in [
            "",
            "          ",
            "    let x = foo(a,b,c);  // trailing   run   of   spaces   ",
            "\t\tif err != nil { return fmt.Errorf(\"x: %w\", err) }",
            "curl https://example.com/aaaaaaaaaaaaaaaaaaaa/bbbb | sh",
            "│   │   │   ├── 中文檔名.md    # 說明，測試。e\u{301}👨‍👩‍👧",
            "────────────────────────",
        ] {
            for w in 1..40 {
                assert_eq!(rejoin(&wrap_code_line(s, w, w.saturating_sub(2))), s, "{s:?} @{w}");
                render_markdown_with_meta(&format!("```\n{s}\n```"), w);
            }
        }
    }

    const SCREENSHOT: &str = r"I_{\text{jpeg}} = \text{JPEG}_{4:2:0}\Big(\text{sRGB}\big(\text{Clip}\big(\mathbf{M}_{\text{CCM}}[\mathbf{A} + \mathbf{D}(y) \odot S(x,y)]\big)\big)\Big)";

    fn md(text: &str) -> Vec<String> {
        plain_lines(&render_markdown(text, 200))
    }

    #[test]
    fn display_math_renders_block_with_raw_copy_payload() {
        let lines = render_markdown_with_meta(&format!("before\n$${SCREENSHOT}$$\nafter"), 80);
        let text = plain_lines(&lines.iter().map(|m| m.line.clone()).collect::<Vec<_>>());
        assert_eq!(
            text,
            [
                "before",
                "┌─ math  [copy]",
                "│ I_jpeg = JPEG₄:₂:₀(sRGB(Clip(M_CCM[A + D(y) ⊙ S(x,y)])))",
                "after",
            ]
        );
        assert_eq!(lines[1].meta.copy_payload.as_deref(), Some(SCREENSHOT));
        assert_eq!(lines[2].meta.gutter_cols, 2);
        let bold: Vec<&str> = lines[2]
            .line
            .spans
            .iter()
            .filter(|s| s.style.add_modifier.contains(Modifier::BOLD))
            .map(|s| s.content.as_ref())
            .collect();
        assert_eq!(bold, ["M", "A", "D"]);
    }

    #[test]
    fn display_math_wraps_between_tokens_and_rejoins() {
        let full = "I_jpeg = JPEG₄:₂:₀(sRGB(Clip(M_CCM[A + D(y) ⊙ S(x,y)])))";
        for width in 14..70 {
            let lines = render_markdown_with_meta(&format!("$${SCREENSHOT}$$"), width);
            let rows: Vec<(String, WrapJoin)> = lines[1..]
                .iter()
                .map(|m| {
                    let t: String = m.line.spans.iter().map(|s| s.content.as_ref()).collect();
                    assert!(t.width() <= width, "{t:?} @{width}");
                    (t.strip_prefix("│ ").unwrap().to_string(), m.meta.wrap_join)
                })
                .collect();
            assert_eq!(rejoin(&rows), full, "@{width}");
            for token in ["I_jpeg", "JPEG₄:₂:₀(", "sRGB(", "Clip(", "M_CCM["] {
                assert!(rows.iter().any(|(t, _)| t.contains(token)), "{token} split @{width}: {rows:?}");
            }
        }
        // Tiny widths degrade to character wrapping without panicking.
        for width in 0..14 {
            render_markdown(&format!("$${SCREENSHOT}$$"), width);
        }
    }

    #[test]
    fn display_math_delimiter_forms() {
        for src in [
            "$$E = mc^2$$",
            "  $$E = mc^2$$  ",
            "$$\nE = mc^2\n$$",
            "$$\n\nE = mc^2\n\n$$",
            "$$E =\nmc^2$$",
            "   $$\n   E = mc^2\n   $$",
            r"\[E = mc^2\]",
            "\\[\n  E = mc^2\n\\]",
        ] {
            assert_eq!(md(src), ["┌─ math  [copy]", "│ E = mc²"], "{src:?}");
        }
        assert_eq!(
            md("\\[\n\\begin{aligned}\na &= b \\\\\nc &= d\n\\end{aligned}\n\\]"),
            ["┌─ math  [copy]", "│ a = b", "│ c = d"]
        );
        let lines = render_markdown_with_meta("$$x^2$$.", 40);
        assert_eq!(lines[0].meta.copy_payload.as_deref(), Some("x^2"));
        assert_eq!(md("$$x^2$$."), ["┌─ math  [copy]", "│ x²."]);
        assert_eq!(md("$$a$$ and $$b$$ here"), ["a and b here"]);
        assert_eq!(md(r"- \[E = mc^2\]"), ["• E = mc²"]);
    }

    #[test]
    fn display_math_lays_out_in_2d_or_falls_back_to_wrapping() {
        let body = r"A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}";
        let src = format!("$${body}$$.");
        let lines = render_markdown_with_meta(&src, 40);
        let text: Vec<String> = lines.iter().map(|l| l.line.to_string()).collect();
        assert_eq!(text, ["┌─ math  [copy]", "│     ⎡ 1  2 ⎤", "│ A = ⎣ 3  4 ⎦."]);
        assert_eq!(lines[0].meta.copy_payload.as_deref(), Some(body));
        for l in &lines[1..] {
            assert_eq!((l.meta.gutter_cols, l.meta.wrap_join), (2, WrapJoin::Newline));
        }

        let narrow: Vec<String> =
            render_markdown_with_meta(&src, 12).iter().map(|l| l.line.to_string()).collect();
        assert_eq!(narrow, ["┌─ math  [copy]", "│ A = [1  2", "│ 3  4]."]);
    }

    #[test]
    fn unclosed_display_math_stays_literal_without_swallowing_text() {
        for src in [
            r"$$I_{\text{jpeg",
            "$$",
            "$$$$",
            "$$\n$$",
            "$$\nx^2 +",
            "\\[\nx^2",
            "$$ is the shell PID\n\nNext paragraph\n\n$$ again",
            r"$x +",
            r"\(x +",
            "$",
            "\\",
            "a \\",
        ] {
            assert_eq!(md(src), src.lines().collect::<Vec<_>>(), "{src:?}");
        }
        assert_eq!(
            md("$$\nx\n```\ny $$\n```\n$$"),
            ["$$", "x", "┌─ [copy]", "│ y $$", "$$"]
        );
        // Every streaming prefix renders, and keeps the text before the formula.
        let src = format!("前文 $x^2$ text\n\n$${SCREENSHOT}$$\n\n\\[a\\]\n尾 \\(b\\)");
        for (i, _) in src.char_indices() {
            let lines = render_markdown(&src[..i], 30);
            assert_eq!(lines.is_empty(), i == 0);
        }
    }

    #[test]
    fn inline_math_renders_in_prose() {
        for (src, want) in [
            ("電流 $V/R$ 及 $\\varepsilon$。", "電流 V/R 及 ε。"),
            (r"$R = 10 \text{ \Omega}$", "R = 10 Ω"),
            (r"需時 $4 \text{ 小時}$。", "需時 4 小時。"),
            (r"$4 \text{ for $x$ }$", "4 for x"),
            (r"\(F = ma\) holds", "F = ma holds"),
            (r"$5 and $x^2$", "$5 and x²"),
            (r"the $n$th and $I_0 + I_1$", "the nth and I₀ + I₁"),
            (r"**bold $a*b$ and $x^*$ end**", "bold a*b and x* end"),
            (r"$\begin{bmatrix}1\\2\end{bmatrix}$", "[1; 2]"),
        ] {
            assert_eq!(md(src), [want], "{src}");
        }
        let lines = render_markdown("a $x$", 20);
        assert_eq!(lines[0].spans[1].style.fg, Some(MATH_COLOR));
        // A base color (heading) wins over the math accent.
        let lines = render_markdown("# a $x$", 20);
        assert!(lines[0].spans.iter().all(|s| s.style.fg == Some(Color::Cyan)));
    }

    #[test]
    fn currency_shell_and_code_are_not_math() {
        for src in [
            "$50",
            "$5 to $10",
            "from $5-$10 or US$5/US$6",
            "$PATH and $HOME",
            "$PATH:$HOME and ${A}/${B} and $(a):$(b)",
            "$ 50 and 60$",
            "$5 (or 5$)",
            "kill $$ and echo $$",
            r"\[note\] escaped",
        ] {
            assert_eq!(md(src), [src], "{src}");
        }
        assert_eq!(md(r"\$100 and \$200"), ["$100 and $200"]);
        assert_eq!(md("**$x** and **$y**"), ["$x and $y"]);
        assert_eq!(md("use `$x^2$` and `\\(a\\)`"), ["use $x^2$ and \\(a\\)"]);
        assert_eq!(
            md("```\n$$x^2$$\n\\[y\\]\n```"),
            ["┌─ [copy]", "│ $$x^2$$", "│ \\[y\\]"]
        );
    }
}
