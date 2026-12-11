//! Conversation viewport: per-block render cache, turn rules and the held prompt.

use super::{
    INDENT, LEFT, RIGHT, STUB_LEN, expand_tabs, margin_span, truncate_with_ellipsis, wrap_prose,
};
use crate::tui::markdown::CodeView;
use crate::tui::state::{
    AppState, Block, BranchBadge, BrowseTarget, FocusMode, RowCopyMeta, WrapJoin,
};
use crate::tui::{markdown, tool_view};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block as RBlock, Borders, Paragraph};
use std::hash::{DefaultHasher, Hash, Hasher};
use unicode_width::UnicodeWidthStr;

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
    /// Pan and selection state of an `Assistant` block's code blocks.
    code_sig: u64,
    /// Fingerprint of a collapsed hook prompt's [`HookSummary`].
    hook_sig: u64,
}

/// What a `Block::User` row shows beyond the block itself.
#[derive(Clone, Copy, Default)]
struct TurnCtx<'a> {
    /// Absolute turn number.
    turn: usize,
    has_reply: bool,
    /// Highlighted by the rewind mode, as opposed to selected in Browse mode.
    is_rewind: bool,
    /// Set for a collapsed hook prompt.
    hook: Option<HookSummary<'a>>,
}

/// One-line digest of the output hidden by a collapsed hook turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct HookSummary<'a> {
    tool_count: usize,
    is_running: bool,
    /// First line of the last reply, else of the last notice.
    reply_preview: Option<&'a str>,
}

impl<'a> HookSummary<'a> {
    /// Digest of the turn started by the hook prompt `blocks[idx]`.
    fn new(blocks: &'a [Block], idx: usize, streaming: bool) -> Self {
        let rest = &blocks[idx + 1..];
        let len = rest.iter().position(Block::is_turn_boundary).unwrap_or(rest.len());
        let output = &rest[..len];
        let first_line = |text: &'a str| text.lines().map(str::trim).find(|l| !l.is_empty());
        let reply = output.iter().rev().find_map(|b| match b {
            Block::Assistant { text } => first_line(text),
            _ => None,
        });
        Self {
            tool_count: output.iter().filter(|b| matches!(b, Block::Tool { .. })).count(),
            is_running: streaming && len == rest.len(),
            reply_preview: reply,
        }
    }

    fn signature(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.hash(&mut h);
        h.finish()
    }

    /// `  └ ...` row text, or `None` for a finished turn without any output.
    fn row(&self, width: usize) -> Option<String> {
        let tools = self.tool_count;
        let tool_label = if tools == 1 { "1 tool".to_string() } else { format!("{tools} tools") };
        let text = match (self.is_running, self.reply_preview) {
            (true, _) if tools > 0 => format!("running… ({tool_label})"),
            (true, _) => "running…".to_string(),
            (false, Some(reply)) if tools > 0 => format!("{tool_label} · {reply}"),
            (false, Some(reply)) => reply.to_string(),
            (false, None) if tools > 0 => tool_label,
            (false, None) => return None,
        };
        Some(fit_one_line(&format!("  └ {text}"), width))
    }
}

/// `s` as one printable row of at most `width` columns, cut with `…`.
fn fit_one_line(s: &str, width: usize) -> String {
    let flat: String = s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    if flat.width() > width { truncate_with_ellipsis(&flat, width) } else { flat }
}

/// Clickable toggle row of a hook prompt: `▸ ⚡ <label> — <preview>`, or `▾ ⚡ <label>`.
fn hook_header_line(text: &str, expanded: bool, is_selected: bool, width: usize) -> CachedLine {
    let (label, preview) = crate::inbox::parse_hook_prompt(text)
        .map_or(("hook".to_string(), None), |h| (h.label, h.preview));
    let arrow = if expanded { "▾" } else { "▸" };
    let head = fit_one_line(&format!("{arrow} ⚡ {label}"), width);
    let room = width.saturating_sub(head.width());
    let (head_style, preview_style) = if is_selected {
        let style =
            Style::default().fg(Color::Black).bg(Color::Cyan).add_modifier(Modifier::BOLD);
        (style, style)
    } else {
        (Style::default().fg(Color::Cyan), Style::default().fg(Color::DarkGray))
    };
    let mut spans = vec![Span::styled(head, head_style)];
    if let Some(p) = preview.filter(|_| !expanded && room > 0) {
        spans.push(Span::styled(fit_one_line(&format!(" — {p}"), room), preview_style));
    }
    CachedLine { line: Line::from(spans), clickable: true, meta: RowCopyMeta::default() }
}

struct CachedBlock {
    key: BlockCacheKey,
    /// Branch badge on the first line (a forked prompt's turn rule).
    badge: Option<BranchBadge>,
    lines: Vec<CachedLine>,
}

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

    /// Drop all cached rendered lines and release their backing heap allocation while idle.
    /// `block_starts` is tiny (`Vec<usize>`) and stays intact until the next draw repopulates
    /// `entries` on demand.
    pub fn release_memory(&mut self) {
        self.entries = Vec::new();
    }

    #[cfg(test)]
    pub fn entries_capacity(&self) -> usize {
        self.entries.capacity()
    }

    /// Mirror `blocks.splice(0..remove, <added new blocks>)`.
    pub fn splice_front(&mut self, remove: usize, added: usize) {
        let remove = remove.min(self.entries.len());
        self.entries
            .splice(0..remove, std::iter::repeat_with(|| None).take(added));
    }

    /// Code blocks of block `idx` that are unwrapped or too wide to show unwrapped, in order,
    /// as of the most recent draw: `code_idx` and header metadata.
    pub fn wide_code_blocks(&self, idx: usize) -> impl Iterator<Item = (usize, &RowCopyMeta)> {
        let lines = self.entries.get(idx).and_then(Option::as_ref).map_or(&[][..], |c| &c.lines);
        lines.iter().filter_map(|l| {
            let (_, code_idx) = l.meta.code_block_id?;
            l.meta.view_col_range.map(|_| (code_idx, &l.meta))
        })
    }

    /// Verbatim source of a code block listed by [`Self::wide_code_blocks`].
    pub fn wide_code_source(&self, (idx, code_idx): (usize, usize)) -> Option<&str> {
        self.wide_code_blocks(idx).find(|&(c, _)| c == code_idx)?.1.copy_payload.as_deref()
    }

    /// Largest useful pan offset of a code block listed by [`Self::wide_code_blocks`].
    pub fn max_code_pan(&self, id: (usize, usize)) -> Option<usize> {
        let code = self.wide_code_source(id)?;
        Some(markdown::max_code_pan(code, output_width(self.width)))
    }

    /// `(first row, row count)` of `target` within its block: a block's header, or a whole
    /// code block.
    fn target_rows(&self, target: BrowseTarget) -> Option<(usize, usize)> {
        let BrowseTarget::Code(idx, code_idx) = target else {
            return Some((0, 1));
        };
        let lines = &self.entries.get(idx)?.as_ref()?.lines;
        let is_row = |l: &CachedLine| l.meta.code_block_id.is_some_and(|(_, c)| c == code_idx);
        let first = lines.iter().position(is_row)?;
        Some((first, lines[first..].iter().take_while(|l| is_row(l)).count()))
    }
}

/// Width of output blocks in a conversation pane `width` columns wide.
fn output_width(width: usize) -> usize {
    width.saturating_sub(LEFT + INDENT + RIGHT).max(10)
}

/// Fingerprint of everything in `code` that affects its block. Includes the block index, which
/// the rendered rows carry in `RowCopyMeta::code_block_id`.
fn code_sig(code: CodeView<'_>) -> u64 {
    let hash = |v: (usize, usize)| {
        let mut h = DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    };
    let idx = code.block_idx;
    let selected = code.selected.filter(|&(b, _)| b == idx).map_or(0, |(_, c)| c + 1);
    code.pan_x
        .iter()
        .filter(|&(&(b, _), _)| b == idx)
        .fold(hash((idx, selected)), |sig, (&(_, c), &x)| sig.wrapping_add(hash((c, x))))
}

fn len_of(s: &Option<String>) -> usize {
    s.as_ref().map_or(usize::MAX, String::len)
}

fn block_key(blk: &Block, is_selected: bool, ctx: TurnCtx<'_>) -> BlockCacheKey {
    let mut key = BlockCacheKey {
        variant: 0,
        expanded: blk.is_expanded(),
        is_selected,
        flags: 0,
        lens: [0; 5],
        aux: None,
        code_sig: 0,
        hook_sig: ctx.hook.map_or(0, |h| h.signature()),
    };
    match blk {
        // `hook_expanded` is covered by `expanded`: whether it is `Some` follows from the text.
        Block::User { text, sent_at, node_id, branch, hook_expanded: _ } => {
            key.variant = 1;
            key.flags = u8::from(ctx.has_reply) | (u8::from(ctx.is_rewind) << 1);
            let (index, total) = branch.unwrap_or_default();
            key.lens = [
                text.len(),
                sent_at.map_or(usize::MAX, |t| t as usize),
                node_id.unwrap_or(0) as usize,
                index,
                total,
            ];
            // Turn numbers shift when `LoadEarlier` prepends older turns.
            key.aux = Some(ctx.turn);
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

/// Move a row's `[run]` / `[wide]` hit ranges right along with its text.
fn shift_col_ranges(meta: &mut RowCopyMeta, cols: u16) {
    for (c0, c1) in [&mut meta.run_col_range, &mut meta.view_col_range].into_iter().flatten() {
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
        shift_col_ranges(&mut cl.meta, cols as u16);
    }
}

/// Local `HH:MM` for a unix timestamp (via `localtime_r`, no extra crates).
pub(in crate::tui) fn format_local_hhmm(ts: u64) -> Option<String> {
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
    ctx: TurnCtx<'_>,
    code: CodeView<'_>,
    key: BlockCacheKey,
) -> CachedBlock {
    let out_width = output_width(width);
    let mut lines: Vec<CachedLine> = Vec::new();
    let mut margin = LEFT + INDENT;
    let mut badge = None;
    match blk {
        Block::User { text, sent_at, node_id, branch, hook_expanded } => {
            margin = 0;
            let (rule, b) =
                turn_rule_line(ctx.turn, *sent_at, *node_id, *branch, ctx.is_rewind, width);
            badge = b;
            lines.push(rule);
            if let Some(expanded) = *hook_expanded {
                lines.push(hook_header_line(text, expanded, is_selected, out_width));
            }
            if *hook_expanded == Some(false) {
                if let Some(row) = ctx.hook.and_then(|h| h.row(out_width)) {
                    lines.push(CachedLine {
                        line: Line::from(Span::styled(row, Style::default().fg(Color::DarkGray))),
                        clickable: true,
                        meta: RowCopyMeta::default(),
                    });
                }
            } else {
                let rows = user_prompt_rows(text, out_width);
                for (i, (wrapped, join)) in rows.into_iter().enumerate() {
                    lines.push(user_prompt_line(i == 0, wrapped, join));
                }
                if ctx.has_reply {
                    lines.push(deco_line(Line::from(Span::styled(
                        dashed_stub(),
                        Style::default().fg(Color::DarkGray),
                    ))));
                }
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
            for ml in markdown::render_markdown_with_code_pan(text, out_width, code) {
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

/// Blank rows between two adjacent visible blocks (leka-style vertical rhythm).
fn block_gap(prev: Option<&Block>, cur: &Block) -> usize {
    let Some(prev) = prev else { return 0 };
    match (prev, cur) {
        (_, Block::User { .. }) | (_, Block::Divider { .. }) => 1,
        // A collapsed hook turn has no stub.
        (Block::User { hook_expanded: Some(false), .. }, _) => 1,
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
    let Block::User { text, sent_at, node_id, branch, hook_expanded } = &state.blocks[user_idx]
    else {
        return None;
    };
    // A collapsed hook turn is only a few rows itself.
    if *hook_expanded == Some(false) {
        return None;
    }
    let is_hook = hook_expanded.is_some();
    let include_turn_rule = viewport_height >= 12;
    let turn_rule_row = starts[user_idx] + gaps[user_idx];
    let trigger_row = if include_turn_rule {
        turn_rule_row
    } else {
        // First visible row below the turn rule (`▾ ⚡ ...` for expanded hooks, `❯ ...` otherwise).
        turn_rule_row + 1
    };
    if scroll_top <= trigger_row {
        return None;
    }

    let max_prompt_rows = if is_hook { 1 } else { 2 };
    let mut wrapped = user_prompt_rows(text, out_width);
    if wrapped.len() > max_prompt_rows {
        wrapped.truncate(max_prompt_rows);
        if let Some((last, _)) = wrapped.last_mut() {
            *last = truncate_with_ellipsis(last, out_width);
        }
    }
    let mut rows: Vec<CachedLine> = Vec::with_capacity(
        wrapped.len() + usize::from(include_turn_rule) + usize::from(is_hook),
    );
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
    if is_hook {
        let header_selected = state.rewind_block().is_none()
            && state.focus == FocusMode::Browse
            && state.selected_block == Some(user_idx);
        rows.push(hook_header_line(text, true, header_selected, out_width));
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

pub(super) fn draw_conversation(frame: &mut Frame, area: Rect, state: &mut AppState) {
    let width = (area.width as usize).max(10);
    let out_width = output_width(width);
    let browse = state.focus == FocusMode::Browse;
    let selected = state.selected_block;
    let rewind_block = state.rewind_block();
    let selected_code = state.selected_code.filter(|_| browse && state.rewind.is_none());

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
    let mut in_collapsed_hook = false;
    let mut prev_visible: Option<&Block> = None;
    for (idx, blk) in state.blocks.iter().enumerate() {
        if blk.is_turn_boundary() {
            in_collapsed_hook = blk.is_collapsed_hook();
        } else if in_collapsed_hook {
            // Hidden: no rows, but still indexed 1:1 with `state.blocks`.
            cache.entries[idx] = None;
            block_start_lines.push(total_lines);
            gaps.push(0);
            continue;
        }
        if matches!(blk, Block::User { .. }) {
            turn += 1;
        }
        let is_selected = match rewind_block {
            Some(b) => b == idx,
            None => browse && selected == Some(idx),
        };
        let ctx = TurnCtx {
            turn,
            has_reply: idx + 1 < state.blocks.len(),
            is_rewind: rewind_block == Some(idx),
            hook: blk
                .is_collapsed_hook()
                .then(|| HookSummary::new(&state.blocks, idx, state.streaming)),
        };
        let code = CodeView { block_idx: idx, pan_x: &state.code_pan_x, selected: selected_code };
        let mut key = block_key(blk, is_selected, ctx);
        if matches!(blk, Block::Assistant { .. }) {
            key.code_sig = code_sig(code);
        }
        let entry = &mut cache.entries[idx];
        match entry {
            Some(c) if c.key == key => cache.hits += 1,
            _ => {
                *entry = Some(render_block(blk, is_selected, width, ctx, code, key));
                cache.misses += 1;
            }
        }
        let c = entry.as_ref().expect("cache entry just filled");
        let gap = block_gap(prev_visible, blk);
        prev_visible = Some(blk);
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

    // 2. Resolve the viewport. A held prompt overlays the top rows, so the body below it
    //    starts at `scroll_top + held_height` and still ends at `total_lines` at the bottom.
    let viewport_height = area.height as usize;
    let mut scroll_top = state.resolve_scroll(total_lines, viewport_height, &block_start_lines);
    if let Some(target) = state.pending_reveal.take() {
        let idx = target.block_idx();
        if let (Some(start), Some(gap), Some((first, count))) =
            (block_start_lines.get(idx), gaps.get(idx), state.render_cache.target_rows(target))
        {
            scroll_top = state.reveal_rows(start + gap + first, count);
        }
    }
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
            rows.push((cl.line.clone(), cl.clickable.then_some(h.user_idx), cl.meta.clone()));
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
            shift_col_ranges(&mut meta, area.x);
            *slot = meta;
        }
        visible_lines.push(line);
    }
    state.render_cache.block_starts = block_start_lines;

    let para = Paragraph::new(visible_lines).block(RBlock::default().borders(Borders::NONE));
    frame.render_widget(para, area);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::render::tests::draw_once;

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
            let code = CodeView { block_idx: idx, pan_x: &st.code_pan_x, selected: None };
            let ctx = TurnCtx::default();
            let key = block_key(blk, selected, ctx);
            let cb = render_block(blk, selected, 80, ctx, code, key);
            assert_eq!(cb.lines.len(), 1);
            assert!(cb.lines[0].clickable);
            let spans = &cb.lines[0].line.spans; // margin, arrow, command, gap, status
            assert_eq!((spans[1].style.fg, spans[4].style.fg), (Some(color), Some(color)));
            assert_eq!(spans[2].style.add_modifier.contains(Modifier::BOLD), selected);
        }
    }

    const HOOK: &str = "⚡ [hook · ci:build.failed · r#1]\nFix it.\n\
        <untrusted_hook_data source=\"ci\">\nTitle: Build\tbroke\n</untrusted_hook_data>";

    fn tool(st: &mut AppState, id: &str) {
        st.apply_agent_event(crate::agent::AgentEvent::ToolStart {
            id: id.into(),
            name: "Bash".into(),
            summary: "ls".into(),
            input: serde_json::json!({"command": "ls"}),
        });
    }

    /// Non-blank conversation rows, as `(text, clickable block)`.
    fn rows(st: &mut AppState, w: u16) -> Vec<(String, Option<usize>)> {
        draw_once(st, w, 40);
        let end = st.last_total_lines;
        // The conversation starts at the first turn rule.
        let first = st.visible_row_texts.iter().position(|r| r.contains(" turn 1")).unwrap();
        (first..first + end)
            .map(|r| (st.visible_row_texts[r].trim_end().to_string(), st.visible_row_blocks[r]))
            .filter(|(t, _)| !t.is_empty())
            .collect()
    }

    #[test]
    fn collapsed_hook_turn_renders_a_live_preview_and_toggles() {
        use crate::agent::AgentEvent;
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.push_user_turn(HOOK.into());
        let header = ("▸ ⚡ ci:build.failed · r#1 — Build broke".to_string(), Some(0));
        let summary = |s: &str| (format!("  └ {s}"), Some(0));

        // The summary follows the turn although only hidden blocks change.
        assert_eq!(rows(&mut st, 80)[1..], [header.clone(), summary("running…")]);
        st.apply_agent_event(AgentEvent::ThinkingDelta("hmm".into()));
        tool(&mut st, "t1");
        assert_eq!(rows(&mut st, 80)[1..], [header.clone(), summary("running… (1 tool)")]);
        tool(&mut st, "t2");
        assert_eq!(rows(&mut st, 80)[1..], [header.clone(), summary("running… (2 tools)")]);
        st.stop_streaming();
        assert_eq!(rows(&mut st, 80)[1..], [header.clone(), summary("2 tools")]);
        st.apply_agent_event(AgentEvent::TextDelta("\n Fixed it. \nmore".into()));
        let collapsed = rows(&mut st, 80);
        assert_eq!(collapsed[1..], [header.clone(), summary("2 tools · Fixed it.")]);
        let misses = st.render_cache.misses;
        assert_eq!(rows(&mut st, 80), collapsed);
        assert_eq!(st.render_cache.misses, misses, "unchanged summary is cached");
        assert_eq!(st.render_cache.block_starts.len(), st.blocks.len());

        // Notices (e.g. /help, /inbox, errors) after a collapsed hook stay visible.
        st.push_notice("note", false);
        let collapsed = rows(&mut st, 80);
        assert_eq!(
            collapsed[1..],
            [header.clone(), summary("2 tools · Fixed it."), ("  note".to_string(), None)]
        );

        // Expanded: toggle row, whole prompt, stub, and every block of the turn.
        assert!(st.toggle_block_at(0));
        let open = rows(&mut st, 80);
        assert_eq!(open[1], ("▾ ⚡ ci:build.failed · r#1".to_string(), Some(0)));
        assert_eq!(open[2], ("❯ ⚡ [hook · ci:build.failed · r#1]".to_string(), None));
        for want in ["Fix it.", "╌╌", "▸ Thinking", "▸ Bash", "note", "more"] {
            assert!(open.iter().any(|(t, _)| t.contains(want)), "{want}: {open:#?}");
        }
        assert!(!open.iter().any(|(t, _)| t.contains('└')), "{open:#?}");

        assert!(st.toggle_block_at(0));
        assert_eq!(rows(&mut st, 80), collapsed);
    }

    #[test]
    fn collapsed_hook_turn_fits_narrow_panes_and_keeps_later_blocks_clickable() {
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.push_user_turn(HOOK.into());
        st.blocks.push(Block::Assistant { text: "回复".repeat(40) });
        st.start_shell_job("make".into(), None);
        st.push_user_turn("next".into());
        st.stop_streaming();
        for w in [20u16, 33, 34, 60] {
            let got = rows(&mut st, w);
            let out_width = output_width(w as usize);
            assert!(got[1].0.starts_with("▸ ⚡ ci:") && got[2].0.starts_with("  └ 回"), "{got:#?}");
            for (t, _) in &got[1..3] {
                assert!(t.width() <= out_width, "{w}: {t:?}");
            }
            assert!(got[2].0.ends_with('…'));
            // Rows after the hidden block map to the right blocks.
            assert!(got[3].0.contains("▸ $ ") && got[3].1 == Some(2), "{got:#?}");
            assert!(got[4].0.contains(" turn 2"), "{got:#?}");
        }
        assert!(rows(&mut st, 20)[1].0.ends_with('…'));
    }

    #[test]
    fn hook_header_highlights_the_browse_selection() {
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.push_user_turn(HOOK.into());
        st.toggle_browse();
        for _ in 0..2 {
            draw_once(&mut st, 80, 20);
            let lines = &st.render_cache.entries[0].as_ref().unwrap().lines;
            assert_eq!(lines[1].line.spans[0].style.bg, Some(Color::Cyan));
            let rule: String = lines[0].line.spans.iter().map(|s| s.content.as_ref()).collect();
            assert!(!rule.contains('▶'), "the rewind marker is not a Browse highlight");
            st.toggle_selected();
        }
    }

    #[test]
    fn only_expanded_hook_turns_hold_their_prompt() {
        let mut st = AppState::new("m".into(), "s1".into(), "/tmp".into(), 0, true, &[]);
        st.push_user_turn(HOOK.into());
        st.blocks.push(Block::Assistant { text: "line\n\n".repeat(60) });
        // Shell jobs are not part of the hook turn and stay visible below it.
        for _ in 0..60 {
            st.start_shell_job("make".into(), None);
        }
        st.scroll_mode = crate::tui::state::ScrollMode::Manual;
        st.scroll_top = 20;
        draw_once(&mut st, 80, 24);
        assert_eq!(st.scroll_top, 20);
        assert!(st.visible_seam.is_none());
        st.toggle_block_at(0);
        draw_once(&mut st, 80, 24);
        assert!(st.visible_seam.is_some_and(|(_, idx)| idx == 0));
        // The sticky held prompt keeps the clickable `▾ ⚡ ...` toggle row so the operator can
        // collapse the hook turn without scrolling back to the top.
        let toggle_y =
            st.visible_row_texts.iter().position(|r| r.contains(" turn 1")).unwrap() + 1;
        assert_eq!(st.visible_row_texts[toggle_y].trim_end(), "▾ ⚡ ci:build.failed · r#1");
        assert_eq!(st.visible_row_blocks[toggle_y], Some(0));
        assert!(st.toggle_block_at(st.visible_row_blocks[toggle_y].unwrap()));
        draw_once(&mut st, 80, 24);
        assert!(!st.blocks[0].is_expanded());
        assert!(st.visible_seam.is_none());
    }
}
