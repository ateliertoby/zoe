//! Human-friendly, zero-dependency syntax/structure renderer for expanded TUI tool cards.
//!
//! Turns raw JSON tool inputs (where newlines are escaped as `\n`) and raw tool outputs into
//! readable, syntax-colored `ratatui::text::Line<'static>` rows:
//! - Shell / Bash / `execute` commands: unescaped multi-line with lightweight shell highlighting.
//! - File edits (`Edit` / `edit_file`): red/green `-`/`+` diff blocks with real newlines.
//! - File writes (`write_file` / `Write`): numbered multi-line content preview.
//! - Generic JSON inputs & outputs: YAML-style colored key/value trees with multi-line strings
//!   expanded into real indented lines (never literal `\n`).
//! - Diff / compiler / command outputs: automatic diff (`+`/`-`/`@@`) and status coloring.

use super::state::{RowCopyMeta, WrapJoin};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use serde_json::Value;
use unicode_width::UnicodeWidthChar;

/// A rendered tool input/output line paired with copy metadata.
pub struct ToolLine {
    pub line: Line<'static>,
    pub meta: RowCopyMeta,
}

const MAX_INPUT_LINES: usize = 80;
const MAX_OUTPUT_LINES: usize = 100;

const IN_GUTTER: &str = "  in│ ";
const IN_GUTTER_WIDTH: usize = 6;
const OUT_GUTTER: &str = "  out│ ";
const OUT_GUTTER_WIDTH: usize = 7;

/// Render an expanded tool's `input` payload as human-friendly, wrapped `ToolLine`s.
pub fn render_tool_input(tool_name: &str, raw_input: &str, width: usize) -> Vec<ToolLine> {
    let inner_w = width.saturating_sub(IN_GUTTER_WIDTH).max(1);
    let gutter = Span::styled(IN_GUTTER, Style::default().fg(Color::Cyan));

    let logical: Vec<Vec<Span<'static>>> = match serde_json::from_str::<Value>(raw_input.trim()) {
        Ok(Value::Object(map)) => format_tool_object(tool_name, &map),
        Ok(other) => {
            let mut lines = Vec::new();
            format_json_value(&other, 0, &mut lines);
            lines
        }
        Err(_) => {
            let lower = tool_name.to_ascii_lowercase();
            if is_shell_tool(&lower) {
                format_shell_command(raw_input)
            } else {
                raw_input
                    .lines()
                    .map(|l| vec![Span::styled(l.to_string(), Style::default().fg(Color::Gray))])
                    .collect()
            }
        }
    };

    wrap_and_cap(logical, gutter, IN_GUTTER_WIDTH, inner_w, MAX_INPUT_LINES)
}

/// Render an expanded tool's `output` payload with JSON/diff/status highlighting.
pub fn render_tool_output(raw_output: &str, is_error: bool, width: usize) -> Vec<ToolLine> {
    if raw_output.is_empty() {
        return Vec::new();
    }
    let inner_w = width.saturating_sub(OUT_GUTTER_WIDTH).max(1);
    let gutter_color = if is_error {
        Color::Red
    } else {
        Color::DarkGray
    };
    let gutter = Span::styled(OUT_GUTTER, Style::default().fg(gutter_color));

    let trimmed = raw_output.trim();
    let logical: Vec<Vec<Span<'static>>> = if (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
    {
        match serde_json::from_str::<Value>(trimmed) {
            Ok(val) => {
                let mut lines = Vec::new();
                format_json_value(&val, 0, &mut lines);
                lines
            }
            Err(_) => format_plain_output(raw_output, is_error),
        }
    } else {
        format_plain_output(raw_output, is_error)
    };

    wrap_and_cap(logical, gutter, OUT_GUTTER_WIDTH, inner_w, MAX_OUTPUT_LINES)
}

fn is_shell_tool(lower_name: &str) -> bool {
    matches!(
        lower_name,
        "bash" | "execute" | "run_command" | "shell" | "terminal"
    )
}

fn format_tool_object(
    tool_name: &str,
    map: &serde_json::Map<String, Value>,
) -> Vec<Vec<Span<'static>>> {
    let lower = tool_name.to_ascii_lowercase();

    // 1. Shell / Bash / execute / run_command
    if is_shell_tool(&lower)
        || map.contains_key("CommandLine")
        || (map.contains_key("command") && map.get("command").and_then(Value::as_str).is_some())
    {
        if let Some(cmd) = first_str(map, &["CommandLine", "command", "cmd"]) {
            let mut out = Vec::new();
            if let Some(cwd) = first_str(map, &["cwd", "workdir", "Cwd"]) {
                out.push(vec![
                    Span::styled("cwd: ", Style::default().fg(Color::DarkGray)),
                    Span::styled(cwd.to_string(), Style::default().fg(Color::Cyan)),
                ]);
            }
            out.extend(format_shell_command(cmd));
            return out;
        }
    }

    // 2. File Edit (single or multi-edit)
    let path_str = first_str(map, &["Path", "path", "file_path", "TargetFile"]);
    let has_single_edit = (map.contains_key("Target") && map.contains_key("Replacement"))
        || (map.contains_key("old_string") && map.contains_key("new_string"))
        || (map.contains_key("old_str") && map.contains_key("new_str"));
    let edits_arr = map
        .get("Edits")
        .or_else(|| map.get("edits"))
        .and_then(Value::as_array);

    if has_single_edit || edits_arr.is_some() {
        let mut out = Vec::new();
        if let Some(p) = path_str {
            out.push(vec![
                Span::styled("file: ", Style::default().fg(Color::DarkGray)),
                Span::styled(
                    p.to_string(),
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
            ]);
        }
        if let Some(edits) = edits_arr {
            for (i, item) in edits.iter().enumerate() {
                if edits.len() > 1 {
                    out.push(vec![Span::styled(
                        format!("── edit #{} ──", i + 1),
                        Style::default().fg(Color::DarkGray),
                    )]);
                }
                if let Some(obj) = item.as_object() {
                    let old = first_str(obj, &["Target", "old_string", "old_str"]).unwrap_or("");
                    let new =
                        first_str(obj, &["Replacement", "new_string", "new_str"]).unwrap_or("");
                    push_diff_pair(&mut out, old, new);
                }
            }
        } else {
            let old = first_str(map, &["Target", "old_string", "old_str"]).unwrap_or("");
            let new = first_str(map, &["Replacement", "new_string", "new_str"]).unwrap_or("");
            push_diff_pair(&mut out, old, new);
        }
        return out;
    }

    // 3. File Write (path + content)
    if let (Some(p), Some(content)) = (
        path_str,
        first_str(map, &["Content", "content", "CodeContent"]),
    ) {
        let mut out = Vec::new();
        let mut header = vec![
            Span::styled("file: ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                p.to_string(),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
        ];
        if map.get("Append").and_then(Value::as_bool) == Some(true) {
            header.push(Span::styled(
                " (append)",
                Style::default().fg(Color::Yellow),
            ));
        } else if map.get("Overwrite").and_then(Value::as_bool) == Some(true) {
            header.push(Span::styled(
                " (overwrite)",
                Style::default().fg(Color::DarkGray),
            ));
        }
        out.push(header);

        let lines: Vec<&str> = content.split('\n').collect();
        let num_w = lines.len().max(1).to_string().len();
        for (i, line) in lines.iter().enumerate() {
            out.push(vec![
                Span::styled(
                    format!("{:>width$} │ ", i + 1, width = num_w),
                    Style::default().fg(Color::DarkGray),
                ),
                Span::styled((*line).to_string(), Style::default().fg(Color::White)),
            ]);
        }
        return out;
    }

    // 4. Read / View (compact path + line range)
    if let Some(p) = path_str {
        let start = map
            .get("StartLine")
            .or_else(|| map.get("start_line"))
            .or_else(|| map.get("offset"))
            .and_then(Value::as_u64);
        let end = map
            .get("EndLine")
            .or_else(|| map.get("end_line"))
            .or_else(|| map.get("limit"))
            .and_then(Value::as_u64);
        if matches!(lower.as_str(), "read" | "read_file" | "view")
            || (map.len() <= 4 && (start.is_some() || end.is_some()))
        {
            let mut row = vec![
                Span::styled("file: ", Style::default().fg(Color::DarkGray)),
                Span::styled(
                    p.to_string(),
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
            ];
            match (start, end) {
                (Some(s), Some(e)) => row.push(Span::styled(
                    format!("  L{s}–{e}"),
                    Style::default().fg(Color::Yellow),
                )),
                (Some(s), None) => row.push(Span::styled(
                    format!("  from L{s}"),
                    Style::default().fg(Color::Yellow),
                )),
                (None, Some(e)) => row.push(Span::styled(
                    format!("  up to L{e}"),
                    Style::default().fg(Color::Yellow),
                )),
                (None, None) => {}
            }
            return vec![row];
        }
    }

    // 5. Generic structured YAML-like rendering for any other tool JSON
    let mut out = Vec::new();
    format_json_object(map, 0, &mut out);
    out
}

fn first_str<'a>(map: &'a serde_json::Map<String, Value>, keys: &[&str]) -> Option<&'a str> {
    for k in keys {
        if let Some(s) = map.get(*k).and_then(Value::as_str) {
            return Some(s);
        }
    }
    None
}

fn push_diff_pair(out: &mut Vec<Vec<Span<'static>>>, old: &str, new: &str) {
    if !old.is_empty() {
        for line in old.split('\n') {
            out.push(vec![
                Span::styled(
                    "- ",
                    Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                ),
                Span::styled(line.to_string(), Style::default().fg(Color::Red)),
            ]);
        }
    }
    if !new.is_empty() {
        for line in new.split('\n') {
            out.push(vec![
                Span::styled(
                    "+ ",
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(line.to_string(), Style::default().fg(Color::Green)),
            ]);
        }
    }
}

/// Lightweight shell syntax highlighter that preserves real newlines.
fn format_shell_command(cmd: &str) -> Vec<Vec<Span<'static>>> {
    let mut out = Vec::new();
    for (idx, raw_line) in cmd.split('\n').enumerate() {
        let mut spans = Vec::new();
        if idx == 0 {
            spans.push(Span::styled(
                "$ ",
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            ));
        } else {
            spans.push(Span::raw("  "));
        }
        spans.extend(highlight_shell_line(raw_line));
        out.push(spans);
    }
    out
}

fn highlight_shell_line(line: &str) -> Vec<Span<'static>> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut expect_cmd = true;

    while i < n {
        let ch = chars[i];

        // Whitespace
        if ch.is_whitespace() {
            let start = i;
            while i < n && chars[i].is_whitespace() {
                i += 1;
            }
            let s: String = chars[start..i].iter().collect();
            spans.push(Span::raw(s));
            continue;
        }

        // Comment (# at start or after whitespace)
        if ch == '#' && (i == 0 || chars[i - 1].is_whitespace()) {
            let s: String = chars[i..].iter().collect();
            spans.push(Span::styled(
                s,
                Style::default()
                    .fg(Color::DarkGray)
                    .add_modifier(Modifier::ITALIC),
            ));
            break;
        }

        // Single or double quoted string
        if ch == '\'' || ch == '"' {
            let quote = ch;
            let start = i;
            i += 1;
            while i < n {
                if chars[i] == '\\' && quote == '"' && i + 1 < n {
                    i += 2;
                    continue;
                }
                if chars[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            let s: String = chars[start..i].iter().collect();
            spans.push(Span::styled(s, Style::default().fg(Color::Yellow)));
            expect_cmd = false;
            continue;
        }

        // Shell operators: &&, ||, |, ;, >>, >, <<, <
        if matches!(ch, '|' | '&' | ';' | '>' | '<') {
            let start = i;
            if i + 1 < n && chars[i + 1] == ch && matches!(ch, '|' | '&' | '>' | '<') {
                i += 2;
            } else {
                i += 1;
            }
            let s: String = chars[start..i].iter().collect();
            let resets_cmd = matches!(s.as_str(), "|" | "||" | "&&" | ";");
            spans.push(Span::styled(s, Style::default().fg(Color::Magenta)));
            if resets_cmd {
                expect_cmd = true;
            }
            continue;
        }

        // Regular word token
        let start = i;
        while i < n
            && !chars[i].is_whitespace()
            && !matches!(chars[i], '|' | '&' | ';' | '>' | '<' | '\'' | '"')
        {
            i += 1;
        }
        let token: String = chars[start..i].iter().collect();

        let style = if expect_cmd {
            // Env assignment like FOO=bar before a command keeps expecting the real command.
            if token.contains('=') && !token.starts_with('-') && !token.starts_with('/') {
                Style::default().fg(Color::LightYellow)
            } else {
                expect_cmd = false;
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD)
            }
        } else if token.starts_with('-') {
            Style::default().fg(Color::Cyan)
        } else if token.starts_with('$') {
            Style::default().fg(Color::LightYellow)
        } else {
            Style::default().fg(Color::White)
        };
        spans.push(Span::styled(token, style));
    }

    spans
}

fn format_json_object(
    map: &serde_json::Map<String, Value>,
    indent: usize,
    out: &mut Vec<Vec<Span<'static>>>,
) {
    let pad = " ".repeat(indent);
    for (k, v) in map {
        match v {
            Value::String(s) if s.contains('\n') => {
                out.push(vec![
                    Span::raw(pad.clone()),
                    Span::styled(format!("{k}: "), Style::default().fg(Color::Cyan)),
                    Span::styled("|", Style::default().fg(Color::DarkGray)),
                ]);
                let sub_pad = " ".repeat(indent + 2);
                for line in s.split('\n') {
                    out.push(vec![
                        Span::raw(sub_pad.clone()),
                        Span::styled(line.to_string(), Style::default().fg(Color::White)),
                    ]);
                }
            }
            Value::Object(child) if !child.is_empty() => {
                out.push(vec![
                    Span::raw(pad.clone()),
                    Span::styled(format!("{k}:"), Style::default().fg(Color::Cyan)),
                ]);
                format_json_object(child, indent + 2, out);
            }
            Value::Array(arr) if !arr.is_empty() => {
                out.push(vec![
                    Span::raw(pad.clone()),
                    Span::styled(format!("{k}:"), Style::default().fg(Color::Cyan)),
                ]);
                format_json_array(arr, indent + 2, out);
            }
            _ => {
                let mut row = vec![
                    Span::raw(pad.clone()),
                    Span::styled(format!("{k}: "), Style::default().fg(Color::Cyan)),
                ];
                row.push(format_json_scalar(v));
                out.push(row);
            }
        }
    }
}

fn format_json_array(arr: &[Value], indent: usize, out: &mut Vec<Vec<Span<'static>>>) {
    let pad = " ".repeat(indent);
    for item in arr {
        match item {
            Value::Object(child) if !child.is_empty() => {
                out.push(vec![
                    Span::raw(pad.clone()),
                    Span::styled("-", Style::default().fg(Color::DarkGray)),
                ]);
                format_json_object(child, indent + 2, out);
            }
            Value::Array(nested) if !nested.is_empty() => {
                out.push(vec![
                    Span::raw(pad.clone()),
                    Span::styled("-", Style::default().fg(Color::DarkGray)),
                ]);
                format_json_array(nested, indent + 2, out);
            }
            Value::String(s) if s.contains('\n') => {
                out.push(vec![
                    Span::raw(pad.clone()),
                    Span::styled("- |", Style::default().fg(Color::DarkGray)),
                ]);
                let sub_pad = " ".repeat(indent + 2);
                for line in s.split('\n') {
                    out.push(vec![
                        Span::raw(sub_pad.clone()),
                        Span::styled(line.to_string(), Style::default().fg(Color::White)),
                    ]);
                }
            }
            _ => {
                out.push(vec![
                    Span::raw(pad.clone()),
                    Span::styled("- ", Style::default().fg(Color::DarkGray)),
                    format_json_scalar(item),
                ]);
            }
        }
    }
}

fn format_json_value(val: &Value, indent: usize, out: &mut Vec<Vec<Span<'static>>>) {
    match val {
        Value::Object(map) => format_json_object(map, indent, out),
        Value::Array(arr) => format_json_array(arr, indent, out),
        Value::String(s) => {
            let pad = " ".repeat(indent);
            for line in s.split('\n') {
                out.push(vec![
                    Span::raw(pad.clone()),
                    Span::styled(line.to_string(), Style::default().fg(Color::White)),
                ]);
            }
        }
        _ => {
            out.push(vec![
                Span::raw(" ".repeat(indent)),
                format_json_scalar(val),
            ]);
        }
    }
}

fn format_json_scalar(val: &Value) -> Span<'static> {
    match val {
        Value::Null => Span::styled("null", Style::default().fg(Color::DarkGray)),
        Value::Bool(b) => Span::styled(b.to_string(), Style::default().fg(Color::Magenta)),
        Value::Number(n) => Span::styled(n.to_string(), Style::default().fg(Color::Yellow)),
        Value::String(s) => {
            if s.is_empty() {
                Span::styled("\"\"", Style::default().fg(Color::DarkGray))
            } else {
                Span::styled(s.clone(), Style::default().fg(Color::White))
            }
        }
        Value::Array(_) => Span::styled("[]", Style::default().fg(Color::DarkGray)),
        Value::Object(_) => Span::styled("{}", Style::default().fg(Color::DarkGray)),
    }
}

fn format_plain_output(raw_output: &str, is_error: bool) -> Vec<Vec<Span<'static>>> {
    let looks_like_diff = raw_output.lines().any(|l| {
        l.starts_with("@@ ")
            || l.starts_with("diff --git ")
            || l.starts_with("--- a/")
            || l.starts_with("+++ b/")
    });

    raw_output
        .lines()
        .map(|line| {
            let style = if looks_like_diff {
                if line.starts_with("diff --git ")
                    || line.starts_with("--- ")
                    || line.starts_with("+++ ")
                {
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD)
                } else if line.starts_with("@@ ") {
                    Style::default().fg(Color::Magenta)
                } else if line.starts_with('+') {
                    Style::default().fg(Color::Green)
                } else if line.starts_with('-') {
                    Style::default().fg(Color::Red)
                } else {
                    Style::default()
                }
            } else if line.starts_with("error:")
                || line.starts_with("error[")
                || line.starts_with("FAILED")
                || line.contains("exited with code ") && !line.ends_with("code 0.")
            {
                Style::default().fg(Color::Red)
            } else if line.starts_with("warning:") || line.starts_with("warning[") {
                Style::default().fg(Color::Yellow)
            } else if line.starts_with("test result: ok")
                || line.ends_with("exited with code 0.")
            {
                Style::default().fg(Color::Green)
            } else if is_error {
                Style::default().fg(Color::LightRed)
            } else {
                Style::default()
            };
            vec![Span::styled(line.to_string(), style)]
        })
        .collect()
}

fn wrap_and_cap(
    logical: Vec<Vec<Span<'static>>>,
    gutter: Span<'static>,
    gutter_cols: usize,
    max_width: usize,
    max_lines: usize,
) -> Vec<ToolLine> {
    let mut wrapped_rows: Vec<(Vec<Span<'static>>, WrapJoin)> = Vec::new();
    for spans in logical {
        let rows = wrap_styled_spans(&spans, max_width);
        for (idx, row) in rows.into_iter().enumerate() {
            let join = if idx == 0 {
                WrapJoin::Newline
            } else {
                WrapJoin::Direct
            };
            wrapped_rows.push((row, join));
        }
    }

    let total = wrapped_rows.len();
    let truncated = total.saturating_sub(max_lines);
    let mut out = Vec::with_capacity(total.min(max_lines) + usize::from(truncated > 0));
    for (row, wrap_join) in wrapped_rows.into_iter().take(max_lines) {
        let mut full = Vec::with_capacity(row.len() + 1);
        full.push(gutter.clone());
        full.extend(row);
        out.push(ToolLine {
            line: Line::from(full),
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
    if truncated > 0 {
        out.push(ToolLine {
            line: Line::from(vec![
                gutter,
                Span::styled(
                    format!("… (+{truncated} more lines)"),
                    Style::default()
                        .fg(Color::DarkGray)
                        .add_modifier(Modifier::ITALIC),
                ),
            ]),
            meta: RowCopyMeta {
                gutter_cols,
                wrap_join: WrapJoin::Newline,
                copy_payload: None,
                skip_copy: false,
                run_col_range: None,
                ..RowCopyMeta::default()
            },
        });
    }
    out
}

fn wrap_styled_spans(spans: &[Span<'static>], max_width: usize) -> Vec<Vec<Span<'static>>> {
    if max_width == 0 {
        return vec![spans.to_vec()];
    }
    let mut rows: Vec<Vec<Span<'static>>> = Vec::new();
    let mut cur_row: Vec<Span<'static>> = Vec::new();
    let mut cur_w = 0usize;

    for span in spans {
        let style = span.style;
        let mut buf = String::new();
        for ch in span.content.chars() {
            let w = ch.width().unwrap_or(1);
            if cur_w + w > max_width && (cur_w > 0 || !buf.is_empty()) {
                if !buf.is_empty() {
                    cur_row.push(Span::styled(std::mem::take(&mut buf), style));
                }
                rows.push(std::mem::take(&mut cur_row));
                cur_w = 0;
            }
            buf.push(ch);
            cur_w += w;
        }
        if !buf.is_empty() {
            cur_row.push(Span::styled(buf, style));
        }
    }

    if !cur_row.is_empty() || rows.is_empty() {
        rows.push(cur_row);
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain_lines(lines: &[ToolLine]) -> Vec<String> {
        lines
            .iter()
            .map(|l| {
                l.line
                    .spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
            })
            .collect()
    }

    #[test]
    fn bash_input_unescapes_multiline_command_with_prompt() {
        let raw = r#"{"CommandLine":"echo \"hi\"\ncargo test --lib","WaitMsBeforeAsync":5000}"#;
        let rendered = render_tool_input("run_command", raw, 80);
        let texts = plain_lines(&rendered);
        assert_eq!(
            texts,
            vec![
                "  in│ $ echo \"hi\"",
                "  in│   cargo test --lib",
            ]
        );
    }

    #[test]
    fn edit_input_renders_red_green_diff_with_real_newlines() {
        let raw = r#"{"Path":"src/foo.rs","Target":"let a = 1;\nlet b = 2;","Replacement":"let a = 10;\nlet b = 20;"}"#;
        let rendered = render_tool_input("edit_file", raw, 80);
        let texts = plain_lines(&rendered);
        assert_eq!(
            texts,
            vec![
                "  in│ file: src/foo.rs",
                "  in│ - let a = 1;",
                "  in│ - let b = 2;",
                "  in│ + let a = 10;",
                "  in│ + let b = 20;",
            ]
        );
        assert_eq!(rendered[1].line.spans[1].style.fg, Some(Color::Red));
        assert_eq!(rendered[3].line.spans[1].style.fg, Some(Color::Green));
    }

    #[test]
    fn generic_json_expands_multiline_strings_without_literal_backslash_n() {
        let raw = r#"{"title":"demo","body":"line one\nline two","count":3}"#;
        let rendered = render_tool_input("custom_tool", raw, 80);
        let texts = plain_lines(&rendered);
        assert_eq!(
            texts,
            vec![
                "  in│ body: |",
                "  in│   line one",
                "  in│   line two",
                "  in│ count: 3",
                "  in│ title: demo",
            ]
        );
    }

    #[test]
    fn diff_output_colors_plus_minus_and_hunk_headers() {
        let diff = "diff --git a/a.rs b/a.rs\n@@ -1,2 +1,2 @@\n-old\n+new\n ctx";
        let rendered = render_tool_output(diff, false, 80);
        assert_eq!(rendered[0].line.spans[1].style.fg, Some(Color::Cyan));
        assert_eq!(rendered[1].line.spans[1].style.fg, Some(Color::Magenta));
        assert_eq!(rendered[2].line.spans[1].style.fg, Some(Color::Red));
        assert_eq!(rendered[3].line.spans[1].style.fg, Some(Color::Green));
    }

    #[test]
    fn truncation_appends_more_lines_indicator() {
        let many = (0..120)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let rendered = render_tool_output(&many, false, 80);
        assert_eq!(rendered.len(), MAX_OUTPUT_LINES + 1);
        let last = plain_lines(&rendered).pop().unwrap();
        assert_eq!(last, "  out│ … (+20 more lines)");
    }
}
