//! Rolling project brief: a single, explicit, human-readable `<workdir>/.zoe/brief.md`.
//!
//! The brief is never injected into the system prompt (which stays static so the prompt cache
//! keeps hitting). It is only carried into the model context by a seamless `/clear`, as the
//! first user message after the `Clear` boundary.

use crate::physics::PhysicsRuntime;
use crate::provider::{CompletionRequest, LlmProvider};
use crate::session::{BoundaryKind, ContentBlock, Message, Role, TimelineEntry};
use crate::tools::summarize_call;
use anyhow::{Context, Result, bail};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Byte cap for the latest-turn snapshot sent to the background brief updater.
pub const TURN_SNAPSHOT_MAX_BYTES: usize = 12 * 1024;
const GIT_STATUS_MAX_BYTES: usize = 2 * 1024;

pub fn brief_path(workdir: &Path) -> PathBuf {
    workdir.join(".zoe").join("brief.md")
}

/// Deterministic, grep-friendly log of the full session timeline.
pub fn history_path(workdir: &Path) -> PathBuf {
    workdir.join(".zoe").join("history.md")
}

/// `true` if `p` exists and is a symlink. `.zoe/` sits in the agent-writable workdir, so the
/// unconfined main process must never follow a link there (e.g. into the secrets vault).
fn is_symlink(p: &Path) -> bool {
    fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink())
}

fn open_nofollow(path: &Path) -> std::io::Result<fs::File> {
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    opts.open(path)
}

/// Current brief, or `None` if missing, empty/whitespace, unreadable, or not a regular file.
pub fn read_brief(workdir: &Path) -> Option<String> {
    let path = brief_path(workdir);
    let dir = workdir.join(".zoe");
    if is_symlink(&dir) || !fs::symlink_metadata(&path).ok()?.file_type().is_file() {
        return None;
    }
    let mut raw = String::new();
    open_nofollow(&path).ok()?.read_to_string(&mut raw).ok()?;
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// Truncate `s` to at most `max_chars` characters (never splitting a UTF-8 char).
pub fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((cut, _)) => &s[..cut],
        None => s,
    }
}

/// Symlink-safe atomic write of `<workdir>/.zoe/<name>` via `<name>.tmp` + rename.
fn write_zoe_file_atomic(workdir: &Path, name: &str, body: &str) -> Result<()> {
    let dir = workdir.join(".zoe");
    if is_symlink(&dir) {
        bail!("refusing to write {name}: {} is a symlink", dir.display());
    }
    fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let tmp = dir.join(format!("{name}.tmp"));
    // `create_new` (O_EXCL) never follows a pre-planted symlink at the temp path.
    let _ = fs::remove_file(&tmp);
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .with_context(|| format!("create {}", tmp.display()))?;
    f.write_all(body.as_bytes())?;
    if !body.ends_with('\n') {
        f.write_all(b"\n")?;
    }
    f.sync_all()?;
    drop(f);
    // rename(2) replaces the destination entry itself, never a symlink's target.
    fs::rename(&tmp, dir.join(name)).with_context(|| format!("rename {name}.tmp -> {name}"))?;
    Ok(())
}

/// Write the brief atomically (`brief.md.tmp` then rename), capped at `max_chars` characters.
/// Returns the text actually written.
pub fn write_brief_atomic(workdir: &Path, text: &str, max_chars: usize) -> Result<String> {
    let body = truncate_chars(text.trim(), max_chars).trim_end().to_string();
    if body.is_empty() {
        bail!("refusing to write an empty brief");
    }
    write_zoe_file_atomic(workdir, "brief.md", &body)?;
    Ok(body)
}

/// Render the full session timeline (from Turn 1, across every `/clear` and `/compact`) as
/// deterministic Markdown: verbatim user/assistant text, full tool commands/targets, and
/// boundary dividers. Thinking, reasoning items, images, and raw tool outputs are omitted.
pub fn render_history_markdown(timeline: &[TimelineEntry]) -> String {
    let mut out = String::from(
        "# zoe session history\n\n\
         Deterministic log of this session (verbatim user/assistant text, full tool commands; \
         thinking and raw tool output omitted). Regenerated automatically.\n",
    );
    let mut turn = 0usize;
    // (turn, role) of the last emitted header, so a multi-step tool loop stays one section.
    let mut last_header: Option<(usize, Role)> = None;
    for entry in timeline {
        let m = match entry {
            TimelineEntry::Boundary { kind, .. } => {
                let k = match kind {
                    BoundaryKind::Clear => "clear",
                    BoundaryKind::Compact => "compact",
                };
                out.push_str(&format!("\n--- [boundary: {k}] ---\n"));
                last_header = None;
                continue;
            }
            // UI-only: the model can read this log.
            TimelineEntry::Notice { .. } => continue,
            TimelineEntry::Message { message: m, .. } => m,
        };
        let mut body = String::new();
        match m.role {
            Role::User => {
                let text = user_text(m);
                if text.is_empty() {
                    continue; // pure tool-result message
                }
                turn += 1;
                body.push_str(&text);
                body.push('\n');
            }
            Role::Assistant => {
                for b in &m.content {
                    match b {
                        ContentBlock::Text { text } if !text.trim().is_empty() => {
                            body.push_str(text.trim());
                            body.push_str("\n\n");
                        }
                        ContentBlock::ToolUse { name, input, .. } => {
                            body.push_str(&format_history_tool_use(name, input));
                        }
                        ContentBlock::AcpTool { name, summary, input, .. } => {
                            body.push_str(&format_history_acp_tool(name, summary, input));
                        }
                        _ => {}
                    }
                }
                if body.is_empty() {
                    continue;
                }
                if !body.ends_with("\n\n") {
                    body.push('\n');
                }
            }
        }
        let header = (turn.max(1), m.role);
        if last_header != Some(header) {
            let who = match m.role {
                Role::User => "User",
                Role::Assistant => "Assistant",
            };
            out.push_str(&format!("\n### Turn {} — {who}\n\n", header.0));
            last_header = Some(header);
        }
        out.push_str(body.trim_end());
        out.push_str("\n\n");
    }
    while out.ends_with("\n\n") {
        out.pop();
    }
    out
}

/// Format a shell command for `.zoe/history.md` without truncating it.
/// Single-line commands stay on one bullet; multi-line commands use an indented fenced block.
fn format_history_command(name: &str, cmd: &str) -> String {
    let trimmed = cmd.trim();
    if !trimmed.contains('\n') {
        return format!("- [tool] {name}: {trimmed}\n");
    }
    let fence = markdown_fence(trimmed);
    let mut out = format!("- [tool] {name}:\n  {fence}sh\n");
    for line in trimmed.lines() {
        if line.is_empty() {
            out.push('\n');
        } else {
            out.push_str("  ");
            out.push_str(line);
            out.push('\n');
        }
    }
    out.push_str(&format!("  {fence}\n"));
    out
}

/// Return a backtick fence strictly longer than any backtick run inside `body` (at least 3).
fn markdown_fence(body: &str) -> String {
    let mut max_run = 0usize;
    let mut run = 0usize;
    for ch in body.chars() {
        if ch == '`' {
            run += 1;
            max_run = max_run.max(run);
        } else {
            run = 0;
        }
    }
    "`".repeat(max_run.max(2) + 1)
}

fn format_history_tool_use(name: &str, input: &serde_json::Value) -> String {
    match name {
        "Bash" => {
            let cmd = input.get("command").and_then(|v| v.as_str()).unwrap_or("");
            format_history_command(name, cmd)
        }
        "Read" | "Edit" | "View" => {
            let p = input.get("path").and_then(|v| v.as_str()).unwrap_or("").trim();
            format!("- [tool] {name}: {p}\n")
        }
        "Web" => {
            let field = |k: &str| input.get(k).and_then(|v| v.as_str()).unwrap_or("").trim();
            if !field("url").is_empty() {
                return format!("- [tool] Web: fetch: {}\n", field("url"));
            }
            let detail = match field("provider") {
                "" | "auto" => format!("search: {}", field("query")),
                p => format!("search: {} [{p}]", field("query")),
            };
            format!("- [tool] Web: {detail}\n")
        }
        _ => format!("- [tool] {name}: {}\n", one_line(&input.to_string(), 500)),
    }
}

fn format_history_acp_tool(name: &str, summary: &str, input: &str) -> String {
    if name.eq_ignore_ascii_case("execute") || name.eq_ignore_ascii_case("bash") {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(input) {
            for key in ["CommandLine", "command", "cmd"] {
                if let Some(cmd) = val.get(key).and_then(|v| v.as_str()) {
                    if !cmd.trim().is_empty() {
                        return format_history_command(name, cmd);
                    }
                }
            }
        }
    }
    let clean = summary.split_whitespace().collect::<Vec<_>>().join(" ");
    if !clean.is_empty() {
        format!("- [tool] {name}: {clean}\n")
    } else {
        format!("- [tool] {name}: {}\n", one_line(input, 200))
    }
}

/// Verbatim user-typed text of a message (tool results dropped; images noted).
fn user_text(m: &Message) -> String {
    let mut parts: Vec<String> = Vec::new();
    for b in &m.content {
        match b {
            ContentBlock::Text { text } if !text.trim().is_empty() => {
                parts.push(text.trim().to_string())
            }
            ContentBlock::Image { source_path, .. } => parts.push(match source_path {
                Some(p) => format!("[image: {p}]"),
                None => "[image]".to_string(),
            }),
            _ => {}
        }
    }
    parts.join("\n")
}

/// Rewrite `.zoe/history.md` from the full timeline (symlink-safe, atomic).
pub fn write_history_atomic(workdir: &Path, timeline: &[TimelineEntry]) -> Result<()> {
    write_zoe_file_atomic(workdir, "history.md", &render_history_markdown(timeline))
}

/// `true` for the synthetic first message of a post-`/clear` or post-`/compact` context.
fn is_handoff_message(text: &str) -> bool {
    text.starts_with(crate::session::CLEAR_BRIEF_HEADER)
        || text.starts_with(crate::session::COMPACT_SUMMARY_HEADER)
}

/// Last `max_turns` user↔assistant exchanges of the session `timeline`, verbatim (user text +
/// final assistant text, or a `[tools: ...]` note for tool-only turns), capped at `max_chars`
/// characters. Seamless `/clear` and `/compact` boundaries are crossed, so consecutive clears
/// keep earlier turns; only a blank `/clear` (no handoff) starts a true clean slate.
/// When over budget, older turns are dropped first; a single oversized newest turn is elided
/// in the middle so both the request and the latest answer survive.
pub fn extract_recent_tail(timeline: &[TimelineEntry], max_turns: usize, max_chars: usize) -> String {
    struct Turn {
        user: String,
        assistant: Option<String>,
        tools: Vec<String>,
    }
    let start = timeline
        .iter()
        .rposition(|e| {
            matches!(e, TimelineEntry::Boundary { kind: BoundaryKind::Clear, summary: None })
        })
        .map_or(0, |i| i + 1);
    let messages = timeline[start..].iter().filter_map(|e| match e {
        TimelineEntry::Message { message: m, .. } => Some(m),
        TimelineEntry::Boundary { .. } | TimelineEntry::Notice { .. } => None,
    });
    let mut turns: Vec<Turn> = Vec::new();
    for m in messages {
        match m.role {
            Role::User => {
                let text = user_text(m);
                if text.is_empty() || is_handoff_message(&text) {
                    continue;
                }
                turns.push(Turn { user: text, assistant: None, tools: Vec::new() });
            }
            Role::Assistant => {
                let Some(t) = turns.last_mut() else { continue };
                let text = m.text_summary();
                if !text.trim().is_empty() {
                    t.assistant = Some(text.trim().to_string());
                }
                for b in &m.content {
                    match b {
                        ContentBlock::ToolUse { name, .. } | ContentBlock::AcpTool { name, .. }
                            if !t.tools.contains(name) =>
                        {
                            t.tools.push(name.clone());
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    let rendered: Vec<String> = turns
        .iter()
        .map(|t| {
            let reply = match (&t.assistant, t.tools.is_empty()) {
                (Some(a), _) => a.clone(),
                (None, false) => format!("[tools: {}]", t.tools.join(", ")),
                (None, true) => "(no reply)".to_string(),
            };
            format!("**User:** {}\n\n**Assistant:** {reply}", t.user)
        })
        .collect();
    const SEP: &str = "\n\n";
    let mut kept: Vec<String> = Vec::new();
    let mut used = 0usize;
    for r in rendered.iter().rev().take(max_turns) {
        let extra = r.chars().count() + if kept.is_empty() { 0 } else { SEP.len() };
        if used + extra <= max_chars {
            used += extra;
            kept.push(r.clone());
        } else {
            if kept.is_empty() {
                kept.push(elide_middle(r, max_chars));
            }
            break;
        }
    }
    kept.reverse();
    kept.join(SEP)
}

/// Keep the head and tail of `s` within `max_chars` characters, marking the cut.
fn elide_middle(s: &str, max_chars: usize) -> String {
    const MARK: &str = "\n[… truncated …]\n";
    let mark = MARK.chars().count();
    if max_chars <= mark {
        return truncate_chars(s, max_chars).to_string();
    }
    let budget = max_chars - mark;
    let head = truncate_chars(s, budget / 2);
    let tail_n = budget - head.chars().count();
    let total = s.chars().count();
    let tail_start = s.char_indices().nth(total - tail_n).map_or(s.len(), |(i, _)| i);
    format!("{head}{MARK}{}", &s[tail_start..])
}

/// Pointer line to the searchable log, carried in the `/clear` handoff.
pub const HISTORY_POINTER: &str = "Full searchable conversation log: .zoe/history.md (use Bash/rg \
or Read if you need exact earlier details or decisions).";

/// Compose the seamless `/clear` handoff, ordered most- to least-stable so the prompt-cache
/// prefix survives frequent clears: history pointer (static), rolling brief, verbatim tail.
/// `None` only when all three are empty.
pub fn compose_clear_handoff(
    brief: Option<&str>,
    recent_tail: &str,
    has_history: bool,
) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    if has_history {
        parts.push(HISTORY_POINTER.to_string());
    }
    if let Some(b) = brief.map(str::trim).filter(|b| !b.is_empty()) {
        parts.push(b.to_string());
    }
    let tail = recent_tail.trim();
    if !tail.is_empty() {
        parts.push(format!("## Recent Conversation (verbatim)\n{tail}"));
    }
    (!parts.is_empty()).then(|| parts.join("\n\n"))
}

/// Instruction for (re)writing the brief. Rewrites, never appends.
pub const BRIEF_PROMPT: &str = "Rewrite the rolling project brief `.zoe/brief.md` so a fresh model \
instance that sees ONLY the brief can pick the work up seamlessly. Do not call tools. Output only \
the brief in Markdown (no preamble, no code fences), REPLACING the previous brief rather than \
appending to it, with exactly these four sections:\n\
## Current Goal & Why\n\
What the operator is trying to achieve and why, as close to their own words as possible.\n\
## Settled Decisions & Constraints\n\
Rulings, operator constraints, and approaches rejected or deferred (with why).\n\
## Repo State\n\
Concrete file paths, recent commit hashes, what is done and verified.\n\
## Active Thread & Next Step\n\
What is in progress, open questions, and the concrete next action.\n\
Keep concrete paths, commit hashes, decisions, and open questions. Drop verbose build/test logs, \
pleasantries, and superseded details.\n\
Copy unchanged sections (especially `## Current Goal & Why` and `## Settled Decisions & \
Constraints`) verbatim from the previous brief without rephrasing; edit only lines where \
something actually changed, so the brief stays prompt-cache stable across `/clear`s.";

const BRIEF_SYSTEM_PROMPT: &str = "You maintain a concise rolling project brief for a coding \
agent. You merge the latest turn into the previous brief and output only the updated brief.";

/// Full rewrite instruction with the character budget, git state, and (optionally) the
/// previous brief and latest-turn snapshot.
pub fn brief_instruction(
    max_chars: usize,
    existing: Option<&str>,
    git: &str,
    turn: Option<&str>,
) -> String {
    let mut s = format!(
        "{BRIEF_PROMPT}\nHard limit: {max_chars} characters; stay well under it.\n"
    );
    s.push_str("\n# Previous brief\n");
    s.push_str(existing.unwrap_or("(none yet)"));
    s.push_str("\n\n# Git state (sandboxed)\n");
    s.push_str(git);
    if let Some(t) = turn {
        s.push_str("\n\n# Latest turn\n");
        s.push_str(t);
    }
    s
}

/// Sandboxed `git log -n 5 --oneline` + `git status -s`. Runs under Law 2 because repo-local
/// git config is agent-writable and must never execute in the unconfined main process.
pub async fn git_snapshot(physics: &PhysicsRuntime) -> String {
    let git = |args: &str| format!("git --no-pager -c core.fsmonitor=false {args}");
    let mut out = String::new();
    match physics.run_readonly(&git("log -n 5 --oneline")).await {
        Ok((0, log, _)) => {
            out.push_str("$ git log -n 5 --oneline\n");
            out.push_str(String::from_utf8_lossy(&log).trim_end());
        }
        _ => return "(not a git repository or git unavailable)".to_string(),
    }
    if let Ok((0, st, _)) = physics.run_readonly(&git("status -s")).await {
        let st = String::from_utf8_lossy(&st);
        let st = st.trim_end();
        out.push_str("\n$ git status -s\n");
        out.push_str(if st.is_empty() { "(clean)" } else { cap_bytes(st, GIT_STATUS_MAX_BYTES) });
    }
    out
}

fn cap_bytes(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut cut = max;
    while !s.is_char_boundary(cut) {
        cut -= 1;
    }
    &s[..cut]
}

fn one_line(s: &str, max_chars: usize) -> String {
    let first = s.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim();
    let cut = truncate_chars(first, max_chars);
    if cut.len() < first.len() || s.trim().lines().count() > 1 {
        format!("{cut} …")
    } else {
        cut.to_string()
    }
}

/// Compact snapshot of one turn: user prompt, assistant text, and tool call summaries
/// (thinking, reasoning items, images, and full tool outputs are dropped). Capped at ~12KB.
pub fn turn_snapshot(messages: &[Message]) -> String {
    let mut out = String::new();
    for m in messages {
        for b in &m.content {
            match (m.role, b) {
                (Role::User, ContentBlock::Text { text }) if !text.trim().is_empty() => {
                    out.push_str("User: ");
                    out.push_str(truncate_chars(text.trim(), 4000));
                    out.push('\n');
                }
                (Role::Assistant, ContentBlock::Text { text }) if !text.trim().is_empty() => {
                    out.push_str("Assistant: ");
                    out.push_str(truncate_chars(text.trim(), 6000));
                    out.push('\n');
                }
                (_, ContentBlock::ToolUse { name, input, .. }) => {
                    out.push_str(&format!("- {name}: {}\n", one_line(&summarize_call(name, input), 200)));
                }
                (_, ContentBlock::AcpTool { name, summary, is_error, .. }) => {
                    let tag = if *is_error { "error" } else { "ok" };
                    out.push_str(&format!("- {name}: {} ({tag})\n", one_line(summary, 200)));
                }
                (_, ContentBlock::ToolResult { content, is_error, .. }) => {
                    let tag = if *is_error { "error" } else { "ok" };
                    out.push_str(&format!("  -> {tag}: {}\n", one_line(content, 160)));
                }
                _ => {}
            }
        }
    }
    if out.len() > TURN_SNAPSHOT_MAX_BYTES {
        let mut s = cap_bytes(&out, TURN_SNAPSHOT_MAX_BYTES).to_string();
        s.push_str("\n[turn snapshot truncated]");
        return s;
    }
    out
}

/// Background update: ask `provider` (a tool-free, standalone request) to merge the latest
/// turn into the previous brief, then save it atomically. Returns the written brief.
pub async fn update_brief(
    provider: &dyn LlmProvider,
    workdir: &Path,
    git: &str,
    turn: &str,
    max_chars: usize,
) -> Result<String> {
    let existing = read_brief(workdir);
    let messages = vec![Message::user_text(brief_instruction(
        max_chars,
        existing.as_deref(),
        git,
        Some(turn),
    ))];
    let req = CompletionRequest {
        system: BRIEF_SYSTEM_PROMPT,
        messages: &messages,
        tools: &[],
        session_id: "zoe-brief",
        max_tokens_override: None,
    };
    let text = crate::agent::collect_text(provider, req).await?;
    if text.is_empty() {
        bail!("brief model returned no text");
    }
    write_brief_atomic(workdir, &text, max_chars)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::StreamEvent;
    use tokio::sync::mpsc;

    #[test]
    fn atomic_write_caps_utf8_and_reads_back() {
        let dir = tempfile::tempdir().unwrap();
        let wd = dir.path();
        assert_eq!(read_brief(wd), None);

        let text = format!("## Current Goal & Why\n{}", "é".repeat(50));
        let written = write_brief_atomic(wd, &text, 30).unwrap();
        assert_eq!(written.chars().count(), 30);
        assert!(written.ends_with('é'));
        assert!(!wd.join(".zoe/brief.md.tmp").exists());
        assert_eq!(read_brief(wd).as_deref(), Some(written.as_str()));

        // Rewrite replaces, never appends.
        write_brief_atomic(wd, "  short brief  \n", 8000).unwrap();
        assert_eq!(read_brief(wd).as_deref(), Some("short brief"));

        fs::write(brief_path(wd), "  \n\t").unwrap();
        assert_eq!(read_brief(wd), None, "whitespace-only brief counts as missing");
        assert!(write_brief_atomic(wd, "   ", 100).is_err());
        assert_eq!(truncate_chars("你好世界", 2), "你好");
        assert_eq!(truncate_chars("ab", 10), "ab");
    }

    #[cfg(unix)]
    #[test]
    fn read_brief_refuses_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let wd = dir.path().join("wd");
        fs::create_dir_all(wd.join(".zoe")).unwrap();
        let secret = dir.path().join("secret.key");
        fs::write(&secret, "sk-secret").unwrap();
        std::os::unix::fs::symlink(&secret, brief_path(&wd)).unwrap();
        assert_eq!(read_brief(&wd), None);
        // A planted temp symlink is replaced, not followed.
        std::os::unix::fs::symlink(&secret, wd.join(".zoe/brief.md.tmp")).unwrap();
        write_brief_atomic(&wd, "fresh", 100).unwrap();
        assert_eq!(fs::read_to_string(&secret).unwrap(), "sk-secret");
        assert_eq!(read_brief(&wd).as_deref(), Some("fresh"));
    }

    #[test]
    fn turn_snapshot_keeps_text_and_tool_summaries_and_caps_size() {
        let msgs = vec![
            Message::user_text("fix the bug"),
            Message {
                role: Role::Assistant,
                content: vec![
                    ContentBlock::Thinking { text: "secret thoughts".into(), signature: None, text_blob: None, text_chars: None },
                    ContentBlock::Text { text: "Looking.".into() },
                    ContentBlock::ToolUse {
                        id: "t1".into(),
                        name: "Bash".into(),
                        input: serde_json::json!({ "command": "cargo test" }),
                        extra_content: None,
                    },
                ],
            },
            Message {
                role: Role::User,
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "t1".into(),
                    name: "Bash".into(),
                    content: "test result: ok\nlots\nof\nlog".into(),
                    is_error: false,
                    snapshot_step: None,
                    content_blob: None,
                }],
            },
        ];
        let snap = turn_snapshot(&msgs);
        assert!(snap.contains("User: fix the bug"));
        assert!(snap.contains("Assistant: Looking."));
        assert!(snap.contains("- Bash: "));
        assert!(snap.contains("-> ok: test result: ok …"));
        assert!(!snap.contains("secret thoughts") && !snap.contains("lots"));

        let big: Vec<Message> = (0..20).map(|_| Message::user_text("x".repeat(3000))).collect();
        let snap = turn_snapshot(&big);
        assert!(snap.len() <= TURN_SNAPSHOT_MAX_BYTES + 40);
        assert!(snap.ends_with("[turn snapshot truncated]"));
    }

    fn tool_use(id: &str, cmd: &str) -> ContentBlock {
        ContentBlock::ToolUse {
            id: id.into(),
            name: "Bash".into(),
            input: serde_json::json!({ "command": cmd }),
            extra_content: None,
        }
    }

    fn tool_result(id: &str, content: &str) -> Message {
        Message {
            role: Role::User,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: id.into(),
                name: "Bash".into(),
                content: content.into(),
                is_error: false,
                snapshot_step: None,
                content_blob: None,
            }],
        }
    }

    fn assistant(blocks: Vec<ContentBlock>) -> Message {
        Message { role: Role::Assistant, content: blocks }
    }

    fn text(t: &str) -> ContentBlock {
        ContentBlock::Text { text: t.into() }
    }

    fn thinking(t: &str) -> ContentBlock {
        ContentBlock::Thinking { text: t.into(), signature: None, text_blob: None, text_chars: None }
    }

    #[test]
    fn notices_never_reach_history_or_recent_tail() {
        let clean = vec![
            TimelineEntry::from(Message::user_text("hi")),
            TimelineEntry::from(assistant(vec![text("one")])),
            TimelineEntry::from(assistant(vec![text("two")])),
        ];
        let mut noisy = clean.clone();
        for i in [3, 2, 1, 0] {
            noisy.insert(i, TimelineEntry::Notice { text: "$ ls  (exit 0)".into(), is_error: false });
        }
        assert_eq!(render_history_markdown(&noisy), render_history_markdown(&clean));
        assert_eq!(extract_recent_tail(&noisy, 5, 1_000), extract_recent_tail(&clean, 5, 1_000));
    }

    #[test]
    fn history_markdown_keeps_text_and_tool_summaries_and_boundaries() {
        let tl = vec![
            TimelineEntry::from(Message::user_text("fix the parser\nkeep it fast")),
            TimelineEntry::from(assistant(vec![
                thinking("secret thoughts"),
                text("Running tests."),
                tool_use("t1", "cargo test"),
            ])),
            TimelineEntry::from(tool_result("t1", "BUILD LOG line 1\nline 2")),
            TimelineEntry::from(assistant(vec![text("All green.")])),
            TimelineEntry::Boundary { kind: BoundaryKind::Clear, summary: Some("brief body".into()) },
            TimelineEntry::from(Message::user_text("next: docs")),
            TimelineEntry::from(assistant(vec![text("Done.")])),
            TimelineEntry::Boundary { kind: BoundaryKind::Compact, summary: Some("sum".into()) },
        ];
        let md = render_history_markdown(&tl);
        assert!(md.contains("### Turn 1 — User\n\nfix the parser\nkeep it fast"));
        assert!(md.contains("### Turn 1 — Assistant\n\nRunning tests.\n\n- [tool] Bash: "));
        assert!(md.contains("cargo test"));
        assert!(md.contains("All green."));
        // A multi-step tool loop stays under one assistant header.
        assert_eq!(md.matches("### Turn 1 — Assistant").count(), 1);
        assert!(md.contains("--- [boundary: clear] ---"));
        assert!(md.contains("### Turn 2 — User\n\nnext: docs"));
        assert!(md.contains("### Turn 2 — Assistant\n\nDone."));
        assert!(md.ends_with("--- [boundary: compact] ---\n"));
        for gone in ["secret thoughts", "BUILD LOG", "brief body"] {
            assert!(!md.contains(gone), "{gone} must not be in history");
        }
        assert_eq!(md, render_history_markdown(&tl), "deterministic");
    }

    #[test]
    fn history_markdown_preserves_full_bash_and_acp_execute_commands() {
        let long_cmd = "rg -n 'EnableBracketedPaste|Event::Paste|KeyboardEnhancement|KeyCode::Enter' /Users/example/very/long/project/path/src/tui/mod.rs /Users/example/very/long/project/path/src/tui/render.rs --glob '*.rs'";
        let multi_cmd = "git commit -m 'fix(brief): keep full commands'\n\necho '```nested```'";
        let acp_cmd = "curl -fsSL https://api.github.com/repos/example/zoe/releases/tags/v0.3.0 | python3 -c \"import sys,json; print(json.load(sys.stdin)['tag_name'])\"";
        let tl = vec![
            TimelineEntry::from(Message::user_text("run diagnostics")),
            TimelineEntry::from(assistant(vec![
                tool_use("t1", long_cmd),
                tool_use("t2", multi_cmd),
                ContentBlock::ToolUse {
                    id: "t3".into(),
                    name: "Read".into(),
                    input: serde_json::json!({
                        "path": "/Users/example/a/very/deeply/nested/workspace/directory/structure/src/physics/snapshot.rs"
                    }),
                    extra_content: None,
                },
                ContentBlock::AcpTool {
                    id: "a1".into(),
                    name: "execute".into(),
                    summary: "curl -fsSL https://api.github.com/repos/example/zoe/releases/tags/v0.3.0 | p".into(),
                    input: serde_json::json!({ "CommandLine": acp_cmd }).to_string(),
                    output: "v0.3.0".into(),
                    is_error: false,
                    input_blob: None,
                    output_blob: None,
                },
            ])),
        ];
        let md = render_history_markdown(&tl);
        assert!(md.contains(&format!("- [tool] Bash: {long_cmd}\n")));
        assert!(md.contains("- [tool] Bash:\n  ````sh\n  git commit -m 'fix(brief): keep full commands'\n\n  echo '```nested```'\n  ````\n"));
        assert!(md.contains("- [tool] Read: /Users/example/a/very/deeply/nested/workspace/directory/structure/src/physics/snapshot.rs\n"));
        assert!(md.contains(&format!("- [tool] execute: {acp_cmd}\n")));
        assert!(!md.contains("v0.3.0\n\n")); // raw ACP output still omitted
    }

    #[test]
    fn write_history_atomic_writes_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let tl = vec![TimelineEntry::from(Message::user_text("hello"))];
        write_history_atomic(dir.path(), &tl).unwrap();
        let got = fs::read_to_string(history_path(dir.path())).unwrap();
        assert_eq!(got, render_history_markdown(&tl));
        assert!(got.contains("### Turn 1 — User\n\nhello"));
        assert!(!dir.path().join(".zoe/history.md.tmp").exists());
    }

    #[cfg(unix)]
    #[test]
    fn write_history_atomic_refuses_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let tl = vec![TimelineEntry::from(Message::user_text("hello"))];
        let secret = dir.path().join("secret.key");
        fs::write(&secret, "sk-secret").unwrap();

        // Planted links at the target and temp path are replaced, never followed.
        let wd = dir.path().join("wd");
        fs::create_dir_all(wd.join(".zoe")).unwrap();
        std::os::unix::fs::symlink(&secret, history_path(&wd)).unwrap();
        std::os::unix::fs::symlink(&secret, wd.join(".zoe/history.md.tmp")).unwrap();
        write_history_atomic(&wd, &tl).unwrap();
        assert_eq!(fs::read_to_string(&secret).unwrap(), "sk-secret");
        assert!(fs::symlink_metadata(history_path(&wd)).unwrap().file_type().is_file());

        // A symlinked `.zoe/` directory is refused outright.
        let wd2 = dir.path().join("wd2");
        let elsewhere = dir.path().join("elsewhere");
        fs::create_dir_all(&wd2).unwrap();
        fs::create_dir_all(&elsewhere).unwrap();
        std::os::unix::fs::symlink(&elsewhere, wd2.join(".zoe")).unwrap();
        assert!(write_history_atomic(&wd2, &tl).is_err());
        assert!(!elsewhere.join("history.md").exists());
    }

    fn tl(msgs: Vec<Message>) -> Vec<TimelineEntry> {
        msgs.into_iter().map(TimelineEntry::from).collect()
    }

    fn exchange(i: usize) -> Vec<TimelineEntry> {
        tl(vec![
            Message::user_text(format!("question {i}")),
            assistant(vec![text(&format!("answer {i}"))]),
        ])
    }

    #[test]
    fn recent_tail_crosses_seamless_boundaries_but_stops_at_blank_clear() {
        let handoff = |s: &str| TimelineEntry::from(Message::user_text(format!(
            "{}\n{s}",
            crate::session::CLEAR_BRIEF_HEADER
        )));
        let mut t = exchange(1);
        t.extend(exchange(2));
        t.push(TimelineEntry::Boundary { kind: BoundaryKind::Clear, summary: Some("b1".into()) });
        t.push(handoff("b1"));
        t.extend(exchange(3));
        // Consecutive seamless clears with no new turns in between.
        t.push(TimelineEntry::Boundary { kind: BoundaryKind::Clear, summary: Some("b2".into()) });
        t.push(TimelineEntry::Boundary { kind: BoundaryKind::Compact, summary: Some("s".into()) });
        let tail = extract_recent_tail(&t, 3, 4000);
        assert!(tail.starts_with("**User:** question 1\n\n**Assistant:** answer 1"), "{tail}");
        assert!(tail.ends_with("**User:** question 3\n\n**Assistant:** answer 3"));
        assert!(!tail.contains("b1") && !tail.contains(crate::session::CLEAR_BRIEF_HEADER));

        // `/clear --blank` is a true clean slate.
        t.push(TimelineEntry::Boundary { kind: BoundaryKind::Clear, summary: None });
        assert_eq!(extract_recent_tail(&t, 3, 4000), "");
        t.extend(exchange(4));
        assert_eq!(
            extract_recent_tail(&t, 3, 4000),
            "**User:** question 4\n\n**Assistant:** answer 4"
        );
    }

    #[test]
    fn recent_tail_keeps_last_turns_verbatim_without_noise() {
        let mut msgs = vec![Message::user_text(format!(
            "{}\nold brief",
            crate::session::CLEAR_BRIEF_HEADER
        ))];
        for i in 1..=4 {
            msgs.push(Message::user_text(format!("question {i}")));
            msgs.push(assistant(vec![thinking("hmm"), tool_use("t", "ls")]));
            msgs.push(tool_result("t", "RAW OUTPUT"));
            msgs.push(assistant(vec![text(&format!("answer {i}"))]));
        }
        msgs.push(Message::user_text("question 5"));
        msgs.push(assistant(vec![tool_use("t", "cargo build")]));
        msgs.push(tool_result("t", "RAW OUTPUT"));

        let tail = extract_recent_tail(&tl(msgs), 3, 4000);
        assert!(!tail.contains("question 2") && !tail.contains("old brief"));
        assert!(tail.starts_with("**User:** question 3\n\n**Assistant:** answer 3"));
        assert!(tail.contains("**User:** question 4\n\n**Assistant:** answer 4"));
        assert!(tail.ends_with("**User:** question 5\n\n**Assistant:** [tools: Bash]"));
        assert!(!tail.contains("RAW OUTPUT") && !tail.contains("hmm"));
        assert_eq!(extract_recent_tail(&[], 3, 4000), "");
    }

    #[test]
    fn recent_tail_respects_utf8_budget_keeping_newest() {
        let msgs = vec![
            Message::user_text("older"),
            assistant(vec![text(&"é".repeat(300))]),
            Message::user_text("newest 你好"),
            assistant(vec![text("ok")]),
        ];
        let tail = extract_recent_tail(&tl(msgs), 3, 100);
        assert_eq!(tail, "**User:** newest 你好\n\n**Assistant:** ok");

        // A single oversized newest turn is elided in the middle on char boundaries.
        let msgs = vec![
            Message::user_text(format!("ask {}", "界".repeat(500))),
            assistant(vec![text(&format!("{} final words", "é".repeat(500)))]),
        ];
        let tail = extract_recent_tail(&tl(msgs), 3, 120);
        assert!(tail.chars().count() <= 120);
        assert!(tail.starts_with("**User:** ask 界"));
        assert!(tail.ends_with("final words"));
        assert!(tail.contains("[… truncated …]"));
    }

    #[test]
    fn clear_handoff_combines_layers() {
        let h = compose_clear_handoff(Some("## Current Goal & Why\nship"), "**User:** hi", true)
            .unwrap();
        // Most-stable -> least-stable: pointer, brief, sliding tail.
        assert_eq!(
            h,
            format!(
                "{HISTORY_POINTER}\n\n## Current Goal & Why\nship\n\n\
                 ## Recent Conversation (verbatim)\n**User:** hi"
            )
        );
        let (p, b, r) = (
            h.find(HISTORY_POINTER).unwrap(),
            h.find("## Current Goal").unwrap(),
            h.find("## Recent Conversation").unwrap(),
        );
        assert!(p < b && b < r);
        assert!(h.contains("Full searchable conversation log: .zoe/history.md"));
        assert_eq!(compose_clear_handoff(Some("  "), "", false), None);
        assert_eq!(compose_clear_handoff(None, "", true).as_deref(), Some(HISTORY_POINTER));
        let only_tail = compose_clear_handoff(None, "x", false).unwrap();
        assert_eq!(only_tail, "## Recent Conversation (verbatim)\nx");
    }

    struct Fixed(&'static str);

    #[async_trait::async_trait]
    impl LlmProvider for Fixed {
        fn model_name(&self) -> &str {
            "fixed"
        }
        async fn stream(
            &self,
            req: CompletionRequest<'_>,
            tx: mpsc::UnboundedSender<StreamEvent>,
        ) -> Result<()> {
            let prompt = req.messages[0].text_summary();
            assert!(req.tools.is_empty());
            assert!(prompt.contains("## Active Thread & Next Step"));
            assert!(prompt.contains("# Previous brief\nold brief"));
            assert!(prompt.contains("# Latest turn\nUser: hi"));
            let _ = tx.send(StreamEvent::TextDelta(self.0.into()));
            Ok(())
        }
    }

    #[tokio::test]
    async fn update_brief_merges_previous_brief_and_writes() {
        let dir = tempfile::tempdir().unwrap();
        write_brief_atomic(dir.path(), "old brief", 100).unwrap();
        let out = update_brief(&Fixed("## Current Goal & Why\nnew"), dir.path(), "(clean)", "User: hi\n", 100)
            .await
            .unwrap();
        assert_eq!(out, "## Current Goal & Why\nnew");
        assert_eq!(read_brief(dir.path()).as_deref(), Some(out.as_str()));
    }
}
