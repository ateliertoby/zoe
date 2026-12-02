//! Rolling project brief: a single, explicit, human-readable `<workdir>/.zoe/brief.md`.
//!
//! The brief is never injected into the system prompt (which stays static so the prompt cache
//! keeps hitting). It is only carried into the model context by a seamless `/clear`, as the
//! first user message after the `Clear` boundary.

use crate::physics::PhysicsRuntime;
use crate::provider::{CompletionRequest, LlmProvider};
use crate::session::{ContentBlock, Message, Role};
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

/// Write the brief atomically (`brief.md.tmp` then rename), capped at `max_chars` characters.
/// Returns the text actually written.
pub fn write_brief_atomic(workdir: &Path, text: &str, max_chars: usize) -> Result<String> {
    let dir = workdir.join(".zoe");
    if is_symlink(&dir) {
        bail!("refusing to write brief: {} is a symlink", dir.display());
    }
    fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let body = truncate_chars(text.trim(), max_chars).trim_end().to_string();
    if body.is_empty() {
        bail!("refusing to write an empty brief");
    }
    let tmp = dir.join("brief.md.tmp");
    // `create_new` (O_EXCL) never follows a pre-planted symlink at the temp path.
    let _ = fs::remove_file(&tmp);
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .with_context(|| format!("create {}", tmp.display()))?;
    f.write_all(body.as_bytes())?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    drop(f);
    // rename(2) replaces the destination entry itself, never a symlink's target.
    fs::rename(&tmp, brief_path(workdir)).context("rename brief.md.tmp -> brief.md")?;
    Ok(body)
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
pleasantries, and superseded details.";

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
                    ContentBlock::Thinking { text: "secret thoughts".into(), signature: None },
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
