use crate::physics::PhysicsRuntime;
use crate::provider::{CompletionRequest, LlmProvider, StreamEvent, Usage};
use crate::session::{BoundaryKind, ContentBlock, Message, Role, Session};
use crate::tools::{execute_tool, summarize_call, tool_definitions};
use anyhow::Result;
use serde_json::Value;
use std::path::{Path, PathBuf};
use tokio::sync::mpsc;

const MAX_TOOL_ROUNDS: usize = 50;

/// Events streamed by `Agent::send_turn` for any frontend (CLI, headless, or M3 TUI).
#[derive(Debug, Clone)]
pub enum AgentEvent {
    ThinkingDelta(String),
    TextDelta(String),
    ToolStart {
        id: String,
        name: String,
        summary: String,
        input: Value,
    },
    ToolDone {
        id: String,
        name: String,
        is_error: bool,
        output: String,
        snapshot_step: Option<usize>,
        diff_summary: Option<String>,
    },
    Usage(Usage),
    QuotaInfo(String),
    TurnFinished,
}

pub struct Agent {
    workdir: PathBuf,
    provider: Box<dyn LlmProvider>,
    session: Session,
    physics: PhysicsRuntime,
    system_prompt: String,
    user_agents: Option<PathBuf>,
}

impl Agent {
    pub fn new(
        workdir: PathBuf,
        provider: Box<dyn LlmProvider>,
        session: Session,
        physics: PhysicsRuntime,
    ) -> Self {
        let user_agents = std::env::var_os("HOME")
            .map(PathBuf::from)
            .map(|h| h.join(".config").join("zoe").join("AGENTS.md"));
        let system_prompt = build_system_prompt(
            &workdir,
            provider.model_name(),
            provider.reasoning_effort(),
            user_agents.as_deref(),
        );
        Self {
            workdir,
            provider,
            session,
            physics,
            system_prompt,
            user_agents,
        }
    }

    pub fn model_name(&self) -> &str {
        self.provider.model_name()
    }

    pub fn reasoning_effort(&self) -> Option<&str> {
        self.provider.reasoning_effort()
    }

    pub fn workdir(&self) -> &Path {
        &self.workdir
    }

    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    /// Hot-swap the active model provider and refresh the system prompt so the
    /// `Active model:` line reflects the new model and effort on the next turn.
    pub fn set_provider(&mut self, provider: Box<dyn LlmProvider>) {
        self.provider = provider;
        self.system_prompt = build_system_prompt(
            &self.workdir,
            self.provider.model_name(),
            self.provider.reasoning_effort(),
            self.user_agents.as_deref(),
        );
    }

    /// Append an independent reviewer's verdict to the session so the main model can
    /// adjudicate it on the next turn.
    pub fn record_review_note(&mut self, reviewer_label: &str, review: &str) -> Result<()> {
        self.session.push(Message::user_text(format!(
            "[Independent review by {reviewer_label}]:\n{review}"
        )))
    }

    /// Collect the diff to review. All `git` invocations run inside the Law 2 sandbox because
    /// repo-local git config (`diff.external`, filters, fsmonitor) is agent-writable and must
    /// never execute in the unconfined main process that can read the secrets vault.
    pub async fn collect_review_payload(&self) -> Result<String> {
        let git = |args: &str| format!("git --no-pager -c core.fsmonitor=false {args}");
        let (code, status, err) = self
            .physics
            .run_readonly(&git("status --porcelain"))
            .await?;
        if code != 0 {
            anyhow::bail!(
                "`git status` failed in {}: {}",
                self.workdir.display(),
                String::from_utf8_lossy(&err).trim()
            );
        }
        let status = String::from_utf8_lossy(&status).into_owned();

        let mut payload = String::new();
        if status.trim().is_empty() {
            let (_, out, _) = self
                .physics
                .run_readonly(&git("show --stat --patch --no-ext-diff --no-textconv HEAD"))
                .await?;
            payload.push_str("# No local changes; reviewing last commit (git show HEAD)\n\n");
            payload.push_str(&String::from_utf8_lossy(&out));
        } else {
            payload.push_str("# git status --porcelain\n");
            payload.push_str(&status);
            let (_, out, _) = self
                .physics
                .run_readonly(&git("diff HEAD --no-ext-diff --no-textconv"))
                .await?;
            payload.push_str("\n# git diff HEAD (staged + unstaged)\n");
            payload.push_str(&String::from_utf8_lossy(&out));

            let (_, list, _) = self
                .physics
                .run_readonly(&git("ls-files --others --exclude-standard -z"))
                .await?;
            let mut budget = REVIEW_UNTRACKED_BUDGET;
            for raw in list.split(|b| *b == 0).filter(|p| !p.is_empty()).take(64) {
                if budget == 0 {
                    break;
                }
                let Ok(rel) = std::str::from_utf8(raw) else { continue };
                // Read through the sandbox too: an untracked symlink must not be able to pull
                // vault contents into a prompt sent to an external reviewer.
                let cmd = format!("head -c {budget} -- {}", shell_quote(rel));
                let Ok((0, bytes, _)) = self.physics.run_readonly(&cmd).await else {
                    continue;
                };
                let Some(text) = text_prefix(&bytes) else { continue };
                if text.is_empty() {
                    continue;
                }
                budget = budget.saturating_sub(bytes.len());
                payload.push_str(&format!("\n# untracked file: {rel}\n{text}\n"));
            }
        }
        Ok(truncate_utf8(payload, REVIEW_MAX_BYTES))
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    pub fn physics(&self) -> &PhysicsRuntime {
        &self.physics
    }

    pub fn physics_mut(&mut self) -> &mut PhysicsRuntime {
        &mut self.physics
    }

    /// Start a fresh model context (`/clear`); the on-disk timeline is preserved.
    pub fn clear_context(&mut self) -> Result<()> {
        self.session.push_boundary(BoundaryKind::Clear, None)
    }

    /// Summarize the current context into a handoff note (`/compact [focus]`) with a
    /// single tool-free request, then append a `Compact` boundary carrying that summary.
    pub async fn compact_context(&mut self, focus: Option<&str>) -> Result<String> {
        let mut messages = self.session.context_messages();
        if messages.is_empty() {
            anyhow::bail!("nothing to compact in current context");
        }
        let mut instruction = String::from(COMPACT_PROMPT);
        if let Some(f) = focus.map(str::trim).filter(|f| !f.is_empty()) {
            instruction.push_str(&format!("\n\nPay particular attention to: {f}"));
        }
        // Keep strict user/assistant alternation for providers that require it.
        match messages.last_mut() {
            Some(last) if last.role == Role::User => {
                last.content.push(ContentBlock::Text { text: instruction })
            }
            _ => messages.push(Message::user_text(instruction)),
        }
        let req = CompletionRequest {
            system: &self.system_prompt,
            messages: &messages,
            tools: &[],
            session_id: self.session.id(),
        };
        let summary = collect_text(self.provider.as_ref(), req).await?;
        if summary.is_empty() {
            anyhow::bail!("compaction returned no text");
        }
        self.session
            .push_boundary(BoundaryKind::Compact, Some(summary.clone()))?;
        Ok(summary)
    }

    /// Run one full user turn (including multi-round tool calls) and emit events to `events`.
    pub async fn send_turn(
        &mut self,
        user_prompt: &str,
        events: mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<()> {
        self.session.push(Message::user_text(user_prompt))?;
        let tools = tool_definitions();

        for _round in 0..MAX_TOOL_ROUNDS {
            let (tx, mut rx) = mpsc::unbounded_channel::<StreamEvent>();
            let context = self.session.context_messages();
            let req = CompletionRequest {
                system: &self.system_prompt,
                messages: &context,
                tools: &tools,
                session_id: self.session.id(),
            };

            let events_fwd = events.clone();
            let collector = tokio::spawn(async move {
                let mut thinking = String::new();
                let mut thinking_sig: Option<String> = None;
                let mut reasoning_items: Vec<(String, Vec<Value>)> = Vec::new();
                let mut text = String::new();
                let mut tool_calls: Vec<(String, String, Value, Option<Value>)> = Vec::new();

                while let Some(ev) = rx.recv().await {
                    match ev {
                        StreamEvent::ThinkingDelta(d) => {
                            thinking.push_str(&d);
                            let _ = events_fwd.send(AgentEvent::ThinkingDelta(d));
                        }
                        StreamEvent::ThinkingSignature(s) => {
                            thinking_sig
                                .get_or_insert_with(String::new)
                                .push_str(&s);
                        }
                        StreamEvent::ReasoningItem {
                            encrypted_content,
                            summary,
                        } => {
                            reasoning_items.push((encrypted_content, summary));
                        }
                        StreamEvent::TextDelta(d) => {
                            text.push_str(&d);
                            let _ = events_fwd.send(AgentEvent::TextDelta(d));
                        }
                        StreamEvent::ToolCall {
                            id,
                            name,
                            input,
                            extra_content,
                        } => {
                            tool_calls.push((id, name, input, extra_content));
                        }
                        StreamEvent::Usage(u) => {
                            let _ = events_fwd.send(AgentEvent::Usage(u));
                        }
                        StreamEvent::QuotaInfo(q) => {
                            let _ = events_fwd.send(AgentEvent::QuotaInfo(q));
                        }
                    }
                }
                (thinking, thinking_sig, reasoning_items, text, tool_calls)
            });

            self.provider.stream(req, tx).await?;
            let (thinking, thinking_sig, reasoning_items, text, tool_calls) = collector.await?;

            // Assemble and persist the assistant message.
            let mut assistant_blocks = Vec::new();
            if !thinking.is_empty() {
                assistant_blocks.push(ContentBlock::Thinking {
                    text: thinking,
                    signature: thinking_sig,
                });
            }
            // Codex encrypted reasoning items must stay ahead of output/function_call items.
            for (encrypted_content, summary) in reasoning_items {
                assistant_blocks.push(ContentBlock::ReasoningItem {
                    encrypted_content,
                    summary,
                });
            }
            if !text.is_empty() {
                assistant_blocks.push(ContentBlock::Text { text });
            }
            for (id, name, input, extra_content) in &tool_calls {
                assistant_blocks.push(ContentBlock::ToolUse {
                    id: id.clone(),
                    name: name.clone(),
                    input: input.clone(),
                    extra_content: extra_content.clone(),
                });
            }
            if !assistant_blocks.is_empty() {
                self.session.push(Message {
                    role: Role::Assistant,
                    content: assistant_blocks,
                })?;
            }

            if tool_calls.is_empty() {
                break;
            }

            // Execute tool calls sequentially so each mutation maps to a distinct APFS snapshot step.
            let mut result_blocks = Vec::new();
            for (id, name, input, _extra) in tool_calls {
                let summary = summarize_call(&name, &input);
                let _ = events.send(AgentEvent::ToolStart {
                    id: id.clone(),
                    name: name.clone(),
                    summary,
                    input: input.clone(),
                });

                let exec = execute_tool(&name, &input, &self.workdir, &mut self.physics).await;
                let _ = events.send(AgentEvent::ToolDone {
                    id: id.clone(),
                    name: name.clone(),
                    is_error: exec.is_error,
                    output: exec.content.clone(),
                    snapshot_step: exec.snapshot_step,
                    diff_summary: exec.diff_summary,
                });

                result_blocks.push(ContentBlock::ToolResult {
                    tool_use_id: id,
                    name,
                    content: exec.content,
                    is_error: exec.is_error,
                    snapshot_step: exec.snapshot_step,
                });
                result_blocks.extend(exec.extra_blocks);
            }

            self.session.push(Message {
                role: Role::User,
                content: result_blocks,
            })?;
        }

        let _ = events.send(AgentEvent::TurnFinished);
        Ok(())
    }
}

const COMPACT_PROMPT: &str = "Context compaction: write a concise, structured handoff summary of \
this conversation so a fresh model instance can continue the work seamlessly. Do not call tools. \
Use exactly these sections:\n\
## Current Goal\n\
## Key Decisions\n\
## Files & State (paths touched, what changed, build/test status)\n\
## Next Steps\n\
Be specific (exact paths, commands, identifiers) and omit pleasantries.";

/// Stream a tool-free request and return its trimmed text output.
async fn collect_text(provider: &dyn LlmProvider, req: CompletionRequest<'_>) -> Result<String> {
    let (tx, mut rx) = mpsc::unbounded_channel::<StreamEvent>();
    let collector = tokio::spawn(async move {
        let mut text = String::new();
        while let Some(ev) = rx.recv().await {
            if let StreamEvent::TextDelta(d) = ev {
                text.push_str(&d);
            }
        }
        text
    });
    provider.stream(req, tx).await?;
    Ok(collector.await?.trim().to_string())
}

const REVIEW_MAX_BYTES: usize = 64 * 1024;
const REVIEW_UNTRACKED_BUDGET: usize = 16 * 1024;

const REVIEW_SYSTEM_PROMPT: &str = "You are an independent senior code reviewer. Inspect the diff strictly for:\n\
1. Real bugs or regressions.\n\
2. Violations of the stated spec or of safety boundaries (sandboxing, secret isolation, data loss).\n\
3. Missing edge-case or error handling that would actually break in practice.\n\n\
Do NOT nitpick style, naming, or formatting. Do NOT invent theoretical micro-edge-cases or suggest \
over-engineering. Be concise: list each real issue with file/location and a one-line fix direction. \
If there are no real issues, say so briefly.\n\
End with exactly one final line: `Verdict: OK` or `Verdict: NEEDS FIXES`.";

/// Send a single-turn, tool-free review request to `reviewer` and return its text output.
pub async fn run_review(reviewer: &dyn LlmProvider, payload: &str) -> Result<String> {
    let messages = vec![Message::user_text(format!(
        "Review the following changes:\n\n```diff\n{payload}\n```"
    ))];
    let session_id = format!(
        "review-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or_default()
    );
    let req = CompletionRequest {
        system: REVIEW_SYSTEM_PROMPT,
        messages: &messages,
        tools: &[],
        session_id: &session_id,
    };
    let text = collect_text(reviewer, req).await?;
    if text.is_empty() {
        anyhow::bail!("reviewer returned no text");
    }
    Ok(text)
}

/// Truncate `s` to at most `max` bytes on a UTF-8 char boundary, appending a note if cut.
fn truncate_utf8(mut s: String, max: usize) -> String {
    if s.len() <= max {
        return s;
    }
    let mut cut = max;
    while !s.is_char_boundary(cut) {
        cut -= 1;
    }
    s.truncate(cut);
    s.push_str("\n\n[truncated: diff exceeded 64KB]\n");
    s
}

/// Decode a (possibly mid-char truncated) byte prefix as UTF-8 text; `None` if binary.
fn text_prefix(bytes: &[u8]) -> Option<&str> {
    if bytes.contains(&0) {
        return None;
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => Some(s),
        // Incomplete trailing char from the byte-budget cut is fine; anything else is binary.
        Err(e) if e.error_len().is_none() => std::str::from_utf8(&bytes[..e.valid_up_to()]).ok(),
        Err(_) => None,
    }
}

fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn build_system_prompt(
    workdir: &Path,
    model_name: &str,
    reasoning_effort: Option<&str>,
    user_agents_path: Option<&Path>,
) -> String {
    let model_line = match reasoning_effort {
        Some(eff) if !eff.is_empty() => format!("Active model: {model_name} (effort: {eff})"),
        _ => format!("Active model: {model_name}"),
    };

    let mut prompt = format!(
        "You are a capable coding agent working inside the user's machine.\n\
         Working directory: {}\n\
         {model_line}\n\n\
         Tools:\n\
         - Bash: primary tool for shell commands, git, builds, tests, search (`rg`, `fd`, `git ls-files`).\n\
         - Read: read text files with line numbers.\n\
         - Edit: surgically edit files (or pass empty old_string to create/overwrite).\n\
         - View: inspect images (PNG, JPEG, GIF, WebP).\n\n\
         Safety net:\n\
         - Every Bash command and Edit is automatically snapshotted on disk (CoW) so local changes are always reversible.\n\
         - Outbound GET/fetch requests pass freely; irreversible outbound requests (POST/PUT/PATCH/DELETE/git push) pause for operator approval.\n\
         - Work naturally, verify your changes with real builds/tests, and be concise.",
        workdir.display()
    );

    if let Some(path) = user_agents_path {
        if let Some(text) = read_nonempty_agents(path) {
            prompt.push_str("\n\n# User instructions (~/.config/zoe/AGENTS.md)\n");
            prompt.push_str(&text);
        }
    }

    let project_agents = workdir.join("AGENTS.md");
    if let Some(text) = read_nonempty_agents(&project_agents) {
        prompt.push_str("\n\n# Project instructions (AGENTS.md)\n");
        prompt.push_str(&text);
    }

    prompt
}

fn read_nonempty_agents(path: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_prompt_includes_model_effort_and_both_agents_layers() {
        let dir = tempfile::tempdir().unwrap();
        let user_agents = dir.path().join("user_AGENTS.md");
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        std::fs::write(&user_agents, "Always be concise.\n").unwrap();
        std::fs::write(workdir.join("AGENTS.md"), "Keep only 4 tools.\n").unwrap();

        let prompt = build_system_prompt(&workdir, "gemini-4-neon", Some("medium"), Some(&user_agents));
        assert!(prompt.contains("Active model: gemini-4-neon (effort: medium)"));
        assert!(prompt.contains("# User instructions (~/.config/zoe/AGENTS.md)\nAlways be concise."));
        assert!(prompt.contains("# Project instructions (AGENTS.md)\nKeep only 4 tools."));
    }

    struct MockProvider {
        model: &'static str,
        effort: Option<&'static str>,
    }

    #[async_trait::async_trait]
    impl LlmProvider for MockProvider {
        fn model_name(&self) -> &str {
            self.model
        }
        fn reasoning_effort(&self) -> Option<&str> {
            self.effort
        }
        async fn stream(
            &self,
            _req: CompletionRequest<'_>,
            tx: mpsc::UnboundedSender<StreamEvent>,
        ) -> Result<()> {
            let _ = tx.send(StreamEvent::TextDelta("Looks fine.\nVerdict: OK".into()));
            Ok(())
        }
    }

    #[tokio::test]
    async fn set_provider_refreshes_system_prompt_and_review_note_is_recorded() {
        let dir = tempfile::tempdir().unwrap();
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let store = dir.path().join("store");
        let approver: crate::physics::proxy::ApprovalCallback = std::sync::Arc::new(|_| {
            Box::pin(async { crate::physics::proxy::Decision::Deny })
        });
        let physics = PhysicsRuntime::start(&workdir, &store, false, approver).await.unwrap();
        let session = Session::create(&dir.path().join("sessions"), &workdir, "a").unwrap();
        let mut agent = Agent::new(
            workdir.clone(),
            Box::new(MockProvider { model: "model-a", effort: Some("low") }),
            session,
            physics,
        );
        assert!(agent.system_prompt().contains("Active model: model-a (effort: low)"));

        agent.set_provider(Box::new(MockProvider { model: "model-b", effort: Some("max") }));
        assert_eq!(agent.model_name(), "model-b");
        assert_eq!(agent.reasoning_effort(), Some("max"));
        assert!(agent.system_prompt().contains("Active model: model-b (effort: max)"));
        assert!(!agent.system_prompt().contains("model-a"));

        let review = run_review(&MockProvider { model: "sol", effort: None }, "diff").await.unwrap();
        agent.record_review_note("sol (high)", &review).unwrap();
        let last = agent.session().messages().last().unwrap();
        assert!(matches!(last.role, Role::User));
        assert!(last.text_summary().starts_with("[Independent review by sol (high)]:\nLooks fine."));
    }

    #[tokio::test]
    async fn compact_and_clear_context_append_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let approver: crate::physics::proxy::ApprovalCallback = std::sync::Arc::new(|_| {
            Box::pin(async { crate::physics::proxy::Decision::Deny })
        });
        let physics = PhysicsRuntime::start(&workdir, &dir.path().join("store"), false, approver)
            .await
            .unwrap();
        let session = Session::create(&dir.path().join("sessions"), &workdir, "m").unwrap();
        let mut agent = Agent::new(
            workdir,
            Box::new(MockProvider { model: "m", effort: None }),
            session,
            physics,
        );
        let err = agent.compact_context(None).await.unwrap_err();
        assert!(err.to_string().contains("nothing to compact"));

        agent.session_mut().push(Message::user_text("hi")).unwrap();
        let summary = agent.compact_context(Some("tests")).await.unwrap();
        let ctx = agent.session().context_messages();
        assert_eq!(ctx.len(), 1);
        assert!(ctx[0].text_summary().ends_with(&summary));

        agent.clear_context().unwrap();
        assert!(agent.session().context_messages().is_empty());
        let err = agent.compact_context(None).await.unwrap_err();
        assert!(err.to_string().contains("nothing to compact"));
    }

    #[tokio::test]
    async fn collect_review_payload_covers_worktree_untracked_and_head_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let workdir = std::fs::canonicalize(dir.path()).unwrap().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let git = |args: &[&str]| {
            let st = std::process::Command::new("git")
                .args(["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"])
                .args(args)
                .current_dir(&workdir)
                .output()
                .unwrap();
            assert!(st.status.success(), "{}", String::from_utf8_lossy(&st.stderr));
        };
        git(&["init", "-q"]);
        std::fs::write(workdir.join("a.txt"), "one\n").unwrap();
        std::fs::write(workdir.join(".gitignore"), ".zoe/\n").unwrap();
        git(&["add", "."]);
        git(&["commit", "-qm", "init"]);

        let approver: crate::physics::proxy::ApprovalCallback = std::sync::Arc::new(|_| {
            Box::pin(async { crate::physics::proxy::Decision::Deny })
        });
        let store = workdir.join(".zoe").join("store");
        let physics = PhysicsRuntime::start(&workdir, &store, false, approver).await.unwrap();
        let session = Session::create(&workdir.join(".zoe").join("sessions"), &workdir, "m").unwrap();
        let agent = Agent::new(
            workdir.clone(),
            Box::new(MockProvider { model: "m", effort: None }),
            session,
            physics,
        );

        let clean = agent.collect_review_payload().await.unwrap();
        assert!(clean.contains("git show HEAD"), "{clean}");
        assert!(clean.contains("+one"));

        std::fs::write(workdir.join("a.txt"), "two\n").unwrap();
        std::fs::write(workdir.join("new it's.txt"), "fresh\n").unwrap();
        std::fs::write(workdir.join("bin.dat"), [0u8, 1, 2]).unwrap();
        let dirty = agent.collect_review_payload().await.unwrap();
        assert!(dirty.contains("-one") && dirty.contains("+two"), "{dirty}");
        assert!(dirty.contains("# untracked file: new it's.txt\nfresh"), "{dirty}");
        assert!(!dirty.contains("# untracked file: bin.dat"), "binary untracked file must be skipped");
    }

    #[test]
    fn truncate_utf8_respects_char_boundary_and_marks_cut() {
        let s = "é".repeat(10); // 20 bytes
        let out = truncate_utf8(s, 5);
        assert!(out.starts_with("éé"));
        assert!(!out.starts_with("ééé"));
        assert!(out.contains("[truncated"));
        assert_eq!(truncate_utf8("short".into(), 64), "short");
    }

    #[test]
    fn text_prefix_accepts_cut_utf8_and_rejects_binary() {
        let bytes = "aé".as_bytes();
        assert_eq!(text_prefix(&bytes[..2]), Some("a"));
        assert_eq!(text_prefix(b"\x00\x01"), None);
        assert_eq!(text_prefix(&[0xff, 0x41]), None);
    }
}
