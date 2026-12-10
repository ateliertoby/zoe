use crate::acp::{AcpAccountChange, AcpClient};
use crate::claude::ClaudeClient;
use crate::config::{ProviderKind, ResolvedModel};
use crate::physics::PhysicsRuntime;
use crate::physics::snapshot::RewindReport;
use crate::provider::{CompletionRequest, LlmProvider, StreamEvent, Usage, build_provider};
use crate::session::{BoundaryKind, ContentBlock, Message, Role, Session, SessionAcpState};
use crate::tools::{execute_tool, summarize_call, tool_definitions};
use anyhow::Result;
use serde_json::Value;
use std::path::{Path, PathBuf};
use tokio::sync::{mpsc, watch};

const DEFAULT_MAX_TOOL_ROUNDS: usize = crate::config::DEFAULT_MAX_TOOL_ROUNDS;
const MAX_HARNESS_RETRIES: usize = 3;
const DEFAULT_RETRY_BASE_DELAY: std::time::Duration = std::time::Duration::from_secs(2);
/// Assistant note recorded when the operator interrupts a turn, keeping role alternation valid.
const CANCELLED_NOTE: &str = "[harness] Turn cancelled by the operator before completion.";
const CANCELLED_TOOL_RESULT: &str = "[harness] Cancelled by the operator before completion.";

/// Marker error: the operator cancelled the in-flight turn. Never auto-retried; frontends
/// recognize it with [`is_turn_cancelled`] and show it as an interruption, not a failure.
///
/// It may carry the assistant text already streamed before the cancel, so the session log
/// keeps a reply the operator has already seen (see [`TurnCancelled::cancelled_partial_text`]).
#[derive(Debug, Default)]
pub struct TurnCancelled {
    partial_text: Option<String>,
}

impl TurnCancelled {
    pub fn new() -> Self {
        Self { partial_text: None }
    }

    /// A cancel that keeps `text` streamed so far; blank text is dropped.
    pub fn with_partial(text: impl Into<String>) -> Self {
        let text = text.into();
        Self { partial_text: (!text.trim().is_empty()).then_some(text) }
    }

    /// The partially streamed assistant text carried by a [`TurnCancelled`] error, if any.
    pub fn cancelled_partial_text(err: &anyhow::Error) -> Option<&str> {
        err.downcast_ref::<TurnCancelled>().and_then(|c| c.partial_text.as_deref())
    }
}

impl std::fmt::Display for TurnCancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("turn cancelled")
    }
}

impl std::error::Error for TurnCancelled {}

pub fn is_turn_cancelled(err: &anyhow::Error) -> bool {
    err.downcast_ref::<TurnCancelled>().is_some()
}

/// Resolve once `cancel` holds `true`. A receiver whose sender is gone without ever
/// cancelling (e.g. `watch::channel(false).1`) never resolves.
pub(crate) async fn wait_cancelled(cancel: &mut watch::Receiver<bool>) {
    if cancel.wait_for(|c| *c).await.is_err() {
        std::future::pending::<()>().await;
    }
}

/// Sleep for `delay` unless cancelled first; `Err(TurnCancelled)` on cancel.
async fn sleep_or_cancel(delay: std::time::Duration, cancel: &mut watch::Receiver<bool>) -> Result<()> {
    tokio::select! {
        _ = tokio::time::sleep(delay) => Ok(()),
        _ = wait_cancelled(cancel) => Err(TurnCancelled::new().into()),
    }
}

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
    /// Authoritative current context window fill (e.g. ACP `usage_update.used`),
    /// overriding the per-turn cumulative `Usage.input_tokens` in the header display.
    ContextUsage {
        used: u64,
        size: Option<u64>,
    },
    QuotaInfo(String),
    /// Context was compacted into a handoff summary (`auto` = triggered by the harness).
    Compacted {
        summary: String,
        auto: bool,
    },
    /// Transient harness status message (e.g. automatic retry countdown).
    Notice(String),
    /// The turn's prompt was logged as a conversation tree node.
    PromptRecorded {
        node_id: u64,
        branch: Option<(usize, usize)>,
    },
    /// Effort levels the live backend offers (e.g. ACP `thought_level` options).
    AvailableEfforts(Vec<String>),
    TurnFinished,
}

/// Defaults mirrored from `config::ContextConfig`.
pub const DEFAULT_COMPACT_AT_TOKENS: u64 = 300_000;
pub const DEFAULT_COMPACT_BUFFER_TOKENS: u64 = 50_000;

/// What a rewind / branch switch restores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RewindScope {
    #[default]
    Both,
    ConversationOnly,
    DiskOnly,
}

impl RewindScope {
    pub fn next(self) -> Self {
        match self {
            Self::Both => Self::ConversationOnly,
            Self::ConversationOnly => Self::DiskOnly,
            Self::DiskOnly => Self::Both,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Both => "both",
            Self::ConversationOnly => "chat",
            Self::DiskOnly => "disk",
        }
    }
}

/// Outcome of [`Agent::checkout_node`].
#[derive(Debug, Clone)]
pub struct CheckoutReport {
    pub head_id: u64,
    /// `None` when the disk was left alone.
    pub disk: Option<RewindReport>,
    pub scope: RewindScope,
    pub ahead_turns: usize,
    /// Undone prompt to offer for editing and resending.
    pub restored_prompt: Option<String>,
}

/// What runs a turn: an LLM driven by zoe's own tool loop, or an external agent (ACP or
/// Claude Code) that runs its own tools inside zoe's sandbox.
enum Backend {
    Llm(Box<dyn LlmProvider>),
    Acp(AcpClient),
    Claude(ClaudeClient),
}

impl Backend {
    fn from_resolved(resolved: &ResolvedModel) -> Result<Self> {
        Ok(match resolved.provider {
            ProviderKind::Acp => Backend::Acp(AcpClient::from_resolved(resolved)),
            ProviderKind::ClaudeCode => Backend::Claude(ClaudeClient::from_resolved(resolved)),
            _ => Backend::Llm(build_provider(resolved)?),
        })
    }

    /// Drop the external agent's live session; the next turn starts fresh from `context`.
    fn reset_external_session(&mut self, context: Option<String>) {
        match self {
            Backend::Acp(a) => a.reset_session(context),
            Backend::Claude(c) => c.reset_session(context),
            Backend::Llm(_) => {}
        }
    }

    /// `true` when an external agent has neither a live session nor queued context.
    fn external_needs_seed(&mut self) -> bool {
        match self {
            Backend::Acp(a) => !a.is_session_live() && !a.has_pending_handoff(),
            Backend::Claude(c) => !c.is_session_live() && !c.has_pending_context(),
            Backend::Llm(_) => false,
        }
    }
}

pub struct Agent {
    workdir: PathBuf,
    backend: Backend,
    resolved: Option<ResolvedModel>,
    session: Session,
    physics: PhysicsRuntime,
    system_prompt: String,
    /// First-prompt instructions for external agents, cached so estimates skip disk reads.
    acp_instructions: String,
    user_agents: Option<PathBuf>,
    compact_at_tokens: u64,
    compact_buffer_tokens: u64,
    max_tool_rounds: usize,
    /// Prompt size of the most recent request in the current context (0 after a boundary).
    last_input_tokens: u64,
    /// Cached share of the most recent request, reset together with the context.
    last_cached_tokens: u64,
    /// Skip the end-of-turn soft-threshold auto-compact; the caller hands off instead
    /// (e.g. a brief-backed auto-clear). The mid-turn hard ceiling still compacts.
    defer_soft_compact: bool,
    /// Base backoff delay for transient harness retries (overridable in unit tests).
    retry_base_delay: std::time::Duration,
    /// `(text, is_error)` notices raised while building the agent, drained by the UI.
    pending_startup_notices: Vec<(String, bool)>,
}

/// Operator-facing report of an `agy` account change detected mid-run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccountNotice {
    pub text: String,
    pub is_error: bool,
    /// The new account may have a different plan: refetch the quota display.
    pub refresh_quota: bool,
}

impl Agent {
    pub fn new(
        workdir: PathBuf,
        provider: Box<dyn LlmProvider>,
        session: Session,
        physics: PhysicsRuntime,
    ) -> Self {
        Self::with_backend(workdir, Backend::Llm(provider), session, physics)
    }

    /// Build an agent for any resolved profile: LLM providers or ACP agent backends.
    pub fn new_from_resolved(
        workdir: PathBuf,
        resolved: &ResolvedModel,
        session: Session,
        physics: PhysicsRuntime,
    ) -> Result<Self> {
        let mut agent = Self::with_backend(workdir, Backend::from_resolved(resolved)?, session, physics);
        agent.resolved = Some(resolved.clone());
        Ok(agent)
    }

    fn with_backend(workdir: PathBuf, backend: Backend, mut session: Session, physics: PhysicsRuntime) -> Self {
        session.set_snapshot_store(physics.snapshots().store_id());
        let user_agents = std::env::var_os("HOME")
            .map(PathBuf::from)
            .map(|h| h.join(".config").join("zoe").join("AGENTS.md"));
        let mut agent = Self {
            workdir,
            backend,
            resolved: None,
            session,
            physics,
            system_prompt: String::new(),
            acp_instructions: String::new(),
            user_agents,
            compact_at_tokens: DEFAULT_COMPACT_AT_TOKENS,
            compact_buffer_tokens: DEFAULT_COMPACT_BUFFER_TOKENS,
            max_tool_rounds: DEFAULT_MAX_TOOL_ROUNDS,
            last_input_tokens: 0,
            last_cached_tokens: 0,
            defer_soft_compact: false,
            retry_base_delay: DEFAULT_RETRY_BASE_DELAY,
            pending_startup_notices: Vec::new(),
        };
        agent.refresh_prompts();
        agent.restore_acp_session();
        agent
    }

    /// Queue the persisted remote ACP session for `session/resume` if it belongs to this agent
    /// and workdir. Otherwise invalidate it: turns taken from here on would be missing from it.
    fn restore_acp_session(&mut self) {
        let Some(saved) = self.session.last_acp_session().cloned() else {
            return;
        };
        match &mut self.backend {
            Backend::Acp(acp)
                if saved.agent_key == acp.agent_key()
                    && saved.workdir.as_deref() == Some(self.workdir.as_path()) =>
            {
                // The remote session belongs to the account that created it: never resume it
                // under another one (or none). Legacy entries without a fingerprint resume.
                let notice = match (saved.account_fingerprint.as_deref(), acp.account_fingerprint()) {
                    (Some(old), Some(new)) if old != new => Some((
                        format!("↻ agy account switched (#{old} → #{new}) — cleared saved agent session"),
                        false,
                    )),
                    (Some(old), None) => {
                        Some((format!("⚠ agy logged out (was #{old}) — cleared saved agent session"), true))
                    }
                    _ => None,
                };
                if let Some(notice) = notice {
                    self.forget_acp_session();
                    self.pending_startup_notices.push(notice);
                    return;
                }
                acp.set_resume_session_id(Some(saved.session_id));
                self.last_input_tokens = saved.context_tokens.unwrap_or(0);
                self.last_cached_tokens = saved.cached_tokens.unwrap_or(0);
            }
            _ => self.forget_acp_session(),
        }
    }

    /// Notices raised while building the agent (e.g. a saved session dropped after an `agy`
    /// account change), for the UI to show once.
    pub fn take_startup_notices(&mut self) -> Vec<(String, bool)> {
        std::mem::take(&mut self.pending_startup_notices)
    }

    /// Detect an `agy` login change since the last check. The old subprocess group and remote
    /// session are dropped; the local conversation stays, so the next turn hands it off to a
    /// fresh `session/new` under the new account.
    pub fn reconcile_acp_account(&mut self) -> Option<AccountNotice> {
        let Backend::Acp(acp) = &mut self.backend else {
            return None;
        };
        let change = acp.check_account_change()?;
        self.forget_acp_session();
        Some(match change {
            AcpAccountChange::Switched { old, new } => AccountNotice {
                text: format!("↻ agy account switched (#{old} → #{new}) — cleared old session"),
                is_error: false,
                refresh_quota: true,
            },
            AcpAccountChange::LoggedOut { old } => AccountNotice {
                text: format!("⚠ agy logged out (#{old}) — stopped old agent session"),
                is_error: true,
                refresh_quota: false,
            },
            AcpAccountChange::SignedIn { new } => AccountNotice {
                text: format!("✓ agy signed in (#{new})"),
                is_error: false,
                refresh_quota: true,
            },
        })
    }

    /// Invalidate the persisted ACP session so a later reload never resumes it.
    fn forget_acp_session(&mut self) {
        let _ = self.session.record_acp_session(None);
    }

    /// Rebuild the system prompt (LLM) / first-prompt instructions (ACP) for the backend.
    fn refresh_prompts(&mut self) {
        self.system_prompt = build_system_prompt(
            &self.workdir,
            self.model_name(),
            self.reasoning_effort(),
            self.user_agents.as_deref(),
        );
        self.acp_instructions = build_acp_instructions(&self.workdir, self.user_agents.as_deref());
        let instructions = Some(self.acp_instructions.clone());
        match &mut self.backend {
            Backend::Acp(acp) => acp.set_instructions(instructions),
            Backend::Claude(c) => c.set_instructions(instructions),
            Backend::Llm(_) => {}
        }
    }

    /// Local, zero-cost estimate of the baseline prompt the next turn would send: system
    /// prompt + current context (LLM), or instructions + rendered handoff (external agent).
    pub fn estimated_context_tokens(&self) -> u64 {
        let messages = self.session.context_messages();
        if self.is_external_agent() {
            let handoff = render_context(&messages).map_or(0, |c| estimate_tokens(&c));
            return estimate_tokens(&self.acp_instructions) + handoff;
        }
        let blocks: u64 = messages
            .iter()
            .flat_map(|m| m.content.iter())
            .map(|b| match b {
                ContentBlock::Text { text } | ContentBlock::Thinking { text, .. } => estimate_tokens(text),
                ContentBlock::ToolUse { name, input, .. } => {
                    estimate_tokens(name) + estimate_tokens(&input.to_string())
                }
                ContentBlock::ToolResult { content, .. } => estimate_tokens(content),
                ContentBlock::AcpTool { summary, input, output, .. } => {
                    estimate_tokens(summary) + estimate_tokens(input) + estimate_tokens(output)
                }
                ContentBlock::ReasoningItem { .. } | ContentBlock::Image { .. } => 0,
            })
            .sum();
        estimate_tokens(&self.system_prompt) + blocks
    }

    /// `true` when turns run on an external ACP agent rather than zoe's own tool loop.
    pub fn is_acp(&self) -> bool {
        matches!(self.backend, Backend::Acp(_))
    }

    /// `true` when turns run on an external agent (ACP or Claude Code) that runs its own tools
    /// and holds its own live context and prompt cache.
    pub fn is_external_agent(&self) -> bool {
        matches!(self.backend, Backend::Acp(_) | Backend::Claude(_))
    }

    fn llm(&self) -> Result<&dyn LlmProvider> {
        match &self.backend {
            Backend::Llm(p) => Ok(p.as_ref()),
            Backend::Acp(_) => anyhow::bail!("not available on an ACP agent backend"),
            Backend::Claude(_) => anyhow::bail!("not available on a Claude Code agent backend"),
        }
    }

    /// Configure harness auto-compact: soft threshold `at` (0 disables) plus a hard-ceiling
    /// `buffer` (forced mid-turn compaction at `at + buffer`).
    pub fn set_context_limits(&mut self, at: u64, buffer: u64) {
        self.compact_at_tokens = at;
        self.compact_buffer_tokens = buffer;
    }

    /// Configure the per-turn API tool-call round cap (`0` disables the cap).
    pub fn set_max_tool_rounds(&mut self, max: usize) {
        self.max_tool_rounds = max;
    }

    /// Prompt size of the most recent request; `0` if the context has not been sent since
    /// the last `/clear` or compaction.
    pub fn last_input_tokens(&self) -> u64 {
        self.last_input_tokens
    }

    /// Cached prompt tokens reported with the most recent request.
    pub fn last_cached_tokens(&self) -> u64 {
        self.last_cached_tokens
    }

    /// Leave the end-of-turn soft-threshold handoff to the caller (see `over_soft_limit`).
    pub fn set_defer_soft_compact(&mut self, defer: bool) {
        self.defer_soft_compact = defer;
    }

    /// `true` once the last prompt reached the soft auto-compact threshold.
    pub fn over_soft_limit(&self) -> bool {
        self.compact_at_tokens > 0 && self.last_input_tokens >= self.compact_at_tokens
    }

    fn over_hard_limit(&self) -> bool {
        self.compact_at_tokens > 0
            && self.last_input_tokens
                >= self.compact_at_tokens.saturating_add(self.compact_buffer_tokens)
    }

    pub fn model_name(&self) -> &str {
        match &self.backend {
            Backend::Llm(p) => p.model_name(),
            Backend::Acp(a) => a.model(),
            Backend::Claude(c) => c.model(),
        }
    }

    pub fn reasoning_effort(&self) -> Option<&str> {
        match &self.backend {
            Backend::Llm(p) => p.reasoning_effort(),
            Backend::Acp(a) => a.reasoning_effort(),
            Backend::Claude(c) => c.reasoning_effort(),
        }
    }

    /// Live effort levels reported by the backend (ACP `thought_level`); empty otherwise.
    pub fn available_efforts(&self) -> &[String] {
        match &self.backend {
            Backend::Acp(a) => a.available_efforts(),
            _ => &[],
        }
    }

    pub fn workdir(&self) -> &Path {
        &self.workdir
    }

    /// Kill external agent subprocesses (ACP / Claude Code) so they release open handles and
    /// their cwd before the workspace is renamed or the session moves elsewhere.
    pub fn drop_external_sessions(&mut self) {
        match &mut self.backend {
            Backend::Llm(_) => {}
            Backend::Acp(a) => a.shutdown(),
            Backend::Claude(c) => c.shutdown(),
        }
    }

    /// True only when an `agy` ACP subprocess is currently live in memory and needs background
    /// logout/account-switch polling. When idle/hibernated or using another backend, pre-turn
    /// `reconcile_acp_account()` handles account changes with zero background wakeups.
    pub fn should_poll_acp_account(&mut self) -> bool {
        match &mut self.backend {
            Backend::Acp(acp) => acp.watches_account() && acp.has_live_subprocess(),
            _ => false,
        }
    }

    /// Kill an idle external agent subprocess (ACP / Claude Code) to free RAM and flush cached
    /// in-memory credentials. The conversation survives: ACP queues `session/resume` with the
    /// zoe context as fallback; Claude Code reseeds its fresh process from the zoe context.
    /// Returns the backend kind that was hibernated, or `None` if nothing was running.
    pub fn hibernate_idle_subprocess(&mut self) -> Option<&'static str> {
        let live = match &mut self.backend {
            Backend::Llm(_) => return None,
            Backend::Acp(a) => a.has_live_subprocess(),
            Backend::Claude(c) => c.is_session_live(),
        };
        if !live {
            return None;
        }
        let handoff = render_context(&self.session.context_messages());
        match &mut self.backend {
            Backend::Acp(a) => a.hibernate(handoff).then_some("acp"),
            Backend::Claude(c) => c.hibernate(handoff).then_some("claude"),
            Backend::Llm(_) => None,
        }
    }

    pub fn resolved_model(&self) -> Option<&ResolvedModel> {
        self.resolved.as_ref()
    }

    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    /// Hot-swap the active model provider and refresh the system prompt so the
    /// `Active model:` line reflects the new model and effort on the next turn.
    pub fn set_provider(&mut self, provider: Box<dyn LlmProvider>) {
        self.backend = Backend::Llm(provider);
        self.forget_acp_session();
        self.last_cached_tokens = 0;
        self.refresh_prompts();
    }

    /// Switch to any resolved profile (`/model`, `/effort`), in either direction between LLM
    /// providers and ACP agents. Re-selecting the same ACP agent keeps its live session and
    /// only pushes the new model / thought level; a fresh ACP session is seeded from the
    /// current zoe context on its first turn.
    pub async fn switch_model(&mut self, resolved: &ResolvedModel) -> Result<()> {
        match &mut self.backend {
            Backend::Acp(acp) if resolved.provider == ProviderKind::Acp && acp.same_agent(resolved) => {
                acp.reconfigure(&resolved.model, resolved.reasoning_effort.clone()).await?;
            }
            // Model / effort are `claude` process flags: a change ends the live conversation
            // and the next turn reseeds a fresh one from the zoe context.
            Backend::Claude(c) if resolved.provider == ProviderKind::ClaudeCode && c.same_agent(resolved) => {
                c.reconfigure(&resolved.model, resolved.reasoning_effort.clone());
            }
            _ => {
                self.backend = Backend::from_resolved(resolved)?;
                self.forget_acp_session();
                self.last_cached_tokens = 0;
            }
        }
        self.resolved = Some(resolved.clone());
        let selector = format!("{}/{}", resolved.name, resolved.model);
        let _ = self.session.record_model_change(
            Some(selector),
            resolved.model.clone(),
            resolved.reasoning_effort.clone(),
        );
        self.refresh_prompts();
        Ok(())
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

    /// Start a fresh model context (`/clear`); the on-disk timeline is preserved. With a
    /// `handoff` (brief + history pointer + recent tail, see `brief::compose_clear_handoff`),
    /// the new context starts from it as a user message; without, it is truly empty. The
    /// system prompt is never touched.
    pub fn clear_context(&mut self, handoff: Option<String>) -> Result<()> {
        // An oversized log rolls over into a chained child session instead of growing forever.
        self.session.rollover_if_needed(
            crate::session::ROLLOVER_THRESHOLD_BYTES,
            BoundaryKind::Clear,
            handoff,
        )?;
        self.last_input_tokens = 0;
        self.last_cached_tokens = 0;
        self.reset_acp_session();
        Ok(())
    }

    /// Persist a UI-only notice in the session log; it never enters the model context.
    pub fn record_notice(&mut self, text: String, is_error: bool) -> Result<()> {
        self.session.record_notice(text, is_error)
    }

    /// Snapshot any uncaptured operator edits before restoring the workspace to `step`,
    /// so they stay recoverable from `/timeline`.
    fn rewind_disk_guarded(&mut self, step: usize) -> Result<RewindReport> {
        let snapshots = self.physics.snapshots_mut();
        if snapshots.has_uncaptured_changes() {
            snapshots.capture("uncaptured edits before rewind")?;
        }
        snapshots.rewind(step)
    }

    /// Restore the workspace to snapshot `step` (`/timeline`). An ACP agent's remote session
    /// still remembers the undone changes, so it is dropped and never resumed.
    pub fn rewind(&mut self, step: usize) -> Result<RewindReport> {
        let report = self.rewind_disk_guarded(step)?;
        if self.is_acp() {
            self.forget_acp_session();
            self.last_input_tokens = 0;
            self.last_cached_tokens = 0;
            self.reset_acp_session();
        }
        Ok(report)
    }

    /// Move the conversation to tree node `head_id` and / or the disk to `target_step`. Uncaptured
    /// workspace edits are snapshotted first, so they stay recoverable from `/timeline`.
    pub fn checkout_node(
        &mut self,
        head_id: u64,
        target_step: Option<usize>,
        scope: RewindScope,
        restored_prompt: Option<String>,
    ) -> Result<CheckoutReport> {
        if scope != RewindScope::DiskOnly && !self.session.has_node(head_id) {
            anyhow::bail!("unknown session node {head_id}");
        }
        let disk = match target_step.filter(|_| scope != RewindScope::ConversationOnly) {
            Some(step) => Some(self.rewind_disk_guarded(step)?),
            None => None,
        };
        if scope != RewindScope::DiskOnly {
            self.session.checkout(head_id, target_step)?;
        }
        if scope != RewindScope::DiskOnly || disk.is_some() {
            if self.is_external_agent() {
                // The remote session remembers the branch or disk edits being left.
                self.forget_acp_session();
                self.reset_acp_session();
            }
            self.last_input_tokens = 0;
            self.last_cached_tokens = 0;
        }
        Ok(CheckoutReport {
            head_id: self.session.head_id(),
            disk,
            scope,
            ahead_turns: self.session.ahead_turns(),
            restored_prompt,
        })
    }

    /// Queue a concise 3-layer handoff for the next fresh external agent session (e.g. when
    /// switching mid-conversation from an LLM API profile to an ACP / Claude Code backend).
    pub fn seed_acp_handoff(&mut self, handoff: Option<String>) {
        self.backend.reset_external_session(handoff);
    }

    /// Start a fresh external agent session seeded with the current zoe context.
    fn reset_acp_session(&mut self) {
        let handoff = render_context(&self.session.context_messages());
        self.backend.reset_external_session(handoff);
    }

    /// A brand-new external agent session (first turn, resumed session, model switch, or
    /// respawn after a crash) starts from the zoe context so far unless one is already queued.
    fn seed_acp_session(&mut self) {
        if self.backend.external_needs_seed() {
            let context = render_context(&self.session.context_messages());
            match &mut self.backend {
                // Keeps a queued `session/resume`; the context only backs a fresh session.
                Backend::Acp(acp) => acp.set_fallback_handoff(context),
                other => other.reset_external_session(context),
            }
        }
    }

    /// Forget the current ACP session so the next prompt opens a fresh one: `respawn` also
    /// kills the subprocess, otherwise it is reused. No-op on other backends.
    fn drop_acp_session(&mut self, respawn: bool) {
        if let Backend::Acp(acp) = &mut self.backend {
            if respawn {
                acp.shutdown();
            } else {
                acp.reset_session(None);
            }
            self.forget_acp_session();
        }
    }

    /// One tool-free-in-spirit request on the external agent session; its stream is discarded.
    /// On ACP, a transient failure that leaves the session dead (e.g. an in-band `⚠ NOT_FOUND`)
    /// is retried once on a fresh session reseeded from the zoe context.
    async fn acp_oneshot(&mut self, instruction: &str) -> Result<String> {
        let _ = self.reconcile_acp_account();
        self.seed_acp_session();
        let (sink, _) = mpsc::unbounded_channel();
        let text = match &mut self.backend {
            Backend::Acp(_) => self.acp_oneshot_prompt(instruction, &sink).await?,
            Backend::Claude(c) => c.prompt(&self.physics, instruction, &sink).await?.text,
            Backend::Llm(_) => anyhow::bail!("not on an external agent backend"),
        };
        Ok(text.trim().to_string())
    }

    async fn acp_oneshot_prompt(
        &mut self,
        instruction: &str,
        sink: &mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<String> {
        let mut retried = false;
        loop {
            let Backend::Acp(acp) = &mut self.backend else { unreachable!() };
            let err = match acp.prompt(&self.physics, instruction, sink).await {
                Ok(turn) => return Ok(turn.text),
                Err(err) => err,
            };
            let needs_reset = acp_needs_session_reset(&err);
            let retryable = !retried
                && classify_transient_error(&err, true).is_some()
                && (needs_reset || !acp.is_session_live());
            if !retryable {
                if needs_reset {
                    self.drop_acp_session(false);
                }
                return Err(err);
            }
            retried = true;
            self.drop_acp_session(true);
            self.seed_acp_session();
        }
    }

    /// Bootstrap `.zoe/brief.md` content from the current context with the active provider.
    /// Sends the same `tools -> system -> messages` prefix as a normal turn so the request
    /// hits the warm prompt cache; any tool call in the reply is ignored.
    pub async fn generate_brief(&mut self, git: &str, max_chars: usize) -> Result<String> {
        let mut messages = self.session.context_messages();
        if messages.is_empty() {
            anyhow::bail!("nothing to brief in current context");
        }
        let existing = crate::brief::read_brief(&self.workdir);
        let instruction =
            crate::brief::brief_instruction(max_chars, existing.as_deref(), git, None);
        if self.is_external_agent() {
            // The external agent holds the live context itself.
            let text = self.acp_oneshot(&instruction).await?;
            if text.is_empty() {
                anyhow::bail!("brief generation returned no text");
            }
            return Ok(text);
        }
        match messages.last_mut() {
            Some(last) if last.role == Role::User => {
                last.content.push(ContentBlock::Text { text: instruction })
            }
            _ => messages.push(Message::user_text(instruction)),
        }
        let tools = tool_definitions();
        let req = CompletionRequest {
            system: &self.system_prompt,
            messages: &messages,
            tools: &tools,
            session_id: self.session.id(),
            max_tokens_override: None,
        };
        let text = collect_text(self.llm()?, req).await?;
        if text.is_empty() {
            anyhow::bail!("brief generation returned no text");
        }
        Ok(text)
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
        if self.is_external_agent() {
            let summary = self.acp_oneshot(&instruction).await?;
            if summary.is_empty() {
                anyhow::bail!("compaction returned no text");
            }
            // Defense in depth: a backend error banner must never become the compact summary.
            if let Some(banner) = crate::acp::extract_inband_error(&summary) {
                anyhow::bail!("compaction failed: {banner}");
            }
            self.session
                .push_boundary(BoundaryKind::Compact, Some(summary.clone()))?;
            self.last_input_tokens = 0;
            self.last_cached_tokens = 0;
            self.reset_acp_session();
            return Ok(summary);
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
            max_tokens_override: None,
        };
        let summary = collect_text(self.llm()?, req).await?;
        if summary.is_empty() {
            anyhow::bail!("compaction returned no text");
        }
        self.session
            .push_boundary(BoundaryKind::Compact, Some(summary.clone()))?;
        self.last_input_tokens = 0;
        self.last_cached_tokens = 0;
        Ok(summary)
    }

    /// Harness-triggered compaction; announces the result on `events`.
    async fn auto_compact(&mut self, events: &mpsc::UnboundedSender<AgentEvent>) -> Result<()> {
        let summary = self
            .compact_context(None)
            .await
            .map_err(|e| e.context("auto-compact failed"))?;
        let _ = events.send(AgentEvent::Compacted { summary, auto: true });
        Ok(())
    }

    /// Re-send the current context prefix with a one-word ping and a tiny output cap so the
    /// provider's prompt cache stays warm while the operator is idle. Never mutates the session.
    ///
    /// The request carries the same system prompt *and tool definitions* as a normal turn:
    /// providers key the cache on `tools -> system -> messages`, so a tool-free request would
    /// never hit the cache it is meant to keep warm. Any tool call in the reply is discarded.
    /// `Ok(None)` on ACP backends, whose agent manages its own cache.
    pub async fn keepwarm_ping(&self) -> Result<Option<Usage>> {
        let provider = match &self.backend {
            Backend::Llm(p) => p.as_ref(),
            Backend::Acp(_) | Backend::Claude(_) => return Ok(None),
        };
        let mut messages = self.session.context_messages();
        if messages.is_empty() {
            anyhow::bail!("empty context");
        }
        match messages.last_mut() {
            Some(last) if last.role == Role::User => last.content.push(ContentBlock::Text {
                text: "Reply with a single dot: .".into(),
            }),
            _ => messages.push(Message::user_text("Reply with a single dot: .")),
        }
        let tools = tool_definitions();
        let req = CompletionRequest {
            system: &self.system_prompt,
            messages: &messages,
            tools: &tools,
            session_id: self.session.id(),
            // Keep max_tokens identical to normal turns so providers whose prefix hash
            // includes model configuration do not bust the prompt cache.
            max_tokens_override: None,
        };
        let (tx, mut rx) = mpsc::unbounded_channel::<StreamEvent>();
        let collector = tokio::spawn(async move {
            let mut usage = None;
            while let Some(ev) = rx.recv().await {
                if let StreamEvent::Usage(u) = ev {
                    usage = Some(u);
                }
            }
            usage
        });
        provider.stream(req, tx).await?;
        collector
            .await?
            .map(Some)
            .ok_or_else(|| anyhow::anyhow!("keepwarm ping returned no usage"))
    }

    /// Run one full user turn (including multi-round tool calls) and emit events to `events`.
    pub async fn send_turn(
        &mut self,
        user_prompt: &str,
        events: mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<()> {
        self.send_turn_cancellable(user_prompt, events, watch::channel(false).1)
            .await
    }

    /// [`Agent::send_turn`] that stops early with `Err(TurnCancelled)` once `cancel` turns
    /// `true`: in-flight streams / tool runs are dropped (killing `Bash` children) and the
    /// session is left in a valid, resumable state.
    pub async fn send_turn_cancellable(
        &mut self,
        user_prompt: &str,
        events: mpsc::UnboundedSender<AgentEvent>,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<()> {
        match self.backend {
            Backend::Acp(_) => return self.send_turn_acp(user_prompt, events, cancel).await,
            Backend::Claude(_) => return self.send_turn_claude(user_prompt, events, cancel).await,
            Backend::Llm(_) => {}
        }
        if *cancel.borrow() {
            return Err(TurnCancelled::new().into());
        }
        self.push_prompt(user_prompt, &events)?;
        let tools = tool_definitions();
        // Whether the soft-threshold wrap-up note was already sent since the last compaction.
        let mut warned = false;
        let limit = self.max_tool_rounds;
        let mut round = 0usize;
        let mut hit_round_limit = false;

        loop {
            if limit > 0 && round >= limit {
                hit_round_limit = true;
                break;
            }
            round += 1;
            let context = self.session.context_messages();

            let (thinking, thinking_sig, reasoning_items, text, tool_calls, usage_tokens) = {
                let mut attempt = 0usize;
                loop {
                    let (tx, mut rx) = mpsc::unbounded_channel::<StreamEvent>();
                    let req = CompletionRequest {
                        system: &self.system_prompt,
                        messages: &context,
                        tools: &tools,
                        session_id: self.session.id(),
                        max_tokens_override: None,
                    };

                    let events_fwd = events.clone();
                    let collector = tokio::spawn(async move {
                        let mut thinking = String::new();
                        let mut thinking_sig: Option<String> = None;
                        let mut reasoning_items: Vec<(String, Vec<Value>)> = Vec::new();
                        let mut text = String::new();
                        let mut tool_calls: Vec<(String, String, Value, Option<Value>)> =
                            Vec::new();
                        let mut usage_tokens: Option<(u64, u64)> = None;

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
                                    usage_tokens = Some((u.input_tokens, u.cached_tokens));
                                    let _ = events_fwd.send(AgentEvent::Usage(u));
                                }
                                StreamEvent::QuotaInfo(q) => {
                                    let _ = events_fwd.send(AgentEvent::QuotaInfo(q));
                                }
                            }
                        }
                        (
                            thinking,
                            thinking_sig,
                            reasoning_items,
                            text,
                            tool_calls,
                            usage_tokens,
                        )
                    });

                    let streamed = {
                        let stream = self.llm()?.stream(req, tx);
                        tokio::select! {
                            res = stream => Some(res),
                            _ = wait_cancelled(&mut cancel) => None,
                        }
                    };
                    let Some(streamed) = streamed else {
                        // The stream future (and its `tx`) is dropped: the collector drains what
                        // already arrived and returns, so the visible partial reply is kept.
                        let text = collector.await.map(|(_, _, _, text, ..)| text).unwrap_or_default();
                        self.record_cancelled_turn(Some(text.as_str()))?;
                        return Err(TurnCancelled::with_partial(text).into());
                    };
                    match streamed {
                        Ok(()) => break collector.await?,
                        Err(err) => {
                            let _ = collector.await;
                            let Some(label) = classify_transient_error(&err, false) else {
                                return Err(err);
                            };
                            if attempt >= MAX_HARNESS_RETRIES {
                                return Err(err);
                            }
                            let delay = self.retry_delay(attempt);
                            attempt += 1;
                            let notice = format_retry_notice(label, attempt, delay, &err);
                            let _ = events.send(AgentEvent::Notice(notice));
                            if let Err(e) = sleep_or_cancel(delay, &mut cancel).await {
                                self.record_cancelled_turn(None)?;
                                return Err(e);
                            }
                        }
                    }
                }
            };
            if let Some((input, cached)) = usage_tokens {
                self.last_input_tokens = input;
                self.last_cached_tokens = cached;
            }

            // Assemble and persist the assistant message.
            let mut assistant_blocks = Vec::new();
            if !thinking.is_empty() {
                assistant_blocks.push(ContentBlock::Thinking {
                    text: thinking,
                    signature: thinking_sig,
                    text_blob: None,
                    text_chars: None,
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
                let post_step = tool_calls.is_empty().then(|| self.current_step());
                self.session.push_with_snapshot(
                    Message {
                        role: Role::Assistant,
                        content: assistant_blocks,
                    },
                    post_step,
                )?;
            }

            if tool_calls.is_empty() {
                break;
            }

            // Execute tool calls sequentially so each mutation maps to a distinct APFS snapshot step.
            let mut result_blocks = Vec::new();
            let mut pending = tool_calls.into_iter();
            while let Some((id, name, input, _extra)) = pending.next() {
                let summary = summarize_call(&name, &input);
                let _ = events.send(AgentEvent::ToolStart {
                    id: id.clone(),
                    name: name.clone(),
                    summary,
                    input: input.clone(),
                });

                let exec = tokio::select! {
                    exec = execute_tool(&name, &input, &self.workdir, &mut self.physics) => exec,
                    _ = wait_cancelled(&mut cancel) => {
                        let _ = events.send(AgentEvent::ToolDone {
                            id: id.clone(),
                            name: name.clone(),
                            is_error: true,
                            output: CANCELLED_TOOL_RESULT.to_string(),
                            snapshot_step: None,
                            diff_summary: None,
                        });
                        // Law 1: record whatever the interrupted tool already changed on disk.
                        let label = format!("cancelled: {name}");
                        let snap = self.physics.snapshots_mut().capture(label).ok().map(|s| s.step);
                        // Every `tool_use` must be answered or the next request is rejected.
                        let unanswered = std::iter::once((id, name)).chain(pending.map(|(i, n, ..)| (i, n)));
                        for (tool_use_id, name) in unanswered {
                            result_blocks.push(ContentBlock::ToolResult {
                                tool_use_id,
                                name,
                                content: CANCELLED_TOOL_RESULT.to_string(),
                                is_error: true,
                                snapshot_step: snap,
                                content_blob: None,
                            });
                        }
                        let step = self.current_step();
                        self.session.push_with_snapshot(
                            Message { role: Role::User, content: result_blocks },
                            Some(step),
                        )?;
                        self.record_cancelled_turn(None)?;
                        return Err(TurnCancelled::new().into());
                    }
                };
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
                    content_blob: None,
                });
                result_blocks.extend(exec.extra_blocks);
            }

            let hard = self.over_hard_limit();
            if !hard && !warned && self.over_soft_limit() {
                warned = true;
                result_blocks.push(ContentBlock::Text {
                    text: format!(
                        "[harness] Context reached {} tokens (threshold {}). Finish your current \
                         step cleanly; automatic handoff will run after this turn \
                         (hard limit {}).",
                        self.last_input_tokens,
                        self.compact_at_tokens,
                        self.compact_at_tokens.saturating_add(self.compact_buffer_tokens),
                    ),
                });
            }

            if limit > 1 && round + 1 == limit {
                result_blocks.push(ContentBlock::Text {
                    text: format!(
                        "[harness] Approaching max_tool_rounds ({limit}) for this turn. \
                         Wrap up and summarize your current progress in your next reply."
                    ),
                });
            }

            let step = self.current_step();
            self.session.push_with_snapshot(
                Message {
                    role: Role::User,
                    content: result_blocks,
                },
                Some(step),
            )?;

            if hard {
                // Hard ceiling: compact now (tool results included) and keep going on the
                // compacted context so the turn continues seamlessly.
                self.auto_compact(&events).await?;
                warned = false;
            }
        }

        if hit_round_limit {
            let notice = format!(
                "[harness] Reached max_tool_rounds ({limit}) for this turn. \
                 Reply \"continue\" to keep going, or adjust `max_tool_rounds` in ~/.config/zoe/config.toml."
            );
            let _ = events.send(AgentEvent::TextDelta(notice.clone()));
            self.push_reply(vec![ContentBlock::Text { text: notice }])?;
        }

        if !self.defer_soft_compact && self.over_soft_limit() {
            self.auto_compact(&events).await?;
        }

        let _ = events.send(AgentEvent::TurnFinished);
        Ok(())
    }

    /// One turn on an ACP agent: the agent runs its own tools inside the Law 2/3 sandbox,
    /// then a Law 1 snapshot records everything the turn changed on disk.
    async fn send_turn_acp(
        &mut self,
        user_prompt: &str,
        events: mpsc::UnboundedSender<AgentEvent>,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<()> {
        if *cancel.borrow() {
            return Err(TurnCancelled::new().into());
        }
        if let Some(note) = self.reconcile_acp_account() {
            let _ = events.send(AgentEvent::Notice(note.text));
        }
        self.seed_acp_session();
        self.push_prompt(user_prompt, &events)?;

        let mut prompt_text = user_prompt.to_string();
        let mut attempt = 0usize;
        let turn = loop {
            let res = {
                let Backend::Acp(acp) = &mut self.backend else { unreachable!() };
                acp.prompt_cancellable(&self.physics, &prompt_text, &events, cancel.clone())
                    .await
            };
            let label = format!(
                "acp: {}",
                truncate_chars(user_prompt.lines().next().unwrap_or_default(), 60)
            );
            let snap = self.physics.snapshots_mut().capture(label).map(|s| s.step);

            match res {
                Ok(turn) => {
                    snap?;
                    break turn;
                }
                Err(err) if is_turn_cancelled(&err) => {
                    // The Law 1 snapshot above already recorded any partial disk mutations.
                    // A killed agent restarts on a new session, so a reload must not go back
                    // to the old one.
                    if self.backend.external_needs_seed() {
                        self.forget_acp_session();
                    }
                    self.record_cancelled_turn(TurnCancelled::cancelled_partial_text(&err))?;
                    return Err(err);
                }
                Err(err) => {
                    let retry_label = match classify_transient_error(&err, true) {
                        Some(label) if attempt < MAX_HARNESS_RETRIES => Some(label),
                        _ => None,
                    };
                    let Some(kind_label) = retry_label else {
                        // Never leave the operator's next turn (or `/compact`) wedged on a
                        // remote session the backend already reported as gone.
                        if acp_needs_session_reset(&err) {
                            self.drop_acp_session(attempt >= 2);
                        }
                        return Err(err);
                    };
                    let delay = self.retry_delay(attempt);
                    attempt += 1;
                    let notice = format_retry_notice(kind_label, attempt, delay, &err);
                    let _ = events.send(AgentEvent::Notice(notice));

                    // If the ACP subprocess died or the remote session entity vanished (e.g.
                    // Antigravity 404 NOT_FOUND), open a fresh ACP session seeded with the
                    // full zoe context so the retry does not hit the same stale remote session.
                    let needs_reset = acp_needs_session_reset(&err) || {
                        let Backend::Acp(acp) = &mut self.backend else { unreachable!() };
                        !acp.is_session_live()
                    };
                    if needs_reset {
                        // First retry: fresh `session/new` on the same subprocess. Later
                        // retries: respawn the subprocess too, in case it holds stale state.
                        self.drop_acp_session(attempt >= 2);
                        self.seed_acp_session();
                        prompt_text = "The previous attempt was interrupted by a transient backend \
                             error. Check the current workspace state and continue completing the \
                             latest user request above."
                            .to_string();
                    } else {
                        prompt_text = format!(
                            "The previous attempt was interrupted by a transient backend error. \
                             Check the current workspace state and continue completing this request:\n\n{user_prompt}"
                        );
                    }

                    if let Err(e) = sleep_or_cancel(delay, &mut cancel).await {
                        self.record_cancelled_turn(None)?;
                        return Err(e);
                    }
                }
            }
        };

        let used = turn.context_used.or(turn.usage.as_ref().map(|u| u.input_tokens));
        // When ACP reports `usage_update.used`, `result.usage.cached_tokens` sums across all
        // internal tool rounds and is not comparable to `used` (matching live `ContextUsage`).
        let cached = if turn.context_used.is_some() {
            None
        } else {
            turn.usage.as_ref().map(|u| u.cached_tokens)
        };
        self.last_cached_tokens = cached.unwrap_or(0);
        // Before `finish_external_turn`, whose auto-compact may invalidate it again.
        if let Backend::Acp(acp) = &self.backend
            && let Some(sid) = acp.session_id()
        {
            let _ = self.session.record_acp_session(Some(SessionAcpState {
                session_id: sid.to_string(),
                agent_key: acp.agent_key(),
                workdir: Some(self.workdir.clone()),
                context_tokens: used,
                cached_tokens: cached,
                account_fingerprint: acp.account_fingerprint().map(str::to_string),
            }));
        }
        self.finish_external_turn(turn.into_content_blocks(), used, &events)
            .await
    }

    /// One turn on Claude Code: like ACP, it runs its own tools inside the Law 2/3 sandbox and
    /// a Law 1 snapshot records everything the turn changed on disk.
    async fn send_turn_claude(
        &mut self,
        user_prompt: &str,
        events: mpsc::UnboundedSender<AgentEvent>,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<()> {
        if *cancel.borrow() {
            return Err(TurnCancelled::new().into());
        }
        self.seed_acp_session();
        self.push_prompt(user_prompt, &events)?;

        let mut prompt_text = user_prompt.to_string();
        let mut attempt = 0usize;
        let turn = loop {
            let res = {
                let Backend::Claude(c) = &mut self.backend else { unreachable!() };
                c.prompt_cancellable(&self.physics, &prompt_text, &events, cancel.clone())
                    .await
            };
            let label = format!(
                "claude: {}",
                truncate_chars(user_prompt.lines().next().unwrap_or_default(), 60)
            );
            let snap = self.physics.snapshots_mut().capture(label).map(|s| s.step);

            match res {
                Ok(turn) => {
                    snap?;
                    break turn;
                }
                Err(err) if is_turn_cancelled(&err) => {
                    // The Law 1 snapshot above already recorded any partial disk mutations.
                    self.record_cancelled_turn(TurnCancelled::cancelled_partial_text(&err))?;
                    return Err(err);
                }
                Err(err) => {
                    let Some(kind_label) = classify_transient_error(&err, false) else {
                        return Err(err);
                    };
                    if attempt >= MAX_HARNESS_RETRIES {
                        return Err(err);
                    }
                    let delay = self.retry_delay(attempt);
                    attempt += 1;
                    let notice = format_retry_notice(kind_label, attempt, delay, &err);
                    let _ = events.send(AgentEvent::Notice(notice));

                    // A dead `claude` process loses its conversation: respawn seeded with the
                    // full zoe context (which already holds the user request).
                    let live = {
                        let Backend::Claude(c) = &mut self.backend else { unreachable!() };
                        c.is_session_live()
                    };
                    if live {
                        prompt_text = format!(
                            "The previous attempt was interrupted by a transient backend error. \
                             Check the current workspace state and continue completing this request:\n\n{user_prompt}"
                        );
                    } else {
                        self.backend.reset_external_session(None);
                        self.seed_acp_session();
                        prompt_text = "The previous attempt was interrupted by a transient backend \
                             error. Check the current workspace state and continue completing the \
                             latest user request above."
                            .to_string();
                    }
                    if let Err(e) = sleep_or_cancel(delay, &mut cancel).await {
                        self.record_cancelled_turn(None)?;
                        return Err(e);
                    }
                }
            }
        };

        let used = turn.context_used.or(turn.usage.as_ref().map(|u| u.input_tokens));
        self.last_cached_tokens = turn.usage.as_ref().map_or(0, |u| u.cached_tokens);
        self.finish_external_turn(turn.into_content_blocks(), used, &events)
            .await
    }

    /// Persist an external agent turn (thinking, tool calls, and text in streamed order),
    /// track the context fill, and auto-compact when over the soft threshold.
    async fn finish_external_turn(
        &mut self,
        blocks: Vec<ContentBlock>,
        context_used: Option<u64>,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<()> {
        if !blocks.is_empty() {
            self.push_reply(blocks)?;
        }
        if let Some(n) = context_used {
            self.last_input_tokens = n;
        }
        if !self.defer_soft_compact && self.over_soft_limit() {
            self.auto_compact(events).await?;
        }
        let _ = events.send(AgentEvent::TurnFinished);
        Ok(())
    }

    /// Close a cancelled turn with a short assistant note so the log keeps strict
    /// user/assistant alternation and the model knows the previous request was interrupted.
    /// Any `partial_text` already streamed to the operator is kept ahead of the note.
    fn record_cancelled_turn(&mut self, partial_text: Option<&str>) -> Result<()> {
        let text = match partial_text.map(str::trim).filter(|t| !t.is_empty()) {
            Some(trimmed) => format!("{trimmed}\n\n{CANCELLED_NOTE}"),
            None => CANCELLED_NOTE.to_string(),
        };
        self.push_reply(vec![ContentBlock::Text { text }])
    }

    fn current_step(&self) -> usize {
        self.physics.snapshots().timeline().current_step
    }

    /// Log a turn's prompt, linked to the disk state it starts from. Uncaptured edits made
    /// between turns are snapshotted first so undoing this turn does not discard them.
    fn push_prompt(
        &mut self,
        prompt: &str,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<()> {
        if self.physics.snapshots().has_uncaptured_changes() {
            self.physics.snapshots_mut().capture("pre-turn workspace edits")?;
        }
        let pre_step = self.current_step();
        let node_id =
            self.session.push_with_snapshot(Message::user_text(prompt), Some(pre_step))?;
        let branch = self.session.prompt_branch(node_id);
        let _ = events.send(AgentEvent::PromptRecorded { node_id, branch });
        Ok(())
    }

    /// Log a turn's final assistant message, linked to the disk state it leaves behind.
    fn push_reply(&mut self, content: Vec<ContentBlock>) -> Result<()> {
        let post_step = self.current_step();
        self.session
            .push_with_snapshot(Message { role: Role::Assistant, content }, Some(post_step))
            .map(drop)
    }

    fn retry_delay(&self, attempt: usize) -> std::time::Duration {
        let factor = 1u32 << attempt.min(3);
        self.retry_base_delay.saturating_mul(factor)
    }

    #[cfg(test)]
    fn set_retry_base_delay(&mut self, delay: std::time::Duration) {
        self.retry_base_delay = delay;
    }
}

/// Classify whether a turn/stream error is transient and safe for the harness to auto-retry.
/// Returns a short display label (`"rate limited"`, `"network error"`, `"upstream error"`), or
/// `None` for hard stops (auth/quota/billing/guard/400 schema rejections).
fn classify_transient_error(err: &anyhow::Error, is_acp: bool) -> Option<&'static str> {
    if is_turn_cancelled(err) {
        return None;
    }
    let msg = format!("{err:#}").to_ascii_lowercase();

    // Never retry hard stops: auth, billing, quota exhaustion, guard 403, bad request.
    let hard_stop = [
        "[zoe-guard]",
        "unauthorized",
        "invalid_api_key",
        "authentication",
        "forbidden",
        "insufficient_quota",
        "quota",
        "usage_limit",
        "billing",
        "bad request",
        "invalid_request",
        "unprocessable",
        "status 400",
        "status 401",
        "status 403",
        "status 422",
        "(400)",
        "(401)",
        "(403)",
        "(422)",
        "400 bad request",
        "401 unauthorized",
        "403 forbidden",
        "422 unprocessable",
    ];
    if hard_stop.iter().any(|p| msg.contains(p)) {
        return None;
    }

    // Rate limits / capacity pressure.
    if msg.contains("429")
        || msg.contains("rate limit")
        || msg.contains("rate_limit")
        || msg.contains("too many requests")
        || msg.contains("resource_exhausted")
        || msg.contains("529")
        || msg.contains("overloaded")
    {
        return Some("rate limited");
    }

    // Network / mid-stream / subprocess disconnects.
    let network = [
        "connection reset",
        "connection closed",
        "connection refused",
        "broken pipe",
        "unexpected eof",
        "eof",
        "timed out",
        "timeout",
        "error decoding response body",
        "error reading a body from connection",
        "stream error",
        "stream closed",
        "channel closed",
        "hyper",
        "dns",
        "transport",
        "sendrequest",
        "acp agent is not running",
    ];
    if network.iter().any(|p| msg.contains(p)) {
        return Some("network error");
    }

    // Upstream 5xx / server hiccups (plus ACP transient 404 entity-not-found).
    let upstream = [
        "500",
        "502",
        "503",
        "504",
        "internal server error",
        "bad gateway",
        "service unavailable",
        "gateway timeout",
        "unavailable",
        "internal error",
        "server error",
    ];
    if upstream.iter().any(|p| msg.contains(p)) {
        return Some("upstream error");
    }

    if is_acp
        && (msg.contains("not_found")
            || msg.contains("requested entity was not found")
            || msg.contains("code 404"))
    {
        return Some("upstream error");
    }

    None
}

/// Whether an ACP failure indicates the remote session entity is gone and must be re-created.
fn acp_needs_session_reset(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}").to_ascii_lowercase();
    msg.contains("not_found")
        || msg.contains("requested entity was not found")
        || msg.contains("code 404")
        || msg.contains("session not found")
        || msg.contains("unknown session")
}

fn format_retry_notice(
    label: &str,
    attempt: usize,
    delay: std::time::Duration,
    err: &anyhow::Error,
) -> String {
    let first_line = format!("{err:#}")
        .lines()
        .next()
        .unwrap_or("transient error")
        .trim()
        .to_string();
    let short = truncate_chars(&first_line, 120);
    let secs = delay.as_secs().max(1);
    format!("[{label} — retry {attempt}/{MAX_HARNESS_RETRIES} in {secs}s] {short}")
}

/// Fast, dependency-free token estimate: ~4 chars/token for ASCII, ~1.5 chars/token for
/// non-ASCII (CJK etc.). Good enough for a header hint; never sent anywhere.
pub fn estimate_tokens(text: &str) -> u64 {
    let (mut ascii, mut non_ascii) = (0u64, 0u64);
    for c in text.chars() {
        if c.is_ascii() {
            ascii += 1;
        } else {
            non_ascii += 1;
        }
    }
    ascii.div_ceil(4) + (non_ascii * 2).div_ceil(3)
}

/// Max characters of prior zoe context replayed into a brand-new ACP session (newest kept).
const ACP_HANDOFF_MAX_CHARS: usize = 32_000;

/// Render context messages as a plain-text handoff for a fresh ACP session.
fn render_context(messages: &[Message]) -> Option<String> {
    let body = messages
        .iter()
        .filter_map(|m| {
            let text = m.text_summary();
            let text = text.trim();
            let who = if m.role == Role::User { "User" } else { "Assistant" };
            (!text.is_empty()).then(|| format!("{who}: {text}"))
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    if body.is_empty() {
        return None;
    }
    let total = body.chars().count();
    let body = if total > ACP_HANDOFF_MAX_CHARS {
        let skip = body.char_indices().nth(total - ACP_HANDOFF_MAX_CHARS).map_or(0, |(i, _)| i);
        format!("[…earlier context elided…]\n{}", &body[skip..])
    } else {
        body
    };
    Some(format!("[Prior conversation in this zoe session]\n{body}"))
}

fn truncate_chars(s: &str, max: usize) -> &str {
    s.char_indices().nth(max).map_or(s, |(i, _)| &s[..i])
}

/// Lean harness note + AGENTS.md layers prepended to the first prompt of each ACP session.
fn build_acp_instructions(workdir: &Path, user_agents_path: Option<&Path>) -> String {
    let mut out = format!(
        "[zoe harness] You run inside zoe (working directory: {}). Every turn is snapshotted on \
         disk (CoW), so local changes are reversible. Outbound GET requests pass freely; \
         mutating requests (POST/PUT/PATCH/DELETE, git push) fail fast with 403 unless the host \
         is in the operator's `[guard].allow_hosts` — report a block instead of working around it. \
         zoe is a terminal UI with no artifact side panel: never write reports, plans, or scratch \
         files under `~/.gemini/` (or external app-data dirs); reply inline in chat for reports \
         and plans, write user-facing deliverables into the workspace, and put disposable \
         intermediate files in `/tmp/`. \
         To rename the current workspace or move this session into \
         another directory, run `zoe workspace rename <new-path>` or \
         `zoe workspace switch <target-dir>` (never raw `mv` on the workspace root). \
         Put runnable commands meant for the operator in fenced ```bash blocks so zoe renders \
         [copy] and [run] buttons on them.",
        workdir.display()
    );
    if let Some(text) = user_agents_path.and_then(read_nonempty_agents) {
        out.push_str("\n\n# User instructions (~/.config/zoe/AGENTS.md)\n");
        out.push_str(&text);
    }
    if let Some(text) = read_nonempty_agents(&workdir.join("AGENTS.md")) {
        out.push_str("\n\n# Project instructions (AGENTS.md)\n");
        out.push_str(&text);
    }
    out
}

const COMPACT_PROMPT: &str = "Context compaction: write a structured handoff note so a fresh model \
instance that sees ONLY this note can continue the work without losing the goal or drifting \
off-track. Do not call tools. Use exactly these sections:\n\
## Original Goal & Why\n\
What the operator originally asked for and why, as close to their own words as possible. Carry \
forward any earlier handoff's goal verbatim; this must never be lost or reinterpreted.\n\
## Decisions & Constraints\n\
Settled rulings, operator constraints, and approaches explicitly rejected or deferred (with why).\n\
## Current State & Files\n\
Exact file paths touched and what changed, commits made, build/test status, and what is \
already done and verified.\n\
## Active Task & Exact Next Step\n\
What was in progress right before compaction and the concrete next action (command, file, edit).\n\
Be specific (exact paths, commands, identifiers, error messages) and omit pleasantries.";

/// Stream a tool-free request and return its trimmed text output.
pub(crate) async fn collect_text(provider: &dyn LlmProvider, req: CompletionRequest<'_>) -> Result<String> {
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
    run_review_with_context(reviewer, payload, None).await
}

/// Send a single-turn, tool-free review request to `reviewer`, optionally prefixed with caller
/// context (spec, invariants, or focus areas).
pub async fn run_review_with_context(
    reviewer: &dyn LlmProvider,
    payload: &str,
    context: Option<&str>,
) -> Result<String> {
    let trimmed_ctx = context.map(str::trim).filter(|s| !s.is_empty());
    let prompt = match trimmed_ctx {
        Some(ctx) => format!(
            "Context / focus:\n{ctx}\n\nReview the following changes:\n\n```diff\n{payload}\n```"
        ),
        None => format!("Review the following changes:\n\n```diff\n{payload}\n```"),
    };
    let messages = vec![Message::user_text(prompt)];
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
        max_tokens_override: None,
    };
    let text = collect_text(reviewer, req).await?;
    if text.is_empty() {
        anyhow::bail!("reviewer returned no text");
    }
    Ok(text)
}

/// Resolve `profile` (defaulting to `sol` if configured, else `codex`) from `config.toml`,
/// run a single-turn tool-free review in the unsandboxed parent process, and return
/// `(reviewer_label, review_text)`.
pub async fn run_configured_review(
    profile: Option<&str>,
    payload: &str,
    context: Option<&str>,
) -> Result<(String, String)> {
    let cfg = crate::config::load_file_config(None)?;
    let chosen = profile
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            if cfg.models.contains_key("sol") {
                "sol".into()
            } else {
                "codex".into()
            }
        });
    let ov = crate::config::overrides_for_profile(&cfg, Some(&chosen), None);
    let resolved = crate::config::resolve_model(&cfg, &ov)?;
    let reviewer = build_provider(&resolved)?;
    let label = match reviewer.reasoning_effort() {
        Some(eff) if !eff.is_empty() => format!("{} ({eff})", reviewer.model_name()),
        _ => reviewer.model_name().to_string(),
    };
    let bounded_payload = truncate_utf8(payload.to_string(), REVIEW_MAX_BYTES);
    let review = run_review_with_context(reviewer.as_ref(), &bounded_payload, context).await?;
    Ok((label, review))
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
         - View: inspect images (PNG, JPEG, GIF, WebP).\n\
         - Web: search the web (Brave/Tavily/Gemini grounding) or read a URL as clean Markdown (Jina Reader).\n\n\
         Safety net:\n\
         - Every Bash command and Edit is automatically snapshotted on disk (CoW) so local changes are always reversible.\n\
         - Outbound GET/fetch requests pass freely; irreversible outbound requests (POST/PUT/PATCH/DELETE/git push) fail fast with 403 unless the host is in the operator's `[guard].allow_hosts`; if one is blocked, report it to the operator instead of retrying or working around it.\n\
         - To rename the current workspace or move this session into another directory, run `zoe workspace rename <new-path>` or `zoe workspace switch <target-dir>` (never raw `mv` on the workspace root).\n\
         - Put runnable commands meant for the operator in fenced ```bash blocks so zoe renders [copy] and [run] buttons on them.\n\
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
        let physics = PhysicsRuntime::start(&workdir, &store, false).await.unwrap();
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

    #[test]
    fn estimate_tokens_handles_ascii_cjk_and_mixed() {
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("abcd"), 1);
        assert_eq!(estimate_tokens("abcde"), 2);
        assert_eq!(estimate_tokens("你好世"), 2);
        assert_eq!(estimate_tokens("你好"), 2);
        // 8 ASCII -> 2, 3 CJK -> 2.
        assert_eq!(estimate_tokens("hi there你好世"), 2 + 2);
    }

    #[tokio::test]
    async fn estimated_context_tokens_tracks_context() {
        let dir = tempfile::tempdir().unwrap();
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, &dir.path().join("store"), false)
            .await
            .unwrap();
        let session = Session::create(&dir.path().join("sessions"), &workdir, "m").unwrap();
        let mut agent = Agent::new(
            workdir,
            Box::new(MockProvider { model: "m", effort: None }),
            session,
            physics,
        );
        let base = agent.estimated_context_tokens();
        assert!(base > 0, "system prompt alone yields a non-zero baseline");
        assert_eq!(base, estimate_tokens(agent.system_prompt()));

        agent.session_mut().push(Message::user_text("x".repeat(400))).unwrap();
        let grown = agent.estimated_context_tokens();
        assert_eq!(grown, base + 100);

        agent.clear_context(None).unwrap();
        assert_eq!(agent.estimated_context_tokens(), base);
    }

    #[tokio::test]
    async fn compact_and_clear_context_append_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, &dir.path().join("store"), false)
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

        agent.clear_context(None).unwrap();
        assert!(agent.session().context_messages().is_empty());
        let err = agent.generate_brief("(clean)", 8000).await.unwrap_err();
        assert!(err.to_string().contains("nothing to brief"));
        let err = agent.compact_context(None).await.unwrap_err();
        assert!(err.to_string().contains("nothing to compact"));
    }

    #[tokio::test]
    async fn generate_brief_reuses_cached_prefix_and_clear_carries_brief() {
        let dir = tempfile::tempdir().unwrap();
        let (mut agent, seen) = scripted_agent(dir.path(), vec![]).await;
        agent.session_mut().push(Message::user_text("build it")).unwrap();
        agent
            .session_mut()
            .push(Message { role: Role::Assistant, content: vec![ContentBlock::Text { text: "done".into() }] })
            .unwrap();
        let prompt_before = agent.system_prompt().to_string();

        // ScriptedProvider replies to tool-bearing requests with the (empty) next round.
        let err = agent.generate_brief("(clean)", 8000).await.unwrap_err();
        assert!(err.to_string().contains("no text"));
        {
            let seen = seen.lock().unwrap();
            let req = seen.last().unwrap();
            assert!(req.has_tools, "same tool prefix as normal turns so the cache can hit");
            assert_eq!(req.messages.len(), 3);
            let note = req.messages[2].text_summary();
            assert!(note.contains("## Current Goal & Why") && note.contains("(clean)"));
        }

        agent.clear_context(Some("## Current Goal & Why\nship".into())).unwrap();
        let ctx = agent.session().context_messages();
        assert_eq!(ctx.len(), 1);
        assert!(ctx[0].text_summary().starts_with(crate::session::CLEAR_BRIEF_HEADER));
        assert_eq!(agent.last_input_tokens(), 0);
        assert_eq!(agent.system_prompt(), prompt_before, "brief never enters the system prompt");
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

        let store = workdir.join(".zoe").join("store");
        let physics = PhysicsRuntime::start(&workdir, &store, false).await.unwrap();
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

    /// Records what each request looked like so tests can assert on the harness behavior.
    #[derive(Debug, Clone)]
    struct SeenRequest {
        has_tools: bool,
        messages: Vec<Message>,
        max_tokens_override: Option<u32>,
    }

    /// Replays scripted tool-loop rounds; tool-free requests (compaction) get a fixed summary.
    struct ScriptedProvider {
        rounds: std::sync::Mutex<std::collections::VecDeque<Vec<StreamEvent>>>,
        seen: std::sync::Arc<std::sync::Mutex<Vec<SeenRequest>>>,
    }

    #[async_trait::async_trait]
    impl LlmProvider for ScriptedProvider {
        fn model_name(&self) -> &str {
            "scripted"
        }
        async fn stream(
            &self,
            req: CompletionRequest<'_>,
            tx: mpsc::UnboundedSender<StreamEvent>,
        ) -> Result<()> {
            self.seen.lock().unwrap().push(SeenRequest {
                has_tools: !req.tools.is_empty(),
                messages: req.messages.to_vec(),
                max_tokens_override: req.max_tokens_override,
            });
            if req.tools.is_empty() {
                let _ = tx.send(StreamEvent::TextDelta("## Original Goal & Why\nship it".into()));
                return Ok(());
            }
            let round = self.rounds.lock().unwrap().pop_front().unwrap_or_default();
            for ev in round {
                let _ = tx.send(ev);
            }
            Ok(())
        }
    }

    fn usage(input: u64, cached: u64) -> StreamEvent {
        StreamEvent::Usage(Usage { input_tokens: input, output_tokens: 1, cached_tokens: cached })
    }

    fn read_call(id: &str) -> StreamEvent {
        StreamEvent::ToolCall {
            id: id.into(),
            name: "Read".into(),
            input: serde_json::json!({ "path": "a.txt" }),
            extra_content: None,
        }
    }

    async fn scripted_agent(
        dir: &Path,
        rounds: Vec<Vec<StreamEvent>>,
    ) -> (Agent, std::sync::Arc<std::sync::Mutex<Vec<SeenRequest>>>) {
        let workdir = dir.join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        std::fs::write(workdir.join("a.txt"), "hello\n").unwrap();
        let physics = PhysicsRuntime::start(&workdir, &dir.join("store"), false).await.unwrap();
        let session = Session::create(&dir.join("sessions"), &workdir, "scripted").unwrap();
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let provider = ScriptedProvider {
            rounds: std::sync::Mutex::new(rounds.into()),
            seen: std::sync::Arc::clone(&seen),
        };
        (Agent::new(workdir, Box::new(provider), session, physics), seen)
    }

    async fn run_turn(agent: &mut Agent, prompt: &str) -> Vec<AgentEvent> {
        let (tx, mut rx) = mpsc::unbounded_channel();
        agent.send_turn(prompt, tx).await.unwrap();
        let mut out = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            out.push(ev);
        }
        out
    }

    fn compacted_positions(events: &[AgentEvent]) -> Vec<usize> {
        events
            .iter()
            .enumerate()
            .filter(|(_, e)| matches!(e, AgentEvent::Compacted { auto: true, .. }))
            .map(|(i, _)| i)
            .collect()
    }

    #[tokio::test]
    async fn cancel_mid_tool_kills_bash_and_leaves_a_valid_session() {
        let dir = tempfile::tempdir().unwrap();
        let bash = |id: &str, cmd: &str| StreamEvent::ToolCall {
            id: id.into(),
            name: "Bash".into(),
            input: serde_json::json!({ "command": cmd }),
            extra_content: None,
        };
        let (mut agent, _seen) = scripted_agent(
            dir.path(),
            vec![vec![usage(100, 0), bash("t1", "touch started.txt && sleep 30"), read_call("t2")]],
        )
        .await;
        let (ctx, crx) = watch::channel(false);
        let canceller = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            let _ = ctx.send(true);
            ctx
        });
        let (tx, _rx) = mpsc::unbounded_channel();
        let start = std::time::Instant::now();
        let err = agent.send_turn_cancellable("run it", tx, crx).await.unwrap_err();
        assert!(is_turn_cancelled(&err), "{err:#}");
        assert!(classify_transient_error(&err, true).is_none(), "cancel is never retried");
        assert!(start.elapsed() < std::time::Duration::from_secs(10), "sleep 30 must be killed");
        drop(canceller.await);

        // user, assistant(tool_use x2), user(cancelled results for both), assistant(note).
        let msgs = agent.session().messages();
        assert_eq!(msgs.len(), 4);
        let results: Vec<_> = msgs[2]
            .content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::ToolResult { tool_use_id, is_error: true, content, .. } => {
                    Some((tool_use_id.as_str(), content.as_str()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(results, [("t1", CANCELLED_TOOL_RESULT), ("t2", CANCELLED_TOOL_RESULT)]);
        assert_eq!(msgs[3].role, Role::Assistant);
        assert_eq!(msgs[3].text_summary(), CANCELLED_NOTE);
        // Law 1 recorded the interrupted command's partial mutation.
        let last = agent.physics().snapshots().timeline().snapshots.last().unwrap().clone();
        assert!(last.diff.added.iter().any(|p| p.ends_with("started.txt")), "{:?}", last.diff);
    }

    #[test]
    fn turn_cancelled_with_partial_drops_blank_text() {
        let keep: anyhow::Error = TurnCancelled::with_partial("  partial reply \n").into();
        assert!(is_turn_cancelled(&keep));
        assert_eq!(keep.to_string(), "turn cancelled");
        assert_eq!(TurnCancelled::cancelled_partial_text(&keep), Some("  partial reply \n"));
        for blank in ["", "  \n\t "] {
            let err: anyhow::Error = TurnCancelled::with_partial(blank).into();
            assert!(is_turn_cancelled(&err));
            assert_eq!(TurnCancelled::cancelled_partial_text(&err), None);
        }
        let plain: anyhow::Error = TurnCancelled::new().into();
        assert_eq!(TurnCancelled::cancelled_partial_text(&plain), None);
    }

    #[tokio::test]
    async fn record_cancelled_turn_keeps_partial_text_ahead_of_the_note() {
        let dir = tempfile::tempdir().unwrap();
        let (mut agent, _seen) = scripted_agent(dir.path(), vec![]).await;
        agent.record_cancelled_turn(Some("  Done: all green.\n")).unwrap();
        agent.record_cancelled_turn(Some(" \n\t")).unwrap();
        agent.record_cancelled_turn(Some("")).unwrap();
        agent.record_cancelled_turn(None).unwrap();
        let texts: Vec<_> = agent.session().messages().iter().map(|m| m.text_summary()).collect();
        assert_eq!(
            texts,
            [
                format!("Done: all green.\n\n{CANCELLED_NOTE}"),
                CANCELLED_NOTE.to_string(),
                CANCELLED_NOTE.to_string(),
                CANCELLED_NOTE.to_string(),
            ]
        );
        assert!(agent.session().messages().iter().all(|m| m.role == Role::Assistant));
    }

    /// Streams two text deltas, then hangs until the stream future is dropped.
    struct HangingTextProvider;

    #[async_trait::async_trait]
    impl LlmProvider for HangingTextProvider {
        fn model_name(&self) -> &str {
            "hanging"
        }
        async fn stream(
            &self,
            _req: CompletionRequest<'_>,
            tx: mpsc::UnboundedSender<StreamEvent>,
        ) -> Result<()> {
            let _ = tx.send(StreamEvent::TextDelta("All tests ".into()));
            let _ = tx.send(StreamEvent::TextDelta("pass.".into()));
            std::future::pending::<()>().await;
            Ok(())
        }
    }

    #[tokio::test]
    async fn cancel_mid_stream_keeps_the_streamed_text() {
        let dir = tempfile::tempdir().unwrap();
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, &dir.path().join("store"), false).await.unwrap();
        let session = Session::create(&dir.path().join("sessions"), &workdir, "hang").unwrap();
        let mut agent = Agent::new(workdir, Box::new(HangingTextProvider), session, physics);

        let (ctx, crx) = watch::channel(false);
        let canceller = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            let _ = ctx.send(true);
            ctx
        });
        let (tx, mut rx) = mpsc::unbounded_channel();
        let err = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            agent.send_turn_cancellable("status?", tx, crx),
        )
        .await
        .expect("cancel must end the hung stream")
        .unwrap_err();
        drop(canceller.await);
        assert!(is_turn_cancelled(&err), "{err:#}");
        assert_eq!(TurnCancelled::cancelled_partial_text(&err), Some("All tests pass."));

        let mut streamed = String::new();
        while let Ok(ev) = rx.try_recv() {
            if let AgentEvent::TextDelta(d) = ev {
                streamed.push_str(&d);
            }
        }
        assert_eq!(streamed, "All tests pass.");

        let msgs = agent.session().messages();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[1].role, Role::Assistant);
        assert_eq!(msgs[1].text_summary(), format!("All tests pass.\n\n{CANCELLED_NOTE}"));
    }

    #[tokio::test]
    async fn soft_threshold_warns_once_then_compacts_at_end_of_turn() {
        let dir = tempfile::tempdir().unwrap();
        let (mut agent, seen) = scripted_agent(
            dir.path(),
            vec![
                vec![usage(1200, 0), read_call("t1")],
                vec![usage(1250, 0), read_call("t2")],
                vec![usage(1300, 1000), StreamEvent::TextDelta("done".into())],
            ],
        )
        .await;
        agent.set_context_limits(1000, 500);

        let events = run_turn(&mut agent, "build the thing").await;
        let seen = seen.lock().unwrap().clone();
        // 3 tool-loop rounds + 1 compaction request.
        assert_eq!(seen.len(), 4);
        let note = |req: &SeenRequest| req.messages.last().unwrap().text_summary();
        let round2 = note(&seen[1]);
        assert!(
            round2.contains("[harness] Context reached 1200 tokens (threshold 1000).")
                && round2.contains("hard limit 1500"),
            "{round2}"
        );
        assert!(!note(&seen[2]).contains("[harness]"), "soft warning is sent only once");
        assert!(!seen[3].has_tools, "compaction is tool-free");
        assert!(note(&seen[3]).contains("## Original Goal & Why"));
        assert!(note(&seen[3]).contains("## Active Task & Exact Next Step"));

        let pos = compacted_positions(&events);
        assert_eq!(pos.len(), 1);
        assert!(matches!(events.last(), Some(AgentEvent::TurnFinished)));
        assert_eq!(pos[0], events.len() - 2, "compaction is announced right before TurnFinished");

        let ctx = agent.session().context_messages();
        assert_eq!(ctx.len(), 1);
        assert!(ctx[0].text_summary().starts_with("[Compacted conversation summary]\n## Original Goal"));
        assert_eq!(agent.last_input_tokens(), 0);
    }

    #[tokio::test]
    async fn hard_ceiling_compacts_mid_turn_and_continues() {
        let dir = tempfile::tempdir().unwrap();
        let (mut agent, seen) = scripted_agent(
            dir.path(),
            vec![
                vec![usage(1600, 0), read_call("t1")],
                vec![usage(300, 0), StreamEvent::TextDelta("finished".into())],
            ],
        )
        .await;
        agent.set_context_limits(1000, 500);

        let events = run_turn(&mut agent, "go").await;
        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 3);
        assert!(!seen[1].has_tools, "second request is the forced compaction");
        assert!(!seen[1].messages.iter().any(|m| m.text_summary().contains("[harness]")));
        // The turn continues on the compacted context only.
        assert_eq!(seen[2].messages.len(), 1);
        assert!(seen[2].messages[0].text_summary().starts_with("[Compacted conversation summary]"));

        assert_eq!(compacted_positions(&events).len(), 1);
        assert!(matches!(events.last(), Some(AgentEvent::TurnFinished)));
        let ctx = agent.session().context_messages();
        assert_eq!(ctx.len(), 2);
        assert_eq!(ctx[1].text_summary(), "finished");
        assert_eq!(agent.last_input_tokens(), 300);
    }

    #[tokio::test]
    async fn deferred_soft_compact_skips_end_of_turn_but_keeps_hard_ceiling() {
        let dir = tempfile::tempdir().unwrap();
        let (mut agent, seen) = scripted_agent(
            dir.path(),
            vec![
                vec![usage(1200, 0), read_call("t1")],
                vec![usage(1300, 0), StreamEvent::TextDelta("done".into())],
            ],
        )
        .await;
        agent.set_context_limits(1000, 500);
        agent.set_defer_soft_compact(true);
        let events = run_turn(&mut agent, "go").await;
        assert!(compacted_positions(&events).is_empty(), "soft handoff is left to the caller");
        assert_eq!(seen.lock().unwrap().len(), 2);
        assert!(seen.lock().unwrap().iter().all(|r| r.has_tools));
        assert!(agent.over_soft_limit());
        assert_eq!(agent.last_input_tokens(), 1300);

        // The mid-turn hard ceiling remains a safety fuse.
        let dir = tempfile::tempdir().unwrap();
        let (mut agent, seen) = scripted_agent(
            dir.path(),
            vec![
                vec![usage(1600, 0), read_call("t1")],
                vec![usage(300, 0), StreamEvent::TextDelta("finished".into())],
            ],
        )
        .await;
        agent.set_context_limits(1000, 500);
        agent.set_defer_soft_compact(true);
        let events = run_turn(&mut agent, "go").await;
        assert_eq!(compacted_positions(&events).len(), 1);
        assert!(!seen.lock().unwrap()[1].has_tools, "forced mid-turn compaction");
    }

    #[tokio::test]
    async fn auto_compact_disabled_when_threshold_is_zero() {
        let dir = tempfile::tempdir().unwrap();
        let (mut agent, seen) = scripted_agent(
            dir.path(),
            vec![
                vec![usage(9_000_000, 0), read_call("t1")],
                vec![usage(9_000_000, 0), StreamEvent::TextDelta("ok".into())],
            ],
        )
        .await;
        agent.set_context_limits(0, 50_000);
        let events = run_turn(&mut agent, "go").await;
        assert!(compacted_positions(&events).is_empty());
        assert!(seen.lock().unwrap().iter().all(|r| r.has_tools));
        assert!(!seen.lock().unwrap()[1].messages.last().unwrap().text_summary().contains("[harness]"));
    }

    #[tokio::test]
    async fn keepwarm_ping_reuses_prefix_without_mutating_session() {
        let dir = tempfile::tempdir().unwrap();
        let (mut agent, seen) = scripted_agent(dir.path(), vec![vec![usage(5000, 4800)]]).await;
        let err = agent.keepwarm_ping().await.unwrap_err();
        assert!(err.to_string().contains("empty context"));

        agent.session_mut().push(Message::user_text("hi")).unwrap();
        agent
            .session_mut()
            .push(Message { role: Role::Assistant, content: vec![ContentBlock::Text { text: "hello".into() }] })
            .unwrap();
        let before = agent.session().messages().len();

        let u = agent.keepwarm_ping().await.unwrap().unwrap();
        assert_eq!((u.input_tokens, u.cached_tokens), (5000, 4800));
        assert_eq!(agent.session().messages().len(), before, "session history is untouched");
        assert_eq!(agent.session().context_messages().len(), 2);

        {
            let seen = seen.lock().unwrap();
            let req = seen.last().unwrap();
            assert!(req.has_tools, "same tool prefix as normal turns so the cache can hit");
            assert_eq!(req.max_tokens_override, None);
            assert_eq!(req.messages.len(), 3);
            assert!(req.messages[2].text_summary().contains("single dot"));
        }

        // Trailing user message: ping merges into it to keep strict alternation.
        agent.session_mut().push(Message::user_text("pending")).unwrap();
        let err = agent.keepwarm_ping().await.unwrap_err();
        assert!(err.to_string().contains("no usage"), "script exhausted -> no usage reported");
        let seen = seen.lock().unwrap();
        let req = seen.last().unwrap();
        assert_eq!(req.messages.len(), 3);
        assert_eq!(req.messages[2].content.len(), 2);
        assert_eq!(agent.session().messages().len(), before + 1);
    }

    fn acp_resolved(command: String, args: Vec<String>, model: &str) -> ResolvedModel {
        ResolvedModel {
            name: "mockacp".into(),
            provider: ProviderKind::Acp,
            model: model.into(),
            base_url: String::new(),
            api_key: String::new(),
            max_tokens: 8192,
            thinking_budget: None,
            reasoning_effort: Some("medium".into()),
            headers: Default::default(),
            session_header: None,
            reasoning_passback: false,
            cache_style: Default::default(),
            command: Some(command),
            args,
            efforts: Vec::new(),
        }
    }

    #[tokio::test]
    async fn hibernate_idle_subprocess_resumes_acp_and_reseeds_claude() {
        // ACP: the next turn respawns and reattaches the same remote session.
        let dir = tempfile::tempdir().unwrap();
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, &dir.path().join("store"), false).await.unwrap();
        let session = Session::create(&dir.path().join("sessions"), &workdir, "m").unwrap();
        let (cmd, args, log) = crate::acp::tests::mock_resumable_agent(dir.path(), "ok");
        let resolved = acp_resolved(cmd, args, "gemini-4-carbon");
        let mut agent = Agent::new_from_resolved(workdir, &resolved, session, physics).unwrap();
        assert_eq!(agent.hibernate_idle_subprocess(), None, "nothing spawned yet");
        run_turn(&mut agent, "hello").await;
        assert_eq!(agent.hibernate_idle_subprocess(), Some("acp"));
        assert!(!acp_session_live(&mut agent));
        assert_eq!(agent.hibernate_idle_subprocess(), None, "already hibernated");
        let events = run_turn(&mut agent, "after nap").await;
        assert!(matches!(events.last(), Some(AgentEvent::TurnFinished)), "{events:?}");
        assert_eq!(acp_method_count(&log, "initialize"), 2, "respawned");
        assert_eq!(acp_method_count(&log, "session/new"), 1);
        let msgs = crate::acp::tests::logged(&log);
        let resume = msgs.iter().find(|m| m["method"] == "session/resume").unwrap();
        assert_eq!(resume["params"]["sessionId"], "s1");
        let last = msgs.iter().rev().find(|m| m["method"] == "session/prompt").unwrap();
        assert_eq!(last["params"]["sessionId"], "s1");
        assert_eq!(last["params"]["prompt"][0]["text"], "after nap", "bare prompt on resume");

        // Claude Code: the fresh process is seeded with the zoe conversation so far.
        let dir = tempfile::tempdir().unwrap();
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, &dir.path().join("store"), false).await.unwrap();
        let session = Session::create(&dir.path().join("sessions"), &workdir, "m").unwrap();
        let (wrapper, log) = crate::claude::tests::mock_claude(dir.path());
        let mut resolved = acp_resolved(wrapper.to_string_lossy().into_owned(), vec![], "opus");
        resolved.provider = ProviderKind::ClaudeCode;
        let mut agent = Agent::new_from_resolved(workdir, &resolved, session, physics).unwrap();
        run_turn(&mut agent, "build it").await;
        assert_eq!(agent.hibernate_idle_subprocess(), Some("claude"));
        assert_eq!(agent.hibernate_idle_subprocess(), None);
        let events = run_turn(&mut agent, "after nap").await;
        assert!(matches!(events.last(), Some(AgentEvent::TurnFinished)), "{events:?}");
        let lines = std::fs::read_to_string(&log).unwrap();
        let logged: Vec<Value> = lines.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(logged.iter().filter(|v| v.get("argv").is_some()).count(), 2, "respawned");
        let prompts: Vec<&str> = logged.iter().filter_map(|v| v["message"]["content"].as_str()).collect();
        let reseeded = prompts.last().unwrap();
        assert!(reseeded.contains("User: build it"), "{reseeded}");
        assert!(reseeded.ends_with("after nap"), "{reseeded}");
    }

    #[tokio::test]
    async fn claude_code_turns_snapshot_persist_blocks_and_seed_context() {
        let dir = tempfile::tempdir().unwrap();
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        std::fs::write(workdir.join("AGENTS.md"), "Keep it tiny.\n").unwrap();
        let physics = PhysicsRuntime::start(&workdir, &dir.path().join("store"), false).await.unwrap();
        let mut session = Session::create(&dir.path().join("sessions"), &workdir, "m").unwrap();
        session.push(Message::user_text("earlier question")).unwrap();
        let (wrapper, log) = crate::claude::tests::mock_claude(dir.path());
        let mut resolved = acp_resolved(wrapper.to_string_lossy().into_owned(), vec![], "opus");
        resolved.provider = ProviderKind::ClaudeCode;
        let mut agent = Agent::new_from_resolved(workdir.clone(), &resolved, session, physics).unwrap();
        assert!(agent.is_external_agent() && !agent.is_acp());
        assert_eq!((agent.model_name(), agent.reasoning_effort()), ("opus", Some("medium")));
        assert!(agent.keepwarm_ping().await.unwrap().is_none(), "keepwarm is a no-op on Claude Code");
        let steps_before = agent.physics().snapshots().timeline().snapshots.len();

        let events = run_turn(&mut agent, "build it").await;
        assert!(matches!(events.last(), Some(AgentEvent::TurnFinished)));
        assert!(events.iter().any(|e| matches!(e, AgentEvent::ToolStart { summary, .. } if summary == "Write claude_out.txt")));
        assert_eq!(agent.last_input_tokens(), 7, "context fill from message_start");

        let tl = agent.physics().snapshots().timeline();
        assert_eq!(tl.snapshots.len(), steps_before + 1);
        let snap = tl.snapshots.last().unwrap();
        assert_eq!(snap.label, "claude: build it");
        assert!(snap.diff.added.iter().any(|p| p.ends_with("claude_out.txt")), "{:?}", snap.diff);

        let ctx = agent.session().context_messages();
        assert_eq!(ctx.len(), 3);
        assert_eq!(ctx[2].text_summary(), "echo:ld it");
        assert!(ctx[2].content.iter().any(|b| matches!(b, ContentBlock::Thinking { text, .. } if text == "hmm")));
        assert!(ctx[2].content.iter().any(|b| matches!(
            b,
            ContentBlock::AcpTool { name, output, is_error: false, .. } if name == "Write" && output == "written"
        )));

        // Second turn reuses the process; a model switch respawns and reseeds from zoe context.
        run_turn(&mut agent, "again").await;
        let mut switched = resolved.clone();
        switched.model = "sonnet".into();
        agent.switch_model(&switched).await.unwrap();
        assert_eq!(agent.model_name(), "sonnet");
        run_turn(&mut agent, "third").await;

        let lines = std::fs::read_to_string(&log).unwrap();
        let logged: Vec<Value> = lines.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let argvs: Vec<&Value> = logged.iter().filter(|v| v.get("argv").is_some()).collect();
        assert_eq!(argvs.len(), 2, "one spawn per conversation");
        assert!(argvs[1]["argv"].as_array().unwrap().iter().any(|a| a == "sonnet"));
        let prompts: Vec<&str> = logged.iter().filter_map(|v| v["message"]["content"].as_str()).collect();
        assert!(prompts[0].starts_with("[zoe harness]"), "{}", prompts[0]);
        assert!(prompts[0].contains("no artifact side panel") && prompts[0].contains("`/tmp/`"));
        assert!(prompts[0].contains("# Project instructions (AGENTS.md)\nKeep it tiny."));
        assert!(prompts[0].contains("[Prior conversation in this zoe session]\nUser: earlier question"));
        assert!(prompts[0].ends_with("build it"));
        assert_eq!(prompts[1], "again");
        assert!(prompts[2].contains("User: again") && prompts[2].ends_with("third"), "{}", prompts[2]);
    }

    #[tokio::test]
    async fn acp_turns_snapshot_log_session_and_carry_handoffs() {
        let dir = tempfile::tempdir().unwrap();
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        std::fs::write(workdir.join("AGENTS.md"), "Keep it tiny.\n").unwrap();
        let physics = PhysicsRuntime::start(&workdir, &dir.path().join("store"), false).await.unwrap();
        let mut session = Session::create(&dir.path().join("sessions"), &workdir, "m").unwrap();
        session.push(Message::user_text("earlier question")).unwrap();
        let (cmd, args, log) = crate::acp::tests::mock_agent(dir.path());
        let resolved = acp_resolved(cmd, args, "gemini-4-carbon");
        let mut agent = Agent::new_from_resolved(workdir.clone(), &resolved, session, physics).unwrap();
        assert!(agent.is_acp());
        assert_eq!((agent.model_name(), agent.reasoning_effort()), ("gemini-4-carbon", Some("medium")));
        assert!(agent.keepwarm_ping().await.unwrap().is_none(), "keepwarm is a no-op on ACP");
        let steps_before = agent.physics().snapshots().timeline().snapshots.len();

        let events = run_turn(&mut agent, "build it").await;
        assert!(matches!(events.last(), Some(AgentEvent::TurnFinished)));
        assert!(events.iter().any(|e| matches!(e, AgentEvent::ToolStart { summary, .. } if summary == "Run ls")));
        assert_eq!(agent.last_input_tokens(), 1234, "context fill from usage_update");

        // Law 1: the turn's disk changes are one rewindable snapshot step.
        let tl = agent.physics().snapshots().timeline();
        assert_eq!(tl.snapshots.len(), steps_before + 1);
        let snap = tl.snapshots.last().unwrap();
        assert_eq!(snap.label, "acp: build it");
        assert!(snap.diff.added.iter().any(|p| p.ends_with("acp_out.txt")), "{:?}", snap.diff);

        let ctx = agent.session().context_messages();
        assert_eq!(ctx.len(), 3);
        assert_eq!(ctx[1].text_summary(), "build it");
        // Blocks keep their live streamed order: text before the tools stays before them.
        assert_eq!(ctx[2].text_summary(), "Hello\nworld");
        let c = &ctx[2].content;
        assert_eq!(c.len(), 5, "{c:?}");
        assert!(matches!(&c[0], ContentBlock::Thinking { text, signature: None, .. } if text == "hmm"));
        assert!(matches!(&c[1], ContentBlock::Text { text } if text == "Hello"));
        assert!(matches!(
            &c[2],
            ContentBlock::AcpTool { name, summary, is_error: false, .. }
            if name == "execute" && summary == "Run ls"
        ));
        assert!(matches!(&c[3], ContentBlock::AcpTool { summary, is_error: true, .. } if summary == "Edit b.rs"));
        assert!(matches!(&c[4], ContentBlock::Text { text } if text == "world"));

        let prompt_text = |n: usize| {
            let prompts: Vec<Value> = crate::acp::tests::logged(&log)
                .into_iter()
                .filter(|m| m["method"] == "session/prompt")
                .collect();
            prompts[n]["params"]["prompt"][0]["text"].as_str().unwrap().to_string()
        };
        // First prompt of a new session: harness note + AGENTS.md + prior zoe context.
        let first = prompt_text(0);
        assert!(first.starts_with("[zoe harness]"), "{first}");
        assert!(first.contains("# Project instructions (AGENTS.md)\nKeep it tiny."));
        assert!(first.contains("[Prior conversation in this zoe session]\nUser: earlier question"));
        assert!(first.ends_with("\n\n---\n\nbuild it"));

        // `/clear` with a handoff opens a fresh ACP session that starts from it.
        agent.clear_context(Some("## Current Goal & Why\nship".into())).unwrap();
        assert_eq!(agent.last_input_tokens(), 0);
        run_turn(&mut agent, "continue").await;
        let second = prompt_text(1);
        assert!(second.contains("## Current Goal & Why\nship") && !second.contains("earlier question"), "{second}");
        assert!(second.ends_with("continue"));

        // `/effort` on the same agent keeps the session; switching to an LLM and back works.
        let mut effort = resolved.clone();
        effort.reasoning_effort = Some("high".into());
        agent.switch_model(&effort).await.unwrap();
        assert_eq!(agent.reasoning_effort(), Some("high"));
        run_turn(&mut agent, "third").await;
        assert_eq!(prompt_text(2), "third");

        agent.set_provider(Box::new(MockProvider { model: "llm", effort: None }));
        assert!(!agent.is_acp());
        assert_eq!(agent.model_name(), "llm");
        agent.switch_model(&resolved).await.unwrap();
        assert!(agent.is_acp());
        run_turn(&mut agent, "back").await;
        assert!(prompt_text(3).contains("User: third"), "fresh session replays the zoe context");

        // A brief on a not-yet-live ACP session is seeded with the zoe context too.
        agent.switch_model(&acp_resolved(resolved.command.clone().unwrap(), resolved.args.clone(), "x")).await.unwrap();
        agent.set_provider(Box::new(MockProvider { model: "llm", effort: None }));
        agent.switch_model(&resolved).await.unwrap();
        agent.generate_brief("(clean)", 8000).await.unwrap();
        assert!(prompt_text(4).contains("User: back"), "{}", prompt_text(4));

        // One-shot LLM providers refuse ACP profiles with a clear message.
        let err = build_provider(&resolved).err().unwrap();
        assert!(err.to_string().contains("ACP agent backend"), "{err}");
    }

    /// ACP agent on the mock agent with a 1ms retry base delay, plus the mock's message log.
    async fn mock_acp_agent(dir: &std::path::Path) -> (Agent, std::path::PathBuf) {
        let workdir = dir.join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, &dir.join("store"), false).await.unwrap();
        let session = Session::create(&dir.join("sessions"), &workdir, "m").unwrap();
        let (cmd, args, log) = crate::acp::tests::mock_agent(dir);
        let resolved = acp_resolved(cmd, args, "gemini-4-carbon");
        let mut agent = Agent::new_from_resolved(workdir, &resolved, session, physics).unwrap();
        agent.set_retry_base_delay(std::time::Duration::from_millis(1));
        (agent, log)
    }

    fn acp_session_live(agent: &mut Agent) -> bool {
        let Backend::Acp(acp) = &mut agent.backend else { panic!("not ACP") };
        acp.is_session_live()
    }

    fn acp_method_count(log: &std::path::Path, method: &str) -> usize {
        crate::acp::tests::logged(log).iter().filter(|m| m["method"] == method).count()
    }

    fn session_file(agent: &Agent) -> String {
        std::fs::read_to_string(agent.session().path()).unwrap()
    }

    #[tokio::test]
    async fn acp_inband_not_found_resets_session_and_retries_without_persisting_banner() {
        let dir = tempfile::tempdir().unwrap();
        let (mut agent, log) = mock_acp_agent(dir.path()).await;
        run_turn(&mut agent, "hello").await;
        // The server evicts s1 after this turn; the next prompt on it gets the in-band banner.
        run_turn(&mut agent, "POISON the session").await;

        let events = run_turn(&mut agent, "next step").await;
        assert!(matches!(events.last(), Some(AgentEvent::TurnFinished)));
        assert!(
            events.iter().any(|e| matches!(e, AgentEvent::Notice(n) if n.contains("retry 1/") && n.contains("NOT_FOUND"))),
            "{events:?}"
        );

        let prompts: Vec<Value> = crate::acp::tests::logged(&log)
            .into_iter()
            .filter(|m| m["method"] == "session/prompt")
            .collect();
        let last = prompts.last().unwrap();
        assert_eq!(last["params"]["sessionId"], "s2", "retry runs on a fresh session");
        let seeded = last["params"]["prompt"][0]["text"].as_str().unwrap();
        assert!(seeded.contains("User: next step"), "fresh session is seeded with zoe context: {seeded}");
        assert_eq!(acp_method_count(&log, "initialize"), 1, "first retry reuses the subprocess");

        let ctx = agent.session().context_messages();
        assert_eq!(ctx.last().unwrap().text_summary(), "Hello\nworld");
        let file = session_file(&agent);
        assert!(!file.contains("NOT_FOUND") && !file.contains('\u{26a0}'), "{file}");
    }

    #[tokio::test]
    async fn acp_exhausted_not_found_retries_clear_the_dead_session() {
        let dir = tempfile::tempdir().unwrap();
        let (mut agent, log) = mock_acp_agent(dir.path()).await;
        let (tx, mut rx) = mpsc::unbounded_channel();
        let err = agent.send_turn("ALWAYS404 go", tx).await.unwrap_err();
        assert!(format!("{err:#}").contains("NOT_FOUND (code 404)"), "{err:#}");

        let mut notices = 0;
        while let Ok(ev) = rx.try_recv() {
            notices += matches!(ev, AgentEvent::Notice(_)) as usize;
        }
        assert_eq!(notices, MAX_HARNESS_RETRIES);
        assert_eq!(acp_method_count(&log, "session/prompt"), MAX_HARNESS_RETRIES + 1);
        // Retry 1 reuses the subprocess; retries 2 and 3 respawn it.
        assert_eq!(acp_method_count(&log, "initialize"), 3);
        assert!(!acp_session_live(&mut agent), "the broken session_id must not survive");
        assert!(!session_file(&agent).contains("NOT_FOUND"));
    }

    #[tokio::test]
    async fn acp_compact_recovers_from_inband_not_found_on_a_fresh_session() {
        let dir = tempfile::tempdir().unwrap();
        let (mut agent, log) = mock_acp_agent(dir.path()).await;
        run_turn(&mut agent, "hello").await;
        run_turn(&mut agent, "POISON the session").await;

        let summary = agent.compact_context(None).await.unwrap();
        assert_eq!(summary, "Hello world");
        assert_eq!(acp_method_count(&log, "initialize"), 2, "oneshot retry respawns the agent");
        let prompts: Vec<Value> = crate::acp::tests::logged(&log)
            .into_iter()
            .filter(|m| m["method"] == "session/prompt")
            .collect();
        let retry = prompts.last().unwrap()["params"]["prompt"][0]["text"].as_str().unwrap();
        assert!(retry.contains("User: POISON the session"), "retry is reseeded: {retry}");
        assert!(!session_file(&agent).contains("NOT_FOUND"));

        // A backend that keeps failing never yields a banner as the compact boundary, and
        // the dead session is dropped so the next turn starts clean.
        let before = agent.session().context_messages().len();
        let err = agent.compact_context(Some("ALWAYS404")).await.unwrap_err();
        assert!(format!("{err:#}").contains("NOT_FOUND"), "{err:#}");
        assert_eq!(agent.session().context_messages().len(), before);
        assert!(!session_file(&agent).contains("NOT_FOUND"));
        assert!(!acp_session_live(&mut agent));
        let events = run_turn(&mut agent, "after").await;
        assert!(matches!(events.last(), Some(AgentEvent::TurnFinished)));
    }

    /// Start zoe's agent in `dir/<repo>`, as a process reload would: reopens `session` if given.
    async fn boot_acp(
        dir: &std::path::Path,
        repo: &str,
        resolved: &ResolvedModel,
        session: Option<&std::path::Path>,
    ) -> Agent {
        let workdir = dir.join(repo);
        std::fs::create_dir_all(&workdir).unwrap();
        let store = dir.join(format!("store-{repo}"));
        let physics = PhysicsRuntime::start(&workdir, &store, false).await.unwrap();
        let session = match session {
            Some(p) => Session::open(p).unwrap(),
            None => Session::create(&dir.join("sessions"), &workdir, "m").unwrap(),
        };
        let mut agent = Agent::new_from_resolved(workdir, resolved, session, physics).unwrap();
        agent.set_retry_base_delay(std::time::Duration::from_millis(1));
        agent
    }

    /// `(sessionId, text)` of the last `session/prompt`.
    fn last_acp_prompt(log: &std::path::Path) -> (String, String) {
        let msgs = crate::acp::tests::logged(log);
        let p = &msgs.iter().rev().find(|m| m["method"] == "session/prompt").unwrap()["params"];
        (
            p["sessionId"].as_str().unwrap().to_string(),
            p["prompt"][0]["text"].as_str().unwrap().to_string(),
        )
    }

    #[tokio::test]
    async fn acp_reload_resumes_the_remote_session_and_context_usage() {
        let dir = tempfile::tempdir().unwrap();
        let (cmd, args, log) = crate::acp::tests::mock_resumable_agent(dir.path(), "ok");
        let resolved = acp_resolved(cmd, args, "gemini-4-carbon");
        let mut agent = boot_acp(dir.path(), "repo", &resolved, None).await;
        // Make the first live session `s2`, which a fresh process would never hand out first.
        run_turn(&mut agent, "warmup").await;
        agent.clear_context(None).unwrap();
        run_turn(&mut agent, "hello").await;
        assert_eq!((agent.last_input_tokens(), agent.last_cached_tokens()), (1234, 0));
        let path = agent.session().path().to_path_buf();
        drop(agent);

        // Twice, so the state re-recorded by a resumed turn is itself resumable.
        for prompt in ["after reload", "after second reload"] {
            let mut agent = boot_acp(dir.path(), "repo", &resolved, Some(&path)).await;
            assert_eq!((agent.last_input_tokens(), agent.last_cached_tokens()), (1234, 0));
            run_turn(&mut agent, prompt).await;
            assert_eq!(last_acp_prompt(&log), ("s2".into(), prompt.into()));
        }
        assert_eq!(acp_method_count(&log, "session/resume"), 2);
        assert_eq!(acp_method_count(&log, "session/new"), 2, "only the pre-reload sessions");
    }

    #[tokio::test]
    async fn acp_reload_falls_back_to_a_seeded_session_when_resume_fails() {
        let dir = tempfile::tempdir().unwrap();
        let (cmd, args, log) = crate::acp::tests::mock_resumable_agent(dir.path(), "fail");
        let resolved = acp_resolved(cmd, args, "gemini-4-carbon");
        let mut agent = boot_acp(dir.path(), "repo", &resolved, None).await;
        run_turn(&mut agent, "hello").await;
        let path = agent.session().path().to_path_buf();
        drop(agent);

        let mut agent = boot_acp(dir.path(), "repo", &resolved, Some(&path)).await;
        run_turn(&mut agent, "after reload").await;
        assert_eq!(acp_method_count(&log, "session/resume"), 1);
        let (_, text) = last_acp_prompt(&log);
        assert!(text.starts_with("[zoe harness]"), "{text}");
        assert!(text.contains("[Prior conversation in this zoe session]\nUser: hello"), "{text}");
        assert!(text.ends_with("\n\n---\n\nafter reload"), "{text}");
    }

    #[tokio::test]
    async fn acp_reload_does_not_resume_an_invalidated_session() {
        for case in ["clear", "compact", "rewind", "workdir", "backend", "provider", "offline-backend"] {
            let dir = tempfile::tempdir().unwrap();
            let (cmd, args, log) = crate::acp::tests::mock_resumable_agent(dir.path(), "ok");
            let resolved = acp_resolved(cmd, args, "gemini-4-carbon");
            let mut other = resolved.clone();
            other.args.push("--other-agent".into());
            let mut agent = boot_acp(dir.path(), "repo", &resolved, None).await;
            run_turn(&mut agent, "hello").await;
            assert!(agent.session().last_acp_session().is_some(), "{case}");
            let path = agent.session().path().to_path_buf();
            let mut repo = "repo";
            match case {
                "clear" => agent.clear_context(None).unwrap(),
                "compact" => drop(agent.compact_context(None).await.unwrap()),
                "rewind" => {
                    let out = agent.workdir().join("acp_out.txt");
                    assert!(out.exists());
                    agent.rewind(0).unwrap();
                    assert!(!out.exists(), "the disk is rewound too");
                    assert!(!acp_session_live(&mut agent), "live session is dropped");
                    assert_eq!((agent.last_input_tokens(), agent.last_cached_tokens()), (0, 0));
                }
                "workdir" => repo = "moved",
                "backend" => {
                    agent.switch_model(&other).await.unwrap();
                    agent.switch_model(&resolved).await.unwrap();
                }
                "provider" => agent.set_provider(Box::new(MockProvider { model: "llm", effort: None })),
                // `--resume` under another agent, then back: its turns never reached `s1`.
                "offline-backend" => {
                    drop(agent);
                    agent = boot_acp(dir.path(), "repo", &other, Some(&path)).await;
                }
                _ => unreachable!(),
            }
            drop(agent);

            let mut agent = boot_acp(dir.path(), repo, &resolved, Some(&path)).await;
            assert_eq!((agent.last_input_tokens(), agent.last_cached_tokens()), (0, 0), "{case}");
            run_turn(&mut agent, "again").await;
            assert_eq!(acp_method_count(&log, "session/resume"), 0, "{case}");
            assert!(last_acp_prompt(&log).1.starts_with("[zoe harness]"), "{case}");
        }
    }

    /// Boot an ACP agent whose `agy` account scope is the test file `scope`, over a session
    /// whose saved remote state carries `saved_fp`. Returns the agent and the scope file.
    async fn boot_acp_with_account(
        dir: &std::path::Path,
        scope: Option<&str>,
        saved_fp: Option<&str>,
    ) -> (Agent, std::path::PathBuf) {
        let workdir = dir.join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, &dir.join("store"), false).await.unwrap();
        let scope_path = dir.join("credential-user-scope");
        if let Some(sc) = scope {
            std::fs::write(&scope_path, sc).unwrap();
        }
        let mut acp = AcpClient::new("python3", vec!["mock.py".into()], "m", None);
        acp.set_account_scope_path_for_test(Some(scope_path.clone()));
        let mut session = Session::create(&dir.join("sessions"), &workdir, "m").unwrap();
        session.push(Message::user_text("earlier question")).unwrap();
        session
            .record_acp_session(Some(SessionAcpState {
                session_id: "remote-1".into(),
                agent_key: acp.agent_key(),
                workdir: Some(workdir.clone()),
                context_tokens: Some(4242),
                cached_tokens: Some(42),
                account_fingerprint: saved_fp.map(str::to_string),
            }))
            .unwrap();
        let path = session.path().to_path_buf();
        drop(session);
        let agent = Agent::with_backend(workdir, Backend::Acp(acp), Session::open(&path).unwrap(), physics);
        (agent, scope_path)
    }

    fn fp_of(scope: &str) -> String {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("s");
        std::fs::write(&p, scope).unwrap();
        crate::acp::read_account_fingerprint(&p).unwrap()
    }

    #[tokio::test]
    async fn acp_restore_drops_a_saved_session_from_another_agy_account() {
        let (a, b) = (fp_of("scope-a"), fp_of("scope-b"));
        // (current scope, saved fingerprint, resumes?, expected notice)
        let cases: Vec<(Option<&str>, Option<&str>, bool, Option<(String, bool)>)> = vec![
            (Some("scope-a"), Some(&a), true, None),
            (Some("scope-a"), None, true, None), // legacy entry
            (
                Some("scope-b"),
                Some(&a),
                false,
                Some((format!("↻ agy account switched (#{a} → #{b}) — cleared saved agent session"), false)),
            ),
            (
                None,
                Some(&a),
                false,
                Some((format!("⚠ agy logged out (was #{a}) — cleared saved agent session"), true)),
            ),
        ];
        for (i, (scope, saved, resumes, notice)) in cases.into_iter().enumerate() {
            let dir = tempfile::tempdir().unwrap();
            let (mut agent, _) = boot_acp_with_account(dir.path(), scope, saved).await;
            assert_eq!(agent.session().last_acp_session().is_some(), resumes, "case {i}");
            let usage = if resumes { (4242, 42) } else { (0, 0) };
            assert_eq!((agent.last_input_tokens(), agent.last_cached_tokens()), usage, "case {i}");
            assert_eq!(agent.take_startup_notices(), notice.into_iter().collect::<Vec<_>>(), "case {i}");
            assert!(agent.take_startup_notices().is_empty(), "drained once");
            assert_eq!(agent.session().context_messages().len(), 1, "local history kept, case {i}");
            // Persisted: a later reload does not resurrect the dropped session either.
            let reopened = Session::open(agent.session().path()).unwrap();
            assert_eq!(reopened.last_acp_session().is_some(), resumes, "case {i}");
        }
    }

    #[tokio::test]
    async fn reconcile_acp_account_drops_the_remote_session_but_keeps_history() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (fp_of("scope-a"), fp_of("scope-b"));
        let (mut agent, scope) = boot_acp_with_account(dir.path(), Some("scope-a"), Some(&a)).await;
        assert!(agent.session().last_acp_session().is_some());
        assert_eq!(agent.reconcile_acp_account(), None, "unchanged");
        assert!(agent.session().last_acp_session().is_some());

        std::fs::write(&scope, "scope-b").unwrap();
        assert_eq!(
            agent.reconcile_acp_account(),
            Some(AccountNotice {
                text: format!("↻ agy account switched (#{a} → #{b}) — cleared old session"),
                is_error: false,
                refresh_quota: true,
            })
        );
        assert_eq!(agent.session().last_acp_session(), None);
        assert_eq!(Session::open(agent.session().path()).unwrap().last_acp_session(), None);
        assert_eq!(agent.session().context_messages().len(), 1, "local history kept");
        assert_eq!(agent.reconcile_acp_account(), None, "reported once");

        std::fs::remove_file(&scope).unwrap();
        assert_eq!(
            agent.reconcile_acp_account(),
            Some(AccountNotice {
                text: format!("⚠ agy logged out (#{b}) — stopped old agent session"),
                is_error: true,
                refresh_quota: false,
            })
        );
        std::fs::write(&scope, "scope-a").unwrap();
        assert_eq!(
            agent.reconcile_acp_account(),
            Some(AccountNotice { text: format!("✓ agy signed in (#{a})"), is_error: false, refresh_quota: true })
        );
        assert_eq!(agent.session().context_messages().len(), 1);
    }

    #[tokio::test]
    async fn should_poll_acp_account_only_while_a_watched_agy_subprocess_is_live() {
        // Non-ACP backend: never polls.
        let dir = tempfile::tempdir().unwrap();
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, &dir.path().join("store"), false).await.unwrap();
        let session = Session::create(&dir.path().join("sessions"), &workdir, "m").unwrap();
        let mut llm = Agent::new(workdir, Box::new(MockProvider { model: "m", effort: None }), session, physics);
        assert!(!llm.should_poll_acp_account());

        // ACP without an `agy` account scope: never polls, even while live.
        let dir = tempfile::tempdir().unwrap();
        let (cmd, args, _log) = crate::acp::tests::mock_resumable_agent(dir.path(), "ok");
        let resolved = acp_resolved(cmd, args, "gemini-4-carbon");
        let mut agent = boot_acp(dir.path(), "repo", &resolved, None).await;
        run_turn(&mut agent, "hello").await;
        assert!(!agent.should_poll_acp_account(), "no account scope");

        // Watched ACP: false before spawn, true while live, false after hibernation.
        let dir = tempfile::tempdir().unwrap();
        let (cmd, args, _log) = crate::acp::tests::mock_resumable_agent(dir.path(), "ok");
        let resolved = acp_resolved(cmd, args, "gemini-4-carbon");
        let mut agent = boot_acp(dir.path(), "repo", &resolved, None).await;
        let scope = dir.path().join("credential-user-scope");
        std::fs::write(&scope, "scope-a").unwrap();
        {
            let Backend::Acp(acp) = &mut agent.backend else { panic!("not ACP") };
            acp.set_account_scope_path_for_test(Some(scope));
        }
        assert!(!agent.should_poll_acp_account(), "nothing spawned yet");
        run_turn(&mut agent, "hello").await;
        assert!(agent.should_poll_acp_account(), "live agy subprocess");
        assert_eq!(agent.hibernate_idle_subprocess(), Some("acp"));
        assert!(!agent.should_poll_acp_account(), "hibernated");
    }

    #[tokio::test]
    async fn acp_turn_after_an_account_switch_hands_off_to_a_fresh_session() {
        let dir = tempfile::tempdir().unwrap();
        let (cmd, args, log) = crate::acp::tests::mock_resumable_agent(dir.path(), "ok");
        let resolved = acp_resolved(cmd, args, "gemini-4-carbon");
        let mut agent = boot_acp(dir.path(), "repo", &resolved, None).await;
        let scope = dir.path().join("credential-user-scope");
        std::fs::write(&scope, "scope-a").unwrap();
        {
            let Backend::Acp(acp) = &mut agent.backend else { panic!("not ACP") };
            acp.set_account_scope_path_for_test(Some(scope.clone()));
        }
        run_turn(&mut agent, "hello").await;
        let fp = |agent: &Agent| agent.session().last_acp_session().and_then(|s| s.account_fingerprint.clone());
        assert_eq!(fp(&agent), Some(fp_of("scope-a")), "turns record the account");
        assert!(acp_session_live(&mut agent));

        std::fs::write(&scope, "scope-b").unwrap();
        let events = run_turn(&mut agent, "after switch").await;
        assert!(
            events.iter().any(|e| matches!(e, AgentEvent::Notice(n) if n.starts_with("↻ agy account switched"))),
            "{events:?}"
        );
        assert_eq!(acp_method_count(&log, "session/new"), 2);
        assert_eq!(acp_method_count(&log, "session/resume"), 0);
        let (_, text) = last_acp_prompt(&log);
        assert!(text.contains("User: hello"), "local history handed off: {text}");
        assert!(text.ends_with("after switch"), "{text}");
        assert_eq!(fp(&agent), Some(fp_of("scope-b")));
    }

    #[tokio::test]
    async fn acp_resumed_session_evicted_at_prompt_time_is_reseeded() {
        let dir = tempfile::tempdir().unwrap();
        let (cmd, args, log) = crate::acp::tests::mock_resumable_agent(dir.path(), "ok");
        let resolved = acp_resolved(cmd, args, "gemini-4-carbon");
        let mut agent = boot_acp(dir.path(), "repo", &resolved, None).await;
        run_turn(&mut agent, "hello").await;
        let path = agent.session().path().to_path_buf();
        drop(agent);

        let mut agent = boot_acp(dir.path(), "repo", &resolved, Some(&path)).await;
        let (tx, _rx) = mpsc::unbounded_channel();
        agent.send_turn("ALWAYS404", tx).await.unwrap_err();
        assert_eq!(acp_method_count(&log, "session/resume"), 1, "a dead session is not resumed again");
        assert!(last_acp_prompt(&log).1.contains("User: hello"), "retries are seeded");
        assert_eq!(Session::open(&path).unwrap().last_acp_session(), None);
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

    #[tokio::test]
    async fn max_tool_rounds_nudges_and_surfaces_limit_notice() {
        let dir = tempfile::tempdir().unwrap();
        let (mut agent, seen) = scripted_agent(
            dir.path(),
            vec![
                vec![read_call("c1")],
                vec![read_call("c2")],
                vec![StreamEvent::TextDelta("never reached".into())],
            ],
        )
        .await;
        agent.set_max_tool_rounds(2);

        let events = run_turn(&mut agent, "go").await;
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2, "must stop after 2 tool rounds");
        // Round 2's request should carry the approaching-limit wrap-up hint.
        let round2_last = seen[1].messages.last().unwrap().text_summary();
        assert!(round2_last.contains("Approaching max_tool_rounds (2)"), "{round2_last}");
        // Exhausting the cap emits a visible TextDelta + persists an assistant notice.
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::TextDelta(t) if t.contains("Reached max_tool_rounds (2)")
        )));
        let last_msg = agent.session().context_messages().last().unwrap().text_summary();
        assert!(last_msg.contains("Reached max_tool_rounds (2)"), "{last_msg}");
    }

    #[test]
    fn text_prefix_accepts_cut_utf8_and_rejects_binary() {
        let bytes = "aé".as_bytes();
        assert_eq!(text_prefix(&bytes[..2]), Some("a"));
        assert_eq!(text_prefix(b"\x00\x01"), None);
        assert_eq!(text_prefix(&[0xff, 0x41]), None);
    }

    #[test]
    fn transient_error_classifier_retries_drops_and_stops_on_hard_errors() {
        assert_eq!(
            classify_transient_error(&anyhow::anyhow!("connection reset by peer"), false),
            Some("network error")
        );
        assert_eq!(
            classify_transient_error(&anyhow::anyhow!("HTTP 503 Service Unavailable"), false),
            Some("upstream error")
        );
        assert_eq!(
            classify_transient_error(&anyhow::anyhow!("HTTP 429 Too Many Requests"), false),
            Some("rate limited")
        );
        assert_eq!(
            classify_transient_error(
                &anyhow::anyhow!("NOT_FOUND (code 404): Requested entity was not found."),
                true
            ),
            Some("upstream error")
        );
        assert!(acp_needs_session_reset(&anyhow::anyhow!(
            "NOT_FOUND (code 404): Requested entity was not found."
        )));
        // Hard stops must never be retried.
        assert_eq!(
            classify_transient_error(&anyhow::anyhow!("HTTP 401 Unauthorized: invalid_api_key"), false),
            None
        );
        assert_eq!(
            classify_transient_error(&anyhow::anyhow!("HTTP 429 insufficient_quota"), false),
            None
        );
        assert_eq!(
            classify_transient_error(&anyhow::anyhow!("[zoe-guard] Blocked POST 403"), true),
            None
        );
    }

    struct FlakyProvider {
        attempts: std::sync::Arc<std::sync::Mutex<usize>>,
        fail_times: usize,
        err_msg: &'static str,
    }

    #[async_trait::async_trait]
    impl LlmProvider for FlakyProvider {
        fn model_name(&self) -> &str { "flaky-1" }
        async fn stream(
            &self,
            _req: CompletionRequest<'_>,
            tx: mpsc::UnboundedSender<StreamEvent>,
        ) -> Result<()> {
            let mut n = self.attempts.lock().unwrap();
            *n += 1;
            if *n <= self.fail_times {
                // Simulate a mid-stream drop after emitting partial text.
                let _ = tx.send(StreamEvent::TextDelta("partial...".into()));
                anyhow::bail!("{}", self.err_msg);
            }
            let _ = tx.send(StreamEvent::TextDelta("recovered!".into()));
            Ok(())
        }
    }

    #[tokio::test]
    async fn api_turn_auto_retries_mid_stream_disconnect_and_recovers() {
        let dir = tempfile::tempdir().unwrap();
        let work = dir.path().join("work");
        let store = dir.path().join("store");
        std::fs::create_dir_all(&work).unwrap();
        let physics = PhysicsRuntime::start(&work, &store, false).await.unwrap();
        let session = Session::create(&dir.path().join("sessions"), &work, "flaky-1").unwrap();
        let attempts = std::sync::Arc::new(std::sync::Mutex::new(0));
        let provider = FlakyProvider {
            attempts: std::sync::Arc::clone(&attempts),
            fail_times: 2,
            err_msg: "error decoding response body: connection reset",
        };
        let mut agent = Agent::new(work, Box::new(provider), session, physics);
        agent.set_retry_base_delay(std::time::Duration::from_millis(1));

        let events = run_turn(&mut agent, "hello").await;
        assert_eq!(*attempts.lock().unwrap(), 3);
        let notices: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::Notice(n) => Some(n.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(notices.len(), 2);
        assert!(notices[0].contains("retry 1/3"), "{:?}", notices);
        assert!(notices[1].contains("retry 2/3"), "{:?}", notices);
        // Only the final recovered assistant message is persisted (no broken partial duplicates).
        let last = agent.session().context_messages().last().unwrap().text_summary();
        assert_eq!(last, "recovered!");
    }

    #[tokio::test]
    async fn api_turn_does_not_retry_hard_auth_errors() {
        let dir = tempfile::tempdir().unwrap();
        let work = dir.path().join("work");
        let store = dir.path().join("store");
        std::fs::create_dir_all(&work).unwrap();
        let physics = PhysicsRuntime::start(&work, &store, false).await.unwrap();
        let session = Session::create(&dir.path().join("sessions"), &work, "flaky-1").unwrap();
        let attempts = std::sync::Arc::new(std::sync::Mutex::new(0));
        let provider = FlakyProvider {
            attempts: std::sync::Arc::clone(&attempts),
            fail_times: 5,
            err_msg: "HTTP 401 Unauthorized: invalid_api_key",
        };
        let mut agent = Agent::new(work, Box::new(provider), session, physics);
        agent.set_retry_base_delay(std::time::Duration::from_millis(1));

        let (tx, _rx) = mpsc::unbounded_channel();
        let err = agent.send_turn("hello", tx).await.unwrap_err();
        assert!(err.to_string().contains("401"));
        assert_eq!(*attempts.lock().unwrap(), 1, "must not retry 401");
    }

    /// Agent with two finished turns writing `v1` then `v2` into `f.txt`.
    async fn two_turn_agent(dir: &Path) -> Agent {
        let write = |id: &str, v: &str| StreamEvent::ToolCall {
            id: id.into(),
            name: "Bash".into(),
            input: serde_json::json!({ "command": format!("printf {v} > f.txt") }),
            extra_content: None,
        };
        let say = |t: &str| vec![usage(100, 50), StreamEvent::TextDelta(t.into())];
        let (mut agent, _) = scripted_agent(
            dir,
            vec![
                vec![usage(100, 0), write("t1", "v1")],
                say("one"),
                vec![usage(100, 0), write("t2", "v2")],
                say("two"),
            ],
        )
        .await;
        run_turn(&mut agent, "write v1").await;
        run_turn(&mut agent, "write v2").await;
        agent
    }

    #[tokio::test]
    async fn checkout_node_rewinds_and_steps_forward_across_scopes() {
        let dir = tempfile::tempdir().unwrap();
        let mut agent = two_turn_agent(dir.path()).await;
        let file = agent.workdir().join("f.txt");
        let read = || std::fs::read_to_string(&file).unwrap_or_default();
        let turns = agent.session().turn_chain_for_rewind().turns;
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].post_snapshot_step, turns[1].pre_snapshot_step);
        assert!(turns[1].post_snapshot_step > turns[1].pre_snapshot_step);
        assert!(agent.last_input_tokens() > 0);
        let t2 = turns[1].clone();
        let full = agent.session().messages().len();

        // Both: undo turn 2, then step forward into it again.
        let rep = agent
            .checkout_node(
                t2.parent_node_id,
                t2.pre_snapshot_step,
                RewindScope::Both,
                Some(t2.prompt_text.clone()),
            )
            .unwrap();
        assert_eq!(read(), "v1");
        assert_eq!((rep.head_id, rep.ahead_turns), (t2.parent_node_id, 1));
        assert_eq!(rep.restored_prompt.as_deref(), Some("write v2"));
        assert!(rep.disk.is_some());
        assert_eq!(agent.session().messages().len(), full / 2);
        assert_eq!((agent.last_input_tokens(), agent.last_cached_tokens()), (0, 0));
        let forward = |agent: &mut Agent, scope| {
            agent.checkout_node(t2.turn_end_node_id, t2.post_snapshot_step, scope, None).unwrap()
        };
        forward(&mut agent, RewindScope::Both);
        assert_eq!((read().as_str(), agent.session().messages().len()), ("v2", full));

        // Conversation only: the disk stays.
        let rep = agent
            .checkout_node(t2.parent_node_id, t2.pre_snapshot_step, RewindScope::ConversationOnly, None)
            .unwrap();
        assert!(rep.disk.is_none());
        assert_eq!((read().as_str(), agent.session().messages().len()), ("v2", full / 2));
        forward(&mut agent, RewindScope::ConversationOnly);

        // Disk only: the conversation stays.
        let rep = agent
            .checkout_node(t2.parent_node_id, t2.pre_snapshot_step, RewindScope::DiskOnly, None)
            .unwrap();
        assert_eq!((rep.head_id, rep.ahead_turns), (t2.turn_end_node_id, 0));
        assert_eq!((read().as_str(), agent.session().messages().len()), ("v1", full));

        // A failed disk restore leaves the conversation alone.
        assert!(agent.checkout_node(0, Some(9_999), RewindScope::Both, None).is_err());
        assert_eq!(agent.session().messages().len(), full);
    }

    #[tokio::test]
    async fn checkout_node_snapshots_uncaptured_edits_first() {
        let dir = tempfile::tempdir().unwrap();
        let mut agent = two_turn_agent(dir.path()).await;
        let t2 = agent.session().turn_chain_for_rewind().turns[1].clone();
        let steps = |a: &Agent| a.physics().snapshots().timeline().snapshots.len();
        let before = steps(&agent);
        let undo = |a: &mut Agent| {
            a.checkout_node(t2.parent_node_id, t2.pre_snapshot_step, RewindScope::Both, None).unwrap();
        };
        undo(&mut agent);
        assert_eq!(steps(&agent), before, "a clean workspace needs no extra snapshot");
        undo(&mut agent);
        assert_eq!(steps(&agent), before, "nor do files the rewind itself restored");

        let notes = agent.workdir().join("notes.txt");
        std::fs::write(&notes, "mine").unwrap();
        undo(&mut agent);
        assert!(!notes.exists());
        assert_eq!(steps(&agent), before + 1);
        agent.rewind(before).unwrap();
        assert_eq!(std::fs::read_to_string(&notes).unwrap(), "mine");

        let s = agent.physics().snapshots();
        let d = s.change_summary(before, t2.post_snapshot_step.unwrap()).unwrap();
        assert_eq!((d.added.len(), d.deleted), (0, vec!["notes.txt".to_string()]));
        assert!(d.modified.contains(&"f.txt".to_string()), "{:?}", d.modified);
    }

    #[tokio::test]
    async fn checkout_node_starts_a_fresh_acp_session_on_the_branch() {
        let dir = tempfile::tempdir().unwrap();
        let (mut agent, log) = mock_acp_agent(dir.path()).await;
        run_turn(&mut agent, "first").await;
        run_turn(&mut agent, "second").await;
        let turns = agent.session().turn_chain_for_rewind().turns;
        assert!(turns.iter().all(|t| t.post_snapshot_step > t.pre_snapshot_step));
        assert!(acp_session_live(&mut agent));
        let t = turns[1].clone();

        agent.checkout_node(t.parent_node_id, t.pre_snapshot_step, RewindScope::DiskOnly, None).unwrap();
        assert!(!acp_session_live(&mut agent), "disk restore invalidates the remote ACP session");
        assert_eq!(agent.session().last_acp_session(), None);
        assert_eq!((agent.last_input_tokens(), agent.last_cached_tokens()), (0, 0));

        // Unknown node must fail before touching disk.
        assert!(agent.checkout_node(9_999, t.post_snapshot_step, RewindScope::Both, None).is_err());
        assert_eq!(agent.physics().snapshots().timeline().current_step, t.pre_snapshot_step.unwrap());

        agent.checkout_node(t.parent_node_id, t.pre_snapshot_step, RewindScope::Both, None).unwrap();
        assert!(!acp_session_live(&mut agent));
        assert_eq!(agent.session().last_acp_session(), None);
        assert_eq!((agent.last_input_tokens(), agent.last_cached_tokens()), (0, 0));

        let news = acp_method_count(&log, "session/new");
        let events = run_turn(&mut agent, "third").await;
        assert_eq!(acp_method_count(&log, "session/new"), news + 1);
        let (_, prompt) = last_acp_prompt(&log);
        assert!(prompt.contains("first") && !prompt.contains("second"), "{prompt}");
        assert!(events.iter().any(|e| matches!(e, AgentEvent::PromptRecorded { branch: Some((2, 2)), .. })));
    }
}
