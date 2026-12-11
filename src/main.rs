use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use tokio::sync::mpsc;
use zoe::agent::{Agent, AgentEvent};
use zoe::config::{
    FileConfig, ModelOverrides, ProviderKind, default_config_path, load_file_config, resolve_model,
};
use zoe::physics::PhysicsRuntime;
use zoe::physics::proxy::MitmProxy;
use zoe::physics::sandbox::{SandboxConfig, build_shell_command};
use zoe::physics::snapshot::{DiffContent, SnapshotEngine};
use zoe::session::Session;

/// How long subprocesses get to exit on SIGTERM when zoe quits.
const EXIT_GRACE: std::time::Duration = std::time::Duration::from_millis(500);

#[derive(Parser)]
#[command(
    name = "zoe",
    version,
    about = "Minimal trust-first agent harness backed by 3 OS physics laws",
    // `zoe -r chat` must run `chat`, not resume a session called "chat".
    subcommand_precedence_over_arg = true
)]
struct Cli {
    /// Target workspace directory (default: current directory)
    #[arg(short = 'C', long, global = true)]
    workdir: Option<PathBuf>,

    /// Custom snapshot store directory (default: <workdir>/.zoe/store)
    #[arg(long, global = true)]
    store: Option<PathBuf>,

    #[command(flatten)]
    flags: AgentFlags,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliProvider {
    Openai,
    Anthropic,
    Gemini,
    #[value(name = "opencode-go", alias = "opencode")]
    OpencodeGo,
    Openrouter,
    Codex,
    /// Agent Client Protocol stdio agent (defaults to the `agy` preset).
    Acp,
    /// Claude Code CLI (`claude -p` stream-json) running inside zoe's sandbox.
    #[value(name = "claude-code", alias = "claude")]
    ClaudeCode,
}

impl From<CliProvider> for ProviderKind {
    fn from(v: CliProvider) -> Self {
        match v {
            CliProvider::Openai => ProviderKind::OpenAi,
            CliProvider::Anthropic => ProviderKind::Anthropic,
            CliProvider::Gemini => ProviderKind::Gemini,
            CliProvider::OpencodeGo => ProviderKind::OpenCodeGo,
            CliProvider::Openrouter => ProviderKind::OpenRouter,
            CliProvider::Codex => ProviderKind::Codex,
            CliProvider::Acp => ProviderKind::Acp,
            CliProvider::ClaudeCode => ProviderKind::ClaudeCode,
        }
    }
}

#[derive(Args, Default, Clone)]
struct AgentFlags {
    /// Model profile name from ~/.config/zoe/config.toml or raw model id
    #[arg(short = 'm', long)]
    model: Option<String>,
    /// Override provider kind (gemini | opencode-go | codex | openrouter | openai | anthropic | acp | claude-code)
    #[arg(long, value_enum)]
    provider: Option<CliProvider>,
    /// Override API base URL (e.g. https://api.deepseek.com/v1 or http://127.0.0.1:1234/v1)
    #[arg(long)]
    base_url: Option<String>,
    /// Override reasoning effort (`low`, `medium`, `high`, etc.)
    #[arg(long)]
    effort: Option<String>,
    /// Resume a previous session (session id, or `latest` when no value is given)
    #[arg(short = 'r', long, num_args = 0..=1, default_missing_value = "latest")]
    resume: Option<String>,
    /// Start a new session in the current directory even if it already has sessions
    #[arg(short = 'n', long, conflicts_with = "resume")]
    new: bool,
    /// Show thinking/reasoning tokens live in plain CLI output
    #[arg(long)]
    show_thinking: bool,
    /// Use plain line-by-line REPL instead of the full-screen TUI
    #[arg(long)]
    plain: bool,
    /// Disable OS process sandbox (for debugging / nested sandboxes)
    #[arg(long)]
    no_sandbox: bool,
    /// Internal: prompt auto-submitted as the first turn after a reload
    #[arg(long, hide = true)]
    continue_prompt: Option<String>,
    /// Internal: directory the operator originally launched zoe from (before any workspace move)
    #[arg(long, hide = true)]
    initial_workdir: Option<PathBuf>,
}

impl AgentFlags {
    fn merge_over(self, fallback: AgentFlags) -> AgentFlags {
        AgentFlags {
            model: self.model.or(fallback.model),
            provider: self.provider.or(fallback.provider),
            base_url: self.base_url.or(fallback.base_url),
            effort: self.effort.or(fallback.effort),
            resume: self.resume.or(fallback.resume),
            new: self.new || fallback.new,
            show_thinking: self.show_thinking || fallback.show_thinking,
            plain: self.plain || fallback.plain,
            no_sandbox: self.no_sandbox || fallback.no_sandbox,
            continue_prompt: self.continue_prompt.or(fallback.continue_prompt),
            initial_workdir: self.initial_workdir.or(fallback.initial_workdir),
        }
    }
}

#[derive(Subcommand)]
enum AuthAction {
    /// Store an API key privately in ~/.config/zoe/secrets/ (0600, hidden from agent sandbox)
    Set {
        /// Secret name (e.g. gemini, opencode-go, openrouter, anthropic, openai)
        name: String,
    },
    /// List stored credential names (never prints values)
    List,
    /// Remove a stored API key
    Rm {
        /// Secret name to remove
        name: String,
    },
}

#[derive(Subcommand)]
enum LoginTarget {
    /// Authenticate with your ChatGPT Codex subscription via OpenAI device-code OAuth
    Codex,
}

#[derive(Subcommand)]
enum WorkspaceSubcommand {
    /// Rename the current workspace directory (a bare name stays next to it) and reload there
    Rename {
        /// New name or path
        target: String,
    },
    /// Move the active session into another directory (created if missing) and reload there
    Switch {
        /// Target directory
        target: String,
    },
}

#[derive(Subcommand)]
enum Commands {
    /// Start an interactive agent chat session (default when no subcommand is given)
    Chat(AgentFlags),
    /// Run a single one-shot prompt and exit
    Ask {
        #[command(flatten)]
        flags: AgentFlags,
        /// Prompt text to send to the agent
        prompt: Vec<String>,
    },
    /// Manage API keys stored in zoe's sandbox-isolated secrets vault
    Auth {
        #[command(subcommand)]
        action: AuthAction,
    },
    /// Log in to subscription OAuth backends (e.g. `zoe login codex`)
    Login {
        #[command(subcommand)]
        target: LoginTarget,
    },
    /// List saved sessions in this workspace
    Sessions,
    /// Execute a shell command under the 3 physics laws and snapshot its changes
    Run {
        /// Disable OS process sandbox (for debugging / nested sandboxes)
        #[arg(long)]
        no_sandbox: bool,
        /// Shell command to execute
        cmd: String,
    },
    /// Show the per-command snapshot timeline
    Timeline,
    /// Show text or exact byte-level diff between two snapshots (default: previous -> current)
    Diff {
        /// Starting step (default: current - 1)
        #[arg(long)]
        from: Option<usize>,
        /// Ending step (default: current)
        #[arg(long)]
        to: Option<usize>,
        /// Force byte-offset hex diff even for text files
        #[arg(long)]
        bytes: bool,
    },
    /// Instantly rewind the workspace to a snapshot step via APFS CoW
    Rewind {
        /// Snapshot step number to restore
        step: usize,
    },
    /// Run an independent tool-free code review (uses zoe's local bridge when sandboxed)
    Review {
        /// Reviewer profile from ~/.config/zoe/config.toml (default: `sol` if configured, else `codex`)
        #[arg(short = 'p', long)]
        profile: Option<String>,
        /// Optional spec, invariants, or focus notes passed alongside the diff
        #[arg(short = 'c', long)]
        context: Option<String>,
    },
    /// Delegate a one-shot task to Claude Code (`claude -p`) and print its final answer
    Delegate {
        /// Profile from ~/.config/zoe/config.toml (default: `opus` claude-code profile if
        /// configured, else the first claude-code profile, else Claude Code `opus` / `medium`)
        #[arg(short = 'm', long)]
        profile: Option<String>,
        /// Override the model id (e.g. `sonnet`, `claude-opus-5-5`)
        #[arg(long)]
        model: Option<String>,
        /// Override reasoning effort (`low`, `medium`, `high`, ...)
        #[arg(long)]
        effort: Option<String>,
        /// Task prompt (read from stdin when omitted and stdin is piped)
        prompt: Vec<String>,
    },
    /// Rename the workspace or move this session elsewhere (via the attached interactive zoe)
    Workspace {
        #[command(subcommand)]
        action: WorkspaceSubcommand,
    },
    /// Schedule one delayed wake-up of this interactive zoe session (only works inside zoe)
    #[command(after_long_help = "\
DURATION:
  30s, 5m, 1h30m, 2m15s, or plain integer seconds (90). Allowed range: 15s..=24h.

BEHAVIOR & GUARDRAILS:
  The command returns at once: end your turn instead of sleeping or polling. When the timer fires
  and the TUI is idle (empty prompt bar, no modal open), PROMPT starts a new turn in this session.
  - One pending wake per session; arming another replaces it.
  - At most 3 consecutive auto-wakes without human input.
  - Cleared on /clear, and lost when zoe exits or reloads (/reload, workspace moves).
  The operator can inspect or cancel it with /wake and /wake clear.

  For external or headless scheduling (cron, alarms, CI callbacks) use `zoe hook --run` from the
  host instead.

EXAMPLES:
  zoe wake --in 5m \"Check whether CI run 1234 finished; summarize any failures\"
  zoe wake --cancel")]
    Wake {
        /// Delay before waking, e.g. `30s`, `5m`, `1h30m`, or integer seconds
        #[arg(long = "in", value_name = "DURATION", required_unless_present = "cancel")]
        delay: Option<String>,
        /// Cancel the pending wake
        #[arg(long, conflicts_with_all = ["delay", "prompt"])]
        cancel: bool,
        /// What to check on waking, max 4096 bytes (read from stdin when omitted and piped)
        prompt: Vec<String>,
    },
    /// Deliver a structured hook event to a workspace's inbox (host-only; refused inside sandbox)
    #[command(after_help = "\
DELIVERY & SAFETY:
  Events are written atomically to <workspace>/.zoe/inbox/new/ (0700/0600) and wake any live
  zoe TUI in that workspace with zero polling. The TUI dispatches a queued hook only when idle
  (not streaming, empty prompt bar, no modal/rewind open). External payload text is wrapped in
  <untrusted_hook_data> and separated from trusted instructions.

HEADLESS (--run):
  With --run and no live TUI in the workspace, this process drains the inbox itself (resuming
  the latest session) and exits when the queue is empty; one worker per workspace (flock). Open
  `zoe` there meanwhile to watch it live (Esc stops it); it hands over once the run ends.

TRUSTED TEMPLATES (<workspace>/.zoe/hooks.toml, or [hooks.templates] in ~/.config/zoe/config.toml):
  [templates]
  \"issue.needs_fix\" = \"Reproduce and fix the issue below, run tests, and report back.\"
  \"alarm.fired\"     = \"Run the scheduled check below and report any errors.\"

LOOP GUARD (~/.config/zoe/config.toml):
  [hooks]
  max_triggers_per_ref = 3   # max deliveries per (source, ref) in 24h (0 = unlimited)

EXAMPLE:
  zoe hook ~/Project/scope --source gitea --kind issue.needs_fix --ref scope#42 \\
    --title \"Click fails on shadow DOM\" \"Repro steps: ...\"")]
    Hook {
        /// Target workspace directory path (tilde `~` expanded)
        workspace: String,
        /// Trusted source app (e.g. `gitea`, `alarm`, `cron`)
        #[arg(long)]
        source: String,
        /// Typed event kind (e.g. `issue.needs_fix`, `alarm.fired`)
        #[arg(long)]
        kind: String,
        /// Optional entity/correlation ref for loop guard (e.g. `scope#42`)
        #[arg(long = "ref")]
        r#ref: Option<String>,
        /// Optional short title
        #[arg(long)]
        title: Option<String>,
        /// Payload text (reads bounded stdin if omitted and stdin is piped)
        payload: Vec<String>,
        /// Bypass the per-ref 24h loop guard
        #[arg(long)]
        force: bool,
        /// If no live TUI is listening, run queued hooks headlessly (resuming latest session)
        /// and exit when done
        #[arg(long)]
        run: bool,
    },
    /// Run live verification of all 3 physics laws on this machine
    Verify,
}

/// Apply `[snapshots].max_steps` and trim a store that outgrew it while zoe was not running.
/// Compaction is best-effort: a failure leaves the timeline intact and is retried later.
fn apply_snapshot_retention(physics: &mut PhysicsRuntime, max_steps: usize) {
    let snapshots = physics.snapshots_mut();
    snapshots.set_max_steps(max_steps);
    if max_steps > 0 {
        let _ = snapshots.compact_if_needed();
    }
}

fn resolve_paths(workdir: Option<PathBuf>, store: Option<PathBuf>) -> Result<(PathBuf, PathBuf)> {
    let wd = match workdir {
        Some(p) => p,
        None => std::env::current_dir()?,
    };
    let wd = std::fs::canonicalize(&wd)
        .with_context(|| format!("invalid workdir {}", wd.display()))?;
    let st = store.unwrap_or_else(|| wd.join(".zoe").join("store"));
    Ok((wd, st))
}

fn sessions_dir(workdir: &Path) -> PathBuf {
    workdir.join(".zoe").join("sessions")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScratchReason {
    ProtectedDir,
    HasSessions,
}

/// Why a bare interactive `zoe` launched in `cwd` should start in a scratch workspace, if it
/// should. Explicit `-r`, `-n`, or `-C` always wins.
fn should_auto_scratch(
    flags: &AgentFlags,
    explicit_workdir: bool,
    cwd: &Path,
) -> Option<ScratchReason> {
    if flags.resume.is_some() || flags.new || explicit_workdir {
        return None;
    }
    if zoe::workspace::is_protected_dir(cwd) {
        return Some(ScratchReason::ProtectedDir);
    }
    Session::list(&sessions_dir(cwd))
        .is_ok_and(|list| !list.is_empty())
        .then_some(ScratchReason::HasSessions)
}

/// Workspace for an interactive chat.
struct ChatPaths {
    workdir: PathBuf,
    store: PathBuf,
    /// Directory zoe was launched for; differs from `workdir` only in a fresh scratch workspace.
    launch_dir: PathBuf,
    startup_notice: Option<String>,
}

fn resolve_chat_paths(
    flags: &AgentFlags,
    explicit_workdir: bool,
    launch_dir: &Path,
    store: Option<PathBuf>,
    create_scratch: impl FnOnce() -> Result<PathBuf>,
) -> Result<ChatPaths> {
    let (launch_dir, _) = resolve_paths(Some(launch_dir.to_path_buf()), None)?;
    let reason = should_auto_scratch(flags, explicit_workdir, &launch_dir);
    let wd = match reason {
        Some(_) => create_scratch()
            .context("cannot create a scratch workspace (use `zoe -n` to start here instead)")?,
        None => launch_dir.clone(),
    };
    // `/cd` takes the rest of the line verbatim, so the path must not be shell-quoted.
    let startup_notice = reason.map(|r| match r {
        ScratchReason::ProtectedDir => format!(
            "scratch workspace ({}) — {} is protected; use /cd <dir> or /mv <new-dir>",
            wd.display(),
            launch_dir.display()
        ),
        ScratchReason::HasSessions => format!(
            "scratch workspace ({}) — {dir} already has sessions (use zoe -r to resume, zoe -n \
             for a new session there, or /cd {dir})",
            wd.display(),
            dir = launch_dir.display()
        ),
    });
    let (workdir, store) = resolve_paths(Some(wd), store)?;
    Ok(ChatPaths {
        workdir,
        store,
        launch_dir,
        startup_notice,
    })
}

/// Build the agent from config + flags. Returns the loaded config and active profile selector
/// (for TUI header badge and `/effort` re-resolution).
async fn init_agent(
    workdir: &Path,
    store: &Path,
    flags: &AgentFlags,
    ephemeral_if_new: bool,
) -> Result<(Agent, FileConfig, Option<String>)> {
    let file_cfg = load_file_config(None)?;
    let sdir = sessions_dir(workdir);
    let resumed_session = match flags.resume.as_deref() {
        Some("latest") => Session::open_latest(&sdir)?,
        Some(id) => {
            let p = sdir.join(format!("{id}.jsonl"));
            Some(Session::open(&p).with_context(|| format!("resume session {id}"))?)
        }
        None => None,
    };

    let cli_profile = flags.model.clone().or_else(|| {
        flags.provider.and_then(|p| match ProviderKind::from(p) {
            ProviderKind::Gemini => Some("gemini".to_string()),
            ProviderKind::Codex => Some("codex".to_string()),
            ProviderKind::OpenCodeGo => Some("opencode".to_string()),
            ProviderKind::OpenRouter => Some("openrouter".to_string()),
            ProviderKind::Acp => Some("agy".to_string()),
            ProviderKind::ClaudeCode => Some("claude-code".to_string()),
            _ => None,
        })
    });
    let has_cli_model =
        flags.model.is_some() || flags.provider.is_some() || flags.base_url.is_some();

    let overrides = ModelOverrides {
        model: flags.model.clone(),
        provider: flags.provider.map(Into::into),
        base_url: flags.base_url.clone(),
        api_key: None,
        reasoning_effort: flags.effort.clone(),
    };

    let (resolved, active_profile) = if !has_cli_model
        && let Some(saved) = resumed_session.as_ref().and_then(|s| s.last_model())
    {
        let saved_target = saved
            .profile
            .clone()
            .unwrap_or_else(|| saved.model.clone());
        let effort = flags
            .effort
            .clone()
            .or_else(|| saved.reasoning_effort.clone());
        match zoe::config::resolve_model_target(&file_cfg, Some(&saved_target), effort) {
            Ok(r) => {
                let prof = saved
                    .profile
                    .clone()
                    .unwrap_or_else(|| format!("{}/{}", r.name, r.model));
                (r, Some(prof))
            }
            // Fall back to default config if the previously used profile/key was removed.
            Err(_) => {
                let r = resolve_model(&file_cfg, &overrides)?;
                let prof = Some(r.name.clone());
                (r, prof)
            }
        }
    } else if flags.model.as_deref().is_some_and(|m| m.contains('/'))
        && flags.provider.is_none()
        && flags.base_url.is_none()
    {
        let r = zoe::config::resolve_model_target(
            &file_cfg,
            flags.model.as_deref(),
            flags.effort.clone(),
        )?;
        (r, cli_profile)
    } else {
        let r = resolve_model(&file_cfg, &overrides)?;
        let prof = cli_profile.or_else(|| Some(r.name.clone()));
        (r, prof)
    };

    let session = match resumed_session {
        Some(mut s) => {
            if has_cli_model || flags.effort.is_some() {
                let _ = s.record_model_change(
                    active_profile.clone(),
                    resolved.model.clone(),
                    resolved.reasoning_effort.clone(),
                );
            }
            s
        }
        None if ephemeral_if_new => Session::create_ephemeral(&resolved.model),
        None => Session::create_with_model(
            &sdir,
            workdir,
            active_profile.clone(),
            &resolved.model,
            resolved.reasoning_effort.clone(),
        )?,
    };

    let mut physics = PhysicsRuntime::start_with_guard(
        workdir,
        store,
        !flags.no_sandbox,
        &file_cfg.guard.allow_hosts,
        &file_cfg.guard.allow_tcp,
        default_config_path(),
    )
    .await?;
    apply_snapshot_retention(&mut physics, file_cfg.snapshots.max_steps);
    physics.set_extra_protected_write_paths(&file_cfg.sandbox.protected_write_paths);

    let mut agent = Agent::new_from_resolved(workdir.to_path_buf(), &resolved, session, physics)?;
    agent.set_context_limits(
        file_cfg.context.compact_at_tokens,
        file_cfg.context.compact_buffer_tokens,
    );
    agent.set_max_tool_rounds(file_cfg.max_tool_rounds);
    Ok((agent, file_cfg, active_profile))
}

async fn run_turn_cli(agent: &mut Agent, prompt: &str, show_thinking: bool) -> Result<()> {
    let (tx, mut rx) = mpsc::unbounded_channel::<AgentEvent>();
    let printer = tokio::spawn(async move {
        let mut in_thinking = false;
        let mut in_text = false;
        let mut thinking_chars = 0usize;

        while let Some(ev) = rx.recv().await {
            match ev {
                AgentEvent::ThinkingDelta(d) => {
                    thinking_chars += d.chars().count();
                    if show_thinking {
                        if !in_thinking {
                            eprint!("\x1b[2m[thinking] ");
                            in_thinking = true;
                        }
                        eprint!("{d}");
                        let _ = io::stderr().flush();
                    }
                }
                AgentEvent::TextDelta(d) => {
                    if in_thinking {
                        eprintln!("\x1b[0m");
                        in_thinking = false;
                    } else if thinking_chars > 0 && !in_text && !show_thinking {
                        eprintln!("\x1b[2m[thought: {thinking_chars} chars — pass --show-thinking to expand]\x1b[0m");
                        thinking_chars = 0;
                    }
                    in_text = true;
                    print!("{d}");
                    let _ = io::stdout().flush();
                }
                AgentEvent::ToolStart { name, summary, .. } => {
                    if in_thinking {
                        eprintln!("\x1b[0m");
                        in_thinking = false;
                    }
                    if in_text {
                        println!();
                        in_text = false;
                    }
                    eprintln!("\x1b[36m▸ {name}\x1b[0m {summary}");
                }
                AgentEvent::ToolDone {
                    name,
                    is_error,
                    snapshot_step,
                    diff_summary,
                    ..
                } => {
                    let status = if is_error { "\x1b[31merr\x1b[0m" } else { "\x1b[32mok\x1b[0m" };
                    let snap_note = match (snapshot_step, diff_summary) {
                        (Some(step), Some(d)) => format!(" \x1b[2m[snap #{step}: {d}]\x1b[0m"),
                        (Some(step), None) => format!(" \x1b[2m[snap #{step}]\x1b[0m"),
                        _ => String::new(),
                    };
                    eprintln!("  \x1b[2m└ {name}: {status}{snap_note}\x1b[0m");
                }
                AgentEvent::Usage(u) => {
                    if in_text {
                        println!();
                        in_text = false;
                    }
                    let cache = if u.cached_tokens > 0 {
                        format!(", cached={}", u.cached_tokens)
                    } else {
                        String::new()
                    };
                    eprintln!(
                        "\x1b[2m[tokens: in={}, out={}{cache}]\x1b[0m",
                        u.input_tokens, u.output_tokens
                    );
                }
                AgentEvent::ContextUsage { .. }
                | AgentEvent::PromptRecorded { .. }
                | AgentEvent::AvailableEfforts(_) => {}
                AgentEvent::QuotaInfo(q) => {
                    eprintln!("\x1b[2m[{q}]\x1b[0m");
                }
                AgentEvent::Compacted { summary, auto } => {
                    if in_text {
                        println!();
                        in_text = false;
                    }
                    let how = if auto { "auto-compacted" } else { "compacted" };
                    eprintln!(
                        "\x1b[35m─── {how} context ({} chars) ───\x1b[0m",
                        summary.chars().count()
                    );
                }
                AgentEvent::Notice(msg) => {
                    if in_thinking {
                        eprintln!("\x1b[0m");
                        in_thinking = false;
                    }
                    if in_text {
                        println!();
                        in_text = false;
                    }
                    eprintln!("\x1b[33m{msg}\x1b[0m");
                }
                AgentEvent::TurnFinished => {
                    if in_thinking {
                        eprintln!("\x1b[0m");
                    }
                    if in_text {
                        println!();
                    }
                }
            }
        }
    });

    let res = agent.send_turn(prompt, tx).await;
    let _ = printer.await;
    res
}

fn print_timeline(eng: &SnapshotEngine) {
    let tl = eng.timeline();
    for s in &tl.snapshots {
        let marker = if s.step == tl.current_step { "*" } else { " " };
        println!(
            "{marker} #{:<3} (+{} ~{} -{}, {}ms)  {}",
            s.step,
            s.diff.added.len(),
            s.diff.modified.len(),
            s.diff.deleted.len(),
            s.duration_ms,
            s.label
        );
    }
}

fn print_diff(eng: &SnapshotEngine, from: Option<usize>, to: Option<usize>, bytes: bool) -> Result<()> {
    let cur = eng.timeline().current_step;
    let to_step = to.unwrap_or(cur);
    let from_step = from.unwrap_or_else(|| to_step.saturating_sub(1));
    let diffs = eng.diff(from_step, to_step, bytes)?;
    if diffs.is_empty() {
        println!("(no changes between step #{from_step} and #{to_step})");
        return Ok(());
    }
    for d in diffs {
        println!("=== [{}] {} ===", d.status, d.path);
        match d.content {
            DiffContent::Text(t) => print!("{t}"),
            DiffContent::MetadataOnly(m) => println!("  {m}"),
            DiffContent::Bytes {
                old_len,
                new_len,
                total_differing_bytes,
                hunks,
            } => {
                println!(
                    "  binary/byte diff: {old_len}B -> {new_len}B ({total_differing_bytes} bytes differ, showing {} hunks)",
                    hunks.len()
                );
                for h in hunks {
                    println!(
                        "  @0x{:08x}: old={:02x?}  new={:02x?}",
                        h.offset, h.old_bytes, h.new_bytes
                    );
                }
            }
        }
    }
    Ok(())
}

async fn run_chat_plain(
    workdir: &Path,
    store: &Path,
    flags: AgentFlags,
    binary_watch: Option<zoe::tui::BinaryWatch>,
    startup_notice: Option<String>,
) -> Result<zoe::tui::TuiExit> {
    let (mut agent, _, _) = init_agent(workdir, store, &flags, false).await?;
    eprintln!(
        "\x1b[1mzoe\x1b[0m  model={}  session={}  proxy=127.0.0.1:{}",
        agent.model_name(),
        agent.session().id(),
        agent.physics().proxy_port()
    );
    eprintln!("\x1b[2mcommands: /timeline  /diff [--bytes]  /rewind <step>  /reload  /quit\x1b[0m");
    if let Some(notice) = startup_notice {
        eprintln!("[zoe] {notice}");
    }

    if let Some(p) = flags.continue_prompt.as_deref().filter(|p| !p.trim().is_empty()) {
        eprintln!("\n\x1b[1;32m>\x1b[0m {p}");
        if let Err(e) = run_turn_cli(&mut agent, p, flags.show_thinking).await {
            eprintln!("\x1b[31m[error]\x1b[0m {e:#}");
        }
    }

    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();

    loop {
        eprint!("\n\x1b[1;32m>\x1b[0m ");
        let _ = io::stderr().flush();
        let Some(Ok(line)) = lines.next() else {
            break;
        };
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/quit" || input == "/exit" {
            break;
        }
        if input == "/reload" || input == "/restart" {
            let Some(watch) = binary_watch.as_ref() else {
                eprintln!("[zoe] reload error: cannot determine executable path");
                continue;
            };
            match watch.preflight().await {
                Ok(()) => {
                    let sid = agent.session().id().to_string();
                    let workdir = agent.workdir().to_path_buf();
                    drop(agent);
                    return Ok(zoe::tui::TuiExit::Reload {
                        workdir,
                        session_id: sid,
                        continue_prompt: None,
                    });
                }
                Err(e) => {
                    eprintln!("[zoe] reload error: {e:#}");
                    continue;
                }
            }
        }
        if input == "/timeline" {
            print_timeline(agent.physics().snapshots());
            continue;
        }
        if input.starts_with("/diff") {
            let parts: Vec<&str> = input.split_whitespace().collect();
            let bytes = parts.iter().any(|p| *p == "--bytes");
            let nums: Vec<usize> = parts.iter().filter_map(|p| p.parse().ok()).collect();
            let (from, to) = match nums.as_slice() {
                [a, b] => (Some(*a), Some(*b)),
                [a] => (Some(a.saturating_sub(1)), Some(*a)),
                _ => (None, None),
            };
            if let Err(e) = print_diff(agent.physics().snapshots(), from, to, bytes) {
                eprintln!("[zoe] diff error: {e}");
            }
            continue;
        }
        if let Some(rest) = input.strip_prefix("/rewind") {
            match rest.trim().parse::<usize>() {
                Ok(step) => match agent.rewind(step) {
                    Ok(rep) => eprintln!(
                        "[zoe] rewound disk to step #{} (restored={}, removed={}, {}ms)",
                        rep.target_step, rep.restored, rep.removed, rep.duration_ms
                    ),
                    Err(e) => eprintln!("[zoe] rewind error: {e}"),
                },
                Err(_) => eprintln!("usage: /rewind <step>"),
            }
            continue;
        }

        if let Err(e) = run_turn_cli(&mut agent, input, flags.show_thinking).await {
            eprintln!("\x1b[31m[error]\x1b[0m {e:#}");
        }
    }
    // Before `agent` drops: killing its subprocess would reparent (and so hide) the rest.
    zoe::procs::terminate_all_descendants(EXIT_GRACE);
    Ok(zoe::tui::TuiExit::Quit)
}

fn build_reload_args(
    workdir: &Path,
    explicit_store: Option<&Path>,
    flags: &AgentFlags,
    session_id: &str,
    continue_prompt: Option<&str>,
    initial_workdir: Option<&Path>,
) -> Vec<std::ffi::OsString> {
    let mut args: Vec<std::ffi::OsString> = vec![
        "-C".into(),
        workdir.as_os_str().to_os_string(),
        "--resume".into(),
        session_id.into(),
    ];
    if let Some(st) = explicit_store {
        args.push("--store".into());
        args.push(st.as_os_str().to_os_string());
    }
    if flags.no_sandbox {
        args.push("--no-sandbox".into());
    }
    if flags.plain {
        args.push("--plain".into());
    }
    if flags.show_thinking {
        args.push("--show-thinking".into());
    }
    if let Some(p) = continue_prompt {
        // One `--flag=value` argument: a typed prompt may start with `-`.
        args.push(format!("--continue-prompt={p}").into());
    }
    if let Some(orig) = initial_workdir {
        args.push("--initial-workdir".into());
        args.push(orig.as_os_str().to_os_string());
    }
    args
}

fn exec_reload(
    binary_watch: Option<&zoe::tui::BinaryWatch>,
    old_workdir: &Path,
    workdir: &Path,
    explicit_store: Option<&Path>,
    flags: &AgentFlags,
    session_id: &str,
    continue_prompt: Option<&str>,
    initial_workdir: Option<&Path>,
) -> Result<()> {
    let watch = binary_watch.context("cannot determine executable path for reload")?;
    // If zoe's own executable lived inside a renamed workspace, rebase its path into the new dir.
    let exe_path = if workdir != old_workdir
        && let Ok(rel) = watch.path().strip_prefix(old_workdir)
        && !watch.path().exists()
    {
        workdir.join(rel)
    } else {
        watch.path().to_path_buf()
    };
    let args = build_reload_args(
        workdir,
        explicit_store,
        flags,
        session_id,
        continue_prompt,
        initial_workdir,
    );
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // The old cwd may have been renamed away; children should start in the live workspace.
        std::env::set_current_dir(workdir)
            .with_context(|| format!("cd into {}", workdir.display()))?;
        // `exec()` keeps our PID and children: reap the already-exited ones now (no handle in
        // this image will wait on them again), and tell the new image which still-running ones
        // it inherits so `/ps` scans can reap them once they exit instead of leaking zombies.
        zoe::procs::reap_zombies();
        // Same PID after `exec()`: let the new image start its own lease from scratch.
        zoe::procs::release_lease();
        let mut cmd = std::process::Command::new(&exe_path);
        cmd.args(&args);
        match zoe::procs::inherited_children_env_value() {
            Some(v) => cmd.env(zoe::procs::INHERITED_CHILDREN_ENV, v),
            None => cmd.env_remove(zoe::procs::INHERITED_CHILDREN_ENV),
        };
        let err = cmd.exec();
        bail!(
            "failed to exec {}: {err}\nResume manually with:\n  cd {} && zoe --resume {session_id}",
            exe_path.display(),
            zoe::workspace::shell_quote(workdir),
        );
    }
    #[cfg(not(unix))]
    {
        let _ = (exe_path, args);
        bail!("/reload is only supported on Unix (macOS/Linux)");
    }
}

/// Reap what dead sessions left behind, start this session's orphan lease, and make fatal
/// signals clean up too.
fn start_process_hygiene(exit_on_interrupt: bool) {
    let procs_cfg = zoe::config::load_file_config(None)
        .map(|c| c.procs)
        .unwrap_or_default();
    if procs_cfg.reap_orphans_on_start {
        let reaped = zoe::procs::reap_dead_leases();
        if !reaped.is_empty() {
            eprintln!(
                "[zoe] reaped {} orphan process group(s) from dead session(s)",
                reaped.len()
            );
        }
    }
    zoe::procs::init_lease();
    clean_up_on_fatal_signals(exit_on_interrupt);
}

/// Stop every remaining subprocess and drop the lease: nothing may outlive this session.
fn stop_process_hygiene() {
    zoe::procs::terminate_all_descendants(EXIT_GRACE);
    zoe::procs::terminate_leased_groups();
    zoe::procs::release_lease();
}

/// [`start_process_hygiene`] now and [`stop_process_hygiene`] on drop, so that no early return
/// bypasses cleanup.
struct HygieneGuard {
    armed: bool,
}

impl HygieneGuard {
    fn start() -> Self {
        start_process_hygiene(true);
        Self { armed: true }
    }

    /// Like [`Self::start`], but SIGINT/SIGTERM are left to the caller (a headless run turns
    /// them into a graceful cancel).
    fn start_headless() -> Self {
        start_process_hygiene(false);
        Self { armed: true }
    }

    /// Leave subprocesses running, for a reload that hands them to the new image.
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for HygieneGuard {
    fn drop(&mut self) {
        if self.armed {
            stop_process_hygiene();
        }
    }
}

/// Children run in their own process groups, so the terminal no longer delivers Ctrl+C or a
/// hangup to them: pass it on before dying of it.
fn clean_up_on_fatal_signals(exit_on_interrupt: bool) {
    #[cfg(unix)]
    for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        if !exit_on_interrupt && sig != libc::SIGHUP {
            continue;
        }
        // SAFETY: a null `act` only queries the disposition into the zeroed `old`.
        let ignored = unsafe {
            let mut old: libc::sigaction = std::mem::zeroed();
            libc::sigaction(sig, std::ptr::null(), &mut old) == 0
                && old.sa_sigaction == libc::SIG_IGN
        };
        // Keep honoring `nohup zoe ...`.
        if ignored {
            continue;
        }
        let kind = tokio::signal::unix::SignalKind::from_raw(sig);
        if let Ok(mut stream) = tokio::signal::unix::signal(kind) {
            tokio::spawn(async move {
                if stream.recv().await.is_some() {
                    stop_process_hygiene();
                    std::process::exit(128 + sig);
                }
            });
        }
    }
}

// zoe is I/O-bound: two workers are plenty, and capping them keeps hundreds of concurrent
// idle sessions from each parking one OS thread per CPU core.
#[tokio::main(worker_threads = 2)]
async fn main() -> Result<()> {
    // Capture the executable path & on-disk fingerprint before any rebuild can replace it.
    let binary_watch = zoe::tui::BinaryWatch::capture_current();
    let cli = Cli::parse();
    let top_flags = cli.flags;
    let command = cli.command.unwrap_or_else(|| Commands::Chat(top_flags.clone()));

    match command {
        Commands::Chat(sub_flags) => {
            let mut flags = sub_flags.merge_over(top_flags);
            let explicit_store = cli.store.clone();
            // clap only sees conflicts within one level (not `zoe -r chat -n`).
            if flags.new && flags.resume.is_some() {
                bail!("--new cannot be used with --resume");
            }
            let launch = match cli.workdir.clone() {
                Some(dir) => dir,
                None => std::env::current_dir()?,
            };
            // A running headless hook means "watch it, then continue its session": never start
            // a scratch workspace instead.
            if !flags.plain
                && !flags.new
                && flags.resume.is_none()
                && std::fs::canonicalize(&launch)
                    .is_ok_and(|d| zoe::inbox::probe_headless(&d).is_some())
            {
                flags.resume = Some("latest".into());
            }
            let ChatPaths {
                workdir: wd,
                store: st,
                launch_dir,
                startup_notice,
            } = resolve_chat_paths(
                &flags,
                cli.workdir.is_some(),
                &launch,
                cli.store,
                zoe::workspace::create_scratch_workspace,
            )?;
            // A headless `zoe hook --run` owns this workspace's session: watch it read-only
            // first, then continue interactively in the session it just updated.
            let mut handover = zoe::tui::TuiHandover::default();
            if !flags.plain
                && !flags.new
                && let Some(meta) = zoe::inbox::probe_headless(&wd)
            {
                match zoe::tui::run_observe_tui(&wd, meta).await? {
                    zoe::tui::ObserveExit::Quit => return Ok(()),
                    zoe::tui::ObserveExit::Handover {
                        queued_prompts,
                        draft_input,
                    } => {
                        if flags.resume.is_none()
                            && matches!(Session::open_latest(&sessions_dir(&wd)), Ok(Some(_)))
                        {
                            flags.resume = Some("latest".into());
                        }
                        handover = zoe::tui::TuiHandover {
                            queued_prompts,
                            draft_input,
                        };
                    }
                }
            }
            let hygiene = HygieneGuard::start();
            let exit = if flags.plain {
                run_chat_plain(&wd, &st, flags.clone(), binary_watch.clone(), startup_notice)
                    .await?
            } else {
                let sandbox_active =
                    !flags.no_sandbox && (cfg!(target_os = "macos") || cfg!(target_os = "linux"));
                let (agent, file_cfg, profile) = init_agent(&wd, &st, &flags, false).await?;
                zoe::tui::run_tui(
                    agent,
                    profile,
                    wd.display().to_string(),
                    sandbox_active,
                    file_cfg.cache.keepwarm_secs,
                    file_cfg.brief.clone(),
                    binary_watch.clone(),
                    flags.continue_prompt.clone(),
                    startup_notice,
                    handover,
                )
                .await?
            };
            match exit {
                zoe::tui::TuiExit::Reload {
                    workdir: new_wd,
                    session_id,
                    continue_prompt,
                } => {
                    let orig_wd = flags.initial_workdir.clone().or_else(|| {
                        if new_wd != wd {
                            // Where the operator's shell is, so `/cd` from scratch back to it
                            // prints no `cd` hint on quit.
                            Some(launch_dir.clone())
                        } else {
                            None
                        }
                    });
                    // A custom store outside the old workspace stays as-is; one inside a moved
                    // workspace uses the new workspace's default store (or its rebased path if it
                    // moved along with a rename).
                    let rebased_store = explicit_store.as_deref().and_then(|s| {
                        if new_wd == wd {
                            Some(s.to_path_buf())
                        } else if let Ok(rel) = s.strip_prefix(&wd) {
                            let moved = new_wd.join(rel);
                            moved.exists().then_some(moved)
                        } else {
                            None
                        }
                    });
                    hygiene.disarm();
                    // Returns only on failure, when there is no new image to inherit anything.
                    exec_reload(
                        binary_watch.as_ref(),
                        &wd,
                        &new_wd,
                        rebased_store.as_deref(),
                        &flags,
                        &session_id,
                        continue_prompt.as_deref(),
                        orig_wd.as_deref(),
                    )
                    .inspect_err(|_| stop_process_hygiene())?;
                }
                zoe::tui::TuiExit::Quit => {
                    drop(hygiene);
                    if let Some(orig) = flags.initial_workdir.as_ref()
                        && *orig != wd
                    {
                        eprintln!(
                            "[zoe] workspace moved during session — run: cd {}",
                            zoe::workspace::shell_quote(&wd)
                        );
                    }
                }
            }
        }
        Commands::Ask { flags, prompt } => {
            let flags = flags.merge_over(top_flags);
            let prompt_text = prompt.join(" ");
            if prompt_text.trim().is_empty() {
                bail!("prompt cannot be empty");
            }
            let (wd, st) = resolve_paths(cli.workdir, cli.store)?;
            let hygiene = HygieneGuard::start();
            let (mut agent, _, _) = init_agent(&wd, &st, &flags, true).await?;
            let res = run_turn_cli(&mut agent, &prompt_text, flags.show_thinking).await;
            // Before `agent` drops: killing its subprocess would reparent (and so hide) the rest.
            drop(hygiene);
            res?;
        }
        Commands::Auth { action } => match action {
            AuthAction::Set { name } => {
                zoe::secrets::validate_secret_name(&name)?;
                let value = read_secret_no_echo(&format!("Enter API key for `{name}`: "))?;
                let path = zoe::secrets::set_secret(&name, &value)?;
                println!("Saved `{name}` privately to {} (0600, blocked from agent sandbox).", path.display());
            }
            AuthAction::List => {
                let list = zoe::secrets::list_secrets()?;
                if list.is_empty() {
                    println!("(no secrets stored in ~/.config/zoe/secrets/)");
                } else {
                    for name in list {
                        println!("  {name}");
                    }
                }
            }
            AuthAction::Rm { name } => {
                if zoe::secrets::delete_secret(&name)? {
                    println!("Removed secret `{name}`.");
                } else {
                    println!("Secret `{name}` was not stored.");
                }
            }
        },
        Commands::Login { target } => match target {
            LoginTarget::Codex => {
                let mut auth = zoe::provider::codex_auth::CodexAuth::load_default(
                    reqwest::Client::new(),
                )?;
                auth.login_interactive().await?;
                println!(
                    "Codex login saved privately to {} (0600, blocked from agent sandbox).",
                    auth.auth_path().display()
                );
            }
        },
        Commands::Sessions => {
            let (wd, _) = resolve_paths(cli.workdir, cli.store)?;
            let list = Session::list(&sessions_dir(&wd))?;
            if list.is_empty() {
                println!("(no sessions in {})", wd.display());
            } else {
                for s in list {
                    println!(
                        "{}  [{}, {} msgs]  {}",
                        s.id, s.model, s.message_count, s.first_prompt
                    );
                }
            }
        }
        Commands::Run { no_sandbox, cmd } => {
            let (wd, st) = resolve_paths(cli.workdir, cli.store)?;
            let file_cfg = load_file_config(None).unwrap_or_default();
            let guard_cfg = &file_cfg.guard;
            let mut rt = PhysicsRuntime::start_with_guard(
                &wd,
                &st,
                !no_sandbox,
                &guard_cfg.allow_hosts,
                &guard_cfg.allow_tcp,
                default_config_path(),
            )
            .await?;
            apply_snapshot_retention(&mut rt, file_cfg.snapshots.max_steps);
            rt.set_extra_protected_write_paths(&file_cfg.sandbox.protected_write_paths);
            clean_up_on_fatal_signals(true);
            let out = rt.run_command(&cmd).await?;
            if !out.stdout.is_empty() {
                print!("{}", out.stdout);
            }
            if !out.stderr.is_empty() {
                eprint!("{}", out.stderr);
            }
            eprintln!(
                "[zoe] step={} exit={} sandbox={:?} +{} ~{} -{} ({}ms)",
                out.step,
                out.exit_code,
                out.backend,
                out.added.len(),
                out.modified.len(),
                out.deleted.len(),
                out.snapshot_ms
            );
            std::process::exit(out.exit_code);
        }
        Commands::Timeline => {
            let (wd, st) = resolve_paths(cli.workdir, cli.store)?;
            let eng = SnapshotEngine::open_or_init(&wd, &st)?;
            print_timeline(&eng);
        }
        Commands::Diff { from, to, bytes } => {
            let (wd, st) = resolve_paths(cli.workdir, cli.store)?;
            let eng = SnapshotEngine::open_or_init(&wd, &st)?;
            print_diff(&eng, from, to, bytes)?;
        }
        Commands::Rewind { step } => {
            let (wd, st) = resolve_paths(cli.workdir, cli.store)?;
            let mut eng = SnapshotEngine::open_or_init(&wd, &st)?;
            let rep = eng.rewind(step)?;
            println!(
                "[zoe] rewound to step #{} (restored={}, removed={}, {}ms)",
                rep.target_step, rep.restored, rep.removed, rep.duration_ms
            );
        }
        Commands::Review { profile, context } => {
            let wd = match cli.workdir {
                Some(p) => std::fs::canonicalize(&p)
                    .with_context(|| format!("invalid workdir {}", p.display()))?,
                None => std::env::current_dir()?,
            };
            run_review_cli(&wd, profile.as_deref(), context.as_deref()).await?;
        }
        Commands::Delegate {
            profile,
            model,
            effort,
            prompt,
        } => {
            let wd = match cli.workdir {
                Some(p) => std::fs::canonicalize(&p)
                    .with_context(|| format!("invalid workdir {}", p.display()))?,
                None => std::env::current_dir()?,
            };
            run_delegate_cli(&wd, profile.as_deref(), model, effort, prompt).await?;
        }
        Commands::Workspace { action } => {
            run_workspace_cli(action).await?;
        }
        Commands::Wake { delay, cancel: _, prompt } => {
            run_wake_cli(delay.as_deref(), prompt).await?;
        }
        Commands::Hook {
            workspace,
            source,
            kind,
            r#ref,
            title,
            payload,
            force,
            run,
        } => {
            run_hook_cli(HookArgs {
                workspace,
                source,
                kind,
                r#ref,
                title,
                payload,
                force,
                run,
            })
            .await?;
        }
        Commands::Verify => {
            run_live_verify().await?;
        }
    }

    Ok(())
}

/// `(port, token)` of the enclosing zoe's authenticated local bridge, if running inside one.
fn bridge_env() -> Option<(u16, String)> {
    let port: u16 = std::env::var("ZOE_PROXY_PORT").ok()?.trim().parse().ok()?;
    if port == 0 {
        return None;
    }
    let token = std::env::var("ZOE_BRIDGE_TOKEN").ok().filter(|v| !v.is_empty())?;
    Some((port, token))
}

/// POST `body` as JSON to a `/__zoe/*` bridge path; returns whether it succeeded and the body.
async fn post_bridge(
    (port, token): (u16, String),
    path: &str,
    body: &impl serde::Serialize,
) -> Result<(bool, String)> {
    let url = format!("http://127.0.0.1:{port}{path}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(std::time::Duration::from_secs(30))
        .build()?;
    let resp = client
        .post(&url)
        .header(zoe::physics::proxy::BRIDGE_TOKEN_HEADER, token)
        .json(body)
        .send()
        .await
        .with_context(|| format!("POST {url}"))?;
    let ok = resp.status().is_success();
    Ok((ok, resp.text().await.unwrap_or_default()))
}

/// Parse a wake delay into seconds: integer seconds (`90`) or `h`/`m`/`s` parts, largest unit
/// first (`1h30m`, `2m15s`). Zero, overflow, and anything else are errors.
fn parse_wake_duration(s: &str) -> Result<u64> {
    let s = s.trim();
    let invalid = || {
        anyhow::anyhow!("invalid duration `{s}` (use e.g. 30s, 5m, 1h30m, or integer seconds)")
    };
    let number = |digits: &str| {
        // `u64::from_str` would also accept a leading `+`.
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(invalid());
        }
        digits.parse::<u64>().map_err(|_| anyhow::anyhow!("duration `{s}` is too large"))
    };
    let mut total = 0u64;
    let mut rest = s;
    for (unit, secs) in [('h', 3600), ('m', 60), ('s', 1)] {
        if let Some((digits, tail)) = rest.split_once(unit) {
            total = number(digits)?
                .checked_mul(secs)
                .and_then(|v| total.checked_add(v))
                .with_context(|| format!("duration `{s}` is too large"))?;
            rest = tail;
        }
    }
    if rest.len() == s.len() {
        total = number(s)?;
    } else if !rest.is_empty() {
        return Err(invalid());
    }
    if total == 0 {
        bail!("duration must be greater than zero");
    }
    Ok(total)
}

/// `zoe wake`: arm (`delay` set) or cancel the enclosing interactive session's delayed wake-up
/// through the authenticated local bridge. The session itself enforces every limit.
async fn run_wake_cli(delay: Option<&str>, prompt: Vec<String>) -> Result<()> {
    use std::io::{IsTerminal, Read};
    use zoe::physics::proxy::{
        WAKE_BRIDGE_PATH, WakeBridgeError, WakeBridgeRequest, WakeBridgeResponse,
    };
    use zoe::tui::state::MAX_WAKE_PROMPT_BYTES;

    let Some(env) = bridge_env() else {
        bail!(
            "zoe wake only works inside an active interactive zoe session (ZOE_PROXY_PORT / \
             ZOE_BRIDGE_TOKEN unset); use `zoe hook --run` for external or headless scheduling"
        );
    };
    let req = match delay {
        None => WakeBridgeRequest::Cancel,
        Some(delay) => {
            let delay_secs = parse_wake_duration(delay)?;
            let mut prompt = prompt.join(" ");
            if prompt.trim().is_empty() && !io::stdin().is_terminal() {
                let mut buf = Vec::new();
                io::stdin().take(MAX_WAKE_PROMPT_BYTES as u64 + 1).read_to_end(&mut buf)?;
                if buf.len() > MAX_WAKE_PROMPT_BYTES {
                    bail!("refused: stdin prompt exceeds {MAX_WAKE_PROMPT_BYTES} bytes");
                }
                prompt = String::from_utf8(buf).context("stdin prompt is not valid UTF-8")?;
            }
            if prompt.trim().is_empty() {
                bail!("missing prompt: say what to check on waking");
            }
            WakeBridgeRequest::Set { delay_secs, prompt }
        }
    };
    let (ok, text) = post_bridge(env, WAKE_BRIDGE_PATH, &req).await?;
    if !ok {
        let error = serde_json::from_str::<WakeBridgeError>(&text).map(|e| e.error).unwrap_or(text);
        bail!("[zoe-wake] {}", error.trim_end());
    }
    let resp: WakeBridgeResponse =
        serde_json::from_str(&text).context("unexpected reply from the zoe wake bridge")?;
    println!(
        "[zoe-wake] {} ({}/{} consecutive auto-wakes used)",
        resp.message, resp.consecutive_auto_wakes, resp.max_auto_wakes
    );
    Ok(())
}

/// `zoe workspace rename|switch`: ask the attached interactive zoe (via the authenticated local
/// bridge) to move the workspace; it reloads itself in the new directory once this turn ends.
async fn run_workspace_cli(action: WorkspaceSubcommand) -> Result<()> {
    use zoe::physics::proxy::{WORKSPACE_BRIDGE_PATH, WorkspaceBridgeRequest};
    use zoe::workspace::WorkspaceAction;

    let (action, target) = match action {
        WorkspaceSubcommand::Rename { target } => (WorkspaceAction::Rename, target),
        WorkspaceSubcommand::Switch { target } => (WorkspaceAction::Switch, target),
    };
    let Some(env) = bridge_env() else {
        let verb = match action {
            WorkspaceAction::Rename => "/mv",
            WorkspaceAction::Switch => "/cd",
        };
        eprintln!(
            "[zoe-workspace] not running inside an interactive zoe session (ZOE_PROXY_PORT / \
             ZOE_BRIDGE_TOKEN unset). Use `{verb} <target>` inside zoe, or `mv` / `cd` in your \
             terminal."
        );
        std::process::exit(2);
    };
    let body = WorkspaceBridgeRequest { action, target };
    let (ok, text) = post_bridge(env, WORKSPACE_BRIDGE_PATH, &body).await?;
    if !ok {
        eprintln!("{}", text.trim_end());
        std::process::exit(1);
    }
    let message = serde_json::from_str::<zoe::physics::proxy::WorkspaceBridgeResponse>(&text)
        .map(|r| r.message)
        .unwrap_or(text);
    println!("{}", message.trim_end());
    Ok(())
}

struct HookArgs {
    workspace: String,
    source: String,
    kind: String,
    r#ref: Option<String>,
    title: Option<String>,
    payload: Vec<String>,
    force: bool,
    run: bool,
}

/// `zoe hook`: deliver a structured hook event into a workspace inbox. Host-only: a sandboxed
/// agent must never be able to trigger itself or other workspaces, so this refuses to run when
/// the zoe sandbox environment is present (the inbox is also write-protected under Law 2).
async fn run_hook_cli(args: HookArgs) -> Result<()> {
    use std::io::{IsTerminal, Read};
    use zoe::inbox::{HOOK_PROTOCOL_VERSION, HookEvent, MAX_HOOK_PAYLOAD_BYTES};

    if std::env::var_os("ZOE_BRIDGE_TOKEN").is_some() || std::env::var_os("ZOE_PROXY_PORT").is_some()
    {
        bail!(
            "refused: zoe hook is host-only and cannot be called from inside a sandboxed agent \
             (use an external app such as Gitea or an alarm CLI instead)"
        );
    }

    let raw = zoe::config::expand_tilde(args.workspace.trim());
    if !raw.is_dir() {
        bail!("target workspace {} is not an existing directory", raw.display());
    }
    let target_dir = std::fs::canonicalize(&raw)
        .with_context(|| format!("canonicalize {}", raw.display()))?;

    let mut payload = args.payload.join(" ");
    if payload.trim().is_empty() && !io::stdin().is_terminal() {
        let mut buf = Vec::new();
        io::stdin()
            .take(MAX_HOOK_PAYLOAD_BYTES as u64 + 1)
            .read_to_end(&mut buf)?;
        if buf.len() > MAX_HOOK_PAYLOAD_BYTES {
            bail!("refused: stdin payload exceeds {MAX_HOOK_PAYLOAD_BYTES} bytes");
        }
        payload = String::from_utf8(buf).context("stdin payload is not valid UTF-8")?;
    }

    let non_blank = |v: Option<String>| v.filter(|s| !s.trim().is_empty());
    let event = HookEvent {
        protocol: HOOK_PROTOCOL_VERSION,
        source: args.source.trim().to_string(),
        kind: args.kind.trim().to_string(),
        r#ref: non_blank(args.r#ref).map(|r| r.trim().to_string()),
        title: non_blank(args.title),
        ts_unix_ms: zoe::inbox::now_unix_ms(),
        payload,
    };
    let cfg = load_file_config(None)?;
    let max_triggers = if args.force {
        0
    } else {
        cfg.hooks.max_triggers_per_ref
    };
    let path = zoe::inbox::enqueue_checked(&target_dir, &event, max_triggers)?;
    let hooked = format!("hooked {}:{} -> {}", event.source, event.kind, path.display());
    if !args.run {
        println!("{hooked}");
        return Ok(());
    }
    if zoe::inbox::is_live_tui_listening(&target_dir) {
        println!("{hooked} (dispatched to live TUI)");
        return Ok(());
    }
    let meta = zoe::inbox::HeadlessMeta {
        pid: std::process::id(),
        source: event.source.clone(),
        kind: event.kind.clone(),
        r#ref: event.r#ref.clone(),
        title: event.title.clone(),
        started_unix_ms: zoe::inbox::now_unix_ms(),
    };
    let Some(mut lock) = zoe::inbox::HeadlessLock::try_acquire(&target_dir, &meta)? else {
        println!("{hooked} (queued for active headless worker)");
        return Ok(());
    };
    // A TUI may have started between the probe and taking the lock: it dispatches instead.
    if zoe::inbox::is_live_tui_listening(&target_dir) {
        drop(lock);
        println!("{hooked} (dispatched to live TUI)");
        return Ok(());
    }
    println!("{hooked} (running headlessly)");
    let hygiene = HygieneGuard::start_headless();
    let (cancel_tx, _) = tokio::sync::watch::channel(false);
    spawn_headless_cancel_on_signals(cancel_tx.clone());
    loop {
        let res = run_headless_inbox(&target_dir, &mut lock, &cancel_tx).await;
        drop(lock);
        res?;
        // An event enqueued while we still held the lock found it busy and was left to us:
        // pick it up now that the lock is free, unless stopped or a TUI took over.
        if *cancel_tx.borrow()
            || zoe::inbox::pending_count(&target_dir) == 0
            || zoe::inbox::is_live_tui_listening(&target_dir)
        {
            break;
        }
        let meta = zoe::inbox::HeadlessMeta {
            started_unix_ms: zoe::inbox::now_unix_ms(),
            ..meta.clone()
        };
        match zoe::inbox::HeadlessLock::try_acquire(&target_dir, &meta)? {
            Some(l) => lock = l,
            None => break,
        }
    }
    drop(hygiene);
    Ok(())
}

/// First SIGINT/SIGTERM (e.g. Esc in an observing TUI) stops the in-flight headless turn and
/// the queue; a second one exits at once.
fn spawn_headless_cancel_on_signals(cancel_tx: tokio::sync::watch::Sender<bool>) {
    #[cfg(unix)]
    for sig in [libc::SIGINT, libc::SIGTERM] {
        let kind = tokio::signal::unix::SignalKind::from_raw(sig);
        let Ok(mut stream) = tokio::signal::unix::signal(kind) else {
            continue;
        };
        let cancel_tx = cancel_tx.clone();
        tokio::spawn(async move {
            while stream.recv().await.is_some() {
                if *cancel_tx.borrow() {
                    stop_process_hygiene();
                    std::process::exit(128 + sig);
                }
                let _ = cancel_tx.send(true);
            }
        });
    }
}

/// Drain `target_dir`'s inbox one event per turn in the latest session, streaming every turn
/// to `headless.stream.jsonl` for observing TUIs. Stops early once `cancel_tx` is set.
async fn run_headless_inbox(
    target_dir: &Path,
    lock: &mut zoe::inbox::HeadlessLock,
    cancel_tx: &tokio::sync::watch::Sender<bool>,
) -> Result<()> {
    use std::sync::{Arc, Mutex};
    use zoe::inbox::{HeadlessStreamEvent as Hs, HeadlessStreamWriter};

    let flags = AgentFlags {
        resume: matches!(Session::open_latest(&sessions_dir(target_dir)), Ok(Some(_)))
            .then(|| "latest".to_string()),
        ..Default::default()
    };
    let store = target_dir.join(".zoe").join("store");
    let (mut agent, _, _) = init_agent(target_dir, &store, &flags, false).await?;
    let writer = Arc::new(Mutex::new(HeadlessStreamWriter::create(target_dir)?));
    let write = |ev: Hs| {
        if let Ok(mut w) = writer.lock() {
            w.write(&ev);
        }
    };
    let mut result = Ok(());
    while !*cancel_tx.borrow() {
        let (cur_path, ev) = match zoe::inbox::claim_next(target_dir) {
            Ok(Some(next)) => next,
            Ok(None) => break,
            Err(e) => {
                result = Err(e);
                break;
            }
        };
        let _ = lock.update_meta(&zoe::inbox::HeadlessMeta {
            pid: std::process::id(),
            source: ev.source.clone(),
            kind: ev.kind.clone(),
            r#ref: ev.r#ref.clone(),
            title: ev.title.clone(),
            started_unix_ms: zoe::inbox::now_unix_ms(),
        });
        // Re-read templates per event so operator edits apply without a restart.
        let templates = load_file_config(None)
            .map(|c| c.hooks.templates)
            .unwrap_or_default();
        let template = zoe::inbox::resolve_template(target_dir, &ev.kind, &templates);
        let prompt = ev.format_prompt(template.as_deref());
        write(Hs::Prompt { text: prompt.clone() });
        eprintln!("[zoe] headless: running {}:{}", ev.source, ev.kind);

        let (tx, mut rx) = mpsc::unbounded_channel::<AgentEvent>();
        let fwd_writer = Arc::clone(&writer);
        let fwd = tokio::spawn(async move {
            while let Some(aev) = rx.recv().await {
                let out = match aev {
                    AgentEvent::ThinkingDelta(text) => Hs::ThinkingDelta { text },
                    AgentEvent::TextDelta(text) => Hs::TextDelta { text },
                    AgentEvent::ToolStart { id, name, summary, input } => Hs::ToolStart {
                        id,
                        name,
                        summary,
                        input: input.to_string(),
                    },
                    AgentEvent::ToolDone { id, name, is_error, output, .. } => Hs::ToolEnd {
                        id,
                        name,
                        output,
                        is_error,
                    },
                    AgentEvent::Notice(text) => Hs::Notice { text, is_error: false },
                    AgentEvent::Compacted { auto, .. } => Hs::Notice {
                        text: if auto { "context auto-compacted" } else { "context compacted" }
                            .into(),
                        is_error: false,
                    },
                    _ => continue,
                };
                if let Ok(mut w) = fwd_writer.lock() {
                    w.write(&out);
                }
            }
        });
        let res = agent
            .send_turn_cancellable(&prompt, tx, cancel_tx.subscribe())
            .await;
        let _ = fwd.await;
        match res {
            Ok(()) => write(Hs::TurnDone),
            Err(e) if zoe::agent::is_turn_cancelled(&e) => {
                write(Hs::Notice { text: "[cancelled] headless turn interrupted".into(), is_error: false });
                write(Hs::TurnDone);
                eprintln!("[zoe] headless: cancelled");
            }
            Err(e) => {
                write(Hs::TurnError { message: format!("{e:#}") });
                eprintln!("[zoe] headless: turn failed: {e:#}");
            }
        }
        let _ = zoe::inbox::complete(target_dir, &cur_path);
    }
    // Before `agent` drops: killing its subprocess would reparent (and so hide) the rest.
    zoe::procs::terminate_all_descendants(EXIT_GRACE);
    drop(agent);
    result
}

async fn run_review_cli(
    workdir: &Path,
    profile: Option<&str>,
    context: Option<&str>,
) -> Result<()> {
    use std::io::{IsTerminal, Read};

    let payload = if !io::stdin().is_terminal() {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        buf
    } else {
        collect_git_diff_local(workdir)?
    };
    if payload.trim().is_empty() {
        bail!("nothing to review (working tree clean and stdin empty)");
    }

    // Live progress log that the parent zoe's `/ps` can tail (removed on exit).
    let proc_log = zoe::procs::ProcLog::create();
    let tag = format!("[review:{}]", profile.unwrap_or("default"));
    proc_log.write_line(&format!(
        "{tag} started ({} lines of diff{})",
        payload.lines().count(),
        if context.is_some() { ", with context" } else { "" }
    ));
    let res = review_payload(profile, context, payload, &proc_log, &tag).await;
    match &res {
        Ok((reviewer, review)) => proc_log.write_line(&format!(
            "{tag} done via {reviewer} ({} lines)",
            review.lines().count()
        )),
        Err(e) => proc_log.write_line(&format!("{tag} error: {e:#}")),
    }
    let (reviewer, review) = res?;
    println!("[review via {reviewer}]\n{review}");
    Ok(())
}

async fn review_payload(
    profile: Option<&str>,
    context: Option<&str>,
    payload: String,
    proc_log: &zoe::procs::ProcLog,
    tag: &str,
) -> Result<(String, String)> {
    let res = match (
        std::env::var("ZOE_PROXY_PORT").ok(),
        std::env::var("ZOE_BRIDGE_TOKEN").ok(),
    ) {
        (Some(port), Some(token)) if !port.is_empty() && !token.is_empty() => {
            let url = format!(
                "http://127.0.0.1:{port}{}",
                zoe::physics::proxy::REVIEW_BRIDGE_PATH
            );
            proc_log.write_line(&format!("{tag} waiting on the parent zoe review bridge"));
            let client = reqwest::Client::builder()
                .no_proxy()
                .timeout(std::time::Duration::from_secs(300))
                .build()?;
            let body = serde_json::json!({
                "profile": profile,
                "context": context,
                "payload": payload,
            });
            let resp = client
                .post(&url)
                .header(zoe::physics::proxy::BRIDGE_TOKEN_HEADER, token)
                .json(&body)
                .send()
                .await
                .with_context(|| format!("POST {url}"))?;
            let status = resp.status();
            if !status.is_success() {
                let err_text = resp.text().await.unwrap_or_default();
                bail!("review bridge failed ({status}): {}", err_text.trim());
            }
            let parsed: serde_json::Value = resp.json().await?;
            let reviewer = parsed
                .get("reviewer")
                .and_then(|v| v.as_str())
                .unwrap_or("reviewer")
                .to_string();
            let review = parsed
                .get("review")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            (reviewer, review)
        }
        _ => {
            proc_log.write_line(&format!("{tag} running reviewer model"));
            zoe::agent::run_configured_review(profile, &payload, context).await?
        }
    };
    Ok(res)
}

/// Pick the `zoe delegate` profile: an explicit `profile` (`name` or `name/model`), else an
/// `opus` claude-code profile, else the first claude-code profile, else Claude Code defaults
/// (`opus` / `medium`); then apply the model / effort overrides.
fn resolve_delegate_model(
    cfg: &FileConfig,
    profile: Option<&str>,
    model_override: Option<String>,
    effort_override: Option<String>,
) -> Result<zoe::config::ResolvedModel> {
    let is_claude = |name: &str| {
        cfg.models.get(name).map(|p| p.provider) == Some(ProviderKind::ClaudeCode)
    };
    let chosen = profile
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(str::to_string)
        .or_else(|| is_claude("opus").then(|| "opus".to_string()))
        .or_else(|| cfg.models.keys().find(|n| is_claude(n)).cloned());
    let resolved = match chosen.as_deref() {
        Some(target) => {
            let track = target.split('/').next().unwrap_or(target);
            let kind = cfg
                .models
                .get(track)
                .map(|p| p.provider)
                .or_else(|| zoe::config::builtin_preset(track));
            if let Some(k) = kind.filter(|k| *k != ProviderKind::ClaudeCode) {
                bail!(
                    "profile `{track}` is a {k:?} profile; `zoe delegate` currently supports only \
                     `provider = \"claude-code\"` profiles"
                );
            }
            if kind.is_none() {
                bail!("unknown profile `{track}` (define it in ~/.config/zoe/config.toml with `provider = \"claude-code\"`)");
            }
            zoe::config::resolve_model_target(cfg, Some(target), effort_override)?
        }
        None => resolve_model(
            cfg,
            &ModelOverrides {
                provider: Some(ProviderKind::ClaudeCode),
                reasoning_effort: effort_override,
                ..Default::default()
            },
        )?,
    };
    let mut resolved = resolved;
    if let Some(m) = model_override.map(|m| m.trim().to_string()).filter(|m| !m.is_empty()) {
        resolved.model = m;
    }
    Ok(resolved)
}

/// `12.3k` / `1.2M` style token counts.
fn compact_tokens(n: u64) -> String {
    match n {
        0..1_000 => n.to_string(),
        1_000..1_000_000 => format!("{:.1}k", n as f64 / 1e3),
        _ => format!("{:.1}M", n as f64 / 1e6),
    }
}

/// Exclusive per-workspace file lock preventing concurrent `zoe delegate` runs
/// in the same working directory while allowing parallel runs across different repos.
/// The OS releases the `flock` automatically when this guard drops or the process exits.
struct DelegateLock {
    #[cfg(unix)]
    _file: std::fs::File,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn workspace_lock_key(workdir: &Path) -> u64 {
    let canonical = std::fs::canonicalize(workdir).unwrap_or_else(|_| workdir.to_path_buf());
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        fnv1a_64(canonical.as_os_str().as_bytes())
    }
    #[cfg(not(unix))]
    {
        fnv1a_64(canonical.to_string_lossy().as_bytes())
    }
}

fn default_delegate_lock_path(workdir: &Path) -> PathBuf {
    let key = workspace_lock_key(workdir);
    #[cfg(unix)]
    {
        let uid = unsafe { libc::geteuid() };
        PathBuf::from(format!("/tmp/zoe-delegate-{uid}-{key:016x}.lock"))
    }
    #[cfg(not(unix))]
    {
        std::env::temp_dir().join(format!("zoe-delegate-{key:016x}.lock"))
    }
}

fn acquire_delegate_lock_at(path: &Path, workdir: &Path) -> Result<DelegateLock> {
    #[cfg(unix)]
    {
        use std::io::{Read, Seek, SeekFrom};
        use std::os::unix::fs::OpenOptionsExt;
        use std::os::unix::io::AsRawFd;

        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(path)
            .with_context(|| format!("open delegate lock {}", path.display()))?;

        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::WouldBlock {
                let mut holder = String::new();
                let _ = file.read_to_string(&mut holder);
                let holder = holder.trim();
                if holder.is_empty() {
                    bail!(
                        "another `zoe delegate` is already running in this workspace; wait for it to finish"
                    );
                }
                bail!(
                    "another `zoe delegate` is already running in this workspace ({holder}); wait for it to finish"
                );
            }
            return Err(err).with_context(|| format!("lock {}", path.display()));
        }

        let _ = file.set_len(0);
        let _ = file.seek(SeekFrom::Start(0));
        let _ = writeln!(file, "pid={} workdir={}", std::process::id(), workdir.display());
        let _ = file.flush();
        Ok(DelegateLock { _file: file })
    }
    #[cfg(not(unix))]
    {
        let _ = (path, workdir);
        Ok(DelegateLock {})
    }
}

async fn run_delegate_cli(
    workdir: &Path,
    profile: Option<&str>,
    model: Option<String>,
    effort: Option<String>,
    prompt: Vec<String>,
) -> Result<()> {
    use std::io::{IsTerminal, Read};

    let mut prompt_text = prompt.join(" ");
    if prompt_text.trim().is_empty() && !io::stdin().is_terminal() {
        io::stdin().read_to_string(&mut prompt_text)?;
    }
    if prompt_text.trim().is_empty() {
        bail!("prompt cannot be empty (pass it as arguments or pipe it on stdin)");
    }

    let cfg = load_file_config(None)?;
    let resolved = resolve_delegate_model(&cfg, profile, model, effort)?;
    let _lock = acquire_delegate_lock_at(&default_delegate_lock_path(workdir), workdir)?;
    let tag = format!("[delegate:{}]", resolved.model);
    // Live progress log that the parent zoe's `/ps` can tail (removed on exit).
    let proc_log = std::sync::Arc::new(zoe::procs::ProcLog::create());
    proc_log.write_line(&format!("{tag} started"));
    let progress = |log: &zoe::procs::ProcLog, line: String| {
        eprintln!("{line}");
        log.write_line(&line);
    };

    let (tx, mut rx) = mpsc::unbounded_channel::<AgentEvent>();
    let progress_tag = tag.clone();
    let printer_log = proc_log.clone();
    let printer = tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            let line = match ev {
                AgentEvent::ToolStart { summary, .. } => format!("{progress_tag} {summary}"),
                AgentEvent::ToolDone {
                    name, is_error: true, output, ..
                } => {
                    let first = output.lines().next().unwrap_or_default();
                    format!("{progress_tag}   └ {name} failed: {}", zoe::acp::sanitize_summary(first, 120))
                }
                AgentEvent::Notice(n) => format!("{progress_tag} {n}"),
                _ => continue,
            };
            progress(&printer_log, line);
        }
    });

    let res = zoe::claude::run_oneshot(workdir, &resolved, &prompt_text, &tx).await;
    drop(tx);
    let _ = printer.await;
    let turn = match res {
        Ok(turn) => turn,
        Err(e) => {
            proc_log.write_line(&format!("{tag} error: {e:#}"));
            return Err(e);
        }
    };

    let answer = turn.result_text.as_deref().unwrap_or(&turn.text).trim();
    if !answer.is_empty() {
        println!("{answer}");
    }
    let mut footer = format!("{tag} done");
    if let Some(u) = &turn.usage {
        footer.push_str(&format!(
            " · in:{} out:{}",
            compact_tokens(u.input_tokens),
            compact_tokens(u.output_tokens)
        ));
    }
    if let Some(cost) = turn.cost_usd {
        footer.push_str(&format!(" · ${cost:.2}"));
    }
    progress(&proc_log, footer);
    Ok(())
}

fn collect_git_diff_local(workdir: &Path) -> Result<String> {
    let run_git = |args: &[&str]| -> Result<String> {
        let out = std::process::Command::new("git")
            .args(args)
            .current_dir(workdir)
            .output()
            .with_context(|| format!("run git {}", args.join(" ")))?;
        if !out.status.success() {
            return Ok(String::new());
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    };
    let diff = run_git(&["diff", "HEAD"])?;
    if !diff.trim().is_empty() {
        return Ok(diff);
    }
    let show = run_git(&["show", "HEAD", "--stat", "-p"])?;
    Ok(show)
}

fn read_secret_no_echo(prompt: &str) -> Result<String> {
    use std::io::IsTerminal;
    let stdin = io::stdin();
    if !stdin.is_terminal() {
        let mut buf = String::new();
        stdin.read_line(&mut buf)?;
        return Ok(buf.trim().to_string());
    }

    eprint!("{prompt}");
    let _ = io::stderr().flush();

    #[cfg(unix)]
    let saved_termios = unsafe {
        let mut t: libc::termios = std::mem::zeroed();
        if libc::tcgetattr(libc::STDIN_FILENO, &mut t) == 0 {
            let orig = t;
            t.c_lflag &= !libc::ECHO;
            let _ = libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &t);
            Some(orig)
        } else {
            None
        }
    };

    let mut line = String::new();
    let read_res = stdin.read_line(&mut line);

    #[cfg(unix)]
    if let Some(orig) = saved_termios {
        unsafe {
            let _ = libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &orig);
        }
    }
    eprintln!();

    read_res?;
    Ok(line.trim().to_string())
}

async fn run_live_verify() -> Result<()> {
    // Captured before the probes: a rebuild that lands mid-run was not what they verified.
    let watch = zoe::tui::BinaryWatch::capture_current();
    let base = std::env::temp_dir().join(format!("zoe-verify-{}", std::process::id()));
    let work = base.join("work");
    let store = base.join("store");
    let secrets_tmp = base.join("secrets");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&work)?;
    std::fs::create_dir_all(&secrets_tmp)?;

    let res = verify_inner(&work, &store, &secrets_tmp).await;
    let _ = std::fs::remove_dir_all(&base);
    if res? && let Some(watch) = watch {
        let exe = watch.path();
        if watch.has_changed() {
            println!("  [stamp] skipped: {} was rebuilt during verification", exe.display());
        } else {
            match zoe::tui::write_verified_stamp_for(exe) {
                Ok(()) => println!(
                    "  [stamp] marked {} verified for auto_reload = \"verified\"",
                    exe.display()
                ),
                Err(e) => println!("  [stamp] could not mark {} verified: {e:#}", exe.display()),
            }
        }
    }
    Ok(())
}

/// Run every live probe; `Ok(false)` if they had to be skipped (nested sandbox).
async fn verify_inner(work: &Path, store: &Path, secrets_tmp: &Path) -> Result<bool> {
    println!("=== zoe Live Physics Verification ===\n");

    // --- Law 1: Disk (APFS CoW snapshot + byte diff + rewind) ---
    std::fs::write(work.join("note.txt"), "hello world\n")?;
    std::fs::write(work.join("blob.bin"), [0x01, 0x02, 0x03, 0x04])?;
    let mut eng = SnapshotEngine::open_or_init(work, store)?;
    std::fs::write(work.join("note.txt"), "hello zoe\n")?;
    std::fs::write(work.join("blob.bin"), [0x01, 0xAA, 0xBB, 0x04])?;
    eng.capture("modify text + bin")?;
    let diffs = eng.diff(0, 1, true)?;
    assert_eq!(diffs.len(), 2, "expected 2 changed files");
    eng.rewind(0)?;
    assert_eq!(std::fs::read_to_string(work.join("note.txt"))?, "hello world\n");
    assert_eq!(std::fs::read(work.join("blob.bin"))?, vec![0x01, 0x02, 0x03, 0x04]);
    println!("[PASS] Law 1 (Disk): APFS clonefile snapshot, byte diff & instant rewind");

    // --- Law 3: Network (MITM Proxy GET allow vs POST fail-fast 403) ---
    let ca_path = store.join("ca.pem");
    // Empty allow list and no config hot-reload: the probe must not depend on operator config.
    let proxy = MitmProxy::start(ca_path.clone(), &[], None).await?;
    println!(
        "[PASS] Law 3 (Network): Local MITM proxy listening on 127.0.0.1:{}",
        proxy.port()
    );

    // Seed a dummy secret inside the isolated secrets vault to verify Red Line 5 live.
    let secret_file = zoe::secrets::set_secret_in(secrets_tmp, "probe", "TOP-SECRET-TOKEN")?;

    // --- Law 2: Process (default-allow + 5 physical red lines) ---
    let cfg = SandboxConfig {
        protected_write_paths: vec![store.to_path_buf()],
        protected_secret_paths: vec![secrets_tmp.to_path_buf()],
        proxy_port: Some(proxy.port()),
        ca_cert_path: Some(ca_path),
        bridge_token: None,
        enabled: true,
    };

    let (mut probe, backend) = build_shell_command("echo probe-ok", work, &cfg);
    let probe_out = probe.output().await?;
    if !probe_out.status.success() {
        let stderr = String::from_utf8_lossy(&probe_out.stderr);
        if stderr.contains("sandbox_apply: Operation not permitted") {
            println!("[INFO] Law 2 (Process): Nested macOS Seatbelt cannot run inside an already-sandboxed process.");
            println!("       Run `./target/debug/zoe verify` in a normal macOS terminal to test live Seatbelt enforcement.");
            return Ok(false);
        }
        anyhow::bail!("Sandbox probe ({backend:?}) failed: {stderr}");
    }
    assert_eq!(String::from_utf8_lossy(&probe_out.stdout).trim(), "probe-ok");
    println!("[PASS] Law 2.0 ({backend:?}): (allow default) runs normal commands freely");

    let my_pid = std::process::id();
    if matches!(
        backend,
        zoe::physics::sandbox::SandboxBackend::MacOsSeatbelt
            | zoe::physics::sandbox::SandboxBackend::LinuxBubblewrap
    ) {
        let (mut kill_cmd, _) = build_shell_command(&format!("kill -0 {my_pid}"), work, &cfg);
        let kill_out = kill_cmd.output().await?;
        assert!(
            !kill_out.status.success(),
            "Red Line 1 FAILED: sandboxed child was able to signal outside PID {my_pid}"
        );
        println!("[PASS] Law 2.1 (Red Line 1): Cannot signal/kill outside process (PID {my_pid})");
    } else {
        println!("[INFO] Law 2.1: Install `bubblewrap` (`sudo apt install bubblewrap`) on Linux for PID namespace isolation.");
    }

    if cfg!(target_os = "macos") {
        let (mut sudo_cmd, _) = build_shell_command("/usr/bin/sudo -V", work, &cfg);
        let sudo_out = sudo_cmd.output().await?;
        assert!(
            !sudo_out.status.success(),
            "Red Line 2 FAILED: sandboxed child was able to execute sudo"
        );
        println!("[PASS] Law 2.2 (Red Line 2): Privilege escalation (/usr/bin/sudo) blocked");
    } else if cfg!(target_os = "linux") {
        let (mut nnp_cmd, _) =
            build_shell_command("grep -E '^NoNewPrivs:\\s*1$' /proc/self/status", work, &cfg);
        let nnp_out = nnp_cmd.output().await?;
        assert!(
            nnp_out.status.success(),
            "Red Line 2 FAILED: PR_SET_NO_NEW_PRIVS is not set in /proc/self/status"
        );
        println!("[PASS] Law 2.2 (Red Line 2): Linux kernel NoNewPrivs=1 enforced (setuid/sudo stripped)");
    }

    if matches!(
        backend,
        zoe::physics::sandbox::SandboxBackend::MacOsSeatbelt
            | zoe::physics::sandbox::SandboxBackend::LinuxBubblewrap
    ) {
        let poison = store.join("poison.txt");
        let (mut write_cmd, _) =
            build_shell_command(&format!("touch '{}'", poison.display()), work, &cfg);
        let write_out = write_cmd.output().await?;
        assert!(
            !write_out.status.success() && !poison.exists(),
            "Red Line 3 FAILED: sandboxed child wrote into protected snapshot store!"
        );
        println!("[PASS] Law 2.3 (Red Line 3): Snapshot store write-protected from agent");
    }

    if cfg!(target_os = "macos") {
        let (mut direct_cmd, _) = build_shell_command(
            "curl --noproxy '*' -sS --max-time 3 https://1.1.1.1/",
            work,
            &cfg,
        );
        let direct_out = direct_cmd.output().await?;
        assert!(
            !direct_out.status.success(),
            "Red Line 4 FAILED: direct external TCP bypassed proxy!"
        );
        println!("[PASS] Law 2.4 (Red Line 4): Direct external IP blocked (must use MITM proxy)");
    }

    if matches!(
        backend,
        zoe::physics::sandbox::SandboxBackend::MacOsSeatbelt
            | zoe::physics::sandbox::SandboxBackend::LinuxBubblewrap
    ) {
        let (mut secret_cmd, _) =
            build_shell_command(&format!("cat '{}'", secret_file.display()), work, &cfg);
        let secret_out = secret_cmd.output().await?;
        let leaked = String::from_utf8_lossy(&secret_out.stdout);
        assert!(
            !secret_out.status.success() && !leaked.contains("TOP-SECRET-TOKEN"),
            "Red Line 5 FAILED: sandboxed child read from protected secrets vault!"
        );
        println!("[PASS] Law 2.5 (Red Line 5): Secrets vault read/write-blocked from agent");
    }

    let (mut post_cmd, _) = build_shell_command(
        "curl -sS -w '\n%{http_code}' -X POST -d 'test=1' https://example.com/",
        work,
        &cfg,
    );
    let post_out = post_cmd.output().await?;
    let post_body = String::from_utf8_lossy(&post_out.stdout).trim().to_string();
    assert!(
        post_body.ends_with("403"),
        "Expected MITM proxy to return 403 on unapproved POST, got: {post_body}"
    );
    assert!(
        post_body.contains("[zoe-guard] Blocked irreversible outbound request: POST https://example.com/"),
        "Expected actionable [zoe-guard] 403 body, got: {post_body}"
    );
    println!("[PASS] Law 3 E2E: Sandboxed `curl -X POST https://example.com/` failed fast -> 403 (no prompt)");

    let (mut get_cmd, _) = build_shell_command(
        "curl -sS -o /dev/null -w '%{http_code}' https://example.com/",
        work,
        &cfg,
    );
    let get_out = get_cmd.output().await?;
    let get_code = String::from_utf8_lossy(&get_out.stdout).trim().to_string();
    assert_eq!(get_code, "200", "Expected GET https://example.com/ to pass through proxy, got: {get_code}");
    println!("[PASS] Law 3 E2E: Sandboxed `curl GET https://example.com/` transparently allowed -> 200");

    println!("\nAll 3 physics laws verified live!");
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::{
        AgentFlags, Cli, CliProvider, Commands, ScratchReason, build_reload_args, compact_tokens,
        parse_wake_duration,
        resolve_chat_paths, resolve_delegate_model, sessions_dir, should_auto_scratch,
    };
    use clap::Parser;
    use clap::error::ErrorKind;
    use std::path::Path;
    use zoe::config::{FileConfig, ProviderKind};

    #[test]
    fn resolve_delegate_model_picks_claude_code_profiles_and_applies_overrides() {
        // No config: built-in Claude Code defaults.
        let r = resolve_delegate_model(&FileConfig::default(), None, None, None).unwrap();
        assert_eq!(r.provider, ProviderKind::ClaudeCode);
        assert_eq!((r.model.as_str(), r.reasoning_effort.as_deref()), ("opus", Some("medium")));
        assert_eq!(r.command.as_deref(), Some("claude"));

        let cfg: FileConfig = toml::from_str(
            r#"
[models.a-sonnet]
provider = "claude-code"
model = "sonnet"

[models.opus]
provider = "claude-code"
model = "claude-opus-5-5"
reasoning_effort = "high"

[models.sol]
provider = "codex"
model = "gpt-6.2-sol"
"#,
        )
        .unwrap();
        // `opus` wins over the alphabetically-first claude-code profile.
        let r = resolve_delegate_model(&cfg, None, None, None).unwrap();
        assert_eq!((r.name.as_str(), r.model.as_str()), ("opus", "claude-opus-5-5"));
        assert_eq!(r.reasoning_effort.as_deref(), Some("high"));

        let r = resolve_delegate_model(&cfg, Some("a-sonnet"), Some("haiku".into()), Some("low".into())).unwrap();
        assert_eq!((r.name.as_str(), r.model.as_str()), ("a-sonnet", "haiku"));
        assert_eq!(r.reasoning_effort.as_deref(), Some("low"));

        let r = resolve_delegate_model(&cfg, Some("opus/sonnet"), None, None).unwrap();
        assert_eq!(r.model, "sonnet");

        // Without `opus`, the first claude-code profile is used.
        let mut no_opus = cfg.clone();
        no_opus.models.remove("opus");
        let r = resolve_delegate_model(&no_opus, None, None, None).unwrap();
        assert_eq!(r.name, "a-sonnet");

        // The built-in `claude-code` preset works too.
        let r = resolve_delegate_model(&cfg, Some("claude-code"), None, None).unwrap();
        assert_eq!((r.provider, r.model.as_str()), (ProviderKind::ClaudeCode, "opus"));

        // Other provider kinds and unknown names are rejected clearly.
        let err = resolve_delegate_model(&cfg, Some("sol"), None, None).unwrap_err().to_string();
        assert!(err.contains("supports only") && err.contains("claude-code"), "{err}");
        let err = resolve_delegate_model(&cfg, Some("codex"), None, None).unwrap_err().to_string();
        assert!(err.contains("supports only"), "{err}");
        let err = resolve_delegate_model(&cfg, Some("nope"), None, None).unwrap_err().to_string();
        assert!(err.contains("unknown profile"), "{err}");
    }

    #[test]
    fn compact_tokens_formats_k_and_m() {
        assert_eq!(compact_tokens(999), "999");
        assert_eq!(compact_tokens(12_345), "12.3k");
        assert_eq!(compact_tokens(1_400), "1.4k");
        assert_eq!(compact_tokens(2_500_000), "2.5M");
    }

    #[cfg(unix)]
    #[test]
    fn delegate_lock_blocks_concurrent_acquire_and_releases_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let lock_path = dir.path().join("delegate.lock");
        let workdir = Path::new("/tmp/sample-proj");

        let guard = super::acquire_delegate_lock_at(&lock_path, workdir).unwrap();
        let err = super::acquire_delegate_lock_at(&lock_path, Path::new("/tmp/other"))
            .err()
            .expect("second acquire while lock is held should fail")
            .to_string();
        assert!(err.contains("already running"), "{err}");
        assert!(err.contains("/tmp/sample-proj"), "{err}");

        drop(guard);

        let guard2 = super::acquire_delegate_lock_at(&lock_path, Path::new("/tmp/other")).unwrap();
        drop(guard2);
    }

    #[cfg(unix)]
    #[test]
    fn delegate_lock_is_scoped_per_canonical_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let ws_a = dir.path().join("repo-a");
        let ws_b = dir.path().join("repo-b");
        let ws_a_link = dir.path().join("repo-a-link");
        std::fs::create_dir(&ws_a).unwrap();
        std::fs::create_dir(&ws_b).unwrap();
        std::os::unix::fs::symlink(&ws_a, &ws_a_link).unwrap();

        let lock_a = super::default_delegate_lock_path(&ws_a);
        let lock_a_link = super::default_delegate_lock_path(&ws_a_link);
        let lock_b = super::default_delegate_lock_path(&ws_b);

        assert_eq!(lock_a, lock_a_link, "symlink should resolve to same workspace lock");
        assert_ne!(lock_a, lock_b, "distinct workspaces should use distinct lock files");

        let guard_a = super::acquire_delegate_lock_at(&lock_a, &ws_a).unwrap();
        let guard_b = super::acquire_delegate_lock_at(&lock_b, &ws_b).unwrap();
        assert!(
            super::acquire_delegate_lock_at(&lock_a_link, &ws_a_link).is_err(),
            "same workspace via symlink should fail fast"
        );
        drop(guard_a);
        drop(guard_b);
        let _ = std::fs::remove_file(&lock_a);
        let _ = std::fs::remove_file(&lock_b);
    }

    #[test]
    fn build_reload_args_resumes_session_and_omits_initial_model_overrides() {
        let flags = AgentFlags {
            model: Some("gemini".into()),
            provider: Some(CliProvider::Gemini),
            base_url: Some("https://example.com".into()),
            effort: Some("high".into()),
            resume: Some("latest".into()),
            new: false,
            show_thinking: true,
            plain: true,
            no_sandbox: true,
            continue_prompt: Some("stale".into()),
            initial_workdir: Some("/tmp/stale".into()),
        };
        let args: Vec<String> = build_reload_args(
            Path::new("/tmp/proj"),
            Some(Path::new("/tmp/store")),
            &flags,
            "sess-123",
            None,
            None,
        )
        .into_iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
        assert_eq!(
            args,
            vec![
                "-C",
                "/tmp/proj",
                "--resume",
                "sess-123",
                "--store",
                "/tmp/store",
                "--no-sandbox",
                "--plain",
                "--show-thinking",
            ]
        );
    }

    #[test]
    fn continue_prompt_round_trips_verbatim_through_the_cli() {
        for prompt in ["- fix the list\n- then test", "--help", "--", "a=b", "plain"] {
            let flags = AgentFlags::default();
            let args = build_reload_args(Path::new("/w"), None, &flags, "s", Some(prompt), None);
            let cli = Cli::try_parse_from(std::iter::once("zoe".into()).chain(args)).unwrap();
            assert_eq!(cli.flags.continue_prompt.as_deref(), Some(prompt));
        }
    }

    #[test]
    fn build_reload_args_forwards_continue_prompt_and_initial_workdir() {
        let args: Vec<String> = build_reload_args(
            Path::new("/tmp/new"),
            None,
            &AgentFlags::default(),
            "sess-9",
            Some("[harness] Workspace switched to /tmp/new. Continue."),
            Some(Path::new("/tmp/orig")),
        )
        .into_iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
        assert_eq!(
            args,
            vec![
                "-C",
                "/tmp/new",
                "--resume",
                "sess-9",
                "--continue-prompt=[harness] Workspace switched to /tmp/new. Continue.",
                "--initial-workdir",
                "/tmp/orig",
            ]
        );
    }

    #[test]
    fn cli_parses_resume_and_new_flags() {
        let top = |args: &[&str]| {
            let cli = Cli::try_parse_from(args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
            assert!(cli.command.is_none(), "{args:?}");
            (cli.flags.resume, cli.flags.new)
        };
        let latest = || Some("latest".to_string());
        assert_eq!(top(&["zoe"]), (None, false));
        assert_eq!(top(&["zoe", "-r"]), (latest(), false));
        assert_eq!(top(&["zoe", "--resume"]), (latest(), false));
        assert_eq!(top(&["zoe", "-r", "abc"]), (Some("abc".into()), false));
        assert_eq!(top(&["zoe", "--resume", "abc"]), (Some("abc".into()), false));
        assert_eq!(top(&["zoe", "-r", "--plain"]), (latest(), false));
        assert_eq!(top(&["zoe", "-n"]), (None, true));
        assert_eq!(top(&["zoe", "--new"]), (None, true));

        for args in [&["zoe", "-r", "-n"][..], &["zoe", "-n", "-r", "abc"], &["zoe", "chat", "-n", "-r"]] {
            let err = Cli::try_parse_from(args).err().expect("conflict");
            assert_eq!(err.kind(), ErrorKind::ArgumentConflict, "{args:?}");
        }
    }

    #[test]
    fn bare_resume_does_not_swallow_a_subcommand() {
        let cli = Cli::try_parse_from(["zoe", "-r", "chat", "--plain"]).unwrap();
        assert_eq!(cli.flags.resume.as_deref(), Some("latest"));
        let Some(Commands::Chat(sub)) = cli.command else { panic!("expected chat") };
        let merged = sub.merge_over(cli.flags);
        assert_eq!((merged.resume.as_deref(), merged.plain), (Some("latest"), true));

        let cli = Cli::try_parse_from(["zoe", "--resume", "sessions"]).unwrap();
        assert!(matches!(cli.command, Some(Commands::Sessions)));

        // An explicit id still leaves the prompt alone.
        let cli = Cli::try_parse_from(["zoe", "ask", "-r", "abc", "run", "tests"]).unwrap();
        let Some(Commands::Ask { flags, prompt }) = cli.command else { panic!("expected ask") };
        assert_eq!(flags.resume.as_deref(), Some("abc"));
        assert_eq!(prompt, ["run", "tests"]);

        let cli = Cli::try_parse_from(["zoe", "-n", "chat"]).unwrap();
        let Some(Commands::Chat(sub)) = cli.command else { panic!("expected chat") };
        assert!(sub.merge_over(cli.flags).new);
    }

    #[test]
    fn parse_wake_duration_accepts_seconds_and_compound_units() {
        for (s, secs) in [
            ("90", 90),
            ("30s", 30),
            ("5m", 300),
            ("1h30m", 5400),
            ("2m15s", 135),
            ("1h5s", 3605),
            ("1h2m3s", 3723),
            (" 24h ", 86_400),
            ("90m", 5400),
        ] {
            assert_eq!(parse_wake_duration(s).unwrap(), secs, "{s:?}");
        }
        for s in [
            "", " ", "0", "0s", "0h0m", "-5", "+5", "+5m", "1.5h", "5 m", "m", "h5m", "1h30",
            "30m1h", "5m5m", "5d", "5M", "abc", "５m",
        ] {
            assert!(parse_wake_duration(s).is_err(), "{s:?}");
        }
        for s in ["18446744073709551616", "18446744073709551615h", "5124095576030431h18446744073709551615s"] {
            assert!(parse_wake_duration(s).unwrap_err().to_string().contains("too large"), "{s:?}");
        }
    }

    #[test]
    fn cli_parses_wake_set_and_cancel() {
        let parse = |args: &[&str]| Cli::try_parse_from(["zoe", "wake"].iter().chain(args));
        let cli = parse(&["--in", "5m", "check", "CI"]).unwrap_or_else(|e| panic!("{e}"));
        let Some(Commands::Wake { delay, cancel, prompt }) = cli.command else { panic!("expected wake") };
        assert_eq!((delay.as_deref(), cancel), (Some("5m"), false));
        assert_eq!(prompt, ["check", "CI"]);
        let cli = parse(&["--cancel"]).unwrap_or_else(|e| panic!("{e}"));
        assert!(matches!(cli.command, Some(Commands::Wake { delay: None, cancel: true, .. })));
        for bad in [&[][..], &["check"], &["--cancel", "--in", "5m"], &["--cancel", "x"]] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn auto_scratch_only_for_bare_launch_in_protected_or_used_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let fresh = tmp.path().join("fresh");
        let used = tmp.path().join("used");
        std::fs::create_dir_all(&fresh).unwrap();
        zoe::session::Session::create(&sessions_dir(&used), &used, "m").unwrap();
        let root = Path::new("/");

        let bare = AgentFlags::default();
        assert_eq!(should_auto_scratch(&bare, false, root), Some(ScratchReason::ProtectedDir));
        assert_eq!(should_auto_scratch(&bare, false, &used), Some(ScratchReason::HasSessions));
        assert_eq!(should_auto_scratch(&bare, false, &fresh), None);

        let new = AgentFlags { new: true, ..Default::default() };
        let resume = AgentFlags { resume: Some("latest".into()), ..Default::default() };
        for dir in [root, &used, &fresh] {
            assert_eq!(should_auto_scratch(&new, false, dir), None);
            assert_eq!(should_auto_scratch(&resume, false, dir), None);
            assert_eq!(should_auto_scratch(&bare, true, dir), None);
        }
    }

    #[test]
    fn resolve_chat_paths_uses_scratch_or_stays() {
        let tmp = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(tmp.path()).unwrap();
        let scratch_root = base.join("scratch");
        let used = base.join("used");
        zoe::session::Session::create(&sessions_dir(&used), &used, "m").unwrap();
        let mk = || zoe::workspace::create_scratch_workspace_in(&scratch_root);
        let bare = AgentFlags::default();

        let p = resolve_chat_paths(&bare, false, &used, None, mk).unwrap();
        assert!(p.workdir.starts_with(&scratch_root));
        assert_eq!(p.store, p.workdir.join(".zoe/store"));
        assert_eq!(p.launch_dir, used);
        let notice = p.startup_notice.unwrap();
        assert!(notice.contains(&format!("/cd {})", used.display())), "{notice}");

        let p = resolve_chat_paths(&bare, false, Path::new("/"), Some("/x/store".into()), mk).unwrap();
        assert!(p.workdir.starts_with(&scratch_root));
        assert_eq!(p.store, Path::new("/x/store"));
        assert!(p.startup_notice.unwrap().contains("is protected"));

        let p = resolve_chat_paths(&bare, true, &used, None, || panic!("no scratch")).unwrap();
        assert_eq!((&p.workdir, &p.launch_dir), (&used, &used));
        assert_eq!(p.store, used.join(".zoe/store"));
        assert!(p.startup_notice.is_none());
    }
}
