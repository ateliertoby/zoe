pub mod clip;
pub mod markdown;
pub mod math;
pub mod render;
pub mod rewind;
pub mod state;
pub mod tool_view;

use crate::agent::{Agent, AgentEvent, RewindScope, run_review};
use crate::brief;
use crate::config::{
    AutoReloadMode, BriefConfig, FileConfig, ProviderKind, ResolvedModel, available_profile_names,
    default_config_path, effective_efforts, load_file_config, overrides_for_profile,
    provider_group_label, resolve_model, resolve_model_target,
};
use crate::provider::{Usage, build_provider};
use crate::session::{BoundaryKind, TimelineEntry};
use crate::physics::proxy::{WakeBridgeCall, WorkspaceBridgeCall, WorkspaceBridgeResponse};
use crate::physics::snapshot::{FileDiff, RewindReport, Snapshot};
use crate::workspace::{self, WorkspaceAction};
use anyhow::{Context, Result};
use crossterm::event::{
    DisableBracketedPaste, DisableFocusChange, DisableMouseCapture, EnableBracketedPaste,
    EnableFocusChange, EnableMouseCapture, Event, EventStream, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers, KeyboardEnhancementFlags, MouseButton, MouseEventKind,
    PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use crossterm::execute;
use serde::{Deserialize, Serialize};
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, SetTitle, disable_raw_mode, enable_raw_mode,
};
use futures_util::StreamExt;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use rewind::{CheckedOut, CheckoutRequest, RewindAction, RewindView};
use state::{
    AppState, FocusMode, KeepwarmState, ModelPickerEntry, ModelPickerModal, OscProgressState,
    Overlay, ProcsModal, RewindModal, SlashModelOption,
};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufRead, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio::time::{Instant, MissedTickBehavior};

/// Outcome of a TUI session: normal exit or in-place reload into a fresh binary, possibly in a
/// different workspace directory (`/mv`, `/cd`, `zoe workspace ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuiExit {
    Quit,
    Reload {
        workdir: PathBuf,
        session_id: String,
        /// Prompt auto-submitted as the first turn after the reload.
        continue_prompt: Option<String>,
    },
}

/// How an Observe Mode TUI ([`run_observe_tui`]) ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObserveExit {
    /// The headless run ended: continue in the interactive TUI with what the operator typed.
    Handover {
        queued_prompts: std::collections::VecDeque<String>,
        draft_input: String,
    },
    /// The operator stopped watching (the headless worker, if any, keeps running).
    Quit,
}

/// Operator input carried from Observe Mode into the interactive TUI.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TuiHandover {
    pub queued_prompts: std::collections::VecDeque<String>,
    pub draft_input: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BinaryStamp {
    modified: Option<SystemTime>,
    len: u64,
    #[cfg(unix)]
    ino: u64,
}

impl BinaryStamp {
    fn read(path: &Path) -> Option<Self> {
        let meta = std::fs::metadata(path).ok()?;
        if !meta.is_file() {
            return None;
        }
        #[cfg(unix)]
        let ino = {
            use std::os::unix::fs::MetadataExt;
            meta.ino()
        };
        Some(Self {
            modified: meta.modified().ok(),
            len: meta.len(),
            #[cfg(unix)]
            ino,
        })
    }
}

/// On-disk fingerprint of a binary that passed `zoe verify`. Unlike [`BinaryStamp`] it includes
/// ctime, which (unlike size, mtime and inode) cannot be restored after an in-place overwrite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoredStamp {
    dev: u64,
    ino: u64,
    len: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}

impl StoredStamp {
    fn read(path: &Path) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;
        let meta = std::fs::metadata(path).ok().filter(|m| m.is_file())?;
        Some(Self {
            dev: meta.dev(),
            ino: meta.ino(),
            len: meta.len(),
            mtime: (meta.mtime(), meta.mtime_nsec()),
            ctime: (meta.ctime(), meta.ctime_nsec()),
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VerifiedEntry {
    stamp: StoredStamp,
    verified_unix_ms: u64,
}

/// Canonical executable path -> its last verified fingerprint.
type VerifiedStamps = BTreeMap<String, VerifiedEntry>;

/// Most recently verified binaries remembered in the stamp file.
const MAX_VERIFIED_STAMPS: usize = 8;

/// Missing or unreadable stamp files simply mean "nothing is verified".
fn read_verified_stamps(stamp_file: &Path) -> VerifiedStamps {
    std::fs::read(stamp_file)
        .ok()
        .and_then(|raw| serde_json::from_slice(&raw).ok())
        .unwrap_or_default()
}

fn stamp_key(exe: &Path) -> String {
    std::fs::canonicalize(exe)
        .unwrap_or_else(|_| exe.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

/// Record that the binary at `path` passed `zoe verify` (see `auto_reload = "verified"`).
pub fn write_verified_stamp_for(path: &Path) -> Result<()> {
    let stamp_file = crate::config::verified_binary_stamp_path()
        .context("cannot determine zoe config directory")?;
    write_verified_stamp_at(&stamp_file, path)
}

fn write_verified_stamp_at(stamp_file: &Path, exe: &Path) -> Result<()> {
    let stamp = StoredStamp::read(exe)
        .with_context(|| format!("read binary metadata of {}", exe.display()))?;
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let key = stamp_key(exe);
    let mut stamps = read_verified_stamps(stamp_file);
    stamps.remove(&key);
    while stamps.len() >= MAX_VERIFIED_STAMPS {
        let oldest = stamps.iter().min_by_key(|(_, e)| e.verified_unix_ms).map(|(k, _)| k.clone());
        stamps.remove(&oldest.expect("non-empty"));
    }
    stamps.insert(key, VerifiedEntry { stamp, verified_unix_ms: now });
    crate::secrets::write_private_file(stamp_file, &serde_json::to_vec_pretty(&stamps)?)
}

/// Tracks the executable path and on-disk fingerprint captured at startup so the TUI can
/// notice fresh builds and safely preflight `/reload` even after Cargo replaces the binary.
#[derive(Debug, Clone)]
pub struct BinaryWatch {
    path: PathBuf,
    initial: Option<BinaryStamp>,
}

impl BinaryWatch {
    pub fn capture_current() -> Option<Self> {
        let path = std::env::current_exe().ok()?;
        Some(Self::from_path(path))
    }

    pub fn from_path(path: PathBuf) -> Self {
        let initial = BinaryStamp::read(&path);
        Self { path, initial }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// True if the binary on disk has been replaced or modified since startup.
    pub fn has_changed(&self) -> bool {
        let Some(init) = self.initial else {
            return false;
        };
        let Some(now) = BinaryStamp::read(&self.path) else {
            return false;
        };
        now != init
    }

    /// True if the binary now on disk is exactly the one `zoe verify` last stamped.
    pub fn is_verified(&self) -> bool {
        crate::config::verified_binary_stamp_path().is_some_and(|p| self.is_verified_at(&p))
    }

    pub fn is_verified_at(&self, stamp_file: &Path) -> bool {
        let Some(now) = StoredStamp::read(&self.path) else {
            return false;
        };
        read_verified_stamps(stamp_file)
            .get(&stamp_key(&self.path))
            .is_some_and(|e| e.stamp == now)
    }

    /// Verify the target binary is present and runnable before tearing down the live process.
    pub async fn preflight(&self) -> Result<()> {
        let out = tokio::time::timeout(
            Duration::from_secs(3),
            tokio::process::Command::new(&self.path)
                .arg("--version")
                .output(),
        )
        .await
        .map_err(|_| anyhow::anyhow!("timed out running `{} --version`", self.path.display()))?
        .map_err(|e| anyhow::anyhow!("failed to execute {}: {e}", self.path.display()))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            anyhow::bail!(
                "`{} --version` exited with {}: {}",
                self.path.display(),
                out.status,
                stderr.trim()
            );
        }
        Ok(())
    }
}

enum WorkerCmd {
    SendTurn(String),
    /// Terminal focus changed; scales the idle hibernation timeout (see `effective_idle_timeout`).
    SetFocused(bool),
    LoadTimeline,
    LoadDiff {
        from: usize,
        to: usize,
        bytes: bool,
    },
    Rewind(usize),
    /// Load the inline rewind view, of the sibling branch `(user_node_id, delta)` if given.
    LoadRewindView {
        branch: Option<(u64, isize)>,
    },
    Checkout(CheckoutRequest),
    /// Check out the sibling branch `delta` positions from a prompt (branch badge click).
    SwitchBranch {
        user_node_id: u64,
        delta: isize,
    },
    ListModels,
    SwitchModel {
        target: String,
        effort: Option<String>,
    },
    SetEffort(String),
    Review(Option<String>),
    /// `/clear` (`blank = false`: seamless pickup from `.zoe/brief.md`) or `/clear --blank`.
    ClearContext {
        blank: bool,
    },
    CompactContext(Option<String>),
    ShowBrief,
    CheckQuota,
    AllowHosts {
        hosts: Vec<String>,
        tcp: bool,
        session_only: bool,
    },
    /// Preflight the on-disk binary, then reload into it. `continue_prompt` is a human prompt
    /// held back by `auto_reload`: sent after the reload, or by this process if it fails.
    Reload {
        continue_prompt: Option<String>,
    },
    /// Persist an operator shell notice in the session log (UI-only, never sent to the model).
    RecordNotice {
        text: String,
        is_error: bool,
    },
    /// Rename the workspace or move the session elsewhere, then reload in the new directory.
    WorkspaceMove {
        action: WorkspaceAction,
        target: String,
        continue_prompt: Option<String>,
    },
}

/// An accepted agent-initiated workspace move waiting for the in-flight turn to wind down.
struct PendingWorkspaceMove {
    action: WorkspaceAction,
    target: String,
    new_workdir: PathBuf,
}

enum WorkerEvent {
    Agent(AgentEvent),
    TurnError(String),
    /// The operator cancelled the turn (Esc / Ctrl+C); not an error.
    TurnCancelled,
    Timeline {
        snaps: Vec<Snapshot>,
        current_step: usize,
    },
    Diff(Result<Vec<FileDiff>, String>),
    Rewound(Result<RewindReport, String>),
    /// A `LoadRewindView` had nothing to show (e.g. no sibling branch).
    RewindViewUnavailable,
    RewindView {
        view: Box<RewindView>,
        /// Prompt of the previewed sibling branch (`None` when entering the mode).
        select: Option<u64>,
    },
    CheckedOut(Result<Box<CheckedOut>, String>),
    Notice {
        text: String,
        is_error: bool,
    },
    ModelPicker(Vec<ModelPickerEntry>),
    ModelSwitched {
        profile: String,
        model: String,
        effort: Option<String>,
        notice: String,
    },
    ReviewDone(Result<(String, String), String>),
    /// `/clear` finished: `Ok(handoff)` carries the handoff the new context starts from.
    ContextCleared {
        res: Result<Option<String>, String>,
        blank: bool,
    },
    /// End-of-turn soft-threshold auto-clear finished; carries the 3-layer handoff.
    AutoCleared(String),
    /// `/brief` result: `(brief, freshly generated)`, or `None` if there is nothing to show.
    Brief(Result<Option<(String, bool)>, String>),
    /// Non-intrusive status-bar note from the background brief updater.
    BriefStatus(String),
    Compacted(Result<String, String>),
    /// Keepwarm status change, with the ping's usage and optional diagnostic notice.
    Keepwarm(KeepwarmState, Option<Usage>, Option<String>),
    /// Plan quota refresh result: `header` is `Some(Some(badge))` to set, `Some(None)` to clear,
    /// `None` to keep the previous badge; `detail` is shown as a conversation notice for `/quota`.
    QuotaUpdated {
        header: Option<Option<String>>,
        detail: Option<String>,
        is_error: bool,
    },
    ReloadReady {
        workdir: PathBuf,
        session_id: String,
        continue_prompt: Option<String>,
    },
    ReloadFailed {
        err: String,
        /// The auto-reload's human prompt, still to be sent by this process.
        fallback_prompt: Option<String>,
    },
    /// A `/mv` / `/cd` / bridge workspace move failed; the session keeps running in place.
    WorkspaceFailed(String),
    /// Local estimate of the baseline context the next turn would send.
    ContextEstimate(u64),
    /// `/clear` (manual or automatic) rolled the log over into a new chained session file.
    SessionChanged { session_id: String },
    /// The worker hit its idle deadline (`[procs].agent_idle_mins`): show the header `☾ idle`
    /// badge once, then release idle-only TUI caches. Never adds a conversation notice.
    Hibernated { subprocess_killed: bool },
}

impl WorkerEvent {
    /// High-frequency streaming deltas whose redraws are coalesced to `STREAM_FRAME_INTERVAL`.
    fn is_stream_delta(&self) -> bool {
        matches!(
            self,
            WorkerEvent::Agent(AgentEvent::TextDelta(_) | AgentEvent::ThinkingDelta(_))
        )
    }
}

/// Minimum spacing between redraws driven purely by streaming deltas (~30fps).
const STREAM_FRAME_INTERVAL: Duration = Duration::from_millis(33);
const TITLE_SPINNER_INTERVAL: Duration = Duration::from_millis(250);
/// Subprocess observer poll cadence (`/ps`, status-bar pill, background tab spinner).
const PROC_POLL_INTERVAL: Duration = Duration::from_secs(1);
/// Poll cadence while idle but live background subprocesses still need monitoring / reaping.
const PROC_POLL_IDLE_INTERVAL: Duration = Duration::from_secs(15);
/// Minimum spacing between on-demand rebuilt-binary checks (one `stat` each).
const BUILD_CHECK_MIN_INTERVAL: Duration = Duration::from_secs(3);

/// Next subprocess scan delay: fast while a turn streams, a shell job runs, or `/ps` is open;
/// slow while only background subprocesses exist; `None` (no `/bin/ps` forks at all) when
/// completely idle. Events that can create subprocesses schedule one-shot scans explicitly.
fn proc_poll_interval(state: &AppState) -> Option<Duration> {
    if state.streaming
        || state.shell_jobs.iter().any(|j| j.is_running())
        || matches!(state.overlay, Overlay::Procs(_))
    {
        Some(PROC_POLL_INTERVAL)
    } else if !state.subprocesses.is_empty() {
        Some(PROC_POLL_IDLE_INTERVAL)
    } else {
        None
    }
}

/// On-demand (event-driven) check for a rebuilt zoe binary, throttled to one `stat` per
/// `BUILD_CHECK_MIN_INTERVAL`. Returns whether a new build was just detected.
fn maybe_check_new_build(
    binary_watch: Option<&BinaryWatch>,
    state: &mut AppState,
    last_build_check: &mut Option<Instant>,
) -> bool {
    let Some(watch) = binary_watch else {
        return false;
    };
    if state.new_build_available || last_build_check.is_some_and(|t| t.elapsed() < BUILD_CHECK_MIN_INTERVAL) {
        return false;
    }
    *last_build_check = Some(Instant::now());
    if watch.has_changed() {
        state.new_build_available = true;
        return true;
    }
    false
}
/// Live log tail shown in the `/ps` modal.
const PROC_LOG_TAIL_LINES: usize = 400;
const PROC_LOG_TAIL_BYTES: usize = 64 * 1024;
/// Lifetime of a transient status-bar notice (mirrors `AppState::active_status_notice`).
const STATUS_NOTICE_TTL: Duration = Duration::from_secs(3);

const QUOTA_REFRESH_INTERVAL: Duration = Duration::from_secs(60);

/// Spawn a non-blocking plan quota fetch (`agy`, `codex`, `opencode-go`).
fn spawn_quota_refresh(
    resolved: ResolvedModel,
    ev_tx: mpsc::UnboundedSender<WorkerEvent>,
    show_detail: bool,
) {
    tokio::spawn(async move {
        if !crate::quota::supports_quota(&resolved) {
            let detail = show_detail.then(|| {
                format!(
                    "[quota] `{}` ({}) is a metered API provider (no subscription plan quota).",
                    resolved.name, resolved.model
                )
            });
            let _ = ev_tx.send(WorkerEvent::QuotaUpdated {
                header: Some(None),
                detail,
                is_error: false,
            });
            return;
        }
        match crate::quota::fetch_quota(&resolved).await {
            Ok(Some(snap)) => {
                let _ = ev_tx.send(WorkerEvent::QuotaUpdated {
                    header: Some(Some(snap.compact_header())),
                    detail: show_detail.then(|| snap.format_detail()),
                    is_error: false,
                });
            }
            Ok(None) => {
                let detail = show_detail.then(|| {
                    format!("[quota] no plan quota reported for `{}`.", resolved.name)
                });
                let _ = ev_tx.send(WorkerEvent::QuotaUpdated {
                    header: Some(None),
                    detail,
                    is_error: false,
                });
            }
            Err(e) => {
                if show_detail {
                    let _ = ev_tx.send(WorkerEvent::QuotaUpdated {
                        header: None,
                        detail: Some(format!("[quota error] {e:#}")),
                        is_error: true,
                    });
                }
            }
        }
    });
}

/// Pause keepwarm after this many consecutive ping failures.
const KEEPWARM_MAX_ERRORS: u32 = 2;

/// Headroom factor applied to `[procs].agent_idle_mins` while the terminal tab is focused.
const FOCUSED_IDLE_MULTIPLIER: u64 = 6;

/// Effective idle hibernation timeout: unfocused background tabs sleep after
/// `agent_idle_mins`, while a focused human tab gets 6x headroom (e.g. 60m vs 10m)
/// so stepping away for lunch does not trigger a cold respawn. `0` disables sleep.
fn effective_idle_timeout(agent_idle_mins: u64, terminal_focused: bool) -> Option<Duration> {
    if agent_idle_mins == 0 {
        return None;
    }
    let mins = if terminal_focused {
        agent_idle_mins.saturating_mul(FOCUSED_IDLE_MULTIPLIER)
    } else {
        agent_idle_mins
    };
    Some(Duration::from_secs(mins.saturating_mul(60)))
}

/// Idle prompt-cache keepwarm bookkeeping owned by the TUI worker.
///
/// There is deliberately no maximum duration: pings continue for as long as zoe is open and
/// stop only once a ping proves the cache already cold (paying full-input price to re-warm a
/// cold cache would defeat the purpose) or the provider is repeatedly unreachable.
struct Keepwarm {
    interval: Option<Duration>,
    armed: bool,
    errors: u32,
    deadline: Instant,
}

impl Keepwarm {
    fn new(secs: u64) -> Self {
        let interval = (secs > 0).then(|| Duration::from_secs(secs));
        Self {
            interval,
            armed: false,
            errors: 0,
            deadline: Instant::now(),
        }
    }

    fn enabled(&self) -> bool {
        self.interval.is_some()
    }

    /// Restart the idle countdown (after any worker command completes).
    fn reset_timer(&mut self) {
        if let Some(iv) = self.interval {
            self.deadline = Instant::now() + iv;
        }
    }

    /// A normal turn just sent the full context: the cache is warm, keep it that way.
    fn arm(&mut self) -> Option<KeepwarmState> {
        self.enabled().then(|| {
            self.armed = true;
            self.errors = 0;
            KeepwarmState::Warm
        })
    }

    /// The context changed without being sent (`/clear`, `/compact`, model switch): wait for
    /// the next user turn to warm it.
    fn pause(&mut self) -> Option<KeepwarmState> {
        self.enabled().then(|| {
            self.armed = false;
            KeepwarmState::Off
        })
    }

    /// Fold a ping result into the state; returns the status to display.
    fn on_ping(&mut self, res: &Result<Usage>) -> KeepwarmState {
        match res {
            Ok(u) if u.cached_tokens > 0 => {
                self.errors = 0;
                KeepwarmState::Warm
            }
            Ok(_) => {
                self.armed = false;
                KeepwarmState::Cold
            }
            Err(_) => {
                self.errors += 1;
                if self.errors >= KEEPWARM_MAX_ERRORS {
                    self.armed = false;
                    KeepwarmState::Cold
                } else {
                    KeepwarmState::Warm
                }
            }
        }
    }
}

/// Effort levels accepted by `/effort` / `/model <target> <effort>` in addition to whatever
/// the active model reports (`AppState::available_efforts`).
const EFFORT_LEVELS: &[&str] = &["none", "minimal", "low", "medium", "high", "xhigh", "max"];

fn is_known_effort(state: &AppState, level: &str) -> bool {
    EFFORT_LEVELS.contains(&level) || state.available_efforts.iter().any(|e| e == level)
}

/// Effort levels of the active model: live ACP `thought_level` options, else the profile's
/// `config.toml` `efforts`, else the provider defaults.
fn active_efforts(agent: &Agent) -> Vec<String> {
    if !agent.available_efforts().is_empty() {
        return agent.available_efforts().to_vec();
    }
    agent
        .resolved_model()
        .map(|r| effective_efforts(&r.efforts, r.provider))
        .unwrap_or_default()
}

fn slash_model_options(entries: &[ModelPickerEntry]) -> Vec<SlashModelOption> {
    entries
        .iter()
        .map(|e| SlashModelOption {
            target: e.target.clone(),
            label: e.label.clone(),
        })
        .collect()
}

fn reload_config() -> Result<FileConfig> {
    load_file_config(default_config_path().as_deref())
}

/// Longest prompt handed to the new image. It travels as one `exec` argument, and an oversized
/// one (Linux caps each at 128 KiB) would fail only after the TUI is already torn down.
const MAX_AUTO_RELOAD_PROMPT_BYTES: usize = 64 * 1024;

/// Whether submitting `prompt` on the idle TUI should first reload into a rebuilt binary.
/// Refuses whenever the reload would lose something: running `! <cmd>` jobs, an armed
/// self-wake, or prompts still queued. `is_verified` is consulted only in `Verified` mode.
fn should_auto_reload(
    mode: AutoReloadMode,
    state: &AppState,
    prompt: &str,
    is_verified: impl FnOnce(&BinaryWatch) -> bool,
) -> bool {
    let Some(watch) = state.binary_watch.as_ref() else {
        return false;
    };
    mode != AutoReloadMode::Off
        && !state.shell_jobs.iter().any(|j| j.is_running())
        && state.pending_wake.is_none()
        && state.queued_prompts.is_empty()
        && prompt.len() <= MAX_AUTO_RELOAD_PROMPT_BYTES
        && watch.has_changed()
        && (mode != AutoReloadMode::Verified || is_verified(watch))
}

fn effort_label(model: &str, effort: Option<&str>) -> String {
    match effort {
        Some(e) if !e.is_empty() => format!("{model} ({e})"),
        _ => model.to_string(),
    }
}

/// Resolve `profile` (supporting `<profile>/<model>` and optional effort override) from the
/// freshly reloaded config.
fn resolve_profile(profile: Option<&str>, effort: Option<String>) -> Result<ResolvedModel> {
    let cfg = reload_config()?;
    resolve_model_target(&cfg, profile, effort)
}

/// Build grouped entries for the `/model` picker modal from `config.toml` + built-in presets.
fn build_model_picker_entries(
    cfg: &FileConfig,
    active_profile: Option<&str>,
    active_model: &str,
    live_efforts: &[String],
) -> Vec<ModelPickerEntry> {
    let active_track = active_profile
        .map(|p| p.split('/').next().unwrap_or(p))
        .or(cfg.default_model.as_deref());
    let group_rank = |k: ProviderKind| match k {
        ProviderKind::Acp => 0,
        ProviderKind::ClaudeCode => 1,
        ProviderKind::Gemini => 2,
        ProviderKind::Codex => 3,
        ProviderKind::OpenCodeGo => 4,
        ProviderKind::OpenRouter => 5,
        ProviderKind::Anthropic => 6,
        ProviderKind::OpenAi => 7,
    };

    let mut items: Vec<(u8, String, ModelPickerEntry)> = Vec::new();
    for name in available_profile_names(cfg) {
        let (kind, model_id, default_effort, configured) = if let Some(prof) = cfg.models.get(&name) {
            (
                prof.provider,
                prof.model.clone(),
                prof.reasoning_effort.clone(),
                prof.efforts.clone(),
            )
        } else {
            let ov = overrides_for_profile(cfg, Some(&name), None);
            let kind = ov.provider.unwrap_or(ProviderKind::OpenAi);
            let default_m = match kind {
                ProviderKind::Acp => "gemini-4-neon",
                ProviderKind::ClaudeCode => "opus",
                ProviderKind::Gemini => "gemini-4-neon",
                ProviderKind::Codex => "gpt-5.3-codex",
                ProviderKind::OpenCodeGo => "glm-5",
                ProviderKind::OpenRouter => "anthropic/claude-sonnet-4",
                ProviderKind::Anthropic => "claude-sonnet-4-20250514",
                ProviderKind::OpenAi => "gpt-4o",
            };
            let def_e = matches!(kind, ProviderKind::Acp | ProviderKind::ClaudeCode | ProviderKind::Gemini)
                .then(|| "medium".to_string());
            (kind, default_m.to_string(), def_e, Vec::new())
        };
        let is_active = active_track == Some(name.as_str()) && active_model == model_id;
        let efforts = entry_efforts(is_active, live_efforts, &configured, kind);
        items.push((
            group_rank(kind),
            name.clone(),
            ModelPickerEntry {
                group: provider_group_label(kind).to_string(),
                target: name.clone(),
                label: format!("{name} · {model_id}"),
                default_effort,
                is_active,
                efforts,
            },
        ));
    }

    // Add quick-pick Antigravity (ACP) subscription models under `agy/<model>` if not shadowed.
    for (sub_model, def_eff) in [
        ("gemini-4-carbon", "medium"),
        ("claude-opus-5-5", "medium"),
        ("claude-sonnet-5-5", "medium"),
    ] {
        let target = format!("agy/{sub_model}");
        let is_active = active_track == Some("agy") && active_model == sub_model;
        items.push((
            group_rank(ProviderKind::Acp),
            target.clone(),
            ModelPickerEntry {
                group: provider_group_label(ProviderKind::Acp).to_string(),
                target,
                label: format!("agy · {sub_model}"),
                default_effort: Some(def_eff.to_string()),
                is_active,
                efforts: entry_efforts(is_active, live_efforts, &[], ProviderKind::Acp),
            },
        ));
    }

    items.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    items.into_iter().map(|(_, _, e)| e).collect()
}

/// Picker efforts for one entry: the live ACP list for the active entry, else configured /
/// provider defaults.
fn entry_efforts(
    is_active: bool,
    live_efforts: &[String],
    configured: &[String],
    kind: ProviderKind,
) -> Vec<String> {
    if is_active && !live_efforts.is_empty() {
        live_efforts.to_vec()
    } else {
        effective_efforts(configured, kind)
    }
}

/// Verbatim recent exchanges carried by a seamless `/clear`, and their character budget.
const CLEAR_TAIL_TURNS: usize = 3;
const CLEAR_TAIL_MAX_CHARS: usize = 4000;

/// Max time `/clear` and `/brief` wait for an in-flight background brief update.
const BRIEF_WAIT: Duration = Duration::from_secs(90);

/// Wait (bounded) for the in-flight background brief update so readers see the freshest brief.
async fn await_brief_task(task: &mut Option<tokio::task::JoinHandle<()>>) {
    if let Some(t) = task.take() {
        let _ = tokio::time::timeout(BRIEF_WAIT, t).await;
    }
}

/// Current `.zoe/brief.md`, bootstrapping it from the live context with the active provider
/// (warm prompt cache) when missing. `Ok(None)` if there is no brief and nothing to brief.
async fn ensure_brief(agent: &mut Agent, max_chars: usize) -> Result<Option<(String, bool)>> {
    if let Some(b) = brief::read_brief(agent.workdir()) {
        return Ok(Some((b, false)));
    }
    if agent.session().context_messages().is_empty() {
        return Ok(None);
    }
    let git = brief::git_snapshot(agent.physics()).await;
    let text = agent.generate_brief(&git, max_chars).await?;
    let written = brief::write_brief_atomic(agent.workdir(), &text, max_chars)?;
    Ok(Some((written, true)))
}

/// 3-layer seamless handoff shared by `/clear` and the end-of-turn auto-clear: history pointer,
/// freshest `.zoe/brief.md`, and verbatim tail, all captured before the boundary is pushed.
async fn build_clear_handoff(
    agent: &mut Agent,
    brief_max_chars: usize,
    brief_task: &mut Option<tokio::task::JoinHandle<()>>,
    ev_tx: &mpsc::UnboundedSender<WorkerEvent>,
) -> Result<Option<String>> {
    let history_written = refresh_history(agent, ev_tx);
    let recent_tail = brief::extract_recent_tail(
        &agent.session().timeline(),
        CLEAR_TAIL_TURNS,
        CLEAR_TAIL_MAX_CHARS,
    );
    await_brief_task(brief_task).await;
    let brief = ensure_brief(agent, brief_max_chars)
        .await
        .map_err(|e| e.context("bootstrap .zoe/brief.md (use `/clear --blank` to skip)"))?
        .map(|(b, _)| b);
    Ok(brief::compose_clear_handoff(brief.as_deref(), &recent_tail, history_written))
}

/// Regenerate `.zoe/history.md` from the full session timeline (deterministic, no LLM call).
/// Returns whether the log is in place; failures surface only as a status-bar note.
fn refresh_history(agent: &Agent, ev_tx: &mpsc::UnboundedSender<WorkerEvent>) -> bool {
    let timeline = agent.session().timeline();
    // UI-only notices are not history: alone they must not produce a log or a handoff pointer.
    if timeline.iter().all(|e| matches!(e, TimelineEntry::Notice { .. })) {
        return false;
    }
    match brief::write_history_atomic(agent.workdir(), &timeline) {
        Ok(()) => true,
        Err(e) => {
            let msg = format!("{e:#}");
            let _ = ev_tx.send(WorkerEvent::BriefStatus(format!(
                "history update skipped: {}",
                brief::truncate_chars(msg.lines().next().unwrap_or_default(), 80)
            )));
            false
        }
    }
}

/// Checkout of the leaf of a sibling branch, conversation and disk.
fn branch_request(agent: &Agent, user_node_id: u64, delta: isize) -> Result<CheckoutRequest> {
    let session = agent.session();
    let (head_id, step) = session
        .sibling_branch_target(user_node_id, delta)
        .ok_or_else(|| anyhow::anyhow!("no such branch"))?;
    let position = session
        .sibling_turn(user_node_id, delta)
        .and_then(|id| session.prompt_branch(id))
        .map_or(String::new(), |(i, n)| format!(" {i}/{n}"));
    Ok(CheckoutRequest {
        session_id: session.id().to_string(),
        head_id,
        step,
        scope: RewindScope::Both,
        restored_prompt: None,
        label: format!("switched to branch{position}"),
    })
}

/// Hand an inline rewind action to the worker.
fn send_rewind_action(
    state: &mut AppState,
    action: RewindAction,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
) {
    match action {
        RewindAction::PreviewBranch { user_node_id, delta } => {
            request_rewind_view(state, cmd_tx, Some((user_node_id, delta)));
        }
        RewindAction::LoadDiff { from, to, bytes } => {
            let _ = cmd_tx.send(WorkerCmd::LoadDiff { from, to, bytes });
        }
        RewindAction::Checkout(req) => {
            let _ = cmd_tx.send(WorkerCmd::Checkout(req));
        }
    }
}

/// Ask the worker for a rewind view; inbox dispatch is held until it arrives.
fn request_rewind_view(
    state: &mut AppState,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
    branch: Option<(u64, isize)>,
) {
    if cmd_tx.send(WorkerCmd::LoadRewindView { branch }).is_ok() {
        state.pending_rewind = true;
    }
}

/// Push a fresh local context-size estimate to the header (`ctx:~…`).
fn emit_context_estimate(agent: &Agent, ev_tx: &mpsc::UnboundedSender<WorkerEvent>) {
    let _ = ev_tx.send(WorkerEvent::ContextEstimate(agent.estimated_context_tokens()));
}

/// End-of-turn soft-threshold handoff when the rolling brief is enabled: wait for the brief
/// update, then seamlessly `/clear` with the 3-layer handoff (no main-model call). Falls back
/// to a main-model auto-compact so the session never stays over the threshold.
async fn auto_clear(
    agent: &mut Agent,
    brief_max_chars: usize,
    brief_task: &mut Option<tokio::task::JoinHandle<()>>,
    ev_tx: &mpsc::UnboundedSender<WorkerEvent>,
) {
    let cleared = match build_clear_handoff(agent, brief_max_chars, brief_task, ev_tx).await {
        Ok(Some(handoff)) => agent.clear_context(Some(handoff.clone())).map(|()| handoff),
        Ok(None) => Err(anyhow::anyhow!("empty handoff")),
        Err(e) => Err(e),
    };
    match cleared {
        Ok(handoff) => {
            refresh_history(agent, ev_tx);
            emit_context_estimate(agent, ev_tx);
            let _ = ev_tx.send(WorkerEvent::AutoCleared(handoff));
        }
        Err(e) => {
            let first = format!("{e:#}");
            let _ = ev_tx.send(WorkerEvent::BriefStatus(format!(
                "auto-clear skipped, compacting: {}",
                brief::truncate_chars(first.lines().next().unwrap_or_default(), 80)
            )));
            let ev = match agent.compact_context(None).await {
                Ok(summary) => WorkerEvent::Agent(AgentEvent::Compacted { summary, auto: true }),
                Err(e) => WorkerEvent::Notice {
                    text: format!("[auto-compact error] {e:#}"),
                    is_error: true,
                },
            };
            refresh_history(agent, ev_tx);
            emit_context_estimate(agent, ev_tx);
            let _ = ev_tx.send(ev);
        }
    }
}

/// Spawn the non-blocking end-of-turn brief rewrite. Tasks are chained so each one reads the
/// brief its predecessor wrote; failures surface only as a transient status-bar note.
fn spawn_brief_update(
    agent: &Agent,
    turn: String,
    git: String,
    active_profile: Option<String>,
    max_chars: usize,
    prev: Option<tokio::task::JoinHandle<()>>,
    ev_tx: mpsc::UnboundedSender<WorkerEvent>,
) -> tokio::task::JoinHandle<()> {
    let workdir = agent.workdir().to_path_buf();
    tokio::spawn(async move {
        if let Some(p) = prev {
            let _ = p.await;
        }
        let res = async {
            let cfg = reload_config()?;
            let name = cfg.brief.resolve_profile(&cfg).or(active_profile);
            let provider = build_provider(&resolve_profile(name.as_deref(), None)?)?;
            brief::update_brief(provider.as_ref(), &workdir, &git, &turn, max_chars).await
        }
        .await;
        if let Err(e) = res {
            let first = format!("{e:#}");
            let first = first.lines().next().unwrap_or_default();
            let _ = ev_tx.send(WorkerEvent::BriefStatus(format!(
                "brief update skipped: {}",
                brief::truncate_chars(first, 80)
            )));
        }
    })
}

/// Run `/review [profile]` end-to-end in the main (unsandboxed-for-secrets) process.
/// Returns `(reviewer_label, review_text)` after recording the note into the session.
async fn run_review_cmd(agent: &mut Agent, profile: Option<String>) -> Result<(String, String)> {
    let cfg = reload_config()?;
    let name = profile.unwrap_or_else(|| {
        if cfg.models.contains_key("sol") { "sol".into() } else { "codex".into() }
    });
    let ov = overrides_for_profile(&cfg, Some(&name), None);
    let resolved = resolve_model(&cfg, &ov)?;
    let reviewer = build_provider(&resolved)?;
    let label = effort_label(reviewer.model_name(), reviewer.reasoning_effort());
    let payload = agent.collect_review_payload().await?;
    let review = run_review(reviewer.as_ref(), &payload).await?;
    agent.record_review_note(&label, &review)?;
    Ok((label, review))
}

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> Result<Self> {
        let guard = Self;
        guard.resume()?;
        Ok(guard)
    }

    /// Take over the terminal for the TUI (initially, or again after `suspend`).
    fn resume(&self) -> Result<()> {
        enable_raw_mode()?;
        execute!(
            io::stdout(),
            EnterAlternateScreen,
            EnableMouseCapture,
            EnableBracketedPaste,
            EnableFocusChange
        )?;
        // Best-effort Kitty keyboard protocol so Shift+Enter is distinguishable from Enter
        // on Ghostty / iTerm2 / Kitty / WezTerm; terminals that do not support it ignore it.
        let _ = execute!(
            io::stdout(),
            PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
        );
        Ok(())
    }

    /// Hand a clean main-screen terminal back (on exit, or to an operator shell).
    fn suspend(&self) {
        let mut out = io::stdout();
        let _ = execute!(out, PopKeyboardEnhancementFlags);
        let _ = out.write_all(OscProgressState::Clear.sequence());
        let _ = disable_raw_mode();
        let _ = execute!(
            out,
            SetTitle(""),
            DisableFocusChange,
            DisableBracketedPaste,
            DisableMouseCapture,
            LeaveAlternateScreen,
            crossterm::cursor::Show
        );
        let _ = out.flush();
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        self.suspend();
    }
}

/// Make `pgid` the terminal's foreground process group. Async-signal-safe. SIGTTOU is blocked
/// meanwhile, since the caller is typically still (or again) a background group.
fn set_foreground_pgrp(fd: RawFd, pgid: libc::pid_t) {
    // SAFETY: plain libc calls on local, initialized data.
    unsafe {
        let mut block: libc::sigset_t = std::mem::zeroed();
        let mut old: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut block);
        libc::sigaddset(&mut block, libc::SIGTTOU);
        libc::pthread_sigmask(libc::SIG_BLOCK, &block, &mut old);
        libc::tcsetpgrp(fd, pgid);
        libc::pthread_sigmask(libc::SIG_SETMASK, &old, std::ptr::null_mut());
    }
}

fn tty_modes(fd: RawFd) -> Option<libc::termios> {
    // SAFETY: `tcgetattr` fills the plain C struct.
    unsafe {
        let mut t: libc::termios = std::mem::zeroed();
        (libc::tcgetattr(fd, &mut t) == 0).then_some(t)
    }
}

fn set_tty_modes(fd: RawFd, modes: &libc::termios) {
    // SAFETY: `modes` came from `tcgetattr`.
    unsafe {
        libc::tcsetattr(fd, libc::TCSADRAIN, modes);
    }
}

/// Run `cmd` as a foreground job of `tty` in its own process group.
///
/// Running the shell in zoe's own process group would let Ctrl+C in the shell SIGINT zoe.
fn run_foreground(cmd: &mut std::process::Command, tty: Option<&File>) -> io::Result<ExitStatus> {
    let Some(tty) = tty else {
        return cmd.status();
    };
    let fd = tty.as_raw_fd();
    let modes = tty_modes(fd);
    // SAFETY: only async-signal-safe calls between fork and exec.
    unsafe {
        cmd.process_group(0).pre_exec(move || {
            set_foreground_pgrp(fd, libc::getpid());
            Ok(())
        });
    }
    let res = cmd.spawn().and_then(|child| {
        let pid = child.id() as libc::pid_t;
        loop {
            let mut status = 0;
            // SAFETY: waits on our own direct, not yet reaped child.
            if unsafe { libc::waitpid(pid, &mut status, libc::WUNTRACED) } == -1 {
                let e = io::Error::last_os_error();
                if e.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(e);
            }
            if !libc::WIFSTOPPED(status) {
                return Ok(ExitStatus::from_raw(status));
            }
            // There is no `fg` to come back from Ctrl+Z, so keep the job running.
            set_foreground_pgrp(fd, pid);
            // SAFETY: signals the process group created above.
            unsafe {
                libc::killpg(pid, libc::SIGCONT);
            }
        }
    });
    // Also when spawn failed: the child may have claimed the terminal before a failed exec.
    // A killed program can leave raw/no-echo modes behind.
    // SAFETY: trivial libc call.
    set_foreground_pgrp(fd, unsafe { libc::getpgrp() });
    if let Some(modes) = modes {
        set_tty_modes(fd, &modes);
    }
    res
}

/// Block until the operator presses Enter. Ctrl+C is disabled meanwhile because it would
/// SIGINT zoe's whole process group.
fn wait_for_enter(tty: Option<&File>) {
    let mut line = Vec::new();
    let Some(tty) = tty else {
        let _ = io::stdin().lock().read_until(b'\n', &mut line);
        return;
    };
    let fd = tty.as_raw_fd();
    let modes = tty_modes(fd);
    if let Some(mut m) = modes {
        m.c_lflag &= !libc::ISIG;
        set_tty_modes(fd, &m);
    }
    let _ = io::BufReader::new(tty).read_until(b'\n', &mut line);
    if let Some(m) = modes {
        set_tty_modes(fd, &m);
    }
}

fn describe_exit(status: ExitStatus) -> String {
    match (status.code(), status.signal()) {
        (Some(code), _) => format!("exit {code}"),
        (None, Some(sig)) => format!("killed by signal {sig}"),
        (None, None) => status.to_string(),
    }
}

/// First line of `cmd`, with `…` if anything was cut.
fn shell_cmd_preview(cmd: &str) -> String {
    const MAX_CHARS: usize = 80;
    let first = cmd.lines().next().unwrap_or("");
    let mut out: String = first.chars().take(MAX_CHARS).collect();
    if out.len() < cmd.len() {
        out.push('…');
    }
    out
}

fn operator_shell() -> String {
    std::env::var("SHELL")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "/bin/sh".to_string())
}

/// Ask the worker to persist an operator shell notice so it survives `/reload` and `--resume`.
fn record_notice(cmd_tx: &mpsc::UnboundedSender<WorkerCmd>, text: &str, is_error: bool) {
    let _ = cmd_tx.send(WorkerCmd::RecordNotice {
        text: text.to_string(),
        is_error,
    });
}

/// Operator shell escape: hand the terminal to the operator's `$SHELL`, outside the sandbox
/// and network guard, until it exits. The result is logged as a UI-only notice and never
/// reaches the model. The caller must have dropped its `EventStream`.
fn run_operator_shell<B: ratatui::backend::Backend>(
    guard: &TerminalGuard,
    terminal: &mut Terminal<B>,
    state: &mut AppState,
    shell_cmd: &str,
    workdir: &Path,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
) -> Result<()> {
    guard.suspend();

    let tty = File::options().read(true).write(true).open("/dev/tty").ok();
    let interactive = shell_cmd.is_empty();
    let mut cmd = std::process::Command::new(operator_shell());
    cmd.current_dir(workdir);
    let mut out = io::stdout();
    if interactive {
        let _ = write!(out, "\n\x1b[2m[zoe shell — type 'exit' or Ctrl-D to return]\x1b[0m\n");
    } else {
        cmd.arg("-c").arg(shell_cmd);
        let _ = write!(out, "\n\x1b[2m$ \x1b[0m{shell_cmd}\n");
    }
    let _ = out.flush();

    let res = run_foreground(&mut cmd, tty.as_ref());
    if let (false, Ok(status)) = (interactive, &res) {
        let _ = write!(
            out,
            "\n\x1b[2m[{} — press Enter to return to zoe]\x1b[0m",
            describe_exit(*status)
        );
        let _ = out.flush();
        wait_for_enter(tty.as_ref());
    }

    guard.resume()?;
    terminal.clear()?;

    match res {
        Ok(_) if interactive => {
            state.push_notice("returned from shell", false);
            record_notice(cmd_tx, "returned from shell", false);
            state.set_status_notice("returned from shell");
        }
        Ok(status) => {
            let desc = describe_exit(status);
            let notice = format!("$ {}  ({desc})", shell_cmd_preview(shell_cmd));
            record_notice(cmd_tx, &notice, !status.success());
            state.push_notice(notice, !status.success());
            state.set_status_notice(format!("shell command: {desc}"));
        }
        Err(e) => state.push_notice(format!("[shell error] {e}"), true),
    }
    Ok(())
}

/// Progress of a background `! <cmd>` job.
#[derive(Debug)]
enum ShellEvent {
    Output {
        job_id: u64,
        lines: Vec<String>,
    },
    Exited {
        job_id: u64,
        status: Result<ExitStatus, String>,
    },
}

/// A longer output line is split, so a command that never prints `\n` cannot grow the buffer.
const SHELL_LINE_MAX_BYTES: usize = 16 * 1024;
/// The `/tmp` log of a job restarts past this size.
const SHELL_LOG_MAX_BYTES: u64 = 16 * 1024 * 1024;
/// How often a `\r`-animated progress line is sampled into the output.
const SHELL_PROGRESS_INTERVAL: Duration = Duration::from_secs(1);

/// Remove ANSI/VT escape sequences and control characters (tabs stay) and apply backspaces.
fn strip_ansi(s: &str) -> String {
    /// Skip a control-sequence body up to and including its final byte.
    fn skip_csi(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
        while let Some(&c) = chars.peek() {
            match c {
                '\x20'..='\x3f' => {}
                // A malformed sequence must not swallow the text after it.
                '\x40'..='\x7e' => {
                    chars.next();
                    return;
                }
                _ => return,
            }
            chars.next();
        }
    }
    /// Skip a string sequence (OSC, DCS, ...) up to and including `BEL` / `ST`.
    fn skip_string(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
        while let Some(c) = chars.next() {
            match c {
                '\x07' | '\u{9c}' => return,
                '\x1b' => {
                    chars.next_if_eq(&'\\');
                    return;
                }
                _ => {}
            }
        }
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\x1b' => match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    skip_csi(&mut chars);
                }
                Some(']' | 'P' | 'X' | '^' | '_') => {
                    chars.next();
                    skip_string(&mut chars);
                }
                Some('\x20'..='\x7e') => {
                    // `ESC <intermediates> <final>`, e.g. `ESC ( B`, `ESC 7`.
                    while chars.next_if(|c| ('\x20'..='\x2f').contains(c)).is_some() {}
                    chars.next_if(|c| ('\x30'..='\x7e').contains(c));
                }
                _ => {}
            },
            '\u{9b}' => skip_csi(&mut chars),
            '\u{90}' | '\u{98}' | '\u{9d}' | '\u{9e}' | '\u{9f}' => skip_string(&mut chars),
            '\x08' => {
                out.pop();
            }
            '\t' => out.push(c),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// Splits raw command output into clean lines. `\r\n` counts as `\n`; text overwritten by a
/// standalone `\r` is dropped, except for a periodic sample so progress bars stay live.
#[derive(Default)]
struct LineSplitter {
    buf: Vec<u8>,
    pending_cr: bool,
    /// Latest `\r`-terminated text of the current line.
    progress: Option<Vec<u8>>,
}

impl LineSplitter {
    fn clean(bytes: &[u8]) -> String {
        strip_ansi(&String::from_utf8_lossy(bytes))
    }

    fn push(&mut self, chunk: &[u8], out: &mut Vec<String>) {
        for &b in chunk {
            if std::mem::take(&mut self.pending_cr) && b != b'\n' && !self.buf.is_empty() {
                self.progress = Some(std::mem::take(&mut self.buf));
            }
            match b {
                b'\n' => out.push(self.end_line()),
                b'\r' => self.pending_cr = true,
                _ => {
                    // Never split inside a UTF-8 sequence.
                    if self.buf.len() >= SHELL_LINE_MAX_BYTES && b & 0xc0 != 0x80 {
                        out.push(self.end_line());
                    }
                    self.buf.push(b);
                }
            }
        }
    }

    fn end_line(&mut self) -> String {
        let line = Self::clean(&std::mem::take(&mut self.buf));
        match self.progress.take() {
            // `100%\r\x1b[K\n` and the like: the progress text is all there was.
            Some(p) if line.trim().is_empty() => Self::clean(&p),
            _ => line,
        }
    }

    /// Take the current progress text, if any.
    fn sample_progress(&mut self) -> Option<String> {
        self.progress
            .take()
            .map(|p| Self::clean(&p))
            .filter(|l| !l.trim().is_empty())
    }

    /// Unterminated final line.
    fn finish(&mut self) -> Option<String> {
        let blank = self.buf.is_empty() && self.progress.is_none();
        (!blank).then(|| self.end_line()).filter(|l| !l.is_empty())
    }
}

/// Forward one output pipe of a job to the TUI and its `/ps` log until EOF.
async fn pump_shell_output(
    mut pipe: impl AsyncRead + Unpin,
    job_id: u64,
    log: &crate::procs::ProcLog,
    tx: &mpsc::UnboundedSender<ShellEvent>,
) {
    let mut splitter = LineSplitter::default();
    let mut chunk = vec![0u8; 16 * 1024];
    let mut last_line = Instant::now();
    loop {
        let n = pipe.read(&mut chunk).await.unwrap_or(0);
        let mut lines = Vec::new();
        splitter.push(&chunk[..n], &mut lines);
        if n == 0 {
            lines.extend(splitter.finish());
        } else if lines.is_empty() && last_line.elapsed() >= SHELL_PROGRESS_INTERVAL {
            lines.extend(splitter.sample_progress());
        }
        if !lines.is_empty() {
            last_line = Instant::now();
            for line in &lines {
                log.write_line(line);
            }
            log.restart_if_larger_than(SHELL_LOG_MAX_BYTES);
            let _ = tx.send(ShellEvent::Output { job_id, lines });
        }
        if n == 0 {
            return;
        }
    }
}

/// `killpg`; signal 0 only probes whether the group still has members.
fn signal_group(pid: u32, sig: libc::c_int) -> io::Result<()> {
    // `killpg(0)` / `killpg(1)` would hit zoe's own group or everything.
    let pgid = libc::pid_t::try_from(pid)
        .ok()
        .filter(|&p| p > 1)
        .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
    // SAFETY: plain syscall on a validated group ID.
    if unsafe { libc::killpg(pgid, sig) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Ask a job's whole process group to stop, waking stopped members so they see the signal.
fn terminate_group(pid: u32) -> io::Result<()> {
    signal_group(pid, libc::SIGTERM)?;
    let _ = signal_group(pid, libc::SIGCONT);
    Ok(())
}

/// Start `! <cmd>` in the background, outside the sandbox and network guard, with a
/// clickable conversation row. Output stays local and never reaches the `Session`.
fn spawn_shell_job(
    state: &mut AppState,
    shell_cmd: String,
    workdir: &Path,
    tx: &mpsc::UnboundedSender<ShellEvent>,
    tasks: &mut JoinSet<()>,
) {
    // Forget finished tasks.
    while tasks.try_join_next().is_some() {}
    let mut cmd = tokio::process::Command::new(operator_shell());
    cmd.arg("-c")
        .arg(&shell_cmd)
        .current_dir(workdir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // SAFETY: `setsid` is async-signal-safe; it creates a new session and process group
    // (`pgid == pid`, so `killpg(pid, ...)` still stops the whole job) and detaches `/dev/tty`
    // so interactive password prompts (`sudo`, `ssh`) fail cleanly instead of drawing over the TUI.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let spawned = cmd.spawn();
    let mut child = match spawned {
        Ok(child) => child,
        Err(e) => {
            state.push_notice(format!("[shell error] {e}"), true);
            return;
        }
    };
    let pid = child.id();
    let job_id = state.start_shell_job(shell_cmd, pid);
    let (Some(pid), Some(stdout), Some(stderr)) = (pid, child.stdout.take(), child.stderr.take())
    else {
        unreachable!("not yet waited on, both pipes requested");
    };
    let log = crate::procs::ProcLog::create_for_pid(pid);
    let tx = tx.clone();
    tasks.spawn(async move {
        let status = {
            let readers = async {
                tokio::join!(
                    pump_shell_output(stdout, job_id, &log, &tx),
                    pump_shell_output(stderr, job_id, &log, &tx),
                )
            };
            tokio::pin!(readers);
            let mut drained = false;
            let status = loop {
                tokio::select! {
                    status = child.wait() => break status,
                    _ = &mut readers, if !drained => drained = true,
                }
            };
            // `cmd &` leaves group members writing to the pipes: the job lasts as long as they
            // do. A daemon that left the group but kept the pipes does not hold it open.
            while !drained {
                let group_gone = signal_group(pid, 0)
                    .is_err_and(|e| e.raw_os_error() == Some(libc::ESRCH));
                let grace = Duration::from_millis(if group_gone { 500 } else { 200 });
                drained = tokio::time::timeout(grace, &mut readers).await.is_ok() || group_gone;
            }
            status
        };
        drop(log);
        let _ = tx.send(ShellEvent::Exited {
            job_id,
            status: status.map_err(|e| e.to_string()),
        });
    });
}

/// Apply a job event; returns whether it changed what is on screen.
fn handle_shell_event(
    state: &mut AppState,
    ev: ShellEvent,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
) -> bool {
    match ev {
        ShellEvent::Output { job_id, lines } => state.push_shell_output(job_id, lines),
        ShellEvent::Exited { job_id, status } => {
            let Some(job) = state.shell_job(job_id) else {
                return false;
            };
            let preview = shell_cmd_preview(&job.command);
            let (desc, ok) = match status {
                Ok(s) => (describe_exit(s), s.success()),
                Err(e) => (format!("error: {e}"), false),
            };
            let notice = format!("$ {preview}  ({desc})");
            record_notice(cmd_tx, &notice, !ok);
            state.finish_shell_job(job_id, desc, ok, notice);
            true
        }
    }
}

/// Stop every running job when the TUI goes away (quit or reload): their output pipes die with
/// this process image, and nothing could show or stop them afterwards.
async fn stop_shell_jobs(
    state: &mut AppState,
    rx: &mut mpsc::UnboundedReceiver<ShellEvent>,
    mut tasks: JoinSet<()>,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
) {
    while let Ok(ev) = rx.try_recv() {
        handle_shell_event(state, ev, cmd_tx);
    }
    for pid in state.shell_jobs.iter().filter(|j| j.is_running()).filter_map(|j| j.pid) {
        let _ = terminate_group(pid);
    }
    let _ = tokio::time::timeout(Duration::from_secs(1), async {
        while tasks.join_next().await.is_some() {}
    })
    .await;
    // Log the jobs that were just stopped.
    while let Ok(ev) = rx.try_recv() {
        handle_shell_event(state, ev, cmd_tx);
    }
    // Dropping a task also removes its `/tmp` log.
    tasks.shutdown().await;
}

/// Keys of the shell output panel.
/// Scroll step of a terminal-style panel key (`/ps`, `! <cmd>`), given the visible `page`
/// rows. `g` / `G` stay case-sensitive (top / bottom).
fn terminal_scroll_delta(key: KeyEvent, page: usize) -> Option<isize> {
    let page = page.saturating_sub(1).max(1) as isize;
    let half = (page / 2).max(1);
    Some(match key.code {
        KeyCode::Up => -1,
        KeyCode::Down => 1,
        KeyCode::PageDown | KeyCode::Char(' ') => page,
        KeyCode::PageUp | KeyCode::Char('b' | 'B') => -page,
        KeyCode::Char('d' | 'D') => half,
        KeyCode::Char('u' | 'U') => -half,
        KeyCode::Home | KeyCode::Char('g') => isize::MIN,
        KeyCode::End | KeyCode::Char('G') => isize::MAX,
        _ => return None,
    })
}

/// Whether `key` carries Ctrl/Alt other than the Ctrl+D / Ctrl+U scroll chords.
fn has_foreign_modifier(key: KeyEvent) -> bool {
    let scroll_chord =
        key.modifiers == KeyModifiers::CONTROL && matches!(key.code, KeyCode::Char('d' | 'u'));
    !scroll_chord && key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
}

fn handle_shell_key(state: &mut AppState, key: KeyEvent) {
    let Overlay::Shell(modal) = &mut state.overlay else {
        return;
    };
    let ctrl_c =
        key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c');
    if !ctrl_c && has_foreign_modifier(key) {
        return;
    }
    if let Some(delta) = terminal_scroll_delta(key, modal.page) {
        modal.scroll_by(delta);
        return;
    }
    match key.code {
        KeyCode::Esc | KeyCode::Char('q' | 'Q') => state.overlay = Overlay::None,
        KeyCode::Char('c' | 'C') if !ctrl_c => {
            let Some(job) = state.visible_shell_job() else {
                return;
            };
            if job.lines.is_empty() {
                state.set_status_notice("no output to copy");
                return;
            }
            let text = job.lines.join("\n");
            let chars = text.chars().count();
            let label = match clip::copy(&text, &mut io::stdout()) {
                clip::Copied::Local => format!("copied output ({chars} chars)"),
                clip::Copied::Osc52 => format!("sent output ({chars} chars) to clipboard"),
            };
            state.set_status_notice(label);
        }
        KeyCode::Char('k' | 'K') | KeyCode::Char('c' | 'C') => {
            let running = state.visible_shell_job().filter(|j| j.is_running());
            if let Some(pid) = running.and_then(|j| j.pid) {
                let msg = match terminate_group(pid) {
                    Ok(()) => format!("sent SIGTERM to pid {pid}"),
                    Err(e) => format!("stop pid {pid} failed: {e}"),
                };
                state.set_status_notice(msg);
            }
        }
        _ => {}
    }
}

/// Keys of the `/ps` mini-terminal: tab switching, scrolling, copy, and kill.
fn handle_procs_key(state: &mut AppState, key: KeyEvent) {
    let Overlay::Procs(modal) = &mut state.overlay else {
        return;
    };
    if has_foreign_modifier(key) {
        return;
    }
    if let Some(delta) = terminal_scroll_delta(key, modal.page) {
        modal.scroll_by(delta);
        return;
    }
    let procs = &state.subprocesses;
    let switched = match key.code {
        KeyCode::Esc | KeyCode::Char('q' | 'Q') => {
            state.overlay = Overlay::None;
            return;
        }
        KeyCode::Left | KeyCode::Char('h' | 'H') => modal.step_tab(procs, -1, false),
        KeyCode::Right | KeyCode::Char('l' | 'L') => modal.step_tab(procs, 1, false),
        KeyCode::Tab => modal.step_tab(procs, 1, true),
        KeyCode::BackTab => modal.step_tab(procs, -1, true),
        KeyCode::Char('c' | 'C') => {
            let (text, what) = if !modal.log_lines.is_empty() {
                (modal.log_lines.join("\n"), "log output".to_string())
            } else if let Some(p) = &modal.viewed {
                (p.command.clone(), format!("command for PID {}", p.pid))
            } else {
                return;
            };
            let chars = text.chars().count();
            let label = match clip::copy(&text, &mut io::stdout()) {
                clip::Copied::Local => format!("copied {what} ({chars} chars)"),
                clip::Copied::Osc52 => format!("sent {what} ({chars} chars) to clipboard"),
            };
            state.set_status_notice(label);
            return;
        }
        KeyCode::Char('k' | 'K') => {
            if !modal.exited
                && let Some(pid) = modal.selected_pid
            {
                state.pending_kill = Some(pid);
                state.procs_rescan = true;
                state.set_status_notice(format!("sending SIGTERM to PID {pid}..."));
            }
            return;
        }
        _ => false,
    };
    state.procs_rescan |= switched;
}

/// Columns panned per `←` / `→` or swipe step over a code block.
const CODE_PAN_COLS: isize = 4;

/// Browse-mode keys of the selected code block (besides Enter/Space). Returns whether `key`
/// was one.
fn handle_browse_code_key(state: &mut AppState, key: KeyEvent) -> bool {
    let Some(id) = state.selected_code else {
        return false;
    };
    if key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT | KeyModifiers::SUPER) {
        return false;
    }
    match fold_ascii_key(key.code) {
        KeyCode::Right | KeyCode::Char('l') => {
            state.pan_code(id, CODE_PAN_COLS);
        }
        KeyCode::Left | KeyCode::Char('h') => {
            // Wrapped code is already at its left edge.
            if state.code_pan_x.contains_key(&id) {
                state.pan_code(id, -CODE_PAN_COLS);
            }
        }
        KeyCode::Home | KeyCode::Char('0') => {
            state.pan_code(id, isize::MIN);
        }
        KeyCode::End | KeyCode::Char('$') => {
            state.pan_code(id, isize::MAX);
        }
        KeyCode::Char('w') => {
            state.toggle_code_wide(id);
        }
        KeyCode::Char('c') => {
            if let Some(code) = state.render_cache.wide_code_source(id) {
                let chars = code.chars().count();
                let label = match clip::copy(code, &mut io::stdout()) {
                    clip::Copied::Local => format!("copied code block ({chars} chars)"),
                    clip::Copied::Osc52 => format!("sent code block ({chars} chars) to clipboard"),
                };
                state.set_status_notice(label);
            }
        }
        _ => return false,
    }
    true
}

pub async fn run_tui(
    agent: Agent,
    profile: Option<String>,
    workdir: String,
    sandbox_active: bool,
    keepwarm_secs: u64,
    brief_cfg: BriefConfig,
    binary_watch: Option<BinaryWatch>,
    initial_prompt: Option<String>,
    startup_notice: Option<String>,
    handover: TuiHandover,
) -> Result<TuiExit> {
    let mut state = AppState::new(
        agent.model_name().to_string(),
        agent.session().id().to_string(),
        workdir,
        agent.physics().proxy_port(),
        sandbox_active,
        &agent.session().timeline(),
    );
    state.seed_prompt_history(agent.session().all_user_prompts());
    state.attach_session_store(
        agent.session().sessions_dir().map(Path::to_path_buf),
        agent.session().parent_session_id().map(str::to_string),
    );
    state.ahead_turns = agent.session().ahead_turns();
    state.estimated_input_tokens = agent.estimated_context_tokens();
    // Non-zero when a persisted ACP session will be resumed (`/reload`, `--resume`).
    state.last_input_tokens = agent.last_input_tokens();
    state.last_cached_tokens = agent.last_cached_tokens();
    state.effort = agent.reasoning_effort().map(str::to_string);
    state.available_efforts = active_efforts(&agent);
    if let Ok(cfg) = reload_config() {
        state.slash_models = slash_model_options(&build_model_picker_entries(
            &cfg,
            profile.as_deref(),
            agent.model_name(),
            agent.available_efforts(),
        ));
    }
    state.profile = profile
        .as_deref()
        .map(|p| p.split('/').next().unwrap_or(p).to_string())
        .or_else(|| reload_config().ok().and_then(|c| c.default_model))
        .unwrap_or_else(|| match agent.resolved_model() {
            Some(r) if agent.is_external_agent() => r.name.clone(),
            _ => String::new(),
        });

    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<WorkerCmd>();
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<WorkerEvent>();
    // `true` asks the in-flight turn to stop; reset to `false` before every new turn.
    let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
    // Sandboxed `zoe workspace rename|switch` calls arrive here via the proxy's local bridge.
    let (ws_bridge_tx, mut ws_bridge_rx) = mpsc::channel::<WorkspaceBridgeCall>(4);
    agent.physics().set_workspace_handler(ws_bridge_tx);
    // Sandboxed `zoe wake` calls arrive the same way.
    let (wake_tx, mut wake_rx) = mpsc::channel::<WakeBridgeCall>(4);
    agent.physics().set_wake_handler(wake_tx);
    let live_workdir = agent.workdir().to_path_buf();

    // Dedicated background worker owns `Agent` so the TUI stays 100% responsive during turns.
    let worker_binary_watch = binary_watch.clone();
    let worker_handle = tokio::spawn(async move {
        let mut agent = agent;
        let mut profile = profile;
        let mut keepwarm = Keepwarm::new(keepwarm_secs);
        let mut brief_task: Option<tokio::task::JoinHandle<()>> = None;
        // With a rolling brief, the end-of-turn soft threshold becomes a zero-main-model-cost
        // auto-clear (below); the mid-turn hard ceiling still auto-compacts as a safety fuse.
        if brief_cfg.enabled {
            agent.set_defer_soft_compact(true);
        }
        // Startup / `--resume`: a resumed session gets a complete log from Turn 1 at once.
        refresh_history(&agent, &ev_tx);
        for (text, is_error) in agent.take_startup_notices() {
            let _ = ev_tx.send(WorkerEvent::Notice { text, is_error });
        }
        let mut last_quota_refresh: Option<Instant> = None;
        let mut last_session_id = agent.session().id().to_string();
        if let Some(r) = agent.resolved_model().cloned() {
            spawn_quota_refresh(r, ev_tx.clone(), false);
            last_quota_refresh = Some(Instant::now());
        }
        // Watch for `agy` logout / account switches made outside zoe (cheap file read).
        let mut account_poll = tokio::time::interval(Duration::from_secs(2));
        account_poll.set_missed_tick_behavior(MissedTickBehavior::Skip);
        account_poll.tick().await;
        // Idle hibernation of persistent agent subprocesses (`[procs].agent_idle_mins`).
        let mut agent_idle_mins = reload_config().map(|c| c.procs.agent_idle_mins).unwrap_or(10);
        let mut last_activity = Instant::now();
        let mut hibernated = false;
        // Set once a command is received; the idle clock restarts when it has been handled
        // (including early `continue`s), so a long turn never counts as idle time.
        let mut restart_idle_clock = false;
        let mut terminal_focused = true;
        loop {
            if std::mem::take(&mut restart_idle_clock) {
                last_activity = Instant::now();
                hibernated = false;
            }
            let hibernate_deadline = (!hibernated)
                .then(|| effective_idle_timeout(agent_idle_mins, terminal_focused))
                .flatten()
                .and_then(|timeout| last_activity.checked_add(timeout));
            // Only a live `agy` subprocess needs background account polling; otherwise the
            // pre-turn reconcile covers it and this tick never wakes the worker.
            let watch_account = agent.should_poll_acp_account();
            // The worker runs one command at a time, so a keepwarm, account, or hibernation
            // tick can only fire while idle (no turn, compaction, or review in flight).
            let cmd = tokio::select! {
                cmd = cmd_rx.recv() => match cmd {
                    Some(cmd) => cmd,
                    None => break,
                },
                _ = tokio::time::sleep_until(hibernate_deadline.unwrap_or(last_activity)),
                    if hibernate_deadline.is_some() => {
                    hibernated = true;
                    // Silent: the header badge is the only trace (no conversation notice).
                    // Every backend (LLM ones included) frees idle TUI caches.
                    let subprocess_killed = agent.hibernate_idle_subprocess().is_some();
                    let _ = ev_tx.send(WorkerEvent::Hibernated { subprocess_killed });
                    continue;
                }
                _ = account_poll.tick(), if watch_account => {
                    if let Some(note) = agent.reconcile_acp_account() {
                        let _ = ev_tx.send(WorkerEvent::Notice { text: note.text, is_error: note.is_error });
                        if note.refresh_quota
                            && let Some(r) = agent.resolved_model().cloned()
                        {
                            spawn_quota_refresh(r, ev_tx.clone(), false);
                            last_quota_refresh = Some(Instant::now());
                        }
                    }
                    continue;
                }
                _ = tokio::time::sleep_until(keepwarm.deadline),
                    if keepwarm.enabled() && keepwarm.armed => {
                    if agent.session().context_messages().is_empty() {
                        keepwarm.armed = false;
                        continue;
                    }
                    let res = match agent.keepwarm_ping().await {
                        Ok(Some(u)) => Ok(u),
                        // ACP agents manage their own cache: nothing to keep warm.
                        Ok(None) => {
                            keepwarm.armed = false;
                            continue;
                        }
                        Err(e) => Err(e),
                    };
                    let ks = keepwarm.on_ping(&res);
                    let note = match (&ks, &res) {
                        (KeepwarmState::Cold, Ok(u)) => Some(format!(
                            "[keepwarm] paused: ping saw 0 cached tokens (input={})",
                            u.input_tokens
                        )),
                        (KeepwarmState::Cold, Err(e)) => Some(format!(
                            "[keepwarm] paused after errors: {e:#}"
                        )),
                        _ => None,
                    };
                    let _ = ev_tx.send(WorkerEvent::Keepwarm(ks, res.ok(), note));
                    keepwarm.reset_timer();
                    continue;
                }
            };
            // Focus changes only rescale the idle timeout: they must not count as activity
            // that wakes a hibernated session, nor touch keepwarm.
            if let WorkerCmd::SetFocused(focused) = cmd {
                terminal_focused = focused;
                if focused && !hibernated {
                    // Returning to a warm tab grants a fresh grace window.
                    last_activity = Instant::now();
                }
                continue;
            }
            restart_idle_clock = true;
            let mut keepwarm_change: Option<KeepwarmState> = None;
            match cmd {
                WorkerCmd::SetFocused(_) => unreachable!("handled above"),
                WorkerCmd::SendTurn(prompt) => {
                    let (atx, mut arx) = mpsc::unbounded_channel::<AgentEvent>();
                    let ev_fwd = ev_tx.clone();
                    let fwd = tokio::spawn(async move {
                        while let Some(aev) = arx.recv().await {
                            let _ = ev_fwd.send(WorkerEvent::Agent(aev));
                        }
                    });
                    let turn_start = agent.session().messages().len();
                    let res = agent.send_turn_cancellable(&prompt, atx, cancel_rx.clone()).await;
                    let _ = fwd.await;
                    refresh_history(&agent, &ev_tx);
                    if res.as_ref().is_err_and(crate::agent::is_turn_cancelled) {
                        // No brief update, auto-clear, or keepwarm for an interrupted turn.
                        emit_context_estimate(&agent, &ev_tx);
                        let _ = ev_tx.send(WorkerEvent::TurnCancelled);
                        continue;
                    }
                    if res.is_ok() && brief_cfg.enabled {
                        let msgs = agent.session().messages();
                        let turn = brief::turn_snapshot(&msgs[turn_start.min(msgs.len())..]);
                        let git = brief::git_snapshot(agent.physics()).await;
                        brief_task = Some(spawn_brief_update(
                            &agent,
                            turn,
                            git,
                            profile.clone(),
                            brief_cfg.max_chars,
                            brief_task.take(),
                            ev_tx.clone(),
                        ));
                    }
                    if res.is_ok() && brief_cfg.enabled && agent.over_soft_limit() {
                        auto_clear(&mut agent, brief_cfg.max_chars, &mut brief_task, &ev_tx).await;
                    }
                    emit_context_estimate(&agent, &ev_tx);
                    match res {
                        // An end-of-turn auto-clear/compact leaves a context that was never sent
                        // (`last_input_tokens == 0`): nothing is cached yet, so stay paused.
                        // External agents manage their own prompt cache: never arm keepwarm.
                        Ok(()) if agent.last_input_tokens() > 0 && !agent.is_external_agent() => {
                            keepwarm_change = keepwarm.arm()
                        }
                        Ok(()) => keepwarm_change = keepwarm.pause(),
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::TurnError(format!("{e:#}")));
                        }
                    }
                    // Refresh subscription quota in the background (throttled to 60s).
                    // Codex already updates live on every turn via HTTP response headers.
                    if let Some(r) = agent.resolved_model().cloned() {
                        let due = last_quota_refresh
                            .is_none_or(|t| t.elapsed() >= QUOTA_REFRESH_INTERVAL);
                        if due
                            && r.provider != ProviderKind::Codex
                            && crate::quota::supports_quota(&r)
                        {
                            spawn_quota_refresh(r, ev_tx.clone(), false);
                            last_quota_refresh = Some(Instant::now());
                        }
                    }
                }
                WorkerCmd::LoadTimeline => {
                    let tl = agent.physics().snapshots().timeline();
                    let _ = ev_tx.send(WorkerEvent::Timeline {
                        snaps: tl.snapshots.clone(),
                        current_step: tl.current_step,
                    });
                }
                WorkerCmd::LoadDiff { from, to, bytes } => {
                    let res = agent
                        .physics()
                        .snapshots()
                        .diff(from, to, bytes)
                        .map_err(|e| format!("{e:#}"));
                    let _ = ev_tx.send(WorkerEvent::Diff(res));
                }
                WorkerCmd::Rewind(step) => {
                    let res = agent.rewind(step).map_err(|e| format!("{e:#}"));
                    if res.is_ok() && agent.is_acp() {
                        // The remote context was dropped: fall back to the local estimate.
                        let _ = ev_tx.send(WorkerEvent::Agent(AgentEvent::ContextUsage {
                            used: 0,
                            size: None,
                        }));
                        emit_context_estimate(&agent, &ev_tx);
                    }
                    let _ = ev_tx.send(WorkerEvent::Rewound(res));
                }
                WorkerCmd::LoadRewindView { branch } => {
                    let through = match branch {
                        None => Some(agent.session().head_id()),
                        Some((id, delta)) => agent.session().sibling_turn(id, delta),
                    };
                    // Always answer so the UI's `pending_rewind` gate clears.
                    let _ = ev_tx.send(match through {
                        Some(through) => WorkerEvent::RewindView {
                            view: Box::new(RewindView::load(&agent, through)),
                            select: branch.map(|_| through),
                        },
                        None => WorkerEvent::RewindViewUnavailable,
                    });
                }
                cmd @ (WorkerCmd::Checkout(_) | WorkerCmd::SwitchBranch { .. }) => {
                    let req = match cmd {
                        WorkerCmd::Checkout(req) => Ok(req),
                        WorkerCmd::SwitchBranch { user_node_id, delta } => {
                            branch_request(&agent, user_node_id, delta)
                        }
                        _ => unreachable!("matched above"),
                    };
                    let res = req.and_then(|req| rewind::run_checkout(&mut agent, req));
                    if let Ok(out) = &res
                        && (out.report.scope != RewindScope::DiskOnly || out.report.disk.is_some())
                    {
                        if out.report.scope != RewindScope::DiskOnly {
                            refresh_history(&agent, &ev_tx);
                        }
                        // The remote / cached context was invalidated: fall back to the local
                        // estimate and pause keepwarm until the next turn.
                        let _ = ev_tx.send(WorkerEvent::Agent(AgentEvent::ContextUsage {
                            used: 0,
                            size: None,
                        }));
                        emit_context_estimate(&agent, &ev_tx);
                        keepwarm_change = keepwarm.pause();
                    }
                    let res = res.map(Box::new).map_err(|e| format!("{e:#}"));
                    let _ = ev_tx.send(WorkerEvent::CheckedOut(res));
                }
                WorkerCmd::ListModels => {
                    let ev = match reload_config() {
                        Ok(cfg) => WorkerEvent::ModelPicker(build_model_picker_entries(
                            &cfg,
                            profile.as_deref(),
                            agent.model_name(),
                            agent.available_efforts(),
                        )),
                        Err(e) => WorkerEvent::Notice {
                            text: format!("[model error] {e:#}"),
                            is_error: true,
                        },
                    };
                    let _ = ev_tx.send(ev);
                }
                WorkerCmd::SwitchModel { target, effort } => {
                    if let Ok(cfg) = reload_config() {
                        agent_idle_mins = cfg.procs.agent_idle_mins;
                    }
                    let prev_provider = agent.resolved_model().map(|r| r.provider);
                    let has_history = !agent.session().messages().is_empty();
                    let res = async {
                        let resolved = resolve_profile(Some(&target), effort.clone())?;
                        let switching_into_external = matches!(
                            resolved.provider,
                            ProviderKind::Acp | ProviderKind::ClaudeCode
                        ) && prev_provider != Some(resolved.provider);
                        // When crossing mid-conversation into a different external agent
                        // backend (LLM -> ACP/Claude Code, or ACP <-> Claude Code), prepare the
                        // concise 3-layer handoff so its fresh session picks up seamlessly
                        // without dumping raw 200k tool output.
                        let acp_handoff = if switching_into_external && has_history && brief_cfg.enabled {
                            let history_written = refresh_history(&agent, &ev_tx);
                            let recent_tail = brief::extract_recent_tail(
                                &agent.session().timeline(),
                                CLEAR_TAIL_TURNS,
                                CLEAR_TAIL_MAX_CHARS,
                            );
                            await_brief_task(&mut brief_task).await;
                            let brief = brief::read_brief(agent.workdir());
                            brief::compose_clear_handoff(
                                brief.as_deref(),
                                &recent_tail,
                                history_written,
                            )
                        } else {
                            None
                        };
                        agent.switch_model(&resolved).await?;
                        if let Some(h) = acp_handoff {
                            agent.seed_acp_handoff(Some(h));
                        }
                        anyhow::Ok(resolved.name)
                    }
                    .await;
                    let ev = match res {
                        Ok(track_name) => {
                            emit_context_estimate(&agent, &ev_tx);
                            profile = Some(target.clone());
                            // Prompt caches are per model: the old cache cannot be kept warm.
                            keepwarm_change = keepwarm.pause();
                            if let Some(r) = agent.resolved_model().cloned() {
                                spawn_quota_refresh(r, ev_tx.clone(), false);
                                last_quota_refresh = Some(Instant::now());
                            }
                            let _ = ev_tx.send(WorkerEvent::Agent(AgentEvent::AvailableEfforts(
                                active_efforts(&agent),
                            )));
                            let model = agent.model_name().to_string();
                            let effort = agent.reasoning_effort().map(str::to_string);
                            WorkerEvent::ModelSwitched {
                                notice: format!(
                                    "[model] switched to `{track_name}` → {}",
                                    effort_label(&model, effort.as_deref())
                                ),
                                profile: track_name,
                                model,
                                effort,
                            }
                        }
                        Err(e) => WorkerEvent::Notice {
                            text: format!(
                                "[model error] `{target}`: {e:#} (keeping {})",
                                agent.model_name()
                            ),
                            is_error: true,
                        },
                    };
                    let _ = ev_tx.send(ev);
                }
                WorkerCmd::SetEffort(level) => {
                    let res = async {
                        let resolved = resolve_profile(profile.as_deref(), Some(level.clone()))?;
                        agent.switch_model(&resolved).await?;
                        anyhow::Ok(resolved.name)
                    }
                    .await;
                    let ev = match res {
                        Ok(track_name) => {
                            emit_context_estimate(&agent, &ev_tx);
                            keepwarm_change = keepwarm.pause();
                            let _ = ev_tx.send(WorkerEvent::Agent(AgentEvent::AvailableEfforts(
                                active_efforts(&agent),
                            )));
                            let model = agent.model_name().to_string();
                            let effort = agent.reasoning_effort().map(str::to_string);
                            WorkerEvent::ModelSwitched {
                                notice: format!(
                                    "[effort] set to {level} → {}",
                                    effort_label(&model, effort.as_deref())
                                ),
                                profile: track_name,
                                model,
                                effort,
                            }
                        }
                        Err(e) => WorkerEvent::Notice {
                            text: format!("[effort error] {e:#}"),
                            is_error: true,
                        },
                    };
                    let _ = ev_tx.send(ev);
                }
                WorkerCmd::Review(name) => {
                    let res = run_review_cmd(&mut agent, name)
                        .await
                        .map_err(|e| format!("{e:#}"));
                    if res.is_ok() {
                        emit_context_estimate(&agent, &ev_tx);
                    }
                    let _ = ev_tx.send(WorkerEvent::ReviewDone(res));
                }
                WorkerCmd::ClearContext { blank } => {
                    let res = async {
                        let handoff = if blank || !brief_cfg.enabled {
                            None
                        } else {
                            build_clear_handoff(&mut agent, brief_cfg.max_chars, &mut brief_task, &ev_tx)
                                .await?
                        };
                        agent.clear_context(handoff.clone())?;
                        anyhow::Ok(handoff)
                    }
                    .await
                    .map_err(|e| format!("{e:#}"));
                    refresh_history(&agent, &ev_tx);
                    emit_context_estimate(&agent, &ev_tx);
                    if res.is_ok() {
                        keepwarm_change = keepwarm.pause();
                    }
                    let _ = ev_tx.send(WorkerEvent::ContextCleared { res, blank });
                }
                WorkerCmd::ShowBrief => {
                    await_brief_task(&mut brief_task).await;
                    let res = if brief_cfg.enabled {
                        ensure_brief(&mut agent, brief_cfg.max_chars).await
                    } else {
                        Ok(brief::read_brief(agent.workdir()).map(|b| (b, false)))
                    };
                    let _ = ev_tx.send(WorkerEvent::Brief(res.map_err(|e| format!("{e:#}"))));
                }
                WorkerCmd::CheckQuota => {
                    if let Some(r) = agent.resolved_model().cloned() {
                        spawn_quota_refresh(r, ev_tx.clone(), true);
                        last_quota_refresh = Some(Instant::now());
                    } else {
                        let _ = ev_tx.send(WorkerEvent::Notice {
                            text: "[quota] active model configuration unavailable".into(),
                            is_error: true,
                        });
                    }
                }
                WorkerCmd::CompactContext(focus) => {
                    let res = agent
                        .compact_context(focus.as_deref())
                        .await
                        .map_err(|e| format!("{e:#}"));
                    refresh_history(&agent, &ev_tx);
                    emit_context_estimate(&agent, &ev_tx);
                    if res.is_ok() {
                        keepwarm_change = keepwarm.pause();
                    }
                    let _ = ev_tx.send(WorkerEvent::Compacted(res));
                }
                WorkerCmd::AllowHosts {
                    hosts,
                    tcp,
                    session_only,
                } => {
                    if hosts.is_empty() {
                        let allowed = agent.physics().allowed_hosts();
                        let allowed_tcp = agent.physics().allowed_tcp();
                        let http_list = if allowed.is_empty() {
                            "(none)".to_string()
                        } else {
                            allowed.join(", ")
                        };
                        let tcp_list = if allowed_tcp.is_empty() {
                            "(none)".to_string()
                        } else {
                            allowed_tcp.join(", ")
                        };
                        let _ = ev_tx.send(WorkerEvent::Notice {
                            text: format!(
                                "[guard] allowed hosts (HTTP/S): {http_list}\n[guard] allowed tcp (SSH/raw):  {tcp_list}\nusage: /allow [--session] [--tcp|--ssh] <host[:port]> ..."
                            ),
                            is_error: false,
                        });
                    } else if tcp {
                        let mut normalized = Vec::new();
                        let mut invalid = Vec::new();
                        for raw in &hosts {
                            if let Some(norm) = crate::config::normalize_tcp_target(raw) {
                                normalized.push(norm);
                            } else {
                                invalid.push(raw.clone());
                            }
                        }
                        if normalized.is_empty() {
                            let _ = ev_tx.send(WorkerEvent::Notice {
                                text: format!(
                                    "[guard] invalid TCP target(s): {} (expected host or host:port)",
                                    invalid.join(", ")
                                ),
                                is_error: true,
                            });
                        } else if session_only {
                            for t in &normalized {
                                agent.physics().allow_tcp_session(t);
                            }
                            let _ = ev_tx.send(WorkerEvent::Notice {
                                text: format!(
                                    "[guard] allowed TCP for this session only: {}",
                                    normalized.join(", ")
                                ),
                                is_error: false,
                            });
                        } else {
                            for t in &normalized {
                                agent.physics().allow_tcp_session(t);
                            }
                            let msg = match crate::config::persist_allow_tcp(None, &normalized) {
                                Ok(added) if added.is_empty() => format!(
                                    "[guard] TCP target already allowed in config.toml: {}",
                                    normalized.join(", ")
                                ),
                                Ok(added) => format!(
                                    "[guard] allowed TCP & saved to ~/.config/zoe/config.toml: {}",
                                    added.join(", ")
                                ),
                                Err(e) => format!(
                                    "[guard] allowed TCP for this session, but failed to save config.toml: {e:#}"
                                ),
                            };
                            let _ = ev_tx.send(WorkerEvent::Notice {
                                text: msg,
                                is_error: false,
                            });
                        }
                    } else if session_only {
                        for h in &hosts {
                            agent.physics().allow_host_session(h);
                        }
                        let _ = ev_tx.send(WorkerEvent::Notice {
                            text: format!(
                                "[guard] allowed for this session only: {}",
                                hosts.join(", ")
                            ),
                            is_error: false,
                        });
                    } else {
                        for h in &hosts {
                            agent.physics().allow_host_session(h);
                        }
                        let msg = match crate::config::persist_allow_hosts(None, &hosts) {
                            Ok(added) if added.is_empty() => format!(
                                "[guard] already allowed in config.toml: {}",
                                hosts.join(", ")
                            ),
                            Ok(added) => format!(
                                "[guard] allowed & saved to ~/.config/zoe/config.toml: {}",
                                added.join(", ")
                            ),
                            Err(e) => format!(
                                "[guard] allowed for this session, but failed to save config.toml: {e:#}"
                            ),
                        };
                        let _ = ev_tx.send(WorkerEvent::Notice {
                            text: msg,
                            is_error: false,
                        });
                    }
                }
                WorkerCmd::Reload { continue_prompt } => {
                    let Some(watch) = worker_binary_watch.as_ref() else {
                        let _ = ev_tx.send(WorkerEvent::ReloadFailed {
                            err: "cannot determine executable path for reload".into(),
                            fallback_prompt: continue_prompt,
                        });
                        continue;
                    };
                    let mut preflight = watch.preflight().await;
                    // Esc during an auto-reload takes the prompt back, so stay in this process.
                    if continue_prompt.is_some() && *cancel_rx.borrow() {
                        preflight = Err(anyhow::anyhow!("cancelled"));
                    }
                    match preflight {
                        Ok(()) => {
                            let _ = ev_tx.send(WorkerEvent::ReloadReady {
                                workdir: agent.workdir().to_path_buf(),
                                session_id: agent.session().id().to_string(),
                                continue_prompt,
                            });
                            // Shell jobs may still finish (or be stopped) while the TUI exits.
                            while let Some(cmd) = cmd_rx.recv().await {
                                if let WorkerCmd::RecordNotice { text, is_error } = cmd {
                                    let _ = agent.record_notice(text, is_error);
                                }
                            }
                            break;
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::ReloadFailed {
                                err: format!("{e:#}"),
                                fallback_prompt: continue_prompt,
                            });
                        }
                    }
                }
                WorkerCmd::RecordNotice { text, is_error } => {
                    let _ = agent.record_notice(text, is_error);
                    // The model's context is untouched: leave the keepwarm countdown alone.
                    continue;
                }
                WorkerCmd::WorkspaceMove {
                    action,
                    target,
                    continue_prompt,
                } => {
                    // Everything that can fail cheaply runs before the filesystem is touched.
                    let Some(watch) = worker_binary_watch.as_ref() else {
                        let _ = ev_tx.send(WorkerEvent::WorkspaceFailed(
                            "cannot determine executable path for reload".into(),
                        ));
                        continue;
                    };
                    if let Err(e) = watch.preflight().await {
                        let _ = ev_tx.send(WorkerEvent::WorkspaceFailed(format!("{e:#}")));
                        continue;
                    }
                    let sid = agent.session().id().to_string();
                    let wd = agent.workdir().to_path_buf();
                    let checked = match action {
                        WorkspaceAction::Rename => workspace::validate_rename(&wd, &target, &sid),
                        WorkspaceAction::Switch => workspace::validate_switch(&wd, &target),
                    };
                    if let Err(e) = checked {
                        let _ = ev_tx.send(WorkerEvent::WorkspaceFailed(format!("{e:#}")));
                        continue;
                    }
                    // Quiesce any background brief write before touching the workspace directory.
                    if let Some(t) = brief_task.take() {
                        t.abort();
                        let _ = t.await;
                    }
                    agent.drop_external_sessions();
                    let res = match action {
                        WorkspaceAction::Rename => workspace::rename_workspace(&wd, &target, &sid),
                        WorkspaceAction::Switch => workspace::switch_workspace(&wd, &target, &sid),
                    };
                    match res {
                        Ok(res) => {
                            let _ = ev_tx.send(WorkerEvent::ReloadReady {
                                workdir: res.new_workdir,
                                session_id: res.session_id,
                                continue_prompt,
                            });
                            break;
                        }
                        Err(e) => {
                            let _ = ev_tx.send(WorkerEvent::WorkspaceFailed(format!("{e:#}")));
                        }
                    }
                }
            }
            if agent.session().id() != last_session_id {
                last_session_id = agent.session().id().to_string();
                let _ = ev_tx.send(WorkerEvent::SessionChanged {
                    session_id: last_session_id.clone(),
                });
            }
            if let Some(ks) = keepwarm_change {
                let _ = ev_tx.send(WorkerEvent::Keepwarm(ks, None, None));
            }
            keepwarm.reset_timer();
        }
        agent
    });

    let guard = TerminalGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    // `None` only while an operator shell owns the terminal.
    let mut term_events = Some(EventStream::new());
    let mut all_expanded = false;
    let mut last_title = String::new();
    let mut last_osc = OscProgressState::Clear;
    // Rebuilt-binary detection is event-driven (input, focus, turn end): no idle timer.
    let mut last_build_check: Option<Instant> = None;
    let mut title_spinner = tokio::time::interval(TITLE_SPINNER_INTERVAL);
    title_spinner.set_missed_tick_behavior(MissedTickBehavior::Skip);
    // Adaptive subprocess scan schedule (see `proc_poll_interval`); `None` = no scan scheduled.
    // A fresh zoe has no child subprocesses yet, so nothing is polled until something happens.
    let mut next_proc_poll: Option<Instant> = None;
    let mut last_proc_scan = Instant::now();
    let mut was_streaming = state.streaming;
    // Set when a turn ends normally with prompts queued; cleared by dispatch or a cancel so an
    // explicit Esc never auto-fires the queue.
    let mut drain_queued = false;
    let procs_cfg = reload_config().map(|c| c.procs).unwrap_or_default();
    let idle_reaper = Arc::new(Mutex::new(crate::procs::IdleReaper::new(&procs_cfg)));
    let mut proc_scan: Option<tokio::task::JoinHandle<ProcScan>> = None;
    // Background `! <cmd>` jobs.
    let (shell_ev_tx, mut shell_ev_rx) = mpsc::unbounded_channel::<ShellEvent>();
    let mut shell_tasks: JoinSet<()> = JoinSet::new();

    // Redraw only when something changed: input and discrete state changes draw at once,
    // streaming-delta bursts are coalesced to at most one frame per `STREAM_FRAME_INTERVAL`.
    let mut dirty = true;
    let mut last_draw = Instant::now();
    let mut pending_frame: Option<Instant> = None;
    let mut trim_after_idle_draw = false;
    let mut ev_open = true;
    let mut term_open = true;
    let mut ws_bridge_open = true;
    let mut pending_move: Option<PendingWorkspaceMove> = None;
    // Host-delivered hooks (`zoe hook`): woken by a Unix socket, never polled. Binding can fail
    // (e.g. a second zoe in this workspace); queued events are still picked up when idle.
    let inbox_wake = crate::inbox::InboxWakeListener::bind(&live_workdir).ok();
    let mut active_inbox_file: Option<PathBuf> = None;
    state.inbox_pending = crate::inbox::pending_count(&live_workdir);

    state.binary_watch = binary_watch.clone();
    if let Some(notice) = startup_notice {
        state.push_notice(notice, false);
    }
    // Prompts queued while observing a headless run go first, then the rest drain in order.
    state.queued_prompts = handover.queued_prompts;
    if !handover.draft_input.is_empty() {
        state.set_input(&handover.draft_input);
    }
    let initial_prompt = initial_prompt
        .filter(|p| !p.trim().is_empty())
        .or_else(|| state.queued_prompts.pop_front());
    // An agent-initiated workspace move continues seamlessly in the new directory.
    if let Some(p) = initial_prompt.filter(|p| !p.trim().is_empty()) {
        state.push_user_turn(p.clone());
        let _ = cancel_tx.send(false);
        let _ = cmd_tx.send(WorkerCmd::SendTurn(p));
    }
    loop {
        // The turn an inbox event started has ended (completed, failed, or cancelled).
        if !state.streaming
            && let Some(cur_path) = active_inbox_file.take()
        {
            let _ = crate::inbox::complete(&live_workdir, &cur_path);
            state.inbox_pending = crate::inbox::pending_count(&live_workdir);
            dirty = true;
        }
        if was_streaming && !state.streaming {
            if *cancel_tx.borrow() {
                // Explicit cancel: hand the next queued prompt back instead of sending it.
                state.restore_queued_on_cancel();
                drain_queued = false;
                let _ = cancel_tx.send(false);
            } else {
                drain_queued = !state.queued_prompts.is_empty();
            }
            dirty = true;
        }
        // Operator-queued prompts run before any inbox event.
        if drain_queued && pending_move.is_none() && state.is_ready_for_queued_prompt() {
            drain_queued = false;
            if let Some(next) = state.queued_prompts.pop_front() {
                state.push_human_turn(next.clone());
                let _ = cancel_tx.send(false);
                state.cancelling = false;
                let _ = cmd_tx.send(WorkerCmd::SendTurn(next));
                dirty = true;
            }
        }
        // Wakes go before inbox events: they are capped, so neither can starve the other.
        if pending_move.is_none() {
            dirty |= dispatch_due_wake(&mut state, &cmd_tx, &cancel_tx);
        }
        // Dispatch the oldest queued event only when the operator is not using the prompt.
        if state.inbox_pending > 0 && pending_move.is_none() && state.is_ready_for_inbox() {
            match crate::inbox::claim_next(&live_workdir) {
                Ok(Some((cur_path, ev))) => {
                    active_inbox_file = Some(cur_path);
                    state.inbox_pending = crate::inbox::pending_count(&live_workdir);
                    // Re-read templates per event so operator edits apply without a restart.
                    let templates = reload_config().map(|c| c.hooks.templates).unwrap_or_default();
                    let template =
                        crate::inbox::resolve_template(&live_workdir, &ev.kind, &templates);
                    let prompt = ev.format_prompt(template.as_deref());
                    state.push_user_turn(prompt.clone());
                    let _ = cancel_tx.send(false);
                    let _ = cmd_tx.send(WorkerCmd::SendTurn(prompt));
                }
                Ok(None) => state.inbox_pending = crate::inbox::pending_count(&live_workdir),
                Err(e) => {
                    state.inbox_pending = 0;
                    state.push_notice(format!("[inbox error] {e:#}"), true);
                }
            }
            dirty = true;
        }
        // Turn start and end both rescan at once: a turn may spawn background daemons, and
        // exited children should be cleared promptly so polling can stop. Check before draw
        // so a newly detected build badge renders in the same frame as turn completion.
        if state.streaming != was_streaming {
            next_proc_poll = Some(Instant::now());
            if !state.streaming {
                dirty |= maybe_check_new_build(binary_watch.as_ref(), &mut state, &mut last_build_check);
            }
            if state.streaming {
                trim_after_idle_draw = false;
            }
        }
        was_streaming = state.streaming;
        sync_terminal_indicators(&state, &mut last_title, &mut last_osc);
        if dirty {
            terminal.draw(|f| render::draw(f, &mut state))?;
            last_draw = Instant::now();
            dirty = false;
            pending_frame = None;
        }
        // Once the hibernation notice and its subprocess-clear redraw have settled, drop the
        // render cache so ACP/Claude sessions also sit at 0 cached bytes while idle.
        if trim_after_idle_draw
            && !state.streaming
            && proc_scan.is_none()
            && next_proc_poll.is_none()
            && pending_frame.is_none()
        {
            state.trim_idle_caches();
            trim_after_idle_draw = false;
        }
        if state.should_quit || (!ev_open && !term_open) {
            break;
        }
        // Becoming active (`/ps` opened, shell job, ...) pulls an idle-spaced scan forward; with
        // no interval only an explicitly scheduled one-shot scan stays armed. While a scan is
        // in flight, `next_proc_poll` only records one-shot requests (see scan completion).
        if proc_scan.is_none()
            && let Some(interval) = proc_poll_interval(&state)
        {
            let due = last_proc_scan + interval;
            next_proc_poll = Some(next_proc_poll.map_or(due, |cur| cur.min(due)));
        }
        let notice_expiry = state
            .status_notice
            .as_ref()
            .map(|(_, ts)| Instant::from_std(*ts) + STATUS_NOTICE_TTL);

        tokio::select! {
            maybe_wev = ev_rx.recv(), if ev_open => {
                let Some(wev) = maybe_wev else {
                    ev_open = false;
                    continue;
                };
                // Drain the queue so a burst of deltas costs one frame, not one per delta.
                // `Hibernated` redraws only to reveal the header badge (first time); otherwise it
                // must not redraw, since that would rebuild the cache it just freed.
                let mut urgent = false;
                let mut visible = false;
                let mut hibernated_now = false;
                let mut killed = false;
                let mut next = Some(wev);
                while let Some(wev) = next {
                    if let WorkerEvent::Hibernated { subprocess_killed } = wev {
                        hibernated_now = true;
                        killed |= subprocess_killed;
                        if !state.hibernated {
                            visible = true;
                            urgent = true;
                        }
                    } else {
                        visible = true;
                        urgent |= !wev.is_stream_delta();
                    }
                    handle_worker_event(&mut state, wev, &cmd_tx);
                    next = ev_rx.try_recv().ok();
                }
                if hibernated_now {
                    // A just-hibernated agent subprocess should vanish from the list promptly.
                    if killed && !state.subprocesses.is_empty() {
                        next_proc_poll = Some(Instant::now());
                    }
                    // Re-trim once the badge frame and any follow-up scan have settled.
                    if visible || next_proc_poll.is_some() {
                        trim_after_idle_draw = true;
                    }
                }
                // The turn (or command) that requested a workspace move has wound down.
                if pending_move.is_some() && !state.streaming && !state.should_quit {
                    dispatch_pending_move(&mut state, &mut pending_move, &cmd_tx);
                    urgent = true;
                }
                if !visible {
                    // Nothing to show.
                } else if urgent || last_draw.elapsed() >= STREAM_FRAME_INTERVAL {
                    dirty = true;
                } else {
                    pending_frame.get_or_insert(last_draw + STREAM_FRAME_INTERVAL);
                }
            }
            Some(ev) = shell_ev_rx.recv() => {
                // Bounded drain: a flooding command must not starve the other branches.
                let mut visible = false;
                let mut exited = false;
                let mut next = Some(ev);
                let mut budget = 64;
                while let Some(ev) = next {
                    exited |= matches!(ev, ShellEvent::Exited { .. });
                    visible |= handle_shell_event(&mut state, ev, &cmd_tx);
                    budget -= 1;
                    next = if budget > 0 { shell_ev_rx.try_recv().ok() } else { None };
                }
                if exited {
                    next_proc_poll = Some(Instant::now());
                }
                if exited || (visible && last_draw.elapsed() >= STREAM_FRAME_INTERVAL) {
                    dirty = true;
                } else if visible {
                    pending_frame.get_or_insert(last_draw + STREAM_FRAME_INTERVAL);
                }
            }
            _ = async { inbox_wake.as_ref().expect("guarded by is_some").recv().await },
                if inbox_wake.is_some() => {
                let pending = crate::inbox::pending_count(&live_workdir);
                if pending != state.inbox_pending {
                    state.inbox_pending = pending;
                    dirty = true;
                }
            }
            Some(call) = wake_rx.recv() => {
                handle_wake_bridge_call(&mut state, call);
                dirty = true;
            }
            // One-shot timer for the armed wake; nothing is scheduled while unarmed.
            () = async {
                match state.pending_wake.as_ref().filter(|w| !w.due) {
                    Some(w) => tokio::time::sleep_until(Instant::from_std(w.fire_at)).await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                if let Some(w) = state.pending_wake.as_mut() {
                    w.due = true;
                    dirty = true;
                }
            }
            maybe_call = ws_bridge_rx.recv(), if ws_bridge_open => {
                let Some(call) = maybe_call else {
                    ws_bridge_open = false;
                    continue;
                };
                handle_workspace_bridge_call(
                    &mut state,
                    call,
                    &live_workdir,
                    binary_watch.is_some(),
                    &mut pending_move,
                    &cmd_tx,
                    &cancel_tx,
                );
                dirty = true;
            }
            maybe_tev = async { term_events.as_mut().expect("guarded by is_some").next().await }, if term_open && term_events.is_some() => {
                match maybe_tev {
                    Some(Ok(ev)) => {
                        trim_after_idle_draw = false;
                        // Any interaction (focus, key, mouse, paste, resize) checks for a rebuild.
                        dirty |= maybe_check_new_build(binary_watch.as_ref(), &mut state, &mut last_build_check);
                        // Reconcile a missed wake (e.g. no listener bound) without idle timers.
                        if matches!(ev, Event::FocusGained) {
                            let pending = crate::inbox::pending_count(&live_workdir);
                            if pending != state.inbox_pending {
                                state.inbox_pending = pending;
                                dirty = true;
                            }
                        }
                        dirty |= handle_term_event(&mut state, ev, &cmd_tx, &cancel_tx, &mut all_expanded);
                        if std::mem::take(&mut state.procs_rescan) {
                            next_proc_poll = Some(Instant::now());
                        }
                        if let Some(clear) = state.pending_inbox_cmd.take() {
                            run_inbox_command(&mut state, &live_workdir, clear);
                            dirty = true;
                        }
                        if let Some(shell_cmd) = state.pending_bg_shell_cmd.take() {
                            spawn_shell_job(&mut state, shell_cmd, &live_workdir, &shell_ev_tx, &mut shell_tasks);
                            next_proc_poll = Some(Instant::now());
                            dirty = true;
                        }
                        if let Some(shell_cmd) = state.pending_shell_cmd.take() {
                            // Stop polling the terminal so no keystrokes are stolen from the shell.
                            drop(term_events.take());
                            run_operator_shell(&guard, &mut terminal, &mut state, &shell_cmd, &live_workdir, &cmd_tx)?;
                            // The handoff reset the title and progress: force a re-sync.
                            last_title.clear();
                            last_osc = OscProgressState::Clear;
                            term_events = Some(EventStream::new());
                            // The operator may have backgrounded something from the shell.
                            next_proc_poll = Some(Instant::now());
                            dirty = true;
                        }
                    }
                    Some(Err(_)) => {}
                    None => term_open = false,
                }
            }
            _ = tokio::time::sleep_until(next_proc_poll.unwrap_or(last_draw)),
                if proc_scan.is_none() && next_proc_poll.is_some() => {
                next_proc_poll = None;
                proc_scan = Some(spawn_proc_scan(&mut state, &idle_reaper));
                // Tick the elapsed time in the shell panel.
                dirty |= state.visible_shell_job().is_some_and(|j| j.is_running());
            }
            res = async { proc_scan.as_mut().expect("guarded by is_some").await }, if proc_scan.is_some() => {
                proc_scan = None;
                if let Ok(scan) = res {
                    dirty |= apply_proc_scan(&mut state, scan);
                }
                last_proc_scan = Instant::now();
                // Keep any one-shot rescan requested mid-scan (it may postdate this snapshot).
                let due = proc_poll_interval(&state).map(|d| last_proc_scan + d);
                next_proc_poll = match (next_proc_poll, due) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
            }
            _ = title_spinner.tick(), if state.streaming || state.has_tab_background_work() => {
                // Background procs only animate the OSC tab title; streaming also animates the
                // inline spinner on the input top rule, which needs a redraw.
                state.tick_title_spinner();
                if state.streaming {
                    dirty = true;
                }
            }
            _ = tokio::time::sleep_until(pending_frame.unwrap_or(last_draw)), if pending_frame.is_some() => {
                dirty = true;
            }
            _ = tokio::time::sleep_until(notice_expiry.unwrap_or(last_draw)), if notice_expiry.is_some() => {
                // Drop the expired notice so this timer is not re-armed while idle.
                if state.active_status_notice().is_none() {
                    state.status_notice = None;
                }
                dirty = true;
            }
        }
    }

    stop_shell_jobs(&mut state, &mut shell_ev_rx, shell_tasks, &cmd_tx).await;
    drop(cmd_tx);
    let agent = worker_handle.await;
    drop(guard);
    if state.reload_exit.is_none() {
        // Before `agent` drops: killing its subprocess would reparent (and so hide) the rest.
        crate::procs::terminate_all_descendants(Duration::from_millis(500));
    }
    drop(agent);

    Ok(state.reload_exit.take().unwrap_or(TuiExit::Quit))
}

/// Result of one off-thread subprocess poll (plus an optional queued `/ps` kill).
struct ProcScan {
    procs: Vec<crate::procs::SubprocessInfo>,
    /// Live log tail for `(pid, lines)` of the process viewed in `/ps`.
    tail: Option<(u32, Vec<String>)>,
    killed: Option<(u32, Result<(), String>)>,
    reaped_idle: Vec<crate::procs::ReapedIdle>,
}

/// Run `ps` (and any queued kill or idle reaping) on the blocking pool so the event loop never stalls.
fn spawn_proc_scan(
    state: &mut AppState,
    idle_reaper: &Arc<Mutex<crate::procs::IdleReaper>>,
) -> tokio::task::JoinHandle<ProcScan> {
    let tail = match &state.overlay {
        Overlay::Procs(m) => m
            .tail_path(&state.subprocesses)
            .zip(m.selected_pid)
            .map(|(path, pid)| (pid, path)),
        _ => None,
    };
    let kill = state.pending_kill.take();
    let idle_reaper = Arc::clone(idle_reaper);
    tokio::task::spawn_blocking(move || {
        let killed = kill.map(|pid| {
            let res = crate::procs::terminate_process(pid).map_err(|e| e.to_string());
            (pid, res)
        });
        // Before the scan, so that reaped processes are no longer listed.
        let reaped_idle = {
            let mut reaper = idle_reaper.lock().unwrap_or_else(|e| e.into_inner());
            if reaper.is_enabled() { reaper.tick(std::process::id()) } else { Vec::new() }
        };
        let procs = crate::procs::scan_descendants(std::process::id());
        let tail = tail.map(|(pid, path)| {
            let lines =
                crate::procs::read_log_tail(&path, PROC_LOG_TAIL_LINES, PROC_LOG_TAIL_BYTES);
            (pid, lines)
        });
        ProcScan {
            procs,
            tail,
            killed,
            reaped_idle,
        }
    })
}

/// Apply a finished poll; returns whether the screen needs a redraw.
fn apply_proc_scan(state: &mut AppState, scan: ProcScan) -> bool {
    let mut dirty = false;
    if let Some((pid, res)) = scan.killed {
        match res {
            Ok(()) => state.set_status_notice(format!("Sent SIGTERM to PID {pid}")),
            Err(e) => state.set_status_notice(format!("kill PID {pid} failed: {e}")),
        }
        dirty = true;
    }
    for r in &scan.reaped_idle {
        state.push_notice(
            format!(
                "[procs] reaped idle {} (pid {}, idle {})",
                r.label,
                r.pid,
                crate::procs::format_elapsed(r.idle_secs)
            ),
            false,
        );
        dirty = true;
    }
    dirty |= state.set_subprocesses(scan.procs);
    if let (Some((pid, lines)), Overlay::Procs(m)) = (scan.tail, &mut state.overlay)
        && !m.exited
        && m.selected_pid == Some(pid)
        && m.log_lines != lines
    {
        m.log_lines = lines;
        dirty = true;
    }
    dirty
}

/// Sync the terminal tab title (`OSC 0`) and progress indicator (`OSC 9;4`) only when their
/// state actually changed. Never triggers a screen redraw.
fn sync_terminal_indicators(state: &AppState, last_title: &mut String, last_osc: &mut OscProgressState) {
    let mut out = io::stdout();
    let mut wrote = false;
    let title = state.terminal_title();
    if title != *last_title {
        let _ = execute!(out, SetTitle(&title));
        *last_title = title;
        wrote = true;
    }
    let osc = state.osc_progress();
    if osc != *last_osc {
        let _ = io::Write::write_all(&mut out, osc.sequence());
        *last_osc = osc;
        wrote = true;
    }
    if wrote {
        let _ = io::Write::flush(&mut out);
    }
}

/// Answer a `zoe wake` bridge call, committing the state change only if delivering the reply
/// succeeds so a timed-out caller never leaves an unacknowledged wake armed or cancelled.
fn handle_wake_bridge_call(state: &mut AppState, call: WakeBridgeCall) {
    if call.reply.is_closed() {
        return;
    }
    match state.prepare_wake_request(call.req) {
        Ok((next_wake, resp)) => {
            if call.reply.send(Ok(resp)).is_ok() {
                state.pending_wake = next_wake;
            }
        }
        Err(err) => {
            let _ = call.reply.send(Err(err));
        }
    }
}

/// Start the due self-wake's turn if the TUI is ready for it; returns whether it did.
fn dispatch_due_wake(
    state: &mut AppState,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
    cancel_tx: &tokio::sync::watch::Sender<bool>,
) -> bool {
    let Some(prompt) = state.take_ready_wake() else {
        return false;
    };
    state.push_user_turn(prompt.clone());
    let _ = cancel_tx.send(false);
    state.cancelling = false;
    let _ = cmd_tx.send(WorkerCmd::SendTurn(prompt));
    true
}

/// Validate an agent's `zoe workspace rename|switch` request at once and answer the bridge.
/// An accepted move is deferred until the in-flight turn ends (it is cancelled so the agent
/// stops promptly), keeping the worker - which owns the `Agent` - free of any lock-step wait.
fn handle_workspace_bridge_call(
    state: &mut AppState,
    call: WorkspaceBridgeCall,
    workdir: &Path,
    can_reload: bool,
    pending_move: &mut Option<PendingWorkspaceMove>,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
    cancel_tx: &tokio::sync::watch::Sender<bool>,
) {
    let WorkspaceBridgeCall { req, reply } = call;
    if reply.is_closed() {
        return;
    }
    let checked = if !can_reload {
        Err("cannot determine zoe's executable path for an in-place reload".to_string())
    } else if pending_move.is_some()
        || state.workspace_move_in_flight
        || state.reload_exit.is_some()
    {
        Err("a workspace move or reload is already in progress".to_string())
    } else {
        match req.action {
            WorkspaceAction::Rename => {
                workspace::validate_rename(workdir, &req.target, &state.session_id)
            }
            WorkspaceAction::Switch => workspace::validate_switch(workdir, &req.target),
        }
        .map_err(|e| format!("{e:#}"))
    };
    let new_workdir = match checked {
        Ok(p) => p,
        Err(msg) => {
            let _ = reply.send(Err(msg));
            return;
        }
    };
    let verb = req.action.past_tense();
    let message = format!(
        "[zoe] workspace move accepted ({verb} -> {}). This turn ends now; zoe will perform the \
         move and reload there automatically. Do not run further commands.",
        new_workdir.display()
    );
    // If the bridge caller already timed out and dropped `reply`, discard the request rather
    // than performing an unacknowledged move.
    if reply
        .send(Ok(WorkspaceBridgeResponse {
            ok: true,
            new_workdir: new_workdir.display().to_string(),
            message,
        }))
        .is_err()
    {
        return;
    }
    state.push_notice(
        format!(
            "[workspace] agent requested: {verb} to {} (reloading after this turn)",
            new_workdir.display()
        ),
        false,
    );
    *pending_move = Some(PendingWorkspaceMove {
        action: req.action,
        target: req.target,
        new_workdir,
    });
    if state.streaming {
        if state.begin_cancel() {
            let _ = cancel_tx.send(true);
        }
    } else {
        dispatch_pending_move(state, pending_move, cmd_tx);
    }
}

/// Enter while a turn streams: queue a plain prompt as a follow-up. Commands are refused
/// (and kept in the prompt bar) because they could race the running turn.
/// Poll cadence of Observe Mode (headless stream tail and lock probe).
const OBSERVE_POLL_INTERVAL: Duration = Duration::from_millis(80);

/// Observe Mode: render a running headless `zoe hook --run` worker live and read-only. Never
/// writes the session or touches snapshots; Esc asks the worker to stop, and typed prompts are
/// queued for the interactive TUI that takes over once the worker exits.
pub async fn run_observe_tui(
    workdir: &Path,
    initial_meta: crate::inbox::HeadlessMeta,
) -> Result<ObserveExit> {
    use crate::inbox::{HeadlessStreamEvent, HeadlessStreamReader};

    // Read the stream before the session: the worker persists a turn before it reports
    // `TurnDone`, so finished turns are always already in the session we load next.
    let mut reader = HeadlessStreamReader::new(workdir);
    let backlog = reader.read_new();
    let session = crate::session::Session::open_latest(&workdir.join(".zoe").join("sessions"))
        .ok()
        .flatten();
    let (model, session_id, mut timeline) = match &session {
        Some(s) => (
            s.last_model().map_or_else(|| "headless".to_string(), |m| m.model.clone()),
            s.id().to_string(),
            s.timeline(),
        ),
        None => ("headless".to_string(), "headless".to_string(), Vec::new()),
    };
    let replay = in_flight_turn(&backlog);
    if let Some(HeadlessStreamEvent::Prompt { text }) = replay.first() {
        cut_timeline_at_prompt(&mut timeline, text);
    }
    let sandbox_active = cfg!(target_os = "macos") || cfg!(target_os = "linux");
    let mut state = AppState::new(
        model,
        session_id,
        workdir.display().to_string(),
        0,
        sandbox_active,
        &timeline,
    );
    if let Some(s) = &session {
        state.seed_prompt_history(s.all_user_prompts());
        state.attach_session_store(
            s.sessions_dir().map(Path::to_path_buf),
            s.parent_session_id().map(str::to_string),
        );
        state.profile = s
            .last_model()
            .and_then(|m| m.profile.as_deref())
            .map(|p| p.split('/').next().unwrap_or(p).to_string())
            .unwrap_or_default();
    }
    state.observing_headless = Some(initial_meta);
    for ev in replay.iter().cloned() {
        apply_headless_event(&mut state, ev);
    }
    state.streaming = true;

    let guard = TerminalGuard::enter()?;
    let mut terminal = Terminal::new(CrosstermBackend::new(io::stdout()))?;
    terminal.clear()?;
    let mut term_events = EventStream::new();
    let mut poll = tokio::time::interval(OBSERVE_POLL_INTERVAL);
    poll.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut title_spinner = tokio::time::interval(TITLE_SPINNER_INTERVAL);
    title_spinner.set_missed_tick_behavior(MissedTickBehavior::Skip);
    // No worker here: commands the shared key handler would send go nowhere.
    let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel::<WorkerCmd>();
    let (cancel_tx, _cancel_rx) = tokio::sync::watch::channel(false);
    let mut all_expanded = false;
    let mut last_title = String::new();
    let mut last_osc = OscProgressState::Clear;
    let mut dirty = true;
    // Consecutive polls that found the lock free: hand over only after two, so a worker that
    // briefly releases and re-takes it (to pick up a late event) is not mistaken for gone.
    let mut released_polls = 0u8;

    loop {
        sync_terminal_indicators(&state, &mut last_title, &mut last_osc);
        if dirty {
            terminal.draw(|f| render::draw(f, &mut state))?;
            dirty = false;
        }
        if state.should_quit {
            return Ok(ObserveExit::Quit);
        }
        tokio::select! {
            _ = poll.tick() => {
                for ev in reader.read_new() {
                    apply_headless_event(&mut state, ev);
                    dirty = true;
                }
                // Between turns too: Enter must keep queueing while the worker owns the session.
                state.streaming = true;
                match crate::inbox::probe_headless(workdir) {
                    Some(meta) => {
                        released_polls = 0;
                        if state.observing_headless.as_ref() != Some(&meta) {
                            state.observing_headless = Some(meta);
                            dirty = true;
                        }
                    }
                    None => {
                        released_polls += 1;
                        if released_polls >= 2 {
                            // Anything written between the last poll and the worker's exit is
                            // in the session the interactive TUI resumes; drain for completeness.
                            let _ = reader.read_new();
                            drop(terminal);
                            drop(guard);
                            return Ok(ObserveExit::Handover {
                                queued_prompts: std::mem::take(&mut state.queued_prompts),
                                draft_input: std::mem::take(&mut state.input),
                            });
                        }
                    }
                }
            }
            maybe_ev = term_events.next() => {
                let ev = match maybe_ev {
                    Some(Ok(ev)) => ev,
                    Some(Err(_)) => continue,
                    None => return Ok(ObserveExit::Quit),
                };
                if let Event::Key(key) = &ev
                    && key.kind != KeyEventKind::Release
                {
                    if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
                        return Ok(ObserveExit::Quit);
                    }
                    if key.code == KeyCode::Esc
                        && state.focus == FocusMode::Input
                        && matches!(state.overlay, Overlay::None)
                    {
                        stop_headless_worker(&mut state);
                        dirty = true;
                        continue;
                    }
                }
                dirty |= handle_term_event(&mut state, ev, &cmd_tx, &cancel_tx, &mut all_expanded);
                // Shell jobs, inbox commands, and subprocess scans need a live worker.
                state.pending_shell_cmd = None;
                state.pending_bg_shell_cmd = None;
                state.pending_inbox_cmd = None;
                state.procs_rescan = false;
                // The worker owns the session until it exits: keep Enter queueing prompts.
                state.streaming = true;
            }
            _ = title_spinner.tick() => {
                state.tick_title_spinner();
                dirty = true;
            }
        }
    }
}

/// Events of the headless turn still running at the end of `backlog` (from its `Prompt`), or
/// nothing when every turn has finished (and so is already in the session).
fn in_flight_turn(backlog: &[crate::inbox::HeadlessStreamEvent]) -> &[crate::inbox::HeadlessStreamEvent] {
    use crate::inbox::HeadlessStreamEvent as Hs;
    match backlog.iter().rposition(|e| matches!(e, Hs::Prompt { .. })) {
        Some(i) if !backlog[i..].iter().any(|e| matches!(e, Hs::TurnDone | Hs::TurnError { .. })) => {
            &backlog[i..]
        }
        _ => &[],
    }
}

/// Drop the in-flight turn (its last prompt and everything after) from a session timeline, so
/// replaying the turn from the stream does not show it twice.
fn cut_timeline_at_prompt(timeline: &mut Vec<TimelineEntry>, prompt: &str) {
    let is_prompt = |e: &TimelineEntry| {
        matches!(e, TimelineEntry::Message { message, .. }
            if message.role == crate::session::Role::User
                && message.text_summary().trim() == prompt.trim())
    };
    if let Some(i) = timeline.iter().rposition(is_prompt) {
        timeline.truncate(i);
    }
}

/// Render one headless stream event like the matching live agent event.
fn apply_headless_event(state: &mut AppState, ev: crate::inbox::HeadlessStreamEvent) {
    use crate::inbox::HeadlessStreamEvent as Hs;
    match ev {
        Hs::Prompt { text } => {
            state.push_user_turn(text);
            // The operator is here to watch this turn: show a hook's output as it streams.
            if let Some(prompt) = state.blocks.last_mut() {
                prompt.set_expanded(true);
            }
        }
        Hs::ThinkingDelta { text } => state.apply_agent_event(AgentEvent::ThinkingDelta(text)),
        Hs::TextDelta { text } => state.apply_agent_event(AgentEvent::TextDelta(text)),
        Hs::ToolStart { id, name, summary, input } => {
            let input = serde_json::from_str(&input).unwrap_or(serde_json::Value::String(input));
            state.apply_agent_event(AgentEvent::ToolStart { id, name, summary, input });
        }
        Hs::ToolEnd { id, name, output, is_error } => state.apply_agent_event(AgentEvent::ToolDone {
            id,
            name,
            is_error,
            output,
            snapshot_step: None,
            diff_summary: None,
        }),
        Hs::Notice { text, is_error } => state.push_notice(text, is_error),
        Hs::TurnDone => state.stop_streaming(),
        Hs::TurnError { message } => {
            state.fail_streaming();
            state.push_notice(format!("[error] {message}"), true);
        }
    }
}

/// Esc in Observe Mode: ask the headless worker to stop (SIGTERM cancels its turn gracefully).
fn stop_headless_worker(state: &mut AppState) {
    let pid = state.observing_headless.as_ref().map_or(0, |m| m.pid);
    if pid == 0 || pid == std::process::id() {
        state.set_status_notice("headless hook PID unknown; cannot stop it from here");
        return;
    }
    // SAFETY: `kill` with a plain PID read from the worker's lock metadata.
    if unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) } == 0 {
        state.cancelling = true;
        state.set_status_notice(format!("stopping headless hook (PID {pid})…"));
    } else {
        state.set_status_notice(format!(
            "failed to stop headless hook (PID {pid}): {}",
            io::Error::last_os_error()
        ));
    }
}

fn queue_streaming_input(state: &mut AppState) {
    if state.auto_reload_in_flight && !matches!(state.input.trim(), "/quit" | "/exit") {
        state.set_status_notice("reloading into the new build...");
        return;
    }
    let raw = state.take_input();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    if trimmed == "/quit" || trimmed == "/exit" {
        state.should_quit = true;
        return;
    }
    if trimmed.starts_with('/') || trimmed.starts_with('!') {
        state.set_status_notice("finish or Esc current turn before running commands".to_string());
        state.input = raw;
        state.cursor_byte = state.input.len();
        return;
    }
    state.enqueue_prompt(trimmed.to_string());
}

/// Hand an accepted workspace move to the worker once nothing else is in flight.
fn dispatch_pending_move(
    state: &mut AppState,
    pending_move: &mut Option<PendingWorkspaceMove>,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
) {
    let Some(mv) = pending_move.take() else {
        return;
    };
    state.workspace_move_in_flight = true;
    let verb = mv.action.past_tense();
    state.streaming = true;
    state.set_status_notice(format!("moving workspace to {}...", mv.new_workdir.display()));
    let _ = cmd_tx.send(WorkerCmd::WorkspaceMove {
        action: mv.action,
        target: mv.target,
        continue_prompt: Some(format!(
            "[harness] Workspace {verb} to {}. Continue completing the operator's request.",
            mv.new_workdir.display()
        )),
    });
}

fn handle_worker_event(
    state: &mut AppState,
    ev: WorkerEvent,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
) {
    match ev {
        WorkerEvent::Agent(aev) => {
            state.hibernated = false;
            state.apply_agent_event(aev);
        }
        WorkerEvent::TurnCancelled => state.turn_cancelled(),
        WorkerEvent::TurnError(err) => {
            state.fail_streaming();
            state.push_notice(format!("[error] {err}"), true);
        }
        WorkerEvent::Timeline {
            snaps,
            current_step,
        } => {
            let modal = RewindModal::from_snapshots(&snaps, current_step);
            if let Some(step) = modal.selected_step() {
                let _ = cmd_tx.send(WorkerCmd::LoadDiff {
                    from: step.saturating_sub(1),
                    to: step,
                    bytes: modal.byte_mode,
                });
            }
            state.overlay = Overlay::Rewind(modal);
        }
        WorkerEvent::Diff(res) => {
            if let Overlay::Rewind(ref mut modal) = state.overlay {
                match res {
                    Ok(diffs) => modal.set_diffs(&diffs),
                    Err(e) => modal.diff_lines = vec![format!("diff error: {e}")],
                }
            } else {
                state.set_rewind_diff(res);
            }
        }
        WorkerEvent::Rewound(res) => {
            state.overlay = Overlay::None;
            match res {
                Ok(rep) => state.push_notice(
                    format!(
                        "[rewind] restored workspace to step #{} (restored={}, removed={}, {}ms)",
                        rep.target_step, rep.restored, rep.removed, rep.duration_ms
                    ),
                    false,
                ),
                Err(e) => state.push_notice(format!("[rewind error] {e}"), true),
            }
        }
        WorkerEvent::RewindView { view, select } => {
            state.pending_rewind = false;
            match select {
                None => state.enter_rewind(*view),
                Some(id) => state.preview_branch(*view, id),
            }
        }
        WorkerEvent::RewindViewUnavailable => state.pending_rewind = false,
        WorkerEvent::CheckedOut(res) => match res {
            Ok(out) => {
                state.stop_streaming();
                state.apply_checked_out(*out);
            }
            Err(e) => {
                state.fail_streaming();
                state.push_notice(format!("[rewind error] {e}"), true);
            }
        },
        WorkerEvent::Notice { text, is_error } => state.push_notice(text, is_error),
        WorkerEvent::ModelPicker(entries) => {
            if entries.is_empty() {
                state.push_notice("[model] no profiles configured", true);
            } else {
                state.slash_models = slash_model_options(&entries);
                state.overlay =
                    Overlay::ModelPicker(ModelPickerModal::new(entries, state.effort.as_deref()));
            }
        }
        WorkerEvent::ModelSwitched {
            profile,
            model,
            effort,
            notice,
        } => {
            state.profile = profile;
            state.model = model;
            state.effort = effort;
            state.quota_info = None;
            state.push_notice(notice, false);
        }
        WorkerEvent::ReviewDone(res) => {
            if res.is_err() {
                state.fail_streaming();
            } else {
                state.stop_streaming();
            }
            match res {
                Ok((label, review)) => {
                    // The recorded note extended the conversation from its head.
                    state.ahead_turns = 0;
                    state.push_notice(
                        format!("[review via {label}] (recorded for the main model to adjudicate next turn)"),
                        false,
                    );
                    state.blocks.push(state::Block::Assistant { text: review });
                }
                Err(e) => state.push_notice(format!("[review error] {e}"), true),
            }
        }
        WorkerEvent::ContextCleared { res, blank } => {
            if res.is_err() {
                state.fail_streaming();
            } else {
                state.stop_streaming();
            }
            match res {
                Ok(brief) => {
                    let note = if brief.is_some() {
                        "fresh context with brief + recent conversation (Ctrl+O to view handoff)"
                    } else {
                        "context cleared"
                    };
                    state.reset_wake();
                    state.push_clear(brief, blank);
                    state.set_status_notice(note);
                }
                Err(e) => state.push_notice(format!("[clear error] {e}"), true),
            }
        }
        WorkerEvent::AutoCleared(handoff) => state.push_auto_clear(handoff),
        WorkerEvent::ContextEstimate(est) => state.estimated_input_tokens = est,
        WorkerEvent::SessionChanged { session_id } => state.session_rolled_over(session_id),
        WorkerEvent::Hibernated { .. } => {
            state.hibernated = true;
            state.trim_idle_caches();
        }
        WorkerEvent::Brief(res) => {
            if res.is_err() {
                state.fail_streaming();
            } else {
                state.stop_streaming();
            }
            match res {
                Ok(Some((text, generated))) => state.push_notice(
                    format!(
                        "[brief] .zoe/brief.md ({} chars{})\n{text}",
                        text.chars().count(),
                        if generated { ", generated from current context" } else { "" }
                    ),
                    false,
                ),
                Ok(None) => state.push_notice(
                    "[brief] no .zoe/brief.md yet (it is written after your next turn)",
                    false,
                ),
                Err(e) => state.push_notice(format!("[brief error] {e}"), true),
            }
        }
        WorkerEvent::BriefStatus(msg) => state.set_status_notice(msg),
        WorkerEvent::Compacted(res) => {
            if res.is_err() {
                state.fail_streaming();
            } else {
                state.stop_streaming();
            }
            match res {
                Ok(summary) => {
                    state.push_boundary(BoundaryKind::Compact, Some(summary));
                    state.set_status_notice("context compacted (Ctrl+O to view summary)");
                }
                Err(e) => state.push_notice(format!("[compact error] {e}"), true),
            }
        }
        WorkerEvent::Keepwarm(ks, usage, note) => {
            state.keepwarm = ks;
            if let Some(u) = usage.filter(|u| u.input_tokens > 0) {
                state.last_input_tokens = u.input_tokens;
                state.last_cached_tokens = u.cached_tokens;
            }
            if let Some(msg) = note {
                state.push_notice(msg, false);
            }
        }
        WorkerEvent::QuotaUpdated {
            header,
            detail,
            is_error,
        } => {
            if let Some(h) = header {
                state.quota_info = h;
            }
            if let Some(msg) = detail {
                state.push_notice(msg, is_error);
            }
        }
        WorkerEvent::ReloadReady {
            workdir,
            session_id,
            continue_prompt,
        } => {
            state.stop_streaming();
            state.reload_exit = Some(TuiExit::Reload {
                workdir,
                session_id,
                continue_prompt,
            });
            state.should_quit = true;
        }
        WorkerEvent::WorkspaceFailed(err) => {
            state.workspace_move_in_flight = false;
            state.fail_streaming();
            state.push_notice(format!("[workspace error] {err}"), true);
        }
        WorkerEvent::ReloadFailed { err, fallback_prompt: None } => {
            state.fail_streaming();
            state.push_notice(format!("[reload error] {err}"), true);
        }
        WorkerEvent::ReloadFailed { err, fallback_prompt: Some(prompt) } => {
            state.auto_reload_in_flight = false;
            if state.cancelling {
                // The event loop hands the front of the queue back to the input after a cancel.
                state.queued_prompts.push_front(prompt);
                state.turn_cancelled();
            } else {
                state.push_notice(format!("[auto-reload skipped: {err}]"), true);
                state.push_human_turn(prompt.clone());
                let _ = cmd_tx.send(WorkerCmd::SendTurn(prompt));
            }
        }
    }
}

/// Switch to the sibling branch behind a clicked `◀` / `▶`.
fn click_branch(
    state: &mut AppState,
    badge: state::BranchBadge,
    delta: isize,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
) {
    let edge = if delta < 0 { 1 } else { badge.total };
    if state.streaming {
        state.set_status_notice("finish or cancel the current turn before switching branches");
    } else if badge.index == edge {
        state.set_status_notice("no more branches in that direction");
    } else {
        state.streaming = true;
        state.set_status_notice("switching branch...");
        let _ = cmd_tx.send(WorkerCmd::SwitchBranch {
            user_node_id: badge.user_node_id,
            delta,
        });
    }
}

/// Open the `/ps` overlay and request an immediate re-scan.
fn open_procs_modal(state: &mut AppState) {
    state.overlay = Overlay::Procs(ProcsModal::new(&state.subprocesses));
    state.procs_rescan = true;
}

/// Apply a terminal event; returns whether the screen needs a redraw.
fn handle_term_event(
    state: &mut AppState,
    ev: Event,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
    cancel_tx: &tokio::sync::watch::Sender<bool>,
    all_expanded: &mut bool,
) -> bool {
    match ev {
        // Hover motion (any-event mouse tracking) changes nothing on screen.
        Event::Mouse(m) if m.kind == MouseEventKind::Moved => return false,
        Event::FocusGained => {
            state.mark_seen();
            let _ = cmd_tx.send(WorkerCmd::SetFocused(true));
            return false;
        }
        Event::FocusLost => {
            state.tab_focused = false;
            let _ = cmd_tx.send(WorkerCmd::SetFocused(false));
            return false;
        }
        _ => {
            // Any direct input proves the operator is looking at this tab, even on terminals
            // that omit FocusGained.
            if matches!(
                ev,
                Event::Key(_)
                    | Event::Paste(_)
                    | Event::Mouse(crossterm::event::MouseEvent {
                        kind: MouseEventKind::Down(_),
                        ..
                    })
            ) {
                state.mark_seen();
            }
        }
    }
    match ev {
        Event::Mouse(m) if state.rewind.is_some() && matches!(state.overlay, Overlay::None) => {
            match m.kind {
                MouseEventKind::ScrollUp => state.rewind_scroll(-3),
                MouseEventKind::ScrollDown => state.rewind_scroll(3),
                _ => {}
            }
        }
        Event::Mouse(m) => match m.kind {
            MouseEventKind::ScrollUp => {
                state.clear_selection();
                match &mut state.overlay {
                    Overlay::Rewind(r) => r.diff_scroll = r.diff_scroll.saturating_sub(3),
                    Overlay::Shell(m) => m.scroll_by(-3),
                    Overlay::Procs(m) => m.scroll_by(-3),
                    _ => {
                        let over_input = matches!(state.overlay, Overlay::None)
                            && state.last_input_top_row > 0
                            && (m.row as usize) >= state.last_input_top_row;
                        if !(over_input && state.scroll_input_by(-1)) {
                            state.scroll_by(-3);
                        }
                    }
                }
            }
            MouseEventKind::ScrollDown => {
                state.clear_selection();
                match &mut state.overlay {
                    Overlay::Rewind(r) => {
                        r.diff_scroll =
                            (r.diff_scroll + 3).min(r.diff_lines.len().saturating_sub(1))
                    }
                    Overlay::Shell(m) => m.scroll_by(3),
                    Overlay::Procs(m) => m.scroll_by(3),
                    _ => {
                        let over_input = matches!(state.overlay, Overlay::None)
                            && state.last_input_top_row > 0
                            && (m.row as usize) >= state.last_input_top_row;
                        if !(over_input && state.scroll_input_by(1)) {
                            state.scroll_by(3);
                        }
                    }
                }
            }
            MouseEventKind::ScrollLeft | MouseEventKind::ScrollRight => {
                let target = state
                    .swipe_code_target(m.row as usize)
                    .filter(|_| matches!(state.overlay, Overlay::None));
                let left = m.kind == MouseEventKind::ScrollLeft;
                if let Some(id) = target
                    && (!left || state.code_pan_x.contains_key(&id))
                {
                    state.pan_code(id, if left { -CODE_PAN_COLS } else { CODE_PAN_COLS });
                    state.clear_selection();
                }
            }
            MouseEventKind::Down(MouseButton::Left)
                if matches!(
                    state.overlay,
                    Overlay::None | Overlay::Procs(_) | Overlay::Shell(_)
                ) =>
            {
                let row = m.row as usize;
                if row < state.visible_row_texts.len() {
                    state.selection_anchor = Some((row, m.column));
                    state.selection_head = Some((row, m.column));
                } else {
                    state.clear_selection();
                }
            }
            MouseEventKind::Drag(MouseButton::Left)
                if matches!(
                    state.overlay,
                    Overlay::None | Overlay::Procs(_) | Overlay::Shell(_)
                ) =>
            {
                if state.selection_anchor.is_some() && !state.visible_row_texts.is_empty() {
                    let row = (m.row as usize).min(state.visible_row_texts.len() - 1);
                    state.selection_head = Some((row, m.column));
                }
            }
            MouseEventKind::Up(MouseButton::Left)
                if matches!(state.overlay, Overlay::Procs(_) | Overlay::Shell(_)) =>
            {
                if let Some((anchor_row, anchor_col)) = state.selection_anchor {
                    if state.selection_head != state.selection_anchor {
                        if let Some(selected) = state.extract_selected_text() {
                            let chars = selected.chars().count();
                            let label = match clip::copy(&selected, &mut io::stdout()) {
                                clip::Copied::Local => format!("copied {chars} chars"),
                                clip::Copied::Osc52 => format!("sent {chars} chars to clipboard"),
                            };
                            state.set_status_notice(label);
                        }
                    } else if matches!(state.overlay, Overlay::Shell(_)) {
                        state.shell_click(anchor_row, anchor_col);
                    } else {
                        state.procs_click(anchor_row, anchor_col);
                    }
                    state.clear_selection();
                }
            }
            MouseEventKind::Up(MouseButton::Left) if matches!(state.overlay, Overlay::None) => {
                if let Some((anchor_row, anchor_col)) = state.selection_anchor {
                    let on_pill = |row: usize, col: u16| {
                        state
                            .procs_pill_span
                            .is_some_and(|(r, c0, c1)| r == row && (c0..=c1).contains(&col))
                    };
                    let clicked_pill = state.selection_head == state.selection_anchor
                        && on_pill(anchor_row, anchor_col);
                    let clicked_branch = state
                        .visible_badges
                        .iter()
                        .find(|&&(row, _)| row == anchor_row)
                        .map(|&(_, b)| b)
                        .filter(|_| state.selection_head == state.selection_anchor)
                        .and_then(|b| b.hit(anchor_col).map(|delta| (b, delta)));
                    let clicked_jump_bottom = state.selection_head == state.selection_anchor
                        && state.jump_bottom_span.is_some_and(|(r, c0, c1)| {
                            r == anchor_row && (c0..=c1).contains(&anchor_col)
                        });
                    if clicked_pill {
                        open_procs_modal(state);
                    } else if clicked_jump_bottom {
                        state.jump_bottom();
                    } else if let Some((badge, delta)) = clicked_branch {
                        click_branch(state, badge, delta, cmd_tx);
                    } else if let Some(selected) = state.extract_selected_text() {
                        let chars = selected.chars().count();
                        let res = clip::copy(&selected, &mut io::stdout());
                        let label = match res {
                            clip::Copied::Local => format!("copied {chars} chars"),
                            clip::Copied::Osc52 => format!("sent {chars} chars to clipboard"),
                        };
                        state.set_status_notice(label);
                    } else if let Some(payload) = state
                        .visible_row_meta
                        .get(anchor_row)
                        .filter(|m| {
                            m.run_col_range
                                .is_some_and(|(c0, c1)| (c0..=c1).contains(&anchor_col))
                        })
                        .and_then(|m| m.copy_payload.clone())
                    {
                        // `[run]` only prefills; the operator reviews and presses Enter.
                        state.prefill_input(format!("! {}", payload.trim()));
                        state.set_status_notice(
                            "prefilled ! command — review and press Enter to run",
                        );
                    } else if let Some(id) = state
                        .visible_row_meta
                        .get(anchor_row)
                        .filter(|m| {
                            m.view_col_range
                                .is_some_and(|(c0, c1)| (c0..=c1).contains(&anchor_col))
                        })
                        .and_then(|m| m.code_block_id)
                    {
                        if state.toggle_code_wide(id) {
                            if state.code_pan_x.contains_key(&id) {
                                // Focus the unwrapped block so `←`/`→` immediately pan it.
                                state.focus = FocusMode::Browse;
                                state.selected_block = None;
                                state.selected_code = Some(id);
                            } else if state.focus == FocusMode::Browse
                                && state.selected_code == Some(id)
                            {
                                state.focus = FocusMode::Input;
                            }
                        }
                    } else if let Some(payload) = state
                        .visible_row_meta
                        .get(anchor_row)
                        .and_then(|m| m.copy_payload.clone())
                    {
                        // Single click on a code/math block header or prompt `[copy]` copies verbatim.
                        let kind = if state.last_input_top_row > 0
                            && anchor_row == state.last_input_top_row
                        {
                            "prompt"
                        } else if state
                            .visible_row_texts
                            .get(anchor_row)
                            .is_some_and(|l| l.starts_with("┌─ math"))
                        {
                            "LaTeX"
                        } else {
                            "code block"
                        };
                        let chars = payload.chars().count();
                        let res = clip::copy(&payload, &mut io::stdout());
                        let label = match res {
                            clip::Copied::Local => format!("copied {kind} ({chars} chars)"),
                            clip::Copied::Osc52 => format!("sent {kind} ({chars} chars) to clipboard"),
                        };
                        state.set_status_notice(label);
                    } else if let Some((_, user_idx)) =
                        state.visible_seam.filter(|&(row, _)| row == anchor_row)
                    {
                        // Clicking the held-prompt seam (`⋮ N rows`) jumps back to that prompt.
                        state.scroll_to_block(user_idx);
                    } else if let Some(Some(block_idx)) =
                        state.visible_row_blocks.get(anchor_row).copied()
                    {
                        // Single click without dragging toggles collapsible thinking/tool blocks
                        // (or loads earlier history from the `LoadEarlier` banner, or opens a
                        // shell job's output panel).
                        state.toggle_block_at(block_idx);
                    } else {
                        // Single click inside the prompt box focuses it and positions the cursor.
                        state.click_input_at(anchor_row, anchor_col);
                    }
                    state.clear_selection();
                }
            }
            _ => {}
        },
        Event::Paste(text) => {
            if matches!(state.overlay, Overlay::None) && state.rewind.is_none() {
                state.clear_selection();
                state.focus = FocusMode::Input;
                state.paste_text(&text);
            }
        }
        Event::Key(key) => {
            state.clear_selection();
            handle_key(state, key, cmd_tx, cancel_tx, all_expanded);
        }
        _ => {}
    }
    true
}

/// Normalize Ctrl/Alt ASCII letter shortcuts to lowercase so CapsLock or
/// Shift+Ctrl (e.g. `Ctrl+Shift+R` under Kitty keyboard protocol) triggers the
/// same binding as `Ctrl+r`, without affecting normal uppercase text entry.
fn normalize_shortcut_key(mut key: KeyEvent) -> KeyEvent {
    if key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
        && let KeyCode::Char(c) = key.code
        && c.is_ascii_uppercase()
    {
        key.code = KeyCode::Char(c.to_ascii_lowercase());
    }
    key
}

/// Fold uppercase ASCII letters to lowercase for non-typing command overlays
/// where uppercase has no distinct binding (keeps CapsLock from breaking nav).
fn fold_ascii_key(code: KeyCode) -> KeyCode {
    match code {
        KeyCode::Char(c) if c.is_ascii_uppercase() => KeyCode::Char(c.to_ascii_lowercase()),
        other => other,
    }
}

fn handle_key(
    state: &mut AppState,
    key: KeyEvent,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
    cancel_tx: &tokio::sync::watch::Sender<bool>,
    all_expanded: &mut bool,
) {
    if key.kind == KeyEventKind::Release {
        return;
    }
    let key = normalize_shortcut_key(key);

    // In a shell panel Ctrl+C stops that job (and never quits zoe, even if it just exited);
    // in both terminal-style panels Ctrl+D / Ctrl+U scroll half a page instead of quitting.
    let ctrl_char = match key.code {
        KeyCode::Char(c) if key.modifiers.contains(KeyModifiers::CONTROL) => Some(c),
        _ => None,
    };
    match (&state.overlay, ctrl_char) {
        (Overlay::Shell(_), Some('c' | 'd' | 'u')) => {
            handle_shell_key(state, key);
            return;
        }
        (Overlay::Procs(_), Some('d' | 'u')) => {
            handle_procs_key(state, key);
            return;
        }
        _ => {}
    }

    // Ctrl+C: first press interrupts an in-flight turn, otherwise (or again) quits.
    // Ctrl+D always quits.
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        match key.code {
            KeyCode::Char('c') => {
                if state.begin_cancel() {
                    let _ = cancel_tx.send(true);
                } else {
                    state.should_quit = true;
                }
                return;
            }
            KeyCode::Char('d') => {
                state.should_quit = true;
                return;
            }
            _ => {}
        }
    }

    // 1. Active Rewind Modal
    if let Overlay::Rewind(ref mut modal) = state.overlay {
        match fold_ascii_key(key.code) {
            KeyCode::Esc | KeyCode::Char('q') => {
                state.overlay = Overlay::None;
            }
            KeyCode::Up | KeyCode::Char('k') => {
                if modal.selected > 0 {
                    modal.selected -= 1;
                    request_modal_diff(modal, cmd_tx);
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if modal.selected + 1 < modal.steps.len() {
                    modal.selected += 1;
                    request_modal_diff(modal, cmd_tx);
                }
            }
            KeyCode::Char('b') => {
                modal.byte_mode = !modal.byte_mode;
                request_modal_diff(modal, cmd_tx);
            }
            KeyCode::PageUp => {
                modal.diff_scroll = modal.diff_scroll.saturating_sub(10);
            }
            KeyCode::PageDown => {
                modal.diff_scroll =
                    (modal.diff_scroll + 10).min(modal.diff_lines.len().saturating_sub(1));
            }
            KeyCode::Enter => {
                if let Some(step) = modal.selected_step() {
                    let _ = cmd_tx.send(WorkerCmd::Rewind(step));
                }
            }
            _ => {}
        }
        return;
    }

    // 1b. Active Model Picker Modal
    if let Overlay::ModelPicker(ref mut modal) = state.overlay {
        match fold_ascii_key(key.code) {
            KeyCode::Esc | KeyCode::Char('q') => {
                state.overlay = Overlay::None;
            }
            KeyCode::Up | KeyCode::Char('k') => modal.move_up(),
            KeyCode::Down | KeyCode::Char('j') => modal.move_down(),
            KeyCode::Left | KeyCode::Char('h') => modal.prev_effort(),
            KeyCode::Right | KeyCode::Char('l') => modal.next_effort(),
            KeyCode::Enter => {
                if let Some(entry) = modal.selected_entry() {
                    let target = entry.target.clone();
                    let effort = modal.selected_effort().map(str::to_string);
                    state.overlay = Overlay::None;
                    let _ = cmd_tx.send(WorkerCmd::SwitchModel { target, effort });
                } else {
                    state.overlay = Overlay::None;
                }
            }
            _ => {}
        }
        return;
    }

    // 1c. Active `/ps` mini-terminal (`k` is kill)
    if matches!(state.overlay, Overlay::Procs(_)) {
        handle_procs_key(state, key);
        return;
    }

    // 1d. Active shell output panel (`k` is stop, as in `/ps`)
    if matches!(state.overlay, Overlay::Shell(_)) {
        handle_shell_key(state, key);
        return;
    }

    // 1e. Inline rewind mode
    if state.rewind.is_some() {
        if let Some(action) = state.handle_rewind_key(key) {
            send_rewind_action(state, action, cmd_tx);
        }
        return;
    }

    // 2. Global shortcuts available in both Input & Browse modes
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        match key.code {
            KeyCode::Char('o') => {
                state.toggle_latest_collapsible();
                return;
            }
            KeyCode::Char('t') => {
                *all_expanded = !*all_expanded;
                state.set_all_expanded(*all_expanded);
                return;
            }
            KeyCode::Char('r') if !state.streaming => {
                request_rewind_view(state, cmd_tx, None);
                return;
            }
            _ => {}
        }
    }

    match key.code {
        KeyCode::BackTab => {
            if state.active_slash_menu().is_none() {
                state.toggle_browse();
            }
            return;
        }
        KeyCode::PageUp => {
            state.scroll_by(-10);
            return;
        }
        KeyCode::PageDown => {
            state.scroll_by(10);
            return;
        }
        _ => {}
    }

    // 3. Inline slash palette (Smart Enter): navigation, completion, and execution.
    if state.focus == FocusMode::Input
        && let Some(menu) = state.active_slash_menu()
    {
        let n = menu.items.len();
        let sel = state.slash_menu_selected.min(n - 1);
        let item = &menu.items[sel];
        let mods = key.modifiers;
        let plain = !mods.intersects(
            KeyModifiers::SHIFT | KeyModifiers::ALT | KeyModifiers::CONTROL | KeyModifiers::SUPER,
        );
        match key.code {
            KeyCode::Up if plain => {
                state.slash_menu_selected = (sel + n - 1) % n;
                return;
            }
            KeyCode::Down if plain => {
                state.slash_menu_selected = (sel + 1) % n;
                return;
            }
            KeyCode::Esc if !state.streaming => {
                state.slash_menu_dismissed = true;
                return;
            }
            KeyCode::Tab => {
                state.set_input(&item.insert);
                return;
            }
            KeyCode::Enter
                if !state.streaming
                    && !mods.intersects(KeyModifiers::SHIFT | KeyModifiers::ALT) =>
            {
                if !item.execute_on_enter {
                    state.set_input(&item.insert);
                    return;
                }
                // Run the selected command through the normal Enter path below.
                let cmd = item.insert.trim_end().to_string();
                state.set_input(&cmd);
            }
            _ => {}
        }
    }

    // 4. Mode-specific keys
    if state.focus == FocusMode::Browse && handle_browse_code_key(state, key) {
        return;
    }
    match state.focus {
        FocusMode::Browse => match key.code {
            KeyCode::Esc | KeyCode::Char('i') => {
                state.focus = FocusMode::Input;
            }
            KeyCode::Up | KeyCode::Char('k') => state.select_next_target(true),
            KeyCode::Down | KeyCode::Char('j') => state.select_next_target(false),
            KeyCode::Enter | KeyCode::Char(' ') => {
                state.toggle_selected();
            }
            KeyCode::Char('g') => {
                state.scroll_top = 0;
                state.scroll_mode = state::ScrollMode::Manual;
            }
            KeyCode::Char('G') | KeyCode::End => state.jump_bottom(),
            _ => {}
        },
        FocusMode::Input => match key.code {
            KeyCode::Esc if state.streaming => {
                // Esc interrupts the running turn (and is a no-op while already cancelling).
                if state.begin_cancel() {
                    let _ = cancel_tx.send(true);
                }
            }
            KeyCode::Enter
                if key.modifiers.contains(KeyModifiers::SHIFT)
                    || key.modifiers.contains(KeyModifiers::ALT) =>
            {
                state.insert_char('\n');
            }
            KeyCode::Char('j') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                state.insert_char('\n');
            }
            KeyCode::Char('a') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                state.move_cursor_home();
            }
            KeyCode::Char('e') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                state.move_cursor_end();
            }
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                state.kill_to_start();
            }
            KeyCode::Char('k') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                state.kill_to_end();
            }
            KeyCode::Char('w') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                state.kill_word_back();
            }
            KeyCode::Char('b') if key.modifiers.contains(KeyModifiers::ALT) => {
                state.move_word_left();
            }
            KeyCode::Char('f') if key.modifiers.contains(KeyModifiers::ALT) => {
                state.move_word_right();
            }
            KeyCode::Char('d') if key.modifiers.contains(KeyModifiers::ALT) => {
                state.kill_word_forward();
            }
            KeyCode::Enter => {
                if state.streaming {
                    queue_streaming_input(state);
                    return;
                }
                let raw = state.take_input();
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return;
                }
                match trimmed {
                    "/quit" | "/exit" => state.should_quit = true,
                    _ if trimmed.starts_with('!') => {
                        // `!! <cmd>` / bare `!` take over the terminal; `! <cmd>` does not.
                        let (tty, cmd) = match trimmed.strip_prefix("!!") {
                            Some(rest) => (true, rest.trim()),
                            None => (false, trimmed[1..].trim()),
                        };
                        if tty || cmd.is_empty() {
                            state.pending_shell_cmd = Some(cmd.to_string());
                        } else {
                            state.pending_bg_shell_cmd = Some(cmd.to_string());
                        }
                    }
                    "/help" => state.push_notice(state::help_text(), false),
                    _ if slash_arg(trimmed, "/mv").is_some()
                        || slash_arg(trimmed, "/cd").is_some() =>
                    {
                        let (action, arg) = match slash_arg(trimmed, "/mv") {
                            Some(arg) => (WorkspaceAction::Rename, arg),
                            None => (WorkspaceAction::Switch, slash_arg(trimmed, "/cd").flatten()),
                        };
                        match arg {
                            Some(target) => {
                                state.workspace_move_in_flight = true;
                                state.streaming = true;
                                state.set_status_notice(format!(
                                    "{} workspace -> {target}...",
                                    match action {
                                        WorkspaceAction::Rename => "renaming",
                                        WorkspaceAction::Switch => "switching",
                                    }
                                ));
                                let _ = cmd_tx.send(WorkerCmd::WorkspaceMove {
                                    action,
                                    target: target.to_string(),
                                    continue_prompt: None,
                                });
                            }
                            None => state.push_notice("usage: /mv <new-name|path>  ·  /cd <dir>", true),
                        }
                    }
                    "/reload" | "/restart" => {
                        state.streaming = true;
                        state.set_status_notice("checking binary for in-place reload...");
                        let _ = cmd_tx.send(WorkerCmd::Reload { continue_prompt: None });
                    }
                    _ if slash_arg(trimmed, "/clear").is_some() => {
                        match slash_arg(trimmed, "/clear").flatten() {
                            None => {
                                state.streaming = true;
                                state.set_status_notice("clearing context (handing off brief + recent conversation)...");
                                let _ = cmd_tx.send(WorkerCmd::ClearContext { blank: false });
                            }
                            Some("--blank" | "blank") => {
                                state.streaming = true;
                                let _ = cmd_tx.send(WorkerCmd::ClearContext { blank: true });
                            }
                            Some(_) => state.push_notice("usage: /clear [--blank]", true),
                        }
                    }
                    "/brief" => {
                        state.streaming = true;
                        state.set_status_notice("reading .zoe/brief.md...");
                        let _ = cmd_tx.send(WorkerCmd::ShowBrief);
                    }
                    "/quota" | "/usage" => {
                        state.set_status_notice("fetching plan quota...");
                        let _ = cmd_tx.send(WorkerCmd::CheckQuota);
                    }
                    _ if slash_arg(trimmed, "/title").is_some() => {
                        match slash_arg(trimmed, "/title").flatten() {
                            Some(t) => {
                                state.custom_title = Some(t.to_string());
                                state.set_status_notice(format!(
                                    "tab title: {}",
                                    state.terminal_title()
                                ));
                            }
                            None => {
                                state.custom_title = None;
                                state.set_status_notice(format!(
                                    "tab title reset: {}",
                                    state.terminal_title()
                                ));
                            }
                        }
                    }
                    _ if slash_arg(trimmed, "/compact").is_some() => {
                        let focus = slash_arg(trimmed, "/compact").flatten().map(str::to_string);
                        state.streaming = true;
                        state.set_status_notice("compacting context...");
                        let _ = cmd_tx.send(WorkerCmd::CompactContext(focus));
                    }
                    "/ps" => open_procs_modal(state),
                    _ if slash_arg(trimmed, "/inbox").is_some() => {
                        match slash_arg(trimmed, "/inbox").flatten() {
                            None => state.pending_inbox_cmd = Some(false),
                            Some("clear") => state.pending_inbox_cmd = Some(true),
                            Some(_) => state.push_notice("usage: /inbox [clear]", true),
                        }
                    }
                    _ if slash_arg(trimmed, "/wake").is_some() => {
                        run_wake_command(state, slash_arg(trimmed, "/wake").flatten());
                    }
                    "/rewind" => {
                        request_rewind_view(state, cmd_tx, None);
                    }
                    "/timeline" => {
                        let _ = cmd_tx.send(WorkerCmd::LoadTimeline);
                    }
                    "/expand" => {
                        *all_expanded = true;
                        state.set_all_expanded(true);
                    }
                    "/collapse" => {
                        *all_expanded = false;
                        state.set_all_expanded(false);
                    }
                    _ if slash_arg(trimmed, "/model").is_some() => {
                        match slash_arg(trimmed, "/model").flatten() {
                            None => {
                                let _ = cmd_tx.send(WorkerCmd::ListModels);
                            }
                            Some(arg) => {
                                let mut parts = arg.split_whitespace();
                                let target = parts.next().unwrap_or("").to_string();
                                let effort = parts
                                    .next()
                                    .filter(|e| is_known_effort(state, e))
                                    .map(str::to_string);
                                let _ = cmd_tx.send(WorkerCmd::SwitchModel { target, effort });
                            }
                        }
                    }
                    _ if slash_arg(trimmed, "/effort").is_some() => {
                        match slash_arg(trimmed, "/effort").flatten() {
                            Some(level) if is_known_effort(state, level) => {
                                let _ = cmd_tx.send(WorkerCmd::SetEffort(level.to_string()));
                            }
                            _ => {
                                let levels = if state.available_efforts.is_empty() {
                                    EFFORT_LEVELS.join("|")
                                } else {
                                    state.available_efforts.join("|")
                                };
                                state.push_notice(format!("usage: /effort <{levels}>"), true);
                            }
                        }
                    }
                    _ if slash_arg(trimmed, "/allow").is_some() => {
                        let arg = slash_arg(trimmed, "/allow").flatten().unwrap_or("");
                        let mut session_only = false;
                        let mut tcp = false;
                        let mut hosts = Vec::new();
                        for tok in arg.split_whitespace() {
                            if tok == "--session" || tok == "--once" {
                                session_only = true;
                            } else if tok == "--tcp" || tok == "--ssh" {
                                tcp = true;
                            } else if tcp {
                                let clean = tok.trim();
                                if !clean.is_empty() {
                                    hosts.push(clean.to_string());
                                }
                            } else {
                                let clean = tok
                                    .trim()
                                    .trim_start_matches("https://")
                                    .trim_start_matches("http://")
                                    .split('/')
                                    .next()
                                    .unwrap_or("")
                                    .to_ascii_lowercase();
                                if !clean.is_empty() {
                                    hosts.push(clean);
                                }
                            }
                        }
                        if (session_only || tcp) && hosts.is_empty() {
                            state.push_notice(
                                "usage: /allow [--session] [--tcp|--ssh] <host[:port]> ...",
                                true,
                            );
                        } else {
                            let _ = cmd_tx.send(WorkerCmd::AllowHosts {
                                hosts,
                                tcp,
                                session_only,
                            });
                        }
                    }
                    _ if slash_arg(trimmed, "/review").is_some() => {
                        let name = slash_arg(trimmed, "/review").flatten().map(str::to_string);
                        state.streaming = true;
                        state.push_notice(
                            format!(
                                "[review] collecting diff and asking {} for an independent review...",
                                name.as_deref().unwrap_or("sol/codex")
                            ),
                            false,
                        );
                        let _ = cmd_tx.send(WorkerCmd::Review(name));
                    }
                    _ => {
                        let _ = cancel_tx.send(false);
                        state.cancelling = false;
                        let mode = reload_config().map(|c| c.auto_reload).unwrap_or_default();
                        if should_auto_reload(mode, state, trimmed, BinaryWatch::is_verified) {
                            start_auto_reload(state, trimmed.to_string(), cmd_tx);
                            return;
                        }
                        state.push_human_turn(trimmed.to_string());
                        let _ = cmd_tx.send(WorkerCmd::SendTurn(trimmed.to_string()));
                    }
                }
            }
            KeyCode::Backspace if key.modifiers.contains(KeyModifiers::SUPER) => {
                state.kill_to_start();
            }
            KeyCode::Backspace
                if key.modifiers.contains(KeyModifiers::ALT)
                    || key.modifiers.contains(KeyModifiers::CONTROL) =>
            {
                state.kill_word_back();
            }
            KeyCode::Delete
                if key.modifiers.contains(KeyModifiers::ALT)
                    || key.modifiers.contains(KeyModifiers::CONTROL) =>
            {
                state.kill_word_forward();
            }
            KeyCode::Left if key.modifiers.contains(KeyModifiers::SUPER) => {
                state.move_cursor_home();
            }
            KeyCode::Right if key.modifiers.contains(KeyModifiers::SUPER) => {
                state.move_cursor_end();
            }
            KeyCode::Left
                if key.modifiers.contains(KeyModifiers::ALT)
                    || key.modifiers.contains(KeyModifiers::CONTROL) =>
            {
                state.move_word_left();
            }
            KeyCode::Right
                if key.modifiers.contains(KeyModifiers::ALT)
                    || key.modifiers.contains(KeyModifiers::CONTROL) =>
            {
                state.move_word_right();
            }
            KeyCode::Backspace => state.backspace(),
            KeyCode::Delete => state.delete_forward(),
            KeyCode::Left => state.move_cursor_left(),
            KeyCode::Right => state.move_cursor_right(),
            KeyCode::Up => state.move_cursor_up(),
            KeyCode::Down => state.move_cursor_down(),
            KeyCode::Home => state.move_cursor_home(),
            KeyCode::End => state.move_cursor_end(),
            KeyCode::Char(c)
                if !key
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::SUPER)
                    && !(key.modifiers.contains(KeyModifiers::ALT) && c.is_ascii()) =>
            {
                state.insert_char(c);
            }
            _ => {}
        },
    }
}

/// Hold a human prompt back while the worker preflights the rebuilt binary; the new image (or
/// this one, if the preflight fails) sends it.
fn start_auto_reload(state: &mut AppState, prompt: String, cmd_tx: &mpsc::UnboundedSender<WorkerCmd>) {
    state.streaming = true;
    state.auto_reload_in_flight = true;
    state.set_status_notice("new build: reloading before sending your prompt...");
    let _ = cmd_tx.send(WorkerCmd::Reload { continue_prompt: Some(prompt) });
}

/// `/wake` (show the armed self-wake) or `/wake clear|cancel` (drop it).
fn run_wake_command(state: &mut AppState, arg: Option<&str>) {
    let (text, is_error) = match arg {
        None => {
            let count = format!(
                "{}/{} consecutive auto-wakes",
                state.consecutive_auto_wakes,
                state::MAX_CONSECUTIVE_AUTO_WAKES
            );
            let text = match &state.pending_wake {
                Some(w) => {
                    let when = if w.due {
                        "queued until zoe is idle".to_string()
                    } else {
                        let at = render::format_local_hhmm(w.fire_at_unix);
                        format!("armed for {}", at.as_deref().unwrap_or("later"))
                    };
                    let preview = crate::inbox::preview_line(&w.prompt);
                    format!("wake {when}: {preview} ({count})")
                }
                None => format!("no wake timer is armed ({count})"),
            };
            (text, false)
        }
        Some("clear" | "cancel") => match state.pending_wake.take() {
            Some(_) => ("pending wake cleared".to_string(), false),
            None => ("no wake timer is armed".to_string(), false),
        },
        Some(_) => ("usage: /wake [clear|cancel]".to_string(), true),
    };
    state.push_notice(text, is_error);
}

/// `/inbox` (list queued events) or `/inbox clear` (drop them).
fn run_inbox_command(state: &mut AppState, workdir: &Path, clear: bool) {
    if clear {
        match crate::inbox::clear_pending(workdir) {
            Ok(n) => state.push_notice(format!("cleared {n} queued inbox event(s)"), false),
            Err(e) => state.push_notice(format!("[inbox error] {e:#}"), true),
        }
        state.inbox_pending = crate::inbox::pending_count(workdir);
        return;
    }
    let pending = crate::inbox::list_pending(workdir);
    state.inbox_pending = crate::inbox::pending_count(workdir);
    if pending.is_empty() {
        state.push_notice("inbox is empty", false);
        return;
    }
    state.push_notice(format_inbox_listing(&pending), false);
}

fn format_inbox_listing(pending: &[(PathBuf, crate::inbox::HookEvent)]) -> String {
    use crate::inbox::header_field;
    let mut out = format!("{} queued inbox event(s):", pending.len());
    for (_, ev) in pending {
        let mut header = format!("[{}:{}]", header_field(&ev.source), header_field(&ev.kind));
        if let Some(r) = ev.r#ref.as_deref().map(header_field).filter(|r| !r.is_empty()) {
            header.push_str(&format!(" ({r})"));
        }
        let first = ev
            .title
            .as_deref()
            .filter(|t| !t.trim().is_empty())
            .unwrap_or(&ev.payload);
        let preview = crate::inbox::preview_line(first);
        out.push_str(&format!("\n  {header}: {preview}"));
    }
    out
}

/// Parse `/cmd` or `/cmd <arg>`: `None` if not this command, `Some(None)` if no argument.
fn slash_arg<'a>(input: &'a str, cmd: &str) -> Option<Option<&'a str>> {
    let rest = input.strip_prefix(cmd)?;
    if rest.is_empty() {
        return Some(None);
    }
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let arg = rest.trim();
    Some((!arg.is_empty()).then_some(arg))
}

fn request_modal_diff(modal: &RewindModal, cmd_tx: &mpsc::UnboundedSender<WorkerCmd>) {
    if let Some(step) = modal.selected_step() {
        let _ = cmd_tx.send(WorkerCmd::LoadDiff {
            from: step.saturating_sub(1),
            to: step,
            bytes: modal.byte_mode,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{Keepwarm, KeepwarmState, Usage, format_inbox_listing, slash_arg};
    use std::path::PathBuf;

    #[test]
    fn observe_replays_only_the_in_flight_turn() {
        use crate::inbox::HeadlessStreamEvent as Hs;
        use crate::session::{Message, TimelineEntry};
        let prompt = |t: &str| Hs::Prompt { text: t.into() };
        let text = |t: &str| Hs::TextDelta { text: t.into() };

        // Every turn finished: the session already has them all.
        let done = [prompt("a"), text("x"), Hs::TurnDone];
        assert!(super::in_flight_turn(&done).is_empty());
        let failed = [prompt("a"), Hs::TurnError { message: "e".into() }];
        assert!(super::in_flight_turn(&failed).is_empty());
        assert!(super::in_flight_turn(&[]).is_empty());
        // Only the unfinished last turn is replayed.
        let live = [prompt("a"), Hs::TurnDone, prompt("b"), text("y")];
        assert_eq!(super::in_flight_turn(&live), &live[2..]);

        // The persisted half of that turn is cut from the timeline so it is not shown twice.
        let mut timeline: Vec<TimelineEntry> = vec![
            Message::user_text("b").into(),
            Message::user_text("a").into(),
            Message::user_text("b").into(),
            Message::user_text("tail").into(),
        ];
        super::cut_timeline_at_prompt(&mut timeline, "b");
        assert_eq!(timeline.len(), 2);
        super::cut_timeline_at_prompt(&mut timeline, "missing");
        assert_eq!(timeline.len(), 2);
    }

    #[test]
    fn observe_applies_stream_events_and_stays_queueing() {
        use crate::inbox::HeadlessStreamEvent as Hs;
        let mut st = super::AppState::new("m".into(), "s".into(), "/w".into(), 0, true, &[]);
        super::apply_headless_event(&mut st, Hs::Prompt { text: "go".into() });
        assert!(st.streaming);
        super::apply_headless_event(
            &mut st,
            Hs::ToolStart {
                id: "t1".into(),
                name: "Bash".into(),
                summary: "ls".into(),
                input: "{\"command\":\"ls\"}".into(),
            },
        );
        super::apply_headless_event(
            &mut st,
            Hs::ToolEnd { id: "t1".into(), name: "Bash".into(), output: "ok".into(), is_error: false },
        );
        assert!(st.blocks.iter().any(|b| matches!(
            b,
            super::state::Block::Tool { done: true, output, .. } if output == "ok"
        )));
        super::apply_headless_event(&mut st, Hs::TurnDone);
        assert!(!st.streaming);

        // Typing + Enter while observing queues the prompt instead of running it.
        st.streaming = true;
        st.set_input("next");
        super::queue_streaming_input(&mut st);
        assert_eq!(st.queued_prompts.iter().collect::<Vec<_>>(), ["next"]);
    }

    #[test]
    fn observe_expands_live_hook_turns_but_not_history() {
        use crate::inbox::HeadlessStreamEvent as Hs;
        use super::state::Block;
        let hook = "⚡ [hook · ci:build.failed]\nFix it.";
        let history = [crate::session::Message::user_text(hook).into()];
        let mut st = super::AppState::new("m".into(), "s".into(), "/w".into(), 0, true, &history);
        super::apply_headless_event(&mut st, Hs::Prompt { text: hook.into() });
        super::apply_headless_event(&mut st, Hs::Prompt { text: "plain".into() });
        let expanded: Vec<_> = st
            .blocks
            .iter()
            .map(|b| match b {
                Block::User { hook_expanded, .. } => *hook_expanded,
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(expanded, [Some(false), Some(true), None]);
    }

    #[test]
    fn keepwarm_pauses_on_cold_cache_and_after_two_errors() {
        let warm = || Ok(Usage { input_tokens: 10_000, output_tokens: 1, cached_tokens: 9_000 });
        let mut kw = Keepwarm::new(240);
        assert!(kw.enabled() && !kw.armed, "off until the first turn finishes");
        assert_eq!(kw.arm(), Some(KeepwarmState::Warm));
        assert_eq!(kw.on_ping(&warm()), KeepwarmState::Warm);
        assert!(kw.armed);

        // A ping with zero cache hits proves the cache cold: stop paying full input price.
        let cold = Ok(Usage { input_tokens: 10_000, output_tokens: 1, cached_tokens: 0 });
        assert_eq!(kw.on_ping(&cold), KeepwarmState::Cold);
        assert!(!kw.armed);

        // Errors: one is tolerated, two consecutive pause; a successful turn re-arms.
        kw.arm();
        assert_eq!(kw.on_ping(&Err(anyhow::anyhow!("net"))), KeepwarmState::Warm);
        assert!(kw.armed);
        assert_eq!(kw.on_ping(&Err(anyhow::anyhow!("net"))), KeepwarmState::Cold);
        assert!(!kw.armed);
        kw.arm();
        assert_eq!(kw.errors, 0);
        assert_eq!(kw.pause(), Some(KeepwarmState::Off));
        assert!(!kw.armed);

        // keepwarm_secs = 0 disables everything.
        let mut off = Keepwarm::new(0);
        assert!(!off.enabled());
        assert_eq!(off.arm(), None);
        assert!(!off.armed);
    }

    #[test]
    fn inbox_listing_previews_title_or_first_payload_line() {
        let ev = crate::inbox::HookEvent {
            protocol: crate::inbox::HOOK_PROTOCOL_VERSION,
            source: "gitea".into(),
            kind: "issue.needs_verify".into(),
            r#ref: Some("scope#42".into()),
            title: None,
            ts_unix_ms: 1,
            payload: "\nFixed in abc1234\nmore".into(),
        };
        let mut titled = ev.clone();
        titled.r#ref = None;
        titled.title = Some("Login\tbroken".into());
        assert_eq!(
            format_inbox_listing(&[(PathBuf::new(), ev), (PathBuf::new(), titled)]),
            "2 queued inbox event(s):\n  [gitea:issue.needs_verify] (scope#42): Fixed in abc1234\n  \
             [gitea:issue.needs_verify]: Login broken"
        );
    }

    #[test]
    fn slash_arg_parses_command_and_optional_argument() {
        assert_eq!(slash_arg("/model", "/model"), Some(None));
        assert_eq!(slash_arg("/model  sol ", "/model"), Some(Some("sol")));
        assert_eq!(slash_arg("/modelx", "/model"), None);
        assert_eq!(slash_arg("hello /model", "/model"), None);
    }

    #[test]
    fn binary_watch_detects_replacement_on_disk() {
        let dir = std::env::temp_dir().join(format!("zoe-binwatch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("zoe-test-bin");
        std::fs::write(&bin, b"v1").unwrap();

        let watch = super::BinaryWatch::from_path(bin.clone());
        assert!(!watch.has_changed(), "unchanged binary should not trigger");

        // Replace with a different size via atomic rename (same pattern Cargo uses).
        let tmp = dir.join("zoe-test-bin.new");
        std::fs::write(&tmp, b"v2-rebuilt-binary").unwrap();
        std::fs::rename(&tmp, &bin).unwrap();
        assert!(watch.has_changed(), "replaced binary should trigger");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Replace `bin` the way Cargo does: a new file renamed over the old one.
    fn rebuild(bin: &std::path::Path, bytes: &[u8]) {
        let tmp = bin.with_extension("new");
        std::fs::write(&tmp, bytes).unwrap();
        std::fs::rename(&tmp, bin).unwrap();
    }

    #[test]
    fn verified_stamp_matches_only_the_exact_binary() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let (bin, stamp) = (dir.path().join("zoe"), dir.path().join("cfg/verified.stamp"));
        std::fs::write(&bin, b"v1").unwrap();
        let watch = super::BinaryWatch::from_path(bin.clone());
        assert!(!watch.is_verified_at(&stamp), "no stamp file");

        super::write_verified_stamp_at(&stamp, &bin).unwrap();
        assert!(watch.is_verified_at(&stamp));
        assert_eq!(std::fs::metadata(&stamp).unwrap().permissions().mode() & 0o777, 0o600);
        // A symlinked install resolves to the same entry.
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&bin, &link).unwrap();
        assert!(super::BinaryWatch::from_path(link).is_verified_at(&stamp));

        rebuild(&bin, b"v2");
        assert!(!watch.is_verified_at(&stamp), "replaced");
        super::write_verified_stamp_at(&stamp, &bin).unwrap();
        assert!(watch.is_verified_at(&stamp));

        // Same inode, size, and (restored) mtime: still not the verified binary.
        let mtime = std::fs::metadata(&bin).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&bin, b"v3").unwrap();
        std::fs::File::options().write(true).open(&bin).unwrap().set_modified(mtime).unwrap();
        assert!(!watch.is_verified_at(&stamp), "overwritten in place with a forged mtime");

        std::fs::write(&stamp, b"not json").unwrap();
        assert!(!watch.is_verified_at(&stamp), "corrupt stamp file");
        assert!(super::write_verified_stamp_at(&stamp, &dir.path().join("missing")).is_err());
    }

    #[test]
    fn verified_stamps_keep_only_the_most_recent_binaries() {
        let dir = tempfile::tempdir().unwrap();
        let stamp = dir.path().join("verified.stamp");
        let bins: Vec<PathBuf> = (0..=super::MAX_VERIFIED_STAMPS)
            .map(|i| dir.path().join(format!("zoe-{i}")))
            .collect();
        for bin in &bins {
            std::fs::write(bin, b"v1").unwrap();
            super::write_verified_stamp_at(&stamp, bin).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(super::read_verified_stamps(&stamp).len(), super::MAX_VERIFIED_STAMPS);
        let verified = |b: &PathBuf| super::BinaryWatch::from_path(b.clone()).is_verified_at(&stamp);
        assert!(!verified(&bins[0]), "oldest entry is evicted");
        assert!(bins[1..].iter().all(verified));
    }

    #[test]
    fn should_auto_reload_gating() {
        use super::AutoReloadMode::{Off, OnPrompt, Verified};
        use crate::physics::proxy::WakeBridgeRequest;
        let dir = tempfile::tempdir().unwrap();
        let (bin, stamp) = (dir.path().join("zoe"), dir.path().join("verified.stamp"));
        std::fs::write(&bin, b"v1").unwrap();
        let mut st = super::AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        let check = |st: &super::AppState, mode| {
            super::should_auto_reload(mode, st, "hi", |w| w.is_verified_at(&stamp))
        };
        assert!(!check(&st, OnPrompt), "no binary watch");
        st.binary_watch = Some(super::BinaryWatch::from_path(bin.clone()));
        assert!(!check(&st, OnPrompt), "unchanged binary");

        rebuild(&bin, b"v2-rebuilt");
        assert!(!check(&st, Off));
        assert!(check(&st, OnPrompt));
        assert!(!check(&st, Verified), "not stamped yet");
        super::write_verified_stamp_at(&stamp, &bin).unwrap();
        assert!(check(&st, Verified));

        let huge = "x".repeat(super::MAX_AUTO_RELOAD_PROMPT_BYTES + 1);
        assert!(!super::should_auto_reload(OnPrompt, &st, &huge, |_| true));

        let job = st.start_shell_job("sleep 9".into(), None);
        assert!(!check(&st, OnPrompt) && !check(&st, Verified), "running shell job");
        st.finish_shell_job(job, "exit 0".into(), true, "n".into());
        assert!(check(&st, OnPrompt), "a finished job does not block");

        st.enqueue_prompt("later".into());
        assert!(!check(&st, OnPrompt), "queued prompt");
        st.queued_prompts.clear();

        let req = WakeBridgeRequest::Set { delay_secs: 60, prompt: "check CI".into() };
        st.pending_wake = st.prepare_wake_request(req).unwrap().0;
        assert!(st.pending_wake.is_some());
        assert!(!check(&st, OnPrompt) && !check(&st, Verified), "armed wake");
    }

    #[test]
    fn failed_auto_reload_never_loses_the_prompt() {
        use super::{WorkerCmd, WorkerEvent};
        let mut st = super::AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let failed = |p: &str| WorkerEvent::ReloadFailed {
            err: "bad build".into(),
            fallback_prompt: Some(p.into()),
        };

        super::start_auto_reload(&mut st, "hi".into(), &cmd_tx);
        assert!(st.streaming);
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(WorkerCmd::Reload { continue_prompt: Some(p) }) if p == "hi"
        ));
        // Enter during the preflight neither queues nor clears a follow-up.
        st.set_input("next");
        super::queue_streaming_input(&mut st);
        assert_eq!((st.input.as_str(), st.queued_prompts.len()), ("next", 0));

        super::handle_worker_event(&mut st, failed("hi"), &cmd_tx);
        assert!(matches!(cmd_rx.try_recv(), Ok(WorkerCmd::SendTurn(p)) if p == "hi"));
        assert!(st.streaming && !st.auto_reload_in_flight);
        assert!(st.blocks.iter().any(|b| matches!(
            b,
            super::state::Block::Notice { text, is_error: true }
                if text == "[auto-reload skipped: bad build]"
        )));

        // Cancelled meanwhile: the prompt goes back to the operator instead of being sent.
        st.stop_streaming();
        st.set_input("");
        super::start_auto_reload(&mut st, "again".into(), &cmd_tx);
        let _ = cmd_rx.try_recv();
        assert!(st.begin_cancel());
        super::handle_worker_event(&mut st, failed("again"), &cmd_tx);
        assert!(!st.streaming && cmd_rx.try_recv().is_err());
        st.restore_queued_on_cancel();
        assert_eq!(st.input, "again");

        // A successful preflight hands the prompt to the new image.
        let ready = WorkerEvent::ReloadReady {
            workdir: "/w".into(),
            session_id: "s1".into(),
            continue_prompt: Some("hi".into()),
        };
        super::handle_worker_event(&mut st, ready, &cmd_tx);
        assert!(st.should_quit);
        assert!(matches!(
            st.reload_exit,
            Some(super::TuiExit::Reload { continue_prompt: Some(p), .. }) if p == "hi"
        ));
    }

    #[tokio::test]
    async fn wake_is_dispatched_shown_and_cleared() {
        use crate::physics::proxy::{WakeBridgeCall, WakeBridgeRequest};
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        let mut st = super::AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(true);
        let enter = |st: &mut super::AppState, input: &str| {
            st.set_input(input);
            let key = KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE);
            super::handle_key(st, key, &cmd_tx, &cancel_tx, &mut false);
            match st.blocks.last() {
                Some(super::state::Block::Notice { text, is_error }) => (text.clone(), *is_error),
                _ => Default::default(),
            }
        };
        let arm = |st: &mut super::AppState| {
            let (reply, rx) = tokio::sync::oneshot::channel();
            let req = WakeBridgeRequest::Set { delay_secs: 60, prompt: "check CI".into() };
            super::handle_wake_bridge_call(st, WakeBridgeCall { req, reply });
            rx
        };

        // A caller that gave up never arms a wake.
        let (reply, rx) = tokio::sync::oneshot::channel();
        drop(rx);
        let req = WakeBridgeRequest::Set { delay_secs: 60, prompt: "x".into() };
        super::handle_wake_bridge_call(&mut st, WakeBridgeCall { req, reply });
        assert!(st.pending_wake.is_none());
        assert_eq!(enter(&mut st, "/wake").0, "no wake timer is armed (0/3 consecutive auto-wakes)");

        assert!(arm(&mut st).await.unwrap().unwrap().ok);
        let (text, _) = enter(&mut st, "/wake");
        assert!(text.contains("armed for ") && text.contains(": check CI (0/3"), "{text}");
        assert!(enter(&mut st, "/wake later").1, "usage error");
        assert!(st.pending_wake.is_some());
        for clear in ["/wake clear", "/wake cancel"] {
            arm(&mut st).await.unwrap().unwrap();
            assert_eq!(enter(&mut st, clear), ("pending wake cleared".into(), false));
            assert!(st.pending_wake.is_none());
        }
        assert!(cmd_rx.try_recv().is_err(), "/wake never reaches the model");

        // Only a due wake on an idle TUI starts a turn.
        arm(&mut st).await.unwrap().unwrap();
        assert!(!super::dispatch_due_wake(&mut st, &cmd_tx, &cancel_tx));
        st.pending_wake.as_mut().unwrap().due = true;
        assert!(enter(&mut st, "/wake").0.contains("queued until zoe is idle"));
        st.streaming = true;
        assert!(!super::dispatch_due_wake(&mut st, &cmd_tx, &cancel_tx));
        st.streaming = false;
        assert!(super::dispatch_due_wake(&mut st, &cmd_tx, &cancel_tx));
        assert!(st.streaming && !*cancel_rx.borrow());
        let Ok(super::WorkerCmd::SendTurn(p)) = cmd_rx.try_recv() else { panic!("expected a turn") };
        assert!(p.starts_with("⚡ [hook · self:wake · wake-1/3]\n"), "{p}");
        assert_eq!(st.consecutive_auto_wakes, 1);

        // A typed prompt resets the loop guard but keeps an armed wake.
        st.stop_streaming();
        arm(&mut st).await.unwrap().unwrap();
        enter(&mut st, "thanks");
        assert_eq!((st.consecutive_auto_wakes, st.pending_wake.is_some()), (0, true));

        // `/clear` drops the wake only once it succeeded; auto-clear keeps it.
        st.consecutive_auto_wakes = 2;
        let cleared = |res| super::WorkerEvent::ContextCleared { res, blank: true };
        super::handle_worker_event(&mut st, cleared(Err("x".into())), &cmd_tx);
        super::handle_worker_event(&mut st, super::WorkerEvent::AutoCleared("b".into()), &cmd_tx);
        assert_eq!((st.consecutive_auto_wakes, st.pending_wake.is_some()), (2, true));
        super::handle_worker_event(&mut st, cleared(Ok(None)), &cmd_tx);
        assert_eq!((st.consecutive_auto_wakes, st.pending_wake.is_some()), (0, false));
    }

    #[test]
    fn shell_escape_queues_only_while_idle_and_never_reaches_the_worker() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        let mut st = super::AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let (cancel_tx, _cancel_rx) = tokio::sync::watch::channel(false);
        let enter = |st: &mut super::AppState, input: &str| {
            st.set_input(input);
            let key = KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE);
            super::handle_key(st, key, &cmd_tx, &cancel_tx, &mut false);
            (st.pending_shell_cmd.take(), st.pending_bg_shell_cmd.take())
        };
        let tty = |s: &str| (Some(s.to_string()), None);
        let bg = |s: &str| (None, Some(s.to_string()));
        for input in ["!", " ! ", "!!", " !!  "] {
            assert_eq!(enter(&mut st, input), tty(""), "{input:?}");
        }
        assert_eq!(enter(&mut st, "!! vim x"), tty("vim x"));
        assert_eq!(enter(&mut st, "!!top"), tty("top"));
        assert_eq!(enter(&mut st, "!ls"), bg("ls"));
        assert_eq!(enter(&mut st, "! a \\\n  b\nc"), bg("a \\\n  b\nc"));
        assert!(st.blocks.is_empty());
        st.streaming = true;
        assert_eq!(enter(&mut st, "! ls"), (None, None));
        assert_eq!(st.input, "! ls");
        assert!(cmd_rx.try_recv().is_err());
    }

    #[test]
    fn clicking_run_prefills_input_without_executing() {
        use crossterm::event::{Event, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
        let mut st = super::AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let (cancel_tx, _cancel_rx) = tokio::sync::watch::channel(false);
        st.visible_row_texts = vec!["┌─ sh  [copy]  [run]".into()];
        st.visible_row_meta = vec![super::state::RowCopyMeta {
            copy_payload: Some("ls\npwd\n".into()),
            run_col_range: Some((15, 19)),
            ..Default::default()
        }];
        for column in [15, 19] {
            st.set_input("draft");
            for kind in [
                MouseEventKind::Down(MouseButton::Left),
                MouseEventKind::Up(MouseButton::Left),
            ] {
                let ev = MouseEvent { kind, column, row: 0, modifiers: KeyModifiers::NONE };
                super::handle_term_event(&mut st, Event::Mouse(ev), &cmd_tx, &cancel_tx, &mut false);
            }
            assert_eq!(st.input, "! ls\npwd");
            assert_eq!((&st.pending_shell_cmd, &st.pending_bg_shell_cmd), (&None, &None));
        }
        assert!(cmd_rx.try_recv().is_err());
    }

    /// Drives a 60x24 TUI through real terminal events.
    struct Driver {
        st: super::AppState,
        cmd_tx: tokio::sync::mpsc::UnboundedSender<super::WorkerCmd>,
        _cmd_rx: tokio::sync::mpsc::UnboundedReceiver<super::WorkerCmd>,
        cancel_tx: tokio::sync::watch::Sender<bool>,
    }

    impl Driver {
        fn new(reply: &str) -> Self {
            let mut st = super::AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
            let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::unbounded_channel();
            let (cancel_tx, _) = tokio::sync::watch::channel(false);
            st.push_user_turn("q".into());
            st.apply_agent_event(super::AgentEvent::TextDelta(reply.into()));
            st.apply_agent_event(super::AgentEvent::TurnFinished);
            st.stop_streaming();
            let mut d = Self { st, cmd_tx, _cmd_rx, cancel_tx };
            d.draw();
            d
        }

        fn draw(&mut self) -> ratatui::buffer::Buffer {
            let backend = ratatui::backend::TestBackend::new(60, 24);
            let mut t = ratatui::Terminal::new(backend).unwrap();
            t.draw(|f| super::render::draw(f, &mut self.st)).unwrap();
            t.backend().buffer().clone()
        }

        fn event(&mut self, ev: crossterm::event::Event) {
            super::handle_term_event(&mut self.st, ev, &self.cmd_tx, &self.cancel_tx, &mut false);
            self.draw();
        }

        fn press(&mut self, code: crossterm::event::KeyCode) {
            use crossterm::event::{Event, KeyEvent, KeyModifiers};
            self.event(Event::Key(KeyEvent::new(code, KeyModifiers::NONE)));
        }

        fn mouse(&mut self, kind: crossterm::event::MouseEventKind, column: u16, row: usize) {
            use crossterm::event::{Event, KeyModifiers, MouseEvent};
            let row = row as u16;
            self.event(Event::Mouse(MouseEvent { kind, column, row, modifiers: KeyModifiers::NONE }));
        }

        fn click(&mut self, column: u16, row: usize) {
            use crossterm::event::{MouseButton, MouseEventKind};
            self.mouse(MouseEventKind::Down(MouseButton::Left), column, row);
            self.mouse(MouseEventKind::Up(MouseButton::Left), column, row);
        }

        /// Screen row whose text contains `needle`.
        fn row(&self, needle: &str) -> usize {
            let rows = &self.st.visible_row_texts;
            rows.iter().position(|r| r.contains(needle)).unwrap_or_else(|| panic!("{needle}: {rows:#?}"))
        }
    }

    #[test]
    fn proc_poll_interval_is_off_when_idle_slow_with_subprocesses_fast_when_active() {
        use super::{PROC_POLL_IDLE_INTERVAL, PROC_POLL_INTERVAL, proc_poll_interval};
        let idle = || super::AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        let st = idle();
        assert_eq!(proc_poll_interval(&st), None, "completely idle: zero ps forks");
        assert_eq!(PROC_POLL_IDLE_INTERVAL, PROC_POLL_INTERVAL * 15);

        let mut st = idle();
        st.streaming = true;
        assert_eq!(proc_poll_interval(&st), Some(PROC_POLL_INTERVAL), "turn streaming");

        let mut st = idle();
        st.subprocesses.push(crate::procs::SubprocessInfo {
            pid: 42,
            ppid: 1,
            elapsed: "5s".into(),
            etime_secs: 5,
            label: "cargo build".into(),
            command: "cargo build".into(),
            log_path: None,
        });
        assert_eq!(proc_poll_interval(&st), Some(PROC_POLL_IDLE_INTERVAL), "only subprocesses");
        st.streaming = true;
        assert_eq!(proc_poll_interval(&st), Some(PROC_POLL_INTERVAL), "subprocesses + streaming");

        let mut st = idle();
        st.start_shell_job("sleep 5".into(), Some(4242));
        assert_eq!(proc_poll_interval(&st), Some(PROC_POLL_INTERVAL), "running shell job");
        st.shell_jobs[0].finished_at = Some(std::time::Instant::now());
        assert_eq!(proc_poll_interval(&st), None, "finished jobs are idle");

        let mut st = idle();
        st.overlay = super::Overlay::Procs(super::state::ProcsModal::new(&[]));
        assert_eq!(proc_poll_interval(&st), Some(PROC_POLL_INTERVAL), "/ps overlay open");
    }

    #[test]
    fn hibernation_releases_the_render_cache_without_a_notice() {
        use ratatui::{Terminal, backend::TestBackend};
        let mut st = super::AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        st.push_notice("hello", false);
        let blocks_before = st.blocks.len();
        let mut term = Terminal::new(TestBackend::new(80, 24)).unwrap();
        term.draw(|f| super::render::draw(f, &mut st)).unwrap();
        assert!(st.render_cache.entries_capacity() > 0, "draw populated the cache");
        let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let ev = super::WorkerEvent::Hibernated { subprocess_killed: true };
        super::handle_worker_event(&mut st, ev, &cmd_tx);
        assert!(st.hibernated, "header badge state set");
        assert_eq!(st.blocks.len(), blocks_before, "no conversation notice");
        assert_eq!(st.render_cache.entries_capacity(), 0, "heap released");
        term.draw(|f| super::render::draw(f, &mut st)).unwrap();
        assert!(st.render_cache.entries_capacity() > 0, "next draw rebuilds on demand");
        st.push_user_turn("wake".into());
        assert!(!st.hibernated, "a new prompt clears the badge");
    }

    #[test]
    fn idle_timeout_is_focus_aware() {
        use super::effective_idle_timeout as t;
        assert_eq!(t(0, false), None);
        assert_eq!(t(0, true), None);
        assert_eq!(t(10, false), Some(std::time::Duration::from_secs(10 * 60)));
        assert_eq!(t(10, true), Some(std::time::Duration::from_secs(60 * 60)));
        assert_eq!(t(u64::MAX, true), Some(std::time::Duration::from_secs(u64::MAX)));
        assert_eq!(t(u64::MAX / 10, false), Some(std::time::Duration::from_secs(u64::MAX)));
    }

    #[test]
    fn terminal_panels_share_mac_friendly_scroll_keys() {
        use crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers};
        let proc = |pid: u32| crate::procs::SubprocessInfo {
            pid,
            ppid: 1,
            elapsed: "5s".into(),
            etime_secs: 5,
            label: format!("p{pid}"),
            command: format!("p{pid}"),
            log_path: Some(format!("/nonexistent/{pid}.log").into()),
        };
        let mut d = Driver::new("hi");
        let ctrl = |c| Event::Key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL));
        let shift_g = Event::Key(KeyEvent::new(KeyCode::Char('G'), KeyModifiers::SHIFT));

        // `(scroll, max_scroll, page, follow)` of the open panel.
        fn pos(st: &super::AppState) -> (usize, usize, usize, bool) {
            match &st.overlay {
                super::Overlay::Procs(m) => (m.scroll, m.max_scroll, m.page, m.follow),
                super::Overlay::Shell(m) => (m.scroll, m.max_scroll, m.page, m.follow),
                _ => panic!("panel closed"),
            }
        }
        let check = |d: &mut Driver| {
            let (bottom, max, page, follow) = pos(&d.st);
            assert!(follow && bottom == max && max > 2 * page, "{:?}", pos(&d.st));
            let step = (page - 1) as isize;
            let half = (step / 2) as usize;
            let expect = |d: &mut Driver, ev: Option<Event>, code, want: usize, follow: bool| {
                match ev {
                    Some(ev) => d.event(ev),
                    None => d.press(code),
                }
                assert_eq!((pos(&d.st).0, pos(&d.st).3), (want, follow), "{code:?}");
            };
            let s = step as usize;
            expect(d, None, KeyCode::Up, max - 1, false);
            expect(d, None, KeyCode::Char('b'), max - 1 - s, false);
            expect(d, None, KeyCode::Char(' '), max - 1, false);
            expect(d, None, KeyCode::Char('u'), max - 1 - half, false);
            expect(d, None, KeyCode::Char('d'), max - 1, false);
            expect(d, Some(ctrl('u')), KeyCode::Null, max - 1 - half, false);
            expect(d, Some(ctrl('d')), KeyCode::Null, max - 1, false);
            expect(d, None, KeyCode::Char('g'), 0, false);
            expect(d, None, KeyCode::Down, 1, false);
            expect(d, Some(shift_g.clone()), KeyCode::Null, max, true);
            assert!(!d.st.should_quit, "Ctrl+D scrolls instead of quitting");
        };

        // `/ps`: opens on the newest process, live-tailed.
        d.st.set_subprocesses(vec![proc(1), proc(2)]);
        super::open_procs_modal(&mut d.st);
        let super::Overlay::Procs(m) = &mut d.st.overlay else { panic!() };
        assert_eq!((m.selected_pid, m.follow), (Some(2), true));
        assert_eq!(m.tail_path(&d.st.subprocesses), Some("/nonexistent/2.log".into()));
        m.log_lines = (0..200).map(|i| format!("l{i}")).collect();
        d.draw();
        check(&mut d);
        // Wheel scrolls the output, not the selection.
        d.mouse(crossterm::event::MouseEventKind::ScrollUp, 30, 10);
        let super::Overlay::Procs(m) = &d.st.overlay else { panic!() };
        assert_eq!((m.selected_pid, m.scroll + 3), (Some(2), m.max_scroll));
        d.st.procs_rescan = false;
        d.press(KeyCode::Right);
        let super::Overlay::Procs(m) = &d.st.overlay else { panic!() };
        assert_eq!((m.selected_pid, m.log_lines.len()), (Some(1), 0));
        assert!(d.st.procs_rescan);
        d.press(KeyCode::Right);
        let super::Overlay::Procs(m) = &d.st.overlay else { panic!() };
        assert_eq!(m.selected_pid, Some(1), "arrows clamp");
        d.press(KeyCode::Tab);
        let super::Overlay::Procs(m) = &d.st.overlay else { panic!() };
        assert_eq!(m.selected_pid, Some(2), "Tab wraps");
        d.press(KeyCode::Char('k'));
        assert_eq!(d.st.pending_kill, Some(2));
        d.press(KeyCode::Esc);
        assert!(matches!(d.st.overlay, super::Overlay::None));

        // `! <cmd>` shell panel.
        let id = d.st.start_shell_job("make".into(), Some(4242));
        d.st.push_shell_output(id, (0..200).map(|i| format!("l{i}")).collect());
        d.st.overlay = super::Overlay::Shell(crate::tui::state::ShellModal::new(id));
        d.draw();
        check(&mut d);
    }

    const WIDE_ID: (usize, usize) = (1, 1);

    /// A reply whose second code block (`WIDE_ID`) is too wide for the window, and its source.
    fn wide_reply() -> (String, String) {
        let code = format!("{}END\n\tshort      # gap", "0123456789".repeat(12));
        (format!("```\nfits\n```\ntext\n```text\n{code}\n```\ntail\n"), code)
    }

    #[test]
    fn enter_while_streaming_queues_prompts_but_keeps_commands_in_the_input() {
        use crossterm::event::KeyCode::{Backspace, Enter, Up};
        let mut d = Driver::new("hi");
        d.st.streaming = true;
        let type_and_enter = |d: &mut Driver, text: &str| {
            for c in text.chars() {
                d.press(crossterm::event::KeyCode::Char(c));
            }
            d.press(Enter);
        };
        type_and_enter(&mut d, " next step ");
        type_and_enter(&mut d, "then this");
        assert_eq!(d.st.queued_prompts, ["next step", "then this"]);
        assert!(d.st.input.is_empty() && d.st.streaming);
        assert!(d.st.visible_row_texts[23].contains("↳ 2 queued: next step"));

        type_and_enter(&mut d, "/help");
        assert_eq!(d.st.input, "/help", "commands stay in the prompt bar");
        assert_eq!(d.st.queued_prompts.len(), 2);
        d.st.take_input();

        d.press(Up);
        assert_eq!((d.st.input.as_str(), d.st.queued_prompts.len()), ("then this", 1));
        d.st.take_input();
        d.press(Backspace);
        assert_eq!(d.st.input, "next step");
        assert!(d.st.queued_prompts.is_empty());

        d.st.take_input();
        type_and_enter(&mut d, "/quit");
        assert!(d.st.should_quit);
    }

    #[test]
    fn shift_tab_toggles_browse_and_esc_only_cancels_or_closes() {
        use super::FocusMode::{Browse, Input};
        use crossterm::event::KeyCode::{BackTab, Char, Esc};
        let mut d = Driver::new("hi");
        assert!(d.st.visible_row_texts[23].starts_with("Shift+Tab:browse"));
        d.press(Esc);
        assert_eq!(d.st.focus, Input, "idle Esc is a no-op");
        for streaming in [false, true] {
            d.st.streaming = streaming;
            for leave in [BackTab, Esc, Char('i')] {
                d.press(BackTab);
                assert_eq!(d.st.focus, Browse, "{streaming}");
                assert!(d.st.visible_row_texts[23].starts_with("BROWSE"));
                d.press(leave);
                assert_eq!(d.st.focus, Input, "{streaming} {leave:?}");
            }
            assert!(!d.st.cancelling && !*d.cancel_tx.borrow());
        }
        let rule = d.st.last_input_top_row;
        d.press(BackTab);
        assert!(buffer_row(&d.draw(), rule).contains("Ctrl+C cancel"));
        d.press(BackTab);
        // `send` needs a live receiver.
        let rx = d.cancel_tx.subscribe();
        d.press(Esc);
        assert!(d.st.cancelling && *rx.borrow());
        assert_eq!(d.st.focus, Input);

        // Not while the slash palette or an overlay is open.
        d.st.stop_streaming();
        d.st.set_input("/he");
        d.press(BackTab);
        assert_eq!((d.st.focus, d.st.input.as_str()), (Input, "/he"));
        d.st.set_input("");
        super::open_procs_modal(&mut d.st);
        d.press(BackTab);
        assert_eq!(d.st.focus, Input);
    }

    fn buffer_row(buf: &ratatui::buffer::Buffer, y: usize) -> String {
        (0..buf.area.width).map(|x| buf[(x, y as u16)].symbol()).collect()
    }

    #[test]
    fn wide_button_toggles_inline_pan_in_place() {
        let (reply, code) = wide_reply();
        let mut d = Driver::new(&reply);
        let wrapped = d.st.visible_row_texts.clone();
        for _ in 0..2 {
            let hdr = d.row("[wide]");
            let (c0, c1) = d.st.visible_row_meta[hdr].view_col_range.unwrap();
            let label: String = (c0..=c1).map(|x| d.draw()[(x, hdr as u16)].symbol().to_string()).collect();
            assert_eq!(label, "[wide]");
            d.click(c1, hdr);
            assert!(matches!(d.st.overlay, super::Overlay::None));
            assert_eq!(d.st.focus, super::FocusMode::Browse);
            assert_eq!(d.st.selected_code, Some(WIDE_ID));
            assert_eq!(d.st.code_pan_x.get(&WIDE_ID), Some(&0));

            let hdr = d.row("[wrap]");
            let rows = &d.st.visible_row_texts;
            assert_eq!(rows[hdr], "  ┌─ text  [wrap]  [copy]  col 1");
            // 56 output columns - 3 for the gutter and indicator.
            assert_eq!(rows[hdr + 1], format!("  │ {}▶", &code[..53]));
            assert_eq!(rows[hdr + 2], "  │         short      # gap");
            assert!(rows[hdr + 3].contains("tail"));

            // Arrow keys immediately pan after clicking `[wide]`; drag-copy strips indicators.
            d.press(crossterm::event::KeyCode::Right);
            assert_eq!(d.st.code_pan_x.get(&WIDE_ID), Some(&4));
            assert_eq!(d.st.visible_row_texts[hdr + 1], format!("  │◀{}▶", &code[4..57]));
            d.st.selection_anchor = Some((hdr + 1, 0));
            d.st.selection_head = Some((hdr + 2, 59));
            let want = format!("{}\n    short      # gap", &code[4..57]);
            assert_eq!(d.st.extract_selected_text(), Some(want));
            d.st.selection_head = Some((hdr + 1, 59));
            assert_eq!(d.st.extract_selected_text().as_deref(), Some(&code[4..57]));
            d.st.clear_selection();

            d.click(d.st.visible_row_meta[hdr].view_col_range.unwrap().0, hdr);
            assert!(d.st.code_pan_x.is_empty());
            assert_eq!(d.st.focus, super::FocusMode::Input);
            assert_eq!(d.st.visible_row_texts, wrapped);
        }
    }

    #[test]
    fn browse_keys_pan_wrap_and_copy_code() {
        use crossterm::event::KeyCode::{self, *};
        use super::state::BrowseTarget;
        let (reply, code) = wide_reply();
        let mut d = Driver::new(&reply);
        d.press(BackTab);
        assert_eq!(d.st.browse_target(), Some(BrowseTarget::Code(1, 1)));
        assert!(d.st.visible_row_texts[23].contains("←/→:pan  w:wrap  c:copy"));
        let hdr = d.row("[wide]");
        assert_eq!(d.draw()[(2, hdr as u16)].bg, ratatui::style::Color::Yellow);
        let max = 123 - 53;
        let steps: [(KeyCode, Option<usize>); 19] = [
            (Left, None),
            (Right, Some(4)),
            (Char('L'), Some(8)),
            (Left, Some(4)),
            (Char('h'), Some(0)),
            (Left, Some(0)),
            (Char('$'), Some(max)),
            (Right, Some(max)),
            (Char('0'), Some(0)),
            (End, Some(max)),
            (Home, Some(0)),
            (Right, Some(4)),
            (Char('w'), None),
            (Char('w'), Some(0)),
            (Enter, None),
            (Char(' '), Some(0)),
            (Enter, None),
            (End, Some(max)),
            (Char('c'), Some(max)),
        ];
        for (i, (key, want)) in steps.into_iter().enumerate() {
            d.press(key);
            assert_eq!(d.st.code_pan_x.get(&WIDE_ID).copied(), want, "#{i} {key:?}");
        }
        assert!(d.st.visible_row_texts[d.row("[wrap]") + 1].ends_with("END"));
        assert_eq!(super::clip::TEST_CLIPBOARD.take(), Some(code));
        assert!(d.st.active_status_notice().unwrap().contains("code block"));

        // A stale offset past the end does not make the next pan look stuck.
        d.st.code_pan_x.insert(WIDE_ID, 9_999);
        d.press(Left);
        assert_eq!(d.st.code_pan_x[&WIDE_ID], max - 4);

        // Ctrl chords are not pan keys, and leaving Browse removes the highlight.
        let ctrl_w = crossterm::event::KeyEvent::new(Char('w'), super::KeyModifiers::CONTROL);
        d.event(crossterm::event::Event::Key(ctrl_w));
        assert!(d.st.code_pan_x.contains_key(&WIDE_ID));
        d.press(Esc);
        let hdr = d.row("[wrap]");
        assert_ne!(d.draw()[(2, hdr as u16)].bg, ratatui::style::Color::Yellow);
    }

    #[test]
    fn browse_steps_through_blocks_and_code_keeping_them_visible() {
        use super::state::{Block, BrowseTarget::{Block as B, Code}};
        use crossterm::event::KeyCode::{BackTab, Down, Up};
        let long = "x".repeat(100);
        let filler = "line\n\n".repeat(40);
        let fence = format!("```text\n{long}\n```\n");
        let mut d = Driver::new(&format!("{fence}{filler}{fence}{filler}"));
        d.st.blocks.push(Block::Thinking {
            text: "t".into(),
            text_blob: None,
            text_chars: None,
            expanded: false,
        });
        d.st.apply_agent_event(super::AgentEvent::TextDelta(format!("{fence}{filler}")));
        d.draw();
        d.st.jump_bottom();
        d.draw();
        let order = [Code(1, 0), Code(1, 1), B(2), Code(3, 0)];
        assert_eq!(d.st.browse_targets(), order);
        d.press(BackTab);
        let up = [Up, Up, Up, Up].into_iter().zip([B(2), Code(1, 1), Code(1, 0), Code(1, 0)]);
        let down = [Down; 4].into_iter().zip([Code(1, 1), B(2), Code(3, 0), Code(3, 0)]);
        assert_eq!(d.st.browse_target(), Some(Code(3, 0)));
        for (key, want) in up.chain(down) {
            d.press(key);
            assert_eq!(d.st.browse_target(), Some(want));
            match want {
                Code(b, c) => {
                    let on = |m: &super::state::RowCopyMeta| {
                        m.view_col_range.is_some() && m.code_block_id == Some((b, c))
                    };
                    assert!(d.st.visible_row_meta.iter().any(on), "{want:?} {:#?}", d.st.visible_row_texts);
                }
                B(b) => assert!(d.st.visible_row_blocks.contains(&Some(b))),
            }
        }
    }

    #[test]
    fn trackpad_swipe_pans_code_in_place() {
        use crossterm::event::MouseEventKind::{ScrollLeft, ScrollRight};
        let (reply, _) = wide_reply();
        let mut d = Driver::new(&reply);
        let x = |d: &Driver| d.st.code_pan_x.get(&WIDE_ID).copied();
        let tail = d.row("tail");
        d.mouse(ScrollRight, 10, tail);
        let fits = d.row("fits");
        d.mouse(ScrollRight, 10, fits);
        let body = d.row("[wide]") + 1;
        d.mouse(ScrollLeft, 10, body);
        assert!(d.st.code_pan_x.is_empty());
        for (kind, want) in [(ScrollRight, 4), (ScrollRight, 8), (ScrollLeft, 4)] {
            d.mouse(kind, 10, body);
            assert_eq!(x(&d), Some(want));
        }
        // Elsewhere, an unwrapped block on screen is panned.
        d.mouse(ScrollLeft, 10, 0);
        assert_eq!(x(&d), Some(0));
        // An overlay swallows swipes.
        super::open_procs_modal(&mut d.st);
        d.mouse(ScrollRight, 10, 0);
        assert_eq!(x(&d), Some(0));
        d.st.overlay = super::Overlay::None;
        // Browse selection.
        d.st.code_pan_x.clear();
        d.press(crossterm::event::KeyCode::BackTab);
        d.mouse(ScrollRight, 10, 0);
        assert_eq!(x(&d), Some(4));
    }

    #[test]
    fn code_pan_invalidates_only_its_block_and_follows_history() {
        let (reply, _) = wide_reply();
        let mut d = Driver::new(&reply);
        d.st.push_user_turn("q2".into());
        d.st.apply_agent_event(super::AgentEvent::TextDelta(reply.clone()));
        d.draw();
        let misses = |d: &mut Driver| {
            let before = d.st.render_cache.misses;
            d.draw();
            let first = d.st.render_cache.misses - before;
            d.draw();
            assert_eq!(d.st.render_cache.misses - before, first, "second frame is cached");
            first
        };
        assert_eq!(misses(&mut d), 0);
        d.st.code_pan_x.insert(WIDE_ID, 0);
        assert_eq!(misses(&mut d), 1);
        d.st.code_pan_x.insert(WIDE_ID, 4);
        assert_eq!(misses(&mut d), 1);
        d.st.selected_code = Some(WIDE_ID);
        assert_eq!(misses(&mut d), 0, "no highlight outside Browse mode");
        d.st.focus = super::FocusMode::Browse;
        assert_eq!(misses(&mut d), 1);
        d.st.selected_code = Some((3, 1));
        assert_eq!(misses(&mut d), 2);
        d.st.code_pan_x.remove(&WIDE_ID);
        assert_eq!(misses(&mut d), 1);

        // Older history (here: the load banner) shifts block indices.
        d.st.code_pan_x.insert(WIDE_ID, 8);
        d.st.attach_session_store(None, Some("parent".into()));
        assert_eq!((d.st.code_pan_x.get(&(2, 1)), d.st.code_pan_x.len()), (Some(&8), 1));
        assert_eq!(d.st.selected_code, Some((4, 1)));
        d.draw();
        let mut ids = d.st.visible_row_meta.iter().filter_map(|m| m.code_block_id);
        assert!(ids.all(|(b, _)| b == 2 || b == 4));
        d.st.replace_timeline(&[]);
        assert!(d.st.code_pan_x.is_empty() && d.st.selected_code.is_none());
    }

    #[test]
    fn strip_ansi_removes_escapes_and_controls() {
        let strip = super::strip_ansi;
        assert_eq!(strip("\x1b[1;31mred\x1b[0m \x1b[38:2::1:2:3mx\x1b[K"), "red x");
        assert_eq!(strip("\x1b]0;title\x07a\x1b]8;;http://x\x1b\\link\x1b]8;;\x1b\\"), "alink");
        assert_eq!(strip("\x1bPq#0\x1b\\b\x1b(Bc\x1b7d\u{9b}1me"), "bcde");
        assert_eq!(strip("a\x08ab\x00\x07\tc"), "ab\tc");
        assert_eq!(strip("你好\x1b[2m，世界"), "你好，世界");
        // Truncated or malformed sequences.
        assert_eq!(strip("a\x1b"), "a");
        assert_eq!(strip("a\x1b[12"), "a");
        assert_eq!(strip("a\x1b[1幫"), "a幫");
    }

    #[test]
    fn line_splitter_normalizes_newlines_and_progress() {
        // Chunk boundaries must not matter.
        let split = |input: &[u8], size: usize| {
            let mut s = super::LineSplitter::default();
            let mut out = Vec::new();
            input.chunks(size).for_each(|c| s.push(c, &mut out));
            out.extend(s.finish());
            out
        };
        for size in [1, 2, 3, 100] {
            assert_eq!(split("a\r\n\n你好\x1b[0m\nb".as_bytes(), size), ["a", "", "你好", "b"]);
            assert_eq!(split(b"1%\r50%\r100%\nend\n", size), ["100%", "end"]);
            assert_eq!(split(b"1%\r100%\r\x1b[K\nx\r\r\n", size), ["100%", "x"]);
            assert_eq!(split(b"1%\r2%\r", size), ["2%"]);
        }
        let mut s = super::LineSplitter::default();
        s.push(b"1%\r2%\r3", &mut Vec::new());
        assert_eq!(s.sample_progress().as_deref(), Some("2%"));
        assert_eq!(s.sample_progress(), None);

        let big = "幫".repeat(10_000);
        let parts = split(big.as_bytes(), 1_000);
        assert!(parts.len() > 1);
        assert_eq!(parts.concat(), big);
    }

    /// Feed job events into `st` until every job has finished.
    async fn run_jobs(
        st: &mut super::AppState,
        rx: &mut tokio::sync::mpsc::UnboundedReceiver<super::ShellEvent>,
        cmd_tx: &tokio::sync::mpsc::UnboundedSender<super::WorkerCmd>,
    ) {
        tokio::time::timeout(std::time::Duration::from_secs(20), async {
            while st.shell_jobs.iter().any(|j| j.is_running()) {
                let ev = rx.recv().await.unwrap();
                super::handle_shell_event(st, ev, cmd_tx);
            }
        })
        .await
        .expect("jobs finish");
    }

    #[tokio::test]
    async fn background_shell_jobs_run_concurrently_and_stop_as_a_group() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        let dir = tempfile::tempdir().unwrap();
        let mut st = super::AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut tasks = tokio::task::JoinSet::new();
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let (cancel_tx, _cancel_rx) = tokio::sync::watch::channel(false);

        for cmd in ["printf '\\033[31mout\\033[0m\\n'; pwd; echo err >&2; exit 3", "sleep 300 & sleep 300; true"] {
            super::spawn_shell_job(&mut st, cmd.into(), dir.path(), &tx, &mut tasks);
        }
        let pid = st.shell_jobs[1].pid.unwrap();
        let log = crate::procs::proc_log_path(pid);
        assert!(log.exists(), "log available while running");

        // Jobs start in the background; clicking a row opens its panel.
        assert!(matches!(st.overlay, super::Overlay::None));
        let click = |st: &mut super::AppState, block: usize| {
            use crossterm::event::{Event, MouseButton, MouseEvent, MouseEventKind};
            let mut t = ratatui::Terminal::new(ratatui::backend::TestBackend::new(100, 24)).unwrap();
            t.draw(|f| super::render::draw(f, st)).unwrap();
            let row = st.visible_row_blocks.iter().position(|b| *b == Some(block)).unwrap() as u16;
            for kind in [MouseEventKind::Down(MouseButton::Left), MouseEventKind::Up(MouseButton::Left)] {
                let ev = MouseEvent { kind, column: 6, row, modifiers: KeyModifiers::NONE };
                super::handle_term_event(st, Event::Mouse(ev), &cmd_tx, &cancel_tx, &mut false);
            }
        };
        click(&mut st, 1);
        assert_eq!(st.visible_shell_job().and_then(|j| j.pid), Some(pid));

        // Ctrl+C in the panel stops the visible job's whole group and does not quit zoe.
        let key = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        super::handle_key(&mut st, key, &cmd_tx, &cancel_tx, &mut false);
        assert_eq!(st.active_status_notice(), Some(format!("sent SIGTERM to pid {pid}").as_str()));
        run_jobs(&mut st, &mut rx, &cmd_tx).await;
        super::handle_key(&mut st, key, &cmd_tx, &cancel_tx, &mut false);
        assert!(!st.should_quit);
        assert!(!log.exists(), "log removed on exit");
        assert!(super::signal_group(pid, 0).is_err(), "no survivors");
        assert_eq!(st.shell_jobs[1].exit_ok, Some(false));

        let job = &st.shell_jobs[0];
        assert_eq!((job.exit_desc.as_deref(), job.exit_ok), (Some("exit 3"), Some(false)));
        let wd = dir.path().canonicalize().unwrap();
        for line in ["out", "err"] {
            assert!(job.lines.iter().any(|l| l == line), "{line:?} not in {:?}", job.lines);
        }
        assert!(job.lines.iter().any(|l| std::path::Path::new(l).canonicalize().is_ok_and(|p| p == wd)));
        assert_eq!(st.blocks.len(), 2, "one row per job");
        // Each exit is also persisted as a notice.
        let (mut notices, mut persisted) = (Vec::new(), Vec::new());
        for block in &st.blocks {
            let super::state::Block::ShellJob { command, running: false, exit_desc: Some(d), exit_ok: Some(false), .. } = block
            else { panic!("{block:?}") };
            notices.push(format!("$ {}  ({d})", super::shell_cmd_preview(command)));
            let Ok(super::WorkerCmd::RecordNotice { text, is_error: true }) = cmd_rx.try_recv() else { panic!() };
            persisted.push(text);
        }
        notices.sort();
        persisted.sort();
        assert_eq!(notices, persisted);
        assert!(cmd_rx.try_recv().is_err());

        let key = KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE);
        super::handle_key(&mut st, key, &cmd_tx, &cancel_tx, &mut false);
        assert!(matches!(st.overlay, super::Overlay::None));

        // Finished jobs open the same way.
        click(&mut st, 0);
        assert_eq!(st.visible_shell_job().map(|j| j.id), Some(st.shell_jobs[0].id));
    }

    #[tokio::test]
    async fn quitting_stops_running_jobs() {
        let dir = tempfile::tempdir().unwrap();
        let mut st = super::AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut tasks = tokio::task::JoinSet::new();
        super::spawn_shell_job(&mut st, "sleep 300".into(), dir.path(), &tx, &mut tasks);
        let pid = st.shell_jobs[0].pid.unwrap();
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        super::stop_shell_jobs(&mut st, &mut rx, tasks, &cmd_tx).await;
        assert!(matches!(cmd_rx.try_recv(), Ok(super::WorkerCmd::RecordNotice { text, is_error: true })
            if text.starts_with("$ sleep 300  (")));
        assert!(super::signal_group(pid, 0).is_err());
        assert!(!crate::procs::proc_log_path(pid).exists());
    }

    #[test]
    fn shell_cmd_preview_truncates_to_one_line() {
        assert_eq!(super::shell_cmd_preview("ls -la"), "ls -la");
        assert_eq!(super::shell_cmd_preview("ls\npwd"), "ls…");
        assert_eq!(super::shell_cmd_preview(&"x".repeat(81)), format!("{}…", "x".repeat(80)));
    }

    #[test]
    fn option_word_shortcuts_do_not_insert_letters() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        let mut st = super::AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let (cancel_tx, _cancel_rx) = tokio::sync::watch::channel(false);
        let mut all_expanded = false;

        st.paste_text("hello world foo");
        assert_eq!(st.cursor_byte, 15);

        // macOS Option+Left (ESC b -> Alt+b) jumps left one word without inserting 'b'.
        super::handle_key(
            &mut st,
            KeyEvent::new(KeyCode::Char('b'), KeyModifiers::ALT),
            &cmd_tx,
            &cancel_tx,
            &mut all_expanded,
        );
        assert_eq!(st.input, "hello world foo");
        assert_eq!(&st.input[st.cursor_byte..], "foo");

        // macOS Option+Right (ESC f -> Alt+f) jumps right one word without inserting 'f'.
        super::handle_key(
            &mut st,
            KeyEvent::new(KeyCode::Char('f'), KeyModifiers::ALT),
            &cmd_tx,
            &cancel_tx,
            &mut all_expanded,
        );
        assert_eq!(st.input, "hello world foo");
        assert_eq!(st.cursor_byte, 15);

        // Option+Backspace (Alt+Backspace) deletes the previous word.
        super::handle_key(
            &mut st,
            KeyEvent::new(KeyCode::Backspace, KeyModifiers::ALT),
            &cmd_tx,
            &cancel_tx,
            &mut all_expanded,
        );
        assert_eq!(st.input, "hello world ");

        // Unhandled Alt+x must not insert stray ASCII letters.
        super::handle_key(
            &mut st,
            KeyEvent::new(KeyCode::Char('x'), KeyModifiers::ALT),
            &cmd_tx,
            &cancel_tx,
            &mut all_expanded,
        );
        assert_eq!(st.input, "hello world ");
    }

    #[test]
    fn ctrl_and_alt_shortcuts_ignore_capslock_and_shift() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

        let mut st = super::AppState::new("m".into(), "s".into(), "/w".into(), 8080, true, &[]);
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let (cancel_tx, _cancel_rx) = tokio::sync::watch::channel(false);
        let mut all_expanded = false;

        // Normal uppercase letter (CapsLock / Shift without Ctrl/Alt) still types uppercase.
        super::handle_key(
            &mut st,
            KeyEvent::new(KeyCode::Char('R'), KeyModifiers::SHIFT),
            &cmd_tx,
            &cancel_tx,
            &mut all_expanded,
        );
        assert_eq!(st.input, "R");

        // Ctrl+Shift+R and Ctrl+R (CapsLock) both trigger inline rewind.
        for mods in [
            KeyModifiers::CONTROL | KeyModifiers::SHIFT,
            KeyModifiers::CONTROL,
        ] {
            super::handle_key(
                &mut st,
                KeyEvent::new(KeyCode::Char('R'), mods),
                &cmd_tx,
                &cancel_tx,
                &mut all_expanded,
            );
            assert!(
                matches!(cmd_rx.try_recv(), Ok(super::WorkerCmd::LoadRewindView { branch: None })),
                "expected LoadRewindView for Ctrl+'R' with mods {mods:?}"
            );
        }

        // Alt+B with uppercase 'B' (CapsLock) still jumps word left without inserting 'B'.
        st.input.clear();
        st.cursor_byte = 0;
        st.paste_text("alpha beta");
        super::handle_key(
            &mut st,
            KeyEvent::new(KeyCode::Char('B'), KeyModifiers::ALT),
            &cmd_tx,
            &cancel_tx,
            &mut all_expanded,
        );
        assert_eq!(st.input, "alpha beta");
        assert_eq!(&st.input[st.cursor_byte..], "beta");

        // Ctrl+C with uppercase 'C' (CapsLock) still quits when idle.
        super::handle_key(
            &mut st,
            KeyEvent::new(KeyCode::Char('C'), KeyModifiers::CONTROL),
            &cmd_tx,
            &cancel_tx,
            &mut all_expanded,
        );
        assert!(st.should_quit);
    }
}
