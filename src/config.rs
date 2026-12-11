use crate::secrets;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderKind {
    #[serde(alias = "openai")]
    OpenAi,
    Anthropic,
    Gemini,
    #[serde(rename = "opencode-go", alias = "opencode_go", alias = "opencode")]
    OpenCodeGo,
    #[serde(rename = "openrouter", alias = "open_router")]
    OpenRouter,
    Codex,
    /// Agent Client Protocol (v1) stdio agent such as Google Antigravity (`agy acp`).
    #[serde(rename = "acp")]
    Acp,
    /// Claude Code CLI (`claude -p` stream-json) running its own tools inside zoe's sandbox.
    #[serde(rename = "claude-code", alias = "claude")]
    ClaudeCode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CacheStyle {
    #[default]
    Off,
    TopLevel,
    ContentPart,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProfile {
    pub provider: ProviderKind,
    pub model: String,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    /// Name of the secret stored in `~/.config/zoe/secrets/<name>.key` (via `zoe auth set <name>`).
    #[serde(default)]
    pub secret: Option<String>,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Optional thinking token budget (used by Anthropic extended thinking).
    #[serde(default)]
    pub thinking_budget: Option<u32>,
    /// Optional reasoning effort (`minimal`, `low`, `medium`, `high`, `xhigh`).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Extra HTTP headers sent on every request.
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// Optional header name carrying the current session id (e.g. `x-opencode-session`).
    #[serde(default)]
    pub session_header: Option<String>,
    /// Whether to echo assistant `reasoning_content` back on multi-step tool calls.
    #[serde(default)]
    pub reasoning_passback: Option<bool>,
    /// Prompt caching annotation dialect (`off`, `top-level`, `content-part`).
    #[serde(default)]
    pub cache_style: Option<CacheStyle>,
    /// Agent executable: ACP (`provider = "acp"`, defaults to `agy`) or Claude Code
    /// (`provider = "claude-code"`, defaults to `claude`).
    #[serde(default)]
    pub command: Option<String>,
    /// ACP agent arguments (default to the `agy` preset args when `command` is omitted), or
    /// extra `claude` arguments appended after zoe's protocol flags.
    #[serde(default)]
    pub args: Vec<String>,
    /// Effort levels offered by `/effort` and the `/model` picker for this profile
    /// (empty: provider defaults, or the live list an ACP agent reports).
    #[serde(default)]
    pub efforts: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GuardConfig {
    /// Hosts pre-approved for outbound mutating requests (e.g. LLM endpoints for sub-agents
    /// like `claude -p` or `codex exec`: `api.anthropic.com`, `chatgpt.com`).
    #[serde(default)]
    pub allow_hosts: Vec<String>,
    /// `host:port` endpoints pre-approved for raw TCP CONNECT passthrough (e.g. SSH to
    /// trusted servers or private Gitea `100.64.0.1:2222`). Bare hosts default to `:22`.
    #[serde(default)]
    pub allow_tcp: Vec<String>,
}

/// Harness-managed auto-compaction thresholds (`[context]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ContextConfig {
    /// Prompt size (tokens) at which the harness asks the model to wrap up and compacts after
    /// the turn. `0` disables auto-compact.
    pub compact_at_tokens: u64,
    /// Extra headroom past `compact_at_tokens`; reaching `compact_at_tokens +
    /// compact_buffer_tokens` mid-turn forces an immediate compaction.
    pub compact_buffer_tokens: u64,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            compact_at_tokens: 300_000,
            compact_buffer_tokens: 50_000,
        }
    }
}

/// Idle prompt-cache keepwarm (`[cache]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CacheConfig {
    /// Idle seconds between keepwarm pings. `0` disables keepwarm. There is no max duration:
    /// pings stop only once the cache is observed cold or unreachable.
    pub keepwarm_secs: u64,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self { keepwarm_secs: 0 }
    }
}

/// Rolling project brief (`[brief]`) kept in `<workdir>/.zoe/brief.md`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BriefConfig {
    /// Keep `.zoe/brief.md` updated after each turn and pick it up on `/clear`.
    pub enabled: bool,
    /// Profile used for background brief updates. `None` picks `deepseek` when that profile
    /// is configured, otherwise the active profile.
    pub profile: Option<String>,
    /// Hard cap on the brief size in characters.
    pub max_chars: usize,
}

impl Default for BriefConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            profile: None,
            max_chars: 8000,
        }
    }
}

impl BriefConfig {
    /// Profile name for background brief updates; `None` means the active profile.
    pub fn resolve_profile(&self, cfg: &FileConfig) -> Option<String> {
        self.profile
            .clone()
            .or_else(|| cfg.models.contains_key("deepseek").then(|| "deepseek".to_string()))
    }
}

/// Read-only `Web` tool tuning (`[web]`). Keys come from the vault / env, never from here.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WebConfig {
    /// Max characters returned from a page fetch.
    pub fetch_cap: usize,
    /// Per-request HTTP timeout in seconds.
    pub timeout_secs: u64,
    /// Gemini model used for Google Search grounding.
    pub gemini_model: String,
}

impl Default for WebConfig {
    fn default() -> Self {
        Self {
            fetch_cap: 16_000,
            timeout_secs: 20,
            gemini_model: "gemini-2.5-flash".into(),
        }
    }
}

/// Subprocess hygiene (`[procs]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ProcsConfig {
    /// Reap orphan process groups left behind by dead zoe sessions on startup (default true).
    pub reap_orphans_on_start: bool,
    /// Auto-terminate idle child subtrees after this many minutes of zero CPU activity
    /// and no active ESTABLISHED TCP connections (default 0 = disabled).
    pub idle_reap_mins: u64,
    /// Case-insensitive command substrings that are never auto-reaped by the idle reaper.
    pub keep_patterns: Vec<String>,
    /// Hibernate (kill) an idle persistent agent subprocess (`agy acp`, `claude`) after this
    /// many minutes without user activity; the next prompt respawns and resumes it
    /// (default 10, 0 = disabled).
    pub agent_idle_mins: u64,
}

impl Default for ProcsConfig {
    fn default() -> Self {
        Self {
            reap_orphans_on_start: true,
            idle_reap_mins: 0,
            keep_patterns: Vec::new(),
            agent_idle_mins: 10,
        }
    }
}

/// CoW snapshot retention (`[snapshots]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SnapshotsConfig {
    /// Soft target number of timeline steps to retain (default 200, 0 = disabled / keep all
    /// steps). Compaction triggers once the timeline exceeds `max_steps` by 25% (hysteresis)
    /// and always keeps `current_step` and every step newer than it.
    pub max_steps: usize,
}

impl Default for SnapshotsConfig {
    fn default() -> Self {
        Self { max_steps: 200 }
    }
}

/// User-configured Law 2 sandbox overrides (`[sandbox]`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SandboxFileConfig {
    /// Extra paths (files or directories; leading `~/` expanded) denied for writes
    /// inside the Law 2 sandbox (e.g. `["~/Library/LaunchAgents", "~/.local/bin"]`).
    pub protected_write_paths: Vec<String>,
}

/// Host-only structured hook delivery (`[hooks]`, see `crate::inbox` and `zoe hook`).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct HooksConfig {
    /// Max times the same `(source, ref)` may auto-trigger a workspace within 24h
    /// before the loop guard refuses delivery (default 3; 0 = unlimited).
    pub max_triggers_per_ref: u32,
    /// Trusted instruction templates keyed by hook `kind` (e.g. `"issue.needs_fix"`).
    /// A workspace's `.zoe/hooks.toml` overrides entries with the same `kind`.
    pub templates: BTreeMap<String, String>,
}

impl Default for HooksConfig {
    fn default() -> Self {
        Self {
            max_triggers_per_ref: crate::inbox::DEFAULT_MAX_TRIGGERS_PER_REF,
            templates: BTreeMap::new(),
        }
    }
}

/// Expand a leading `~` / `~/` using `HOME`; other paths are returned unchanged.
pub fn expand_tilde(raw: &str) -> PathBuf {
    let home = std::env::var_os("HOME").filter(|h| !h.is_empty());
    match (raw, home) {
        ("~", Some(h)) => PathBuf::from(h),
        (r, Some(h)) if r.starts_with("~/") => PathBuf::from(h).join(&r[2..]),
        (r, _) => PathBuf::from(r),
    }
}

pub const DEFAULT_MAX_TOOL_ROUNDS: usize = 100;

/// When a running TUI should automatically reload into a rebuilt `zoe` binary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoReloadMode {
    /// Never auto-reload; show `↑ /reload` badge and wait for manual `/reload` (default).
    #[default]
    Off,
    /// Auto-reload on the next human prompt whenever the binary changed and passes `--version` preflight.
    OnPrompt,
    /// Auto-reload on the next human prompt only after `zoe verify` has stamped the new binary.
    Verified,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FileConfig {
    pub default_model: Option<String>,
    /// Max API tool-call rounds per user turn (default 100; 0 disables the cap).
    pub max_tool_rounds: usize,
    /// Opt-in reload into a rebuilt binary on the next human prompt (default `"off"`).
    pub auto_reload: AutoReloadMode,
    pub guard: GuardConfig,
    pub context: ContextConfig,
    pub cache: CacheConfig,
    pub brief: BriefConfig,
    pub web: WebConfig,
    pub procs: ProcsConfig,
    pub snapshots: SnapshotsConfig,
    pub sandbox: SandboxFileConfig,
    pub hooks: HooksConfig,
    pub models: BTreeMap<String, ModelProfile>,
}

impl Default for FileConfig {
    fn default() -> Self {
        Self {
            default_model: None,
            max_tool_rounds: DEFAULT_MAX_TOOL_ROUNDS,
            auto_reload: AutoReloadMode::Off,
            guard: GuardConfig::default(),
            context: ContextConfig::default(),
            cache: CacheConfig::default(),
            brief: BriefConfig::default(),
            web: WebConfig::default(),
            procs: ProcsConfig::default(),
            snapshots: SnapshotsConfig::default(),
            sandbox: SandboxFileConfig::default(),
            hooks: HooksConfig::default(),
            models: BTreeMap::new(),
        }
    }
}

/// Fully resolved runtime model settings ready to construct a provider.
#[derive(Debug, Clone)]
pub struct ResolvedModel {
    pub name: String,
    pub provider: ProviderKind,
    pub model: String,
    pub base_url: String,
    pub api_key: String,
    pub max_tokens: u32,
    pub thinking_budget: Option<u32>,
    pub reasoning_effort: Option<String>,
    pub headers: BTreeMap<String, String>,
    pub session_header: Option<String>,
    pub reasoning_passback: bool,
    pub cache_style: CacheStyle,
    /// Agent executable (only for `ProviderKind::Acp` / `ProviderKind::ClaudeCode`).
    pub command: Option<String>,
    /// ACP agent arguments, or extra `claude` arguments (`ProviderKind::ClaudeCode`).
    pub args: Vec<String>,
    /// Effort levels configured for this profile (`config.toml` `efforts`; empty if unset).
    pub efforts: Vec<String>,
}

/// Fallback effort levels per provider when neither the live agent nor `config.toml` list any.
pub fn default_efforts_for_provider(provider: ProviderKind) -> &'static [&'static str] {
    match provider {
        ProviderKind::ClaudeCode => &["low", "medium", "high", "max"],
        ProviderKind::Codex | ProviderKind::OpenAi => &["low", "medium", "high", "xhigh"],
        ProviderKind::Acp | ProviderKind::Gemini => &["low", "medium", "high"],
        ProviderKind::Anthropic | ProviderKind::OpenRouter | ProviderKind::OpenCodeGo => &[],
    }
}

/// Configured efforts (trimmed, non-empty, deduped in order) or the provider defaults.
pub fn effective_efforts(configured: &[String], provider: ProviderKind) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for e in configured.iter().map(|e| e.trim()).filter(|e| !e.is_empty()) {
        if !out.iter().any(|o| o == e) {
            out.push(e.to_string());
        }
    }
    if out.is_empty() {
        out = default_efforts_for_provider(provider)
            .iter()
            .map(|e| e.to_string())
            .collect();
    }
    out
}

/// Built-in ACP agent (Google Antigravity) launched by the `agy` preset.
pub const AGY_COMMAND: &str = "agy";
pub const AGY_ARGS: [&str; 3] = ["acp", "--dangerously-skip-permissions", "--disable-telemetry"];

/// Claude Code executable launched by `provider = "claude-code"` profiles.
pub const CLAUDE_COMMAND: &str = "claude";

/// `(command, args)` for an external agent profile (`None`/empty for LLM providers).
fn agent_command(provider: ProviderKind, command: Option<&str>, args: &[String]) -> (Option<String>, Vec<String>) {
    match provider {
        ProviderKind::Acp => acp_command(command, args),
        ProviderKind::ClaudeCode => (
            Some(command.unwrap_or(CLAUDE_COMMAND).to_string()),
            args.to_vec(),
        ),
        _ => (None, Vec::new()),
    }
}

/// `(command, args)` for an ACP profile: explicit values win, otherwise the `agy` preset.
fn acp_command(command: Option<&str>, args: &[String]) -> (Option<String>, Vec<String>) {
    match command {
        Some(c) => (Some(c.to_string()), args.to_vec()),
        None if args.is_empty() => (
            Some(AGY_COMMAND.to_string()),
            AGY_ARGS.iter().map(|a| a.to_string()).collect(),
        ),
        None => (Some(AGY_COMMAND.to_string()), args.to_vec()),
    }
}

/// CLI override options for model resolution.
#[derive(Debug, Clone, Default)]
pub struct ModelOverrides {
    pub model: Option<String>,
    pub provider: Option<ProviderKind>,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub reasoning_effort: Option<String>,
}

pub fn default_config_path() -> Option<PathBuf> {
    secrets::config_dir().map(|d| d.join("config.toml"))
}

/// Fingerprints of binaries that passed `zoe verify` (`auto_reload = "verified"`), next to
/// `config.toml`. Write-protected from the agent like the config itself.
pub fn verified_binary_stamp_path() -> Option<PathBuf> {
    secrets::config_dir().map(|d| d.join("verified-binary.stamp"))
}

pub fn load_file_config(path: Option<&Path>) -> Result<FileConfig> {
    let Some(p) = path.map(PathBuf::from).or_else(default_config_path) else {
        return Ok(FileConfig::default());
    };
    if !p.exists() {
        return Ok(FileConfig::default());
    }
    let raw = std::fs::read_to_string(&p)
        .with_context(|| format!("read config {}", p.display()))?;
    let cfg: FileConfig =
        toml::from_str(&raw).with_context(|| format!("parse config {}", p.display()))?;
    Ok(cfg)
}

/// Normalize a raw TCP target (e.g. `mybox`, `user@mybox:2222`, `ssh://git@gitea:2222`)
/// into canonical lowercase `host:port` form (defaulting to port `22` when omitted).
/// Returns `None` if empty or malformed.
pub fn normalize_tcp_target(raw: &str) -> Option<String> {
    let mut s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(rest) = s.strip_prefix("ssh://") {
        s = rest;
    } else if let Some(rest) = s.strip_prefix("tcp://") {
        s = rest;
    }
    if let Some(idx) = s.find('/') {
        s = &s[..idx];
    }
    if let Some(idx) = s.rfind('@') {
        s = &s[idx + 1..];
    }
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    if s.starts_with('[') {
        let close = s.find(']')?;
        let host = s[1..close].trim().to_ascii_lowercase();
        if host.is_empty() {
            return None;
        }
        let rest = &s[close + 1..];
        let port: u16 = if rest.is_empty() {
            22
        } else {
            rest.strip_prefix(':')?.parse().ok()?
        };
        if port == 0 {
            return None;
        }
        return Some(format!("[{host}]:{port}"));
    }
    let (host_raw, port) = if let Some((h, p)) = s.rsplit_once(':') {
        if h.contains(':') {
            // Unbracketed IPv6 literal without explicit port.
            (s, 22u16)
        } else {
            let port: u16 = p.parse().ok()?;
            (h, port)
        }
    } else {
        (s, 22u16)
    };
    let host = host_raw.trim().to_ascii_lowercase();
    if host.is_empty() || port == 0 {
        return None;
    }
    if host.contains(':') {
        Some(format!("[{host}]:{port}"))
    } else {
        Some(format!("{host}:{port}"))
    }
}

/// Persist one or more hosts into `[guard].allow_hosts` in `config.toml` while preserving
/// existing comments and formatting. Returns the hosts that were newly added.
pub fn persist_allow_hosts(path: Option<&Path>, hosts: &[String]) -> Result<Vec<String>> {
    let normalized: Vec<String> = hosts
        .iter()
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| !h.is_empty())
        .collect();
    persist_guard_list(path, "allow_hosts", &normalized, |cfg| &cfg.guard.allow_hosts)
}

/// Persist one or more `host:port` endpoints into `[guard].allow_tcp` in `config.toml` while
/// preserving existing comments and formatting. Returns the targets that were newly added.
pub fn persist_allow_tcp(path: Option<&Path>, targets: &[String]) -> Result<Vec<String>> {
    let normalized: Vec<String> = targets
        .iter()
        .filter_map(|t| normalize_tcp_target(t))
        .collect();
    persist_guard_list(path, "allow_tcp", &normalized, |cfg| &cfg.guard.allow_tcp)
}

fn persist_guard_list(
    path: Option<&Path>,
    key: &str,
    items: &[String],
    extract: impl Fn(&FileConfig) -> &[String],
) -> Result<Vec<String>> {
    let p = path
        .map(PathBuf::from)
        .or_else(default_config_path)
        .ok_or_else(|| anyhow::anyhow!("cannot determine zoe config path"))?;
    let raw = if p.exists() {
        std::fs::read_to_string(&p).with_context(|| format!("read config {}", p.display()))?
    } else {
        String::new()
    };
    let existing: FileConfig = if raw.trim().is_empty() {
        FileConfig::default()
    } else {
        toml::from_str(&raw).with_context(|| format!("parse config {}", p.display()))?
    };

    let mut merged: Vec<String> = extract(&existing).to_vec();
    let mut added = Vec::new();
    for item in items {
        if item.is_empty() {
            continue;
        }
        if !merged.iter().any(|e| e.eq_ignore_ascii_case(item)) {
            merged.push(item.clone());
            added.push(item.clone());
        }
    }
    if added.is_empty() {
        return Ok(added);
    }

    let formatted = format_guard_list_toml(key, &merged);
    let updated = splice_guard_list(&raw, key, &formatted);
    // Validate before touching disk so we never write malformed TOML.
    let _: FileConfig = toml::from_str(&updated)
        .context("internal error: updated config.toml failed validation")?;
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = p.with_extension("toml.tmp");
    std::fs::write(&tmp, &updated).with_context(|| format!("write {}", tmp.display()))?;
    std::fs::rename(&tmp, &p).with_context(|| format!("replace {}", p.display()))?;
    Ok(added)
}

fn format_guard_list_toml(key: &str, items: &[String]) -> String {
    let quoted: Vec<String> = items
        .iter()
        .map(|h| serde_json::to_string(h).unwrap_or_else(|_| format!("\"{h}\"")))
        .collect();
    if quoted.len() <= 2 {
        format!("{key} = [{}]", quoted.join(", "))
    } else {
        format!("{key} = [\n  {},\n]", quoted.join(",\n  "))
    }
}

fn splice_guard_list(raw: &str, key: &str, assignment: &str) -> String {
    // Find `[guard]` header line and the byte range of its section.
    let mut offset = 0usize;
    let mut guard_body_start: Option<usize> = None;
    let mut guard_body_end = raw.len();
    for line in raw.split_inclusive('\n') {
        let trimmed = line.trim();
        if guard_body_start.is_none() {
            if trimmed == "[guard]" {
                guard_body_start = Some(offset + line.len());
            }
        } else if trimmed.starts_with('[') && !trimmed.starts_with("[[") {
            guard_body_end = offset;
            break;
        }
        offset += line.len();
    }

    let Some(body_start) = guard_body_start else {
        let mut out = raw.to_string();
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str("[guard]\n");
        out.push_str(assignment);
        out.push('\n');
        return out;
    };

    // Look for an existing `<key> = [...]` assignment inside `[guard]`.
    let section = &raw[body_start..guard_body_end];
    let mut sec_off = 0usize;
    for line in section.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix(key)
            && rest.trim_start().starts_with('=')
        {
            let key_start = body_start + sec_off;
            // Find the closing `]` of the array (handles both single- and multi-line arrays).
            if let Some(rel_close) = raw[key_start..guard_body_end].find(']') {
                let mut end = key_start + rel_close + 1;
                if raw[end..].starts_with('\r') {
                    end += 1;
                }
                if raw[end..].starts_with('\n') {
                    end += 1;
                }
                let mut out = String::with_capacity(raw.len() + assignment.len());
                out.push_str(&raw[..key_start]);
                out.push_str(assignment);
                out.push('\n');
                out.push_str(&raw[end..]);
                return out;
            }
        }
        sec_off += line.len();
    }

    // `[guard]` exists without `<key>`: insert right after `[guard]\n`.
    let mut out = String::with_capacity(raw.len() + assignment.len() + 2);
    out.push_str(&raw[..body_start]);
    if !raw[..body_start].ends_with('\n') {
        out.push('\n');
    }
    out.push_str(assignment);
    out.push('\n');
    out.push_str(&raw[body_start..]);
    out
}

/// Resolve a model from: CLI overrides -> named profile in `config.toml` -> secrets vault / env auto-detect.
pub fn resolve_model(cfg: &FileConfig, ov: &ModelOverrides) -> Result<ResolvedModel> {
    // 1. Check if requested name (or default_model) matches a profile in config.toml.
    //    When the caller explicitly forced a provider or base_url without naming a model
    //    (e.g. built-in presets like `agy` via `overrides_for_profile`, or `--provider acp`),
    //    never fall back to `cfg.default_model`, otherwise that unrelated profile's name,
    //    model id, and settings would bleed into the requested provider.
    let requested_name = if ov.model.is_some() {
        ov.model.as_deref()
    } else if ov.provider.is_none() && ov.base_url.is_none() {
        cfg.default_model.as_deref()
    } else {
        None
    };

    // A built-in preset name (`-m agy`, `default_model = "codex"`) selects its provider with
    // the preset's default model unless a configured profile of the same name shadows it.
    let preset_ov;
    let preset = requested_name.filter(|n| {
        !cfg.models.contains_key(*n)
            && builtin_preset(n).is_some()
            && ov.provider.is_none()
            && ov.base_url.is_none()
    });
    let ov = match preset.and_then(builtin_preset) {
        Some(kind) => {
            preset_ov = ModelOverrides {
                model: None,
                provider: Some(kind),
                ..ov.clone()
            };
            &preset_ov
        }
        None => ov,
    };

    if let Some(name) = requested_name {
        if let Some(prof) = cfg.models.get(name) {
            let provider = ov.provider.unwrap_or(prof.provider);
            let base_url = ov
                .base_url
                .clone()
                .or_else(|| prof.base_url.clone())
                .unwrap_or_else(|| default_base_url(provider).to_string());
            let api_key = resolve_api_key(
                provider,
                ov.api_key.as_deref(),
                prof.api_key.as_deref(),
                prof.secret.as_deref(),
                prof.api_key_env.as_deref(),
            );
            if needs_api_key(provider) && api_key.is_empty() && !is_local_url(&base_url) {
                bail!(
                    "API key is missing for profile `{name}` ({provider:?}). Run `zoe auth set {}` or set {}.",
                    prof.secret.as_deref().unwrap_or(default_secret_name(provider)),
                    prof.api_key_env.as_deref().unwrap_or(default_env_name(provider)),
                );
            }
            let session_header = prof
                .session_header
                .clone()
                .or_else(|| default_session_header(provider).map(str::to_string));
            let reasoning_passback = prof
                .reasoning_passback
                .unwrap_or_else(|| default_reasoning_passback(provider, &base_url));
            let cache_style = prof
                .cache_style
                .unwrap_or_else(|| default_cache_style(provider, &base_url));
            let (command, args) = agent_command(provider, prof.command.as_deref(), &prof.args);
            return Ok(ResolvedModel {
                name: name.to_string(),
                provider,
                model: prof.model.clone(),
                base_url,
                api_key,
                max_tokens: prof
                    .max_tokens
                    .unwrap_or_else(|| default_max_tokens(provider)),
                thinking_budget: prof.thinking_budget,
                reasoning_effort: ov
                    .reasoning_effort
                    .clone()
                    .or_else(|| prof.reasoning_effort.clone()),
                headers: prof.headers.clone(),
                session_header,
                reasoning_passback,
                cache_style,
                command,
                args,
                efforts: prof.efforts.clone(),
            });
        }
    }

    // 2. Zero-config auto-detection from explicit provider / secrets vault / standard env vars
    let (provider, base_url, model, api_key) = if let Some(base) = ov
        .base_url
        .clone()
        .or_else(|| std::env::var("ZOE_BASE_URL").ok())
    {
        let prov = ov.provider.unwrap_or(ProviderKind::OpenAi);
        let key = ov
            .api_key
            .clone()
            .or_else(|| std::env::var("ZOE_API_KEY").ok())
            .or_else(|| {
                let k = resolve_api_key(prov, None, None, None, None);
                (!k.is_empty()).then_some(k)
            })
            .unwrap_or_default();
        let mdl = ov
            .model
            .clone()
            .or_else(|| std::env::var("ZOE_MODEL").ok())
            .unwrap_or_else(|| default_model_id(prov).to_string());
        (prov, base, mdl, key)
    } else if let Some(prov) = ov.provider {
        let base = default_base_url(prov).to_string();
        let key = resolve_api_key(prov, ov.api_key.as_deref(), None, None, None);
        let mdl = ov
            .model
            .clone()
            .or_else(|| std::env::var("ZOE_MODEL").ok())
            .unwrap_or_else(|| default_model_id(prov).to_string());
        (prov, base, mdl, key)
    } else if let Some(prov) = autodetect_provider() {
        let base = default_base_url(prov).to_string();
        let key = resolve_api_key(prov, ov.api_key.as_deref(), None, None, None);
        let mdl = ov
            .model
            .clone()
            .or_else(|| std::env::var("ZOE_MODEL").ok())
            .unwrap_or_else(|| default_model_id(prov).to_string());
        (prov, base, mdl, key)
    } else if std::env::var("DEEPSEEK_API_KEY").is_ok() {
        let key = ov
            .api_key
            .clone()
            .or_else(|| std::env::var("DEEPSEEK_API_KEY").ok())
            .unwrap_or_default();
        let mdl = ov
            .model
            .clone()
            .or_else(|| std::env::var("ZOE_MODEL").ok())
            .unwrap_or_else(|| "deepseek-reasoner".to_string());
        (
            ProviderKind::OpenAi,
            "https://api.deepseek.com/v1".to_string(),
            mdl,
            key,
        )
    } else {
        bail!(
            "No model configured.\n\
             Quick setup:\n\
             - Store an API key safely: `zoe auth set gemini` / `zoe auth set opencode-go` / `zoe auth set openrouter`\n\
             - Or log in to Codex subscription: `zoe login codex`\n\
             - Or define profiles in ~/.config/zoe/config.toml."
        );
    };

    if needs_api_key(provider) && api_key.is_empty() && !is_local_url(&base_url) {
        bail!(
            "API key is missing for {model} ({base_url}). Run `zoe auth set {}` or set {}.",
            default_secret_name(provider),
            default_env_name(provider),
        );
    }

    let session_header = default_session_header(provider).map(str::to_string);
    let reasoning_passback = default_reasoning_passback(provider, &base_url);
    let cache_style = default_cache_style(provider, &base_url);
    let (command, args) = agent_command(provider, None, &[]);

    Ok(ResolvedModel {
        name: preset
            .map(str::to_string)
            .unwrap_or_else(|| default_track_name(provider).to_string()),
        provider,
        model,
        base_url,
        api_key,
        max_tokens: default_max_tokens(provider),
        thinking_budget: None,
        reasoning_effort: ov
            .reasoning_effort
            .clone()
            .or_else(|| default_reasoning_effort(provider).map(str::to_string)),
        headers: BTreeMap::new(),
        session_header,
        reasoning_passback,
        cache_style,
        command,
        args,
        efforts: Vec::new(),
    })
}

/// Canonical track/preset name for a provider when no named profile was matched.
fn default_track_name(p: ProviderKind) -> &'static str {
    match p {
        ProviderKind::Acp => "agy",
        ProviderKind::ClaudeCode => "claude-code",
        ProviderKind::Gemini => "gemini",
        ProviderKind::Codex => "codex",
        ProviderKind::OpenCodeGo => "opencode",
        ProviderKind::OpenRouter => "openrouter",
        ProviderKind::Anthropic => "anthropic",
        ProviderKind::OpenAi => "openai",
    }
}

/// Codex (OAuth file), ACP agents and Claude Code (own login) need no API key.
fn needs_api_key(p: ProviderKind) -> bool {
    provider_requires_secret(p)
}

/// Whether profiles of this provider kind need an API key from the vault / environment.
pub fn provider_requires_secret(p: ProviderKind) -> bool {
    !matches!(p, ProviderKind::Codex | ProviderKind::Acp | ProviderKind::ClaudeCode)
}

/// Built-in zero-config preset names accepted by `/model <name>` without a `config.toml` profile.
pub const BUILTIN_PRESETS: [&str; 6] = ["gemini", "codex", "opencode", "openrouter", "agy", "claude-code"];

/// Map a built-in preset name to its provider kind.
pub fn builtin_preset(name: &str) -> Option<ProviderKind> {
    match name {
        "gemini" => Some(ProviderKind::Gemini),
        "codex" => Some(ProviderKind::Codex),
        "opencode" | "opencode-go" => Some(ProviderKind::OpenCodeGo),
        "openrouter" => Some(ProviderKind::OpenRouter),
        "agy" => Some(ProviderKind::Acp),
        "claude-code" => Some(ProviderKind::ClaudeCode),
        _ => None,
    }
}

/// Configured profile names from `cfg.models` followed by built-in presets, deduplicated.
pub fn available_profile_names(cfg: &FileConfig) -> Vec<String> {
    let mut names: Vec<String> = cfg.models.keys().cloned().collect();
    for p in BUILTIN_PRESETS {
        if !names.iter().any(|n| n == p) {
            names.push(p.to_string());
        }
    }
    names
}

/// Build `ModelOverrides` for a profile name: a configured profile wins, otherwise a built-in
/// preset selects its provider with the preset's default model, otherwise it is a raw model id.
pub fn overrides_for_profile(
    cfg: &FileConfig,
    name: Option<&str>,
    reasoning_effort: Option<String>,
) -> ModelOverrides {
    match name {
        Some(n) if !cfg.models.contains_key(n) && builtin_preset(n).is_some() => ModelOverrides {
            provider: builtin_preset(n),
            reasoning_effort,
            ..Default::default()
        },
        _ => ModelOverrides {
            model: name.map(str::to_string),
            reasoning_effort,
            ..Default::default()
        },
    }
}

/// Resolve a `/model` target, supporting both profile/preset names (`agy`, `gemini`) and
/// `<profile>/<model>` overrides (`agy/claude-opus-5-5`, `opencode/glm-5.3-flash`) that inherit
/// the track's provider, credentials, and settings without editing `config.toml`.
pub fn resolve_model_target(
    cfg: &FileConfig,
    target: Option<&str>,
    reasoning_effort: Option<String>,
) -> Result<ResolvedModel> {
    if let Some(t) = target
        && let Some((track, model_id)) = t.split_once('/')
        && !model_id.trim().is_empty()
        && (cfg.models.contains_key(track) || builtin_preset(track).is_some())
    {
        let ov = overrides_for_profile(cfg, Some(track), reasoning_effort);
        let mut resolved = resolve_model(cfg, &ov)?;
        resolved.name = track.to_string();
        resolved.model = model_id.trim().to_string();
        return Ok(resolved);
    }
    let ov = overrides_for_profile(cfg, target, reasoning_effort);
    resolve_model(cfg, &ov)
}

/// Human-readable billing/provider track label for grouping in the `/model` picker.
pub fn provider_group_label(kind: ProviderKind) -> &'static str {
    match kind {
        ProviderKind::Acp => "Antigravity (ACP)",
        ProviderKind::ClaudeCode => "Claude Code",
        ProviderKind::Gemini => "Gemini API",
        ProviderKind::Codex => "Codex (OAuth)",
        ProviderKind::OpenCodeGo => "OpenCode Go",
        ProviderKind::OpenRouter => "OpenRouter",
        ProviderKind::Anthropic => "Anthropic",
        ProviderKind::OpenAi => "OpenAI / Custom",
    }
}

fn autodetect_provider() -> Option<ProviderKind> {
    let candidates = [
        ProviderKind::Gemini,
        ProviderKind::OpenCodeGo,
        ProviderKind::Codex,
        ProviderKind::Anthropic,
        ProviderKind::OpenRouter,
        ProviderKind::OpenAi,
    ];
    for p in candidates {
        if p == ProviderKind::Codex {
            if let Some(sdir) = secrets::secrets_dir() {
                if sdir.join("codex_auth.json").exists() {
                    return Some(ProviderKind::Codex);
                }
            }
        } else if !resolve_api_key(p, None, None, None, None).is_empty() {
            return Some(p);
        }
    }
    None
}

fn resolve_api_key(
    provider: ProviderKind,
    override_key: Option<&str>,
    profile_key: Option<&str>,
    profile_secret: Option<&str>,
    profile_env: Option<&str>,
) -> String {
    if !needs_api_key(provider) {
        return String::new();
    }
    if let Some(k) = override_key.filter(|s| !s.is_empty()) {
        return k.to_string();
    }
    if let Some(k) = profile_key.filter(|s| !s.is_empty()) {
        return k.to_string();
    }
    let secret_name = profile_secret.unwrap_or_else(|| default_secret_name(provider));
    if let Some(k) = secrets::get_secret(secret_name) {
        return k;
    }
    if let Some(env_name) = profile_env {
        if let Ok(k) = std::env::var(env_name) {
            if !k.trim().is_empty() {
                return k.trim().to_string();
            }
        }
    }
    default_env_key(provider).unwrap_or_default()
}

pub fn default_base_url(p: ProviderKind) -> &'static str {
    match p {
        ProviderKind::OpenAi => "https://api.openai.com/v1",
        ProviderKind::Anthropic => "https://api.anthropic.com",
        ProviderKind::Gemini => "https://generativelanguage.googleapis.com/v1beta/openai",
        ProviderKind::OpenCodeGo => "https://opencode.ai/zen/go/v1",
        ProviderKind::OpenRouter => "https://openrouter.ai/api/v1",
        ProviderKind::Codex => "https://chatgpt.com/backend-api/codex",
        ProviderKind::Acp | ProviderKind::ClaudeCode => "",
    }
}

pub fn default_model_id(p: ProviderKind) -> &'static str {
    match p {
        ProviderKind::OpenAi => "gpt-4.1",
        ProviderKind::Anthropic => "claude-sonnet-4-20250514",
        ProviderKind::Gemini => "gemini-4-neon",
        ProviderKind::OpenCodeGo => "glm-5",
        ProviderKind::OpenRouter => "anthropic/claude-sonnet-4",
        ProviderKind::Codex => "gpt-5.3-codex",
        ProviderKind::Acp => "gemini-4-neon",
        ProviderKind::ClaudeCode => "opus",
    }
}

fn default_reasoning_effort(p: ProviderKind) -> Option<&'static str> {
    match p {
        ProviderKind::Gemini
        | ProviderKind::OpenCodeGo
        | ProviderKind::Codex
        | ProviderKind::Acp
        | ProviderKind::ClaudeCode => Some("medium"),
        _ => None,
    }
}

fn default_max_tokens(p: ProviderKind) -> u32 {
    match p {
        ProviderKind::Gemini => 32768,
        ProviderKind::OpenCodeGo => 16384,
        _ => 8192,
    }
}

pub fn default_secret_name(p: ProviderKind) -> &'static str {
    match p {
        ProviderKind::OpenAi => "openai",
        ProviderKind::Anthropic => "anthropic",
        ProviderKind::Gemini => "gemini",
        ProviderKind::OpenCodeGo => "opencode-go",
        ProviderKind::OpenRouter => "openrouter",
        ProviderKind::Codex => "codex",
        ProviderKind::Acp => "acp",
        ProviderKind::ClaudeCode => "claude-code",
    }
}

pub fn default_env_name(p: ProviderKind) -> &'static str {
    match p {
        ProviderKind::OpenAi => "OPENAI_API_KEY",
        ProviderKind::Anthropic => "ANTHROPIC_API_KEY",
        ProviderKind::Gemini => "GEMINI_API_KEY",
        ProviderKind::OpenCodeGo => "OPENCODE_GO_API_KEY",
        ProviderKind::OpenRouter => "OPENROUTER_API_KEY",
        ProviderKind::Codex => "CODEX_AUTH",
        ProviderKind::Acp => "ACP_AUTH",
        ProviderKind::ClaudeCode => "CLAUDE_CODE_AUTH",
    }
}

fn default_env_key(p: ProviderKind) -> Option<String> {
    let read = |name: &str| {
        std::env::var(name)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    match p {
        ProviderKind::OpenAi => read("OPENAI_API_KEY").or_else(|| read("DEEPSEEK_API_KEY")),
        ProviderKind::Anthropic => read("ANTHROPIC_API_KEY"),
        ProviderKind::Gemini => read("GEMINI_API_KEY").or_else(|| read("GOOGLE_API_KEY")),
        ProviderKind::OpenCodeGo => read("OPENCODE_GO_API_KEY"),
        ProviderKind::OpenRouter => read("OPENROUTER_API_KEY"),
        ProviderKind::Codex | ProviderKind::Acp | ProviderKind::ClaudeCode => None,
    }
}

fn default_session_header(p: ProviderKind) -> Option<&'static str> {
    match p {
        ProviderKind::OpenCodeGo => Some("x-opencode-session"),
        _ => None,
    }
}

fn default_reasoning_passback(p: ProviderKind, base_url: &str) -> bool {
    match p {
        ProviderKind::OpenCodeGo => true,
        ProviderKind::OpenAi => base_url.contains("deepseek.com") || base_url.contains("opencode.ai"),
        _ => false,
    }
}

fn default_cache_style(p: ProviderKind, base_url: &str) -> CacheStyle {
    match p {
        ProviderKind::OpenRouter => CacheStyle::TopLevel,
        ProviderKind::OpenAi if base_url.contains("openrouter.ai") => CacheStyle::TopLevel,
        _ => CacheStyle::Off,
    }
}

fn is_local_url(url: &str) -> bool {
    url.starts_with("http://localhost")
        || url.starts_with("http://127.0.0.1")
        || url.starts_with("http://[::1]")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hooks_config_defaults_and_parses() {
        let cfg: FileConfig = toml::from_str("").unwrap();
        assert_eq!(cfg.hooks.max_triggers_per_ref, 3);
        assert!(cfg.hooks.templates.is_empty());

        let cfg: FileConfig = toml::from_str(
            "[hooks]\nmax_triggers_per_ref = 5\n[hooks.templates]\n\"issue.needs_fix\" = \"Fix it.\"\n\"alarm.fired\" = \"Check the alarm.\"\n",
        )
        .unwrap();
        assert_eq!(cfg.hooks.max_triggers_per_ref, 5);
        assert_eq!(cfg.hooks.templates.len(), 2);
        assert_eq!(cfg.hooks.templates["issue.needs_fix"], "Fix it.");

        let cfg: FileConfig = toml::from_str("[hooks.templates]\n\"a.b\" = \"x\"\n").unwrap();
        assert_eq!(cfg.hooks.max_triggers_per_ref, 3, "partial table keeps defaults");

        let cfg: FileConfig = toml::from_str("[hooks]\nmax_triggers_per_ref = 0\n").unwrap();
        assert_eq!(cfg.hooks.max_triggers_per_ref, 0, "0 = unlimited");
    }

    #[test]
    fn expand_tilde_uses_home() {
        let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) else {
            return;
        };
        assert_eq!(expand_tilde("~/a/b"), PathBuf::from(&home).join("a/b"));
        assert_eq!(expand_tilde("~"), PathBuf::from(&home));
        assert_eq!(expand_tilde("/abs/~/x"), PathBuf::from("/abs/~/x"));
        assert_eq!(expand_tilde("~other/x"), PathBuf::from("~other/x"));
    }

    #[test]
    fn procs_config_defaults_and_parses() {
        for toml_str in ["", "[procs]\n"] {
            let procs = toml::from_str::<FileConfig>(toml_str).unwrap().procs;
            assert!(procs.reap_orphans_on_start);
            assert_eq!(procs.idle_reap_mins, 0);
            assert!(procs.keep_patterns.is_empty());
            assert_eq!(procs.agent_idle_mins, 10);
        }
        assert_eq!(ProcsConfig::default().agent_idle_mins, 10);

        // Unset keys keep their defaults.
        let cfg: FileConfig = toml::from_str("[procs]\nidle_reap_mins = 30\n").unwrap();
        assert!(cfg.procs.reap_orphans_on_start);
        assert_eq!(cfg.procs.idle_reap_mins, 30);
        assert_eq!(cfg.procs.agent_idle_mins, 10);

        let cfg: FileConfig = toml::from_str("[procs]\nagent_idle_mins = 0\n").unwrap();
        assert_eq!(cfg.procs.agent_idle_mins, 0, "0 disables hibernation");
        let cfg: FileConfig = toml::from_str("[procs]\nagent_idle_mins = 45\n").unwrap();
        assert_eq!(cfg.procs.agent_idle_mins, 45);

        let cfg: FileConfig = toml::from_str(
            "[procs]\nreap_orphans_on_start = false\nidle_reap_mins = 5\nkeep_patterns = [\"vite\", \"postgres\"]\n",
        )
        .unwrap();
        assert!(!cfg.procs.reap_orphans_on_start);
        assert_eq!(cfg.procs.idle_reap_mins, 5);
        assert_eq!(cfg.procs.keep_patterns, ["vite", "postgres"]);
    }

    #[test]
    fn snapshots_config_defaults_and_parses() {
        for toml_str in ["", "[snapshots]\n"] {
            let cfg: FileConfig = toml::from_str(toml_str).unwrap();
            assert_eq!(cfg.snapshots.max_steps, 200);
        }
        let cfg: FileConfig = toml::from_str("[snapshots]\nmax_steps = 0\n").unwrap();
        assert_eq!(cfg.snapshots.max_steps, 0, "0 disables compaction");
        let cfg: FileConfig = toml::from_str("[snapshots]\nmax_steps = 1000\n").unwrap();
        assert_eq!(cfg.snapshots.max_steps, 1000);
    }

    #[test]
    fn auto_reload_defaults_to_off_and_parses() {
        assert_eq!(FileConfig::default().auto_reload, AutoReloadMode::Off);
        let cfg: FileConfig = toml::from_str("").unwrap();
        assert_eq!(cfg.auto_reload, AutoReloadMode::Off);
        for (raw, want) in [
            ("off", AutoReloadMode::Off),
            ("on_prompt", AutoReloadMode::OnPrompt),
            ("verified", AutoReloadMode::Verified),
        ] {
            let cfg: FileConfig = toml::from_str(&format!("auto_reload = \"{raw}\"\n")).unwrap();
            assert_eq!(cfg.auto_reload, want, "{raw}");
        }
        assert!(toml::from_str::<FileConfig>("auto_reload = \"always\"\n").is_err());
    }

    #[test]
    fn verified_stamp_lives_next_to_config() {
        assert_eq!(
            verified_binary_stamp_path(),
            default_config_path().map(|p| p.with_file_name("verified-binary.stamp"))
        );
    }

    #[test]
    fn sandbox_config_defaults_and_parses() {
        assert!(FileConfig::default().sandbox.protected_write_paths.is_empty());
        for toml_str in ["", "[sandbox]\n"] {
            let cfg: FileConfig = toml::from_str(toml_str).unwrap();
            assert!(cfg.sandbox.protected_write_paths.is_empty());
        }
        let cfg: FileConfig = toml::from_str(
            "[sandbox]\nprotected_write_paths = [\"~/Library/LaunchAgents\", \"~/.local/bin\"]\n",
        )
        .unwrap();
        assert_eq!(
            cfg.sandbox.protected_write_paths,
            ["~/Library/LaunchAgents", "~/.local/bin"]
        );
    }

    #[test]
    fn profile_efforts_parse_and_resolve() {
        let toml_str = r#"
[models.ds]
provider = "openai"
base_url = "https://api.deepseek.com/v1"
model = "deepseek-reasoner"
api_key = "sk-test"
efforts = ["low", "high"]

[models.plain]
provider = "openai"
base_url = "https://api.deepseek.com/v1"
model = "m"
api_key = "sk-test"
"#;
        let cfg: FileConfig = toml::from_str(toml_str).unwrap();
        let ov = |m: &str| ModelOverrides { model: Some(m.into()), ..Default::default() };
        let r = resolve_model(&cfg, &ov("ds")).unwrap();
        assert_eq!(r.efforts, ["low", "high"]);
        let r = resolve_model(&cfg, &ov("plain")).unwrap();
        assert!(r.efforts.is_empty());
        assert_eq!(effective_efforts(&r.efforts, r.provider), ["low", "medium", "high", "xhigh"]);
    }

    #[test]
    fn effective_efforts_prefers_configured_then_provider_defaults() {
        let cfg = vec![" high ".to_string(), "".into(), "low".into(), "high".into(), "max".into()];
        assert_eq!(effective_efforts(&cfg, ProviderKind::Anthropic), ["high", "low", "max"]);
        assert_eq!(effective_efforts(&["  ".into()], ProviderKind::ClaudeCode), ["low", "medium", "high", "max"]);
        assert_eq!(effective_efforts(&[], ProviderKind::Codex), ["low", "medium", "high", "xhigh"]);
        assert_eq!(effective_efforts(&[], ProviderKind::Acp), ["low", "medium", "high"]);
        assert_eq!(effective_efforts(&[], ProviderKind::Gemini), ["low", "medium", "high"]);
        for p in [ProviderKind::Anthropic, ProviderKind::OpenRouter, ProviderKind::OpenCodeGo] {
            assert!(effective_efforts(&[], p).is_empty());
        }
    }

    #[test]
    fn parses_toml_profile_and_resolves() {
        let toml_str = r#"
default_model = "ds"

[models.ds]
provider = "openai"
base_url = "https://api.deepseek.com/v1"
model = "deepseek-reasoner"
api_key = "sk-test-123"
max_tokens = 4096
"#;
        let cfg: FileConfig = toml::from_str(toml_str).unwrap();
        let resolved = resolve_model(&cfg, &ModelOverrides::default()).unwrap();
        assert_eq!(resolved.provider, ProviderKind::OpenAi);
        assert_eq!(resolved.model, "deepseek-reasoner");
        assert_eq!(resolved.base_url, "https://api.deepseek.com/v1");
        assert_eq!(resolved.api_key, "sk-test-123");
        assert_eq!(resolved.max_tokens, 4096);
        assert!(resolved.reasoning_passback);
    }

    #[test]
    fn resolves_builtin_presets_for_gemini_opencode_openrouter_codex() {
        let toml_str = r#"
[models.gem]
provider = "gemini"
model = "gemini-2.5-pro"
api_key = "k-gem"
reasoning_effort = "high"

[models.go]
provider = "opencode-go"
model = "glm-5"
api_key = "k-go"
reasoning_effort = "medium"

[models.or]
provider = "openrouter"
model = "anthropic/claude-sonnet-4"
api_key = "k-or"

[models.cx]
provider = "codex"
model = "gpt-5.3-codex"
reasoning_effort = "high"
"#;
        let cfg: FileConfig = toml::from_str(toml_str).unwrap();

        let gem = resolve_model(&cfg, &ModelOverrides { model: Some("gem".into()), ..Default::default() }).unwrap();
        assert_eq!(gem.base_url, "https://generativelanguage.googleapis.com/v1beta/openai");
        assert_eq!(gem.cache_style, CacheStyle::Off);
        assert!(!gem.reasoning_passback);

        let go = resolve_model(&cfg, &ModelOverrides { model: Some("go".into()), ..Default::default() }).unwrap();
        assert_eq!(go.base_url, "https://opencode.ai/zen/go/v1");
        assert_eq!(go.session_header.as_deref(), Some("x-opencode-session"));
        assert!(go.reasoning_passback);

        let or = resolve_model(&cfg, &ModelOverrides { model: Some("or".into()), ..Default::default() }).unwrap();
        assert_eq!(or.base_url, "https://openrouter.ai/api/v1");
        assert_eq!(or.cache_style, CacheStyle::TopLevel);

        let cx = resolve_model(&cfg, &ModelOverrides { model: Some("cx".into()), ..Default::default() }).unwrap();
        assert_eq!(cx.provider, ProviderKind::Codex);
        assert_eq!(cx.base_url, "https://chatgpt.com/backend-api/codex");
        assert!(cx.api_key.is_empty());
    }

    #[test]
    fn local_llm_url_allows_empty_api_key() {
        let cfg = FileConfig::default();
        let ov = ModelOverrides {
            model: Some("qwen3-coder".into()),
            provider: Some(ProviderKind::OpenAi),
            base_url: Some("http://127.0.0.1:1234/v1".into()),
            api_key: None,
            reasoning_effort: None,
        };
        let resolved = resolve_model(&cfg, &ov).unwrap();
        assert_eq!(resolved.model, "qwen3-coder");
        assert!(resolved.api_key.is_empty());
    }

    #[test]
    fn available_profile_names_merges_config_and_presets_dedup() {
        let toml_str = r#"
[models.sol]
provider = "codex"
model = "gpt-6.2-sol"

[models.gemini]
provider = "gemini"
model = "gemini-4-neon"
api_key = "k"
"#;
        let cfg: FileConfig = toml::from_str(toml_str).unwrap();
        let names = available_profile_names(&cfg);
        assert_eq!(names, vec!["gemini", "sol", "codex", "opencode", "openrouter", "agy", "claude-code"]);
        assert_eq!(
            available_profile_names(&FileConfig::default()),
            vec!["gemini", "codex", "opencode", "openrouter", "agy", "claude-code"]
        );
    }

    #[test]
    fn overrides_for_profile_maps_presets_and_effort() {
        let cfg = FileConfig::default();
        let ov = overrides_for_profile(&cfg, Some("codex"), Some("high".into()));
        assert_eq!(ov.provider, Some(ProviderKind::Codex));
        assert!(ov.model.is_none());
        let resolved = resolve_model(&cfg, &ov).unwrap();
        assert_eq!(resolved.model, "gpt-5.3-codex");
        assert_eq!(resolved.reasoning_effort.as_deref(), Some("high"));

        let raw = overrides_for_profile(&cfg, Some("my-model"), None);
        assert_eq!(raw.model.as_deref(), Some("my-model"));
        assert!(raw.provider.is_none());
    }

    #[test]
    fn context_and_cache_defaults_and_overrides() {
        let cfg = FileConfig::default();
        assert_eq!(cfg.context.compact_at_tokens, 300_000);
        assert_eq!(cfg.context.compact_buffer_tokens, 50_000);
        assert_eq!(cfg.cache.keepwarm_secs, 0);

        let parsed: FileConfig = toml::from_str("[context]\ncompact_at_tokens = 0\n").unwrap();
        assert_eq!(parsed.context.compact_at_tokens, 0);
        assert_eq!(parsed.context.compact_buffer_tokens, 50_000);
        assert_eq!(parsed.cache.keepwarm_secs, 0);

        let parsed: FileConfig = toml::from_str("[cache]\nkeepwarm_secs = 240\n").unwrap();
        assert_eq!(parsed.cache.keepwarm_secs, 240);
        assert_eq!(parsed.context.compact_at_tokens, 300_000);
        assert_eq!(parsed.max_tool_rounds, DEFAULT_MAX_TOOL_ROUNDS);

        let parsed: FileConfig = toml::from_str("max_tool_rounds = 0\n").unwrap();
        assert_eq!(parsed.max_tool_rounds, 0);
        let parsed: FileConfig = toml::from_str("max_tool_rounds = 250\n").unwrap();
        assert_eq!(parsed.max_tool_rounds, 250);
    }

    #[test]
    fn brief_defaults_overrides_and_profile_selection() {
        let cfg = FileConfig::default();
        assert!(cfg.brief.enabled);
        assert_eq!(cfg.brief.profile, None);
        assert_eq!(cfg.brief.max_chars, 8000);
        assert_eq!(cfg.brief.resolve_profile(&cfg), None, "falls back to the active profile");

        let parsed: FileConfig =
            toml::from_str("[brief]\nenabled = false\nmax_chars = 4000\n").unwrap();
        assert!(!parsed.brief.enabled);
        assert_eq!(parsed.brief.max_chars, 4000);
        assert_eq!(parsed.brief.profile, None);

        let with_ds: FileConfig = toml::from_str(
            "[models.deepseek]\nprovider = \"openai\"\nmodel = \"deepseek-chat\"\n",
        )
        .unwrap();
        assert_eq!(with_ds.brief.resolve_profile(&with_ds).as_deref(), Some("deepseek"));

        let explicit: FileConfig = toml::from_str(
            "[brief]\nprofile = \"gemini\"\n[models.deepseek]\nprovider = \"openai\"\nmodel = \"d\"\n",
        )
        .unwrap();
        assert_eq!(explicit.brief.resolve_profile(&explicit).as_deref(), Some("gemini"));
        assert!(explicit.brief.enabled);
    }

    #[test]
    fn web_defaults_and_overrides() {
        let cfg = FileConfig::default();
        assert_eq!(cfg.web.fetch_cap, 16_000);
        assert_eq!(cfg.web.timeout_secs, 20);
        assert_eq!(cfg.web.gemini_model, "gemini-2.5-flash");

        let parsed: FileConfig =
            toml::from_str("[web]\nfetch_cap = 4000\ngemini_model = \"gemini-x\"\n").unwrap();
        assert_eq!(parsed.web.fetch_cap, 4000);
        assert_eq!(parsed.web.timeout_secs, 20);
        assert_eq!(parsed.web.gemini_model, "gemini-x");
    }

    #[test]
    fn builtin_agy_preset_resolves_to_acp_without_api_key() {
        let agy_args = vec!["acp", "--dangerously-skip-permissions", "--disable-telemetry"];
        let cfg = FileConfig::default();
        // `/model agy` (TUI) path.
        let ov = overrides_for_profile(&cfg, Some("agy"), None);
        assert_eq!(ov.provider, Some(ProviderKind::Acp));
        let r = resolve_model(&cfg, &ov).unwrap();
        assert_eq!(r.provider, ProviderKind::Acp);
        assert_eq!(r.command.as_deref(), Some("agy"));
        assert_eq!(r.args, agy_args);
        assert_eq!(r.model, "gemini-4-neon");
        assert_eq!(r.reasoning_effort.as_deref(), Some("medium"));
        assert!(r.api_key.is_empty());

        // `-m agy` and `default_model = "agy"` paths, with an effort override.
        let r = resolve_model(
            &cfg,
            &ModelOverrides { model: Some("agy".into()), reasoning_effort: Some("high".into()), ..Default::default() },
        )
        .unwrap();
        assert_eq!((r.provider, r.model.as_str()), (ProviderKind::Acp, "gemini-4-neon"));
        assert_eq!(r.reasoning_effort.as_deref(), Some("high"));
        let cfg: FileConfig = toml::from_str("default_model = \"agy\"\n").unwrap();
        let r = resolve_model(&cfg, &ModelOverrides::default()).unwrap();
        assert_eq!(r.command.as_deref(), Some("agy"));
        assert_eq!(r.args, agy_args);
    }

    #[test]
    fn custom_acp_profiles_parse_with_command_args_and_agy_defaults() {
        let toml_str = r#"
[models.myacp]
provider = "acp"
command = "/opt/bin/my-agent"
args = ["--stdio"]
model = "gemini-4-carbon"
reasoning_effort = "xhigh"

[models.agyplain]
provider = "acp"
model = "claude-opus-5-5"
"#;
        let cfg: FileConfig = toml::from_str(toml_str).unwrap();
        let ov = |n: &str| ModelOverrides { model: Some(n.into()), ..Default::default() };
        let r = resolve_model(&cfg, &ov("myacp")).unwrap();
        assert_eq!(r.provider, ProviderKind::Acp);
        assert_eq!(r.command.as_deref(), Some("/opt/bin/my-agent"));
        assert_eq!(r.args, vec!["--stdio"]);
        assert_eq!(r.model, "gemini-4-carbon");
        assert_eq!(r.reasoning_effort.as_deref(), Some("xhigh"));
        assert!(r.api_key.is_empty());

        let r = resolve_model(&cfg, &ov("agyplain")).unwrap();
        assert_eq!(r.command.as_deref(), Some("agy"));
        assert_eq!(r.args, vec!["acp", "--dangerously-skip-permissions", "--disable-telemetry"]);
        assert_eq!(r.model, "claude-opus-5-5");
    }

    #[test]
    fn claude_code_profiles_resolve_without_secret_and_with_claude_defaults() {
        let toml_str = r#"
[models.opus]
provider = "claude-code"
model = "opus"

[models.sonnet]
provider = "claude"
command = "/opt/bin/claude"
args = ["--add-dir", "/tmp/x"]
model = "sonnet"
reasoning_effort = "high"
"#;
        let cfg: FileConfig = toml::from_str(toml_str).unwrap();
        let ov = |n: &str| ModelOverrides { model: Some(n.into()), ..Default::default() };
        let r = resolve_model(&cfg, &ov("opus")).unwrap();
        assert_eq!(r.provider, ProviderKind::ClaudeCode);
        assert_eq!(r.command.as_deref(), Some("claude"));
        assert!(r.args.is_empty());
        assert!(r.api_key.is_empty());
        assert_eq!(r.base_url, "");

        let r = resolve_model(&cfg, &ov("sonnet")).unwrap();
        assert_eq!(r.provider, ProviderKind::ClaudeCode);
        assert_eq!(r.command.as_deref(), Some("/opt/bin/claude"));
        assert_eq!(r.args, vec!["--add-dir", "/tmp/x"]);
        assert_eq!((r.model.as_str(), r.reasoning_effort.as_deref()), ("sonnet", Some("high")));

        // Zero-config: explicit provider gets `opus` / `medium`.
        let zero = ModelOverrides { provider: Some(ProviderKind::ClaudeCode), ..Default::default() };
        let r = resolve_model(&FileConfig::default(), &zero).unwrap();
        assert_eq!((r.name.as_str(), r.model.as_str()), ("claude-code", "opus"));
        assert_eq!(r.reasoning_effort.as_deref(), Some("medium"));
        assert_eq!(r.command.as_deref(), Some("claude"));
        assert!(!provider_requires_secret(ProviderKind::ClaudeCode));
        assert_eq!(provider_group_label(ProviderKind::ClaudeCode), "Claude Code");
        assert_eq!(
            serde_json::to_value(ProviderKind::ClaudeCode).unwrap(),
            serde_json::json!("claude-code")
        );
    }

    #[test]
    fn gemini_zero_config_defaults_to_gemini_4_neon_medium() {
        let cfg = FileConfig::default();
        let ov = ModelOverrides {
            provider: Some(ProviderKind::Gemini),
            api_key: Some("k-test".into()),
            ..Default::default()
        };
        let resolved = resolve_model(&cfg, &ov).unwrap();
        assert_eq!(resolved.model, "gemini-4-neon");
        assert_eq!(resolved.reasoning_effort.as_deref(), Some("medium"));
        assert_eq!(resolved.max_tokens, 32768);
    }

    #[test]
    fn persist_allow_hosts_preserves_comments_and_dedups() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "# keep me\ndefault_model = \"gemini\"\n\n[guard]\n# guard note\nallow_hosts = [\"api.anthropic.com\"]\n\n[cache]\nkeepwarm_secs = 0\n",
        )
        .unwrap();

        let added = persist_allow_hosts(
            Some(&path),
            &["API.ANTHROPIC.COM".into(), "oauth2.googleapis.com".into(), "daily-cloudcode-pa.googleapis.com".into()],
        )
        .unwrap();
        assert_eq!(added, vec!["oauth2.googleapis.com", "daily-cloudcode-pa.googleapis.com"]);

        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(raw.contains("# keep me") && raw.contains("# guard note"));
        let parsed = load_file_config(Some(&path)).unwrap();
        assert_eq!(
            parsed.guard.allow_hosts,
            vec!["api.anthropic.com", "oauth2.googleapis.com", "daily-cloudcode-pa.googleapis.com"]
        );

        // Creating a missing file from scratch works too.
        let fresh = dir.path().join("new.toml");
        let added2 = persist_allow_hosts(Some(&fresh), &["example.com".into()]).unwrap();
        assert_eq!(added2, vec!["example.com"]);
        assert_eq!(load_file_config(Some(&fresh)).unwrap().guard.allow_hosts, vec!["example.com"]);
    }

    #[test]
    fn resolve_model_target_supports_profile_slash_model_override() {
        let cfg = FileConfig::default();
        let r = resolve_model_target(&cfg, Some("agy/claude-opus-5-5"), Some("high".into())).unwrap();
        assert_eq!(r.provider, ProviderKind::Acp);
        assert_eq!(r.name, "agy");
        assert_eq!(r.model, "claude-opus-5-5");
        assert_eq!(r.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(r.command.as_deref(), Some("agy"));
    }

    #[test]
    fn switching_to_builtin_preset_does_not_inherit_default_profile() {
        let toml_str = r#"
default_model = "gemini"

[models.gemini]
provider = "gemini"
model = "gemini-custom-id"
api_key = "k-test"
reasoning_effort = "low"
"#;
        let cfg: FileConfig = toml::from_str(toml_str).unwrap();
        let r = resolve_model_target(&cfg, Some("agy"), None).unwrap();
        assert_eq!(r.provider, ProviderKind::Acp);
        assert_eq!(r.name, "agy");
        assert_eq!(r.model, "gemini-4-neon");
        assert_eq!(r.reasoning_effort.as_deref(), Some("medium"));
        assert_eq!(r.command.as_deref(), Some("agy"));
    }

    #[test]
    fn normalize_and_persist_allow_tcp_coexists_with_allow_hosts() {
        assert_eq!(normalize_tcp_target("mybox").as_deref(), Some("mybox:22"));
        assert_eq!(
            normalize_tcp_target("ssh://git@Gitea:2222/alice/zoe.git").as_deref(),
            Some("gitea:2222")
        );
        assert_eq!(
            normalize_tcp_target("alice@100.64.0.1:22").as_deref(),
            Some("100.64.0.1:22")
        );
        assert_eq!(normalize_tcp_target("[::1]:2222").as_deref(), Some("[::1]:2222"));
        assert_eq!(normalize_tcp_target("bad:0"), None);
        assert_eq!(normalize_tcp_target("bad:notaport"), None);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "# keep\n[guard]\nallow_hosts = [\"api.anthropic.com\"]\n\n[cache]\nkeepwarm_secs = 0\n",
        )
        .unwrap();

        let added = persist_allow_tcp(
            Some(&path),
            &["mybox".into(), "ssh://git@100.64.0.1:2222".into(), "MYBOX:22".into()],
        )
        .unwrap();
        assert_eq!(added, vec!["mybox:22", "100.64.0.1:2222"]);

        let parsed = load_file_config(Some(&path)).unwrap();
        assert_eq!(parsed.guard.allow_hosts, vec!["api.anthropic.com"]);
        assert_eq!(parsed.guard.allow_tcp, vec!["mybox:22", "100.64.0.1:2222"]);
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(raw.contains("# keep"));
    }
}
