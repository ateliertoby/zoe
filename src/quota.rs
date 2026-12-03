//! Plan quota telemetry for subscription-backed providers (`agy`, `codex`, `opencode-go`).
//!
//! Fetches read-only quota status on demand (`/quota`) and in the background for the TUI
//! header. Never runs on metered API providers (`gemini`, `openrouter`, `anthropic`, generic
//! `openai`). Zero external dependencies beyond `reqwest`, `serde_json`, and `tokio`.

use crate::config::{AGY_COMMAND, ProviderKind, ResolvedModel};
use crate::provider::codex_auth::CodexAuth;
use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use std::time::Duration;
use tokio::process::Command;

const HTTP_TIMEOUT: Duration = Duration::from_secs(10);
const CLI_TIMEOUT: Duration = Duration::from_secs(12);
const CODEX_USAGE_URL: &str = "https://chatgpt.com/backend-api/wham/usage";

#[derive(Debug, Clone, PartialEq)]
pub struct QuotaWindow {
    pub label: String,
    pub used_pct: f64,
    pub reset_hint: Option<String>,
}

impl QuotaWindow {
    pub fn remaining_pct(&self) -> f64 {
        (100.0 - self.used_pct).clamp(0.0, 100.0)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct QuotaGroup {
    pub name: String,
    pub windows: Vec<QuotaWindow>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QuotaSnapshot {
    pub plan: String,
    pub active_group: Option<String>,
    pub windows: Vec<QuotaWindow>,
    pub all_groups: Vec<QuotaGroup>,
}

impl QuotaSnapshot {
    /// Compact header badge, e.g. `agy 5h:20% 7d:7%` or `opencode 5h:13% 7d:5%`.
    /// Uniformly reports `used %` across all subscription plans (0% fresh, 100% exhausted).
    pub fn compact_header(&self) -> String {
        let parts: Vec<String> = self
            .windows
            .iter()
            .map(|w| format!("{}:{:.0}%", w.label, w.used_pct.clamp(0.0, 100.0)))
            .collect();
        if parts.is_empty() {
            self.plan.clone()
        } else {
            format!("{} {}", self.plan, parts.join(" "))
        }
    }

    /// Multi-line detail report for `/quota`, showing used %, remaining %, and reset hints.
    pub fn format_detail(&self) -> String {
        let mut lines = Vec::new();
        if !self.all_groups.is_empty() {
            lines.push(format!("[quota] {} plan:", self.plan));
            for g in &self.all_groups {
                let marker = if self.active_group.as_deref() == Some(g.name.as_str()) {
                    " (active)"
                } else {
                    ""
                };
                lines.push(format!("  {}{}", g.name, marker));
                for w in &g.windows {
                    lines.push(format_window_line(w, "    "));
                }
            }
        } else {
            lines.push(format!("[quota] {} plan:", self.plan));
            for w in &self.windows {
                lines.push(format_window_line(w, "  "));
            }
        }
        lines.join("\n")
    }
}

fn format_window_line(w: &QuotaWindow, indent: &str) -> String {
    let used = w.used_pct.clamp(0.0, 100.0);
    let rem = w.remaining_pct();
    match w.reset_hint.as_deref() {
        Some(reset) if !reset.is_empty() => {
            format!("{indent}{:<4}  {used:>3.0}% used ({rem:>3.0}% left)  resets {reset}", w.label)
        }
        _ => format!("{indent}{:<4}  {used:>3.0}% used ({rem:>3.0}% left)", w.label),
    }
}

/// Whether `resolved` is backed by a subscription plan with queryable quota.
pub fn supports_quota(resolved: &ResolvedModel) -> bool {
    match resolved.provider {
        ProviderKind::Codex | ProviderKind::OpenCodeGo => true,
        ProviderKind::Acp => is_agy_command(resolved.command.as_deref()),
        _ => false,
    }
}

fn is_agy_command(cmd: Option<&str>) -> bool {
    let c = cmd.unwrap_or(AGY_COMMAND);
    let base = std::path::Path::new(c)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(c);
    base == AGY_COMMAND
}

/// Fetch live quota for the active model's subscription plan.
/// Returns `Ok(None)` when the active provider is metered / has no quota endpoint.
pub async fn fetch_quota(resolved: &ResolvedModel) -> Result<Option<QuotaSnapshot>> {
    match resolved.provider {
        ProviderKind::Acp if is_agy_command(resolved.command.as_deref()) => {
            let cmd = resolved.command.as_deref().unwrap_or(AGY_COMMAND);
            fetch_agy_quota(cmd, &resolved.model).await.map(Some)
        }
        ProviderKind::OpenCodeGo => fetch_opencode_quota(resolved).await.map(Some),
        ProviderKind::Codex => fetch_codex_quota(resolved).await.map(Some),
        _ => Ok(None),
    }
}

async fn fetch_agy_quota(command: &str, active_model: &str) -> Result<QuotaSnapshot> {
    let mut cmd = Command::new(command);
    cmd.args(["usage", "--json"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);

    let out = tokio::time::timeout(CLI_TIMEOUT, cmd.output())
        .await
        .map_err(|_| anyhow!("`{command} usage --json` timed out"))?
        .with_context(|| format!("run `{command} usage --json`"))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let detail = if !stderr.is_empty() { stderr } else { stdout };
        bail!("`{command} usage --json` failed ({}): {detail}", out.status);
    }

    let body = String::from_utf8_lossy(&out.stdout);
    parse_agy_usage_json(&body, active_model)
        .ok_or_else(|| anyhow!("could not parse quota from `{command} usage --json`"))
}

pub fn parse_agy_usage_json(body: &str, active_model: &str) -> Option<QuotaSnapshot> {
    let val: Value = serde_json::from_str(body.trim()).ok()?;
    let groups_arr = val.pointer("/command/data/groups")?.as_array()?;

    let mut groups = Vec::new();
    for g in groups_arr {
        let name = g["name"].as_str().unwrap_or("Unknown").to_string();
        let mut windows = Vec::new();
        for b in g["buckets"].as_array().into_iter().flatten() {
            let Some(rem_frac) = b["remaining_fraction"].as_f64() else {
                continue;
            };
            let raw_win = b["window"].as_str().unwrap_or("");
            let label = match raw_win {
                "5h" => "5h".to_string(),
                "weekly" => "7d".to_string(),
                other if !other.is_empty() => other.to_string(),
                _ => b["name"].as_str().unwrap_or("quota").to_string(),
            };
            let used_pct = ((1.0 - rem_frac) * 100.0).clamp(0.0, 100.0);
            let reset_hint = agy_reset_hint(b);
            windows.push(QuotaWindow {
                label,
                used_pct,
                reset_hint,
            });
        }
        // Order 5h before 7d so header matches `5h:.. 7d:..`.
        windows.sort_by_key(|w| match w.label.as_str() {
            "5h" => 0,
            "7d" => 1,
            _ => 2,
        });
        if !windows.is_empty() {
            groups.push(QuotaGroup { name, windows });
        }
    }
    if groups.is_empty() {
        return None;
    }

    let lower_model = active_model.to_ascii_lowercase();
    let wants_3p = lower_model.contains("claude") || lower_model.contains("gpt");
    let active_idx = groups
        .iter()
        .position(|g| {
            let n = g.name.to_ascii_lowercase();
            if wants_3p {
                n.contains("claude") || n.contains("gpt")
            } else {
                n.contains("gemini")
            }
        })
        .unwrap_or(0);

    let active_group = Some(groups[active_idx].name.clone());
    let windows = groups[active_idx].windows.clone();
    Some(QuotaSnapshot {
        plan: "agy".to_string(),
        active_group,
        windows,
        all_groups: groups,
    })
}

fn agy_reset_hint(bucket: &Value) -> Option<String> {
    // Prefer human-readable relative phrase from description ("...refresh in 1 hour, 12 minutes.").
    if let Some(desc) = bucket["description"].as_str() {
        if let Some(pos) = desc.find("refresh ") {
            let tail = desc[pos + "refresh ".len()..].trim().trim_end_matches('.');
            if !tail.is_empty() {
                return Some(tail.to_string());
            }
        }
    }
    // Fall back to ISO timestamp, ignoring Unix epoch placeholder for unused buckets.
    bucket["reset_time"]
        .as_str()
        .filter(|s| !s.is_empty() && !s.starts_with("1970-01-01"))
        .map(str::to_string)
}

async fn fetch_opencode_quota(resolved: &ResolvedModel) -> Result<QuotaSnapshot> {
    let base = resolved.base_url.trim_end_matches('/');
    let url = format!("{base}/usage");
    // Host-equality check (from leka): never send the API key to a different host.
    let base_host = reqwest::Url::parse(base)
        .ok()
        .and_then(|u| u.host_str().map(str::to_owned));
    let url_host = reqwest::Url::parse(&url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_owned));
    if base_host.is_none() || base_host != url_host {
        bail!("invalid opencode-go quota URL host");
    }

    let client = reqwest::Client::new();
    let mut req = client
        .get(&url)
        .timeout(HTTP_TIMEOUT)
        .header("User-Agent", format!("zoe/{}", env!("CARGO_PKG_VERSION")));
    if !resolved.api_key.is_empty() {
        req = req.header("Authorization", format!("Bearer {}", resolved.api_key));
    }
    for (k, v) in &resolved.headers {
        req = req.header(k.as_str(), v.as_str());
    }

    let resp = req.send().await.with_context(|| format!("GET {url}"))?;
    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("opencode-go usage error ({status}): {}", body.trim());
    }
    parse_opencode_usage_json(&body)
        .ok_or_else(|| anyhow!("could not parse opencode-go usage response"))
}

pub fn parse_opencode_usage_json(body: &str) -> Option<QuotaSnapshot> {
    let val: Value = serde_json::from_str(body.trim()).ok()?;
    let usage = val.get("usage")?;
    let mut windows = Vec::new();
    for (field, label) in [("rolling", "5h"), ("weekly", "7d"), ("monthly", "30d")] {
        let Some(entry) = usage.get(field) else {
            continue;
        };
        let Some(used_pct) = entry["percent"].as_f64() else {
            continue;
        };
        let reset_hint = entry
            .get("resetIn")
            .or_else(|| entry.get("reset_in"))
            .or_else(|| entry.get("reset_after_seconds"))
            .and_then(|v| v.as_u64())
            .map(format_duration_secs)
            .or_else(|| {
                entry
                    .get("resetAt")
                    .or_else(|| entry.get("reset_at"))
                    .or_else(|| entry.get("resets_at"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            });
        windows.push(QuotaWindow {
            label: label.to_string(),
            used_pct: used_pct.clamp(0.0, 100.0),
            reset_hint,
        });
    }
    if windows.is_empty() {
        return None;
    }
    Some(QuotaSnapshot {
        plan: "opencode".to_string(),
        active_group: None,
        windows,
        all_groups: Vec::new(),
    })
}

async fn fetch_codex_quota(resolved: &ResolvedModel) -> Result<QuotaSnapshot> {
    let client = reqwest::Client::new();
    let mut auth = CodexAuth::load_default(client.clone())?;
    let (token, account_id) = auth.ensure_valid().await?;

    let send = |tok: &str, acct: &str| {
        let mut req = client
            .get(CODEX_USAGE_URL)
            .timeout(HTTP_TIMEOUT)
            .header("Authorization", format!("Bearer {tok}"))
            .header("chatgpt-account-id", acct)
            .header("originator", "zoe")
            .header("User-Agent", format!("zoe/{}", env!("CARGO_PKG_VERSION")));
        for (k, v) in &resolved.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        req.send()
    };

    let mut resp = send(&token, &account_id)
        .await
        .with_context(|| format!("GET {CODEX_USAGE_URL}"))?;
    if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
        let (new_tok, new_acct) = auth.force_refresh().await?;
        resp = send(&new_tok, &new_acct)
            .await
            .with_context(|| format!("GET {CODEX_USAGE_URL} (after 401 refresh)"))?;
    }
    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("codex usage error ({status}): {}", body.trim());
    }
    parse_codex_usage_json(&body)
        .ok_or_else(|| anyhow!("could not parse codex usage response"))
}

pub fn parse_codex_usage_json(body: &str) -> Option<QuotaSnapshot> {
    let val: Value = serde_json::from_str(body.trim()).ok()?;
    let rl = val.get("rate_limit").unwrap_or(&val);
    let mut windows = Vec::new();
    for (field, fallback_label) in [
        ("primary_window", "primary"),
        ("secondary_window", "secondary"),
    ] {
        let Some(w) = rl.get(field).filter(|v| v.is_object()) else {
            continue;
        };
        let Some(used_pct) = w["used_percent"].as_f64() else {
            continue;
        };
        let label = match w["limit_window_seconds"].as_u64() {
            Some(secs) if secs >= 86_400 && secs % 86_400 == 0 => format!("{}d", secs / 86_400),
            Some(secs) if secs >= 3_600 && secs % 3_600 == 0 => format!("{}h", secs / 3_600),
            Some(secs) if secs >= 60 => format!("{}m", secs / 60),
            _ => fallback_label.to_string(),
        };
        let reset_hint = w["reset_after_seconds"]
            .as_u64()
            .filter(|&s| s > 0)
            .map(format_duration_secs);
        windows.push(QuotaWindow {
            label,
            used_pct: used_pct.clamp(0.0, 100.0),
            reset_hint,
        });
    }
    if windows.is_empty() {
        return None;
    }
    Some(QuotaSnapshot {
        plan: "codex".to_string(),
        active_group: None,
        windows,
        all_groups: Vec::new(),
    })
}

fn format_duration_secs(secs: u64) -> String {
    let days = secs / 86_400;
    let hours = (secs % 86_400) / 3_600;
    let mins = (secs % 3_600) / 60;
    if days > 0 {
        format!("in {days}d {hours}h")
    } else if hours > 0 {
        format!("in {hours}h {mins}m")
    } else {
        format!("in {}m", mins.max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_agy_usage_json_and_picks_matching_model_group() {
        let sample = r#"{
            "status": "SUCCESS",
            "command": {
                "name": "usage",
                "data": {
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "buckets": [
                                {
                                    "window": "weekly",
                                    "remaining_fraction": 0.9335,
                                    "description": "You have used some of your weekly limit, it will fully refresh in 6 days, 20 hours.",
                                    "reset_time": "2026-12-10T02:23:01Z"
                                },
                                {
                                    "window": "5h",
                                    "remaining_fraction": 0.8016,
                                    "description": "You have used some of your 5-hour limit, it will fully refresh in 1 hour, 12 minutes.",
                                    "reset_time": "2026-12-03T07:23:01Z"
                                }
                            ]
                        },
                        {
                            "name": "Claude and GPT models",
                            "buckets": [
                                {
                                    "window": "5h",
                                    "remaining_fraction": 1.0,
                                    "reset_time": "1970-01-01T00:00:00Z"
                                }
                            ]
                        }
                    ]
                }
            }
        }"#;

        let gem = parse_agy_usage_json(sample, "gemini-4-neon").unwrap();
        assert_eq!(gem.compact_header(), "agy 5h:20% 7d:7%");
        assert_eq!(gem.active_group.as_deref(), Some("Gemini Models"));
        assert_eq!(
            gem.windows[0].reset_hint.as_deref(),
            Some("in 1 hour, 12 minutes")
        );
        let detail = gem.format_detail();
        assert!(detail.contains("Gemini Models (active)"));
        assert!(detail.contains("Claude and GPT models"));
        assert!(detail.contains("80% left"));

        let claude = parse_agy_usage_json(sample, "claude-opus-5-5").unwrap();
        assert_eq!(claude.active_group.as_deref(), Some("Claude and GPT models"));
        assert_eq!(claude.compact_header(), "agy 5h:0%");
    }

    #[test]
    fn parses_opencode_go_usage_json() {
        let sample = r#"{
            "usage": {
                "rolling": { "percent": 13.4, "resetIn": 4320 },
                "weekly": { "percent": 4.9 },
                "monthly": { "percent": 2.0 }
            }
        }"#;
        let q = parse_opencode_usage_json(sample).unwrap();
        assert_eq!(q.compact_header(), "opencode 5h:13% 7d:5% 30d:2%");
        assert_eq!(q.windows[0].reset_hint.as_deref(), Some("in 1h 12m"));
    }

    #[test]
    fn parses_codex_wham_usage_json() {
        let sample = r#"{
            "plan_type": "plus",
            "rate_limit": {
                "primary_window": {
                    "used_percent": 18,
                    "limit_window_seconds": 18000,
                    "reset_after_seconds": 7200
                },
                "secondary_window": {
                    "used_percent": 4,
                    "limit_window_seconds": 604800,
                    "reset_after_seconds": 432000
                }
            }
        }"#;
        let q = parse_codex_usage_json(sample).unwrap();
        assert_eq!(q.compact_header(), "codex 5h:18% 7d:4%");
        assert_eq!(q.windows[0].reset_hint.as_deref(), Some("in 2h 0m"));
        assert_eq!(q.windows[1].reset_hint.as_deref(), Some("in 5d 0h"));
    }
}
