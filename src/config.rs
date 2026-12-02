use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderKind {
    OpenAi,
    Anthropic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProfile {
    pub provider: ProviderKind,
    pub model: String,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Optional thinking token budget (used by Anthropic extended thinking).
    #[serde(default)]
    pub thinking_budget: Option<u32>,
    /// Optional reasoning effort (`low`, `medium`, `high` — used by OpenAI / OpenCode Go).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Extra HTTP headers sent on every request (e.g. `x-opencode-session` for OpenCode Go).
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GuardConfig {
    /// Hosts pre-approved for outbound mutating requests (e.g. LLM endpoints for sub-agents
    /// like `claude -p` or `codex exec`: `api.anthropic.com`, `chatgpt.com`).
    #[serde(default)]
    pub allow_hosts: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FileConfig {
    #[serde(default)]
    pub default_model: Option<String>,
    #[serde(default)]
    pub guard: GuardConfig,
    #[serde(default)]
    pub models: BTreeMap<String, ModelProfile>,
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
}

/// CLI override options for model resolution.
#[derive(Debug, Clone, Default)]
pub struct ModelOverrides {
    pub model: Option<String>,
    pub provider: Option<ProviderKind>,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
}

pub fn default_config_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config/zoe/config.toml"))
}

pub fn load_file_config(path: Option<&Path>) -> Result<FileConfig> {
    let Some(p) = path
        .map(PathBuf::from)
        .or_else(default_config_path)
    else {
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

/// Resolve a model from: CLI overrides -> named profile in `config.toml` -> env var auto-detect.
pub fn resolve_model(cfg: &FileConfig, ov: &ModelOverrides) -> Result<ResolvedModel> {
    // 1. Check if requested name (or default_model) matches a profile in config.toml
    let requested_name = ov
        .model
        .as_deref()
        .or(cfg.default_model.as_deref());

    if let Some(name) = requested_name {
        if let Some(prof) = cfg.models.get(name) {
            let provider = ov.provider.unwrap_or(prof.provider);
            let base_url = ov
                .base_url
                .clone()
                .or_else(|| prof.base_url.clone())
                .unwrap_or_else(|| default_base_url(provider).to_string());
            let api_key = ov
                .api_key
                .clone()
                .or_else(|| prof.api_key.clone())
                .or_else(|| {
                    prof.api_key_env
                        .as_deref()
                        .and_then(|k| std::env::var(k).ok())
                })
                .or_else(|| default_env_key(provider))
                .unwrap_or_default();
            return Ok(ResolvedModel {
                name: name.to_string(),
                provider,
                model: prof.model.clone(),
                base_url,
                api_key,
                max_tokens: prof.max_tokens.unwrap_or(8192),
                thinking_budget: prof.thinking_budget,
                reasoning_effort: prof.reasoning_effort.clone(),
                headers: prof.headers.clone(),
            });
        }
    }

    // 2. Zero-config auto-detection from standard env vars or explicit overrides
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
            .or_else(|| default_env_key(prov))
            .unwrap_or_default();
        let mdl = ov
            .model
            .clone()
            .or_else(|| std::env::var("ZOE_MODEL").ok())
            .unwrap_or_else(|| default_model_id(prov).to_string());
        (prov, base, mdl, key)
    } else if ov.provider == Some(ProviderKind::Anthropic)
        || (ov.provider.is_none() && std::env::var("ANTHROPIC_API_KEY").is_ok())
    {
        let key = ov
            .api_key
            .clone()
            .or_else(|| std::env::var("ANTHROPIC_API_KEY").ok())
            .unwrap_or_default();
        let mdl = ov
            .model
            .clone()
            .or_else(|| std::env::var("ZOE_MODEL").ok())
            .unwrap_or_else(|| "claude-sonnet-4-20250514".to_string());
        (
            ProviderKind::Anthropic,
            default_base_url(ProviderKind::Anthropic).to_string(),
            mdl,
            key,
        )
    } else if ov.provider.is_none() && std::env::var("DEEPSEEK_API_KEY").is_ok() {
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
    } else if ov.provider == Some(ProviderKind::OpenAi)
        || std::env::var("OPENAI_API_KEY").is_ok()
    {
        let key = ov
            .api_key
            .clone()
            .or_else(|| std::env::var("OPENAI_API_KEY").ok())
            .unwrap_or_default();
        let mdl = ov
            .model
            .clone()
            .or_else(|| std::env::var("ZOE_MODEL").ok())
            .unwrap_or_else(|| "gpt-4.1".to_string());
        (
            ProviderKind::OpenAi,
            default_base_url(ProviderKind::OpenAi).to_string(),
            mdl,
            key,
        )
    } else {
        bail!(
            "No model configured. Set one of ANTHROPIC_API_KEY / DEEPSEEK_API_KEY / OPENAI_API_KEY / ZOE_BASE_URL, \
             or define a profile in ~/.config/zoe/config.toml."
        );
    };

    if api_key.is_empty() && !is_local_url(&base_url) {
        bail!(
            "API key is missing for {model} ({base_url}). Set the corresponding env var or api_key in config.toml."
        );
    }

    Ok(ResolvedModel {
        name: model.clone(),
        provider,
        model,
        base_url,
        api_key,
        max_tokens: 8192,
        thinking_budget: None,
        reasoning_effort: None,
        headers: BTreeMap::new(),
    })
}

fn default_base_url(p: ProviderKind) -> &'static str {
    match p {
        ProviderKind::OpenAi => "https://api.openai.com/v1",
        ProviderKind::Anthropic => "https://api.anthropic.com",
    }
}

fn default_model_id(p: ProviderKind) -> &'static str {
    match p {
        ProviderKind::OpenAi => "gpt-4.1",
        ProviderKind::Anthropic => "claude-sonnet-4-20250514",
    }
}

fn default_env_key(p: ProviderKind) -> Option<String> {
    match p {
        ProviderKind::OpenAi => std::env::var("OPENAI_API_KEY")
            .ok()
            .or_else(|| std::env::var("DEEPSEEK_API_KEY").ok()),
        ProviderKind::Anthropic => std::env::var("ANTHROPIC_API_KEY").ok(),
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
    }

    #[test]
    fn local_llm_url_allows_empty_api_key() {
        let cfg = FileConfig::default();
        let ov = ModelOverrides {
            model: Some("qwen3-coder".into()),
            provider: Some(ProviderKind::OpenAi),
            base_url: Some("http://127.0.0.1:1234/v1".into()),
            api_key: None,
        };
        let resolved = resolve_model(&cfg, &ov).unwrap();
        assert_eq!(resolved.model, "qwen3-coder");
        assert!(resolved.api_key.is_empty());
    }
}
