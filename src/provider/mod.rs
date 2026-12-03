pub mod anthropic;
pub mod codex;
pub mod codex_auth;
pub mod openai;

use crate::config::{ProviderKind, ResolvedModel};
use crate::session::Message;
use anyhow::Result;
use async_trait::async_trait;
use serde::Serialize;
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Serialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: serde_json::Value,
}

#[derive(Debug, Clone, Default)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_tokens: u64,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    ThinkingDelta(String),
    ThinkingSignature(String),
    ReasoningItem {
        encrypted_content: String,
        summary: Vec<serde_json::Value>,
    },
    TextDelta(String),
    ToolCall {
        id: String,
        name: String,
        input: serde_json::Value,
        extra_content: Option<serde_json::Value>,
    },
    Usage(Usage),
    /// Human-only telemetry (e.g. Codex quota usage %). Never sent back to any model.
    QuotaInfo(String),
}

pub struct CompletionRequest<'a> {
    pub system: &'a str,
    pub messages: &'a [Message],
    pub tools: &'a [ToolDefinition],
    pub session_id: &'a str,
    /// Cap output tokens for this request only (e.g. tiny keepwarm pings). `None` uses the
    /// profile's `max_tokens`. Providers whose API takes no output cap ignore it.
    pub max_tokens_override: Option<u32>,
}

#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn model_name(&self) -> &str;

    fn reasoning_effort(&self) -> Option<&str> {
        None
    }

    /// Stream one assistant turn into `tx`. Returns when the response stream ends.
    async fn stream(
        &self,
        req: CompletionRequest<'_>,
        tx: mpsc::UnboundedSender<StreamEvent>,
    ) -> Result<()>;
}

pub fn build_provider(resolved: &ResolvedModel) -> Result<Box<dyn LlmProvider>> {
    match resolved.provider {
        ProviderKind::OpenAi
        | ProviderKind::Gemini
        | ProviderKind::OpenCodeGo
        | ProviderKind::OpenRouter => Ok(Box::new(openai::OpenAiProvider::new(resolved.clone()))),
        ProviderKind::Anthropic => Ok(Box::new(anthropic::AnthropicProvider::new(
            resolved.clone(),
        ))),
        ProviderKind::Codex => Ok(Box::new(codex::CodexProvider::new(resolved.clone())?)),
        ProviderKind::Acp => anyhow::bail!(
            "profile `{}` is an ACP agent backend (`{}`): it runs interactive turns only and \
             cannot serve one-shot requests (review, brief); pick an LLM profile instead",
            resolved.name,
            resolved.command.as_deref().unwrap_or("agy"),
        ),
        ProviderKind::ClaudeCode => anyhow::bail!(
            "profile `{}` is a Claude Code agent backend (`{}`): it runs interactive turns \
             (or `zoe delegate`) only and cannot serve tool-free one-shot requests (review, \
             brief); pick an LLM profile instead",
            resolved.name,
            resolved.command.as_deref().unwrap_or(crate::config::CLAUDE_COMMAND),
        ),
    }
}

pub(crate) fn is_retryable_status(status: reqwest::StatusCode) -> bool {
    matches!(status.as_u16(), 429 | 500 | 502 | 503 | 504 | 529)
}

pub(crate) fn retry_delay(attempt: usize, retry_after_secs: Option<u64>) -> Duration {
    if let Some(secs) = retry_after_secs {
        return Duration::from_secs(secs.clamp(1, 30));
    }
    let backoff = 1u64 << attempt.min(4);
    Duration::from_secs(backoff)
}
