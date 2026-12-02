pub mod anthropic;
pub mod openai;

use crate::config::{ProviderKind, ResolvedModel};
use crate::session::Message;
use anyhow::Result;
use async_trait::async_trait;
use serde::Serialize;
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
    TextDelta(String),
    ToolCall {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    Usage(Usage),
}

pub struct CompletionRequest<'a> {
    pub system: &'a str,
    pub messages: &'a [Message],
    pub tools: &'a [ToolDefinition],
}

#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn model_name(&self) -> &str;

    /// Stream one assistant turn into `tx`. Returns when the response stream ends.
    async fn stream(
        &self,
        req: CompletionRequest<'_>,
        tx: mpsc::UnboundedSender<StreamEvent>,
    ) -> Result<()>;
}

pub fn build_provider(resolved: &ResolvedModel) -> Box<dyn LlmProvider> {
    match resolved.provider {
        ProviderKind::OpenAi => Box::new(openai::OpenAiProvider::new(resolved.clone())),
        ProviderKind::Anthropic => Box::new(anthropic::AnthropicProvider::new(resolved.clone())),
    }
}
