use super::{CompletionRequest, LlmProvider, StreamEvent, ToolDefinition, Usage};
use crate::config::ResolvedModel;
use crate::session::{ContentBlock, Message, Role};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use tokio::sync::mpsc;

pub struct AnthropicProvider {
    client: reqwest::Client,
    cfg: ResolvedModel,
}

impl AnthropicProvider {
    pub fn new(cfg: ResolvedModel) -> Self {
        Self {
            client: reqwest::Client::new(),
            cfg,
        }
    }

    fn endpoint(&self) -> String {
        let base = self.cfg.base_url.trim_end_matches('/');
        if base.ends_with("/v1/messages") {
            base.to_string()
        } else {
            format!("{base}/v1/messages")
        }
    }
}

#[derive(Default)]
struct PendingToolUse {
    id: String,
    name: String,
    json_buf: String,
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    fn model_name(&self) -> &str {
        &self.cfg.model
    }

    async fn stream(
        &self,
        req: CompletionRequest<'_>,
        tx: mpsc::UnboundedSender<StreamEvent>,
    ) -> Result<()> {
        let mut body = build_payload(&self.cfg, req.system, req.messages, req.tools);
        if let Some(n) = req.max_tokens_override {
            // `max_tokens` must exceed the thinking budget, and thinking params must stay
            // unchanged or the cached message prefix is invalidated.
            body["max_tokens"] = (n + self.cfg.thinking_budget.unwrap_or(0)).into();
        }
        let resp = self
            .client
            .post(self.endpoint())
            .header("x-api-key", &self.cfg.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .json(&body)
            .send()
            .await
            .with_context(|| format!("POST {}", self.endpoint()))?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            bail!("Anthropic API error ({status}): {text}");
        }

        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        let mut pending_tools: BTreeMap<usize, PendingToolUse> = BTreeMap::new();
        let mut usage = Usage::default();

        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            buf.push_str(&String::from_utf8_lossy(&chunk));

            while let Some(pos) = buf.find('\n') {
                let line = buf[..pos].trim_end_matches('\r').to_string();
                buf.drain(..=pos);
                process_sse_line(&line, &tx, &mut pending_tools, &mut usage)?;
            }
        }
        if !buf.trim().is_empty() {
            process_sse_line(buf.trim(), &tx, &mut pending_tools, &mut usage)?;
        }

        if usage.input_tokens > 0 || usage.output_tokens > 0 {
            let _ = tx.send(StreamEvent::Usage(usage));
        }

        Ok(())
    }
}

fn process_sse_line(
    line: &str,
    tx: &mpsc::UnboundedSender<StreamEvent>,
    pending_tools: &mut BTreeMap<usize, PendingToolUse>,
    usage: &mut Usage,
) -> Result<()> {
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(());
    };
    let data = data.trim();
    if data.is_empty() {
        return Ok(());
    }
    let Ok(val) = serde_json::from_str::<Value>(data) else {
        return Ok(());
    };

    match val.get("type").and_then(|v| v.as_str()).unwrap_or("") {
        "error" => {
            let msg = val
                .pointer("/error/message")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown Anthropic stream error");
            bail!("Anthropic stream error: {msg}");
        }
        "message_start" => {
            if let Some(u) = val.pointer("/message/usage") {
                let field = |k: &str| u.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
                usage.cached_tokens = field("cache_read_input_tokens");
                // Anthropic's `input_tokens` excludes cache reads/writes; report the full prompt
                // size like the other providers so ctx display and auto-compact see real context.
                usage.input_tokens = field("input_tokens")
                    + usage.cached_tokens
                    + field("cache_creation_input_tokens");
            }
        }
        "message_delta" => {
            if let Some(u) = val.get("usage") {
                if let Some(out) = u.get("output_tokens").and_then(|v| v.as_u64()) {
                    usage.output_tokens = out;
                }
            }
        }
        "content_block_start" => {
            let idx = val.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            if let Some(cb) = val.get("content_block") {
                if cb.get("type").and_then(|v| v.as_str()) == Some("tool_use") {
                    let id = cb
                        .get("id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let name = cb
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    pending_tools.insert(
                        idx,
                        PendingToolUse {
                            id,
                            name,
                            json_buf: String::new(),
                        },
                    );
                }
            }
        }
        "content_block_delta" => {
            let idx = val.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            if let Some(delta) = val.get("delta") {
                match delta.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                    "text_delta" => {
                        if let Some(t) = delta.get("text").and_then(|v| v.as_str()) {
                            let _ = tx.send(StreamEvent::TextDelta(t.to_string()));
                        }
                    }
                    "thinking_delta" => {
                        if let Some(t) = delta.get("thinking").and_then(|v| v.as_str()) {
                            let _ = tx.send(StreamEvent::ThinkingDelta(t.to_string()));
                        }
                    }
                    "signature_delta" => {
                        if let Some(s) = delta.get("signature").and_then(|v| v.as_str()) {
                            let _ = tx.send(StreamEvent::ThinkingSignature(s.to_string()));
                        }
                    }
                    "input_json_delta" => {
                        if let Some(partial) = delta.get("partial_json").and_then(|v| v.as_str()) {
                            if let Some(tc) = pending_tools.get_mut(&idx) {
                                tc.json_buf.push_str(partial);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        "content_block_stop" => {
            let idx = val.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            if let Some(tc) = pending_tools.remove(&idx) {
                let input: Value = if tc.json_buf.trim().is_empty() {
                    json!({})
                } else {
                    serde_json::from_str(&tc.json_buf)
                        .unwrap_or_else(|_| json!({ "_raw": tc.json_buf }))
                };
                let _ = tx.send(StreamEvent::ToolCall {
                    id: tc.id,
                    name: tc.name,
                    input,
                    extra_content: None,
                });
            }
        }
        _ => {}
    }

    Ok(())
}

fn build_payload(
    cfg: &ResolvedModel,
    system: &str,
    messages: &[Message],
    tools: &[ToolDefinition],
) -> Value {
    let mut api_msgs: Vec<Value> = Vec::new();
    for msg in messages {
        let role = match msg.role {
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        let mut blocks: Vec<Value> = Vec::new();
        for b in &msg.content {
            match b {
                ContentBlock::Text { text } if !text.is_empty() => {
                    blocks.push(json!({ "type": "text", "text": text }));
                }
                ContentBlock::Thinking { text, signature, .. } => {
                    if let Some(sig) = signature {
                        blocks.push(json!({
                            "type": "thinking",
                            "thinking": text,
                            "signature": sig,
                        }));
                    }
                }
                ContentBlock::ToolUse {
                    id, name, input, ..
                } => {
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": id,
                        "name": name,
                        "input": input,
                    }));
                }
                ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error,
                    ..
                } => {
                    blocks.push(json!({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": content,
                        "is_error": is_error,
                    }));
                }
                ContentBlock::Image {
                    media_type,
                    base64_data,
                    ..
                } => {
                    blocks.push(json!({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": base64_data,
                        }
                    }));
                }
                _ => {}
            }
        }
        if !blocks.is_empty() {
            api_msgs.push(json!({ "role": role, "content": blocks }));
        }
    }

    // Mark the last user message for prompt caching.
    if let Some(last_user) = api_msgs
        .iter_mut()
        .rev()
        .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
    {
        if let Some(last_block) = last_user
            .get_mut("content")
            .and_then(|v| v.as_array_mut())
            .and_then(|arr| arr.last_mut())
        {
            if let Some(obj) = last_block.as_object_mut() {
                obj.insert("cache_control".into(), json!({ "type": "ephemeral" }));
            }
        }
    }

    let api_tools: Vec<Value> = tools
        .iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
            })
        })
        .collect();

    let mut payload = json!({
        "model": cfg.model,
        "max_tokens": cfg.max_tokens,
        "messages": api_msgs,
        "stream": true,
    });
    if !system.is_empty() {
        payload["system"] = json!([{
            "type": "text",
            "text": system,
            "cache_control": { "type": "ephemeral" },
        }]);
    }
    if !api_tools.is_empty() {
        payload["tools"] = Value::Array(api_tools);
    }
    if let Some(budget) = cfg.thinking_budget {
        payload["thinking"] = json!({
            "type": "enabled",
            "budget_tokens": budget,
        });
    }
    payload
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_anthropic_thinking_text_and_tool_use() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut tools = BTreeMap::new();
        let mut usage = Usage::default();

        process_sse_line(
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}}"#,
            &tx,
            &mut tools,
            &mut usage,
        )
        .unwrap();
        process_sse_line(
            r#"data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"hi"}}"#,
            &tx,
            &mut tools,
            &mut usage,
        )
        .unwrap();
        process_sse_line(
            r#"data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"tu_1","name":"Read"}}"#,
            &tx,
            &mut tools,
            &mut usage,
        )
        .unwrap();
        process_sse_line(
            r#"data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"a.rs\"}"}}"#,
            &tx,
            &mut tools,
            &mut usage,
        )
        .unwrap();
        process_sse_line(
            r#"data: {"type":"content_block_stop","index":2}"#,
            &tx,
            &mut tools,
            &mut usage,
        )
        .unwrap();

        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::ThinkingDelta(s) if s == "hmm"));
        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::TextDelta(s) if s == "hi"));
        assert!(
            matches!(rx.try_recv().unwrap(), StreamEvent::ToolCall { id, name, input, .. } if id == "tu_1" && name == "Read" && input["path"] == "a.rs")
        );
    }
}
