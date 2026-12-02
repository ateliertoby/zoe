use super::{CompletionRequest, LlmProvider, StreamEvent, ToolDefinition, Usage};
use crate::config::ResolvedModel;
use crate::session::{ContentBlock, Message, Role};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use tokio::sync::mpsc;

pub struct OpenAiProvider {
    client: reqwest::Client,
    cfg: ResolvedModel,
}

impl OpenAiProvider {
    pub fn new(cfg: ResolvedModel) -> Self {
        Self {
            client: reqwest::Client::new(),
            cfg,
        }
    }

    fn endpoint(&self) -> String {
        let base = self.cfg.base_url.trim_end_matches('/');
        if base.ends_with("/chat/completions") {
            base.to_string()
        } else {
            format!("{base}/chat/completions")
        }
    }
}

#[derive(Default)]
struct PendingToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[async_trait]
impl LlmProvider for OpenAiProvider {
    fn model_name(&self) -> &str {
        &self.cfg.model
    }

    async fn stream(
        &self,
        req: CompletionRequest<'_>,
        tx: mpsc::UnboundedSender<StreamEvent>,
    ) -> Result<()> {
        let body = build_payload(&self.cfg, req.system, req.messages, req.tools);
        let mut http_req = self
            .client
            .post(self.endpoint())
            .header("content-type", "application/json")
            .json(&body);
        if !self.cfg.api_key.is_empty() {
            http_req = http_req.bearer_auth(&self.cfg.api_key);
        }
        for (k, v) in &self.cfg.headers {
            http_req = http_req.header(k.as_str(), v.as_str());
        }

        let resp = http_req
            .send()
            .await
            .with_context(|| format!("POST {}", self.endpoint()))?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            bail!("OpenAI-compatible API error ({status}): {text}");
        }

        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        let mut tool_calls: BTreeMap<usize, PendingToolCall> = BTreeMap::new();

        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            buf.push_str(&String::from_utf8_lossy(&chunk));

            while let Some(pos) = buf.find('\n') {
                let line = buf[..pos].trim_end_matches('\r').to_string();
                buf.drain(..=pos);
                process_sse_line(&line, &tx, &mut tool_calls);
            }
        }
        if !buf.trim().is_empty() {
            process_sse_line(buf.trim(), &tx, &mut tool_calls);
        }

        for (_idx, tc) in tool_calls {
            if tc.name.is_empty() {
                continue;
            }
            let input: Value = if tc.arguments.trim().is_empty() {
                json!({})
            } else {
                serde_json::from_str(&tc.arguments)
                    .unwrap_or_else(|_| json!({ "_raw": tc.arguments }))
            };
            let _ = tx.send(StreamEvent::ToolCall {
                id: if tc.id.is_empty() {
                    format!("call_{}", tc.name)
                } else {
                    tc.id
                },
                name: tc.name,
                input,
            });
        }

        Ok(())
    }
}

fn process_sse_line(
    line: &str,
    tx: &mpsc::UnboundedSender<StreamEvent>,
    tool_calls: &mut BTreeMap<usize, PendingToolCall>,
) {
    let Some(data) = line.strip_prefix("data:") else {
        return;
    };
    let data = data.trim();
    if data.is_empty() || data == "[DONE]" {
        return;
    }
    let Ok(val) = serde_json::from_str::<Value>(data) else {
        return;
    };

    if let Some(usage) = val.get("usage").filter(|u| !u.is_null()) {
        let input_tokens = usage
            .get("prompt_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let output_tokens = usage
            .get("completion_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let cached_tokens = usage
            .pointer("/prompt_tokens_details/cached_tokens")
            .and_then(|v| v.as_u64())
            .or_else(|| usage.get("prompt_cache_hit_tokens").and_then(|v| v.as_u64()))
            .unwrap_or(0);
        let _ = tx.send(StreamEvent::Usage(Usage {
            input_tokens,
            output_tokens,
            cached_tokens,
        }));
    }

    let Some(delta) = val.pointer("/choices/0/delta") else {
        return;
    };

    // DeepSeek / OpenRouter / reasoning models stream thinking in `reasoning_content` or `reasoning`.
    if let Some(r) = delta
        .get("reasoning_content")
        .or_else(|| delta.get("reasoning"))
        .and_then(|v| v.as_str())
    {
        if !r.is_empty() {
            let _ = tx.send(StreamEvent::ThinkingDelta(r.to_string()));
        }
    }

    if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
        if !c.is_empty() {
            let _ = tx.send(StreamEvent::TextDelta(c.to_string()));
        }
    }

    if let Some(arr) = delta.get("tool_calls").and_then(|v| v.as_array()) {
        for item in arr {
            let idx = item.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let entry = tool_calls.entry(idx).or_default();
            if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                entry.id.push_str(id);
            }
            if let Some(name) = item.pointer("/function/name").and_then(|v| v.as_str()) {
                entry.name.push_str(name);
            }
            if let Some(args) = item.pointer("/function/arguments").and_then(|v| v.as_str()) {
                entry.arguments.push_str(args);
            }
        }
    }
}

fn build_payload(
    cfg: &ResolvedModel,
    system: &str,
    messages: &[Message],
    tools: &[ToolDefinition],
) -> Value {
    let mut api_msgs: Vec<Value> = Vec::new();
    if !system.is_empty() {
        api_msgs.push(json!({ "role": "system", "content": system }));
    }

    for msg in messages {
        match msg.role {
            Role::User => {
                // Separate tool results (role: "tool") from user text/image parts.
                let mut user_parts: Vec<Value> = Vec::new();
                for block in &msg.content {
                    match block {
                        ContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            ..
                        } => {
                            api_msgs.push(json!({
                                "role": "tool",
                                "tool_call_id": tool_use_id,
                                "content": content,
                            }));
                        }
                        ContentBlock::Text { text } => {
                            user_parts.push(json!({ "type": "text", "text": text }));
                        }
                        ContentBlock::Image {
                            media_type,
                            base64_data,
                            ..
                        } => {
                            user_parts.push(json!({
                                "type": "image_url",
                                "image_url": { "url": format!("data:{media_type};base64,{base64_data}") }
                            }));
                        }
                        _ => {}
                    }
                }
                if !user_parts.is_empty() {
                    if user_parts.len() == 1 && user_parts[0]["type"] == "text" {
                        api_msgs.push(json!({
                            "role": "user",
                            "content": user_parts[0]["text"],
                        }));
                    } else {
                        api_msgs.push(json!({
                            "role": "user",
                            "content": user_parts,
                        }));
                    }
                }
            }
            Role::Assistant => {
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut calls: Vec<Value> = Vec::new();
                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text: t } => text.push_str(t),
                        ContentBlock::Thinking { text: t, .. } => reasoning.push_str(t),
                        ContentBlock::ToolUse { id, name, input } => {
                            calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": serde_json::to_string(input).unwrap_or_else(|_| "{}".into()),
                                }
                            }));
                        }
                        _ => {}
                    }
                }
                let mut obj = serde_json::Map::new();
                obj.insert("role".into(), json!("assistant"));
                if text.is_empty() && !calls.is_empty() {
                    obj.insert("content".into(), Value::Null);
                } else {
                    obj.insert("content".into(), json!(text));
                }
                if !reasoning.is_empty() {
                    // Required by DeepSeek reasoner during multi-step tool calling.
                    obj.insert("reasoning_content".into(), json!(reasoning));
                }
                if !calls.is_empty() {
                    obj.insert("tool_calls".into(), Value::Array(calls));
                }
                api_msgs.push(Value::Object(obj));
            }
        }
    }

    let api_tools: Vec<Value> = tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                }
            })
        })
        .collect();

    let mut payload = json!({
        "model": cfg.model,
        "messages": api_msgs,
        "max_tokens": cfg.max_tokens,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if !api_tools.is_empty() {
        payload["tools"] = Value::Array(api_tools);
    }
    if let Some(effort) = &cfg.reasoning_effort {
        payload["reasoning_effort"] = json!(effort);
    }
    payload
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_deepseek_reasoning_and_streamed_tool_calls() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut tcs = BTreeMap::new();

        process_sse_line(
            r#"data: {"choices":[{"delta":{"reasoning_content":"step 1"}}]}"#,
            &tx,
            &mut tcs,
        );
        process_sse_line(
            r#"data: {"choices":[{"delta":{"content":"hello"}}]}"#,
            &tx,
            &mut tcs,
        );
        process_sse_line(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"Bash","arguments":"{\"com"}}]}}]}"#,
            &tx,
            &mut tcs,
        );
        process_sse_line(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"mand\":\"ls\"}"}}]}}]}"#,
            &tx,
            &mut tcs,
        );

        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::ThinkingDelta(s) if s == "step 1"));
        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::TextDelta(s) if s == "hello"));
        assert_eq!(tcs[&0].id, "call_1");
        assert_eq!(tcs[&0].name, "Bash");
        assert_eq!(tcs[&0].arguments, r#"{"command":"ls"}"#);
    }
}
