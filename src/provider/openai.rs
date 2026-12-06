use super::{
    CompletionRequest, LlmProvider, StreamEvent, ToolDefinition, Usage, is_retryable_status,
    retry_delay,
};
use crate::config::{CacheStyle, ResolvedModel};
use crate::session::{ContentBlock, Message, Role};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use tokio::sync::mpsc;

const MAX_RETRIES: usize = 3;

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

    fn build_http_req(&self, body: &Value, session_id: &str) -> reqwest::RequestBuilder {
        let mut http_req = self
            .client
            .post(self.endpoint())
            .header("content-type", "application/json")
            .json(body);
        if !self.cfg.api_key.is_empty() {
            http_req = http_req.bearer_auth(&self.cfg.api_key);
        }
        if let Some(hdr) = &self.cfg.session_header {
            if !session_id.is_empty() {
                http_req = http_req.header(hdr.as_str(), session_id);
            }
        }
        for (k, v) in &self.cfg.headers {
            http_req = http_req.header(k.as_str(), v.as_str());
        }
        http_req
    }
}

#[derive(Default)]
struct PendingToolCall {
    id: String,
    name: String,
    arguments: String,
    extra_content: Option<Value>,
}

#[async_trait]
impl LlmProvider for OpenAiProvider {
    fn model_name(&self) -> &str {
        &self.cfg.model
    }

    fn reasoning_effort(&self) -> Option<&str> {
        self.cfg.reasoning_effort.as_deref()
    }

    async fn stream(
        &self,
        req: CompletionRequest<'_>,
        tx: mpsc::UnboundedSender<StreamEvent>,
    ) -> Result<()> {
        let mut body = build_payload(&self.cfg, req.system, req.messages, req.tools);
        if let Some(n) = req.max_tokens_override {
            body["max_tokens"] = n.into();
        }

        let mut resp_opt = None;
        let mut last_err = None;
        for attempt in 0..=MAX_RETRIES {
            match self.build_http_req(&body, req.session_id).send().await {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        resp_opt = Some(resp);
                        break;
                    }
                    let retry_after = resp
                        .headers()
                        .get("retry-after")
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.trim().parse::<u64>().ok());
                    let text = resp.text().await.unwrap_or_default();
                    let err_msg = format!("API error ({status}): {text}");
                    if is_retryable_status(status) && attempt < MAX_RETRIES {
                        tokio::time::sleep(retry_delay(attempt, retry_after)).await;
                        last_err = Some(anyhow::anyhow!("{err_msg}"));
                        continue;
                    }
                    bail!("{err_msg}");
                }
                Err(e) => {
                    if attempt < MAX_RETRIES {
                        tokio::time::sleep(retry_delay(attempt, None)).await;
                        last_err = Some(anyhow::Error::new(e).context(format!("POST {}", self.endpoint())));
                        continue;
                    }
                    return Err(e).with_context(|| format!("POST {}", self.endpoint()));
                }
            }
        }

        let resp = match resp_opt {
            Some(r) => r,
            None => return Err(last_err.unwrap_or_else(|| anyhow::anyhow!("API request failed"))),
        };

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
                extra_content: tc.extra_content,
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

    // DeepSeek / OpenCode Go / OpenRouter / Gemini reasoning stream.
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
            let raw_idx = item.get("index").and_then(|v| v.as_u64()).map(|v| v as usize);
            let incoming_id = item
                .get("id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());

            let target_idx = if let Some(id) = incoming_id {
                if let Some((&k, _)) = tool_calls.iter().find(|(_, tc)| tc.id == id) {
                    k
                } else if let Some(idx) = raw_idx {
                    match tool_calls.get(&idx) {
                        Some(existing) if !existing.id.is_empty() => {
                            tool_calls.keys().next_back().map_or(0, |k| k + 1)
                        }
                        _ => idx,
                    }
                } else {
                    tool_calls.keys().next_back().map_or(0, |k| k + 1)
                }
            } else if let Some(idx) = raw_idx {
                idx
            } else {
                tool_calls.keys().next_back().copied().unwrap_or(0)
            };

            let entry = tool_calls.entry(target_idx).or_default();
            if let Some(id) = incoming_id {
                if entry.id.is_empty() {
                    entry.id.push_str(id);
                }
            }
            if let Some(name) = item.pointer("/function/name").and_then(|v| v.as_str()) {
                entry.name.push_str(name);
            }
            if let Some(args) = item.pointer("/function/arguments").and_then(|v| v.as_str()) {
                entry.arguments.push_str(args);
            }
            // Gemini OpenAI-compatible route sends opaque `extra_content` (e.g. thought_signature)
            // on tool calls that MUST be echoed back on subsequent turns to avoid HTTP 400.
            if let Some(ec) = item.get("extra_content").filter(|v| !v.is_null()) {
                entry.extra_content = Some(ec.clone());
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
        if cfg.cache_style == CacheStyle::ContentPart {
            api_msgs.push(json!({
                "role": "system",
                "content": [{
                    "type": "text",
                    "text": system,
                    "cache_control": { "type": "ephemeral" }
                }]
            }));
        } else {
            api_msgs.push(json!({ "role": "system", "content": system }));
        }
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
                        ContentBlock::ToolUse {
                            id,
                            name,
                            input,
                            extra_content,
                        } => {
                            let mut call_obj = json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": serde_json::to_string(input).unwrap_or_else(|_| "{}".into()),
                                }
                            });
                            if let Some(ec) = extra_content {
                                call_obj["extra_content"] = ec.clone();
                            }
                            calls.push(call_obj);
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
                if cfg.reasoning_passback && !reasoning.is_empty() {
                    // Required by DeepSeek reasoner / OpenCode Go during multi-step tool calling.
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
    if cfg.cache_style == CacheStyle::TopLevel {
        payload["cache_control"] = json!({ "type": "ephemeral" });
    }
    payload
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ProviderKind;

    fn sample_cfg(provider: ProviderKind, passback: bool, cache_style: CacheStyle) -> ResolvedModel {
        ResolvedModel {
            name: "test".into(),
            provider,
            model: "gemini-2.5-pro".into(),
            base_url: "https://generativelanguage.googleapis.com/v1beta/openai".into(),
            api_key: "k".into(),
            max_tokens: 4096,
            thinking_budget: None,
            reasoning_effort: Some("high".into()),
            headers: BTreeMap::new(),
            session_header: None,
            reasoning_passback: passback,
            cache_style,
            command: None,
            args: Vec::new(),
            efforts: Vec::new(),
        }
    }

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

    #[test]
    fn preserves_and_echoes_gemini_extra_content_thought_signature() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut tcs = BTreeMap::new();
        let sig = json!({"google": {"thought_signature": "opaque-sig-123"}});

        process_sse_line(
            &format!(
                r#"data: {{"choices":[{{"delta":{{"tool_calls":[{{"index":0,"id":"c1","extra_content":{},"function":{{"name":"Read","arguments":"{{\"path\":\"a.rs\"}}"}}}}]}}}}]}}"#,
                sig
            ),
            &tx,
            &mut tcs,
        );
        assert_eq!(tcs[&0].extra_content.as_ref(), Some(&sig));

        let cfg = sample_cfg(ProviderKind::Gemini, false, CacheStyle::Off);
        let msgs = vec![Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::Thinking {
                    text: "secret thought".into(),
                    signature: None,
                    text_blob: None,
                    text_chars: None,
                },
                ContentBlock::ToolUse {
                    id: "c1".into(),
                    name: "Read".into(),
                    input: json!({"path": "a.rs"}),
                    extra_content: Some(sig.clone()),
                },
            ],
        }];
        let payload = build_payload(&cfg, "sys", &msgs, &[]);
        assert_eq!(payload["messages"][1]["tool_calls"][0]["extra_content"], sig);
        assert!(payload["messages"][1].get("reasoning_content").is_none());
        assert!(payload.get("cache_control").is_none());
    }

    #[test]
    fn gemini_parallel_tool_calls_with_duplicate_or_missing_index_stay_separate() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut tcs = BTreeMap::new();
        let sig1 = json!({"google": {"thought_signature": "sig-1"}});

        // Gemini sends two parallel tool calls both with index: 0 and distinct ids.
        process_sse_line(
            &format!(
                r#"data: {{"choices":[{{"delta":{{"tool_calls":[{{"index":0,"id":"call_a","extra_content":{},"function":{{"name":"Read","arguments":"{{\"path\":\"a.rs\"}}"}}}},{{"index":0,"id":"call_b","function":{{"name":"Bash","arguments":"{{\"command\":\"ls\"}}"}}}}]}}}}]}}"#,
                sig1
            ),
            &tx,
            &mut tcs,
        );
        // Third parallel tool call with omitted index and distinct id.
        process_sse_line(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"id":"call_c","function":{"name":"View","arguments":"{\"path\":\"x.png\"}"}}]}}]}"#,
            &tx,
            &mut tcs,
        );

        assert_eq!(tcs.len(), 3);
        let calls: Vec<_> = tcs.values().collect();
        assert_eq!(calls[0].id, "call_a");
        assert_eq!(calls[0].name, "Read");
        assert_eq!(calls[0].arguments, r#"{"path":"a.rs"}"#);
        assert_eq!(calls[0].extra_content.as_ref(), Some(&sig1));

        assert_eq!(calls[1].id, "call_b");
        assert_eq!(calls[1].name, "Bash");
        assert_eq!(calls[1].arguments, r#"{"command":"ls"}"#);

        assert_eq!(calls[2].id, "call_c");
        assert_eq!(calls[2].name, "View");
        assert_eq!(calls[2].arguments, r#"{"path":"x.png"}"#);
    }

    #[test]
    fn openrouter_emits_top_level_cache_control() {
        let cfg = sample_cfg(ProviderKind::OpenRouter, false, CacheStyle::TopLevel);
        let payload = build_payload(&cfg, "sys", &[], &[]);
        assert_eq!(payload["cache_control"], json!({"type": "ephemeral"}));
    }
}
