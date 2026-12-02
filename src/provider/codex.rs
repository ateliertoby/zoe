use super::codex_auth::CodexAuth;
use super::{
    CompletionRequest, LlmProvider, StreamEvent, ToolDefinition, Usage, is_retryable_status,
    retry_delay,
};
use crate::config::ResolvedModel;
use crate::session::{ContentBlock, Message, Role};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::header::HeaderMap;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex, mpsc};

const DEFAULT_EFFORT: &str = "medium";
const MAX_RETRIES: usize = 3;

pub struct CodexProvider {
    client: reqwest::Client,
    cfg: ResolvedModel,
    auth: Arc<Mutex<CodexAuth>>,
}

impl CodexProvider {
    pub fn new(cfg: ResolvedModel) -> Result<Self> {
        let client = reqwest::Client::new();
        let auth = CodexAuth::load_default(client.clone())?;
        Ok(Self {
            client,
            cfg,
            auth: Arc::new(Mutex::new(auth)),
        })
    }

    fn endpoint(&self) -> String {
        let base = self.cfg.base_url.trim_end_matches('/');
        if base.ends_with("/responses") {
            base.to_string()
        } else {
            format!("{base}/responses")
        }
    }

    fn effective_effort(&self) -> &str {
        self.cfg
            .reasoning_effort
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_EFFORT)
    }

    async fn send_once(&self, body: &Value, session_id: &str) -> Result<reqwest::Response> {
        let (token, account_id) = {
            let mut auth = self.auth.lock().await;
            auth.ensure_valid().await?
        };
        let mut resp = self
            .build_http_req(&token, &account_id, session_id, body)
            .send()
            .await
            .with_context(|| format!("POST {}", self.endpoint()))?;

        // Refresh once on 401 in case the token was revoked or clock drifted.
        if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
            let (new_token, new_account_id) = {
                let mut auth = self.auth.lock().await;
                auth.force_refresh().await?
            };
            resp = self
                .build_http_req(&new_token, &new_account_id, session_id, body)
                .send()
                .await
                .with_context(|| format!("POST {} (after 401 refresh)", self.endpoint()))?;
        }

        Ok(resp)
    }

    fn build_http_req(
        &self,
        token: &str,
        account_id: &str,
        session_id: &str,
        body: &Value,
    ) -> reqwest::RequestBuilder {
        let mut req = self
            .client
            .post(self.endpoint())
            .header("Authorization", format!("Bearer {token}"))
            .header("chatgpt-account-id", account_id)
            .header("originator", "zoe")
            .header("User-Agent", format!("zoe/{}", env!("CARGO_PKG_VERSION")))
            .header("Accept", "text/event-stream")
            .header("Content-Type", "application/json")
            .json(body);

        if !session_id.is_empty() {
            req = req.header("session_id", session_id);
        }
        for (k, v) in &self.cfg.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        req
    }
}

#[async_trait]
impl LlmProvider for CodexProvider {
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
        // `req.max_tokens_override` is ignored: the Codex Responses backend takes no output cap.
        let body = build_body(
            &self.cfg.model,
            self.effective_effort(),
            req.system,
            req.messages,
            req.tools,
            req.session_id,
        );

        let mut last_err = None;
        let mut resp_opt = None;
        for attempt in 0..=MAX_RETRIES {
            match self.send_once(&body, req.session_id).await {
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
                    let rendered = serde_json::from_str::<Value>(&text)
                        .ok()
                        .and_then(|v| classify_error_payload(&v, now_unix(), false))
                        .unwrap_or_else(|| format!("Codex API error ({status}): {text}"));

                    // Do not retry hard quota exhaustion.
                    let is_quota = rendered.contains("usage_limit_reached")
                        || rendered.contains("usage_not_included");
                    if !is_quota && is_retryable_status(status) && attempt < MAX_RETRIES {
                        tokio::time::sleep(retry_delay(attempt, retry_after)).await;
                        last_err = Some(anyhow::anyhow!("{rendered}"));
                        continue;
                    }
                    bail!("{rendered}");
                }
                Err(e) => {
                    if attempt < MAX_RETRIES && !e.to_string().contains("not logged in") {
                        tokio::time::sleep(retry_delay(attempt, None)).await;
                        last_err = Some(e);
                        continue;
                    }
                    return Err(e);
                }
            }
        }

        let resp = match resp_opt {
            Some(r) => r,
            None => return Err(last_err.unwrap_or_else(|| anyhow::anyhow!("Codex request failed"))),
        };

        if let Some(quota_line) = format_quota_headers(resp.headers()) {
            let _ = tx.send(StreamEvent::QuotaInfo(quota_line));
        }

        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        let mut state = SseState::default();

        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            buf.push_str(&String::from_utf8_lossy(&chunk));

            while let Some(pos) = buf.find('\n') {
                let line = buf[..pos].trim_end_matches('\r').to_string();
                buf.drain(..=pos);
                state.feed_line(&line, &tx)?;
            }
        }
        if !buf.trim().is_empty() {
            state.feed_line(buf.trim(), &tx)?;
        }

        Ok(())
    }
}

#[derive(Default)]
struct SseState {
    pending_event: Option<String>,
    current_call_id: String,
    current_tool_name: String,
    current_tool_args: String,
}

impl SseState {
    fn feed_line(&mut self, raw_line: &str, tx: &mpsc::UnboundedSender<StreamEvent>) -> Result<()> {
        let line = raw_line.trim();
        if line.is_empty() {
            self.pending_event = None;
            return Ok(());
        }
        if line.starts_with(':') {
            return Ok(());
        }
        if let Some(ev) = line.strip_prefix("event:") {
            self.pending_event = Some(ev.trim().to_string());
            return Ok(());
        }
        let Some(data) = line.strip_prefix("data:") else {
            return Ok(());
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            return Ok(());
        }
        let Ok(val) = serde_json::from_str::<Value>(data) else {
            return Ok(());
        };

        let event_name = self
            .pending_event
            .as_deref()
            .or_else(|| val["type"].as_str())
            .unwrap_or("");

        if event_name.is_empty() {
            if let Some(err) = classify_error_payload(&val, now_unix(), false) {
                bail!("{err}");
            }
            return Ok(());
        }

        match event_name {
            "response.output_text.delta" => {
                if let Some(text) = val["delta"].as_str() {
                    if !text.is_empty() {
                        let _ = tx.send(StreamEvent::TextDelta(text.to_string()));
                    }
                }
            }
            "response.reasoning_summary_text.delta" => {
                if let Some(text) = val["delta"].as_str() {
                    if !text.is_empty() {
                        let _ = tx.send(StreamEvent::ThinkingDelta(text.to_string()));
                    }
                }
            }
            "response.output_item.added" => {
                let item = &val["item"];
                if item["type"].as_str() == Some("function_call") {
                    self.current_call_id = item["call_id"].as_str().unwrap_or("").to_string();
                    self.current_tool_name = item["name"].as_str().unwrap_or("").to_string();
                    self.current_tool_args.clear();
                }
            }
            "response.function_call_arguments.delta" => {
                if let Some(delta) = val["delta"].as_str() {
                    self.current_tool_args.push_str(delta);
                }
            }
            "response.output_item.done" => {
                let item = &val["item"];
                match item["type"].as_str() {
                    Some("function_call") => {
                        let raw = item["arguments"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .unwrap_or(self.current_tool_args.as_str());
                        let input: Value = if raw.trim().is_empty() {
                            json!({})
                        } else {
                            serde_json::from_str(raw).unwrap_or_else(|_| json!({ "_raw": raw }))
                        };
                        let id = item["call_id"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .unwrap_or_else(|| std::mem::take(&mut self.current_call_id));
                        let name = item["name"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .unwrap_or_else(|| std::mem::take(&mut self.current_tool_name));
                        self.current_call_id.clear();
                        self.current_tool_name.clear();
                        self.current_tool_args.clear();
                        let _ = tx.send(StreamEvent::ToolCall {
                            id,
                            name,
                            input,
                            extra_content: None,
                        });
                    }
                    Some("reasoning") => {
                        if let Some(encrypted) = item["encrypted_content"].as_str() {
                            let summary = item["summary"].as_array().cloned().unwrap_or_default();
                            let _ = tx.send(StreamEvent::ReasoningItem {
                                encrypted_content: encrypted.to_string(),
                                summary,
                            });
                        }
                    }
                    _ => {}
                }
            }
            "response.completed" | "response.done" => {
                if let Some(err) = classify_error_payload(&val, now_unix(), true) {
                    bail!("{err}");
                }
                if let Some(usage) = val["response"]["usage"].as_object() {
                    let input_tokens = usage
                        .get("input_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let output_tokens = usage
                        .get("output_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let cached_tokens = usage
                        .get("input_tokens_details")
                        .and_then(|d| d.get("cached_tokens"))
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let _ = tx.send(StreamEvent::Usage(Usage {
                        input_tokens,
                        output_tokens,
                        cached_tokens,
                    }));
                }
            }
            "response.failed" | "error" => {
                let err = classify_error_payload(&val, now_unix(), false)
                    .unwrap_or_else(|| format!("Codex stream failed: {val}"));
                bail!("{err}");
            }
            _ => {}
        }
        Ok(())
    }
}

/// Rewrite a tool's JSON Schema into Codex strict mode:
/// every object has `additionalProperties: false` and all properties listed in `required`,
/// with optional properties widened to `["<type>", "null"]`.
pub fn strict_schema(mut schema: Value) -> Value {
    close_for_strict(&mut schema);
    schema
}

fn close_for_strict(node: &mut Value) {
    let Some(obj) = node.as_object_mut() else {
        return;
    };

    if let Some(props) = obj.get_mut("properties").and_then(|p| p.as_object_mut()) {
        props.values_mut().for_each(close_for_strict);
    }
    if let Some(items) = obj.get_mut("items") {
        close_for_strict(items);
    }
    if let Some(branches) = obj.get_mut("anyOf").and_then(|b| b.as_array_mut()) {
        branches.iter_mut().for_each(close_for_strict);
    }
    for defs in ["$defs", "definitions"] {
        if let Some(defs) = obj.get_mut(defs).and_then(|d| d.as_object_mut()) {
            defs.values_mut().for_each(close_for_strict);
        }
    }

    let names_object = match obj.get("type") {
        Some(Value::String(t)) => t == "object",
        Some(Value::Array(ts)) => ts.iter().any(|t| t == "object"),
        _ => false,
    };
    if !names_object && !obj.contains_key("properties") {
        return;
    }

    obj.entry("additionalProperties")
        .or_insert(Value::Bool(false));

    let Some(keys) = obj
        .get("properties")
        .and_then(|p| p.as_object())
        .map(|p| p.keys().cloned().collect::<Vec<String>>())
    else {
        return;
    };
    let existing_required: Vec<String> = obj
        .get("required")
        .and_then(|r| r.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    obj.insert(
        "required".into(),
        Value::Array(keys.iter().cloned().map(Value::String).collect()),
    );

    let Some(props) = obj.get_mut("properties").and_then(|p| p.as_object_mut()) else {
        return;
    };
    for key in keys.iter().filter(|k| !existing_required.contains(k)) {
        if let Some(prop) = props.get_mut(key).and_then(|v| v.as_object_mut()) {
            make_nullable(prop);
        }
    }
}

fn make_nullable(prop: &mut serde_json::Map<String, Value>) {
    match prop.get("type").cloned() {
        Some(Value::String(s)) => {
            if s != "null" {
                prop.insert("type".into(), json!([s, "null"]));
            }
        }
        Some(Value::Array(mut ts)) => {
            if !ts.iter().any(|t| t == "null") {
                ts.push(Value::from("null"));
                prop.insert("type".into(), Value::Array(ts));
            }
        }
        Some(_) => return,
        None => {
            if let Some(branches) = prop.get_mut("anyOf").and_then(|b| b.as_array_mut()) {
                if !branches.iter().any(|b| b["type"] == "null") {
                    branches.push(json!({"type": "null"}));
                }
            }
            return;
        }
    }
    if !prop.contains_key("default") {
        prop.insert("default".into(), Value::Null);
    }
}

fn build_input(messages: &[Message]) -> Vec<Value> {
    let mut input = Vec::new();
    for msg in messages {
        match msg.role {
            Role::User => {
                let mut user_content: Vec<Value> = Vec::new();
                for block in &msg.content {
                    match block {
                        ContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            ..
                        } => {
                            if !user_content.is_empty() {
                                input.push(json!({ "role": "user", "content": user_content }));
                                user_content = Vec::new();
                            }
                            input.push(json!({
                                "type": "function_call_output",
                                "call_id": tool_use_id,
                                "output": content,
                            }));
                        }
                        ContentBlock::Text { text } => {
                            user_content.push(json!({ "type": "input_text", "text": text }));
                        }
                        ContentBlock::Image {
                            media_type,
                            base64_data,
                            ..
                        } => {
                            user_content.push(json!({
                                "type": "input_image",
                                "image_url": format!("data:{media_type};base64,{base64_data}"),
                            }));
                        }
                        _ => {}
                    }
                }
                if !user_content.is_empty() {
                    input.push(json!({ "role": "user", "content": user_content }));
                }
            }
            Role::Assistant => {
                let mut out_blocks: Vec<Value> = Vec::new();
                for block in &msg.content {
                    match block {
                        ContentBlock::ReasoningItem {
                            encrypted_content,
                            summary,
                        } => {
                            if !out_blocks.is_empty() {
                                input.push(json!({ "role": "assistant", "content": out_blocks }));
                                out_blocks = Vec::new();
                            }
                            input.push(json!({
                                "type": "reasoning",
                                "summary": summary,
                                "content": Value::Null,
                                "encrypted_content": encrypted_content,
                            }));
                        }
                        ContentBlock::Text { text } => {
                            out_blocks.push(json!({ "type": "output_text", "text": text }));
                        }
                        ContentBlock::ToolUse {
                            id, name, input: args, ..
                        } => {
                            if !out_blocks.is_empty() {
                                input.push(json!({ "role": "assistant", "content": out_blocks }));
                                out_blocks = Vec::new();
                            }
                            input.push(json!({
                                "type": "function_call",
                                "call_id": id,
                                "name": name,
                                "arguments": serde_json::to_string(args).unwrap_or_else(|_| "{}".into()),
                            }));
                        }
                        _ => {}
                    }
                }
                if !out_blocks.is_empty() {
                    input.push(json!({ "role": "assistant", "content": out_blocks }));
                }
            }
        }
    }
    input
}

fn build_body(
    model: &str,
    effort: &str,
    system: &str,
    messages: &[Message],
    tools: &[ToolDefinition],
    session_id: &str,
) -> Value {
    let instructions = if system.trim().is_empty() {
        "You are a helpful coding assistant."
    } else {
        system
    };
    let input = build_input(messages);
    let api_tools: Vec<Value> = tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": strict_schema(t.input_schema.clone()),
                "strict": true,
            })
        })
        .collect();

    let mut body = json!({
        "model": model,
        "stream": true,
        "store": false,
        "instructions": instructions,
        "input": input,
        "include": ["reasoning.encrypted_content"],
        "parallel_tool_calls": true,
        "reasoning": { "effort": effort },
        "text": { "verbosity": "medium" },
    });
    if !api_tools.is_empty() {
        body["tools"] = Value::Array(api_tools);
        body["tool_choice"] = json!("auto");
    }
    if !session_id.is_empty() {
        body["prompt_cache_key"] = json!(session_id);
    }
    body
}

pub fn format_quota_headers(headers: &HeaderMap) -> Option<String> {
    let num = |name: &str| -> Option<f64> {
        headers.get(name)?.to_str().ok()?.trim().parse::<f64>().ok()
    };
    let mut parts = Vec::new();
    for (used_hdr, win_hdr, fallback_label) in [
        (
            "x-codex-primary-used-percent",
            "x-codex-primary-window-minutes",
            "primary",
        ),
        (
            "x-codex-secondary-used-percent",
            "x-codex-secondary-window-minutes",
            "secondary",
        ),
    ] {
        let Some(used) = num(used_hdr) else {
            continue;
        };
        let label = match num(win_hdr).map(|m| m as u64) {
            Some(mins) if mins >= 1440 && mins % 1440 == 0 => format!("{}d", mins / 1440),
            Some(mins) if mins >= 60 && mins % 60 == 0 => format!("{}h", mins / 60),
            Some(mins) => format!("{mins}m"),
            None => fallback_label.to_string(),
        };
        parts.push(format!("{label}:{used:.0}%"));
    }
    if parts.is_empty() {
        None
    } else {
        Some(format!("codex {}", parts.join(" ")))
    }
}

fn nested_error(payload: &Value) -> Option<&Value> {
    [&payload["error"], &payload["response"]["error"]]
        .into_iter()
        .find(|c| c.is_object())
}

fn human_span(secs: i64) -> String {
    let secs = secs.max(0);
    let (d, h, m) = (secs / 86400, (secs % 86400) / 3600, (secs % 3600) / 60);
    if d > 0 {
        format!("{d}d {h}h")
    } else if h > 0 {
        format!("{h}h {m}m")
    } else {
        format!("{m}m")
    }
}

fn classify_error_payload(payload: &Value, now: i64, envelope_only: bool) -> Option<String> {
    let err = if envelope_only {
        nested_error(payload)?
    } else {
        nested_error(payload).unwrap_or(payload)
    };
    let tag = err["type"]
        .as_str()
        .or_else(|| err["code"].as_str())
        .unwrap_or("");
    let msg = err["message"].as_str().unwrap_or("").trim();
    if tag.is_empty() && msg.is_empty() {
        return None;
    }
    let reset = err["resets_at"]
        .as_i64()
        .map(|at| format!(" (resets in {})", human_span(at - now)))
        .or_else(|| {
            err["resets_in_seconds"]
                .as_i64()
                .map(|s| format!(" (resets in {})", human_span(s)))
        })
        .unwrap_or_default();

    let mut out = if tag.is_empty() {
        msg.to_string()
    } else if msg.is_empty() {
        tag.to_string()
    } else {
        format!("{tag}: {msg}")
    };
    out.push_str(&reset);
    Some(out)
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_schema_closes_objects_and_makes_optional_nullable() {
        let s = strict_schema(json!({
            "type": "object",
            "properties": {
                "command": { "type": "string" },
                "timeout_secs": { "type": "integer" }
            },
            "required": ["command"]
        }));
        assert_eq!(s["additionalProperties"], false);
        let req: Vec<&str> = s["required"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(req.contains(&"command"));
        assert!(req.contains(&"timeout_secs"));
        assert_eq!(s["properties"]["command"]["type"], "string");
        assert_eq!(s["properties"]["timeout_secs"]["type"], json!(["integer", "null"]));
    }

    #[test]
    fn parses_responses_sse_reasoning_tool_call_and_usage() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut st = SseState::default();
        let lines = [
            "event: response.reasoning_summary_text.delta",
            r#"data: {"delta":"plan"}"#,
            "",
            "event: response.output_item.done",
            r#"data: {"item":{"type":"reasoning","encrypted_content":"enc_blob","summary":[{"type":"summary_text","text":"plan"}]}}"#,
            "",
            "event: response.output_text.delta",
            r#"data: {"delta":"running"}"#,
            "",
            "event: response.output_item.done",
            r#"data: {"item":{"type":"function_call","call_id":"call_9","name":"Bash","arguments":"{\"command\":\"ls\"}"}}"#,
            "",
            "event: response.completed",
            r#"data: {"response":{"usage":{"input_tokens":100,"output_tokens":20,"input_tokens_details":{"cached_tokens":40}}}}"#,
            "",
        ];
        for l in lines {
            st.feed_line(l, &tx).unwrap();
        }
        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::ThinkingDelta(s) if s == "plan"));
        assert!(matches!(
            rx.try_recv().unwrap(),
            StreamEvent::ReasoningItem { encrypted_content, .. } if encrypted_content == "enc_blob"
        ));
        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::TextDelta(s) if s == "running"));
        assert!(matches!(
            rx.try_recv().unwrap(),
            StreamEvent::ToolCall { id, name, input, .. } if id == "call_9" && name == "Bash" && input["command"] == "ls"
        ));
        assert!(matches!(
            rx.try_recv().unwrap(),
            StreamEvent::Usage(u) if u.input_tokens == 100 && u.cached_tokens == 40
        ));
    }

    #[test]
    fn detects_embedded_quota_error_inside_completed_event() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut st = SseState::default();
        st.feed_line("event: response.completed", &tx).unwrap();
        let res = st.feed_line(
            r#"data: {"response":{"error":{"type":"usage_limit_reached","message":"limit hit","resets_in_seconds":3600}}}"#,
            &tx,
        );
        let msg = res.unwrap_err().to_string();
        assert!(msg.contains("usage_limit_reached"));
        assert!(msg.contains("1h 0m"));
    }

    #[test]
    fn formats_codex_quota_headers() {
        let mut hdrs = HeaderMap::new();
        hdrs.insert("x-codex-primary-used-percent", "18".parse().unwrap());
        hdrs.insert("x-codex-primary-window-minutes", "300".parse().unwrap());
        hdrs.insert("x-codex-secondary-used-percent", "4".parse().unwrap());
        hdrs.insert("x-codex-secondary-window-minutes", "10080".parse().unwrap());
        assert_eq!(format_quota_headers(&hdrs).as_deref(), Some("codex 5h:18% 7d:4%"));
    }
}
