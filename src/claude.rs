//! Claude Code backend: drives a persistent `claude -p` subprocess over its official NDJSON
//! stream-json protocol (one user message per line on stdin, typed events on stdout).
//!
//! Like an ACP agent, Claude Code runs its own tools; zoe confines it with the same three
//! physics laws as `Bash` (Law 2 sandbox + Law 3 proxy at spawn, Law 1 snapshot after every
//! turn in `Agent`). `run_oneshot` serves `zoe delegate`, which is typically already running
//! inside a zoe sandbox and therefore spawns `claude` directly.

use crate::acp::{
    AcpToolCall, compose_prompt, finalize_content_blocks, format_tool_input, push_text_block, push_thinking_block,
    push_tool_block, sanitize_summary, update_tool_block,
};
use crate::session::ContentBlock;
use crate::agent::{AgentEvent, TurnCancelled, is_turn_cancelled, wait_cancelled};
use crate::config::{CLAUDE_COMMAND, ResolvedModel};
use crate::physics::PhysicsRuntime;
use crate::procs::OwnedPgid;
use crate::provider::Usage;
use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::watch;

/// Fixed flags for a non-interactive, streaming, permission-free Claude Code session. zoe's OS
/// sandbox + network guard are the real safety boundary; sessions are not persisted to disk.
pub const BASE_ARGS: [&str; 10] = [
    "-p",
    "--input-format",
    "stream-json",
    "--output-format",
    "stream-json",
    "--verbose",
    "--include-partial-messages",
    "--permission-mode",
    "bypassPermissions",
    "--no-session-persistence",
];
const STDERR_TAIL_BYTES: usize = 2000;
const TOOL_OUTPUT_MAX_CHARS: usize = 2000;
/// Grace period for `claude` to exit on its own after stdin closes (`run_oneshot`).
const EXIT_GRACE: Duration = Duration::from_secs(5);

/// Full `claude` argument list: protocol flags, then model / effort, then extra profile args.
pub fn claude_args(model: &str, effort: Option<&str>, extra: &[String]) -> Vec<String> {
    let mut args: Vec<String> = BASE_ARGS.iter().map(|a| a.to_string()).collect();
    if !model.trim().is_empty() {
        args.extend(["--model".to_string(), model.trim().to_string()]);
    }
    if let Some(e) = effort.map(str::trim).filter(|e| !e.is_empty()) {
        args.extend(["--effort".to_string(), e.to_string()]);
    }
    args.extend(extra.iter().cloned());
    args
}

/// One stdin line carrying a user message.
pub fn user_message_line(text: &str) -> String {
    let msg = json!({ "type": "user", "message": { "role": "user", "content": text } });
    format!("{msg}\n")
}

/// Concise one-line tool summary (`Bash: cargo test`, `Read src/a.rs`, else the tool name).
pub fn tool_summary(name: &str, input: &Value) -> String {
    let field = |k: &str| input[k].as_str().filter(|s| !s.trim().is_empty());
    let s = match name {
        "Bash" => field("command").map(|c| format!("Bash: {c}")),
        "Read" | "Edit" | "Write" | "MultiEdit" | "NotebookEdit" => field("file_path")
            .or_else(|| field("notebook_path"))
            .map(|p| format!("{name} {p}")),
        _ => None,
    };
    sanitize_summary(&s.unwrap_or_else(|| name.to_string()), 120)
}

/// `claude 5h:3% 7d:12%` from a `rate_limit_event.rate_limit_info`, if any window is reported.
pub fn format_rate_limit(info: &Value) -> Option<String> {
    let windows = &info["unifiedWindows"];
    let parts: Vec<String> = [("5h", "five_hour"), ("7d", "seven_day")]
        .into_iter()
        .filter_map(|(label, key)| {
            let u = windows[key]["utilization"].as_f64()?;
            Some(format!("{label}:{:.0}%", (u * 100.0).clamp(0.0, 100.0)))
        })
        .collect();
    (!parts.is_empty()).then(|| format!("claude {}", parts.join(" ")))
}

/// Text of a `tool_result.content` (string or `[{type:"text", text}]`), capped.
fn tool_result_text(content: &Value) -> String {
    let out = match content {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(items) => items
            .iter()
            .filter_map(|c| match c["type"].as_str() {
                Some("text") => c["text"].as_str().map(str::to_string),
                Some(other) => Some(format!("[{other}]")),
                None => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
        v => v.to_string(),
    };
    match out.char_indices().nth(TOOL_OUTPUT_MAX_CHARS) {
        Some((cut, _)) => format!("{}…", &out[..cut]),
        None => out,
    }
}

#[derive(Debug)]
enum StreamBlock {
    Thinking,
    Text,
    ToolUse { id: String, name: String, json: String },
    Other,
}

/// Outcome of one Claude Code turn (one user message up to its `result` event).
#[derive(Debug, Default)]
pub struct ClaudeTurnResult {
    pub thinking: String,
    pub text: String,
    pub tool_calls: Vec<AcpToolCall>,
    pub usage: Option<Usage>,
    /// Prompt size of the latest API request in this turn (from `message_start`).
    pub context_used: Option<u64>,
    /// Model context window (`result.modelUsage.*.contextWindow`).
    pub context_size: Option<u64>,
    pub cost_usd: Option<f64>,
    pub stop_reason: Option<String>,
    /// Final assistant answer (`result.result`), without earlier rounds' narration.
    pub result_text: Option<String>,
    last_was_thought: bool,
    blocks: HashMap<u64, StreamBlock>,
    emitted: HashSet<String>,
    /// Thinking / tool / text blocks in the exact order they streamed, for persistence.
    content: Vec<ContentBlock>,
}

impl ClaudeTurnResult {
    fn with_context_size(size: Option<u64>) -> Self {
        Self {
            context_size: size,
            ..Self::default()
        }
    }

    /// Assistant text plus a one-line-per-call tool summary.
    pub fn transcript(&self) -> String {
        let mut out = self.text.trim().to_string();
        if !self.tool_calls.is_empty() {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str("[Claude Code tool calls]");
            for t in &self.tool_calls {
                out.push_str(&format!("\n- {} ({})", t.title, t.status));
            }
        }
        out
    }

    /// The turn's thinking, tool calls, and text in their exact streamed order.
    pub fn into_content_blocks(self) -> Vec<ContentBlock> {
        finalize_content_blocks(self.content)
    }

    /// Fold one stdout NDJSON message into the turn, forwarding `AgentEvent`s. Returns
    /// `Some(..)` once the turn's `result` arrives (`Err` when it reports `is_error`).
    pub fn apply(&mut self, msg: &Value, events: &UnboundedSender<AgentEvent>) -> Option<Result<()>> {
        match msg["type"].as_str().unwrap_or_default() {
            "stream_event" => self.apply_stream(&msg["event"], events),
            "assistant" => {
                for b in msg["message"]["content"].as_array().into_iter().flatten() {
                    if b["type"] == "tool_use" {
                        let id = b["id"].as_str().unwrap_or_default();
                        let name = b["name"].as_str().unwrap_or("tool");
                        self.start_tool(id, name, b["input"].clone(), events);
                    }
                }
            }
            "user" => {
                for b in msg["message"]["content"].as_array().into_iter().flatten() {
                    if b["type"] == "tool_result" {
                        self.finish_tool(b, events);
                    }
                }
            }
            "rate_limit_event" => {
                if let Some(q) = format_rate_limit(&msg["rate_limit_info"]) {
                    let _ = events.send(AgentEvent::QuotaInfo(q));
                }
            }
            "result" => return Some(self.finish(msg, events)),
            _ => {}
        }
        None
    }

    fn apply_stream(&mut self, ev: &Value, events: &UnboundedSender<AgentEvent>) {
        let index = ev["index"].as_u64().unwrap_or(0);
        match ev["type"].as_str().unwrap_or_default() {
            "message_start" => {
                self.blocks.clear();
                let u = &ev["message"]["usage"];
                let n = |k: &str| u[k].as_u64().unwrap_or(0);
                let used = n("input_tokens") + n("cache_creation_input_tokens") + n("cache_read_input_tokens");
                if used > 0 {
                    self.context_used = Some(used);
                    let _ = events.send(AgentEvent::ContextUsage {
                        used,
                        size: self.context_size,
                    });
                }
            }
            "content_block_start" => {
                let cb = &ev["content_block"];
                let block = match cb["type"].as_str().unwrap_or_default() {
                    "thinking" => StreamBlock::Thinking,
                    "text" => StreamBlock::Text,
                    "tool_use" => StreamBlock::ToolUse {
                        id: cb["id"].as_str().unwrap_or_default().to_string(),
                        name: cb["name"].as_str().unwrap_or("tool").to_string(),
                        json: String::new(),
                    },
                    _ => StreamBlock::Other,
                };
                self.blocks.insert(index, block);
            }
            "content_block_delta" => {
                let d = &ev["delta"];
                match d["type"].as_str().unwrap_or_default() {
                    "thinking_delta" => {
                        if let Some(t) = d["thinking"].as_str().filter(|t| !t.is_empty()) {
                            if !self.thinking.is_empty()
                                && !self.last_was_thought
                                && !self.thinking.ends_with('\n')
                            {
                                self.thinking.push_str("\n\n");
                            }
                            self.thinking.push_str(t);
                            self.last_was_thought = true;
                            push_thinking_block(&mut self.content, t);
                            let _ = events.send(AgentEvent::ThinkingDelta(t.to_string()));
                        }
                    }
                    "text_delta" => {
                        if let Some(t) = d["text"].as_str().filter(|t| !t.is_empty()) {
                            self.last_was_thought = false;
                            self.text.push_str(t);
                            push_text_block(&mut self.content, t);
                            let _ = events.send(AgentEvent::TextDelta(t.to_string()));
                        }
                    }
                    "input_json_delta" => {
                        if let (Some(StreamBlock::ToolUse { json, .. }), Some(p)) =
                            (self.blocks.get_mut(&index), d["partial_json"].as_str())
                        {
                            json.push_str(p);
                        }
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                if let Some(StreamBlock::ToolUse { id, name, json }) = self.blocks.remove(&index) {
                    let input = if json.trim().is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str(&json).unwrap_or(Value::String(json))
                    };
                    self.start_tool(&id, &name, input, events);
                }
            }
            _ => {}
        }
    }

    /// Record and announce a tool call once (it can arrive via `stream_event` and `assistant`).
    fn start_tool(&mut self, id: &str, name: &str, input: Value, events: &UnboundedSender<AgentEvent>) {
        if id.is_empty() || !self.emitted.insert(id.to_string()) {
            return;
        }
        self.last_was_thought = false;
        let summary = tool_summary(name, &input);
        self.tool_calls.push(AcpToolCall {
            id: id.to_string(),
            name: name.to_string(),
            title: summary.clone(),
            status: "pending".into(),
            input: format_tool_input(&input),
            output: String::new(),
        });
        push_tool_block(&mut self.content, &self.tool_calls[self.tool_calls.len() - 1]);
        let _ = events.send(AgentEvent::ToolStart {
            id: id.to_string(),
            name: name.to_string(),
            summary,
            input,
        });
    }

    fn finish_tool(&mut self, block: &Value, events: &UnboundedSender<AgentEvent>) {
        let id = block["tool_use_id"].as_str().unwrap_or_default();
        let Some(call) = self.tool_calls.iter_mut().find(|t| t.id == id) else { return };
        if call.status != "pending" {
            return;
        }
        let is_error = block["is_error"].as_bool().unwrap_or(false);
        call.status = if is_error { "failed" } else { "completed" }.into();
        let out = tool_result_text(&block["content"]);
        call.output = if out.trim().is_empty() { call.status.clone() } else { out };
        update_tool_block(&mut self.content, call);
        let _ = events.send(AgentEvent::ToolDone {
            id: id.to_string(),
            name: call.name.clone(),
            is_error,
            output: call.output.clone(),
            snapshot_step: None,
            diff_summary: None,
        });
    }

    fn finish(&mut self, msg: &Value, events: &UnboundedSender<AgentEvent>) -> Result<()> {
        self.stop_reason = msg["stop_reason"].as_str().map(str::to_string);
        self.cost_usd = msg["total_cost_usd"].as_f64();
        self.result_text = msg["result"].as_str().map(str::to_string);
        if self.text.trim().is_empty() {
            if let Some(r) = self.result_text.as_deref().filter(|s| !s.trim().is_empty()) {
                self.text = r.to_string();
                push_text_block(&mut self.content, r);
            }
        }
        if let Some(size) = msg["modelUsage"]
            .as_object()
            .and_then(|m| m.values().find_map(|v| v["contextWindow"].as_u64()))
        {
            self.context_size = Some(size);
        }
        if msg["is_error"].as_bool().unwrap_or(false) {
            let detail = msg["result"]
                .as_str()
                .map(str::to_string)
                .or_else(|| {
                    let errs: Vec<&str> = msg["errors"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
                    (!errs.is_empty()).then(|| errs.join("; "))
                })
                .or_else(|| msg["subtype"].as_str().map(str::to_string))
                .unwrap_or_default();
            bail!("Claude Code error: {}", detail.trim());
        }
        if let Some(u) = msg.get("usage").filter(|u| u.is_object()) {
            let n = |k: &str| u[k].as_u64().unwrap_or(0);
            let cached = n("cache_read_input_tokens");
            // Like the Anthropic provider: report the full prompt (fresh + cache reads/writes).
            let usage = Usage {
                input_tokens: n("input_tokens") + cached + n("cache_creation_input_tokens"),
                output_tokens: n("output_tokens"),
                cached_tokens: cached,
            };
            let _ = events.send(AgentEvent::Usage(usage.clone()));
            self.usage = Some(usage);
        }
        // `result.usage` sums every API round of the turn; re-assert the latest prompt size.
        if let Some(used) = self.context_used {
            let _ = events.send(AgentEvent::ContextUsage {
                used,
                size: self.context_size,
            });
        }
        Ok(())
    }
}

struct Conn {
    /// Declared before `child` so the group is signalled before its leader can be reaped.
    /// `None` for one-shot runs, which stay in the caller's group and die with it.
    _group: Option<OwnedPgid>,
    child: Child,
    stdin: ChildStdin,
    stdout: Lines<BufReader<ChildStdout>>,
    stderr_tail: Arc<Mutex<String>>,
}

impl Conn {
    fn spawn(mut cmd: Command, program: &str) -> Result<Self> {
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawn Claude Code `{program}`"))?;
        let stdin = child.stdin.take().context("Claude Code stdin")?;
        let stdout = BufReader::new(child.stdout.take().context("Claude Code stdout")?).lines();
        let stderr_tail = Arc::new(Mutex::new(String::new()));
        if let Some(mut err) = child.stderr.take() {
            let tail = Arc::clone(&stderr_tail);
            // Drain stderr so a chatty process never blocks; keep the tail for error reports.
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                while let Ok(n @ 1..) = err.read(&mut buf).await {
                    let mut t = tail.lock().unwrap_or_else(|e| e.into_inner());
                    t.push_str(&String::from_utf8_lossy(&buf[..n]));
                    if t.len() > STDERR_TAIL_BYTES * 2 {
                        let mut cut = t.len() - STDERR_TAIL_BYTES;
                        while !t.is_char_boundary(cut) {
                            cut += 1;
                        }
                        t.replace_range(..cut, "");
                    }
                }
            });
        }
        Ok(Self { _group: None, child, stdin, stdout, stderr_tail })
    }

    /// [`Conn::spawn`] in its own process group, owned (and leased) by the returned value.
    fn spawn_in_group(mut cmd: Command, program: &str) -> Result<Self> {
        #[cfg(unix)]
        {
            cmd.process_group(0);
        }
        let mut conn = Self::spawn(cmd, program)?;
        conn._group = conn.child.id().map(OwnedPgid::register);
        Ok(conn)
    }

    fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn stderr_tail(&self) -> String {
        self.stderr_tail
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .trim()
            .to_string()
    }
}

/// Send one user message and pump stdout until its `result` event, or `Err(TurnCancelled)`
/// as soon as `cancel` turns `true` (the stream is then out of sync; the caller must respawn).
async fn run_turn(
    stdin: &mut ChildStdin,
    stdout: &mut Lines<BufReader<ChildStdout>>,
    prompt: &str,
    context_size: Option<u64>,
    events: &UnboundedSender<AgentEvent>,
    cancel: &mut watch::Receiver<bool>,
) -> Result<ClaudeTurnResult> {
    stdin.write_all(user_message_line(prompt).as_bytes()).await?;
    stdin.flush().await?;
    let mut turn = ClaudeTurnResult::with_context_size(context_size);
    loop {
        let next = tokio::select! {
            line = stdout.next_line() => line,
            _ = wait_cancelled(cancel) => return Err(TurnCancelled::with_partial(turn.text).into()),
        };
        let line = match next {
            Ok(Some(l)) => l,
            res => {
                let why = res.err().map(|e| e.to_string()).unwrap_or_else(|| "EOF".into());
                bail!("Claude Code exited ({why})");
            }
        };
        let Ok(msg) = serde_json::from_str::<Value>(line.trim()) else { continue };
        if let Some(done) = turn.apply(&msg, events) {
            return done.map(|()| turn);
        }
    }
}

/// Attach the subprocess stderr tail to `err` when there is one.
fn with_stderr(err: anyhow::Error, tail: &str) -> anyhow::Error {
    if tail.is_empty() {
        err
    } else {
        anyhow!("{err:#} (claude stderr: {tail})")
    }
}

/// Run a single prompt on a fresh `claude` process in `workdir` (no zoe sandbox is applied:
/// `zoe delegate` usually runs inside one already), then close stdin and reap the child.
pub async fn run_oneshot(
    workdir: &Path,
    resolved: &ResolvedModel,
    prompt: &str,
    events: &UnboundedSender<AgentEvent>,
) -> Result<ClaudeTurnResult> {
    let program = resolved.command.as_deref().unwrap_or(CLAUDE_COMMAND);
    let mut cmd = Command::new(program);
    cmd.args(claude_args(&resolved.model, resolved.reasoning_effort.as_deref(), &resolved.args))
        .current_dir(workdir);
    let Conn { mut child, mut stdin, mut stdout, stderr_tail, .. } = Conn::spawn(cmd, program)?;
    let mut never = watch::channel(false).1;
    let res = run_turn(&mut stdin, &mut stdout, prompt, None, events, &mut never).await;
    drop(stdin);
    if tokio::time::timeout(EXIT_GRACE, child.wait()).await.is_err() {
        let _ = child.kill().await;
    }
    let tail = stderr_tail.lock().unwrap_or_else(|e| e.into_inner()).trim().to_string();
    res.map_err(|e| with_stderr(e, &tail))
}

/// One persistent Claude Code subprocess; its lifetime is the conversation ("session").
pub struct ClaudeClient {
    command: String,
    args: Vec<String>,
    model: String,
    reasoning_effort: Option<String>,
    /// Harness instructions (AGENTS.md layers) prepended to the first prompt of every session.
    instructions: Option<String>,
    /// Context carried into the next brand-new session (`/clear` handoff, resumed context).
    pending_context: Option<String>,
    conn: Option<Conn>,
    /// A turn was started but never reached its `result` (e.g. the caller was cancelled):
    /// the stream is out of sync, so the next prompt respawns.
    in_flight: bool,
    /// Context window learned from the last `result.modelUsage`.
    context_size: Option<u64>,
    /// Stderr tail of the last subprocess that exited, for error reports.
    last_stderr: String,
}

impl ClaudeClient {
    pub fn new(command: &str, args: Vec<String>, model: &str, reasoning_effort: Option<String>) -> Self {
        Self {
            command: command.to_string(),
            args,
            model: model.to_string(),
            reasoning_effort,
            instructions: None,
            pending_context: None,
            conn: None,
            in_flight: false,
            context_size: None,
            last_stderr: String::new(),
        }
    }

    pub fn from_resolved(r: &ResolvedModel) -> Self {
        let command = r.command.as_deref().unwrap_or(CLAUDE_COMMAND);
        Self::new(command, r.args.clone(), &r.model, r.reasoning_effort.clone())
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn reasoning_effort(&self) -> Option<&str> {
        self.reasoning_effort.as_deref()
    }

    /// Whether `other` launches the same `claude` binary with the same extra args.
    pub fn same_agent(&self, other: &ResolvedModel) -> bool {
        other.command.as_deref().unwrap_or(CLAUDE_COMMAND) == self.command && other.args == self.args
    }

    pub fn set_instructions(&mut self, instructions: Option<String>) {
        self.instructions = instructions;
    }

    /// Queue context for the next brand-new session without touching a live one.
    pub fn set_pending_context(&mut self, context: Option<String>) {
        self.pending_context = context.filter(|c| !c.trim().is_empty());
    }

    pub fn has_pending_context(&self) -> bool {
        self.pending_context.is_some()
    }

    /// `true` while the subprocess (and so its conversation) is running; reaps a dead child.
    pub fn is_session_live(&mut self) -> bool {
        if let Some(c) = self.conn.as_mut() {
            if !c.alive() {
                self.drop_conn();
            }
        }
        self.conn.is_some()
    }

    /// End the conversation; the next prompt spawns a fresh process starting from `context`.
    pub fn reset_session(&mut self, context: Option<String>) {
        self.shutdown();
        self.set_pending_context(context);
    }

    /// Kill an idle subprocess group to free its RAM and in-memory credentials; the next
    /// prompt spawns a fresh process seeded with `context`. `false` (no-op) when not running.
    pub fn hibernate(&mut self, context: Option<String>) -> bool {
        if !self.is_session_live() {
            return false;
        }
        self.reset_session(context);
        true
    }

    /// Change model / effort. Both are process flags, so a change ends the live conversation;
    /// the caller reseeds the fresh one from zoe's context.
    pub fn reconfigure(&mut self, model: &str, effort: Option<String>) {
        if model != self.model || effort != self.reasoning_effort {
            self.shutdown();
        }
        self.model = model.to_string();
        self.reasoning_effort = effort;
    }

    /// Kill the subprocess (if any) with its process group.
    pub fn shutdown(&mut self) {
        if let Some(mut c) = self.conn.take() {
            let _ = c.child.start_kill();
        }
        self.in_flight = false;
    }

    /// Run one prompt turn on the (sandboxed) subprocess, streaming events into `events`.
    pub async fn prompt(
        &mut self,
        physics: &PhysicsRuntime,
        text: &str,
        events: &UnboundedSender<AgentEvent>,
    ) -> Result<ClaudeTurnResult> {
        self.prompt_cancellable(physics, text, events, watch::channel(false).1)
            .await
    }

    /// [`ClaudeClient::prompt`] that kills the `claude` process and returns
    /// `Err(TurnCancelled)` once `cancel` turns `true`; the next prompt respawns a fresh one.
    pub async fn prompt_cancellable(
        &mut self,
        physics: &PhysicsRuntime,
        text: &str,
        events: &UnboundedSender<AgentEvent>,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<ClaudeTurnResult> {
        if *cancel.borrow() {
            return Err(TurnCancelled::new().into());
        }
        if self.in_flight {
            self.shutdown();
        }
        let fresh = !self.is_session_live();
        if fresh {
            let args = claude_args(&self.model, self.reasoning_effort.as_deref(), &self.args);
            let cmd = physics.build_sandboxed_command(&self.command, &args);
            self.conn = Some(Conn::spawn_in_group(cmd, &self.command)?);
        }
        let body = if fresh {
            compose_prompt(self.instructions.as_deref(), self.pending_context.as_deref(), text)
        } else {
            text.to_string()
        };
        let context_size = self.context_size;
        let Some(conn) = self.conn.as_mut() else { bail!("Claude Code is not running") };
        self.in_flight = true;
        let res =
            run_turn(&mut conn.stdin, &mut conn.stdout, &body, context_size, events, &mut cancel)
                .await;
        self.in_flight = false;
        if res.as_ref().is_err_and(is_turn_cancelled) {
            // The conversation is mid-turn with no way to interrupt it over stream-json: kill
            // it. The caller reseeds the fresh process from its own context.
            self.drop_conn();
            self.pending_context = None;
            return res;
        }
        let alive = conn.alive();
        // The context was delivered unless the process died before reading it.
        if res.is_ok() || alive {
            self.pending_context = None;
        }
        match res {
            Ok(turn) => {
                self.context_size = turn.context_size.or(self.context_size);
                Ok(turn)
            }
            Err(e) if alive => Err(e),
            Err(e) => {
                self.drop_conn();
                Err(with_stderr(e, &self.last_stderr))
            }
        }
    }

    /// The process exited: forget it (keeping its stderr tail readable).
    fn drop_conn(&mut self) {
        if let Some(mut c) = self.conn.take() {
            let _ = c.child.start_kill();
            self.last_stderr = c.stderr_tail();
        }
        self.in_flight = false;
    }
}

impl Drop for ClaudeClient {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use tokio::sync::mpsc;

    fn drain(rx: &mut mpsc::UnboundedReceiver<AgentEvent>) -> Vec<AgentEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            out.push(ev);
        }
        out
    }

    fn se(event: Value) -> Value {
        json!({ "type": "stream_event", "event": event })
    }

    fn feed(turn: &mut ClaudeTurnResult, msgs: &[Value], tx: &UnboundedSender<AgentEvent>) -> Option<Result<()>> {
        msgs.iter().find_map(|m| turn.apply(m, tx))
    }

    #[test]
    fn args_include_protocol_flags_model_effort_and_extras() {
        let a = claude_args("opus", Some("high"), &["--add-dir".into(), "/x".into()]);
        assert_eq!(&a[..10], BASE_ARGS.map(String::from).as_slice());
        assert_eq!(&a[10..], ["--model", "opus", "--effort", "high", "--add-dir", "/x"]);
        assert_eq!(claude_args("", None, &[]).len(), 10);
        let line = user_message_line("hi \"x\"\nnext");
        assert!(line.ends_with('\n') && line.matches('\n').count() == 1);
        let v: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v, json!({"type": "user", "message": {"role": "user", "content": "hi \"x\"\nnext"}}));
    }

    #[test]
    fn content_blocks_keep_chronological_order_and_result_fallback() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut turn = ClaudeTurnResult::default();
        let msgs = [
            se(json!({"type": "message_start", "message": {"usage": {}}})),
            se(json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "think"}})),
            se(json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Checking. "}})),
            se(json!({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "t1", "name": "Bash"}})),
            se(json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"command\":\"ls\"}"}})),
            se(json!({"type": "content_block_stop", "index": 2})),
            json!({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}]}}),
            json!({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "a.rs", "is_error": true}]}}),
            se(json!({"type": "message_start", "message": {"usage": {}}})),
            se(json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "All good."}})),
            json!({"type": "result", "subtype": "success", "result": "All good."}),
        ];
        assert!(feed(&mut turn, &msgs, &tx).unwrap().is_ok());
        assert_eq!(turn.text, "Checking. All good.");
        assert_eq!(
            turn.into_content_blocks(),
            vec![
                ContentBlock::Thinking { text: "think".into(), signature: None, text_blob: None, text_chars: None },
                ContentBlock::Text { text: "Checking.".into() },
                ContentBlock::AcpTool {
                    id: "t1".into(),
                    name: "Bash".into(),
                    summary: "Bash: ls".into(),
                    input: format_tool_input(&json!({"command": "ls"})),
                    output: "a.rs".into(),
                    is_error: true,
                    input_blob: None,
                    output_blob: None,
                },
                ContentBlock::Text { text: "All good.".into() },
            ]
        );

        // No streamed text: the `result` text becomes the trailing Text block.
        let mut turn = ClaudeTurnResult::default();
        let msgs = [
            se(json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}})),
            json!({"type": "result", "subtype": "success", "result": "final"}),
        ];
        assert!(feed(&mut turn, &msgs, &tx).unwrap().is_ok());
        assert_eq!(
            turn.into_content_blocks(),
            vec![
                ContentBlock::Thinking { text: "hmm".into(), signature: None, text_blob: None, text_chars: None },
                ContentBlock::Text { text: "final".into() },
            ]
        );
    }

    #[test]
    fn tool_summaries_are_concise() {
        assert_eq!(tool_summary("Bash", &json!({"command": "cargo\n test"})), "Bash: cargo test");
        assert_eq!(tool_summary("Read", &json!({"file_path": "src/a.rs"})), "Read src/a.rs");
        assert_eq!(tool_summary("Edit", &json!({"file_path": "b.rs"})), "Edit b.rs");
        assert_eq!(tool_summary("Write", &json!({"file_path": "c.md"})), "Write c.md");
        assert_eq!(tool_summary("Grep", &json!({"pattern": "x"})), "Grep");
        assert_eq!(tool_summary("Bash", &json!({})), "Bash");
    }

    #[test]
    fn parses_thinking_text_and_context_usage() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut turn = ClaudeTurnResult::with_context_size(Some(200_000));
        let msgs = [
            json!({"type": "system", "subtype": "init"}),
            se(json!({"type": "message_start", "message": {"usage": {
                "input_tokens": 2, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 900}}})),
            se(json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}})),
            se(json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}})),
            se(json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "s"}})),
            se(json!({"type": "content_block_stop", "index": 0})),
            se(json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}})),
            se(json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hello "}})),
            // The final `assistant` message must not duplicate already-streamed text.
            json!({"type": "assistant", "message": {"content": [{"type": "text", "text": "Hello "}]}}),
            se(json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "world"}})),
            se(json!({"type": "content_block_stop", "index": 1})),
        ];
        assert!(feed(&mut turn, &msgs, &tx).is_none());
        assert_eq!(turn.thinking, "hmm");
        assert_eq!(turn.text, "Hello world");
        assert_eq!(turn.context_used, Some(1002));
        let ev = drain(&mut rx);
        assert!(matches!(ev[0], AgentEvent::ContextUsage { used: 1002, size: Some(200_000) }));
        assert!(matches!(&ev[1], AgentEvent::ThinkingDelta(t) if t == "hmm"));
        assert!(matches!(&ev[2], AgentEvent::TextDelta(t) if t == "Hello "));
        assert!(matches!(&ev[3], AgentEvent::TextDelta(t) if t == "world"));
        assert_eq!(ev.len(), 4);

        // A later thought after text is separated by a blank line.
        let more = [se(json!({"type": "content_block_delta", "index": 2, "delta": {"type": "thinking_delta", "thinking": "again"}}))];
        feed(&mut turn, &more, &tx);
        assert_eq!(turn.thinking, "hmm\n\nagain");
    }

    #[test]
    fn tool_use_streams_once_and_pairs_with_tool_result() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut turn = ClaudeTurnResult::default();
        let msgs = [
            se(json!({"type": "content_block_start", "index": 0, "content_block": {
                "type": "tool_use", "id": "tu1", "name": "Bash", "input": {}}})),
            se(json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"comm"}})),
            se(json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "and\": \"ls\"}"}})),
            // `assistant` arrives before `content_block_stop` in real streams.
            json!({"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"command": "ls"}},
                {"type": "tool_use", "id": "tu2", "name": "Read", "input": {"file_path": "a.rs"}}]}}),
            se(json!({"type": "content_block_stop", "index": 0})),
            json!({"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": "tu1", "content": "a.txt\nb.txt"},
                {"type": "tool_result", "tool_use_id": "tu2", "is_error": true,
                 "content": [{"type": "text", "text": "no such"}, {"type": "text", "text": "file"}]},
                {"type": "tool_result", "tool_use_id": "unknown", "content": "x"}]}}),
            json!({"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": "tu1", "content": "dup"}]}}),
        ];
        assert!(feed(&mut turn, &msgs, &tx).is_none());
        assert_eq!(turn.tool_calls.len(), 2);
        let t1 = &turn.tool_calls[0];
        assert_eq!((t1.id.as_str(), t1.title.as_str(), t1.status.as_str()), ("tu1", "Bash: ls", "completed"));
        assert_eq!(t1.input, "{\n  \"command\": \"ls\"\n}");
        assert_eq!(t1.output, "a.txt\nb.txt");
        let t2 = &turn.tool_calls[1];
        assert_eq!((t2.title.as_str(), t2.status.as_str(), t2.output.as_str()), ("Read a.rs", "failed", "no such\nfile"));
        assert_eq!(turn.transcript(), "[Claude Code tool calls]\n- Bash: ls (completed)\n- Read a.rs (failed)");

        let ev = drain(&mut rx);
        assert!(matches!(&ev[0], AgentEvent::ToolStart { id, name, summary, input }
            if id == "tu1" && name == "Bash" && summary == "Bash: ls" && input["command"] == "ls"));
        assert!(matches!(&ev[1], AgentEvent::ToolStart { id, .. } if id == "tu2"));
        assert!(matches!(&ev[2], AgentEvent::ToolDone { id, is_error: false, output, .. } if id == "tu1" && output == "a.txt\nb.txt"));
        assert!(matches!(&ev[3], AgentEvent::ToolDone { id, name, is_error: true, .. } if id == "tu2" && name == "Read"));
        assert_eq!(ev.len(), 4);
    }

    #[test]
    fn tool_output_is_capped() {
        let long = tool_result_text(&json!("é".repeat(TOOL_OUTPUT_MAX_CHARS + 5)));
        assert_eq!(long.chars().count(), TOOL_OUTPUT_MAX_CHARS + 1);
        assert!(long.ends_with('…'));
        assert_eq!(tool_result_text(&json!([{"type": "image"}, {"type": "text", "text": "t"}])), "[image]\nt");
    }

    #[test]
    fn rate_limit_event_becomes_quota_info() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut turn = ClaudeTurnResult::default();
        let ev = json!({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "unifiedWindows": {
            "five_hour": {"utilization": 0.031}, "seven_day": {"utilization": 0.12}}}});
        assert!(turn.apply(&ev, &tx).is_none());
        assert!(matches!(&drain(&mut rx)[..], [AgentEvent::QuotaInfo(q)] if q == "claude 5h:3% 7d:12%"));
        assert_eq!(format_rate_limit(&json!({"unifiedWindows": {"seven_day": {"utilization": 1.0}}})).as_deref(), Some("claude 7d:100%"));
        assert_eq!(format_rate_limit(&json!({"status": "allowed"})), None);
    }

    #[test]
    fn result_reports_usage_cost_and_context_window() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut turn = ClaudeTurnResult::default();
        let msgs = [
            se(json!({"type": "message_start", "message": {"usage": {"input_tokens": 5, "cache_read_input_tokens": 995}}})),
            json!({"type": "result", "subtype": "success", "is_error": false, "stop_reason": "end_turn",
                   "total_cost_usd": 0.12, "result": "ok",
                   "usage": {"input_tokens": 10, "cache_creation_input_tokens": 90, "cache_read_input_tokens": 900, "output_tokens": 42},
                   "modelUsage": {"claude-opus-5-5": {"contextWindow": 1000000}}}),
        ];
        assert!(matches!(feed(&mut turn, &msgs, &tx), Some(Ok(()))));
        let u = turn.usage.as_ref().unwrap();
        assert_eq!((u.input_tokens, u.output_tokens, u.cached_tokens), (1000, 42, 900));
        assert_eq!((turn.context_used, turn.context_size), (Some(1000), Some(1_000_000)));
        assert_eq!(turn.cost_usd, Some(0.12));
        assert_eq!(turn.result_text.as_deref(), Some("ok"));
        assert_eq!(turn.stop_reason.as_deref(), Some("end_turn"));
        let ev = drain(&mut rx);
        assert!(matches!(ev[0], AgentEvent::ContextUsage { used: 1000, size: None }));
        assert!(matches!(&ev[1], AgentEvent::Usage(u) if u.output_tokens == 42));
        assert!(matches!(ev[2], AgentEvent::ContextUsage { used: 1000, size: Some(1_000_000) }));
        assert_eq!(ev.len(), 3);
    }

    #[test]
    fn error_result_returns_err_with_detail() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut turn = ClaudeTurnResult::default();
        let err = turn
            .apply(&json!({"type": "result", "subtype": "success", "is_error": true,
                           "result": "API Error: 529 overloaded"}), &tx)
            .unwrap()
            .unwrap_err();
        assert_eq!(err.to_string(), "Claude Code error: API Error: 529 overloaded");
        assert!(drain(&mut rx).is_empty());
        let err = turn
            .apply(&json!({"type": "result", "subtype": "error_during_execution", "is_error": true}), &tx)
            .unwrap()
            .unwrap_err();
        assert!(err.to_string().contains("error_during_execution"));
    }

    /// Scripted stand-in for `claude` speaking the stream-json protocol; logs stdin lines and
    /// argv to the file given as `argv[1]`.
    const MOCK_CLAUDE_PY: &str = r#"
import json, sys
log = open(sys.argv[1], "a")
log.write(json.dumps({"argv": sys.argv[2:]}) + "\n"); log.flush()
def send(o):
    sys.stdout.write(json.dumps(o) + "\n"); sys.stdout.flush()
for line in sys.stdin:
    log.write(line); log.flush()
    text = json.loads(line)["message"]["content"]
    send({"type": "system", "subtype": "init"})
    if "HANG" in text:
        import time; time.sleep(60)
    send({"type": "stream_event", "event": {"type": "message_start", "message": {"usage": {"input_tokens": 7}}}})
    send({"type": "stream_event", "event": {"type": "content_block_delta", "index": 9, "delta": {"type": "thinking_delta", "thinking": "hmm"}}})
    open("claude_out.txt", "w").write(text)
    send({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "tu1", "name": "Write", "input": {"file_path": "claude_out.txt"}}]}})
    send({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "written"}]}})
    send({"type": "stream_event", "event": {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}}})
    send({"type": "stream_event", "event": {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "echo:" + text[-5:]}}})
    send({"type": "result", "is_error": False, "result": "final", "usage": {"input_tokens": 7, "output_tokens": 1},
          "modelUsage": {"m": {"contextWindow": 1000}}})
"#;

    /// `(executable, log)`: a `claude` stand-in that runs the mock with `<claude flags...>`.
    pub(crate) fn mock_claude(dir: &Path) -> (std::path::PathBuf, std::path::PathBuf) {
        use std::os::unix::fs::PermissionsExt;
        let script = dir.join("mock_claude.py");
        std::fs::write(&script, MOCK_CLAUDE_PY).unwrap();
        let log = dir.join("claude.log");
        let wrapper = dir.join("claude");
        std::fs::write(
            &wrapper,
            format!("#!/bin/sh\nexec python3 -I '{}' '{}' \"$@\"\n", script.display(), log.display()),
        )
        .unwrap();
        std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755)).unwrap();
        (wrapper, log)
    }

    #[tokio::test]
    async fn oneshot_and_persistent_client_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let (wrapper, log) = mock_claude(dir.path());
        let mut oneshot = crate::config::resolve_model(
            &crate::config::FileConfig::default(),
            &crate::config::ModelOverrides {
                provider: Some(crate::config::ProviderKind::ClaudeCode),
                ..Default::default()
            },
        )
        .unwrap();
        oneshot.command = Some(wrapper.to_string_lossy().into_owned());
        let (tx, _rx) = mpsc::unbounded_channel();
        let turn = run_oneshot(dir.path(), &oneshot, "say hello", &tx).await.unwrap();
        assert_eq!(turn.text, "echo:hello");
        assert_eq!(turn.result_text.as_deref(), Some("final"));
        assert_eq!(turn.thinking, "hmm");
        assert_eq!(turn.tool_calls[0].output, "written");
        assert_eq!(turn.context_size, Some(1000));
        let logged = std::fs::read_to_string(&log).unwrap();
        let first: Value = serde_json::from_str(logged.lines().next().unwrap()).unwrap();
        let argv: Vec<String> = serde_json::from_value(first["argv"].clone()).unwrap();
        assert_eq!(argv, claude_args("opus", Some("medium"), &[]));

        // Persistent client under zoe physics: instructions + context prepended once, reused
        // process for the second turn, respawn after reset.
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, dir.path().join("store"), false).await.unwrap();
        std::fs::write(&log, "").unwrap();
        let mut c = ClaudeClient::new(&oneshot.command.clone().unwrap(), vec![], "opus", None);
        c.set_instructions(Some("RULES".into()));
        c.set_pending_context(Some("CTX".into()));
        let t = c.prompt(&physics, "first", &tx).await.unwrap();
        assert_eq!(t.text, "echo:first");
        assert!(c.is_session_live());
        assert!(!c.has_pending_context());
        c.prompt(&physics, "second", &tx).await.unwrap();
        c.reset_session(Some("BRIEF".into()));
        assert!(!c.is_session_live());
        c.prompt(&physics, "third", &tx).await.unwrap();
        let contents: Vec<String> = std::fs::read_to_string(&log)
            .unwrap()
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter_map(|v| v["message"]["content"].as_str().map(str::to_string))
            .collect();
        assert_eq!(contents, ["RULES\n\n---\n\nCTX\n\n---\n\nfirst", "second", "RULES\n\n---\n\nBRIEF\n\n---\n\nthird"]);
        // Cancelling a stuck turn kills the process; the next prompt respawns a fresh one.
        let (ctx, crx) = tokio::sync::watch::channel(false);
        let canceller = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            let _ = ctx.send(true);
            ctx
        });
        let start = std::time::Instant::now();
        let err = c.prompt_cancellable(&physics, "HANG", &tx, crx).await.unwrap_err();
        assert!(crate::agent::is_turn_cancelled(&err), "{err:#}");
        assert!(start.elapsed() < Duration::from_secs(5));
        assert!(!c.is_session_live());
        drop(canceller.await);
        let t = c.prompt(&physics, "fourth", &tx).await.unwrap();
        assert_eq!(t.text, "echo:ourth");
        c.reconfigure("sonnet", None);
        assert!(!c.is_session_live());
        assert!(c.same_agent(&oneshot));
        c.shutdown();
    }

    #[tokio::test]
    async fn hibernate_kills_a_live_process_and_reseeds_the_next_prompt() {
        let dir = tempfile::tempdir().unwrap();
        let (wrapper, log) = mock_claude(dir.path());
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, dir.path().join("store"), false).await.unwrap();
        let mut c = ClaudeClient::new(&wrapper.to_string_lossy(), vec![], "opus", None);
        assert!(!c.hibernate(Some("CTX".into())), "nothing running yet");
        assert!(!c.has_pending_context());

        let (tx, _rx) = mpsc::unbounded_channel();
        c.prompt(&physics, "first", &tx).await.unwrap();
        assert!(c.is_session_live());
        assert!(c.hibernate(Some("HISTORY".into())));
        assert!(!c.is_session_live());
        assert!(c.has_pending_context());
        assert!(!c.hibernate(Some("other".into())), "already hibernated");
        assert_eq!(c.pending_context.as_deref(), Some("HISTORY"));

        c.prompt(&physics, "second", &tx).await.unwrap();
        assert!(!c.has_pending_context());
        let logged = std::fs::read_to_string(&log).unwrap();
        let spawns = logged.lines().filter(|l| l.contains("\"argv\"")).count();
        assert_eq!(spawns, 2, "a fresh process served the next prompt");
        let contents: Vec<String> = logged
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter_map(|v| v["message"]["content"].as_str().map(str::to_string))
            .collect();
        assert_eq!(contents, ["first", "HISTORY\n\n---\n\nsecond"]);
        c.shutdown();
    }
}
