//! Minimal Agent Client Protocol (ACP v1) client: newline-delimited JSON-RPC 2.0 over the
//! stdio of a sandboxed agent subprocess (e.g. Google Antigravity `agy acp`).
//!
//! The agent runs its own tools; zoe confines it with the same three physics laws as `Bash`
//! (Law 2 sandbox + Law 3 proxy at spawn, Law 1 snapshot after every turn in `Agent`).

use crate::agent::{AgentEvent, TurnCancelled, is_turn_cancelled, wait_cancelled};
use crate::config::ResolvedModel;
use crate::physics::PhysicsRuntime;
use crate::procs::OwnedPgid;
use crate::provider::Usage;
use crate::session::ContentBlock;
use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::watch;

pub const PROTOCOL_VERSION: u64 = 1;
/// Upper bound for non-prompt requests (`initialize`, `session/new`, `session/resume`, config changes).
const SETUP_TIMEOUT: Duration = Duration::from_secs(120);
/// How long a cancelled `session/prompt` may take to wind down after `session/cancel` before
/// the (presumably stuck) agent subprocess is killed.
const CANCEL_GRACE: Duration = Duration::from_secs(3);
const STDERR_TAIL_BYTES: usize = 2000;
const TOOL_OUTPUT_MAX_CHARS: usize = 2000;

/// Outcome of one `session/prompt` turn.
#[derive(Debug, Default)]
pub struct AcpTurnResult {
    pub thinking: String,
    pub text: String,
    pub tool_calls: Vec<AcpToolCall>,
    pub usage: Option<Usage>,
    /// Context window fill reported by `usage_update` (`used` / `size`).
    pub context_used: Option<u64>,
    pub context_size: Option<u64>,
    pub stop_reason: Option<String>,
    last_was_thought: bool,
    /// Thinking / tool / text blocks in the exact order they streamed, for persistence.
    content: Vec<ContentBlock>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AcpToolCall {
    pub id: String,
    pub name: String,
    pub title: String,
    pub status: String,
    pub input: String,
    pub output: String,
}

/// Collapse whitespace/newlines into single spaces and truncate at `max_chars` with `…`.
pub fn sanitize_summary(s: &str, max_chars: usize) -> String {
    let mut collapsed = String::new();
    for word in s.split_whitespace() {
        if !collapsed.is_empty() {
            collapsed.push(' ');
        }
        collapsed.push_str(word);
    }
    match collapsed.char_indices().nth(max_chars) {
        Some((cut, _)) => format!("{}…", &collapsed[..cut]),
        None => collapsed,
    }
}

/// Append a thinking chunk, extending the trailing `Thinking` block when there is one.
pub(crate) fn push_thinking_block(content: &mut Vec<ContentBlock>, t: &str) {
    match content.last_mut() {
        Some(ContentBlock::Thinking { text, .. }) => text.push_str(t),
        _ => content.push(ContentBlock::Thinking {
            text: t.to_string(),
            signature: None,
            text_blob: None,
            text_chars: None,
        }),
    }
}

/// Append a text chunk, extending the trailing `Text` block when there is one.
pub(crate) fn push_text_block(content: &mut Vec<ContentBlock>, t: &str) {
    match content.last_mut() {
        Some(ContentBlock::Text { text }) => text.push_str(t),
        _ => content.push(ContentBlock::Text { text: t.to_string() }),
    }
}

/// Record a new external tool call at its chronological position.
pub(crate) fn push_tool_block(content: &mut Vec<ContentBlock>, call: &AcpToolCall) {
    content.push(ContentBlock::AcpTool {
        id: call.id.clone(),
        name: call.name.clone(),
        summary: sanitize_summary(&call.title, 120),
        input: call.input.clone(),
        output: String::new(),
        is_error: false,
        input_blob: None,
        output_blob: None,
    });
}

/// Refresh the recorded `AcpTool` block for `call` in place (title, output, failure).
pub(crate) fn update_tool_block(content: &mut [ContentBlock], call: &AcpToolCall) {
    for b in content.iter_mut() {
        if let ContentBlock::AcpTool {
            id,
            summary,
            output,
            is_error,
            ..
        } = b
        {
            if *id == call.id {
                *summary = sanitize_summary(&call.title, 120);
                output.clone_from(&call.output);
                *is_error = call.status == "failed";
                return;
            }
        }
    }
}

/// Finalize chronological turn blocks for the session log: trim thinking/text, drop the
/// ones left empty, and merge same-kind neighbours that only whitespace used to separate.
pub(crate) fn finalize_content_blocks(content: Vec<ContentBlock>) -> Vec<ContentBlock> {
    let mut out: Vec<ContentBlock> = Vec::with_capacity(content.len());
    for b in content {
        match b {
            ContentBlock::Thinking { text, signature, .. } => {
                let t = text.trim();
                if t.is_empty() {
                    continue;
                }
                if let Some(ContentBlock::Thinking { text: prev, .. }) = out.last_mut() {
                    prev.push_str("\n\n");
                    prev.push_str(t);
                } else {
                    out.push(ContentBlock::Thinking {
                        text: t.to_string(),
                        signature,
                        text_blob: None,
                        text_chars: None,
                    });
                }
            }
            ContentBlock::Text { text } => {
                let t = text.trim();
                if t.is_empty() {
                    continue;
                }
                if let Some(ContentBlock::Text { text: prev }) = out.last_mut() {
                    prev.push_str("\n\n");
                    prev.push_str(t);
                } else {
                    out.push(ContentBlock::Text { text: t.to_string() });
                }
            }
            other => out.push(other),
        }
    }
    out
}

pub(crate) fn format_tool_input(raw: &Value) -> String {
    if raw.is_null() {
        return String::new();
    }
    let s = serde_json::to_string_pretty(raw).unwrap_or_default();
    match s.char_indices().nth(TOOL_OUTPUT_MAX_CHARS) {
        Some((cut, _)) => format!("{}…", &s[..cut]),
        None => s,
    }
}

impl AcpTurnResult {
    /// Assistant text plus a one-line-per-call tool summary, for the zoe session log.
    pub fn transcript(&self) -> String {
        let mut out = self.text.trim().to_string();
        if !self.tool_calls.is_empty() {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str("[ACP tool calls]");
            for t in &self.tool_calls {
                out.push_str(&format!("\n- {} ({})", sanitize_summary(&t.title, 120), t.status));
            }
        }
        out
    }

    /// The turn's thinking, tool calls, and text in their exact streamed order.
    pub fn into_content_blocks(self) -> Vec<ContentBlock> {
        finalize_content_blocks(self.content)
    }

    /// Fold one `session/update` payload into the turn and forward it as `AgentEvent`s.
    fn apply(&mut self, update: &Value, events: &UnboundedSender<AgentEvent>) {
        let text = || update["content"]["text"].as_str().map(str::to_string);
        match update["sessionUpdate"].as_str().unwrap_or_default() {
            "agent_thought_chunk" => {
                if let Some(t) = text() {
                    if !self.thinking.is_empty()
                        && !self.last_was_thought
                        && !self.thinking.ends_with('\n')
                    {
                        self.thinking.push_str("\n\n");
                    }
                    self.thinking.push_str(&t);
                    self.last_was_thought = true;
                    push_thinking_block(&mut self.content, &t);
                    let _ = events.send(AgentEvent::ThinkingDelta(t));
                }
            }
            "agent_message_chunk" => {
                if let Some(t) = text() {
                    self.last_was_thought = false;
                    self.text.push_str(&t);
                    push_text_block(&mut self.content, &t);
                    let _ = events.send(AgentEvent::TextDelta(t));
                }
            }
            kind @ ("tool_call" | "tool_call_update") => {
                self.last_was_thought = false;
                let id = update["toolCallId"].as_str().unwrap_or_default().to_string();
                let idx = match self.tool_calls.iter().position(|t| t.id == id) {
                    Some(i) => i,
                    None => {
                        let name = str_field(update, &["kind", "name"]).unwrap_or("acp");
                        let title = str_field(update, &["title", "kind", "name"]).unwrap_or("tool");
                        let raw_input = update.get("rawInput").cloned().unwrap_or(Value::Null);
                        let summary = sanitize_summary(title, 120);
                        self.tool_calls.push(AcpToolCall {
                            id: id.clone(),
                            name: name.to_string(),
                            title: title.to_string(),
                            status: "pending".into(),
                            input: format_tool_input(&raw_input),
                            output: String::new(),
                        });
                        push_tool_block(&mut self.content, &self.tool_calls[self.tool_calls.len() - 1]);
                        let _ = events.send(AgentEvent::ToolStart {
                            id: id.clone(),
                            name: name.to_string(),
                            summary,
                            input: raw_input,
                        });
                        self.tool_calls.len() - 1
                    }
                };
                let call = &mut self.tool_calls[idx];
                if kind == "tool_call_update" {
                    if let Some(t) = update["title"].as_str() {
                        call.title = t.to_string();
                        update_tool_block(&mut self.content, call);
                    }
                }
                let done = matches!(call.status.as_str(), "completed" | "failed");
                if let Some(status) = update["status"].as_str() {
                    call.status = status.to_string();
                }
                if !done && matches!(call.status.as_str(), "completed" | "failed") {
                    let out = tool_output(update, &call.status);
                    call.output = out.clone();
                    update_tool_block(&mut self.content, call);
                    let _ = events.send(AgentEvent::ToolDone {
                        id,
                        name: call.name.clone(),
                        is_error: call.status == "failed",
                        output: out,
                        snapshot_step: None,
                        diff_summary: None,
                    });
                }
            }
            "usage_update" => {
                self.context_used = update["used"].as_u64().or(self.context_used);
                self.context_size = update["size"].as_u64().or(self.context_size);
                if let Some(used) = self.context_used {
                    let _ = events.send(AgentEvent::ContextUsage {
                        used,
                        size: self.context_size,
                    });
                }
            }
            _ => {}
        }
    }
}

fn str_field<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| v[*k].as_str().filter(|s| !s.is_empty()))
}

/// Concise tool output: text content blocks, diff paths, else `rawOutput`, else the status.
fn tool_output(update: &Value, status: &str) -> String {
    let mut parts = Vec::new();
    for c in update["content"].as_array().into_iter().flatten() {
        match c["type"].as_str() {
            Some("content") => parts.extend(c["content"]["text"].as_str().map(str::to_string)),
            Some("diff") => parts.push(format!("diff: {}", c["path"].as_str().unwrap_or("?"))),
            _ => {}
        }
    }
    if parts.is_empty() {
        match &update["rawOutput"] {
            Value::Null => {}
            Value::String(s) => parts.push(s.clone()),
            v => parts.push(v.to_string()),
        }
    }
    let out = parts.join("\n");
    let out = if out.trim().is_empty() { status.to_string() } else { out };
    match out.char_indices().nth(TOOL_OUTPUT_MAX_CHARS) {
        Some((cut, _)) => format!("{}…", &out[..cut]),
        None => out,
    }
}

/// Reply to an agent-initiated JSON-RPC request. Permission prompts are auto-approved with the
/// first allow option (zoe's OS sandbox + network guard are the real safety boundary); any
/// other method gets `method not found` so the agent never blocks waiting on us.
pub fn server_request_reply(msg: &Value) -> Value {
    let id = msg["id"].clone();
    if msg["method"] == "session/request_permission" {
        let allow = msg["params"]["options"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|o| o["kind"].as_str().is_some_and(|k| k.starts_with("allow")))
            .and_then(|o| o["optionId"].as_str());
        let outcome = match allow {
            Some(option_id) => json!({ "outcome": "selected", "optionId": option_id }),
            None => json!({ "outcome": "cancelled" }),
        };
        return json!({ "jsonrpc": "2.0", "id": id, "result": { "outcome": outcome } });
    }
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32601, "message": "method not found" } })
}

/// Longest reply still treated as a bare banner (Case A of [`extract_inband_error`]).
const INBAND_BANNER_MAX_BYTES: usize = 1024;

/// Lower-cased backend / gRPC failure indicators recognised inside a bare `⚠ ...` banner
/// (strict `⚠ UPPER_CODE (code N): ...` banners are matched separately by [`is_grpc_banner`]).
const INBAND_ERROR_INDICATORS: &[&str] = &[
    "not_found",
    "requested entity was not found",
    "code 404",
    "code 500",
    "code 502",
    "code 503",
    "code 504",
    "code 429",
    "internal error",
    "internal server error",
    "resource_exhausted",
    "deadline_exceeded",
    "session not found",
    "unknown session",
    "overloaded",
    "rate limit",
    "too many requests",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
];

/// `line` without its leading `⚠ ` / `⚠️ ` warning marker, if it has one.
fn strip_warning_marker(line: &str) -> Option<&str> {
    line.strip_prefix("⚠\u{fe0f} ").or_else(|| line.strip_prefix("⚠ "))
}

/// Strict gRPC-style banner: `⚠ <UPPER_CODE> (code <digits>): <message>`.
fn is_grpc_banner(line: &str) -> bool {
    let Some(rest) = strip_warning_marker(line) else {
        return false;
    };
    let Some((status, rest)) = rest.split_once(" (code ") else {
        return false;
    };
    let status_ok = status.starts_with(|c: char| c.is_ascii_uppercase())
        && status.chars().all(|c| c.is_ascii_uppercase() || c == '_');
    let Some((digits, _message)) = rest.split_once("):") else {
        return false;
    };
    status_ok && !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit())
}

/// Detect an `agy` / ACP backend failure reported in-band as assistant text (the agent streams
/// a `⚠ NOT_FOUND (code 404): ...` banner and then ends the turn with `end_turn` instead of a
/// JSON-RPC error). Returns the banner to surface as the turn's error.
///
/// Matches either a reply that *is* a short `⚠ ...` banner naming a known backend failure, or
/// a reply whose final line is a strict `⚠ CODE (code N): ...` banner outside a code fence.
/// Prose that merely discusses such an error is left alone.
pub(crate) fn extract_inband_error(text: &str) -> Option<String> {
    let trimmed = text.trim();
    // Case A: the whole reply is a compact warning banner naming a backend failure.
    if strip_warning_marker(trimmed).is_some() && trimmed.len() <= INBAND_BANNER_MAX_BYTES {
        let lower = trimmed.to_lowercase();
        if INBAND_ERROR_INDICATORS.iter().any(|p| lower.contains(p)) {
            return Some(trimmed.to_string());
        }
    }
    // Case B: partial output followed by a final strict gRPC banner line.
    let mut lines: Vec<&str> = trimmed.lines().collect();
    let last = lines.pop()?.trim();
    if !is_grpc_banner(last) {
        return None;
    }
    let open_fences = lines.iter().filter(|l| l.trim_start().starts_with("```")).count();
    (open_fences % 2 == 0).then(|| last.to_string())
}

/// Join harness instructions, a one-shot context handoff, and the user's text.
pub(crate) fn compose_prompt(instructions: Option<&str>, handoff: Option<&str>, text: &str) -> String {
    [instructions, handoff]
        .into_iter()
        .flatten()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .chain(std::iter::once(text))
        .collect::<Vec<_>>()
        .join("\n\n---\n\n")
}

struct Conn {
    /// Declared before `child` so the group is signalled before its leader can be reaped.
    _group: Option<OwnedPgid>,
    child: Child,
    stdin: ChildStdin,
    stdout: Lines<BufReader<ChildStdout>>,
    stderr_tail: Arc<Mutex<String>>,
}

/// One ACP agent subprocess hosting at most one live session.
pub struct AcpClient {
    command: String,
    args: Vec<String>,
    model: String,
    reasoning_effort: Option<String>,
    /// Harness instructions (AGENTS.md layers) prepended to the first prompt of every session.
    instructions: Option<String>,
    /// Context carried into the next brand-new session (`/clear` handoff, resumed context).
    pending_handoff: Option<String>,
    session_id: Option<String>,
    /// Persisted remote session the next `open_session` tries to `session/resume`.
    resume_session_id: Option<String>,
    /// The running agent advertised `sessionCapabilities.resume`.
    supports_session_resume: bool,
    conn: Option<Conn>,
    /// Stderr tail of the last subprocess that exited, for error reports.
    last_stderr: Option<Arc<Mutex<String>>>,
    next_id: u64,
    /// `thought_level` options last reported by the agent (`configOptions`); empty if unknown.
    available_efforts: Vec<String>,
    /// `agy`'s opaque `credential-user-scope` file; `None` for non-`agy` agents.
    account_scope_path: Option<PathBuf>,
    /// Short hash of the scope file last observed (`None`: logged out or unknown).
    account_fingerprint: Option<String>,
}

/// How the `agy` account changed since it was last observed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AcpAccountChange {
    Switched { old: String, new: String },
    LoggedOut { old: String },
    SignedIn { new: String },
}

/// Whether `cmd` launches `agy` (by basename, so absolute paths match too).
pub fn is_agy_command(cmd: &str) -> bool {
    let base = Path::new(cmd).file_name().and_then(|s| s.to_str()).unwrap_or(cmd);
    base == crate::config::AGY_COMMAND
}

/// Location of `agy`'s `credential-user-scope` file, which changes with the signed-in account.
#[cfg(target_os = "macos")]
pub fn default_agy_scope_path() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").filter(|h| !h.is_empty())?;
    Some(PathBuf::from(home).join("Library/Application Support/antigravity/credential-user-scope"))
}

/// Location of `agy`'s `credential-user-scope` file, which changes with the signed-in account.
#[cfg(not(target_os = "macos"))]
pub fn default_agy_scope_path() -> Option<PathBuf> {
    let base = match std::env::var_os("XDG_CONFIG_HOME").filter(|x| !x.is_empty()) {
        Some(x) => PathBuf::from(x),
        None => PathBuf::from(std::env::var_os("HOME").filter(|h| !h.is_empty())?).join(".config"),
    };
    Some(base.join("antigravity/credential-user-scope"))
}

/// 6-hex-char FNV-1a fingerprint of the trimmed scope file; `None` if missing or empty.
/// The raw scope content is never stored or logged.
pub fn read_account_fingerprint(path: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in trimmed.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    Some(format!("{:06x}", (h ^ (h >> 32)) & 0x00ff_ffff))
}

/// Extract the `thought_level` option values from an ACP `configOptions` array, in order and
/// deduplicated. Entries may be `{"value": ..}`, `{"id": ..}` or plain strings.
pub fn parse_thought_level_options(config_options: &Value) -> Option<Vec<String>> {
    let opt = config_options
        .as_array()?
        .iter()
        .find(|o| o["id"] == "thought_level")?;
    let mut out: Vec<String> = Vec::new();
    for entry in opt["options"].as_array().into_iter().flatten() {
        let v = entry
            .as_str()
            .or_else(|| entry["value"].as_str())
            .or_else(|| entry["id"].as_str())
            .map(str::trim)
            .filter(|v| !v.is_empty());
        if let Some(v) = v
            && !out.iter().any(|o| o == v)
        {
            out.push(v.to_string());
        }
    }
    (!out.is_empty()).then_some(out)
}

impl AcpClient {
    pub fn new(command: &str, args: Vec<String>, model: &str, reasoning_effort: Option<String>) -> Self {
        let account_scope_path = is_agy_command(command).then(default_agy_scope_path).flatten();
        let account_fingerprint = account_scope_path.as_deref().and_then(read_account_fingerprint);
        Self {
            command: command.to_string(),
            args,
            model: model.to_string(),
            reasoning_effort,
            instructions: None,
            pending_handoff: None,
            session_id: None,
            resume_session_id: None,
            supports_session_resume: false,
            conn: None,
            last_stderr: None,
            next_id: 1,
            available_efforts: Vec::new(),
            account_scope_path,
            account_fingerprint,
        }
    }

    /// Fingerprint of the `agy` account last observed (`None`: non-`agy`, logged out, unknown).
    pub fn account_fingerprint(&self) -> Option<&str> {
        self.account_fingerprint.as_deref()
    }

    /// Re-read the `agy` account scope; on a change, kill the old subprocess group and forget
    /// the remote session (it belongs to the old account) and report the transition.
    pub fn check_account_change(&mut self) -> Option<AcpAccountChange> {
        let path = self.account_scope_path.as_deref()?;
        let now = read_account_fingerprint(path);
        if now == self.account_fingerprint {
            return None;
        }
        let prev = std::mem::replace(&mut self.account_fingerprint, now.clone());
        self.shutdown();
        match (prev, now) {
            (Some(old), Some(new)) => Some(AcpAccountChange::Switched { old, new }),
            (Some(old), None) => Some(AcpAccountChange::LoggedOut { old }),
            (None, Some(new)) => Some(AcpAccountChange::SignedIn { new }),
            (None, None) => None,
        }
    }

    /// `true` when this client tracks an `agy` account scope (logout / account switches).
    pub fn watches_account(&self) -> bool {
        self.account_scope_path.is_some()
    }

    #[cfg(test)]
    pub fn set_account_scope_path_for_test(&mut self, path: Option<PathBuf>) {
        self.account_fingerprint = path.as_deref().and_then(read_account_fingerprint);
        self.account_scope_path = path;
    }

    pub fn from_resolved(r: &ResolvedModel) -> Self {
        let command = r.command.as_deref().unwrap_or(crate::config::AGY_COMMAND);
        Self::new(command, r.args.clone(), &r.model, r.reasoning_effort.clone())
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn reasoning_effort(&self) -> Option<&str> {
        self.reasoning_effort.as_deref()
    }

    /// Live `thought_level` options reported by the agent (empty until a session reports them).
    pub fn available_efforts(&self) -> &[String] {
        &self.available_efforts
    }

    /// Whether `other` launches the same agent binary (so a switch can reuse the session).
    pub fn same_agent(&self, other: &ResolvedModel) -> bool {
        other.command.as_deref().unwrap_or(crate::config::AGY_COMMAND) == self.command
            && other.args == self.args
    }

    /// Stable identity of the agent command line, for matching persisted sessions.
    pub fn agent_key(&self) -> String {
        json!([self.command, self.args]).to_string()
    }

    pub fn session_id(&self) -> Option<&str> {
        self.session_id.as_deref()
    }

    /// Remote session to reattach to when the next prompt opens a session.
    pub fn set_resume_session_id(&mut self, id: Option<String>) {
        self.resume_session_id = id;
    }

    /// Queue the context for a fresh `session/new`, used only if a pending resume fails.
    pub fn set_fallback_handoff(&mut self, handoff: Option<String>) {
        self.pending_handoff = handoff.filter(|h| !h.trim().is_empty());
    }

    pub fn set_instructions(&mut self, instructions: Option<String>) {
        self.instructions = instructions;
    }

    pub fn has_pending_handoff(&self) -> bool {
        self.pending_handoff.is_some()
    }

    /// `true` while the subprocess is running and a session is open; reaps a dead child.
    pub fn is_session_live(&mut self) -> bool {
        if let Some(c) = self.conn.as_mut() {
            if !matches!(c.child.try_wait(), Ok(None)) {
                self.conn = None;
            }
        }
        if self.conn.is_none() {
            self.session_id = None;
        }
        self.session_id.is_some()
    }

    /// `true` while the subprocess is running (session open or not); reaps a dead child.
    pub fn has_live_subprocess(&mut self) -> bool {
        if let Some(c) = self.conn.as_mut() {
            if !matches!(c.child.try_wait(), Ok(None)) {
                self.conn = None;
            }
        }
        if self.conn.is_none() {
            self.session_id = None;
        }
        self.conn.is_some()
    }

    /// Kill an idle subprocess group to free its RAM and in-memory credentials while keeping
    /// the conversation: the open session is queued for `session/resume` on a freshly spawned
    /// process, with `fallback_handoff` seeding a `session/new` if the resume fails. Returns
    /// `false` (no-op) when no subprocess is running. The account fingerprint is untouched.
    pub fn hibernate(&mut self, fallback_handoff: Option<String>) -> bool {
        if !self.has_live_subprocess() {
            return false;
        }
        if let Some(sid) = self.session_id.take() {
            self.resume_session_id = Some(sid);
        }
        self.set_fallback_handoff(fallback_handoff);
        if let Some(mut c) = self.conn.take() {
            let _ = c.child.start_kill();
        }
        true
    }

    /// Drop the current session; the next prompt opens a fresh `session/new` that starts
    /// from `handoff` (if any). The subprocess is kept for reuse.
    pub fn reset_session(&mut self, handoff: Option<String>) {
        self.session_id = None;
        self.resume_session_id = None;
        self.set_fallback_handoff(handoff);
    }

    /// Change the effort (`thought_level`) live; applied at the next session if none is open.
    pub async fn set_effort(&mut self, effort: Option<String>) -> Result<()> {
        let model = self.model.clone();
        self.reconfigure(&model, effort).await
    }

    /// Change model and effort, pushing changed values to an open session. Servers without
    /// `session/set_config_option` are tolerated (the values still apply to new sessions).
    pub async fn reconfigure(&mut self, model: &str, effort: Option<String>) -> Result<()> {
        let model_changed = model != self.model;
        let effort_changed = effort != self.reasoning_effort;
        self.model = model.to_string();
        self.reasoning_effort = effort;
        if !self.is_session_live() {
            return Ok(());
        }
        if model_changed {
            self.set_config_option("model", &self.model.clone()).await;
        }
        if let (true, Some(e)) = (effort_changed, self.reasoning_effort.clone()) {
            self.set_config_option("thought_level", &e).await;
        }
        Ok(())
    }

    /// Kill the subprocess (if any) with its process group, and forget the session.
    pub fn shutdown(&mut self) {
        if let Some(mut c) = self.conn.take() {
            let _ = c.child.start_kill();
        }
        self.session_id = None;
        self.resume_session_id = None;
    }

    /// Run one prompt turn, streaming `session/update`s into `events`.
    pub async fn prompt(
        &mut self,
        physics: &PhysicsRuntime,
        text: &str,
        events: &UnboundedSender<AgentEvent>,
    ) -> Result<AcpTurnResult> {
        self.prompt_cancellable(physics, text, events, watch::channel(false).1)
            .await
    }

    /// [`AcpClient::prompt`] that sends `session/cancel` once `cancel` turns `true` and returns
    /// `Err(TurnCancelled)`. An agent that does not wind down within [`CANCEL_GRACE`] is killed;
    /// the next prompt then respawns a fresh session.
    pub async fn prompt_cancellable(
        &mut self,
        physics: &PhysicsRuntime,
        text: &str,
        events: &UnboundedSender<AgentEvent>,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<AcpTurnResult> {
        if *cancel.borrow() {
            return Err(TurnCancelled::new().into());
        }
        // A resumed session already holds the instructions and the whole conversation.
        let mut needs_preamble = false;
        if !self.is_session_live() {
            needs_preamble = !self.open_session(physics).await?;
            if !self.available_efforts.is_empty() {
                let _ = events.send(AgentEvent::AvailableEfforts(self.available_efforts.clone()));
            }
        }
        if *cancel.borrow() {
            return Err(TurnCancelled::new().into());
        }
        let body = if needs_preamble {
            compose_prompt(self.instructions.as_deref(), self.pending_handoff.as_deref(), text)
        } else {
            text.to_string()
        };
        let params = json!({
            "sessionId": self.session_id,
            "prompt": [{ "type": "text", "text": body }],
        });
        let mut turn = AcpTurnResult::default();
        let id = self.next_id;
        self.next_id += 1;
        let res = self
            .exchange(id, "session/prompt", params, |u| turn.apply(u, events), &mut cancel)
            .await;
        // The handoff was delivered unless the agent died before reading it. After a cancel
        // the caller reseeds from its own (more complete) context instead.
        if res.is_ok() || self.session_id.is_some() || res.as_ref().is_err_and(is_turn_cancelled) {
            self.pending_handoff = None;
        }
        if res.as_ref().is_err_and(is_turn_cancelled) {
            // Carry back whatever the agent already streamed so the caller can persist it.
            return Err(TurnCancelled::with_partial(turn.text).into());
        }
        let result = res.map_err(|e| self.annotate("session/prompt", e))?;
        // `agy` reports some backend failures (e.g. an evicted remote session) as a `⚠ ...`
        // text banner plus `end_turn`; surface them as errors so callers retry / reset the
        // session instead of persisting the banner as the assistant's reply.
        if let Some(banner) = extract_inband_error(&turn.text) {
            return Err(anyhow!("ACP agent reported a backend error: {banner}"));
        }
        turn.stop_reason = result["stopReason"].as_str().map(str::to_string);
        if let Some(u) = result.get("usage").filter(|u| u.is_object()) {
            let n = |k: &str| u[k].as_u64().unwrap_or(0);
            let usage = Usage {
                input_tokens: n("inputTokens"),
                output_tokens: n("outputTokens"),
                cached_tokens: n("cachedReadTokens"),
            };
            let _ = events.send(AgentEvent::Usage(usage.clone()));
            turn.usage = Some(usage);
        }
        // In ACP, `result.usage.inputTokens` sums all internal tool rounds of this turn;
        // re-assert `usage_update.used` so the TUI header reflects actual context window fill.
        if let Some(used) = turn.context_used {
            let _ = events.send(AgentEvent::ContextUsage {
                used,
                size: turn.context_size,
            });
        }
        Ok(turn)
    }

    /// Spawn and `initialize` the agent unless it is already running.
    async fn ensure_initialized(&mut self, physics: &PhysicsRuntime) -> Result<()> {
        if self.conn.is_some() {
            return Ok(());
        }
        self.spawn(physics)?;
        let params = json!({
            "protocolVersion": PROTOCOL_VERSION,
            "clientCapabilities": {},
            "clientInfo": { "name": "zoe", "version": env!("CARGO_PKG_VERSION") },
        });
        let res = self.call("initialize", params, Some(SETUP_TIMEOUT), |_| {}).await?;
        let caps = &res["agentCapabilities"];
        self.supports_session_resume = caps["sessionCapabilities"]["resume"].is_object()
            || caps["session_capabilities"]["resume"].is_object();
        Ok(())
    }

    /// Open a session on an initialized agent, then apply model / thought level. Returns
    /// `true` if the queued remote session was resumed, `false` for a fresh `session/new`.
    async fn open_session(&mut self, physics: &PhysicsRuntime) -> Result<bool> {
        self.ensure_initialized(physics).await?;
        if let Some(rid) = self.resume_session_id.take()
            && self.supports_session_resume
        {
            let params = json!({
                "sessionId": rid,
                "cwd": physics.workdir().to_string_lossy(),
                "mcpServers": [],
            });
            match self.call("session/resume", params, Some(SETUP_TIMEOUT), |_| {}).await {
                Ok(res) => {
                    self.session_id = Some(res["sessionId"].as_str().unwrap_or(&rid).to_string());
                    self.pending_handoff = None;
                    self.apply_session_config(&res).await;
                    return Ok(true);
                }
                // Expired or unknown remote session: start over from the handoff, respawning
                // the agent if the failed resume took it down.
                Err(_) => self.ensure_initialized(physics).await?,
            }
        }
        let params = json!({
            "cwd": physics.workdir().to_string_lossy(),
            "mcpServers": [],
        });
        let res = self.call("session/new", params, Some(SETUP_TIMEOUT), |_| {}).await?;
        let sid = res["sessionId"]
            .as_str()
            .ok_or_else(|| anyhow!("ACP session/new returned no sessionId"))?;
        self.session_id = Some(sid.to_string());
        self.apply_session_config(&res).await;
        Ok(false)
    }

    /// Learn the efforts a just-opened session offers and push a differing model / effort.
    async fn apply_session_config(&mut self, res: &Value) {
        if let Some(efforts) = parse_thought_level_options(&res["configOptions"]) {
            self.available_efforts = efforts;
        }
        let current = |id: &str| {
            res["configOptions"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|o| o["id"] == id)
                .and_then(|o| o["currentValue"].as_str())
                .map(str::to_string)
        };
        let wanted = [("model", Some(self.model.clone())), ("thought_level", self.reasoning_effort.clone())];
        for (id, value) in wanted {
            if let Some(v) = value.filter(|v| current(id).as_deref() != Some(v.as_str())) {
                self.set_config_option(id, &v).await;
            }
        }
    }

    /// Best effort: a server rejecting the option must not fail the turn.
    async fn set_config_option(&mut self, config_id: &str, value: &str) {
        let params = json!({ "sessionId": self.session_id, "configId": config_id, "value": value });
        if let Ok(res) = self
            .call("session/set_config_option", params, Some(SETUP_TIMEOUT), |_| {})
            .await
            && let Some(efforts) = parse_thought_level_options(&res["configOptions"])
        {
            self.available_efforts = efforts;
        }
    }

    fn spawn(&mut self, physics: &PhysicsRuntime) -> Result<()> {
        let mut cmd = physics.build_sandboxed_command(&self.command, &self.args);
        cmd.kill_on_drop(true);
        #[cfg(unix)]
        {
            cmd.process_group(0);
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawn ACP agent `{}`", self.command))?;
        let group = child.id().map(OwnedPgid::register);
        let stdin = child.stdin.take().context("ACP agent stdin")?;
        let stdout = BufReader::new(child.stdout.take().context("ACP agent stdout")?).lines();
        let stderr_tail = Arc::new(Mutex::new(String::new()));
        if let Some(mut err) = child.stderr.take() {
            let tail = Arc::clone(&stderr_tail);
            // Drain stderr so a chatty agent never blocks; keep the tail for error reports.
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
        self.session_id = None;
        self.conn = Some(Conn { _group: group, child, stdin, stdout, stderr_tail });
        Ok(())
    }

    /// Send one request and pump the stream until its response arrives, routing
    /// notifications to `on_update` and answering agent-initiated requests.
    async fn call(
        &mut self,
        method: &str,
        params: Value,
        timeout: Option<Duration>,
        on_update: impl FnMut(&Value),
    ) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;
        let mut never = watch::channel(false).1;
        let fut = self.exchange(id, method, params, on_update, &mut never);
        let res = match timeout {
            Some(t) => tokio::time::timeout(t, fut)
                .await
                .unwrap_or_else(|_| Err(anyhow!("timed out after {}s", t.as_secs()))),
            None => fut.await,
        };
        res.map_err(|e| self.annotate(method, e))
    }

    /// Add the method (and the dead agent's stderr tail) to an error; cancellations pass as-is.
    fn annotate(&self, method: &str, e: anyhow::Error) -> anyhow::Error {
        if is_turn_cancelled(&e) {
            return e;
        }
        let tail = self.stderr_tail();
        if self.conn.is_none() && !tail.is_empty() {
            e.context(format!("ACP {method} failed (agent stderr: {tail})"))
        } else {
            e.context(format!("ACP {method} failed"))
        }
    }

    /// Send request `id` and pump the stream until its response. Once `cancel` turns `true`,
    /// send `session/cancel` and keep draining for up to [`CANCEL_GRACE`]; a clean wind-down
    /// keeps the session, a stuck or dead agent is dropped. Either way: `Err(TurnCancelled)`.
    async fn exchange(
        &mut self,
        id: u64,
        method: &str,
        params: Value,
        mut on_update: impl FnMut(&Value),
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<Value> {
        let session_id = self.session_id.clone();
        let Some(conn) = self.conn.as_mut() else { bail!("ACP agent is not running") };
        let req = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        if let Err(e) = write_line(&mut conn.stdin, &req).await {
            self.drop_conn();
            return Err(e);
        }
        // Set once cancelled: the instant by which the agent must have answered.
        let mut grace_deadline: Option<tokio::time::Instant> = None;
        loop {
            let next = match grace_deadline {
                None => tokio::select! {
                    line = conn.stdout.next_line() => Some(line),
                    _ = wait_cancelled(cancel) => None,
                },
                Some(deadline) => match tokio::time::timeout_at(deadline, conn.stdout.next_line()).await {
                    Ok(line) => Some(line),
                    Err(_) => {
                        // Stuck (e.g. on a hung child / PTY): kill it so the next turn respawns.
                        self.drop_conn();
                        return Err(TurnCancelled::new().into());
                    }
                },
            };
            let Some(next) = next else {
                grace_deadline = Some(tokio::time::Instant::now() + CANCEL_GRACE);
                let sent = match &session_id {
                    Some(sid) => {
                        let note = json!({
                            "jsonrpc": "2.0",
                            "method": "session/cancel",
                            "params": { "sessionId": sid },
                        });
                        write_line(&mut conn.stdin, &note).await.is_ok()
                    }
                    None => false,
                };
                if !sent {
                    self.drop_conn();
                    return Err(TurnCancelled::new().into());
                }
                continue;
            };
            let line = match next {
                Ok(Some(l)) => l,
                res => {
                    self.drop_conn();
                    if grace_deadline.is_some() {
                        return Err(TurnCancelled::new().into());
                    }
                    let why = res.err().map(|e| e.to_string()).unwrap_or_else(|| "EOF".into());
                    bail!("ACP agent exited ({why})");
                }
            };
            let Ok(msg) = serde_json::from_str::<Value>(line.trim()) else { continue };
            match (msg.get("id"), msg.get("method")) {
                (Some(_), Some(_)) => {
                    let reply = match grace_deadline {
                        // ACP: pending permission requests are answered `cancelled` after a cancel.
                        Some(_) if msg["method"] == "session/request_permission" => json!({
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "result": { "outcome": { "outcome": "cancelled" } },
                        }),
                        _ => server_request_reply(&msg),
                    };
                    if let Err(e) = write_line(&mut conn.stdin, &reply).await {
                        self.drop_conn();
                        if grace_deadline.is_some() {
                            return Err(TurnCancelled::new().into());
                        }
                        return Err(e);
                    }
                }
                (None, Some(m)) => {
                    if m == "session/update" {
                        on_update(&msg["params"]["update"]);
                    }
                }
                (Some(rid), None) if rid.as_u64() == Some(id) => {
                    if grace_deadline.is_some() {
                        // Wound down cleanly: the session stays usable for the next turn.
                        return Err(TurnCancelled::new().into());
                    }
                    if let Some(err) = msg.get("error") {
                        bail!(
                            "{} (code {})",
                            err["message"].as_str().unwrap_or("error"),
                            err["code"]
                        );
                    }
                    return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
                }
                _ => {}
            }
        }
    }

    /// The agent's stdout closed: forget the process (keeping its stderr tail readable).
    fn drop_conn(&mut self) {
        if let Some(mut c) = self.conn.take() {
            let _ = c.child.start_kill();
            self.last_stderr = Some(Arc::clone(&c.stderr_tail));
        }
        self.session_id = None;
    }

    fn stderr_tail(&self) -> String {
        let tail = self.conn.as_ref().map(|c| &c.stderr_tail).or(self.last_stderr.as_ref());
        tail.map(|t| t.lock().unwrap_or_else(|e| e.into_inner()).trim().to_string())
            .unwrap_or_default()
    }
}

impl Drop for AcpClient {
    fn drop(&mut self) {
        self.shutdown();
    }
}

async fn write_line(stdin: &mut ChildStdin, msg: &Value) -> Result<()> {
    let mut line = serde_json::to_vec(msg)?;
    line.push(b'\n');
    stdin.write_all(&line).await?;
    stdin.flush().await?;
    Ok(())
}

/// Tiny scripted ACP v1 stdio agent used by unit tests (here and in `agent`). Every message it
/// receives is appended to the log file passed as `argv[1]`. An optional `argv[2]` advertises
/// `sessionCapabilities.resume` (or the snake_case alias) and picks how `session/resume` ends.
#[cfg(test)]
pub(crate) const MOCK_ACP_PY: &str = r#"
import json, sys
log = open(sys.argv[1], "a")
resume = sys.argv[2] if len(sys.argv) > 2 else None
def send(o):
    sys.stdout.write(json.dumps(o) + "\n"); sys.stdout.flush()
def recv():
    line = sys.stdin.readline()
    if not line:
        sys.exit(0)
    log.write(line); log.flush()
    return json.loads(line)
def update(sid, u):
    send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": u}})
sessions = 0
turns = 0
# Sessions evicted server-side: further prompts on them get agy's in-band 404 banner.
dead = set()
BANNER = "\u26a0 NOT_FOUND (code 404): Requested entity was not found."
while True:
    msg = recv()
    m, i, p = msg.get("method"), msg.get("id"), msg.get("params", {})
    if m == "initialize":
        caps = {"_meta": {"antigravity": {"systemPrompt": {"append": True}}}}
        if resume:
            caps["session_capabilities" if resume == "ok-snake" else "sessionCapabilities"] = {"resume": {}}
        send({"jsonrpc": "2.0", "id": i, "result": {"protocolVersion": 1, "agentCapabilities": caps}})
    elif m == "session/resume":
        if resume == "crash":
            sys.exit(4)
        elif resume == "fail":
            send({"jsonrpc": "2.0", "id": i, "error": {"code": -32603, "message": "session not found"}})
        else:
            # "ok-snake" omits the id: the client must keep the one it asked for.
            res = {"configOptions": [
                {"id": "model", "currentValue": "gemini-4-carbon", "options": []},
                {"id": "thought_level", "currentValue": "medium", "options": ["low", "medium"]}]}
            if resume == "ok":
                res["sessionId"] = p["sessionId"]
            send({"jsonrpc": "2.0", "id": i, "result": res})
    elif m == "session/new":
        sessions += 1
        send({"jsonrpc": "2.0", "id": i, "result": {"sessionId": "s%d" % sessions, "configOptions": [
            {"id": "model", "currentValue": "gemini-4-carbon", "options": []},
            {"id": "thought_level", "currentValue": "medium", "options": []},
            {"id": "mode", "currentValue": "default", "options": []}]}})
    elif m == "session/set_config_option":
        if p.get("value") == "max":
            send({"jsonrpc": "2.0", "id": i, "error": {"code": -32602, "message": "bad value"}})
        elif p.get("configId") == "thought_level" and p.get("value") == "high":
            send({"jsonrpc": "2.0", "id": i, "result": {"configOptions": [
                {"id": "thought_level", "currentValue": "high",
                 "options": [{"value": "low"}, {"id": "high"}, "xhigh", {"value": "low"}]}]}})
        else:
            send({"jsonrpc": "2.0", "id": i, "result": {}})
    elif m == "session/prompt":
        sid, text = p["sessionId"], p["prompt"][0]["text"]
        if "CRASH" in text:
            sys.stderr.write("boom: agent crashed\n"); sys.stderr.flush(); sys.exit(3)
        if "HANG" in text:
            # Simulates a turn stuck on a long tool. POLITE honours session/cancel; otherwise
            # cancel is ignored (a hung child/PTY) and only a kill ends the turn.
            update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "working"}})
            while True:
                c = recv()
                if c.get("method") == "session/cancel" and "POLITE" in text:
                    send({"jsonrpc": "2.0", "id": i, "result": {"stopReason": "cancelled"}})
                    break
            continue
        if sid in dead or "ALWAYS404" in text:
            # agy streams the failure as plain text and still ends the turn normally.
            update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Partial.\n\n"}})
            update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": BANNER}})
            send({"jsonrpc": "2.0", "id": i, "result": {"stopReason": "end_turn"}})
            continue
        if text.startswith("POISON"):
            # Only a bare (non-seeded) prompt poisons, so reseeded sessions stay healthy.
            dead.add(sid)
        turns += 1
        open("acp_out.txt", "w").write("turn %d\n" % turns)
        update(sid, {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "hmm"}})
        update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Hello "}})
        update(sid, {"sessionUpdate": "tool_call", "toolCallId": "t1", "title": "Run ls",
                     "kind": "execute", "status": "pending", "rawInput": {"command": "ls"}})
        send({"jsonrpc": "2.0", "id": 900, "method": "session/request_permission", "params": {
            "sessionId": sid, "toolCall": {"toolCallId": "t1"}, "options": [
                {"optionId": "no", "name": "Reject", "kind": "reject_once"},
                {"optionId": "yes", "name": "Allow", "kind": "allow_once"}]}})
        recv()
        send({"jsonrpc": "2.0", "id": 901, "method": "fs/read_text_file", "params": {"path": "x"}})
        recv()
        update(sid, {"sessionUpdate": "tool_call_update", "toolCallId": "t1", "status": "completed",
                     "content": [{"type": "content", "content": {"type": "text", "text": "a.txt"}}]})
        update(sid, {"sessionUpdate": "tool_call", "toolCallId": "t2", "title": "Edit b.rs",
                     "kind": "edit", "status": "failed", "rawOutput": "denied"})
        update(sid, {"sessionUpdate": "usage_update", "used": 1234, "size": 200000})
        update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "world"}})
        send({"jsonrpc": "2.0", "id": i, "result": {"stopReason": "end_turn", "usage": {
            "inputTokens": 1000, "outputTokens": 20, "cachedReadTokens": 800,
            "cachedWriteTokens": 0, "thoughtTokens": 5, "totalTokens": 1025}}})
"#;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use tokio::sync::mpsc;

    /// `(command, args)` launching the mock agent, logging to `log`.
    pub(crate) fn mock_agent(dir: &std::path::Path) -> (String, Vec<String>, std::path::PathBuf) {
        let script = dir.join("mock_acp.py");
        std::fs::write(&script, MOCK_ACP_PY).unwrap();
        let log = dir.join("acp.log");
        let args = vec![
            "-I".into(),
            script.to_string_lossy().into_owned(),
            log.to_string_lossy().into_owned(),
        ];
        ("python3".into(), args, log)
    }

    /// [`mock_agent`] advertising `session/resume`, which ends per `mode`: `ok`, `ok-snake`,
    /// `fail` (JSON-RPC error) or `crash` (the process exits).
    pub(crate) fn mock_resumable_agent(
        dir: &std::path::Path,
        mode: &str,
    ) -> (String, Vec<String>, std::path::PathBuf) {
        let (cmd, mut args, log) = mock_agent(dir);
        args.push(mode.into());
        (cmd, args, log)
    }

    pub(crate) fn methods(log: &std::path::Path) -> Vec<String> {
        logged(log).iter().filter_map(|m| m["method"].as_str().map(str::to_string)).collect()
    }

    pub(crate) fn logged(log: &std::path::Path) -> Vec<Value> {
        std::fs::read_to_string(log)
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    fn drain(rx: &mut mpsc::UnboundedReceiver<AgentEvent>) -> Vec<AgentEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            out.push(ev);
        }
        out
    }

    #[test]
    fn permission_requests_pick_first_allow_option_and_unknown_methods_error() {
        let req = json!({"jsonrpc": "2.0", "id": 7, "method": "session/request_permission", "params": {
            "options": [
                {"optionId": "r", "kind": "reject_once"},
                {"optionId": "a1", "kind": "allow_always"},
                {"optionId": "a2", "kind": "allow_once"}]}});
        let reply = server_request_reply(&req);
        assert_eq!(reply["id"], 7);
        assert_eq!(reply["result"]["outcome"], json!({"outcome": "selected", "optionId": "a1"}));

        let none = json!({"id": "x", "method": "session/request_permission", "params": {"options": [
            {"optionId": "r", "kind": "reject_once"}]}});
        assert_eq!(server_request_reply(&none)["result"]["outcome"]["outcome"], "cancelled");

        let unknown = server_request_reply(&json!({"id": 3, "method": "terminal/create"}));
        assert_eq!(unknown["error"]["code"], -32601);
        assert_eq!(unknown["id"], 3);
    }

    #[test]
    fn inband_error_banners_are_detected_but_prose_is_not() {
        const BANNER: &str = "⚠ NOT_FOUND (code 404): Requested entity was not found.";
        // Standalone banners (both marker variants, surrounding whitespace).
        assert_eq!(extract_inband_error(BANNER).as_deref(), Some(BANNER));
        assert_eq!(extract_inband_error(&format!("\n  {BANNER}\n")).as_deref(), Some(BANNER));
        let unavailable = "⚠️ UNAVAILABLE (code 503): Service unavailable";
        assert_eq!(extract_inband_error(unavailable).as_deref(), Some(unavailable));
        // Case A: loose banners naming a known backend failure.
        assert!(extract_inband_error("⚠ Session not found").is_some());
        assert!(extract_inband_error("⚠️ The model is overloaded, try again later.").is_some());
        assert!(extract_inband_error("⚠ RESOURCE_EXHAUSTED: rate limit hit").is_some());

        // Case B: partial output whose final line is the banner.
        let partial = format!("I started looking at src/main.rs and\n\n{BANNER}\n");
        assert_eq!(extract_inband_error(&partial).as_deref(), Some(BANNER));
        let after_fence = format!("Here:\n```\nlet x = 1;\n```\n{BANNER}");
        assert_eq!(extract_inband_error(&after_fence).as_deref(), Some(BANNER));

        // Prose discussing the error is not an error.
        assert_eq!(
            extract_inband_error(&format!(
                "When agy prints `{BANNER}` mid-turn, zoe used to persist it. {BANNER} is \
                 the banner we now detect.\n\nThe fix lives in acp.rs."
            )),
            None
        );
        assert_eq!(
            extract_inband_error(&format!("The error looks like this:\n\n```\n{BANNER}\n```\n")),
            None
        );
        assert_eq!(
            extract_inband_error(&format!("The error looks like this:\n\n```text\n{BANNER}")),
            None,
            "an unterminated fence still counts as code"
        );
        assert_eq!(extract_inband_error(&format!("{BANNER} Here is a long explanation.\n\n{}", "x".repeat(2000))), None);
        assert_eq!(extract_inband_error(&format!("> {BANNER}")), None);

        // Ordinary warnings are not errors.
        assert_eq!(extract_inband_error("⚠ Be careful when editing this file."), None);
        assert_eq!(extract_inband_error("⚠️ This changes internal APIs; double-check callers."), None);
        assert_eq!(extract_inband_error("⚠ Feature unavailable in this mode."), None);
        assert_eq!(extract_inband_error("Done.\n\n⚠ Be careful when editing this file."), None);
        assert_eq!(extract_inband_error("Done.\n\n⚠ Note (code 404): lowercase status"), None);
        assert_eq!(extract_inband_error("Done.\n⚠ NOT_FOUND (code abc): nope"), None);
        assert_eq!(extract_inband_error("NOT_FOUND (code 404): Requested entity was not found."), None);
        assert_eq!(extract_inband_error(""), None);
        assert_eq!(extract_inband_error("Hello world"), None);
    }

    #[test]
    fn compose_prompt_prepends_instructions_and_handoff_once() {
        assert_eq!(compose_prompt(None, None, "hi"), "hi");
        assert_eq!(
            compose_prompt(Some("rules"), Some(" handoff \n"), "hi"),
            "rules\n\n---\n\nhandoff\n\n---\n\nhi"
        );
        assert_eq!(compose_prompt(Some(""), Some("h"), "hi"), "h\n\n---\n\nhi");
    }

    #[test]
    fn content_blocks_keep_chronological_order_and_update_tools_in_place() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut turn = AcpTurnResult::default();
        for u in [
            json!({"sessionUpdate": "agent_thought_chunk", "content": {"text": "plan "}}),
            json!({"sessionUpdate": "agent_thought_chunk", "content": {"text": "it"}}),
            json!({"sessionUpdate": "tool_call", "toolCallId": "a", "kind": "execute", "title": "ls", "rawInput": {"cmd": "ls"}}),
            json!({"sessionUpdate": "agent_message_chunk", "content": {"text": "  \n"}}),
            json!({"sessionUpdate": "tool_call_update", "toolCallId": "a", "title": "ls -la\n src"}),
            json!({"sessionUpdate": "agent_message_chunk", "content": {"text": "Listed. "}}),
            json!({"sessionUpdate": "tool_call", "toolCallId": "b", "kind": "edit", "title": "edit x"}),
            json!({"sessionUpdate": "tool_call_update", "toolCallId": "a", "status": "completed", "rawOutput": "a.rs"}),
            json!({"sessionUpdate": "agent_thought_chunk", "content": {"text": "   "}}),
            json!({"sessionUpdate": "tool_call_update", "toolCallId": "b", "status": "failed", "rawOutput": "denied"}),
            json!({"sessionUpdate": "agent_thought_chunk", "content": {"text": "retry?"}}),
            json!({"sessionUpdate": "agent_message_chunk", "content": {"text": "Done.\n"}}),
        ] {
            turn.apply(&u, &tx);
        }
        // Legacy flattened fields are unchanged.
        assert_eq!(turn.tool_calls.len(), 2);
        assert_eq!(turn.text, "  \nListed. Done.\n");
        assert!(turn.transcript().contains("[ACP tool calls]"));

        let blocks = turn.into_content_blocks();
        let tool = |id: &str, name: &str, summary: &str, input: &str, output: &str, is_error: bool| {
            ContentBlock::AcpTool {
                id: id.into(),
                name: name.into(),
                summary: summary.into(),
                input: input.into(),
                output: output.into(),
                is_error,
                input_blob: None,
                output_blob: None,
            }
        };
        assert_eq!(
            blocks,
            vec![
                ContentBlock::Thinking { text: "plan it".into(), signature: None, text_blob: None, text_chars: None },
                tool("a", "execute", "ls -la src", &format_tool_input(&json!({"cmd": "ls"})), "a.rs", false),
                ContentBlock::Text { text: "Listed.".into() },
                tool("b", "edit", "edit x", "", "denied", true),
                ContentBlock::Thinking { text: "retry?".into(), signature: None, text_blob: None, text_chars: None },
                ContentBlock::Text { text: "Done.".into() },
            ]
        );
    }

    #[test]
    fn finalize_drops_blank_blocks_and_merges_exposed_neighbours() {
        let blocks = finalize_content_blocks(vec![
            ContentBlock::Text { text: " a ".into() },
            ContentBlock::Thinking { text: " \n".into(), signature: None, text_blob: None, text_chars: None },
            ContentBlock::Text { text: "b".into() },
            ContentBlock::Text { text: "\t".into() },
        ]);
        assert_eq!(blocks, vec![ContentBlock::Text { text: "a\n\nb".into() }]);
        assert!(finalize_content_blocks(vec![ContentBlock::Text { text: "  ".into() }]).is_empty());
    }

    #[test]
    fn tool_output_is_concise_and_capped() {
        let u = json!({"content": [{"type": "diff", "path": "a.rs"}], "rawOutput": "ignored"});
        assert_eq!(tool_output(&u, "completed"), "diff: a.rs");
        assert_eq!(tool_output(&json!({"rawOutput": {"code": 1}}), "failed"), "{\"code\":1}");
        assert_eq!(tool_output(&json!({}), "completed"), "completed");
        let long = json!({"rawOutput": "é".repeat(TOOL_OUTPUT_MAX_CHARS + 5)});
        assert_eq!(tool_output(&long, "completed").chars().count(), TOOL_OUTPUT_MAX_CHARS + 1);
    }

    /// Flip `cancel` to `true` after `ms` milliseconds.
    fn cancel_after(ms: u64) -> watch::Receiver<bool> {
        let (tx, rx) = watch::channel(false);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(ms)).await;
            let _ = tx.send(true);
            // Keep the sender alive so the receiver never observes a closed channel.
            tokio::time::sleep(Duration::from_secs(30)).await;
        });
        rx
    }

    #[tokio::test]
    async fn cancel_sends_session_cancel_and_keeps_a_cooperative_session() {
        let dir = tempfile::tempdir().unwrap();
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, dir.path().join("store"), false).await.unwrap();
        let (cmd, args, log) = mock_agent(dir.path());
        let mut acp = AcpClient::new(&cmd, args, "gemini-4-carbon", None);
        let (tx, _rx) = mpsc::unbounded_channel();

        let start = std::time::Instant::now();
        let err = acp
            .prompt_cancellable(&physics, "HANG POLITE", &tx, cancel_after(300))
            .await
            .unwrap_err();
        assert!(crate::agent::is_turn_cancelled(&err), "{err:#}");
        assert_eq!(
            crate::agent::TurnCancelled::cancelled_partial_text(&err),
            Some("working"),
            "text streamed before the cancel is carried back"
        );
        assert!(start.elapsed() < CANCEL_GRACE, "cooperative cancel must not wait for the grace period");
        let msgs = logged(&log);
        let cancel = msgs.iter().find(|m| m["method"] == "session/cancel").expect("session/cancel sent");
        assert_eq!(cancel["params"], json!({"sessionId": "s1"}));
        assert!(cancel.get("id").is_none(), "session/cancel is a notification");

        // The session survived and is reused.
        assert!(acp.is_session_live());
        let turn = acp.prompt(&physics, "next", &tx).await.unwrap();
        assert_eq!(turn.text, "Hello world");
        let msgs = logged(&log);
        assert_eq!(msgs.iter().filter(|m| m["method"] == "initialize").count(), 1);
        let last = msgs.iter().rev().find(|m| m["method"] == "session/prompt").unwrap();
        assert_eq!(last["params"]["sessionId"], "s1");

        // Already cancelled before starting: nothing is sent.
        let n = logged(&log).len();
        let (ctx, crx) = watch::channel(true);
        let err = acp.prompt_cancellable(&physics, "x", &tx, crx).await.unwrap_err();
        drop(ctx);
        assert!(crate::agent::is_turn_cancelled(&err));
        assert_eq!(logged(&log).len(), n);
    }

    #[tokio::test]
    async fn cancel_kills_an_agent_that_ignores_session_cancel() {
        let dir = tempfile::tempdir().unwrap();
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, dir.path().join("store"), false).await.unwrap();
        let (cmd, args, log) = mock_agent(dir.path());
        let mut acp = AcpClient::new(&cmd, args, "gemini-4-carbon", None);
        acp.reset_session(Some("HANDOFF".into()));
        let (tx, _rx) = mpsc::unbounded_channel();

        let start = std::time::Instant::now();
        let err = acp
            .prompt_cancellable(&physics, "HANG", &tx, cancel_after(200))
            .await
            .unwrap_err();
        let elapsed = start.elapsed();
        assert!(crate::agent::is_turn_cancelled(&err), "{err:#}");
        assert_eq!(crate::agent::TurnCancelled::cancelled_partial_text(&err), Some("working"));
        assert!(elapsed >= CANCEL_GRACE, "{elapsed:?}");
        assert!(elapsed < CANCEL_GRACE + Duration::from_secs(3), "{elapsed:?}");
        assert!(logged(&log).iter().any(|m| m["method"] == "session/cancel"));
        assert!(!acp.is_session_live(), "stuck agent must be dropped");
        assert!(!acp.has_pending_handoff(), "caller reseeds after a cancel");

        // The next turn transparently respawns a fresh process + session.
        let turn = acp.prompt(&physics, "after", &tx).await.unwrap();
        assert_eq!(turn.text, "Hello world");
        assert_eq!(logged(&log).iter().filter(|m| m["method"] == "initialize").count(), 2);
    }

    #[tokio::test]
    async fn mock_agent_full_protocol_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, dir.path().join("store"), false).await.unwrap();
        let (cmd, args, log) = mock_agent(dir.path());
        let mut acp = AcpClient::new(&cmd, args, "gemini-4-neon", Some("medium".into()));
        acp.set_instructions(Some("RULES".into()));
        acp.reset_session(Some("HANDOFF".into()));
        let (tx, mut rx) = mpsc::unbounded_channel();

        let turn = acp.prompt(&physics, "first", &tx).await.unwrap();
        assert_eq!(turn.text, "Hello world");
        assert_eq!(turn.stop_reason.as_deref(), Some("end_turn"));
        assert_eq!((turn.context_used, turn.context_size), (Some(1234), Some(200000)));
        let u = turn.usage.as_ref().unwrap();
        assert_eq!((u.input_tokens, u.output_tokens, u.cached_tokens), (1000, 20, 800));
        assert_eq!(
            turn.tool_calls,
            vec![
                AcpToolCall {
                    id: "t1".into(),
                    name: "execute".into(),
                    title: "Run ls".into(),
                    status: "completed".into(),
                    input: "{\n  \"command\": \"ls\"\n}".into(),
                    output: "a.txt".into(),
                },
                AcpToolCall {
                    id: "t2".into(),
                    name: "edit".into(),
                    title: "Edit b.rs".into(),
                    status: "failed".into(),
                    input: String::new(),
                    output: "denied".into(),
                },
            ]
        );
        assert_eq!(turn.thinking, "hmm");
        assert_eq!(turn.transcript(), "Hello world\n\n[ACP tool calls]\n- Run ls (completed)\n- Edit b.rs (failed)");

        let events = drain(&mut rx);
        assert!(matches!(&events[0], AgentEvent::ThinkingDelta(t) if t == "hmm"));
        assert!(matches!(&events[1], AgentEvent::TextDelta(t) if t == "Hello "));
        assert!(matches!(&events[2], AgentEvent::ToolStart { id, name, summary, input }
            if id == "t1" && name == "execute" && summary == "Run ls" && input["command"] == "ls"));
        assert!(matches!(&events[3], AgentEvent::ToolDone { id, is_error: false, output, .. }
            if id == "t1" && output == "a.txt"));
        assert!(matches!(&events[4], AgentEvent::ToolStart { id, .. } if id == "t2"));
        assert!(matches!(&events[5], AgentEvent::ToolDone { id, is_error: true, output, .. }
            if id == "t2" && output == "denied"));
        assert!(matches!(
            &events[6],
            AgentEvent::ContextUsage {
                used: 1234,
                size: Some(200_000)
            }
        ));
        assert!(matches!(&events[7], AgentEvent::TextDelta(t) if t == "world"));
        assert!(matches!(&events[8], AgentEvent::Usage(u) if u.cached_tokens == 800));
        assert!(matches!(
            &events[9],
            AgentEvent::ContextUsage {
                used: 1234,
                size: Some(200_000)
            }
        ));
        assert_eq!(events.len(), 10);

        let msgs = logged(&log);
        assert_eq!(msgs[0]["method"], "initialize");
        assert_eq!(msgs[0]["params"]["protocolVersion"], 1);
        assert_eq!(msgs[0]["params"]["clientInfo"]["name"], "zoe");
        assert_eq!(msgs[1]["method"], "session/new");
        assert_eq!(msgs[1]["params"]["cwd"], physics.workdir().to_string_lossy().as_ref());
        // Only the model differs from the server's current values.
        assert_eq!(msgs[2]["method"], "session/set_config_option");
        assert_eq!((&msgs[2]["params"]["configId"], &msgs[2]["params"]["value"]), (&json!("model"), &json!("gemini-4-neon")));
        assert_eq!(msgs[3]["method"], "session/prompt");
        assert_eq!(msgs[3]["params"]["sessionId"], "s1");
        assert_eq!(msgs[3]["params"]["prompt"][0]["text"], "RULES\n\n---\n\nHANDOFF\n\n---\n\nfirst");
        assert_eq!(msgs[4]["id"], 900);
        assert_eq!(msgs[4]["result"]["outcome"], json!({"outcome": "selected", "optionId": "yes"}));
        assert_eq!((&msgs[5]["id"], &msgs[5]["error"]["code"]), (&json!(901), &json!(-32601)));

        // Same session: no handoff or instructions; effort change is pushed live and an
        // unsupported value is tolerated.
        assert!(acp.available_efforts().is_empty(), "session/new listed no thought levels");
        acp.set_effort(Some("high".into())).await.unwrap();
        assert_eq!(acp.available_efforts(), ["low", "high", "xhigh"], "learned from set_config_option");
        acp.set_effort(Some("max".into())).await.unwrap();
        assert_eq!(acp.reasoning_effort(), Some("max"));
        assert_eq!(acp.available_efforts(), ["low", "high", "xhigh"], "a rejected option keeps the list");
        acp.prompt(&physics, "second", &tx).await.unwrap();
        let msgs = logged(&log);
        let n = msgs.len();
        assert_eq!(msgs[n - 5]["params"], json!({"sessionId": "s1", "configId": "thought_level", "value": "high"}));
        assert_eq!(msgs[n - 4]["params"]["value"], "max");
        assert_eq!(msgs[n - 3]["params"]["prompt"][0]["text"], "second");

        // reset_session: fresh session/new on the same process, handoff prepended once.
        acp.reset_session(Some("BRIEF".into()));
        acp.prompt(&physics, "third", &tx).await.unwrap();
        acp.prompt(&physics, "fourth", &tx).await.unwrap();
        let prompts: Vec<_> = logged(&log)
            .into_iter()
            .filter(|m| m["method"] == "session/prompt")
            .map(|m| (m["params"]["sessionId"].clone(), m["params"]["prompt"][0]["text"].clone()))
            .collect();
        assert_eq!(prompts[2], (json!("s2"), json!("RULES\n\n---\n\nBRIEF\n\n---\n\nthird")));
        assert_eq!(prompts[3], (json!("s2"), json!("fourth")));
        // The fresh session re-announces the known efforts to the TUI.
        assert!(drain(&mut rx).iter().any(|e| matches!(e, AgentEvent::AvailableEfforts(l) if l.len() == 3)));
        assert_eq!(logged(&log).iter().filter(|m| m["method"] == "initialize").count(), 1);

        // A crash surfaces stderr and the next prompt respawns a clean process + session.
        let err = acp.prompt(&physics, "CRASH", &tx).await.unwrap_err();
        assert!(format!("{err:#}").contains("ACP agent exited"), "{err:#}");
        assert!(!acp.is_session_live());
        acp.reset_session(Some("RESUMED".into()));
        let turn = acp.prompt(&physics, "after", &tx).await.unwrap();
        assert_eq!(turn.text, "Hello world");
        let msgs = logged(&log);
        assert_eq!(msgs.iter().filter(|m| m["method"] == "initialize").count(), 2);
        let last_prompt = msgs.iter().rev().find(|m| m["method"] == "session/prompt").unwrap();
        assert_eq!(last_prompt["params"]["sessionId"], "s1", "new process numbers sessions anew");
        assert_eq!(last_prompt["params"]["prompt"][0]["text"], "RULES\n\n---\n\nRESUMED\n\n---\n\nafter");
        acp.shutdown();
        assert!(!acp.is_session_live());
    }

    /// Prompt once on a client queued to resume `remote-9`; returns it, its log and the prompt.
    async fn prompt_with_resume(
        dir: &std::path::Path,
        mode: Option<&str>,
        model: &str,
    ) -> (AcpClient, std::path::PathBuf, Value) {
        let workdir = dir.join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, dir.join("store"), false).await.unwrap();
        let (cmd, args, log) = match mode {
            Some(m) => mock_resumable_agent(dir, m),
            None => mock_agent(dir),
        };
        let mut acp = AcpClient::new(&cmd, args, model, Some("medium".into()));
        acp.set_instructions(Some("RULES".into()));
        acp.set_resume_session_id(Some("remote-9".into()));
        acp.set_fallback_handoff(Some("HANDOFF".into()));
        let (tx, _rx) = mpsc::unbounded_channel();
        acp.prompt(&physics, "go", &tx).await.unwrap();
        assert!(!acp.has_pending_handoff(), "handoff is consumed or obsolete");
        let msgs = logged(&log);
        let prompt = msgs.iter().find(|m| m["method"] == "session/prompt").unwrap()["params"].clone();
        if let Some(r) = msgs.iter().find(|m| m["method"] == "session/resume") {
            let cwd = physics.workdir().to_string_lossy();
            assert_eq!(r["params"], json!({"sessionId": "remote-9", "cwd": cwd, "mcpServers": []}));
        }
        (acp, log, prompt)
    }

    #[tokio::test]
    async fn resume_reattaches_and_sends_the_bare_prompt() {
        for mode in ["ok", "ok-snake"] {
            let dir = tempfile::tempdir().unwrap();
            let (acp, log, prompt) = prompt_with_resume(dir.path(), Some(mode), "gemini-4-neon").await;
            assert_eq!(prompt["prompt"][0]["text"], "go", "{mode}");
            assert_eq!(prompt["sessionId"], "remote-9", "{mode}");
            assert_eq!(acp.session_id(), Some("remote-9"), "{mode}");
            // Config is synced exactly like after `session/new`.
            assert_eq!(acp.available_efforts(), ["low", "medium"], "{mode}");
            assert_eq!(
                methods(&log),
                ["initialize", "session/resume", "session/set_config_option", "session/prompt"],
                "{mode}"
            );
        }
    }

    #[tokio::test]
    async fn failed_resume_falls_back_to_a_seeded_new_session() {
        for (mode, setup) in [
            ("fail", &["initialize", "session/resume", "session/new", "session/prompt"][..]),
            ("crash", &["initialize", "session/resume", "initialize", "session/new", "session/prompt"][..]),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let (acp, log, prompt) = prompt_with_resume(dir.path(), Some(mode), "gemini-4-carbon").await;
            assert_eq!(prompt["prompt"][0]["text"], "RULES\n\n---\n\nHANDOFF\n\n---\n\ngo", "{mode}");
            assert_eq!(acp.session_id(), Some("s1"), "{mode}");
            assert_eq!(methods(&log), setup, "{mode}");
        }
    }

    #[tokio::test]
    async fn resume_is_skipped_when_the_agent_does_not_advertise_it() {
        let dir = tempfile::tempdir().unwrap();
        let (_acp, log, prompt) = prompt_with_resume(dir.path(), None, "gemini-4-carbon").await;
        assert_eq!(prompt["prompt"][0]["text"], "RULES\n\n---\n\nHANDOFF\n\n---\n\ngo");
        assert_eq!(methods(&log), ["initialize", "session/new", "session/prompt"]);
    }

    #[tokio::test]
    async fn hibernate_kills_the_subprocess_and_queues_resume_with_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let workdir = dir.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let physics = PhysicsRuntime::start(&workdir, dir.path().join("store"), false).await.unwrap();
        let (cmd, args, log) = mock_resumable_agent(dir.path(), "ok");
        let mut acp = AcpClient::new(&cmd, args, "gemini-4-carbon", None);
        assert!(!acp.has_live_subprocess());
        assert!(!acp.hibernate(Some("ctx".into())), "nothing to hibernate before spawn");
        assert!(!acp.has_pending_handoff());

        let (tx, _rx) = mpsc::unbounded_channel();
        acp.prompt(&physics, "go", &tx).await.unwrap();
        assert_eq!(acp.session_id(), Some("s1"));
        assert!(acp.has_live_subprocess());
        acp.account_fingerprint = Some("fp".into());

        assert!(acp.hibernate(Some("HISTORY".into())));
        assert!(acp.conn.is_none(), "subprocess group dropped");
        assert!(!acp.has_live_subprocess());
        assert_eq!(acp.session_id(), None);
        assert_eq!(acp.resume_session_id.as_deref(), Some("s1"));
        assert_eq!(acp.pending_handoff.as_deref(), Some("HISTORY"));
        assert_eq!(acp.account_fingerprint(), Some("fp"), "fingerprint untouched");
        assert!(!acp.hibernate(Some("other".into())), "already hibernated");
        assert_eq!(acp.pending_handoff.as_deref(), Some("HISTORY"));

        // The next prompt respawns and reattaches the same remote session with the bare text.
        acp.prompt(&physics, "again", &tx).await.unwrap();
        assert_eq!(acp.session_id(), Some("s1"));
        assert!(!acp.has_pending_handoff());
        let msgs = logged(&log);
        let last = msgs.iter().rev().find(|m| m["method"] == "session/prompt").unwrap();
        assert_eq!(last["params"]["prompt"][0]["text"], "again");
        assert_eq!(
            methods(&log),
            ["initialize", "session/new", "session/prompt", "initialize", "session/resume",
             "session/prompt"]
        );
    }

    #[test]
    fn reset_and_shutdown_drop_a_queued_resume_but_fallback_handoff_keeps_it() {
        let mut acp = AcpClient::new("agy", vec!["acp".into()], "m", None);
        acp.set_resume_session_id(Some("r".into()));
        acp.set_fallback_handoff(Some("ctx".into()));
        assert_eq!(acp.resume_session_id.as_deref(), Some("r"));
        acp.reset_session(None);
        assert_eq!(acp.resume_session_id, None);
        acp.set_resume_session_id(Some("r".into()));
        acp.shutdown();
        assert_eq!(acp.resume_session_id, None);

        let joined = AcpClient::new("agy", vec!["a b".into()], "m", None);
        let split = AcpClient::new("agy", vec!["a".into(), "b".into()], "m", None);
        assert_ne!(joined.agent_key(), split.agent_key());
        assert_eq!(acp.agent_key(), r#"["agy",["acp"]]"#);
    }

    #[test]
    fn parse_thought_level_options_supports_all_entry_shapes() {
        let opts = json!([
            {"id": "model", "options": [{"value": "m1"}]},
            {"id": "thought_level", "currentValue": "low",
             "options": [{"value": "low", "name": "Low"}, {"id": "medium"}, "high", " ", {"value": "low"}, 7]}
        ]);
        assert_eq!(
            parse_thought_level_options(&opts),
            Some(vec!["low".to_string(), "medium".into(), "high".into()])
        );
        assert_eq!(parse_thought_level_options(&json!([{"id": "thought_level", "options": []}])), None);
        assert_eq!(parse_thought_level_options(&json!([{"id": "model", "options": ["a"]}])), None);
        assert_eq!(parse_thought_level_options(&Value::Null), None);
    }

    #[test]
    fn account_fingerprint_is_deterministic_trimmed_and_none_when_absent() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("credential-user-scope");
        assert_eq!(read_account_fingerprint(&p), None, "missing");
        std::fs::write(&p, "  \n\t ").unwrap();
        assert_eq!(read_account_fingerprint(&p), None, "blank");
        std::fs::write(&p, "user-a@example").unwrap();
        let a = read_account_fingerprint(&p).unwrap();
        assert_eq!(a.len(), 6);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert!(!a.contains("user"), "raw scope must not leak");
        std::fs::write(&p, "\n user-a@example \n").unwrap();
        assert_eq!(read_account_fingerprint(&p).as_deref(), Some(a.as_str()), "trimmed");
        std::fs::write(&p, "user-b@example").unwrap();
        assert_ne!(read_account_fingerprint(&p).unwrap(), a);
        // Pinned to the published FNV-1a 64 test vector for "a".
        std::fs::write(&p, "a").unwrap();
        let h: u64 = 0xaf63_dc4c_8601_ec8c;
        assert_eq!(read_account_fingerprint(&p).unwrap(), format!("{:06x}", (h ^ (h >> 32)) & 0x00ff_ffff));
    }

    #[test]
    fn check_account_change_reports_transitions_and_drops_the_session() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("credential-user-scope");
        std::fs::write(&p, "scope-a").unwrap();
        let mut acp = AcpClient::new("/opt/bin/agy", vec!["acp".into()], "m", None);
        acp.set_account_scope_path_for_test(Some(p.clone()));
        let a = acp.account_fingerprint().unwrap().to_string();
        assert_eq!(acp.check_account_change(), None, "unchanged");

        acp.session_id = Some("s1".into());
        acp.set_resume_session_id(Some("r1".into()));
        std::fs::write(&p, "scope-b").unwrap();
        let b = read_account_fingerprint(&p).unwrap();
        assert_eq!(acp.check_account_change(), Some(AcpAccountChange::Switched { old: a, new: b.clone() }));
        assert_eq!(acp.session_id(), None);
        assert_eq!(acp.resume_session_id, None);
        assert_eq!(acp.account_fingerprint(), Some(b.as_str()));
        assert_eq!(acp.check_account_change(), None, "change is reported once");

        std::fs::remove_file(&p).unwrap();
        assert_eq!(acp.check_account_change(), Some(AcpAccountChange::LoggedOut { old: b }));
        assert_eq!(acp.account_fingerprint(), None);
        assert_eq!(acp.check_account_change(), None);

        std::fs::write(&p, "scope-c\n").unwrap();
        let c = read_account_fingerprint(&p).unwrap();
        assert_eq!(acp.check_account_change(), Some(AcpAccountChange::SignedIn { new: c }));
    }

    #[test]
    fn non_agy_agents_never_watch_the_account() {
        assert!(is_agy_command("agy"));
        assert!(is_agy_command("/usr/local/bin/agy"));
        assert!(!is_agy_command("python3"));
        assert!(!is_agy_command("agy-wrapper"));
        let mut acp = AcpClient::new("python3", vec!["mock.py".into()], "m", None);
        assert_eq!(acp.account_scope_path, None);
        assert_eq!(acp.account_fingerprint(), None);
        acp.set_resume_session_id(Some("r".into()));
        assert_eq!(acp.check_account_change(), None);
        assert_eq!(acp.resume_session_id.as_deref(), Some("r"), "untouched");
    }
}
