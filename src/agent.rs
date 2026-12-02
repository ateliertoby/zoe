use crate::physics::PhysicsRuntime;
use crate::provider::{CompletionRequest, LlmProvider, StreamEvent, Usage};
use crate::session::{ContentBlock, Message, Role, Session};
use crate::tools::{execute_tool, summarize_call, tool_definitions};
use anyhow::Result;
use serde_json::Value;
use std::path::PathBuf;
use tokio::sync::mpsc;

const MAX_TOOL_ROUNDS: usize = 50;

/// Events streamed by `Agent::send_turn` for any frontend (CLI, headless, or M3 TUI).
#[derive(Debug, Clone)]
pub enum AgentEvent {
    ThinkingDelta(String),
    TextDelta(String),
    ToolStart {
        id: String,
        name: String,
        summary: String,
        input: Value,
    },
    ToolDone {
        id: String,
        name: String,
        is_error: bool,
        output: String,
        snapshot_step: Option<usize>,
        diff_summary: Option<String>,
    },
    Usage(Usage),
    QuotaInfo(String),
    TurnFinished,
}

pub struct Agent {
    workdir: PathBuf,
    provider: Box<dyn LlmProvider>,
    session: Session,
    physics: PhysicsRuntime,
    system_prompt: String,
}

impl Agent {
    pub fn new(
        workdir: PathBuf,
        provider: Box<dyn LlmProvider>,
        session: Session,
        physics: PhysicsRuntime,
    ) -> Self {
        let system_prompt = build_system_prompt(&workdir);
        Self {
            workdir,
            provider,
            session,
            physics,
            system_prompt,
        }
    }

    pub fn model_name(&self) -> &str {
        self.provider.model_name()
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    pub fn physics(&self) -> &PhysicsRuntime {
        &self.physics
    }

    pub fn physics_mut(&mut self) -> &mut PhysicsRuntime {
        &mut self.physics
    }

    /// Run one full user turn (including multi-round tool calls) and emit events to `events`.
    pub async fn send_turn(
        &mut self,
        user_prompt: &str,
        events: mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<()> {
        self.session.push(Message::user_text(user_prompt))?;
        let tools = tool_definitions();

        for _round in 0..MAX_TOOL_ROUNDS {
            let (tx, mut rx) = mpsc::unbounded_channel::<StreamEvent>();
            let req = CompletionRequest {
                system: &self.system_prompt,
                messages: self.session.messages(),
                tools: &tools,
                session_id: self.session.id(),
            };

            let events_fwd = events.clone();
            let collector = tokio::spawn(async move {
                let mut thinking = String::new();
                let mut thinking_sig: Option<String> = None;
                let mut reasoning_items: Vec<(String, Vec<Value>)> = Vec::new();
                let mut text = String::new();
                let mut tool_calls: Vec<(String, String, Value, Option<Value>)> = Vec::new();

                while let Some(ev) = rx.recv().await {
                    match ev {
                        StreamEvent::ThinkingDelta(d) => {
                            thinking.push_str(&d);
                            let _ = events_fwd.send(AgentEvent::ThinkingDelta(d));
                        }
                        StreamEvent::ThinkingSignature(s) => {
                            thinking_sig
                                .get_or_insert_with(String::new)
                                .push_str(&s);
                        }
                        StreamEvent::ReasoningItem {
                            encrypted_content,
                            summary,
                        } => {
                            reasoning_items.push((encrypted_content, summary));
                        }
                        StreamEvent::TextDelta(d) => {
                            text.push_str(&d);
                            let _ = events_fwd.send(AgentEvent::TextDelta(d));
                        }
                        StreamEvent::ToolCall {
                            id,
                            name,
                            input,
                            extra_content,
                        } => {
                            tool_calls.push((id, name, input, extra_content));
                        }
                        StreamEvent::Usage(u) => {
                            let _ = events_fwd.send(AgentEvent::Usage(u));
                        }
                        StreamEvent::QuotaInfo(q) => {
                            let _ = events_fwd.send(AgentEvent::QuotaInfo(q));
                        }
                    }
                }
                (thinking, thinking_sig, reasoning_items, text, tool_calls)
            });

            self.provider.stream(req, tx).await?;
            let (thinking, thinking_sig, reasoning_items, text, tool_calls) = collector.await?;

            // Assemble and persist the assistant message.
            let mut assistant_blocks = Vec::new();
            if !thinking.is_empty() {
                assistant_blocks.push(ContentBlock::Thinking {
                    text: thinking,
                    signature: thinking_sig,
                });
            }
            // Codex encrypted reasoning items must stay ahead of output/function_call items.
            for (encrypted_content, summary) in reasoning_items {
                assistant_blocks.push(ContentBlock::ReasoningItem {
                    encrypted_content,
                    summary,
                });
            }
            if !text.is_empty() {
                assistant_blocks.push(ContentBlock::Text { text });
            }
            for (id, name, input, extra_content) in &tool_calls {
                assistant_blocks.push(ContentBlock::ToolUse {
                    id: id.clone(),
                    name: name.clone(),
                    input: input.clone(),
                    extra_content: extra_content.clone(),
                });
            }
            if !assistant_blocks.is_empty() {
                self.session.push(Message {
                    role: Role::Assistant,
                    content: assistant_blocks,
                })?;
            }

            if tool_calls.is_empty() {
                break;
            }

            // Execute tool calls sequentially so each mutation maps to a distinct APFS snapshot step.
            let mut result_blocks = Vec::new();
            for (id, name, input, _extra) in tool_calls {
                let summary = summarize_call(&name, &input);
                let _ = events.send(AgentEvent::ToolStart {
                    id: id.clone(),
                    name: name.clone(),
                    summary,
                    input: input.clone(),
                });

                let exec = execute_tool(&name, &input, &self.workdir, &mut self.physics).await;
                let _ = events.send(AgentEvent::ToolDone {
                    id: id.clone(),
                    name: name.clone(),
                    is_error: exec.is_error,
                    output: exec.content.clone(),
                    snapshot_step: exec.snapshot_step,
                    diff_summary: exec.diff_summary,
                });

                result_blocks.push(ContentBlock::ToolResult {
                    tool_use_id: id,
                    name,
                    content: exec.content,
                    is_error: exec.is_error,
                    snapshot_step: exec.snapshot_step,
                });
                result_blocks.extend(exec.extra_blocks);
            }

            self.session.push(Message {
                role: Role::User,
                content: result_blocks,
            })?;
        }

        let _ = events.send(AgentEvent::TurnFinished);
        Ok(())
    }
}

fn build_system_prompt(workdir: &PathBuf) -> String {
    format!(
        "You are a capable coding agent working inside the user's machine.\n\
         Working directory: {}\n\n\
         Tools:\n\
         - Bash: primary tool for shell commands, git, builds, tests, search (`rg`, `fd`, `git ls-files`).\n\
         - Read: read text files with line numbers.\n\
         - Edit: surgically edit files (or pass empty old_string to create/overwrite).\n\
         - View: inspect images (PNG, JPEG, GIF, WebP).\n\n\
         Safety net:\n\
         - Every Bash command and Edit is automatically snapshotted on disk (CoW) so local changes are always reversible.\n\
         - Outbound GET/fetch requests pass freely; irreversible outbound requests (POST/PUT/PATCH/DELETE/git push) pause for operator approval.\n\
         - Work naturally, verify your changes with real builds/tests, and be concise.",
        workdir.display()
    )
}
