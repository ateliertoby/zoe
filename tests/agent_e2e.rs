use anyhow::Result;
use async_trait::async_trait;
use serde_json::json;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tempfile::TempDir;
use tokio::sync::mpsc;
use zoe::agent::{Agent, AgentEvent};
use zoe::physics::PhysicsRuntime;
use zoe::physics::proxy::{ApprovalCallback, Decision};
use zoe::provider::{CompletionRequest, LlmProvider, StreamEvent, Usage};
use zoe::session::Session;

struct MockProvider {
    round: AtomicUsize,
}

#[async_trait]
impl LlmProvider for MockProvider {
    fn model_name(&self) -> &str {
        "mock-reasoner"
    }

    async fn stream(
        &self,
        req: CompletionRequest<'_>,
        tx: mpsc::UnboundedSender<StreamEvent>,
    ) -> Result<()> {
        let r = self.round.fetch_add(1, Ordering::SeqCst);
        match r {
            0 => {
                let _ = tx.send(StreamEvent::ThinkingDelta("I will create hello.txt".into()));
                let _ = tx.send(StreamEvent::ToolCall {
                    id: "call_1".into(),
                    name: "Edit".into(),
                    input: json!({
                        "path": "hello.txt",
                        "old_string": "",
                        "new_string": "hello from zoe\n"
                    }),
                    extra_content: Some(json!({"google": {"thought_signature": "sig-e2e"}})),
                });
            }
            1 => {
                let _ = tx.send(StreamEvent::ToolCall {
                    id: "call_2".into(),
                    name: "Read".into(),
                    input: json!({ "path": "hello.txt" }),
                    extra_content: None,
                });
            }
            _ => {
                // Verify tool result reached the model in conversation history
                let saw_hello = req
                    .messages
                    .iter()
                    .any(|m| format!("{m:?}").contains("hello from zoe"));
                assert!(saw_hello, "expected Read tool result in history");
                let _ = tx.send(StreamEvent::TextDelta("All done! Created and verified hello.txt.".into()));
                let _ = tx.send(StreamEvent::Usage(Usage {
                    input_tokens: 100,
                    output_tokens: 20,
                    cached_tokens: 50,
                }));
            }
        }
        Ok(())
    }
}

#[tokio::test]
async fn agent_loop_edit_read_snapshot_rewind_and_jsonl_session() {
    let tmp = TempDir::new().unwrap();
    let work = tmp.path().join("work");
    let store = tmp.path().join("store");
    let sessions = tmp.path().join("sessions");
    std::fs::create_dir_all(&work).unwrap();

    let approver: ApprovalCallback = Arc::new(|_| Box::pin(async { Decision::Deny }));
    let physics = PhysicsRuntime::start(&work, &store, false, approver)
        .await
        .unwrap();
    let session = Session::create(&sessions, &work, "mock-reasoner").unwrap();
    let session_path = session.path().to_path_buf();
    let provider = Box::new(MockProvider {
        round: AtomicUsize::new(0),
    });

    let mut agent = Agent::new(work.clone(), provider, session, physics);
    let (tx, mut rx) = mpsc::unbounded_channel();
    agent.send_turn("create hello.txt and check it", tx).await.unwrap();

    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }

    assert!(events.iter().any(|e| matches!(e, AgentEvent::ThinkingDelta(_))));
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ToolDone { name, snapshot_step: Some(1), .. } if name == "Edit")));
    assert!(events.iter().any(|e| matches!(e, AgentEvent::TextDelta(t) if t.contains("All done!"))));
    assert!(events.iter().any(|e| matches!(e, AgentEvent::TurnFinished)));

    // File exists on disk
    assert_eq!(std::fs::read_to_string(work.join("hello.txt")).unwrap(), "hello from zoe\n");

    // Rewind to baseline step 0 -> hello.txt is cleanly gone!
    agent.physics_mut().snapshots_mut().rewind(0).unwrap();
    assert!(!work.join("hello.txt").exists());

    // Reopening JSONL session restores full conversation (user + 3 assistant + 2 tool-result = 6 msgs)
    let reopened = Session::open(&session_path).unwrap();
    assert_eq!(reopened.messages().len(), 6);
    assert!(
        format!("{:?}", reopened.messages()).contains("sig-e2e"),
        "expected Gemini extra_content to survive JSONL session reload"
    );
}
