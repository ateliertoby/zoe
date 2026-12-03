use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
    },
    Thinking {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    /// Opaque encrypted reasoning item returned by Codex Responses API; must be echoed back
    /// ahead of the assistant output/function_call items it produced.
    ReasoningItem {
        encrypted_content: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        summary: Vec<serde_json::Value>,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
        /// Provider-opaque call metadata (e.g. Gemini thought_signature on OpenAI-compat route).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        extra_content: Option<serde_json::Value>,
    },
    ToolResult {
        tool_use_id: String,
        name: String,
        content: String,
        #[serde(default)]
        is_error: bool,
        /// Linked APFS snapshot step recorded after this tool ran (if any).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        snapshot_step: Option<usize>,
    },
    Image {
        media_type: String,
        base64_data: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source_path: Option<String>,
    },
    /// Tool call executed internally by an ACP subprocess (stored structurally for TUI
    /// resume, history, and brief snapshots; omitted from direct-API tool_use arrays).
    AcpTool {
        id: String,
        name: String,
        summary: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        input: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        output: String,
        #[serde(default)]
        is_error: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentBlock>,
}

impl Message {
    pub fn user_text(text: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::Text { text: text.into() }],
        }
    }

    pub fn text_summary(&self) -> String {
        self.content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Header of the user message that carries the seamless `/clear` handoff (`.zoe/brief.md`,
/// a pointer to `.zoe/history.md`, and the verbatim recent conversation tail).
pub const CLEAR_BRIEF_HEADER: &str =
    "[Project brief (.zoe/brief.md) + recent conversation — seamless context reset]";

/// Header of the user message that carries a `/compact` summary.
pub const COMPACT_SUMMARY_HEADER: &str = "[Compacted conversation summary]";

/// Kind of context boundary appended by `/clear` or `/compact`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryKind {
    Clear,
    Compact,
}

/// One item of the continuous, human-visible session timeline (messages + context boundaries).
#[derive(Debug, Clone, PartialEq)]
pub enum TimelineEntry {
    Message(Message),
    Boundary {
        kind: BoundaryKind,
        summary: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq)]
struct Boundary {
    /// Number of messages that precede this boundary in the active timeline.
    at: usize,
    kind: BoundaryKind,
    summary: Option<String>,
}

/// Last active track/model/effort recorded in a session so `--resume` restores the same
/// backend without requiring the operator to re-run `/model` or `/effort`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionModelState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SessionEntry {
    Meta {
        id: String,
        workdir: PathBuf,
        model: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        profile: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_effort: Option<String>,
        created_unix_ms: u64,
    },
    ModelChange {
        ts_unix_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        profile: Option<String>,
        model: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_effort: Option<String>,
    },
    Message {
        ts_unix_ms: u64,
        message: Message,
    },
    Rewind {
        ts_unix_ms: u64,
        keep_messages: usize,
        snapshot_step: usize,
    },
    /// Context boundary: the model only sees messages after the latest boundary
    /// (prefixed by `summary` for compaction). The full timeline is kept on disk.
    /// The field is `boundary` because `kind` is already the serde tag.
    ContextBoundary {
        ts_unix_ms: u64,
        boundary: BoundaryKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
    },
}

#[derive(Debug, Clone)]
pub struct SessionSummary {
    pub id: String,
    pub path: PathBuf,
    pub model: String,
    pub message_count: usize,
    pub created_unix_ms: u64,
    pub updated_unix_ms: u64,
    pub first_prompt: String,
}

/// Append-only JSONL conversation log. History is never rewritten; rewinds append a marker.
pub struct Session {
    id: String,
    path: PathBuf,
    messages: Vec<Message>,
    boundaries: Vec<Boundary>,
    last_model: Option<SessionModelState>,
}

impl Session {
    pub fn create(sessions_dir: &Path, workdir: &Path, model: &str) -> Result<Self> {
        Self::create_with_model(sessions_dir, workdir, None, model, None)
    }

    pub fn create_with_model(
        sessions_dir: &Path,
        workdir: &Path,
        profile: Option<String>,
        model: &str,
        reasoning_effort: Option<String>,
    ) -> Result<Self> {
        fs::create_dir_all(sessions_dir)?;
        let now = now_unix_ms();
        let id = format!("s-{now}-{}", std::process::id());
        let path = sessions_dir.join(format!("{id}.jsonl"));
        let last_model = Some(SessionModelState {
            profile: profile.clone(),
            model: model.to_string(),
            reasoning_effort: reasoning_effort.clone(),
        });
        let session = Self {
            id: id.clone(),
            path,
            messages: Vec::new(),
            boundaries: Vec::new(),
            last_model,
        };
        session.append_entry(&SessionEntry::Meta {
            id,
            workdir: workdir.to_path_buf(),
            model: model.to_string(),
            profile,
            reasoning_effort,
            created_unix_ms: now,
        })?;
        Ok(session)
    }

    /// In-memory session that never writes a `.jsonl` file (used for one-shot `zoe ask`
    /// invocations so throwaway CLI prompts never hijack `--resume latest`).
    pub fn create_ephemeral(model: &str) -> Self {
        let now = now_unix_ms();
        Self {
            id: format!("ephemeral-{now}-{}", std::process::id()),
            path: PathBuf::new(),
            messages: Vec::new(),
            boundaries: Vec::new(),
            last_model: Some(SessionModelState {
                profile: None,
                model: model.to_string(),
                reasoning_effort: None,
            }),
        }
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = fs::File::open(&path)
            .with_context(|| format!("open session {}", path.display()))?;
        let reader = BufReader::new(file);
        let mut id = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let mut messages = Vec::new();
        let mut boundaries = Vec::new();
        let mut last_model = None;

        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let entry: SessionEntry = serde_json::from_str(&line)
                .with_context(|| format!("parse session line in {}", path.display()))?;
            match entry {
                SessionEntry::Meta {
                    id: meta_id,
                    model,
                    profile,
                    reasoning_effort,
                    ..
                } => {
                    id = meta_id;
                    if !model.is_empty() || profile.is_some() {
                        last_model = Some(SessionModelState {
                            profile,
                            model,
                            reasoning_effort,
                        });
                    }
                }
                SessionEntry::ModelChange {
                    profile,
                    model,
                    reasoning_effort,
                    ..
                } => {
                    last_model = Some(SessionModelState {
                        profile,
                        model,
                        reasoning_effort,
                    });
                }
                SessionEntry::Message { message, .. } => messages.push(message),
                SessionEntry::Rewind { keep_messages, .. } => {
                    messages.truncate(keep_messages);
                    truncate_boundaries(&mut boundaries, keep_messages);
                }
                SessionEntry::ContextBoundary {
                    boundary, summary, ..
                } => boundaries.push(Boundary {
                    at: messages.len(),
                    kind: boundary,
                    summary,
                }),
            }
        }

        Ok(Self {
            id,
            path,
            messages,
            boundaries,
            last_model,
        })
    }

    pub fn last_model(&self) -> Option<&SessionModelState> {
        self.last_model.as_ref()
    }

    pub fn record_model_change(
        &mut self,
        profile: Option<String>,
        model: String,
        reasoning_effort: Option<String>,
    ) -> Result<()> {
        let state = SessionModelState {
            profile: profile.clone(),
            model: model.clone(),
            reasoning_effort: reasoning_effort.clone(),
        };
        self.append_entry(&SessionEntry::ModelChange {
            ts_unix_ms: now_unix_ms(),
            profile,
            model,
            reasoning_effort,
        })?;
        self.last_model = Some(state);
        Ok(())
    }

    pub fn open_latest(sessions_dir: &Path) -> Result<Option<Self>> {
        let list = Self::list(sessions_dir)?;
        if list.is_empty() {
            return Ok(None);
        }
        // Prefer the most-recently-updated session that actually has messages so an accidental
        // open-and-quit never hijacks `--resume latest`.
        let chosen = list
            .iter()
            .find(|s| s.message_count > 0)
            .unwrap_or(&list[0]);
        Ok(Some(Self::open(&chosen.path)?))
    }

    pub fn list(sessions_dir: &Path) -> Result<Vec<SessionSummary>> {
        if !sessions_dir.exists() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for entry in fs::read_dir(sessions_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("jsonl") {
                continue;
            }
            let Ok(file) = fs::File::open(&path) else {
                continue;
            };
            let mtime_ms = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as u64);
            let mut id = path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let mut model = String::new();
            let mut created_unix_ms = 0u64;
            let mut msgs: Vec<Message> = Vec::new();
            for line in BufReader::new(file).lines().map_while(Result::ok) {
                if let Ok(ev) = serde_json::from_str::<SessionEntry>(&line) {
                    match ev {
                        SessionEntry::Meta {
                            id: mid,
                            model: m,
                            created_unix_ms: ts,
                            ..
                        } => {
                            id = mid;
                            model = m;
                            created_unix_ms = ts;
                        }
                        SessionEntry::ModelChange { model: m, .. } => model = m,
                        SessionEntry::Message { message, .. } => msgs.push(message),
                        SessionEntry::Rewind { keep_messages, .. } => msgs.truncate(keep_messages),
                        SessionEntry::ContextBoundary { .. } => {}
                    }
                }
            }
            let first_prompt = msgs
                .iter()
                .find(|m| m.role == Role::User)
                .map(|m| m.text_summary().chars().take(60).collect())
                .unwrap_or_default();
            out.push(SessionSummary {
                id,
                path,
                model,
                message_count: msgs.len(),
                created_unix_ms,
                updated_unix_ms: mtime_ms.unwrap_or(created_unix_ms),
                first_prompt,
            });
        }
        out.sort_by(|a, b| {
            (b.updated_unix_ms, b.created_unix_ms).cmp(&(a.updated_unix_ms, a.created_unix_ms))
        });
        Ok(out)
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Full active timeline (messages interleaved with context boundaries) for UI hydration.
    pub fn timeline(&self) -> Vec<TimelineEntry> {
        let mut out = Vec::with_capacity(self.messages.len() + self.boundaries.len());
        let mut bi = self.boundaries.iter().peekable();
        for (i, m) in self.messages.iter().enumerate() {
            while let Some(b) = bi.next_if(|b| b.at <= i) {
                out.push(TimelineEntry::Boundary {
                    kind: b.kind,
                    summary: b.summary.clone(),
                });
            }
            out.push(TimelineEntry::Message(m.clone()));
        }
        for b in bi {
            out.push(TimelineEntry::Boundary {
                kind: b.kind,
                summary: b.summary.clone(),
            });
        }
        out
    }

    /// Messages the model should see: everything after the latest context boundary,
    /// prefixed by the compaction summary (`Compact`) or project brief (`Clear` with a brief).
    /// A `Clear` without a brief is a truly empty context.
    pub fn context_messages(&self) -> Vec<Message> {
        let Some(b) = self.boundaries.last() else {
            return self.messages.clone();
        };
        let tail = &self.messages[b.at.min(self.messages.len())..];
        let mut out = Vec::with_capacity(tail.len() + 1);
        match (b.kind, b.summary.as_deref()) {
            (BoundaryKind::Compact, summary) => out.push(Message::user_text(format!(
                "{COMPACT_SUMMARY_HEADER}\n{}",
                summary.unwrap_or_default()
            ))),
            (BoundaryKind::Clear, Some(brief)) => out.push(Message::user_text(format!(
                "{CLEAR_BRIEF_HEADER}\n{brief}"
            ))),
            (BoundaryKind::Clear, None) => {}
        }
        out.extend_from_slice(tail);
        out
    }

    pub fn push_boundary(&mut self, kind: BoundaryKind, summary: Option<String>) -> Result<()> {
        self.append_entry(&SessionEntry::ContextBoundary {
            ts_unix_ms: now_unix_ms(),
            boundary: kind,
            summary: summary.clone(),
        })?;
        self.boundaries.push(Boundary {
            at: self.messages.len(),
            kind,
            summary,
        });
        Ok(())
    }

    pub fn push(&mut self, message: Message) -> Result<()> {
        self.append_entry(&SessionEntry::Message {
            ts_unix_ms: now_unix_ms(),
            message: message.clone(),
        })?;
        self.messages.push(message);
        Ok(())
    }

    pub fn rewind(&mut self, keep_messages: usize, snapshot_step: usize) -> Result<()> {
        let keep = keep_messages.min(self.messages.len());
        self.append_entry(&SessionEntry::Rewind {
            ts_unix_ms: now_unix_ms(),
            keep_messages: keep,
            snapshot_step,
        })?;
        self.messages.truncate(keep);
        truncate_boundaries(&mut self.boundaries, keep);
        Ok(())
    }

    fn append_entry(&self, entry: &SessionEntry) -> Result<()> {
        if self.path.as_os_str().is_empty() {
            return Ok(());
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        let line = serde_json::to_string(entry)?;
        writeln!(f, "{line}")?;
        Ok(())
    }
}

/// Drop boundaries recorded after message `keep`; a boundary sitting exactly at `keep`
/// stays, since rewinding to a prompt after it should not undo the boundary itself.
fn truncate_boundaries(boundaries: &mut Vec<Boundary>, keep: usize) {
    boundaries.retain(|b| b.at <= keep);
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn append_only_session_replays_and_rewinds_without_mutating_history() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("sessions");
        let mut s = Session::create(&dir, tmp.path(), "deepseek-reasoner").unwrap();
        s.push(Message::user_text("hi")).unwrap();
        s.push(Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::Thinking {
                    text: "let me think".into(),
                    signature: None,
                },
                ContentBlock::Text {
                    text: "hello!".into(),
                },
            ],
        })
        .unwrap();
        s.push(Message::user_text("oops")).unwrap();
        s.rewind(2, 0).unwrap();

        let reopened = Session::open(s.path()).unwrap();
        assert_eq!(reopened.messages().len(), 2);
        // Raw JSONL keeps all 5 entries (Meta + 3 Messages + Rewind)
        let lines = fs::read_to_string(s.path()).unwrap().lines().count();
        assert_eq!(lines, 5);
    }

    fn assistant(text: &str) -> Message {
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::Text { text: text.into() }],
        }
    }

    #[test]
    fn clear_boundary_empties_context_persists_and_rewinds() {
        let tmp = TempDir::new().unwrap();
        let mut s = Session::create(&tmp.path().join("sessions"), tmp.path(), "m").unwrap();
        s.push(Message::user_text("a")).unwrap();
        s.push(assistant("b")).unwrap();
        s.push_boundary(BoundaryKind::Clear, None).unwrap();

        assert!(s.context_messages().is_empty());
        assert_eq!(s.messages().len(), 2);
        let tl = s.timeline();
        assert_eq!(tl.len(), 3);
        assert_eq!(
            tl[2],
            TimelineEntry::Boundary { kind: BoundaryKind::Clear, summary: None }
        );

        s.push(Message::user_text("c")).unwrap();
        assert_eq!(s.context_messages(), vec![Message::user_text("c")]);

        let mut reopened = Session::open(s.path()).unwrap();
        assert_eq!(reopened.timeline(), s.timeline());
        assert_eq!(reopened.context_messages(), vec![Message::user_text("c")]);

        // Rewinding to the prompt after the boundary keeps the boundary.
        reopened.rewind(2, 0).unwrap();
        assert!(reopened.context_messages().is_empty());
        // Rewinding before the boundary restores the earlier context, also after reload.
        reopened.rewind(1, 0).unwrap();
        assert_eq!(reopened.context_messages(), vec![Message::user_text("a")]);
        let again = Session::open(s.path()).unwrap();
        assert_eq!(again.context_messages(), vec![Message::user_text("a")]);
        assert_eq!(again.timeline().len(), 1);
    }

    #[test]
    fn clear_with_brief_prepends_brief_and_blank_clear_stays_empty() {
        let tmp = TempDir::new().unwrap();
        let mut s = Session::create(&tmp.path().join("sessions"), tmp.path(), "m").unwrap();
        s.push(Message::user_text("a")).unwrap();
        s.push(assistant("b")).unwrap();
        s.push_boundary(BoundaryKind::Clear, Some("## Current Goal & Why\nship".into()))
            .unwrap();

        let brief_msg =
            Message::user_text(format!("{CLEAR_BRIEF_HEADER}\n## Current Goal & Why\nship"));
        assert_eq!(s.context_messages(), vec![brief_msg.clone()]);
        s.push(Message::user_text("c")).unwrap();
        let expected = vec![brief_msg, Message::user_text("c")];
        assert_eq!(s.context_messages(), expected);

        let reopened = Session::open(s.path()).unwrap();
        assert_eq!(reopened.context_messages(), expected);
        assert_eq!(reopened.timeline(), s.timeline());
        assert_eq!(
            reopened.timeline()[2],
            TimelineEntry::Boundary {
                kind: BoundaryKind::Clear,
                summary: Some("## Current Goal & Why\nship".into())
            }
        );

        // A later blank clear drops the brief entirely: 0-token context.
        s.push_boundary(BoundaryKind::Clear, None).unwrap();
        assert!(s.context_messages().is_empty());
        assert!(Session::open(s.path()).unwrap().context_messages().is_empty());

        // Legacy JSONL boundary lines (no summary field) still parse as blank clears.
        let legacy = tmp.path().join("legacy.jsonl");
        fs::write(
            &legacy,
            "{\"kind\":\"message\",\"ts_unix_ms\":1,\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"x\"}]}}\n\
             {\"kind\":\"context_boundary\",\"ts_unix_ms\":2,\"boundary\":\"clear\"}\n",
        )
        .unwrap();
        let old = Session::open(&legacy).unwrap();
        assert!(old.context_messages().is_empty());
        assert_eq!(old.messages().len(), 1);
    }

    #[test]
    fn compact_boundary_prepends_summary_and_persists() {
        let tmp = TempDir::new().unwrap();
        let mut s = Session::create(&tmp.path().join("sessions"), tmp.path(), "m").unwrap();
        s.push(Message::user_text("a")).unwrap();
        s.push(assistant("b")).unwrap();
        s.push_boundary(BoundaryKind::Clear, None).unwrap();
        s.push(Message::user_text("c")).unwrap();
        s.push_boundary(BoundaryKind::Compact, Some("goal: X".into())).unwrap();
        s.push(Message::user_text("d")).unwrap();
        s.push(assistant("e")).unwrap();

        let expected = vec![
            Message::user_text("[Compacted conversation summary]\ngoal: X"),
            Message::user_text("d"),
            assistant("e"),
        ];
        assert_eq!(s.context_messages(), expected);
        assert_eq!(s.timeline().len(), 7);

        let reopened = Session::open(s.path()).unwrap();
        assert_eq!(reopened.context_messages(), expected);
        assert_eq!(reopened.timeline(), s.timeline());
        assert_eq!(reopened.messages().len(), 5);
        // Listing still counts only messages.
        let list = Session::list(&tmp.path().join("sessions")).unwrap();
        assert_eq!(list[0].message_count, 5);
    }

    #[test]
    fn open_latest_prefers_most_recently_updated_non_empty_session() {
        let tmp = TempDir::new().unwrap();
        let sdir = tmp.path().join("sessions");

        let mut older_created = Session::create(&sdir, tmp.path(), "m").unwrap();
        older_created.push(Message::user_text("main turn 1")).unwrap();
        let older_id = older_created.id().to_string();

        std::thread::sleep(std::time::Duration::from_millis(20));
        let mut newer_created = Session::create(&sdir, tmp.path(), "m").unwrap();
        newer_created.push(Message::user_text("side test")).unwrap();

        // Continuing the older-created session updates its mtime so it becomes `latest`.
        std::thread::sleep(std::time::Duration::from_millis(20));
        older_created.push(Message::user_text("main turn 2")).unwrap();

        // An even newer but empty (0-message) session must not hijack `--resume latest`.
        std::thread::sleep(std::time::Duration::from_millis(20));
        let _empty = Session::create(&sdir, tmp.path(), "m").unwrap();

        let latest = Session::open_latest(&sdir).unwrap().unwrap();
        assert_eq!(latest.id(), older_id);
    }

    #[test]
    fn ephemeral_session_operates_in_memory_without_disk_writes() {
        let mut s = Session::create_ephemeral("m");
        assert!(s.path().as_os_str().is_empty());
        s.push(Message::user_text("hi")).unwrap();
        s.push(assistant("hello")).unwrap();
        s.push_boundary(BoundaryKind::Clear, Some("brief".into())).unwrap();
        assert_eq!(s.messages().len(), 2);
        assert_eq!(s.context_messages().len(), 1);
    }

    #[test]
    fn model_state_persists_across_switches_and_reopen() {
        let tmp = TempDir::new().unwrap();
        let sdir = tmp.path().join("sessions");
        let mut s = Session::create_with_model(
            &sdir,
            tmp.path(),
            Some("gemini".into()),
            "gemini-4-neon",
            Some("medium".into()),
        )
        .unwrap();
        assert_eq!(
            s.last_model(),
            Some(&SessionModelState {
                profile: Some("gemini".into()),
                model: "gemini-4-neon".into(),
                reasoning_effort: Some("medium".into()),
            })
        );

        s.record_model_change(
            Some("agy/claude-opus-5-5".into()),
            "claude-opus-5-5".into(),
            Some("high".into()),
        )
        .unwrap();

        let reopened = Session::open(s.path()).unwrap();
        assert_eq!(
            reopened.last_model(),
            Some(&SessionModelState {
                profile: Some("agy/claude-opus-5-5".into()),
                model: "claude-opus-5-5".into(),
                reasoning_effort: Some("high".into()),
            })
        );

        let list = Session::list(&sdir).unwrap();
        assert_eq!(list[0].model, "claude-opus-5-5");
    }

    #[test]
    fn legacy_meta_without_profile_still_loads_model_state() {
        let tmp = TempDir::new().unwrap();
        let legacy = tmp.path().join("legacy.jsonl");
        std::fs::write(
            &legacy,
            "{\"kind\":\"meta\",\"id\":\"legacy\",\"workdir\":\"/tmp\",\"model\":\"gpt-6.2-sol\",\"created_unix_ms\":1}\n",
        )
        .unwrap();
        let opened = Session::open(&legacy).unwrap();
        assert_eq!(
            opened.last_model(),
            Some(&SessionModelState {
                profile: None,
                model: "gpt-6.2-sol".into(),
                reasoning_effort: None,
            })
        );
    }
}
