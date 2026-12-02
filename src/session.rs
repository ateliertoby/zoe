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

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SessionEntry {
    Meta {
        id: String,
        workdir: PathBuf,
        model: String,
        created_unix_ms: u64,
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
}

#[derive(Debug, Clone)]
pub struct SessionSummary {
    pub id: String,
    pub path: PathBuf,
    pub model: String,
    pub message_count: usize,
    pub created_unix_ms: u64,
    pub first_prompt: String,
}

/// Append-only JSONL conversation log. History is never rewritten; rewinds append a marker.
pub struct Session {
    id: String,
    path: PathBuf,
    messages: Vec<Message>,
}

impl Session {
    pub fn create(sessions_dir: &Path, workdir: &Path, model: &str) -> Result<Self> {
        fs::create_dir_all(sessions_dir)?;
        let now = now_unix_ms();
        let id = format!("s-{now}-{}", std::process::id());
        let path = sessions_dir.join(format!("{id}.jsonl"));
        let session = Self {
            id: id.clone(),
            path,
            messages: Vec::new(),
        };
        session.append_entry(&SessionEntry::Meta {
            id,
            workdir: workdir.to_path_buf(),
            model: model.to_string(),
            created_unix_ms: now,
        })?;
        Ok(session)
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

        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let entry: SessionEntry = serde_json::from_str(&line)
                .with_context(|| format!("parse session line in {}", path.display()))?;
            match entry {
                SessionEntry::Meta { id: meta_id, .. } => id = meta_id,
                SessionEntry::Message { message, .. } => messages.push(message),
                SessionEntry::Rewind { keep_messages, .. } => {
                    messages.truncate(keep_messages);
                }
            }
        }

        Ok(Self { id, path, messages })
    }

    pub fn open_latest(sessions_dir: &Path) -> Result<Option<Self>> {
        let mut list = Self::list(sessions_dir)?;
        if list.is_empty() {
            return Ok(None);
        }
        list.sort_by(|a, b| b.created_unix_ms.cmp(&a.created_unix_ms));
        Ok(Some(Self::open(&list[0].path)?))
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
                        SessionEntry::Message { message, .. } => msgs.push(message),
                        SessionEntry::Rewind { keep_messages, .. } => msgs.truncate(keep_messages),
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
                first_prompt,
            });
        }
        out.sort_by(|a, b| b.created_unix_ms.cmp(&a.created_unix_ms));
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
        Ok(())
    }

    fn append_entry(&self, entry: &SessionEntry) -> Result<()> {
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        let line = serde_json::to_string(entry)?;
        writeln!(f, "{line}")?;
        Ok(())
    }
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
}
