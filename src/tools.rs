use crate::physics::PhysicsRuntime;
use crate::provider::ToolDefinition;
use crate::session::ContentBlock;
use base64::Engine;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

const MAX_TOOL_OUTPUT_BYTES: usize = 24 * 1024;
const MAX_IMAGE_BYTES: usize = 10 * 1024 * 1024;

#[derive(Debug)]
pub struct ToolExecution {
    pub content: String,
    pub is_error: bool,
    pub snapshot_step: Option<usize>,
    pub diff_summary: Option<String>,
    /// Extra content blocks attached after the tool result (e.g. `View` image).
    pub extra_blocks: Vec<ContentBlock>,
}

/// The 5 minimal tools: Bash (primary), Read, Edit (also creates files), View (media), Web.
pub fn tool_definitions() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            name: "Bash".into(),
            description: "Run a shell command in the workspace under zoe's safety net (automatic post-command snapshot; irreversible external POST/DELETE/git-push requests are guarded by the operator's proxy).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Shell command to execute via /bin/sh -c" },
                    "timeout_secs": { "type": "integer", "description": "Optional timeout in seconds (default 120)" }
                },
                "required": ["command"]
            }),
        },
        ToolDefinition {
            name: "Read".into(),
            description: "Read a text file with 1-based line numbers. Use offset/limit to page large files.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path (absolute or relative to workdir)" },
                    "offset": { "type": "integer", "description": "1-based starting line number (default 1)" },
                    "limit": { "type": "integer", "description": "Maximum lines to read (default 300)" }
                },
                "required": ["path"]
            }),
        },
        ToolDefinition {
            name: "Edit".into(),
            description: "Surgically edit a file by replacing an exact old_string with new_string. Pass an empty old_string to create or overwrite a file.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path (absolute or relative to workdir)" },
                    "old_string": { "type": "string", "description": "Exact text to replace (empty string creates/overwrites the file)" },
                    "new_string": { "type": "string", "description": "Replacement text" },
                    "replace_all": { "type": "boolean", "description": "Replace all occurrences instead of requiring uniqueness (default false)" }
                },
                "required": ["path", "old_string", "new_string"]
            }),
        },
        ToolDefinition {
            name: "View".into(),
            description: "View an image file (PNG, JPEG, GIF, WebP) directly as visual input.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Image file path (absolute or relative to workdir)" }
                },
                "required": ["path"]
            }),
        },
        ToolDefinition {
            name: "Web".into(),
            description: "Read-only web access. Pass `query` to search the web (Brave/Tavily/Gemini grounding), or `url` to read a public page as clean Markdown (Jina Reader). Exactly one of query/url.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Web search query" },
                    "url": { "type": "string", "description": "Public http(s) URL to read as Markdown" },
                    "provider": { "type": "string", "enum": ["auto", "brave", "tavily", "gemini"], "description": "Search backend for `query` (default auto: brave -> tavily -> gemini)" },
                    "count": { "type": "integer", "minimum": 1, "maximum": 10, "description": "Number of search results (default 5)" }
                }
            }),
        },
    ]
}

/// Short human-readable summary of a tool call for CLI / TUI headers.
pub fn summarize_call(name: &str, input: &Value) -> String {
    match name {
        "Bash" => {
            let cmd = input.get("command").and_then(|v| v.as_str()).unwrap_or("");
            let first = cmd.lines().next().unwrap_or("");
            truncate_chars(first, 80)
        }
        "Read" | "Edit" | "View" => {
            let p = input.get("path").and_then(|v| v.as_str()).unwrap_or("");
            truncate_chars(p, 80)
        }
        "Web" => {
            let field = |k: &str| input.get(k).and_then(|v| v.as_str()).unwrap_or("").trim();
            if !field("url").is_empty() {
                return truncate_chars(&format!("fetch: {}", field("url")), 80);
            }
            let line = match field("provider") {
                "" | "auto" => format!("search: {}", field("query")),
                p => format!("search: {} [{p}]", field("query")),
            };
            truncate_chars(&line, 80)
        }
        _ => truncate_chars(&input.to_string(), 80),
    }
}

pub async fn execute_tool(
    name: &str,
    input: &Value,
    workdir: &Path,
    physics: &mut PhysicsRuntime,
) -> ToolExecution {
    match name {
        "Bash" => exec_bash(input, physics).await,
        "Read" => exec_read(input, workdir),
        "Edit" => exec_edit(input, workdir, physics),
        "View" => exec_view(input, workdir),
        "Web" => exec_web(input).await,
        other => ToolExecution {
            content: format!("Unknown tool: {other}. Available tools: Bash, Read, Edit, View, Web."),
            is_error: true,
            snapshot_step: None,
            diff_summary: None,
            extra_blocks: Vec::new(),
        },
    }
}

async fn exec_bash(input: &Value, physics: &mut PhysicsRuntime) -> ToolExecution {
    let Some(command) = input.get("command").and_then(|v| v.as_str()) else {
        return err_exec("missing required field `command`");
    };
    let timeout_secs = input
        .get("timeout_secs")
        .and_then(|v| v.as_u64())
        .unwrap_or(120)
        .clamp(1, 3600);

    match tokio::time::timeout(
        Duration::from_secs(timeout_secs),
        physics.run_command(command),
    )
    .await
    {
        Err(_) => err_exec(format!("command timed out after {timeout_secs}s")),
        Ok(Err(e)) => err_exec(format!("failed to execute command: {e}")),
        Ok(Ok(out)) => {
            let mut text = String::new();
            if out.exit_code != 0 {
                text.push_str(&format!("[exit code: {}]\n", out.exit_code));
            }
            if !out.stdout.is_empty() {
                text.push_str(&out.stdout);
                if !text.ends_with('\n') {
                    text.push('\n');
                }
            }
            if !out.stderr.is_empty() {
                text.push_str("[stderr]\n");
                text.push_str(&out.stderr);
                if !text.ends_with('\n') {
                    text.push('\n');
                }
            }
            if text.is_empty() {
                text.push_str("(no output)\n");
            }
            let capped = cap_output(&text, MAX_TOOL_OUTPUT_BYTES);
            let changes = out.added.len() + out.modified.len() + out.deleted.len();
            let diff_summary = if changes > 0 {
                Some(format!(
                    "+{} ~{} -{}",
                    out.added.len(),
                    out.modified.len(),
                    out.deleted.len()
                ))
            } else {
                None
            };
            ToolExecution {
                content: capped,
                is_error: out.exit_code != 0,
                snapshot_step: Some(out.step),
                diff_summary,
                extra_blocks: Vec::new(),
            }
        }
    }
}

/// Runs in the main process (outside the sandbox) so search/reader keys never reach Bash.
async fn exec_web(input: &Value) -> ToolExecution {
    let cfg = crate::config::load_file_config(None).map(|c| c.web).unwrap_or_default();
    match crate::web::execute(input, &cfg).await {
        Ok(text) => ok_exec(text),
        Err(e) => err_exec(e),
    }
}

fn exec_read(input: &Value, workdir: &Path) -> ToolExecution {
    let Some(raw_path) = input.get("path").and_then(|v| v.as_str()) else {
        return err_exec("missing required field `path`");
    };
    let path = resolve_path(workdir, raw_path);
    if crate::secrets::is_inside_secrets(&path) {
        return err_exec("refused: cannot read inside zoe's protected secrets vault");
    }
    let data = match fs::read(&path) {
        Ok(d) => d,
        Err(e) => return err_exec(format!("cannot read {}: {e}", path.display())),
    };

    if data.is_empty() {
        return ok_exec("[empty file]");
    }
    let probe_len = data.len().min(8192);
    if data[..probe_len].contains(&0) {
        return err_exec(format!(
            "{} appears to be a binary file ({} bytes). Use `View` for images or `Bash` for binary inspection.",
            path.display(),
            data.len()
        ));
    }

    let text = String::from_utf8_lossy(&data);
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    let offset_1 = input
        .get("offset")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        .max(1) as usize;
    let limit = input
        .get("limit")
        .and_then(|v| v.as_u64())
        .unwrap_or(300)
        .clamp(1, 2000) as usize;

    let start = (offset_1 - 1).min(total);
    let end = (start + limit).min(total);

    let mut out = String::new();
    for (idx, line) in lines[start..end].iter().enumerate() {
        out.push_str(&format!("{}\t{}\n", start + idx + 1, line));
    }
    if end < total || start > 0 {
        out.push_str(&format!("[showing lines {}-{} of {}]\n", start + 1, end, total));
    }
    ok_exec(cap_output(&out, MAX_TOOL_OUTPUT_BYTES))
}

fn exec_edit(input: &Value, workdir: &Path, physics: &mut PhysicsRuntime) -> ToolExecution {
    let Some(raw_path) = input.get("path").and_then(|v| v.as_str()) else {
        return err_exec("missing required field `path`");
    };
    let Some(old_str) = input.get("old_string").and_then(|v| v.as_str()) else {
        return err_exec("missing required field `old_string`");
    };
    let Some(new_str) = input.get("new_string").and_then(|v| v.as_str()) else {
        return err_exec("missing required field `new_string`");
    };
    let replace_all = input
        .get("replace_all")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let path = resolve_path(workdir, raw_path);
    if crate::secrets::is_inside_secrets(&path) {
        return err_exec("refused: cannot edit inside zoe's protected secrets vault");
    }
    if is_protected_config_file(&path) {
        return err_exec(
            "refused: ~/.config/zoe/config.toml is read-only to the agent \
             (ask the operator to run `/allow <host>` or edit it directly)",
        );
    }
    if is_verified_stamp_file(&path) {
        return err_exec("refused: only `zoe verify` may write the verified-binary stamp");
    }

    // Protect zoe's own snapshot store from accidental Edit tool writes too.
    if let (Ok(store), Some(parent)) = (
        fs::canonicalize(physics.snapshots().store_dir()),
        path.parent(),
    ) {
        if let Ok(canon_parent) = fs::canonicalize(parent) {
            if canon_parent.starts_with(&store) {
                return err_exec("refused: cannot edit inside zoe's protected snapshot store");
            }
        }
    }

    let summary = if old_str.is_empty() {
        if let Some(parent) = path.parent() {
            if let Err(e) = fs::create_dir_all(parent) {
                return err_exec(format!("cannot create parent dirs for {}: {e}", path.display()));
            }
        }
        let existed = path.exists();
        if let Err(e) = fs::write(&path, new_str) {
            return err_exec(format!("cannot write {}: {e}", path.display()));
        }
        if existed {
            format!("overwrote {} ({} bytes)", path.display(), new_str.len())
        } else {
            format!("created {} ({} bytes)", path.display(), new_str.len())
        }
    } else {
        let existing = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) => return err_exec(format!("cannot read {}: {e}", path.display())),
        };
        let count = existing.matches(old_str).count();
        if count == 0 {
            return err_exec(format!(
                "old_string not found in {}. Read the file to verify exact content.",
                path.display()
            ));
        }
        if count > 1 && !replace_all {
            return err_exec(format!(
                "old_string matched {count} times in {}. Provide more context or pass replace_all: true.",
                path.display()
            ));
        }
        let updated = if replace_all {
            existing.replace(old_str, new_str)
        } else {
            existing.replacen(old_str, new_str, 1)
        };
        if let Err(e) = fs::write(&path, &updated) {
            return err_exec(format!("cannot write {}: {e}", path.display()));
        }
        format!("edited {} ({count} replacement(s))", path.display())
    };

    // Snapshot Edit mutations onto the exact same per-step APFS timeline!
    match physics.snapshots_mut().capture(format!("Edit {raw_path}")) {
        Ok(snap) => {
            let changes = snap.diff.total_changes();
            let diff_summary = if changes > 0 {
                Some(format!(
                    "+{} ~{} -{}",
                    snap.diff.added.len(),
                    snap.diff.modified.len(),
                    snap.diff.deleted.len()
                ))
            } else {
                None
            };
            ToolExecution {
                content: summary,
                is_error: false,
                snapshot_step: Some(snap.step),
                diff_summary,
                extra_blocks: Vec::new(),
            }
        }
        Err(_) => ok_exec(summary),
    }
}

fn exec_view(input: &Value, workdir: &Path) -> ToolExecution {
    let Some(raw_path) = input.get("path").and_then(|v| v.as_str()) else {
        return err_exec("missing required field `path`");
    };
    let path = resolve_path(workdir, raw_path);
    if crate::secrets::is_inside_secrets(&path) {
        return err_exec("refused: cannot read inside zoe's protected secrets vault");
    }
    let data = match fs::read(&path) {
        Ok(d) => d,
        Err(e) => return err_exec(format!("cannot read {}: {e}", path.display())),
    };
    if data.len() > MAX_IMAGE_BYTES {
        return err_exec(format!(
            "image {} is too large ({} bytes, cap {} bytes)",
            path.display(),
            data.len(),
            MAX_IMAGE_BYTES
        ));
    }
    let Some(media_type) = detect_image_mime(&data) else {
        return err_exec(format!(
            "unsupported image format for {} (supported: PNG, JPEG, GIF, WebP)",
            path.display()
        ));
    };
    let b64 = base64::engine::general_purpose::STANDARD.encode(&data);
    ToolExecution {
        content: format!(
            "Attached image {} ({media_type}, {} bytes).",
            path.display(),
            data.len()
        ),
        is_error: false,
        snapshot_step: None,
        diff_summary: None,
        extra_blocks: vec![ContentBlock::Image {
            media_type: media_type.to_string(),
            base64_data: b64,
            source_path: Some(path.to_string_lossy().into_owned()),
        }],
    }
}

fn detect_image_mime(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("image/png")
    } else if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

fn is_protected_config_file(path: &Path) -> bool {
    crate::config::default_config_path().is_some_and(|cfg| is_same_file_path(path, &cfg))
}

fn is_verified_stamp_file(path: &Path) -> bool {
    crate::config::verified_binary_stamp_path().is_some_and(|stamp| is_same_file_path(path, &stamp))
}

/// Whether both paths name the same file after resolving symlinks (either may not exist yet).
fn is_same_file_path(a: &Path, b: &Path) -> bool {
    let norm = |p: &Path| -> PathBuf {
        fs::canonicalize(p).unwrap_or_else(|_| match (p.parent(), p.file_name()) {
            (Some(parent), Some(name)) => fs::canonicalize(parent)
                .map(|c| c.join(name))
                .unwrap_or_else(|_| p.to_path_buf()),
            _ => p.to_path_buf(),
        })
    };
    norm(a) == norm(b)
}

fn resolve_path(workdir: &Path, raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    let p = PathBuf::from(raw);
    if p.is_absolute() { p } else { workdir.join(p) }
}

fn cap_output(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let half = max_bytes / 2;
    let head_end = floor_char_boundary(s, half);
    let tail_start = ceil_char_boundary(s, s.len() - half);
    let omitted = tail_start.saturating_sub(head_end);
    format!(
        "{}\n\n[... {omitted} bytes omitted ...]\n\n{}",
        &s[..head_end],
        &s[tail_start..]
    )
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(max.saturating_sub(1)).collect::<String>())
    }
}

fn ok_exec(msg: impl Into<String>) -> ToolExecution {
    ToolExecution {
        content: msg.into(),
        is_error: false,
        snapshot_step: None,
        diff_summary: None,
        extra_blocks: Vec::new(),
    }
}

fn err_exec(msg: impl Into<String>) -> ToolExecution {
    ToolExecution {
        content: msg.into(),
        is_error: true,
        snapshot_step: None,
        diff_summary: None,
        extra_blocks: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn verified_stamp_is_protected_from_edit() {
        let stamp = crate::config::verified_binary_stamp_path().unwrap();
        assert!(super::is_verified_stamp_file(&stamp));
        assert!(super::is_verified_stamp_file(&stamp.with_file_name("./verified-binary.stamp")));
        assert!(!super::is_verified_stamp_file(&stamp.with_file_name("other")));
        let cfg = crate::config::default_config_path().unwrap();
        assert!(super::is_protected_config_file(&cfg) && !super::is_protected_config_file(&stamp));
    }

    #[test]
    fn read_and_view_work_cleanly() {
        let tmp = TempDir::new().unwrap();
        let file = tmp.path().join("demo.txt");
        fs::write(&file, "a\nb\nc\nd\n").unwrap();

        let res = exec_read(&json!({"path": "demo.txt", "offset": 2, "limit": 2}), tmp.path());
        assert!(!res.is_error);
        assert!(res.content.contains("2\tb\n3\tc\n"));

        // Minimal 1x1 PNG magic header test
        let img = tmp.path().join("pic.png");
        fs::write(&img, [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0]).unwrap();
        let v = exec_view(&json!({"path": "pic.png"}), tmp.path());
        assert!(!v.is_error);
        assert_eq!(v.extra_blocks.len(), 1);
        assert!(matches!(&v.extra_blocks[0], ContentBlock::Image { media_type, .. } if media_type == "image/png"));
    }

    #[test]
    fn summarize_web_search_and_fetch() {
        assert_eq!(summarize_call("Web", &json!({"query": "rust 2024"})), "search: rust 2024");
        assert_eq!(
            summarize_call("Web", &json!({"query": "rust", "provider": "tavily"})),
            "search: rust [tavily]"
        );
        assert_eq!(
            summarize_call("Web", &json!({"url": "https://example.com/a"})),
            "fetch: https://example.com/a"
        );
        assert!(tool_definitions().iter().any(|t| t.name == "Web"));
    }
}
