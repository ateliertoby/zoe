//! Workspace rename (`/mv`, `zoe workspace rename`) and switch (`/cd`, `zoe workspace switch`).
//!
//! Both operations are validated up front with fail-fast, instructive errors (never interactive
//! prompts) so a sandboxed agent can relay the suggested outer-terminal command to the operator.
//! On success the caller `exec_reload`s zoe in the new directory, resuming the same session.

use crate::session::{blobs_path_for, is_safe_session_id};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
#[cfg(target_os = "macos")]
use std::ffi::CString;
use std::fs::{self, OpenOptions};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io::{self, BufRead, BufReader};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorkspaceAction {
    Rename,
    Switch,
}

impl WorkspaceAction {
    /// Past-tense verb for notices (`renamed` / `switched`).
    pub fn past_tense(self) -> &'static str {
        match self {
            WorkspaceAction::Rename => "renamed",
            WorkspaceAction::Switch => "switched",
        }
    }
}

#[derive(Debug, Clone)]
pub struct WorkspaceMoveResult {
    pub old_workdir: PathBuf,
    pub new_workdir: PathBuf,
    pub session_id: String,
    pub action: WorkspaceAction,
}

/// POSIX single-quote `p` for a copy-pasteable shell command.
pub fn shell_quote(p: &Path) -> String {
    format!("'{}'", p.to_string_lossy().replace('\'', r"'\''"))
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

fn expand_tilde(raw: &str, home: Option<&Path>) -> PathBuf {
    match (raw, home) {
        ("~", Some(h)) => h.to_path_buf(),
        (r, Some(h)) if r.starts_with("~/") => h.join(&r[2..]),
        (r, _) => PathBuf::from(r),
    }
}

fn is_bare_name(raw: &str) -> bool {
    !raw.contains('/') && !matches!(raw, "." | ".." | "~")
}

/// Lexically resolve `.` / `..` without touching the filesystem.
fn normalize_lexical(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(c);
                }
            }
            other => out.push(other),
        }
    }
    out
}

fn resolve_target(
    current: &Path,
    target_raw: &str,
    action: WorkspaceAction,
    home: Option<&Path>,
) -> PathBuf {
    let raw = target_raw.trim();
    let expanded = expand_tilde(raw, home);
    let joined = if expanded.is_absolute() {
        expanded
    } else if action == WorkspaceAction::Rename && is_bare_name(raw) {
        current.parent().unwrap_or(current).join(expanded)
    } else {
        current.join(expanded)
    };
    normalize_lexical(&joined)
}

fn canonical_or_self(p: &Path) -> PathBuf {
    fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

fn canonical_current(current_workdir: &Path) -> Result<PathBuf> {
    fs::canonicalize(current_workdir)
        .with_context(|| format!("current workspace {} is not accessible", current_workdir.display()))
}

/// Why `dir` must never be renamed in place, if it is protected.
fn protected_reason(dir: &Path, home: Option<&Path>) -> Option<&'static str> {
    if dir.parent().is_none() {
        return Some("it is the filesystem root");
    }
    if let Some(h) = home.map(canonical_or_self) {
        if dir == h {
            return Some("it is your home directory");
        }
        if h.starts_with(dir) {
            return Some("it contains your home directory");
        }
        for sub in ["Desktop", "Documents", "Downloads"] {
            if dir == canonical_or_self(&h.join(sub)) {
                return Some("it is a top-level home folder");
            }
        }
    }
    const SYSTEM: &[&str] = &[
        "/tmp",
        "/private/tmp",
        "/var",
        "/private/var",
        "/etc",
        "/private/etc",
        "/usr",
        "/System",
        "/Applications",
    ];
    SYSTEM
        .iter()
        .any(|s| dir == Path::new(s) || dir == canonical_or_self(Path::new(s)))
        .then_some("it is a system directory")
}

/// True if `dir` is a place zoe should not adopt as a workspace by default (filesystem root, home
/// and its top-level folders, system directories).
pub fn is_protected_dir(dir: &Path) -> bool {
    protected_reason(&canonical_or_self(dir), home_dir().as_deref()).is_some()
}

fn scratch_root() -> PathBuf {
    let non_empty = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    non_empty("XDG_DATA_HOME")
        .or_else(|| home_dir().map(|h| h.join(".local").join("share")))
        .map(|data| data.join("zoe").join("scratch"))
        .unwrap_or_else(|| std::env::temp_dir().join("zoe-scratch"))
}

/// Create a fresh, uniquely named scratch workspace and return its canonical path.
pub fn create_scratch_workspace() -> Result<PathBuf> {
    create_scratch_workspace_in(&scratch_root())
}

pub fn create_scratch_workspace_in(root: &Path) -> Result<PathBuf> {
    fs::create_dir_all(root).with_context(|| format!("create {}", root.display()))?;
    loop {
        // `RandomState` is randomly seeded by std, so no RNG crate is needed for a short suffix.
        let rand = RandomState::new().build_hasher().finish() & 0xff_ffff;
        let dir = root.join(format!("{}-{rand:06x}", local_timestamp()));
        // `create_dir` (not `_all`) so an existing directory is never silently reused.
        match fs::create_dir(&dir) {
            Ok(()) => {
                return fs::canonicalize(&dir)
                    .with_context(|| format!("canonicalize {}", dir.display()));
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).with_context(|| format!("create {}", dir.display())),
        }
    }
}

/// Local time as `YYYYMMDD-HHMMSS`.
fn local_timestamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let t = secs as libc::time_t;
    // SAFETY: `tm` is a plain C struct; `localtime_r` fills it and is thread-safe.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::localtime_r(&t, &mut tm) }.is_null() {
        return secs.to_string();
    }
    format!(
        "{:04}{:02}{:02}-{:02}{:02}{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

/// True if `dest` falls inside zoe's config/secrets directory or the current snapshot store.
fn is_forbidden_zoe_target(dest: &Path, current: &Path, home: Option<&Path>) -> bool {
    let store = current.join(".zoe").join("store");
    if dest == store || dest.starts_with(&store) {
        return true;
    }
    if let Some(h) = home.map(canonical_or_self) {
        let cfg_dir = canonical_or_self(&h.join(".config").join("zoe"));
        if dest == cfg_dir || dest.starts_with(&cfg_dir) {
            return true;
        }
    }
    false
}

/// Validate renaming the current workspace to `target_raw`; returns the canonical destination.
pub fn validate_rename(current_workdir: &Path, target_raw: &str, session_id: &str) -> Result<PathBuf> {
    validate_rename_with_home(current_workdir, target_raw, session_id, home_dir().as_deref())
}

fn validate_rename_with_home(
    current_workdir: &Path,
    target_raw: &str,
    session_id: &str,
    home: Option<&Path>,
) -> Result<PathBuf> {
    validate_rename_pair_with_home(current_workdir, target_raw, session_id, home).map(|(_, d)| d)
}

fn validate_rename_pair_with_home(
    current_workdir: &Path,
    target_raw: &str,
    session_id: &str,
    home: Option<&Path>,
) -> Result<(PathBuf, PathBuf)> {
    let current = canonical_current(current_workdir)?;
    if target_raw.trim().is_empty() {
        bail!("workspace rename needs a target name or path (e.g. `zoe workspace rename my-app`)");
    }
    if let Some(why) = protected_reason(&current, home) {
        bail!(
            "refusing to rename {} because {why}. Use `zoe workspace switch <dir>` to move this \
             session into another directory, or run `mv` yourself in the outer terminal and then \
             `zoe --resume {session_id}` from the new location.",
            current.display()
        );
    }
    let target = resolve_target(&current, target_raw, WorkspaceAction::Rename, home);
    let (Some(parent), Some(name)) = (target.parent(), target.file_name()) else {
        bail!("invalid rename target {}", target.display());
    };
    if !parent.is_dir() {
        bail!(
            "cannot rename workspace to {}: parent directory {} does not exist (create it first, \
             or pick another target)",
            target.display(),
            parent.display()
        );
    }
    let dest = fs::canonicalize(parent)
        .with_context(|| format!("canonicalize {}", parent.display()))?
        .join(name);
    if dest == current {
        bail!("workspace is already at {}", dest.display());
    }
    if dest.starts_with(&current) {
        bail!(
            "cannot rename a directory into itself ({} is inside {})",
            dest.display(),
            current.display()
        );
    }
    if is_forbidden_zoe_target(&dest, &current, home) {
        bail!(
            "refusing to move workspace into protected zoe directory {}",
            dest.display()
        );
    }
    if fs::symlink_metadata(&dest).is_ok() {
        bail!(
            "target already exists: {}. Choose another name, or run `zoe workspace switch {}` to \
             move this session into that directory instead.",
            dest.display(),
            shell_quote(&dest)
        );
    }
    Ok((current, dest))
}

/// Validate moving the active session into `target_raw`; returns the (normalized) destination,
/// which may not exist yet.
pub fn validate_switch(current_workdir: &Path, target_raw: &str) -> Result<PathBuf> {
    validate_switch_with_home(current_workdir, target_raw, home_dir().as_deref())
}

fn validate_switch_with_home(
    current_workdir: &Path,
    target_raw: &str,
    home: Option<&Path>,
) -> Result<PathBuf> {
    let current = canonical_current(current_workdir)?;
    if target_raw.trim().is_empty() {
        bail!("workspace switch needs a target directory (e.g. `zoe workspace switch ../other`)");
    }
    let dest = resolve_target(&current, target_raw, WorkspaceAction::Switch, home);
    if is_forbidden_zoe_target(&dest, &current, home) {
        bail!(
            "refusing to switch workspace into protected zoe directory {}",
            dest.display()
        );
    }
    match fs::metadata(&dest) {
        Ok(meta) => {
            if !meta.is_dir() {
                bail!("cannot switch workspace: {} is not a directory", dest.display());
            }
            let dest = fs::canonicalize(&dest)
                .with_context(|| format!("canonicalize {}", dest.display()))?;
            if dest == current {
                bail!("session is already in {}", dest.display());
            }
            if is_forbidden_zoe_target(&dest, &current, home) {
                bail!(
                    "refusing to switch workspace into protected zoe directory {}",
                    dest.display()
                );
            }
            Ok(dest)
        }
        Err(_) => {
            let ancestor = dest
                .ancestors()
                .skip(1)
                .find(|a| fs::symlink_metadata(a).is_ok());
            match ancestor {
                Some(a) if a.is_dir() => Ok(dest),
                Some(a) => bail!(
                    "cannot switch workspace to {}: {} is not a directory",
                    dest.display(),
                    a.display()
                ),
                None => bail!("cannot switch workspace to {}: no existing ancestor", dest.display()),
            }
        }
    }
}

/// Atomic no-replace rename (`RENAME_EXCL` on macOS; `fs::rename` elsewhere).
fn rename_no_replace(src: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        let c_src = CString::new(src.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL byte in source path"))?;
        let c_dst = CString::new(dst.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL byte in dest path"))?;
        let rc = unsafe { libc::renamex_np(c_src.as_ptr(), c_dst.as_ptr(), libc::RENAME_EXCL) };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        fs::rename(src, dst)
    }
}

/// Rename the current workspace directory in place (`.zoe/` sessions and snapshots move with it).
pub fn rename_workspace(
    current_workdir: &Path,
    target_raw: &str,
    session_id: &str,
) -> Result<WorkspaceMoveResult> {
    rename_workspace_with_home(current_workdir, target_raw, session_id, home_dir().as_deref())
}

fn rename_workspace_with_home(
    current_workdir: &Path,
    target_raw: &str,
    session_id: &str,
    home: Option<&Path>,
) -> Result<WorkspaceMoveResult> {
    let (current, dest) =
        validate_rename_pair_with_home(current_workdir, target_raw, session_id, home)?;
    if let Err(e) = rename_no_replace(&current, &dest) {
        let hint = if e.raw_os_error() == Some(libc::EXDEV) {
            " (target is on a different filesystem)"
        } else {
            ""
        };
        bail!(
            "failed to rename {} -> {}: {e}{hint}. Run this in the outer terminal instead:\n  \
             mv {src} {dst} && cd {dst} && zoe --resume {session_id}",
            current.display(),
            dest.display(),
            src = shell_quote(&current),
            dst = shell_quote(&dest),
        );
    }
    Ok(WorkspaceMoveResult {
        old_workdir: current,
        new_workdir: dest,
        session_id: session_id.to_string(),
        action: WorkspaceAction::Rename,
    })
}

/// Move the active session (and its rolled-over parents) into another directory. Everything else
/// in the old workspace, including its other sessions, is left untouched.
pub fn switch_workspace(
    current_workdir: &Path,
    target_raw: &str,
    session_id: &str,
) -> Result<WorkspaceMoveResult> {
    switch_workspace_with_home(current_workdir, target_raw, session_id, home_dir().as_deref())
}

fn switch_workspace_with_home(
    current_workdir: &Path,
    target_raw: &str,
    session_id: &str,
    home: Option<&Path>,
) -> Result<WorkspaceMoveResult> {
    if !is_safe_session_id(session_id) {
        bail!("invalid session id {session_id:?}");
    }
    let dest = validate_switch_with_home(current_workdir, target_raw, home)?;
    let current = canonical_current(current_workdir)?;
    fs::create_dir_all(&dest).with_context(|| format!("create {}", dest.display()))?;
    let dest = fs::canonicalize(&dest).with_context(|| format!("canonicalize {}", dest.display()))?;
    if dest == current {
        bail!("session is already in {}", dest.display());
    }
    if is_forbidden_zoe_target(&dest, &current, home) {
        bail!(
            "refusing to switch workspace into protected zoe directory {}",
            dest.display()
        );
    }

    let old_zoe = current.join(".zoe");
    let new_zoe = dest.join(".zoe");
    let old_sessions = old_zoe.join("sessions");
    let new_sessions = new_zoe.join("sessions");
    fs::create_dir_all(&new_sessions)
        .with_context(|| format!("create {}", new_sessions.display()))?;

    let mut created: Vec<PathBuf> = Vec::new();
    let migrate = (|| -> Result<Vec<PathBuf>> {
        // `(session id, source, destination)` for every file that moves.
        let mut moved: Vec<(String, PathBuf, PathBuf)> = Vec::new();
        let mut seen = HashSet::new();
        let mut next = Some(session_id.to_string());
        while let Some(sid) = next.take() {
            if !is_safe_session_id(&sid) || !seen.insert(sid.clone()) {
                break;
            }
            let src = old_sessions.join(format!("{sid}.jsonl"));
            if fs::symlink_metadata(&src).is_err() {
                if sid == session_id {
                    bail!("session file {} not found; nothing to migrate", src.display());
                }
                break;
            }
            let dst_jsonl = new_sessions.join(format!("{sid}.jsonl"));
            if copy_file_safely(&src, &dst_jsonl)? {
                created.push(dst_jsonl.clone());
            }
            moved.push((sid.clone(), src.clone(), dst_jsonl));
            let blobs = blobs_path_for(&old_sessions, &sid);
            if fs::symlink_metadata(&blobs).is_ok() {
                let dst_blobs = blobs_path_for(&new_sessions, &sid);
                if copy_file_safely(&blobs, &dst_blobs)? {
                    created.push(dst_blobs.clone());
                }
                moved.push((sid, blobs, dst_blobs));
            }
            next = read_parent_session_id(&src)?;
        }

        // The brief and history describe the whole workspace: with other sessions around they may
        // belong to those, so they must not leak into the destination.
        let others = other_session_parents(&old_sessions, &seen)?;
        let carried: &[&str] = if others.is_empty() { &["brief.md", "history.md"] } else { &[] };
        for name in carried {
            let src = old_zoe.join(name);
            let dst = new_zoe.join(name);
            let src_regular = fs::symlink_metadata(&src).is_ok_and(|m| m.is_file());
            if src_regular && fs::symlink_metadata(&dst).is_err() && copy_file_safely(&src, &dst)? {
                created.push(dst);
            }
        }

        // With a shared (symlinked) sessions directory, source and destination are the same file.
        if fs::canonicalize(&old_sessions)? == fs::canonicalize(&new_sessions)? {
            return Ok(Vec::new());
        }
        // Verify before deleting: re-copying onto an identical destination is a no-op, and fails
        // if e.g. another process appended to the source meanwhile.
        for (_, src, dst) in &moved {
            copy_file_safely(src, dst)?;
        }
        // A session staying behind may still read its ancestors' logs and blobs: keep those.
        let mut needed: HashSet<&str> = HashSet::new();
        let moved_parents = moved
            .iter()
            .filter(|(_, src, _)| src.extension().is_some_and(|e| e == "jsonl"))
            .map(|(sid, src, _)| Ok((sid.clone(), read_parent_session_id(src)?)))
            .collect::<Result<HashMap<_, _>>>()?;
        for parent in others.values().flatten() {
            let mut cur = Some(parent.as_str());
            while let Some(id) = cur.filter(|id| needed.insert(id)) {
                cur = moved_parents.get(id).and_then(|p| p.as_deref());
            }
        }
        Ok(moved
            .iter()
            .filter(|(sid, ..)| !needed.contains(sid.as_str()))
            .map(|(_, src, _)| src.clone())
            .collect())
    })();

    let moved_sources = match migrate {
        Ok(sources) => sources,
        Err(e) => {
            for p in created.into_iter().rev() {
                let _ = fs::remove_file(&p);
            }
            return Err(e);
        }
    };
    // Drop the originals so a stale copy never hijacks the old workspace's `zoe -r`.
    for p in &moved_sources {
        let _ = fs::remove_file(p);
    }

    Ok(WorkspaceMoveResult {
        old_workdir: current,
        new_workdir: dest,
        session_id: session_id.to_string(),
        action: WorkspaceAction::Switch,
    })
}

/// Sessions in `dir` whose id is not in `moved`, mapped to their parent session id (if any).
fn other_session_parents(
    dir: &Path,
    moved: &HashSet<String>,
) -> Result<HashMap<String, Option<String>>> {
    let mut out = HashMap::new();
    for entry in fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let path = entry?.path();
        if path.extension().is_none_or(|e| e != "jsonl") {
            continue;
        }
        let id = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        if !moved.contains(&id) {
            // An unreadable neighbour must not block the move.
            let parent = read_parent_session_id(&path).unwrap_or_default();
            out.insert(id, parent);
        }
    }
    Ok(out)
}

/// `parent_session_id` from the first `meta` line of a session log.
fn read_parent_session_id(path: &Path) -> Result<Option<String>> {
    let file = open_regular_nofollow(path)?;
    for line in BufReader::new(file).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };
        if v.get("kind").and_then(|k| k.as_str()) == Some("meta") {
            return Ok(v
                .get("parent_session_id")
                .and_then(|p| p.as_str())
                .map(str::to_string));
        }
    }
    Ok(None)
}

fn open_regular_nofollow(path: &Path) -> Result<fs::File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    let file = opts
        .open(path)
        .with_context(|| format!("open {}", path.display()))?;
    if !file
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?
        .is_file()
    {
        bail!("refusing to read {}: not a regular file", path.display());
    }
    Ok(file)
}

/// Copy `src` to `dst` via an exclusively created temp file + atomic no-replace rename.
/// Returns `Ok(true)` if `dst` was newly created, `Ok(false)` if an identical `dst` already
/// existed. Different existing files and symlinks on either end are refused.
fn copy_file_safely(src: &Path, dst: &Path) -> Result<bool> {
    let mut src_file = open_regular_nofollow(src)?;
    if let Ok(dmeta) = fs::symlink_metadata(dst) {
        if !dmeta.is_file() {
            bail!("refusing to overwrite {}: not a regular file", dst.display());
        }
        let mut src_bytes = Vec::new();
        io::Read::read_to_end(&mut src_file, &mut src_bytes)?;
        let mut dst_bytes = Vec::new();
        io::Read::read_to_end(&mut open_regular_nofollow(dst)?, &mut dst_bytes)?;
        if src_bytes == dst_bytes {
            return Ok(false);
        }
        bail!(
            "{} already exists with different contents; refusing to overwrite it",
            dst.display()
        );
    }
    let parent = dst.parent().unwrap_or(Path::new("."));
    let name = dst.file_name().unwrap_or_default().to_string_lossy();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{name}.tmp-{}-{seq}", std::process::id()));
    let mut tmp_opts = OpenOptions::new();
    tmp_opts.write(true).create_new(true);
    #[cfg(unix)]
    tmp_opts.custom_flags(libc::O_NOFOLLOW);
    let mut tmp_file = tmp_opts
        .open(&tmp)
        .with_context(|| format!("create temp file {}", tmp.display()))?;
    let res = io::copy(&mut src_file, &mut tmp_file)
        .with_context(|| format!("copy {} -> {}", src.display(), tmp.display()))
        .and_then(|_| {
            drop(tmp_file);
            rename_no_replace(&tmp, dst)
                .with_context(|| format!("rename into {}", dst.display()))
        });
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res.map(|()| true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canon(p: &Path) -> PathBuf {
        fs::canonicalize(p).unwrap()
    }

    /// `<tmp>/home/proj/old` with a fake `$HOME` at `<tmp>/home`.
    fn fixture() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let tmp = tempfile::tempdir().unwrap();
        let home = canon(tmp.path()).join("home");
        let ws = home.join("proj").join("old");
        fs::create_dir_all(ws.join(".zoe").join("sessions")).unwrap();
        (tmp, home, ws)
    }

    #[test]
    fn rename_bare_name_resolves_next_to_workspace() {
        let (_t, home, ws) = fixture();
        let dest = validate_rename_with_home(&ws, "my-app", "s1", Some(&home)).unwrap();
        assert_eq!(dest, home.join("proj").join("my-app"));
    }

    #[test]
    fn rename_relative_and_tilde_paths() {
        let (_t, home, ws) = fixture();
        let dest = validate_rename_with_home(&ws, "../renamed", "s1", Some(&home)).unwrap();
        assert_eq!(dest, home.join("proj").join("renamed"));
        let dest = validate_rename_with_home(&ws, "./../x/../y", "s1", Some(&home)).unwrap();
        assert_eq!(dest, home.join("proj").join("y"));
        let dest = validate_rename_with_home(&ws, "~/moved", "s1", Some(&home)).unwrap();
        assert_eq!(dest, home.join("moved"));
        // Switch resolves relative to the workspace itself.
        let dest = validate_switch_with_home(&ws, "sub/dir", Some(&home)).unwrap();
        assert_eq!(dest, ws.join("sub").join("dir"));
        let dest = validate_switch_with_home(&ws, "~", Some(&home)).unwrap();
        assert_eq!(dest, home);
    }

    #[test]
    fn rename_guardrails() {
        let (_t, home, ws) = fixture();
        let err = |cur: &Path, t: &str| {
            validate_rename_with_home(cur, t, "s1", Some(&home))
                .unwrap_err()
                .to_string()
        };
        assert!(err(&ws, "  ").contains("needs a target"));
        let e = err(&home, "x");
        assert!(e.contains("home directory") && e.contains("zoe workspace switch"), "{e}");
        assert!(err(home.parent().unwrap(), "x").contains("contains your home"));
        assert!(err(Path::new("/"), "x").contains("filesystem root"));
        let desktop = home.join("Desktop");
        fs::create_dir_all(&desktop).unwrap();
        assert!(err(&desktop, "x").contains("top-level home folder"));
        assert!(err(&ws, "./inner").contains("into itself"));
        assert!(err(&ws, ".").contains("already at"));
        fs::create_dir_all(home.join("proj").join("taken")).unwrap();
        let e = err(&ws, "taken");
        assert!(e.contains("already exists") && e.contains("zoe workspace switch"), "{e}");
        assert!(err(&ws, "../missing/child").contains("does not exist"));
    }

    #[test]
    fn switch_guardrails() {
        let (_t, home, ws) = fixture();
        fs::write(ws.join("file.txt"), "x").unwrap();
        let e = |t: &str| validate_switch_with_home(&ws, t, Some(&home)).unwrap_err().to_string();
        assert!(e("").contains("needs a target"));
        assert!(e(".").contains("already in"));
        assert!(e("file.txt").contains("not a directory"));
        assert!(e("file.txt/sub").contains("not a directory"));
    }

    #[test]
    fn rename_workspace_moves_dir_with_zoe_state() {
        let (_t, home, ws) = fixture();
        fs::write(ws.join(".zoe").join("sessions").join("s1.jsonl"), "{}\n").unwrap();
        let res = rename_workspace_with_home(&ws, "new-name", "s1", Some(&home)).unwrap();
        assert_eq!(res.old_workdir, ws);
        assert_eq!(res.new_workdir, home.join("proj").join("new-name"));
        assert_eq!(res.action, WorkspaceAction::Rename);
        assert!(!ws.exists());
        assert!(res.new_workdir.join(".zoe/sessions/s1.jsonl").is_file());
    }

    fn meta_line(id: &str, parent: Option<&str>) -> String {
        let mut v = serde_json::json!({
            "kind": "meta", "id": id, "workdir": "/x", "model": "m", "created_unix_ms": 0
        });
        if let Some(p) = parent {
            v["parent_session_id"] = p.into();
        }
        format!("{v}\n")
    }

    #[test]
    fn switch_workspace_moves_session_chain_and_isolates_brief_of_shared_workspace() {
        let (_t, home, ws) = fixture();
        let sessions = ws.join(".zoe/sessions");
        fs::write(sessions.join("child.jsonl"), meta_line("child", Some("parent"))).unwrap();
        fs::write(sessions.join("child.blobs"), "BLOB-C").unwrap();
        fs::write(sessions.join("parent.jsonl"), meta_line("parent", Some("child"))).unwrap();
        fs::write(sessions.join("parent.blobs"), "BLOB-P").unwrap();
        fs::write(sessions.join("unrelated.jsonl"), meta_line("unrelated", None)).unwrap();
        fs::write(sessions.join("unrelated.blobs"), "BLOB-U").unwrap();
        fs::write(ws.join(".zoe/brief.md"), "old brief").unwrap();
        fs::write(ws.join(".zoe/history.md"), "old history").unwrap();

        let target = home.join("other");
        let res = switch_workspace_with_home(&ws, "~/other", "child", Some(&home)).unwrap();
        assert_eq!(res.new_workdir, target);
        assert_eq!(res.action, WorkspaceAction::Switch);
        let ns = target.join(".zoe/sessions");
        assert_eq!(fs::read_to_string(ns.join("child.blobs")).unwrap(), "BLOB-C");
        assert_eq!(fs::read_to_string(ns.join("parent.blobs")).unwrap(), "BLOB-P");
        assert!(ns.join("child.jsonl").is_file());
        assert!(ns.join("parent.jsonl").is_file());
        assert!(!ns.join("unrelated.jsonl").exists());
        // The old workspace had another session: its brief/history must not leak.
        assert!(!target.join(".zoe/brief.md").exists());
        assert!(!target.join(".zoe/history.md").exists());

        // Only the unrelated session (and the workspace's own brief/history) stays behind.
        let mut left: Vec<_> = fs::read_dir(&sessions)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(left, ["unrelated.blobs", "unrelated.jsonl"]);
        assert_eq!(fs::read_to_string(ws.join(".zoe/brief.md")).unwrap(), "old brief");
        assert_eq!(fs::read_to_string(ws.join(".zoe/history.md")).unwrap(), "old history");
    }

    #[test]
    fn switch_workspace_carries_brief_of_sole_session_without_overwriting() {
        let (_t, home, ws) = fixture();
        let sessions = ws.join(".zoe/sessions");
        fs::write(sessions.join("child.jsonl"), meta_line("child", Some("parent"))).unwrap();
        fs::write(sessions.join("parent.jsonl"), meta_line("parent", None)).unwrap();
        fs::write(ws.join(".zoe/brief.md"), "old brief").unwrap();
        fs::write(ws.join(".zoe/history.md"), "old history").unwrap();
        let target = home.join("other");
        fs::create_dir_all(target.join(".zoe")).unwrap();
        fs::write(target.join(".zoe/history.md"), "keep me").unwrap();

        switch_workspace_with_home(&ws, "~/other", "child", Some(&home)).unwrap();
        assert_eq!(fs::read_to_string(target.join(".zoe/brief.md")).unwrap(), "old brief");
        assert_eq!(fs::read_to_string(target.join(".zoe/history.md")).unwrap(), "keep me");
        assert_eq!(fs::read_dir(&sessions).unwrap().count(), 0);
    }

    #[test]
    fn switch_workspace_failure_rolls_back_and_keeps_sources() {
        let (_t, home, ws) = fixture();
        let sessions = ws.join(".zoe/sessions");
        fs::write(sessions.join("s1.jsonl"), meta_line("s1", None)).unwrap();
        fs::write(sessions.join("s1.blobs"), "BLOB").unwrap();
        let ns = home.join("other/.zoe/sessions");
        fs::create_dir_all(&ns).unwrap();
        fs::write(ns.join("s1.blobs"), "DIFFERENT").unwrap();

        let e = switch_workspace_with_home(&ws, "~/other", "s1", Some(&home))
            .unwrap_err()
            .to_string();
        assert!(e.contains("different contents"), "{e}");
        assert!(sessions.join("s1.jsonl").is_file() && sessions.join("s1.blobs").is_file());
        assert!(!ns.join("s1.jsonl").exists());

        // An identical leftover at the destination is fine; the source still goes away.
        fs::write(ns.join("s1.blobs"), "BLOB").unwrap();
        switch_workspace_with_home(&ws, "~/other", "s1", Some(&home)).unwrap();
        assert!(ns.join("s1.jsonl").is_file());
        assert_eq!(fs::read_dir(&sessions).unwrap().count(), 0);
    }

    #[test]
    fn switch_workspace_keeps_ancestors_that_remaining_sessions_need() {
        let (_t, home, ws) = fixture();
        let sessions = ws.join(".zoe/sessions");
        for (id, parent) in [
            ("root", None),
            ("mid", Some("root")),
            ("tip", Some("mid")),
            ("fork", Some("mid")),
        ] {
            fs::write(sessions.join(format!("{id}.jsonl")), meta_line(id, parent)).unwrap();
            fs::write(sessions.join(format!("{id}.blobs")), id).unwrap();
        }
        switch_workspace_with_home(&ws, "~/other", "tip", Some(&home)).unwrap();
        let ns = home.join("other/.zoe/sessions");
        for id in ["root", "mid", "tip"] {
            assert!(ns.join(format!("{id}.jsonl")).is_file(), "{id}");
        }
        for id in ["root", "mid", "fork"] {
            assert!(sessions.join(format!("{id}.jsonl")).is_file(), "{id}");
            assert!(sessions.join(format!("{id}.blobs")).is_file(), "{id}");
        }
        assert!(!sessions.join("tip.jsonl").exists() && !sessions.join("tip.blobs").exists());
    }

    #[cfg(unix)]
    #[test]
    fn switch_workspace_never_deletes_from_a_shared_sessions_dir() {
        let (_t, home, ws) = fixture();
        let src = ws.join(".zoe/sessions/s1.jsonl");
        fs::write(&src, meta_line("s1", None)).unwrap();
        let target = home.join("other");
        fs::create_dir_all(&target).unwrap();
        std::os::unix::fs::symlink(ws.join(".zoe"), target.join(".zoe")).unwrap();
        switch_workspace_with_home(&ws, "~/other", "s1", Some(&home)).unwrap();
        assert!(src.is_file());
    }

    #[test]
    fn scratch_workspaces_are_unique_canonical_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("nested").join("scratch");
        let dirs: HashSet<PathBuf> =
            (0..5).map(|_| create_scratch_workspace_in(&root).unwrap()).collect();
        assert_eq!(dirs.len(), 5);
        for d in &dirs {
            assert!(d.is_dir());
            assert_eq!(*d, canon(d));
            assert_eq!(d.parent().unwrap(), canon(&root));
            // `YYYYMMDD-HHMMSS-xxxxxx`
            let name = d.file_name().unwrap().to_str().unwrap();
            let lens: Vec<usize> = name.split('-').map(str::len).collect();
            assert_eq!(lens, [8, 6, 6], "{name}");
            assert!(!is_protected_dir(d));
        }
    }

    #[test]
    fn protected_dirs() {
        assert!(is_protected_dir(Path::new("/")));
        assert!(is_protected_dir(Path::new("/tmp")));
        assert!(is_protected_dir(Path::new("/usr")));
        if let Some(h) = home_dir() {
            assert!(is_protected_dir(&h));
        }
        let tmp = tempfile::tempdir().unwrap();
        assert!(!is_protected_dir(tmp.path()));
    }

    #[test]
    fn switch_workspace_creates_missing_target() {
        let (_t, home, ws) = fixture();
        fs::write(ws.join(".zoe/sessions/s1.jsonl"), meta_line("s1", None)).unwrap();
        let res = switch_workspace_with_home(&ws, "../fresh/deep", "s1", Some(&home)).unwrap();
        assert_eq!(res.new_workdir, home.join("proj/fresh/deep"));
        assert!(res.new_workdir.join(".zoe/sessions/s1.jsonl").is_file());
    }

    #[test]
    fn shell_quote_escapes_single_quotes() {
        assert_eq!(shell_quote(Path::new("/a/it's")), r"'/a/it'\''s'");
    }
}
