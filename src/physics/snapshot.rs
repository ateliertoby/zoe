use anyhow::{Context, Result};
#[cfg(target_os = "macos")]
use anyhow::bail;
use serde::{Deserialize, Serialize};
use similar::{ChangeTag, TextDiff};
use std::collections::{BTreeMap, BTreeSet};
#[cfg(target_os = "macos")]
use std::ffi::CString;
use std::fs::{self, OpenOptions};
use std::io::{IsTerminal, Write};
#[cfg(target_os = "macos")]
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use walkdir::WalkDir;

/// How files are cloned into the snapshot store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CloneBackend {
    /// macOS APFS `clonefile(2)` — zero-byte Copy-on-Write block sharing.
    ApfsCow,
    /// Linux `FICLONE` ioctl (Btrfs / XFS) — zero-byte Copy-on-Write reflink.
    LinuxReflink,
    /// Portable file copy fallback (e.g. Linux ext4 or cross-volume).
    CopyFallback,
}

/// Metadata recorded per relative path in a snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EntryKind {
    File {
        size: u64,
        ino: u64,
        mtime_sec: i64,
        mtime_nsec: i64,
        ctime_sec: i64,
        ctime_nsec: i64,
        mode: u32,
        /// Path to the immutable CoW clone relative to `store_dir`.
        blob: String,
    },
    Dir {
        mode: u32,
    },
    Symlink {
        target: String,
    },
}

/// Summary of what changed in a single step relative to its parent.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StepDiff {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub deleted: Vec<String>,
}

impl StepDiff {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.modified.is_empty() && self.deleted.is_empty()
    }

    pub fn total_changes(&self) -> usize {
        self.added.len() + self.modified.len() + self.deleted.len()
    }
}

/// One point in the workspace timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub step: usize,
    pub parent: Option<usize>,
    pub label: String,
    pub ts_unix_ms: u128,
    pub duration_ms: u128,
    pub entries: BTreeMap<String, EntryKind>,
    pub diff: StepDiff,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Timeline {
    pub workdir: PathBuf,
    pub ignore_dirs: Vec<String>,
    pub current_step: usize,
    pub snapshots: Vec<Snapshot>,
}

/// Append-only JSONL timeline record so large workspaces only persist per-step deltas.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum TimelineRecord {
    Header {
        workdir: PathBuf,
        ignore_dirs: Vec<String>,
    },
    Snapshot {
        step: usize,
        parent: Option<usize>,
        label: String,
        ts_unix_ms: u64,
        duration_ms: u64,
        entries: BTreeMap<String, EntryKind>,
        diff: StepDiff,
    },
    Delta {
        step: usize,
        parent: usize,
        label: String,
        ts_unix_ms: u64,
        duration_ms: u64,
        upsert: BTreeMap<String, EntryKind>,
        remove: Vec<String>,
        diff: StepDiff,
    },
    Head {
        current_step: usize,
    },
}

/// A contiguous byte range where two files differ.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ByteHunk {
    pub offset: usize,
    pub old_bytes: Vec<u8>,
    pub new_bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub enum DiffContent {
    Text(String),
    Bytes {
        old_len: usize,
        new_len: usize,
        total_differing_bytes: usize,
        hunks: Vec<ByteHunk>,
    },
    MetadataOnly(String),
}

#[derive(Debug, Clone)]
pub struct FileDiff {
    pub path: String,
    pub status: &'static str, // "added" | "modified" | "deleted"
    pub content: DiffContent,
}

#[derive(Debug, Clone, Default)]
pub struct RewindReport {
    pub target_step: usize,
    pub restored: usize,
    pub removed: usize,
    pub duration_ms: u128,
}

/// Per-command snapshot engine backed by APFS `clonefile(2)` CoW clones.
pub struct SnapshotEngine {
    workdir: PathBuf,
    store_dir: PathBuf,
    timeline: Timeline,
}

impl SnapshotEngine {
    /// Default directories skipped during per-command scans (build & engine caches).
    /// `.git` is intentionally NOT ignored so destructive git commands are 100% restorable.
    pub fn default_ignores() -> Vec<String> {
        [
            ".zoe",
            "target",
            "node_modules",
            ".venv",
            "venv",
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            "dist",
            "build",
            ".next",
            ".nuxt",
            ".turbo",
            ".parcel-cache",
            ".gradle",
            "Pods",
            "DerivedData",
            "Library",
            "Temp",
            "Intermediate",
            "DerivedDataCache",
            "Saved",
            ".cache",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    }

    /// Open an existing timeline store or initialize step 0 (baseline).
    pub fn open_or_init(workdir: impl AsRef<Path>, store_dir: impl AsRef<Path>) -> Result<Self> {
        Self::open_or_init_with_ignores(workdir, store_dir, Self::default_ignores())
    }

    pub fn open_or_init_with_ignores(
        workdir: impl AsRef<Path>,
        store_dir: impl AsRef<Path>,
        mut ignore_dirs: Vec<String>,
    ) -> Result<Self> {
        let workdir = fs::canonicalize(workdir.as_ref())
            .with_context(|| format!("canonicalize workdir {}", workdir.as_ref().display()))?;
        let store_dir = store_dir.as_ref().to_path_buf();
        fs::create_dir_all(&store_dir)
            .with_context(|| format!("create snapshot store {}", store_dir.display()))?;
        let store_dir = fs::canonicalize(&store_dir)?;

        merge_ignore_rules(&mut ignore_dirs, load_zoeignore(&workdir));

        let jsonl_path = store_dir.join("timeline.jsonl");
        let legacy_path = store_dir.join("timeline.json");
        if jsonl_path.exists() {
            let mut timeline = load_timeline_jsonl(&jsonl_path)?;
            merge_ignore_rules(&mut timeline.ignore_dirs, load_zoeignore(&workdir));
            return Ok(Self {
                workdir,
                store_dir,
                timeline,
            });
        }
        if legacy_path.exists() {
            let raw = fs::read_to_string(&legacy_path)?;
            let mut timeline: Timeline = serde_json::from_str(&raw)?;
            merge_ignore_rules(&mut timeline.ignore_dirs, load_zoeignore(&workdir));
            return Ok(Self {
                workdir,
                store_dir,
                timeline,
            });
        }

        let mut engine = Self {
            workdir: workdir.clone(),
            store_dir,
            timeline: Timeline {
                workdir,
                ignore_dirs,
                current_step: 0,
                snapshots: Vec::new(),
            },
        };
        let show_progress = std::io::stderr().is_terminal();
        engine.capture_internal("baseline", None, show_progress)?;
        Ok(engine)
    }

    pub fn timeline(&self) -> &Timeline {
        &self.timeline
    }

    pub fn store_dir(&self) -> &Path {
        &self.store_dir
    }

    /// Capture a new snapshot after a command finishes.
    pub fn capture(&mut self, label: impl Into<String>) -> Result<&Snapshot> {
        let parent = Some(self.timeline.current_step);
        self.capture_internal(&label.into(), parent, false)?;
        Ok(self.timeline.snapshots.last().unwrap())
    }

    fn capture_internal(
        &mut self,
        label: &str,
        parent_idx: Option<usize>,
        show_progress: bool,
    ) -> Result<()> {
        let started = SystemTime::now();
        let started_inst = Instant::now();
        let step = self.timeline.snapshots.len();
        let prev_entries = parent_idx.map(|i| &self.timeline.snapshots[i].entries);

        // If a previous run was interrupted (e.g. Ctrl+C) while capturing this
        // uncommitted step, remove its partial blob tree so `clonefile(2)` never
        // fails with EEXIST on retry.
        let step_blob_dir = self.store_dir.join("blobs").join(step.to_string());
        if step_blob_dir.exists() {
            fs::remove_dir_all(&step_blob_dir).with_context(|| {
                format!("clean partial snapshot dir {}", step_blob_dir.display())
            })?;
        }

        let mut entries = BTreeMap::new();
        let mut diff = StepDiff::default();
        let mut to_clone: Vec<(PathBuf, PathBuf)> = Vec::new();
        let mut progress = StartupProgress::new(show_progress, started_inst);
        let mut scanned: usize = 0;

        for entry in self.walk_workdir() {
            let path = entry.path();
            let Ok(rel) = path.strip_prefix(&self.workdir) else {
                continue;
            };
            if rel.as_os_str().is_empty() {
                continue;
            }
            scanned += 1;
            if scanned % 256 == 0 {
                progress.update_scan(scanned);
            }

            let rel_str = rel.to_string_lossy().into_owned();
            let meta = fs::symlink_metadata(path)
                .with_context(|| format!("lstat {}", path.display()))?;
            let ft = meta.file_type();

            if ft.is_symlink() {
                let target = fs::read_link(path)?.to_string_lossy().into_owned();
                let kind = EntryKind::Symlink { target };
                if let Some(prev) = prev_entries {
                    match prev.get(&rel_str) {
                        None => diff.added.push(rel_str.clone()),
                        Some(old) if old != &kind => diff.modified.push(rel_str.clone()),
                        _ => {}
                    }
                }
                entries.insert(rel_str, kind);
            } else if ft.is_dir() {
                let kind = EntryKind::Dir {
                    mode: meta.mode() & 0o7777,
                };
                entries.insert(rel_str, kind);
            } else if ft.is_file() {
                let size = meta.len();
                let ino = meta.ino();
                let mtime_sec = meta.mtime();
                let mtime_nsec = meta.mtime_nsec();
                let ctime_sec = meta.ctime();
                let ctime_nsec = meta.ctime_nsec();
                let mode = meta.mode() & 0o7777;

                // Fast path: if inode + size + mtime + ctime + mode are identical,
                // APFS guarantees file content did not change — reuse existing blob.
                let reused_blob = prev_entries.and_then(|prev| match prev.get(&rel_str) {
                    Some(EntryKind::File {
                        size: ps,
                        ino: pi,
                        mtime_sec: pms,
                        mtime_nsec: pmn,
                        ctime_sec: pcs,
                        ctime_nsec: pcn,
                        mode: pm,
                        blob,
                    }) if *ps == size
                        && *pi == ino
                        && *pms == mtime_sec
                        && *pmn == mtime_nsec
                        && *pcs == ctime_sec
                        && *pcn == ctime_nsec
                        && *pm == mode =>
                    {
                        Some(blob.clone())
                    }
                    _ => None,
                });

                let blob = if let Some(existing) = reused_blob {
                    existing
                } else {
                    if let Some(prev) = prev_entries {
                        if prev.contains_key(&rel_str) {
                            diff.modified.push(rel_str.clone());
                        } else {
                            diff.added.push(rel_str.clone());
                        }
                    }
                    let blob_rel = format!("blobs/{step}/{rel_str}");
                    let blob_abs = self.store_dir.join(&blob_rel);
                    to_clone.push((path.to_path_buf(), blob_abs));
                    blob_rel
                };

                entries.insert(
                    rel_str,
                    EntryKind::File {
                        size,
                        ino,
                        mtime_sec,
                        mtime_nsec,
                        ctime_sec,
                        ctime_nsec,
                        mode,
                        blob,
                    },
                );
            }
        }

        // Materialize blobs (parallelized for large batches such as initial baselines).
        if !to_clone.is_empty() {
            let mut parent_dirs: BTreeSet<&Path> = BTreeSet::new();
            for (_, dst) in &to_clone {
                if let Some(p) = dst.parent() {
                    parent_dirs.insert(p);
                }
            }
            for dir in parent_dirs {
                fs::create_dir_all(dir)?;
            }

            if to_clone.len() <= 32 {
                for (src, dst) in &to_clone {
                    clone_file(src, dst)?;
                }
            } else {
                let total = to_clone.len();
                let next_idx = AtomicUsize::new(0);
                let completed = AtomicUsize::new(0);
                let abort = AtomicBool::new(false);
                let threads = std::thread::available_parallelism()
                    .map(|n| n.get().clamp(2, 8))
                    .unwrap_or(4)
                    .min(total);
                let first_err: std::sync::Mutex<Option<anyhow::Error>> =
                    std::sync::Mutex::new(None);

                std::thread::scope(|s| {
                    for _ in 0..threads {
                        s.spawn(|| loop {
                            if abort.load(Ordering::Relaxed) {
                                break;
                            }
                            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= total {
                                break;
                            }
                            let (src, dst) = &to_clone[idx];
                            if let Err(e) = clone_file(src, dst) {
                                abort.store(true, Ordering::Relaxed);
                                let mut guard = first_err.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                break;
                            }
                            completed.fetch_add(1, Ordering::Relaxed);
                        });
                    }
                    if progress.enabled {
                        loop {
                            let done = completed.load(Ordering::Relaxed);
                            progress.update_clone(done, total);
                            if done >= total || abort.load(Ordering::Relaxed) {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(80));
                        }
                    }
                });

                if let Some(err) = first_err.into_inner().unwrap() {
                    progress.finish();
                    return Err(err);
                }
            }
        }

        if let Some(prev) = prev_entries {
            for (rel_str, old_kind) in prev {
                if !entries.contains_key(rel_str) && !matches!(old_kind, EntryKind::Dir { .. }) {
                    diff.deleted.push(rel_str.clone());
                }
            }
        }
        diff.added.sort();
        diff.modified.sort();
        diff.deleted.sort();

        let duration_ms = started.elapsed().unwrap_or_default().as_millis();
        let ts_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();

        let snapshot = Snapshot {
            step,
            parent: parent_idx,
            label: label.to_string(),
            ts_unix_ms,
            duration_ms,
            entries,
            diff,
        };
        self.timeline.snapshots.push(snapshot);
        self.timeline.current_step = step;

        let persist_res = self.persist_after_capture(step, parent_idx);
        progress.finish();
        persist_res?;
        Ok(())
    }

    /// Compute exact text or byte-level diff between any two snapshots.
    pub fn diff(&self, from_step: usize, to_step: usize, force_bytes: bool) -> Result<Vec<FileDiff>> {
        let from = self
            .timeline
            .snapshots
            .get(from_step)
            .with_context(|| format!("unknown snapshot step {from_step}"))?;
        let to = self
            .timeline
            .snapshots
            .get(to_step)
            .with_context(|| format!("unknown snapshot step {to_step}"))?;

        let all_paths: BTreeSet<&String> = from.entries.keys().chain(to.entries.keys()).collect();
        let mut results = Vec::new();

        for path in all_paths {
            match (from.entries.get(path), to.entries.get(path)) {
                (None, Some(EntryKind::Dir { .. })) | (Some(EntryKind::Dir { .. }), None) => {}
                (Some(EntryKind::Dir { .. }), Some(EntryKind::Dir { .. })) => {}
                (None, Some(new_e)) => {
                    let content = self.diff_entries(None, Some(new_e), force_bytes)?;
                    results.push(FileDiff {
                        path: path.clone(),
                        status: "added",
                        content,
                    });
                }
                (Some(old_e), None) => {
                    let content = self.diff_entries(Some(old_e), None, force_bytes)?;
                    results.push(FileDiff {
                        path: path.clone(),
                        status: "deleted",
                        content,
                    });
                }
                (Some(old_e), Some(new_e)) if old_e != new_e => {
                    // Check if same blob (e.g. only mtime/inode changed with identical content)
                    if let (
                        EntryKind::File { blob: b1, .. },
                        EntryKind::File { blob: b2, .. },
                    ) = (old_e, new_e)
                    {
                        if b1 == b2 {
                            continue;
                        }
                    }
                    let content = self.diff_entries(Some(old_e), Some(new_e), force_bytes)?;
                    results.push(FileDiff {
                        path: path.clone(),
                        status: "modified",
                        content,
                    });
                }
                _ => {}
            }
        }
        Ok(results)
    }

    fn diff_entries(
        &self,
        old: Option<&EntryKind>,
        new: Option<&EntryKind>,
        force_bytes: bool,
    ) -> Result<DiffContent> {
        let old_bytes = match old {
            Some(EntryKind::File { blob, .. }) => fs::read(self.store_dir.join(blob))?,
            Some(EntryKind::Symlink { target }) => {
                return Ok(DiffContent::MetadataOnly(format!("symlink -> {target}")));
            }
            _ => Vec::new(),
        };
        let new_bytes = match new {
            Some(EntryKind::File { blob, .. }) => fs::read(self.store_dir.join(blob))?,
            Some(EntryKind::Symlink { target }) => {
                return Ok(DiffContent::MetadataOnly(format!("symlink -> {target}")));
            }
            _ => Vec::new(),
        };

        const MAX_TEXT_DIFF_BYTES: usize = 1024 * 1024;
        if !force_bytes
            && old_bytes.len() <= MAX_TEXT_DIFF_BYTES
            && new_bytes.len() <= MAX_TEXT_DIFF_BYTES
            && !old_bytes.contains(&0)
            && !new_bytes.contains(&0)
        {
            if let (Ok(old_str), Ok(new_str)) =
                (std::str::from_utf8(&old_bytes), std::str::from_utf8(&new_bytes))
            {
                let diff = TextDiff::from_lines(old_str, new_str);
                let mut out = String::new();
                for hunk in diff.unified_diff().context_radius(3).iter_hunks() {
                    out.push_str(&format!("{}\n", hunk.header()));
                    for change in hunk.iter_changes() {
                        let sign = match change.tag() {
                            ChangeTag::Delete => '-',
                            ChangeTag::Insert => '+',
                            ChangeTag::Equal => ' ',
                        };
                        out.push(sign);
                        out.push_str(change.value());
                        if !change.value().ends_with('\n') {
                            out.push('\n');
                        }
                    }
                }
                return Ok(DiffContent::Text(out));
            }
        }

        let (hunks, total_differing_bytes) = compute_byte_diff(&old_bytes, &new_bytes, 64);
        Ok(DiffContent::Bytes {
            old_len: old_bytes.len(),
            new_len: new_bytes.len(),
            total_differing_bytes,
            hunks,
        })
    }

    /// Instantly restore `workdir` to the exact state of `target_step`.
    /// All snapshots remain in the store so you can jump to any step non-destructively.
    pub fn rewind(&mut self, target_step: usize) -> Result<RewindReport> {
        let started = SystemTime::now();
        let target = self
            .timeline
            .snapshots
            .get(target_step)
            .with_context(|| format!("unknown snapshot step {target_step}"))?
            .clone();

        let mut report = RewindReport {
            target_step,
            ..Default::default()
        };

        // 1. Collect current live entries in workdir (deepest paths first for clean dir removal).
        let mut live_paths: Vec<(String, PathBuf, bool)> = Vec::new();
        for entry in self.walk_workdir() {
            let path = entry.path();
            let Ok(rel) = path.strip_prefix(&self.workdir) else {
                continue;
            };
            if rel.as_os_str().is_empty() {
                continue;
            }
            let is_dir = fs::symlink_metadata(path)
                .map(|m| m.file_type().is_dir())
                .unwrap_or(false);
            live_paths.push((rel.to_string_lossy().into_owned(), path.to_path_buf(), is_dir));
        }

        // Remove anything not in target snapshot (or whose kind changed, e.g. file <-> dir).
        live_paths.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        for (rel, abs, is_dir) in &live_paths {
            let keep = match target.entries.get(rel) {
                Some(EntryKind::Dir { .. }) => *is_dir,
                Some(EntryKind::File { .. }) | Some(EntryKind::Symlink { .. }) => !*is_dir,
                None => false,
            };
            if !keep {
                if *is_dir {
                    let _ = fs::remove_dir_all(abs);
                } else {
                    let _ = fs::remove_file(abs);
                }
                report.removed += 1;
            }
        }

        // 2. Restore directories first.
        for (rel, kind) in &target.entries {
            if let EntryKind::Dir { mode } = kind {
                let dst = self.workdir.join(rel);
                fs::create_dir_all(&dst)?;
                let _ = fs::set_permissions(&dst, fs::Permissions::from_mode(*mode));
            }
        }

        // 3. Restore files & symlinks via atomic CoW clonefile + rename.
        for (rel, kind) in &target.entries {
            let dst = self.workdir.join(rel);
            match kind {
                EntryKind::Dir { .. } => {}
                EntryKind::Symlink { target: link_target } => {
                    let needs_restore = match fs::read_link(&dst) {
                        Ok(cur) => cur.to_string_lossy() != *link_target,
                        Err(_) => true,
                    };
                    if needs_restore {
                        let _ = fs::remove_file(&dst);
                        if let Some(p) = dst.parent() {
                            fs::create_dir_all(p)?;
                        }
                        std::os::unix::fs::symlink(link_target, &dst)?;
                        report.restored += 1;
                    }
                }
                EntryKind::File {
                    size,
                    ino,
                    mtime_sec,
                    mtime_nsec,
                    ctime_sec,
                    ctime_nsec,
                    mode,
                    blob,
                } => {
                    let unchanged = fs::symlink_metadata(&dst).ok().is_some_and(|m| {
                        m.file_type().is_file()
                            && m.len() == *size
                            && m.ino() == *ino
                            && m.mtime() == *mtime_sec
                            && m.mtime_nsec() == *mtime_nsec
                            && m.ctime() == *ctime_sec
                            && m.ctime_nsec() == *ctime_nsec
                            && (m.mode() & 0o7777) == *mode
                    });
                    if unchanged {
                        continue;
                    }
                    if let Some(parent) = dst.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    let blob_abs = self.store_dir.join(blob);
                    let tmp = dst.with_file_name(format!(
                        ".zoe-restore-{}-{}",
                        std::process::id(),
                        dst.file_name().unwrap_or_default().to_string_lossy()
                    ));
                    let _ = fs::remove_file(&tmp);
                    clone_file(&blob_abs, &tmp)?;
                    let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(*mode));
                    fs::rename(&tmp, &dst)?;
                    report.restored += 1;
                }
            }
        }

        self.timeline.current_step = target_step;
        self.persist_head(target_step)?;
        report.duration_ms = started.elapsed().unwrap_or_default().as_millis();
        Ok(report)
    }

    fn walk_workdir(&self) -> impl Iterator<Item = walkdir::DirEntry> + '_ {
        let store_dir = self.store_dir.clone();
        let workdir = self.workdir.clone();
        let ignores = self.timeline.ignore_dirs.clone();
        WalkDir::new(&self.workdir)
            .into_iter()
            .filter_entry(move |e| {
                if e.depth() == 0 {
                    return true;
                }
                if e.path() == store_dir {
                    return false;
                }
                let is_dir = e.file_type().is_dir();
                let name = e.file_name().to_string_lossy();
                let rel = e
                    .path()
                    .strip_prefix(&workdir)
                    .ok()
                    .map(|p| p.to_string_lossy());
                !matches_ignore_rule(&ignores, name.as_ref(), rel.as_deref(), is_dir)
            })
            .filter_map(|e| e.ok())
    }

    fn timeline_jsonl_path(&self) -> PathBuf {
        self.store_dir.join("timeline.jsonl")
    }

    fn persist_after_capture(&self, step: usize, parent_idx: Option<usize>) -> Result<()> {
        let jsonl_path = self.timeline_jsonl_path();
        if !jsonl_path.exists() {
            // Fresh timeline (step 0) or one-time migration from legacy timeline.json.
            self.write_full_timeline_jsonl()?;
            let legacy = self.store_dir.join("timeline.json");
            if legacy.exists() {
                let _ = fs::remove_file(&legacy);
            }
            return Ok(());
        }

        let snap = &self.timeline.snapshots[step];
        let record = match parent_idx.and_then(|p| self.timeline.snapshots.get(p).map(|ps| (p, ps)))
        {
            Some((parent, parent_snap)) => {
                let mut upsert = BTreeMap::new();
                for (k, v) in &snap.entries {
                    if parent_snap.entries.get(k) != Some(v) {
                        upsert.insert(k.clone(), v.clone());
                    }
                }
                let remove: Vec<String> = parent_snap
                    .entries
                    .keys()
                    .filter(|k| !snap.entries.contains_key(*k))
                    .cloned()
                    .collect();
                TimelineRecord::Delta {
                    step: snap.step,
                    parent,
                    label: snap.label.clone(),
                    ts_unix_ms: snap.ts_unix_ms as u64,
                    duration_ms: snap.duration_ms as u64,
                    upsert,
                    remove,
                    diff: snap.diff.clone(),
                }
            }
            None => TimelineRecord::Snapshot {
                step: snap.step,
                parent: snap.parent,
                label: snap.label.clone(),
                ts_unix_ms: snap.ts_unix_ms as u64,
                duration_ms: snap.duration_ms as u64,
                entries: snap.entries.clone(),
                diff: snap.diff.clone(),
            },
        };
        append_timeline_record(&jsonl_path, &record)
    }

    fn persist_head(&self, current_step: usize) -> Result<()> {
        let jsonl_path = self.timeline_jsonl_path();
        if !jsonl_path.exists() {
            self.write_full_timeline_jsonl()?;
            let legacy = self.store_dir.join("timeline.json");
            if legacy.exists() {
                let _ = fs::remove_file(&legacy);
            }
            return Ok(());
        }
        append_timeline_record(&jsonl_path, &TimelineRecord::Head { current_step })
    }

    fn write_full_timeline_jsonl(&self) -> Result<()> {
        let path = self.timeline_jsonl_path();
        let tmp = self.store_dir.join("timeline.jsonl.tmp");
        let mut buf = Vec::new();

        let header = TimelineRecord::Header {
            workdir: self.timeline.workdir.clone(),
            ignore_dirs: self.timeline.ignore_dirs.clone(),
        };
        serde_json::to_writer(&mut buf, &header)?;
        buf.push(b'\n');

        for snap in &self.timeline.snapshots {
            let record = match snap
                .parent
                .and_then(|p| self.timeline.snapshots.get(p).map(|ps| (p, ps)))
            {
                Some((parent, parent_snap)) => {
                    let mut upsert = BTreeMap::new();
                    for (k, v) in &snap.entries {
                        if parent_snap.entries.get(k) != Some(v) {
                            upsert.insert(k.clone(), v.clone());
                        }
                    }
                    let remove: Vec<String> = parent_snap
                        .entries
                        .keys()
                        .filter(|k| !snap.entries.contains_key(*k))
                        .cloned()
                        .collect();
                    TimelineRecord::Delta {
                        step: snap.step,
                        parent,
                        label: snap.label.clone(),
                        ts_unix_ms: snap.ts_unix_ms as u64,
                        duration_ms: snap.duration_ms as u64,
                        upsert,
                        remove,
                        diff: snap.diff.clone(),
                    }
                }
                None => TimelineRecord::Snapshot {
                    step: snap.step,
                    parent: snap.parent,
                    label: snap.label.clone(),
                    ts_unix_ms: snap.ts_unix_ms as u64,
                    duration_ms: snap.duration_ms as u64,
                    entries: snap.entries.clone(),
                    diff: snap.diff.clone(),
                },
            };
            serde_json::to_writer(&mut buf, &record)?;
            buf.push(b'\n');
        }

        if self
            .timeline
            .snapshots
            .last()
            .is_some_and(|s| s.step != self.timeline.current_step)
        {
            let head = TimelineRecord::Head {
                current_step: self.timeline.current_step,
            };
            serde_json::to_writer(&mut buf, &head)?;
            buf.push(b'\n');
        }

        fs::write(&tmp, buf)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }
}

fn append_timeline_record(path: &Path, record: &TimelineRecord) -> Result<()> {
    let mut line = serde_json::to_vec(record)?;
    line.push(b'\n');
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    f.write_all(&line)?;
    Ok(())
}

fn load_timeline_jsonl(path: &Path) -> Result<Timeline> {
    let raw = fs::read_to_string(path)?;
    let mut workdir = PathBuf::new();
    let mut ignore_dirs = Vec::new();
    let mut current_step = 0usize;
    let mut snapshots: Vec<Snapshot> = Vec::new();

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: TimelineRecord = serde_json::from_str(trimmed)
            .with_context(|| format!("parse timeline record in {}", path.display()))?;
        match rec {
            TimelineRecord::Header {
                workdir: wd,
                ignore_dirs: ig,
            } => {
                workdir = wd;
                ignore_dirs = ig;
            }
            TimelineRecord::Snapshot {
                step,
                parent,
                label,
                ts_unix_ms,
                duration_ms,
                entries,
                diff,
            } => {
                current_step = step;
                snapshots.push(Snapshot {
                    step,
                    parent,
                    label,
                    ts_unix_ms: ts_unix_ms as u128,
                    duration_ms: duration_ms as u128,
                    entries,
                    diff,
                });
            }
            TimelineRecord::Delta {
                step,
                parent,
                label,
                ts_unix_ms,
                duration_ms,
                upsert,
                remove,
                diff,
            } => {
                let mut entries = snapshots
                    .get(parent)
                    .map(|s| s.entries.clone())
                    .unwrap_or_default();
                for k in remove {
                    entries.remove(&k);
                }
                for (k, v) in upsert {
                    entries.insert(k, v);
                }
                current_step = step;
                snapshots.push(Snapshot {
                    step,
                    parent: Some(parent),
                    label,
                    ts_unix_ms: ts_unix_ms as u128,
                    duration_ms: duration_ms as u128,
                    entries,
                    diff,
                });
            }
            TimelineRecord::Head { current_step: head } => {
                current_step = head;
            }
        }
    }

    Ok(Timeline {
        workdir,
        ignore_dirs,
        current_step,
        snapshots,
    })
}

/// Read optional `<workdir>/.zoeignore` (one pattern per line; `#` comments ignored).
fn load_zoeignore(workdir: &Path) -> Vec<String> {
    let path = workdir.join(".zoeignore");
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.trim_end_matches('/').trim_start_matches("./").to_string())
        .filter(|l| !l.is_empty())
        .collect()
}

fn merge_ignore_rules(target: &mut Vec<String>, extra: Vec<String>) {
    for rule in extra {
        if !target.iter().any(|existing| existing == &rule) {
            target.push(rule);
        }
    }
}

fn matches_ignore_rule(rules: &[String], name: &str, rel: Option<&str>, is_dir: bool) -> bool {
    for rule in rules {
        if let Some(ext) = rule.strip_prefix("*.") {
            if !is_dir && name.ends_with(&format!(".{ext}")) {
                return true;
            }
        } else if rule.contains('/') {
            if let Some(r) = rel {
                if r == rule || r.starts_with(&format!("{rule}/")) {
                    return true;
                }
            }
        } else if is_dir && name == rule {
            return true;
        }
    }
    false
}

/// Lightweight stderr progress line shown only during slow startup baselines on a TTY.
struct StartupProgress {
    enabled: bool,
    started: Instant,
    last_draw: Instant,
    drawn: bool,
}

impl StartupProgress {
    fn new(enabled: bool, started: Instant) -> Self {
        Self {
            enabled,
            started,
            last_draw: started,
            drawn: false,
        }
    }

    fn should_draw(&mut self) -> bool {
        if !self.enabled {
            return false;
        }
        let now = Instant::now();
        if !self.drawn && now.duration_since(self.started) < Duration::from_millis(250) {
            return false;
        }
        if self.drawn && now.duration_since(self.last_draw) < Duration::from_millis(100) {
            return false;
        }
        self.last_draw = now;
        self.drawn = true;
        true
    }

    fn update_scan(&mut self, scanned: usize) {
        if self.should_draw() {
            let mut err = std::io::stderr().lock();
            let _ = write!(err, "\r\x1b[2K[zoe] Snapshotting workspace... {scanned} entries scanned");
            let _ = err.flush();
        }
    }

    fn update_clone(&mut self, done: usize, total: usize) {
        if self.should_draw() {
            let mut err = std::io::stderr().lock();
            let _ = write!(err, "\r\x1b[2K[zoe] Snapshotting workspace... {done}/{total} files");
            let _ = err.flush();
        }
    }

    fn finish(&mut self) {
        if self.drawn {
            let mut err = std::io::stderr().lock();
            let _ = write!(err, "\r\x1b[2K");
            let _ = err.flush();
            self.drawn = false;
        }
    }
}

/// Compute contiguous differing byte hunks between two buffers.
pub fn compute_byte_diff(old: &[u8], new: &[u8], max_hunks: usize) -> (Vec<ByteHunk>, usize) {
    let min_len = old.len().min(new.len());
    let max_len = old.len().max(new.len());
    let mut hunks = Vec::new();
    let mut total_diff = 0usize;
    let mut i = 0usize;

    while i < max_len {
        let differs = if i < min_len { old[i] != new[i] } else { true };
        if !differs {
            i += 1;
            continue;
        }
        let start = i;
        while i < max_len {
            let d = if i < min_len { old[i] != new[i] } else { true };
            if !d {
                break;
            }
            i += 1;
        }
        total_diff += i - start;
        if hunks.len() < max_hunks {
            let old_slice = if start < old.len() {
                old[start..i.min(old.len())].to_vec()
            } else {
                Vec::new()
            };
            let new_slice = if start < new.len() {
                new[start..i.min(new.len())].to_vec()
            } else {
                Vec::new()
            };
            hunks.push(ByteHunk {
                offset: start,
                old_bytes: old_slice,
                new_bytes: new_slice,
            });
        }
    }
    (hunks, total_diff)
}

/// Copy-on-Write file clone using macOS APFS `clonefile(2)` with safe fallback.
pub fn clone_file(src: &Path, dst: &Path) -> Result<CloneBackend> {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn clonefile(
                src: *const libc::c_char,
                dst: *const libc::c_char,
                flags: u32,
            ) -> libc::c_int;
        }
        let c_src = CString::new(src.as_os_str().as_bytes())
            .with_context(|| format!("invalid src path {}", src.display()))?;
        let c_dst = CString::new(dst.as_os_str().as_bytes())
            .with_context(|| format!("invalid dst path {}", dst.display()))?;
        let rc = unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), 0) };
        if rc == 0 {
            return Ok(CloneBackend::ApfsCow);
        }
        let err = std::io::Error::last_os_error();
        let errno = err.raw_os_error().unwrap_or_default();
        // Fall back only when filesystem/volume does not support APFS clonefile.
        if errno != libc::EXDEV && errno != libc::ENOTSUP && errno != libc::EOPNOTSUPP {
            bail!(
                "clonefile({} -> {}) failed: {}",
                src.display(),
                dst.display(),
                err
            );
        }
    }

    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // Linux kernel FICLONE = _IOW(0x94, 9, int) = 0x40049409
        const FICLONE: libc::c_ulong = 0x4004_9409;
        if let (Ok(src_file), Ok(dst_file)) = (
            fs::File::open(src),
            fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(dst),
        ) {
            let rc = unsafe { libc::ioctl(dst_file.as_raw_fd(), FICLONE as _, src_file.as_raw_fd()) };
            if rc == 0 {
                if let Ok(meta) = src_file.metadata() {
                    let _ = dst_file.set_permissions(meta.permissions());
                }
                return Ok(CloneBackend::LinuxReflink);
            }
            // Remove empty target before falling back to ordinary copy.
            let _ = fs::remove_file(dst);
        }
    }

    fs::copy(src, dst)
        .with_context(|| format!("copy {} -> {}", src.display(), dst.display()))?;
    Ok(CloneBackend::CopyFallback)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn apfs_clone_diff_and_rewind_text_and_binary() {
        let tmp = TempDir::new().unwrap();
        let work = tmp.path().join("work");
        let store = tmp.path().join("store");
        fs::create_dir_all(&work).unwrap();

        // Step 0: baseline with text + binary file
        fs::write(work.join("hello.txt"), "line1\nline2\n").unwrap();
        fs::write(work.join("data.bin"), [0x00, 0x11, 0x22, 0x33, 0x44]).unwrap();

        let mut eng = SnapshotEngine::open_or_init(&work, &store).unwrap();
        assert_eq!(eng.timeline().snapshots.len(), 1);

        // Step 1: modify text, flip 2 bytes in binary, add new file
        fs::write(work.join("hello.txt"), "line1\nline2-edited\n").unwrap();
        fs::write(work.join("data.bin"), [0x00, 0xFF, 0xEE, 0x33, 0x44]).unwrap();
        fs::write(work.join("extra.txt"), "brand new\n").unwrap();

        let snap1 = eng.capture("edit files").unwrap();
        assert_eq!(snap1.step, 1);
        assert_eq!(snap1.diff.added, vec!["extra.txt"]);
        assert_eq!(snap1.diff.modified, vec!["data.bin", "hello.txt"]);

        let diffs = eng.diff(0, 1, false).unwrap();
        assert_eq!(diffs.len(), 3);

        // Verify exact byte diff on data.bin
        let bin_diff = diffs.iter().find(|d| d.path == "data.bin").unwrap();
        match &bin_diff.content {
            DiffContent::Bytes {
                total_differing_bytes,
                hunks,
                ..
            } => {
                assert_eq!(*total_differing_bytes, 2);
                assert_eq!(hunks.len(), 1);
                assert_eq!(hunks[0].offset, 1);
                assert_eq!(hunks[0].old_bytes, vec![0x11, 0x22]);
                assert_eq!(hunks[0].new_bytes, vec![0xFF, 0xEE]);
            }
            other => panic!("expected byte diff, got {other:?}"),
        }

        // Step 2: delete hello.txt
        fs::remove_file(work.join("hello.txt")).unwrap();
        let snap2 = eng.capture("rm hello.txt").unwrap();
        assert_eq!(snap2.diff.deleted, vec!["hello.txt"]);

        // Rewind all the way back to step 0
        let rep = eng.rewind(0).unwrap();
        assert!(rep.restored >= 2);
        assert!(rep.removed >= 1);
        assert_eq!(fs::read_to_string(work.join("hello.txt")).unwrap(), "line1\nline2\n");
        assert_eq!(
            fs::read(work.join("data.bin")).unwrap(),
            vec![0x00, 0x11, 0x22, 0x33, 0x44]
        );
        assert!(!work.join("extra.txt").exists());

        // Non-destructive timeline: can even jump forward to step 1!
        eng.rewind(1).unwrap();
        assert_eq!(
            fs::read_to_string(work.join("hello.txt")).unwrap(),
            "line1\nline2-edited\n"
        );
        assert!(work.join("extra.txt").exists());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn uses_apfs_cow_on_macos() {
        let tmp = TempDir::new().unwrap();
        let src = tmp.path().join("a");
        let dst = tmp.path().join("b");
        fs::write(&src, b"hello apfs").unwrap();
        let backend = clone_file(&src, &dst).unwrap();
        assert_eq!(backend, CloneBackend::ApfsCow);
    }

    #[test]
    fn recovers_from_interrupted_partial_step_blobs() {
        let tmp = TempDir::new().unwrap();
        let work = tmp.path().join("work");
        let store = tmp.path().join("store");
        fs::create_dir_all(work.join("sub")).unwrap();
        fs::write(work.join("sub/file.txt"), "v1\n").unwrap();

        // Simulate an interrupted baseline capture: blobs/0 already has files,
        // but timeline.json was never written.
        let partial0 = store.join("blobs/0/sub");
        fs::create_dir_all(&partial0).unwrap();
        fs::write(partial0.join("file.txt"), "stale\n").unwrap();

        let mut eng = SnapshotEngine::open_or_init(&work, &store).unwrap();
        assert_eq!(eng.timeline().snapshots.len(), 1);
        assert_eq!(
            fs::read_to_string(store.join("blobs/0/sub/file.txt")).unwrap(),
            "v1\n"
        );

        // Simulate an interrupted step 1 capture: blobs/1 has stale files while
        // timeline still only has step 0.
        let partial1 = store.join("blobs/1/sub");
        fs::create_dir_all(&partial1).unwrap();
        fs::write(partial1.join("file.txt"), "stale-1\n").unwrap();

        fs::write(work.join("sub/file.txt"), "v2\n").unwrap();
        let snap1 = eng.capture("step 1").unwrap();
        assert_eq!(snap1.step, 1);
        assert_eq!(
            fs::read_to_string(store.join("blobs/1/sub/file.txt")).unwrap(),
            "v2\n"
        );
    }

    #[test]
    fn zoeignore_and_default_caches_are_skipped_while_git_is_kept() {
        let tmp = TempDir::new().unwrap();
        let work = tmp.path().join("work");
        let store = tmp.path().join("store");
        fs::create_dir_all(work.join(".git")).unwrap();
        fs::create_dir_all(work.join(".venv/lib")).unwrap();
        fs::create_dir_all(work.join("assets/cache")).unwrap();
        fs::create_dir_all(work.join("src")).unwrap();

        fs::write(work.join(".zoeignore"), "# comment\nassets/cache/\n*.tmp\n").unwrap();
        fs::write(work.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(work.join(".venv/lib/x.py"), "cached\n").unwrap();
        fs::write(work.join("assets/cache/big.bin"), "cached\n").unwrap();
        fs::write(work.join("src/scratch.tmp"), "tmp\n").unwrap();
        fs::write(work.join("src/main.rs"), "fn main() {}\n").unwrap();

        let eng = SnapshotEngine::open_or_init(&work, &store).unwrap();
        let entries = &eng.timeline().snapshots[0].entries;
        assert!(entries.contains_key(".git/HEAD"));
        assert!(entries.contains_key("src/main.rs"));
        assert!(!entries.contains_key(".venv/lib/x.py"));
        assert!(!entries.contains_key("assets/cache/big.bin"));
        assert!(!entries.contains_key("src/scratch.tmp"));
    }

    #[test]
    fn delta_jsonl_roundtrip_parallel_clone_and_legacy_migration() {
        let tmp = TempDir::new().unwrap();
        let work = tmp.path().join("work");
        let store = tmp.path().join("store");
        fs::create_dir_all(work.join("batch")).unwrap();

        // Create 45 files to exercise the parallel clonefile path (> 32 files).
        for i in 0..45 {
            fs::write(work.join(format!("batch/f{i:02}.txt")), format!("v0-{i}\n")).unwrap();
        }

        let mut eng = SnapshotEngine::open_or_init(&work, &store).unwrap();
        assert!(store.join("timeline.jsonl").exists());
        assert_eq!(eng.timeline().snapshots[0].entries.len(), 46); // 45 files + 1 dir

        // Step 1: edit 1 file, delete 1 file, add 1 file -> persisted as Delta record.
        fs::write(work.join("batch/f00.txt"), "v1-0\n").unwrap();
        fs::remove_file(work.join("batch/f01.txt")).unwrap();
        fs::write(work.join("batch/new.txt"), "added\n").unwrap();
        eng.capture("step 1").unwrap();

        // Rewind to step 0 -> appends Head record.
        eng.rewind(0).unwrap();
        assert_eq!(eng.timeline().current_step, 0);

        // Reopen from timeline.jsonl and verify full fidelity.
        let reopened = SnapshotEngine::open_or_init(&work, &store).unwrap();
        assert_eq!(reopened.timeline().snapshots.len(), 2);
        assert_eq!(reopened.timeline().current_step, 0);
        assert!(reopened.timeline().snapshots[1].entries.contains_key("batch/new.txt"));
        assert!(!reopened.timeline().snapshots[1].entries.contains_key("batch/f01.txt"));

        // Verify legacy timeline.json migration on next capture.
        let legacy_json = serde_json::to_vec_pretty(reopened.timeline()).unwrap();
        fs::remove_file(store.join("timeline.jsonl")).unwrap();
        fs::write(store.join("timeline.json"), legacy_json).unwrap();

        let mut migrated = SnapshotEngine::open_or_init(&work, &store).unwrap();
        fs::write(work.join("batch/f00.txt"), "v2-0\n").unwrap();
        migrated.capture("step 2").unwrap();
        assert!(store.join("timeline.jsonl").exists());
        assert!(!store.join("timeline.json").exists());
        assert_eq!(migrated.timeline().snapshots.len(), 3);
    }
}
