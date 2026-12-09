use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use similar::{ChangeTag, TextDiff};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};
#[cfg(target_os = "macos")]
use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, IsTerminal, Write};
#[cfg(target_os = "macos")]
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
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

impl EntryKind {
    /// This file's blob under the metadata of `meta` (`None` for other kinds).
    fn with_metadata(&self, meta: &fs::Metadata) -> Option<EntryKind> {
        let EntryKind::File { blob, .. } = self else { return None };
        Some(EntryKind::File {
            size: meta.len(),
            ino: meta.ino(),
            mtime_sec: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
            ctime_sec: meta.ctime(),
            ctime_nsec: meta.ctime_nsec(),
            mode: meta.mode() & 0o7777,
            blob: blob.clone(),
        })
    }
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

/// One point in the workspace timeline (lightweight metadata only; file maps
/// are persisted as incremental deltas in `timeline.jsonl` and materialized on demand).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub step: usize,
    pub parent: Option<usize>,
    pub label: String,
    pub ts_unix_ms: u128,
    pub duration_ms: u128,
    pub diff: StepDiff,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Timeline {
    pub workdir: PathBuf,
    pub ignore_dirs: Vec<String>,
    pub current_step: usize,
    /// Stable store identity (the original baseline time), preserved across compaction.
    #[serde(default)]
    pub store_id: u64,
    /// Sorted by `step`; after compaction step numbers are no longer dense from 0.
    pub snapshots: Vec<Snapshot>,
}

impl Timeline {
    /// Look up a snapshot by its `step` number (steps are sorted but may be sparse).
    pub fn get(&self, step: usize) -> Option<&Snapshot> {
        find_step(&self.snapshots, step)
    }
}

fn find_step(snapshots: &[Snapshot], step: usize) -> Option<&Snapshot> {
    snapshots
        .binary_search_by_key(&step, |s| s.step)
        .ok()
        .map(|i| &snapshots[i])
}

/// Legacy single-file `timeline.json` format kept only for one-time migration.
#[derive(Debug, Serialize, Deserialize)]
struct LegacySnapshot {
    step: usize,
    parent: Option<usize>,
    label: String,
    ts_unix_ms: u128,
    duration_ms: u128,
    entries: BTreeMap<String, EntryKind>,
    diff: StepDiff,
}

#[derive(Debug, Serialize, Deserialize)]
struct LegacyTimeline {
    workdir: PathBuf,
    ignore_dirs: Vec<String>,
    current_step: usize,
    snapshots: Vec<LegacySnapshot>,
}

/// Append-only JSONL timeline record so large workspaces only persist per-step deltas.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum TimelineRecord {
    Header {
        workdir: PathBuf,
        ignore_dirs: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        store_id: Option<u64>,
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

/// Outcome of [`SnapshotEngine::compact`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompactionReport {
    pub pruned_steps: usize,
    pub removed_blobs: usize,
    pub kept_steps: usize,
}

#[derive(Debug, Clone, Default)]
pub struct RewindReport {
    pub target_step: usize,
    pub restored: usize,
    pub removed: usize,
    pub duration_ms: u128,
}

/// Shared/exclusive advisory lock on `store_dir/.timeline.lock`.
///
/// Every live [`SnapshotEngine`] holds `LOCK_SH`; [`SnapshotEngine::compact`] upgrades
/// non-blockingly to `LOCK_EX` so compaction is skipped whenever another process shares
/// the store (preventing one instance from dropping records or sweeping blobs of another).
struct StoreLock(File);

struct ExclusiveStoreGuard<'a>(&'a StoreLock);

impl Drop for ExclusiveStoreGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            libc::flock(self.0 .0.as_raw_fd(), libc::LOCK_SH);
        }
    }
}

impl StoreLock {
    fn open_shared(store_dir: &Path) -> Result<Self> {
        let path = store_dir.join(".timeline.lock");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)
            .with_context(|| format!("open {}", path.display()))?;
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH) } != 0 {
            bail!(
                "lock {}: {}",
                path.display(),
                std::io::Error::last_os_error()
            );
        }
        Ok(Self(file))
    }

    fn try_exclusive(&self) -> Option<ExclusiveStoreGuard<'_>> {
        if unsafe { libc::flock(self.0.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            Some(ExclusiveStoreGuard(self))
        } else {
            None
        }
    }
}

/// Per-command snapshot engine backed by APFS `clonefile(2)` CoW clones.
///
/// Only the active `current_step` file map is kept in memory (`O(files)`),
/// regardless of how many steps exist in the timeline. Historical steps are
/// materialized on demand by streaming `timeline.jsonl`.
pub struct SnapshotEngine {
    workdir: PathBuf,
    store_dir: PathBuf,
    timeline: Timeline,
    current_entries: BTreeMap<String, EntryKind>,
    /// Retention cap for `compact_if_needed` (0 = keep every step).
    max_steps: usize,
    /// Shared `flock` held for the lifetime of this engine; upgraded to exclusive in `compact`.
    store_lock: StoreLock,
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
        let store_lock = StoreLock::open_shared(&store_dir)?;

        merge_ignore_rules(&mut ignore_dirs, load_zoeignore(&workdir));

        let jsonl_path = store_dir.join("timeline.jsonl");
        let legacy_path = store_dir.join("timeline.json");
        if jsonl_path.exists() {
            let (mut timeline, current_entries) = load_timeline_jsonl(&jsonl_path)?;
            // A renamed workspace keeps its store; reflect the live path, not the recorded one.
            timeline.workdir = workdir.clone();
            merge_ignore_rules(&mut timeline.ignore_dirs, load_zoeignore(&workdir));
            return Ok(Self {
                workdir,
                store_dir,
                timeline,
                current_entries,
                max_steps: 0,
                store_lock,
            });
        }
        if legacy_path.exists() {
            let raw = fs::read_to_string(&legacy_path)?;
            let mut legacy: LegacyTimeline = serde_json::from_str(&raw)?;
            merge_ignore_rules(&mut legacy.ignore_dirs, load_zoeignore(&workdir));
            write_legacy_timeline_jsonl(&jsonl_path, &store_dir, &legacy)?;
            let _ = fs::remove_file(&legacy_path);
            let (timeline, current_entries) = legacy_to_runtime(legacy);
            return Ok(Self {
                workdir,
                store_dir,
                timeline,
                current_entries,
                max_steps: 0,
                store_lock,
            });
        }

        let mut engine = Self {
            workdir: workdir.clone(),
            store_dir,
            timeline: Timeline {
                workdir,
                ignore_dirs,
                current_step: 0,
                store_id: 0,
                snapshots: Vec::new(),
            },
            current_entries: BTreeMap::new(),
            max_steps: 0,
            store_lock,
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

    /// Borrow the active `current_step` file map without allocating.
    pub fn current_entries(&self) -> &BTreeMap<String, EntryKind> {
        &self.current_entries
    }

    /// Return the file map for `step`, borrowing `current_entries` if `step` is
    /// the active head or streaming `timeline.jsonl` on demand for historical steps.
    pub fn entries_at(&self, step: usize) -> Result<Cow<'_, BTreeMap<String, EntryKind>>> {
        if self.timeline.get(step).is_none() {
            bail!("unknown snapshot step {step}");
        }
        if step == self.timeline.current_step {
            return Ok(Cow::Borrowed(&self.current_entries));
        }
        let entries = materialize_step_from_jsonl(
            &self.timeline_jsonl_path(),
            &self.timeline.snapshots,
            step,
        )?;
        Ok(Cow::Owned(entries))
    }

    /// Capture a new snapshot after a command finishes.
    pub fn capture(&mut self, label: impl Into<String>) -> Result<&Snapshot> {
        let parent = Some(self.timeline.current_step);
        self.capture_internal(&label.into(), parent, false)?;
        if self.max_steps > 0 {
            // Retention is best-effort: a failed cleanup must never fail a captured step.
            let _ = self.compact_if_needed();
        }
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
        // Steps are monotonic and never reused, even after older ones are compacted away.
        let step = self.timeline.snapshots.last().map_or(0, |s| s.step + 1);
        let prev_entries = parent_idx.map(|_| &self.current_entries);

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
            diff,
        };

        let persist_res = self.persist_captured_step(&snapshot, parent_idx, &entries);
        progress.finish();
        persist_res?;

        if self.timeline.snapshots.is_empty() {
            self.timeline.store_id = snapshot.ts_unix_ms as u64;
        }
        self.current_entries = entries;
        self.timeline.snapshots.push(snapshot);
        self.timeline.current_step = step;
        Ok(())
    }

    /// Compute exact text or byte-level diff between any two snapshots.
    pub fn diff(&self, from_step: usize, to_step: usize, force_bytes: bool) -> Result<Vec<FileDiff>> {
        let from_entries = self.entries_at(from_step)?;
        let to_entries = self.entries_at(to_step)?;

        let all_paths: BTreeSet<&String> = from_entries.keys().chain(to_entries.keys()).collect();
        let mut results = Vec::new();

        for path in all_paths {
            match (from_entries.get(path), to_entries.get(path)) {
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

    /// Stable identity of this store (its baseline time), surviving workspace renames.
    pub fn store_id(&self) -> u64 {
        self.timeline.store_id
    }

    /// Paths that moving the workspace from step `from` to step `to` adds, modifies, and
    /// deletes, folded from the recorded step diffs without touching the disk.
    pub fn change_summary(&self, from: usize, to: usize) -> Option<StepDiff> {
        let tl = &self.timeline;
        let ancestry = |step: usize| {
            std::iter::successors(tl.get(step), |s| {
                // Parents always precede children; anything else is a corrupt store.
                s.parent.filter(|&p| p < s.step).and_then(|p| tl.get(p))
            })
        };
        let from_steps: BTreeSet<usize> = ancestry(from).map(|s| s.step).collect();
        let common = ancestry(to).map(|s| s.step).find(|s| from_steps.contains(s))?;

        // Whether each touched path exists at `from` and at `to`.
        let mut touched: BTreeMap<&str, (bool, bool)> = BTreeMap::new();
        // Undoing a step swaps its additions and deletions.
        let up = ancestry(from)
            .take_while(|s| s.step != common)
            .map(|s| [&s.diff.deleted, &s.diff.modified, &s.diff.added]);
        let mut down: Vec<_> = ancestry(to)
            .take_while(|s| s.step != common)
            .map(|s| [&s.diff.added, &s.diff.modified, &s.diff.deleted])
            .collect();
        down.reverse();
        for [appear, change, vanish] in up.chain(down) {
            for (paths, before, after) in
                [(appear, false, true), (change, true, true), (vanish, true, false)]
            {
                for p in paths {
                    touched.entry(p).and_modify(|e| e.1 = after).or_insert((before, after));
                }
            }
        }

        let mut out = StepDiff::default();
        for (path, change) in touched {
            match change {
                (false, true) => out.added.push(path.to_string()),
                (true, true) => out.modified.push(path.to_string()),
                (true, false) => out.deleted.push(path.to_string()),
                (false, false) => {}
            }
        }
        Some(out)
    }

    /// Whether the workspace holds file changes no snapshot has captured yet (e.g. operator
    /// edits since the last command), which a rewind would destroy.
    pub fn has_uncaptured_changes(&self) -> bool {
        let is_dir = |k: &EntryKind| matches!(k, EntryKind::Dir { .. });
        let mut seen = 0usize;
        for entry in self.walk_workdir() {
            let path = entry.path();
            let Ok(rel) = path.strip_prefix(&self.workdir) else { continue };
            if rel.as_os_str().is_empty() || entry.file_type().is_dir() {
                continue;
            }
            let recorded = self.current_entries.get(rel.to_string_lossy().as_ref());
            let Ok(meta) = fs::symlink_metadata(path) else { return true };
            let same = match recorded {
                Some(EntryKind::Symlink { target }) => {
                    fs::read_link(path).is_ok_and(|t| t.to_string_lossy() == *target)
                }
                Some(f @ EntryKind::File { .. }) => {
                    meta.is_file() && f.with_metadata(&meta).as_ref() == Some(f)
                }
                // Sockets, FIFOs, and devices are never captured.
                None => !meta.is_file() && !meta.file_type().is_symlink(),
                Some(EntryKind::Dir { .. }) => false,
            };
            if !same {
                return true;
            }
            seen += usize::from(recorded.is_some());
        }
        seen != self.current_entries.values().filter(|k| !is_dir(k)).count()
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
        let target_entries = self.entries_at(target_step)?.into_owned();
        // Restored files get a new inode and times: track them so the next capture does not
        // mistake every one of them for a modification.
        let mut current_entries = target_entries.clone();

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
            let keep = match target_entries.get(rel) {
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
        for (rel, kind) in &target_entries {
            if let EntryKind::Dir { mode } = kind {
                let dst = self.workdir.join(rel);
                fs::create_dir_all(&dst)?;
                let _ = fs::set_permissions(&dst, fs::Permissions::from_mode(*mode));
            }
        }

        // 3. Restore files & symlinks via atomic CoW clonefile + rename.
        for (rel, kind) in &target_entries {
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
                    if let Some(fresh) =
                        fs::symlink_metadata(&dst).ok().and_then(|m| kind.with_metadata(&m))
                    {
                        current_entries.insert(rel.clone(), fresh);
                    }
                    report.restored += 1;
                }
            }
        }

        self.current_entries = current_entries;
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

    fn persist_captured_step(
        &self,
        snap: &Snapshot,
        parent_idx: Option<usize>,
        new_entries: &BTreeMap<String, EntryKind>,
    ) -> Result<()> {
        let jsonl_path = self.timeline_jsonl_path();
        if !jsonl_path.exists() {
            // Fresh timeline (step 0): write Header + Snapshot atomically via temp file
            // without cloning `new_entries`.
            #[derive(Serialize)]
            #[serde(tag = "type", rename_all = "snake_case")]
            enum InitialRecord<'a> {
                Header {
                    workdir: &'a Path,
                    ignore_dirs: &'a [String],
                    store_id: u64,
                },
                Snapshot {
                    step: usize,
                    parent: Option<usize>,
                    label: &'a str,
                    ts_unix_ms: u64,
                    duration_ms: u64,
                    entries: &'a BTreeMap<String, EntryKind>,
                    diff: &'a StepDiff,
                },
            }

            let tmp = self.store_dir.join("timeline.jsonl.tmp");
            let mut f = std::io::BufWriter::new(File::create(&tmp)?);
            serde_json::to_writer(
                &mut f,
                &InitialRecord::Header {
                    workdir: &self.timeline.workdir,
                    ignore_dirs: &self.timeline.ignore_dirs,
                    store_id: snap.ts_unix_ms as u64,
                },
            )?;
            f.write_all(b"\n")?;
            serde_json::to_writer(
                &mut f,
                &InitialRecord::Snapshot {
                    step: snap.step,
                    parent: snap.parent,
                    label: &snap.label,
                    ts_unix_ms: snap.ts_unix_ms as u64,
                    duration_ms: snap.duration_ms as u64,
                    entries: new_entries,
                    diff: &snap.diff,
                },
            )?;
            f.write_all(b"\n")?;
            f.flush()?;
            drop(f);
            fs::rename(&tmp, &jsonl_path)?;
            return Ok(());
        }

        let record = match parent_idx {
            Some(parent) => {
                let mut upsert = BTreeMap::new();
                for (k, v) in new_entries {
                    if self.current_entries.get(k) != Some(v) {
                        upsert.insert(k.clone(), v.clone());
                    }
                }
                let remove: Vec<String> = self
                    .current_entries
                    .keys()
                    .filter(|k| !new_entries.contains_key(*k))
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
                entries: new_entries.clone(),
                diff: snap.diff.clone(),
            },
        };
        append_timeline_record(&jsonl_path, &record)
    }

    fn persist_head(&self, current_step: usize) -> Result<()> {
        append_timeline_record(
            &self.timeline_jsonl_path(),
            &TimelineRecord::Head { current_step },
        )
    }

    /// Set the retention cap used by [`Self::compact_if_needed`] (0 = keep every step).
    pub fn set_max_steps(&mut self, max_steps: usize) {
        self.max_steps = max_steps;
    }

    /// Compact down to `max_steps` once the timeline overshoots it by 25% (at least one
    /// step), so a long-lived workspace pays for a rewrite only every `max_steps / 4` captures.
    pub fn compact_if_needed(&mut self) -> Result<Option<CompactionReport>> {
        if self.max_steps == 0 {
            return Ok(None);
        }
        let trigger = self.max_steps + (self.max_steps / 4).max(1);
        if self.timeline.snapshots.len() < trigger {
            return Ok(None);
        }
        self.compact(self.max_steps).map(Some)
    }

    /// Drop every step older than the newest `keep_steps` (never `current_step`), rewrite
    /// `timeline.jsonl` atomically, then delete blobs no retained step references.
    ///
    /// Retained steps keep their numbers; a retained step whose parent was pruned becomes a
    /// self-contained root. Unchanged files share the CoW blob of the step that first
    /// captured them, so blobs are collected by reference, never by step directory.
    pub fn compact(&mut self, keep_steps: usize) -> Result<CompactionReport> {
        let keep_steps = keep_steps.max(1);
        let total = self.timeline.snapshots.len();
        let noop = CompactionReport {
            kept_steps: total,
            ..Default::default()
        };
        if total <= keep_steps {
            return Ok(noop);
        }
        let cutoff = self.timeline.snapshots[total - keep_steps]
            .step
            .min(self.timeline.current_step);
        let pruned_steps = self.timeline.snapshots.partition_point(|s| s.step < cutoff);
        if pruned_steps == 0 {
            return Ok(noop);
        }
        let kept_steps = total - pruned_steps;

        let Some(_exclusive) = self.store_lock.try_exclusive() else {
            // Another zoe instance holds a shared lock on this store; skip compaction rather
            // than risking overwriting its records or sweeping its blobs.
            return Ok(noop);
        };

        let jsonl_path = self.timeline_jsonl_path();
        static COMPACT_SEQ: AtomicUsize = AtomicUsize::new(0);
        let seq = COMPACT_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .store_dir
            .join(format!("timeline.jsonl.compact.{}.{seq}.tmp", std::process::id()));
        let written = self.write_compacted_timeline(&jsonl_path, &tmp, cutoff, kept_steps);
        let mut referenced = match written {
            Ok(referenced) => referenced,
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                return Err(e);
            }
        };
        // Atomic cutover: until this rename the old timeline and every blob are untouched.
        fs::rename(&tmp, &jsonl_path)
            .with_context(|| format!("replace {}", jsonl_path.display()))?;

        // Update in-memory state immediately so it matches the now-visible renamed timeline.
        self.timeline.snapshots.drain(..pruned_steps);
        for snap in &mut self.timeline.snapshots {
            if snap.parent.is_some_and(|p| p < cutoff) {
                snap.parent = None;
            }
        }

        // Require the directory entry sync to succeed before sweeping any blobs so a crash
        // cannot roll back the rename after blobs have already been deleted.
        let dir_synced = File::open(&self.store_dir)
            .and_then(|dir| dir.sync_all())
            .is_ok();

        // `current_step` is always retained, so this only guards against drift between
        // the in-memory head and the file.
        for kind in self.current_entries.values() {
            if let EntryKind::File { blob, .. } = kind {
                referenced.insert(blob.clone());
            }
        }
        let removed_blobs = if dir_synced {
            self.remove_unreferenced_blobs(&referenced)
        } else {
            0
        };

        Ok(CompactionReport {
            pruned_steps,
            removed_blobs,
            kept_steps,
        })
    }

    /// Stream the live timeline into `tmp`, keeping steps `>= cutoff`, and fsync it.
    /// Returns every blob path the retained steps reference.
    fn write_compacted_timeline(
        &self,
        jsonl_path: &Path,
        tmp: &Path,
        cutoff: usize,
        kept_steps: usize,
    ) -> Result<HashSet<String>> {
        fn note_blobs<'a>(
            referenced: &mut HashSet<String>,
            entries: impl IntoIterator<Item = &'a EntryKind>,
        ) {
            for kind in entries {
                if let EntryKind::File { blob, .. } = kind {
                    referenced.insert(blob.clone());
                }
            }
        }
        fn write_line(out: &mut impl Write, record: &TimelineRecord) -> Result<()> {
            serde_json::to_writer(&mut *out, record)?;
            out.write_all(b"\n")?;
            Ok(())
        }

        let mut referenced = HashSet::new();
        let mut written: BTreeSet<usize> = BTreeSet::new();
        let mut last_written = None;
        let mut out = std::io::BufWriter::new(
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(tmp)
                .with_context(|| format!("create {}", tmp.display()))?,
        );
        let mut reader = BufReader::new(
            File::open(jsonl_path).with_context(|| format!("open {}", jsonl_path.display()))?,
        );
        let mut line = String::new();
        let mut wrote_header = false;

        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: TimelineRecord = serde_json::from_str(trimmed)
                .with_context(|| format!("parse timeline record in {}", jsonl_path.display()))?;
            let record = match rec {
                TimelineRecord::Header {
                    workdir,
                    ignore_dirs,
                    ..
                } if !wrote_header => {
                    wrote_header = true;
                    TimelineRecord::Header {
                        workdir,
                        ignore_dirs,
                        store_id: Some(self.store_id()),
                    }
                }
                TimelineRecord::Snapshot {
                    step,
                    parent,
                    label,
                    ts_unix_ms,
                    duration_ms,
                    entries,
                    diff,
                } if step >= cutoff && self.timeline.get(step).is_some() => {
                    note_blobs(&mut referenced, entries.values());
                    TimelineRecord::Snapshot {
                        step,
                        parent: parent.filter(|&p| p >= cutoff),
                        label,
                        ts_unix_ms,
                        duration_ms,
                        entries,
                        diff,
                    }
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
                } if step >= cutoff && self.timeline.get(step).is_some() => {
                    if parent >= cutoff {
                        note_blobs(&mut referenced, upsert.values());
                        TimelineRecord::Delta {
                            step,
                            parent,
                            label,
                            ts_unix_ms,
                            duration_ms,
                            upsert,
                            remove,
                            diff,
                        }
                    } else {
                        // Its parent is pruned: fold the full ancestor chain into a root.
                        let entries = materialize_step_from_jsonl(
                            jsonl_path,
                            &self.timeline.snapshots,
                            step,
                        )?;
                        note_blobs(&mut referenced, entries.values());
                        TimelineRecord::Snapshot {
                            step,
                            parent: None,
                            label,
                            ts_unix_ms,
                            duration_ms,
                            entries,
                            diff,
                        }
                    }
                }
                _ => continue,
            };
            if let TimelineRecord::Snapshot { step, .. } | TimelineRecord::Delta { step, .. } =
                &record
            {
                if !written.insert(*step) {
                    bail!("duplicate record for snapshot step {step} in timeline");
                }
                last_written = Some(*step);
            }
            write_line(&mut out, &record)?;
        }

        if written.len() != kept_steps {
            bail!(
                "timeline on disk holds {} of {kept_steps} retained steps; refusing to compact",
                written.len()
            );
        }
        let current_step = self.timeline.current_step;
        if last_written != Some(current_step) {
            write_line(&mut out, &TimelineRecord::Head { current_step })?;
        }
        out.flush()?;
        let file = out.into_inner().map_err(|e| e.into_error())?;
        file.sync_all()?;
        Ok(referenced)
    }

    /// Delete files under `blobs/` that no retained step references, then prune empty
    /// directories bottom-up. Symlinks are never followed; failures are left for the next run.
    fn remove_unreferenced_blobs(&self, referenced: &HashSet<String>) -> usize {
        let root = self.store_dir.join("blobs");
        if !fs::symlink_metadata(&root).is_ok_and(|m| m.is_dir()) {
            return 0;
        }
        let mut removed = 0;
        let walk = WalkDir::new(&root).follow_links(false).contents_first(true);
        for entry in walk.into_iter().filter_map(|e| e.ok()) {
            if entry.depth() == 0 {
                continue;
            }
            let path = entry.path();
            if entry.file_type().is_dir() {
                // Fails harmlessly while the directory still holds referenced blobs.
                let _ = fs::remove_dir(path);
                continue;
            }
            let Ok(rel) = path.strip_prefix(&self.store_dir) else {
                continue;
            };
            if referenced.contains(rel.to_string_lossy().as_ref()) {
                continue;
            }
            // `remove_file` unlinks a symlink itself, never its target.
            if fs::remove_file(path).is_ok() {
                removed += 1;
            }
        }
        removed
    }
}

fn append_timeline_record(path: &Path, record: &TimelineRecord) -> Result<()> {
    let mut line = serde_json::to_vec(record)?;
    line.push(b'\n');
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    f.write_all(&line)?;
    Ok(())
}

fn write_legacy_timeline_jsonl(
    jsonl_path: &Path,
    store_dir: &Path,
    legacy: &LegacyTimeline,
) -> Result<()> {
    let tmp = store_dir.join("timeline.jsonl.tmp");
    let mut f = std::io::BufWriter::new(File::create(&tmp)?);

    let header = TimelineRecord::Header {
        workdir: legacy.workdir.clone(),
        ignore_dirs: legacy.ignore_dirs.clone(),
        store_id: legacy.snapshots.first().map(|s| s.ts_unix_ms as u64),
    };
    serde_json::to_writer(&mut f, &header)?;
    f.write_all(b"\n")?;

    for snap in &legacy.snapshots {
        let record = match snap
            .parent
            .and_then(|p| {
                legacy
                    .snapshots
                    .binary_search_by_key(&p, |s| s.step)
                    .ok()
                    .map(|i| (p, &legacy.snapshots[i]))
            })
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
        serde_json::to_writer(&mut f, &record)?;
        f.write_all(b"\n")?;
    }

    if legacy
        .snapshots
        .last()
        .is_some_and(|s| s.step != legacy.current_step)
    {
        let head = TimelineRecord::Head {
            current_step: legacy.current_step,
        };
        serde_json::to_writer(&mut f, &head)?;
        f.write_all(b"\n")?;
    }

    f.flush()?;
    drop(f);
    fs::rename(&tmp, jsonl_path)?;
    Ok(())
}

fn legacy_to_runtime(legacy: LegacyTimeline) -> (Timeline, BTreeMap<String, EntryKind>) {
    let mut current_entries = BTreeMap::new();
    let store_id = legacy.snapshots.first().map_or(0, |s| s.ts_unix_ms as u64);
    let mut snapshots = Vec::with_capacity(legacy.snapshots.len());
    for snap in legacy.snapshots {
        if snap.step == legacy.current_step {
            current_entries = snap.entries;
        }
        snapshots.push(Snapshot {
            step: snap.step,
            parent: snap.parent,
            label: snap.label,
            ts_unix_ms: snap.ts_unix_ms,
            duration_ms: snap.duration_ms,
            diff: snap.diff,
        });
    }
    (
        Timeline {
            workdir: legacy.workdir,
            ignore_dirs: legacy.ignore_dirs,
            current_step: legacy.current_step,
            store_id,
            snapshots,
        },
        current_entries,
    )
}

/// Stream `timeline.jsonl` line-by-line, keeping only lightweight metadata for
/// every step and a single `BTreeMap` for `current_step` in memory.
fn load_timeline_jsonl(path: &Path) -> Result<(Timeline, BTreeMap<String, EntryKind>)> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();

    let mut workdir = PathBuf::new();
    let mut ignore_dirs = Vec::new();
    let mut current_step = 0usize;
    let mut header_store_id: Option<u64> = None;
    let mut snapshots: Vec<Snapshot> = Vec::new();

    // Fast path for linear timelines: apply deltas in-place without ever cloning the map.
    let mut active_entries: BTreeMap<String, EntryKind> = BTreeMap::new();
    let mut active_step: Option<usize> = None;

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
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
                store_id,
            } => {
                workdir = wd;
                ignore_dirs = ig;
                header_store_id = store_id;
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
                active_entries = entries;
                active_step = Some(step);
                snapshots.push(Snapshot {
                    step,
                    parent,
                    label,
                    ts_unix_ms: ts_unix_ms as u128,
                    duration_ms: duration_ms as u128,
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
                current_step = step;
                if active_step == Some(parent) {
                    for k in remove {
                        active_entries.remove(&k);
                    }
                    for (k, v) in upsert {
                        active_entries.insert(k, v);
                    }
                    active_step = Some(step);
                } else {
                    // Timeline branched (after an earlier rewind); we will materialize
                    // `current_step` along its ancestor chain once EOF is reached.
                    active_step = None;
                }
                snapshots.push(Snapshot {
                    step,
                    parent: Some(parent),
                    label,
                    ts_unix_ms: ts_unix_ms as u128,
                    duration_ms: duration_ms as u128,
                    diff,
                });
            }
            TimelineRecord::Head { current_step: head } => {
                current_step = head;
            }
        }
    }

    let current_entries = if snapshots.is_empty() {
        BTreeMap::new()
    } else if active_step == Some(current_step) {
        active_entries
    } else {
        drop(active_entries);
        materialize_step_from_jsonl(path, &snapshots, current_step)?
    };
    // Stores written before compaction existed carry no `store_id`; their first step is
    // still the original baseline.
    let store_id =
        header_store_id.unwrap_or_else(|| snapshots.first().map_or(0, |s| s.ts_unix_ms as u64));

    Ok((
        Timeline {
            workdir,
            ignore_dirs,
            current_step,
            store_id,
            snapshots,
        },
        current_entries,
    ))
}

/// Reconstruct the file map for `target_step` by streaming `timeline.jsonl`
/// and applying only records on `target_step`'s ancestor chain.
fn materialize_step_from_jsonl(
    path: &Path,
    snapshots: &[Snapshot],
    target_step: usize,
) -> Result<BTreeMap<String, EntryKind>> {
    let mut needed = BTreeSet::new();
    let mut cur = Some(target_step);
    while let Some(step) = cur {
        if !needed.insert(step) {
            bail!("cycle detected in snapshot timeline at step {step}");
        }
        let snap =
            find_step(snapshots, step).with_context(|| format!("unknown snapshot step {step}"))?;
        cur = snap.parent;
    }

    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut entries: BTreeMap<String, EntryKind> = BTreeMap::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: TimelineRecord = serde_json::from_str(trimmed)
            .with_context(|| format!("parse timeline record in {}", path.display()))?;
        match rec {
            TimelineRecord::Snapshot {
                step,
                entries: snap_entries,
                ..
            } if needed.contains(&step) => {
                entries = snap_entries;
                if step == target_step {
                    break;
                }
            }
            TimelineRecord::Delta {
                step,
                upsert,
                remove,
                ..
            } if needed.contains(&step) => {
                for k in remove {
                    entries.remove(&k);
                }
                for (k, v) in upsert {
                    entries.insert(k, v);
                }
                if step == target_step {
                    break;
                }
            }
            _ => {}
        }
    }

    Ok(entries)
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
        let entries = eng.entries_at(0).unwrap();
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
        assert_eq!(eng.entries_at(0).unwrap().len(), 46); // 45 files + 1 dir

        // Step 1: edit 1 file, delete 1 file, add 1 file -> persisted as Delta record.
        fs::write(work.join("batch/f00.txt"), "v1-0\n").unwrap();
        fs::remove_file(work.join("batch/f01.txt")).unwrap();
        fs::write(work.join("batch/new.txt"), "added\n").unwrap();
        eng.capture("step 1").unwrap();

        // Rewind to step 0 -> appends Head record.
        eng.rewind(0).unwrap();
        assert_eq!(eng.timeline().current_step, 0);

        // Reopen from timeline.jsonl and verify full fidelity (including non-current step 1).
        let reopened = SnapshotEngine::open_or_init(&work, &store).unwrap();
        assert_eq!(reopened.timeline().snapshots.len(), 2);
        assert_eq!(reopened.timeline().current_step, 0);
        assert_eq!(reopened.current_entries().len(), 46);
        let step1_entries = reopened.entries_at(1).unwrap();
        assert!(step1_entries.contains_key("batch/new.txt"));
        assert!(!step1_entries.contains_key("batch/f01.txt"));

        // Verify legacy timeline.json migration on open.
        let legacy = LegacyTimeline {
            workdir: reopened.timeline().workdir.clone(),
            ignore_dirs: reopened.timeline().ignore_dirs.clone(),
            current_step: reopened.timeline().current_step,
            snapshots: reopened
                .timeline()
                .snapshots
                .iter()
                .map(|s| LegacySnapshot {
                    step: s.step,
                    parent: s.parent,
                    label: s.label.clone(),
                    ts_unix_ms: s.ts_unix_ms,
                    duration_ms: s.duration_ms,
                    entries: reopened.entries_at(s.step).unwrap().into_owned(),
                    diff: s.diff.clone(),
                })
                .collect(),
        };
        let legacy_json = serde_json::to_vec_pretty(&legacy).unwrap();
        fs::remove_file(store.join("timeline.jsonl")).unwrap();
        fs::write(store.join("timeline.json"), legacy_json).unwrap();

        let mut migrated = SnapshotEngine::open_or_init(&work, &store).unwrap();
        assert!(store.join("timeline.jsonl").exists());
        assert!(!store.join("timeline.json").exists());
        fs::write(work.join("batch/f00.txt"), "v2-0\n").unwrap();
        migrated.capture("step 2").unwrap();
        assert_eq!(migrated.timeline().snapshots.len(), 3);
    }

    #[test]
    fn branched_timeline_after_rewind_reopens_and_diffs_accurately() {
        let tmp = TempDir::new().unwrap();
        let work = tmp.path().join("work");
        let store = tmp.path().join("store");
        fs::create_dir_all(&work).unwrap();

        fs::write(work.join("a.txt"), "v0\n").unwrap();
        let mut eng = SnapshotEngine::open_or_init(&work, &store).unwrap();

        // Branch A: step 1 adds b.txt
        fs::write(work.join("b.txt"), "from-branch-a\n").unwrap();
        eng.capture("branch A").unwrap();

        // Rewind to step 0, then create Branch B (step 2, parent = 0) adding c.txt
        eng.rewind(0).unwrap();
        fs::write(work.join("c.txt"), "from-branch-b\n").unwrap();
        eng.capture("branch B").unwrap();

        // Reopen from disk — must reconstruct step 2 along 0 -> 2 (NOT 0 -> 1 -> 2).
        let reopened = SnapshotEngine::open_or_init(&work, &store).unwrap();
        assert_eq!(reopened.timeline().current_step, 2);
        assert!(reopened.current_entries().contains_key("a.txt"));
        assert!(!reopened.current_entries().contains_key("b.txt"));
        assert!(reopened.current_entries().contains_key("c.txt"));

        // Diff between sibling branches 1 and 2 must show b.txt deleted and c.txt added.
        let diffs = reopened.diff(1, 2, false).unwrap();
        assert_eq!(diffs.len(), 2);
        assert!(diffs.iter().any(|d| d.path == "b.txt" && d.status == "deleted"));
        assert!(diffs.iter().any(|d| d.path == "c.txt" && d.status == "added"));
    }

    /// Distinct lengths per version so change detection never depends on mtime granularity.
    fn churn(i: usize) -> String {
        format!("{}\n", "c".repeat(i + 1))
    }

    #[test]
    fn compact_prunes_old_steps_and_unreferenced_blobs_while_keeping_shared_cow_blobs() {
        let tmp = TempDir::new().unwrap();
        let work = tmp.path().join("work");
        let store = tmp.path().join("store");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join("keep.txt"), "never changes\n").unwrap();
        fs::write(work.join("churn.txt"), churn(0)).unwrap();

        let mut eng = SnapshotEngine::open_or_init(&work, &store).unwrap();
        for i in 1..=10 {
            fs::write(work.join("churn.txt"), churn(i)).unwrap();
            assert_eq!(eng.capture(format!("step {i}")).unwrap().step, i);
        }
        let store_id = eng.store_id();
        assert_ne!(store_id, 0);

        let report = eng.compact(3).unwrap();
        assert_eq!(report.pruned_steps, 8);
        assert_eq!(report.kept_steps, 3);
        assert!(report.removed_blobs > 0);
        assert_eq!(eng.store_id(), store_id);
        let steps: Vec<usize> = eng.timeline().snapshots.iter().map(|s| s.step).collect();
        assert_eq!(steps, [8, 9, 10]);
        assert_eq!(eng.timeline().get(8).unwrap().parent, None);
        assert_eq!(eng.timeline().get(9).unwrap().parent, Some(8));

        // The shared baseline blob survives; blobs only pruned steps used are gone.
        assert!(store.join("blobs/0/keep.txt").exists());
        assert!(!store.join("blobs/0/churn.txt").exists());
        assert!(!store.join("blobs/1").exists());
        assert!(store.join("blobs/8/churn.txt").exists());
        assert!(!store.join("timeline.jsonl.compact.tmp").exists());

        // Compacting again within the window is a no-op.
        assert_eq!(eng.compact(3).unwrap().pruned_steps, 0);

        let mut eng = SnapshotEngine::open_or_init(&work, &store).unwrap();
        assert_eq!(eng.timeline().snapshots.len(), 3);
        assert_eq!(eng.timeline().current_step, 10);
        assert_eq!(eng.store_id(), store_id);
        fs::write(work.join("churn.txt"), churn(11)).unwrap();
        assert_eq!(eng.capture("after compaction").unwrap().step, 11);

        eng.rewind(8).unwrap();
        assert_eq!(fs::read_to_string(work.join("keep.txt")).unwrap(), "never changes\n");
        assert_eq!(fs::read_to_string(work.join("churn.txt")).unwrap(), churn(8));
        eng.rewind(11).unwrap();
        assert_eq!(fs::read_to_string(work.join("keep.txt")).unwrap(), "never changes\n");
        assert_eq!(fs::read_to_string(work.join("churn.txt")).unwrap(), churn(11));

        let summary = eng.change_summary(8, 10).unwrap();
        assert_eq!(summary.modified, ["churn.txt"]);
        assert!(summary.added.is_empty() && summary.deleted.is_empty());
        let diffs = eng.diff(8, 11, false).unwrap();
        assert_eq!(diffs.len(), 1);
        assert_eq!(diffs[0].path, "churn.txt");

        assert!(eng.entries_at(3).is_err());
        assert!(eng.rewind(3).is_err());
        assert!(eng.change_summary(3, 10).is_none());
        assert_eq!(eng.timeline().current_step, 11);
    }

    #[test]
    fn compact_preserves_current_step_and_branches_whose_fork_was_pruned() {
        let tmp = TempDir::new().unwrap();
        let work = tmp.path().join("work");
        let store = tmp.path().join("store");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join("a.txt"), churn(0)).unwrap();

        let mut eng = SnapshotEngine::open_or_init(&work, &store).unwrap();
        for i in 1..=5 {
            fs::write(work.join("a.txt"), churn(i)).unwrap();
            eng.capture(format!("main {i}")).unwrap();
        }
        // Fork at step 1: steps 6..=8 branch off it and keep sharing a.txt's step-1 blob.
        eng.rewind(1).unwrap();
        for i in 6..=8 {
            fs::write(work.join("b.txt"), churn(i)).unwrap();
            assert_eq!(eng.capture(format!("branch {i}")).unwrap().step, i);
        }
        assert_eq!(eng.timeline().get(6).unwrap().parent, Some(1));
        // Park the head on step 3, older than the newest four steps.
        eng.rewind(3).unwrap();

        let report = eng.compact(4).unwrap();
        assert_eq!(report.pruned_steps, 3, "cutoff is clamped to current_step 3");
        assert_eq!(report.kept_steps, 6);
        assert_eq!(eng.timeline().current_step, 3);
        assert_eq!(eng.timeline().get(3).unwrap().parent, None);
        assert_eq!(eng.timeline().get(6).unwrap().parent, None, "fork point was pruned");
        assert_eq!(eng.timeline().get(7).unwrap().parent, Some(6));
        assert!(store.join("blobs/1/a.txt").exists(), "branch still shares it");
        assert!(!store.join("blobs/2/a.txt").exists());

        drop(eng);
        let mut eng = SnapshotEngine::open_or_init(&work, &store).unwrap();
        assert_eq!(eng.timeline().current_step, 3);
        let tip = eng.entries_at(8).unwrap().into_owned();
        assert!(tip.contains_key("b.txt"));
        assert!(eng.change_summary(3, 8).is_none(), "disjoint roots share no ancestor");
        assert_eq!(eng.change_summary(6, 8).unwrap().modified, ["b.txt"]);

        eng.rewind(8).unwrap();
        assert_eq!(fs::read_to_string(work.join("a.txt")).unwrap(), churn(1));
        assert_eq!(fs::read_to_string(work.join("b.txt")).unwrap(), churn(8));
        eng.rewind(5).unwrap();
        assert_eq!(fs::read_to_string(work.join("a.txt")).unwrap(), churn(5));
        assert!(!work.join("b.txt").exists());
        eng.rewind(3).unwrap();
        assert_eq!(fs::read_to_string(work.join("a.txt")).unwrap(), churn(3));

        // Head-only compaction: keeping one step still keeps the (older) current step.
        let report = eng.compact(1).unwrap();
        assert_eq!(report.kept_steps, 6);
        assert_eq!(report.pruned_steps, 0);
        eng.rewind(8).unwrap();
        let report = eng.compact(1).unwrap();
        assert_eq!((report.pruned_steps, report.kept_steps), (5, 1));
        let eng = SnapshotEngine::open_or_init(&work, &store).unwrap();
        assert_eq!(eng.timeline().current_step, 8);
        assert_eq!(eng.current_entries().len(), 2);
        assert!(store.join("blobs/1/a.txt").exists());
        assert!(!store.join("blobs/3").exists());
    }

    #[test]
    fn compact_if_needed_applies_hysteresis_and_respects_zero() {
        let tmp = TempDir::new().unwrap();
        let work = tmp.path().join("work");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join("f.txt"), churn(0)).unwrap();

        let mut eng = SnapshotEngine::open_or_init(&work, tmp.path().join("off")).unwrap();
        eng.set_max_steps(0);
        for i in 1..=10 {
            fs::write(work.join("f.txt"), churn(i)).unwrap();
            eng.capture(format!("{i}")).unwrap();
        }
        assert!(eng.compact_if_needed().unwrap().is_none());
        assert_eq!(eng.timeline().snapshots.len(), 11);

        let mut eng = SnapshotEngine::open_or_init(&work, tmp.path().join("on")).unwrap();
        eng.set_max_steps(4);
        for i in 1..=3 {
            fs::write(work.join("f.txt"), churn(i)).unwrap();
            eng.capture(format!("{i}")).unwrap();
        }
        assert_eq!(eng.timeline().snapshots.len(), 4);
        assert!(eng.compact_if_needed().unwrap().is_none(), "4 < 4 + 1");

        // The fifth step crosses the threshold and capture compacts back to four.
        fs::write(work.join("f.txt"), churn(4)).unwrap();
        assert_eq!(eng.capture("4").unwrap().step, 4);
        let steps: Vec<usize> = eng.timeline().snapshots.iter().map(|s| s.step).collect();
        assert_eq!(steps, [1, 2, 3, 4]);
        assert!(eng.compact_if_needed().unwrap().is_none());
        fs::write(work.join("f.txt"), churn(5)).unwrap();
        assert_eq!(eng.capture("5").unwrap().step, 5);
        assert_eq!(eng.timeline().snapshots.len(), 4);
    }

    #[test]
    fn compact_skips_while_another_engine_holds_shared_store_lock() {
        let tmp = TempDir::new().unwrap();
        let work = tmp.path().join("work");
        let store = tmp.path().join("store");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join("f.txt"), "v0\n").unwrap();

        let mut eng1 = SnapshotEngine::open_or_init(&work, &store).unwrap();
        for i in 1..=6 {
            fs::write(work.join("f.txt"), format!("v{i}\n")).unwrap();
            eng1.capture(format!("{i}")).unwrap();
        }
        assert_eq!(eng1.timeline().snapshots.len(), 7);

        // A second engine holding LOCK_SH blocks compaction without failing.
        let eng2 = SnapshotEngine::open_or_init(&work, &store).unwrap();
        let rep = eng1.compact(3).unwrap();
        assert_eq!(rep.pruned_steps, 0);
        assert_eq!(rep.removed_blobs, 0);
        assert_eq!(eng1.timeline().snapshots.len(), 7);

        // Once the other reader/writer drops, exclusive upgrade succeeds.
        drop(eng2);
        let rep = eng1.compact(3).unwrap();
        assert_eq!(rep.pruned_steps, 4);
        assert_eq!(rep.kept_steps, 3);
        assert!(rep.removed_blobs >= 4);
        assert_eq!(eng1.timeline().snapshots.len(), 3);
    }
}
