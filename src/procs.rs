//! OS-native subprocess observer: every long-running command (`zoe delegate`, `zoe review`,
//! `cargo build`, dev servers, ...) is simply an OS descendant of the current `zoe` process.
//!
//! Discovery shells out to `ps` from the unsandboxed parent, walks the parent→children tree
//! from a root PID, and folds harness plumbing (`sandbox-exec`, `agy acp`, the persistent
//! Claude Code client, `sh -c` wrappers) so only the meaningful commands remain. `zoe delegate`
//! / `zoe review` (and the TUI, for `! <cmd>` jobs) tee output into a per-PID [`ProcLog`] that
//! `/ps` can tail live.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Max display width of [`SubprocessInfo::label`].
const LABEL_MAX_CHARS: usize = 72;

/// How long [`terminate_process`] waits between `SIGTERM` and `SIGKILL`.
#[cfg(unix)]
const TERMINATE_GRACE: std::time::Duration = std::time::Duration::from_millis(300);

/// One meaningful running descendant of the observed root process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubprocessInfo {
    pub pid: u32,
    pub ppid: u32,
    /// Compact elapsed time (`18s`, `1m12s`, `1h05m`, `1d02h`).
    pub elapsed: String,
    /// Elapsed wall-clock seconds behind [`Self::elapsed`].
    pub etime_secs: u64,
    /// Concise human-readable summary (`zoe delegate (opus) → claude`, `cargo build --release`).
    pub label: String,
    /// Full command line as reported by `ps`.
    pub command: String,
    /// Live log of this process or of the nearest ancestor below the root that has one.
    pub log_path: Option<PathBuf>,
}

/// One raw `ps` row.
#[derive(Debug, Clone)]
struct PsRow {
    pid: u32,
    ppid: u32,
    etime_secs: u64,
    /// Only if the scan asked for it and it is readable.
    cputime_centis: Option<u64>,
    command: String,
}

/// How a process participates in the folded tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Ignore it and everything below it (`ps`, IDE helper daemons).
    SkipSubtree,
    /// Plumbing: hide it but surface its descendants (`sandbox-exec`, `sh -c`, `agy acp`).
    Transparent,
    /// A real command: list it and stop descending.
    Meaningful,
}

const SHELLS: &[&str] = &["sh", "bash", "zsh", "fish", "dash", "ksh"];
const SCRIPT_HOSTS: &[&str] = &["node", "bun", "deno"];

/// Run `ps` and return the folded meaningful descendants of `root_pid` (oldest first).
/// Returns an empty list when `ps` is unavailable or fails.
pub fn scan_descendants(root_pid: u32) -> Vec<SubprocessInfo> {
    reap_inherited_children();
    let Some(raw) = run_ps() else {
        return Vec::new();
    };
    let mut procs = parse_ps_table(&raw, root_pid);
    let parents: HashMap<u32, u32> = parse_rows(&raw).iter().map(|r| (r.pid, r.ppid)).collect();
    for p in &mut procs {
        p.log_path = find_log_path(p.pid, root_pid, &parents, |pid| {
            let path = proc_log_path(pid);
            is_own_regular_file(&path).then_some(path)
        });
    }
    procs
}

/// Log of `pid` itself or of its nearest ancestor strictly below `root_pid`: a command's log is
/// often keyed by the PID of the folded `sh -c` wrapper above it.
fn find_log_path(
    pid: u32,
    root_pid: u32,
    parents: &HashMap<u32, u32>,
    log_of: impl Fn(u32) -> Option<PathBuf>,
) -> Option<PathBuf> {
    let mut seen = HashSet::new();
    let mut cur = pid;
    while cur != root_pid && seen.insert(cur) {
        if let Some(path) = log_of(cur) {
            return Some(path);
        }
        cur = *parents.get(&cur)?;
    }
    None
}

/// `ps` format shared by every scan (`stat` lets zombies be filtered out).
const PS_FORMAT: &str = "pid=,ppid=,stat=,etime=,command=";

fn run_ps() -> Option<String> {
    run_ps_with_pid().map(|(raw, _)| raw)
}

/// Trusted absolute path of `ps`: a sandbox-writable `PATH` entry must never decide what the
/// unsandboxed parent executes.
fn ps_binary() -> &'static str {
    ["/bin/ps", "/usr/bin/ps"]
        .into_iter()
        .find(|p| Path::new(p).is_file())
        .unwrap_or("/bin/ps")
}

/// Run `ps`, returning its output and its own PID (so callers can drop the `ps` row itself).
fn run_ps_with_pid() -> Option<(String, u32)> {
    run_ps_format(PS_FORMAT)
}

fn run_ps_format(format: &str) -> Option<(String, u32)> {
    // `-A` (= BSD `-ax`) and `-ww` (no width truncation) behave the same on macOS and procps.
    let child = std::process::Command::new(ps_binary())
        .args(["-A", "-ww", "-o", format])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let ps_pid = child.id();
    let out = child.wait_with_output().ok()?;
    out.status
        .success()
        .then(|| (String::from_utf8_lossy(&out.stdout).into_owned(), ps_pid))
}

/// Non-blockingly reap **every** terminated direct child of this process.
///
/// `waitpid(-1)` also consumes exit statuses that live `std`/`tokio` `Child` handles are still
/// going to wait for (their `wait()` would then fail with `ECHILD`), so this is only safe when
/// no such handle will ever be waited again — i.e. right before `exec()` in `/reload`.
/// Steady-state scans use [`reap_inherited_children`] instead.
pub fn reap_zombies() {
    #[cfg(unix)]
    {
        // SAFETY: WNOHANG never blocks; a null status pointer is explicitly allowed.
        while unsafe { libc::waitpid(-1, std::ptr::null_mut(), libc::WNOHANG) } > 0 {}
    }
}

/// Env var through which `/reload` hands the exec'd image the PIDs of children it inherits
/// (`<zoe pid>:<pid>,<pid>,...`). `exec()` keeps the PID, so the prefix proves the list was
/// meant for this process and not for a descendant that merely inherited the environment.
pub const INHERITED_CHILDREN_ENV: &str = "ZOE_RELOAD_INHERITED_CHILDREN";

/// Value for [`INHERITED_CHILDREN_ENV`]: every direct child of this process still alive right
/// before `exec()`. The new image has no `Child` handle for any of them, so nobody else would
/// ever reap them once they exit. Returns `None` when there are none (or `ps` failed).
pub fn inherited_children_env_value() -> Option<String> {
    let me = std::process::id();
    let (raw, ps_pid) = run_ps_with_pid()?;
    let pids: Vec<String> = parse_rows(&raw)
        .into_iter()
        .filter(|r| r.ppid == me && r.pid != ps_pid && r.pid != me)
        .map(|r| r.pid.to_string())
        .collect();
    (!pids.is_empty()).then(|| format!("{me}:{}", pids.join(",")))
}

fn parse_inherited_children(value: &str, me: u32) -> Vec<u32> {
    let Some((owner, list)) = value.split_once(':') else {
        return Vec::new();
    };
    if owner.trim().parse::<u32>().ok() != Some(me) {
        return Vec::new();
    }
    list.split(',')
        .filter_map(|p| p.trim().parse::<u32>().ok())
        .filter(|&p| p != 0 && p != me)
        .collect()
}

/// Children inherited across `/reload` that have not been reaped yet (lazily read from the env).
static INHERITED_CHILDREN: Mutex<Option<Vec<u32>>> = Mutex::new(None);

/// Reap (`waitpid(pid, WNOHANG)`) children inherited from the pre-`/reload` process image once
/// they exit, so they never linger as zombies. Only those exact PIDs are waited on, so exit
/// statuses owned by live `Child` handles of this image are never stolen.
pub fn reap_inherited_children() {
    let Ok(mut guard) = INHERITED_CHILDREN.lock() else {
        return;
    };
    let pending = guard.get_or_insert_with(|| {
        std::env::var(INHERITED_CHILDREN_ENV)
            .map(|v| parse_inherited_children(&v, std::process::id()))
            .unwrap_or_default()
    });
    reap_pids(pending);
}

/// `waitpid(pid, WNOHANG)` each PID, keeping only those still running.
fn reap_pids(pids: &mut Vec<u32>) {
    #[cfg(unix)]
    pids.retain(|&pid| {
        let Ok(pid) = i32::try_from(pid) else {
            return false;
        };
        // SAFETY: WNOHANG never blocks; a null status pointer is explicitly allowed. `0` means
        // still running; a PID means reaped; `-1` (ECHILD) means it is not ours any more.
        unsafe { libc::waitpid(pid, std::ptr::null_mut(), libc::WNOHANG) == 0 }
    });
    #[cfg(not(unix))]
    pids.clear();
}

fn parse_rows(raw: &str) -> Vec<PsRow> {
    parse_rows_with(raw, false)
}

/// Parse [`PS_FORMAT`] rows, or [`PS_IDLE_FORMAT`] ones if `with_cputime`.
fn parse_rows_with(raw: &str, with_cputime: bool) -> Vec<PsRow> {
    raw.lines()
        .filter_map(|line| {
            let mut rest = line.trim_start();
            let mut next_field = || {
                let s = rest;
                let end = s.find(char::is_whitespace).unwrap_or(s.len());
                rest = s[end..].trim_start();
                &s[..end]
            };
            let pid = next_field().parse().ok()?;
            let ppid = next_field().parse().ok()?;
            let stat = next_field().to_string();
            let cputime_centis =
                if with_cputime { parse_cputime_centis(next_field()) } else { None };
            let etime_secs = parse_etime(next_field())?;
            let command = rest.trim_end().to_string();
            // Zombies (`Z`, `Z+`; macOS `(agy)`, Linux `[agy] <defunct>`) have already exited:
            // they are not running work and cannot be signalled meaningfully.
            (!command.is_empty() && !stat.is_empty() && !stat.starts_with('Z')).then_some(PsRow {
                pid,
                ppid,
                etime_secs,
                cputime_centis,
                command,
            })
        })
        .collect()
}

fn children_map(rows: &[PsRow]) -> HashMap<u32, Vec<usize>> {
    let mut map: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, r) in rows.iter().enumerate() {
        if r.pid != r.ppid {
            map.entry(r.ppid).or_default().push(i);
        }
    }
    // Oldest first, then PID, so walks are deterministic.
    for kids in map.values_mut() {
        kids.sort_by_key(|&i| (std::cmp::Reverse(rows[i].etime_secs), rows[i].pid));
    }
    map
}

/// Parse `ps -o pid=,ppid=,stat=,etime=,command=` output and fold the descendants of `root_pid` into
/// the meaningful commands an operator cares about (oldest first). Pure: `log_path` is `None`.
pub fn parse_ps_table(raw: &str, root_pid: u32) -> Vec<SubprocessInfo> {
    let rows = parse_rows(raw);
    fold_rows(&rows, &children_map(&rows), root_pid)
}

fn fold_rows(
    rows: &[PsRow],
    kids: &HashMap<u32, Vec<usize>>,
    root_pid: u32,
) -> Vec<SubprocessInfo> {
    let mut found: Vec<usize> = Vec::new();
    let mut visited: HashSet<u32> = HashSet::from([root_pid]);
    let mut stack: Vec<u32> = vec![root_pid];
    while let Some(pid) = stack.pop() {
        for &i in kids.get(&pid).map(Vec::as_slice).unwrap_or(&[]).iter().rev() {
            let row = &rows[i];
            if !visited.insert(row.pid) {
                continue;
            }
            match classify(&row.command) {
                Kind::SkipSubtree => {}
                Kind::Transparent => stack.push(row.pid),
                Kind::Meaningful => found.push(i),
            }
        }
    }
    found.sort_by_key(|&i| (std::cmp::Reverse(rows[i].etime_secs), rows[i].pid));
    found
        .into_iter()
        .map(|i| {
            let row = &rows[i];
            let mut label = summarize(&row.command);
            if zoe_subcommand(&row.command).is_some()
                && let Some(child) = first_worker_child(rows, kids, row.pid)
            {
                label = format!("{label} → {child}");
            }
            SubprocessInfo {
                pid: row.pid,
                ppid: row.ppid,
                elapsed: format_elapsed(row.etime_secs),
                etime_secs: row.etime_secs,
                label: truncate_chars(&label, LABEL_MAX_CHARS),
                command: row.command.clone(),
                log_path: None,
            }
        })
        .collect()
}

/// PIDs of every descendant of `root_pid` (unfiltered), from raw `ps` output.
fn descendant_pids(raw: &str, root_pid: u32) -> HashSet<u32> {
    let rows = parse_rows(raw);
    descendants_in(&rows, &children_map(&rows), root_pid)
}

fn descendants_in(
    rows: &[PsRow],
    kids: &HashMap<u32, Vec<usize>>,
    root_pid: u32,
) -> HashSet<u32> {
    let mut seen: HashSet<u32> = HashSet::new();
    let mut stack = vec![root_pid];
    while let Some(pid) = stack.pop() {
        for &i in kids.get(&pid).map(Vec::as_slice).unwrap_or(&[]) {
            let child = rows[i].pid;
            if child != root_pid && seen.insert(child) {
                stack.push(child);
            }
        }
    }
    seen
}

/// Name of the first real worker below a `zoe delegate` / `zoe review` (e.g. `claude`),
/// skipping shells, sandbox wrappers and `ps`.
fn first_worker_child(rows: &[PsRow], kids: &HashMap<u32, Vec<usize>>, pid: u32) -> Option<String> {
    let mut stack = vec![pid];
    let mut seen = HashSet::from([pid]);
    while let Some(p) = stack.pop() {
        for &i in kids.get(&p).map(Vec::as_slice).unwrap_or(&[]).iter().rev() {
            let row = &rows[i];
            if !seen.insert(row.pid) {
                continue;
            }
            let prog = effective_program(&row.command);
            if prog == "ps" {
                continue;
            }
            if SHELLS.contains(&prog.as_str()) || prog == "sandbox-exec" || prog == "bwrap" {
                stack.push(row.pid);
                continue;
            }
            return Some(prog);
        }
    }
    None
}

fn basename(token: &str) -> &str {
    let b = token.rsplit('/').next().unwrap_or(token);
    b.trim_start_matches('-')
}

/// Program name with script hosts unwrapped (`node /x/claude.js ...` → `claude`).
fn effective_program(command: &str) -> String {
    let mut toks = command.split_whitespace();
    let prog = basename(toks.next().unwrap_or(""));
    if SCRIPT_HOSTS.contains(&prog)
        && let Some(script) = toks.find(|t| !t.starts_with('-'))
    {
        let s = basename(script);
        let s = s
            .strip_suffix(".js")
            .or_else(|| s.strip_suffix(".mjs"))
            .or_else(|| s.strip_suffix(".cjs"))
            .unwrap_or(s);
        return s.to_string();
    }
    prog.to_string()
}

fn classify(command: &str) -> Kind {
    let prog = effective_program(command);
    let args: Vec<&str> = command.split_whitespace().skip(1).collect();
    let lower = prog.to_ascii_lowercase();
    if prog == "ps" || lower.starts_with("language_server") || lower.starts_with("antigravity") {
        return Kind::SkipSubtree;
    }
    if prog == "sandbox-exec" || prog == "bwrap" {
        return Kind::Transparent;
    }
    if prog == "agy" && args.iter().any(|a| *a == "acp" || *a == "--acp") {
        return Kind::Transparent;
    }
    // The TUI's persistent Claude Code client (stream-json over stdio) is harness plumbing;
    // its tool commands below it are what matter.
    if prog == "claude"
        && args.contains(&"--input-format")
        && args.contains(&"stream-json")
    {
        return Kind::Transparent;
    }
    if SHELLS.contains(&prog.as_str()) {
        // `sh -c ...` wrappers and interactive/login shells hide; `bash build.sh` is real work.
        let wrapper = args.iter().any(|a| a.starts_with('-') && !a.starts_with("--") && a.contains('c'))
            || args.iter().all(|a| a.starts_with('-'));
        return if wrapper { Kind::Transparent } else { Kind::Meaningful };
    }
    Kind::Meaningful
}

/// `Some("delegate" | "review")` when `command` runs `zoe delegate` / `zoe review`.
fn zoe_subcommand(command: &str) -> Option<&'static str> {
    let mut toks = command.split_whitespace();
    if basename(toks.next()?) != "zoe" {
        return None;
    }
    toks.find_map(|t| match t {
        "delegate" => Some("delegate"),
        "review" => Some("review"),
        _ => None,
    })
}

/// Value of the first `--name X` / `--name=X` / `-s X` option after the zoe subcommand.
fn zoe_option<'a>(command: &'a str, long: &[&str], short: &str) -> Option<&'a str> {
    let toks: Vec<&str> = command.split_whitespace().collect();
    let start = toks
        .iter()
        .position(|t| *t == "delegate" || *t == "review")?;
    let mut it = toks[start + 1..].iter();
    while let Some(t) = it.next() {
        for l in long {
            if let Some(v) = t.strip_prefix(l).and_then(|r| r.strip_prefix('=')) {
                return Some(v);
            }
        }
        if long.contains(t) || *t == short {
            return it.next().copied();
        }
    }
    None
}

/// Concise command summary: program basename + args, with `zoe delegate` / `zoe review`
/// condensed to their model/profile.
fn summarize(command: &str) -> String {
    let clean: String = command
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    if let Some(sub) = zoe_subcommand(&clean) {
        let target = match sub {
            "delegate" => zoe_option(&clean, &["--model"], "")
                .or_else(|| zoe_option(&clean, &["--profile"], "-m")),
            _ => zoe_option(&clean, &["--profile"], "-p"),
        };
        return match target {
            Some(t) => format!("zoe {sub} ({t})"),
            None => format!("zoe {sub}"),
        };
    }
    let mut toks = clean.split_whitespace();
    let prog = basename(toks.next().unwrap_or(""));
    let rest: Vec<&str> = toks.collect();
    if rest.is_empty() {
        prog.to_string()
    } else {
        format!("{prog} {}", rest.join(" "))
    }
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
    out.truncate(out.trim_end().len());
    out.push('…');
    out
}

/// Parse `ps` `etime` (`SS`, `MM:SS`, `HH:MM:SS`, `D-HH:MM:SS`) into seconds.
fn parse_etime(s: &str) -> Option<u64> {
    let (days, clock) = match s.split_once('-') {
        Some((d, rest)) => (d.parse::<u64>().ok()?, rest),
        None => (0, s),
    };
    let parts: Vec<u64> = clock
        .split(':')
        .map(|p| p.parse::<u64>().ok())
        .collect::<Option<_>>()?;
    let (h, m, sec) = match parts.as_slice() {
        [sec] => (0, 0, *sec),
        [m, sec] => (0, *m, *sec),
        [h, m, sec] => (*h, *m, *sec),
        _ => return None,
    };
    Some(days * 86_400 + h * 3_600 + m * 60 + sec)
}

/// Parse `ps` `time` (macOS `mm:ss.cc` / `h:mm:ss`, Linux `[d-]hh:mm:ss`) into centiseconds.
fn parse_cputime_centis(s: &str) -> Option<u64> {
    fn num(s: &str) -> Option<u64> {
        // `u64::from_str` alone would accept a leading `+`.
        s.bytes().all(|b| b.is_ascii_digit()).then(|| s.parse().ok())?
    }
    let (days, clock) = match s.split_once('-') {
        Some((d, rest)) => (num(d)?, rest),
        None => (0, s),
    };
    // macOS prints the locale's decimal separator.
    let (clock, centis) = match clock.split_once(['.', ',']) {
        Some((c, frac)) => {
            let scale = match frac.len() {
                1 => 10,
                2 => 1,
                _ => return None,
            };
            (c, num(frac)? * scale)
        }
        None => (clock, 0),
    };
    let parts: Vec<u64> = clock.split(':').map(num).collect::<Option<_>>()?;
    let (h, m, sec) = match parts.as_slice() {
        [m, sec] => (0, *m, *sec),
        [h, m, sec] => (*h, *m, *sec),
        _ => return None,
    };
    if sec >= 60 {
        return None;
    }
    days.checked_mul(24)?
        .checked_add(h)?
        .checked_mul(60)?
        .checked_add(m)?
        .checked_mul(60)?
        .checked_add(sec)?
        .checked_mul(100)?
        .checked_add(centis)
}

/// Compact elapsed display: `18s`, `1m12s`, `1h05m`, `1d02h`.
pub(crate) fn format_elapsed(secs: u64) -> String {
    match secs {
        s if s < 60 => format!("{s}s"),
        s if s < 3_600 => format!("{}m{:02}s", s / 60, s % 60),
        s if s < 86_400 => format!("{}h{:02}m", s / 3_600, (s % 3_600) / 60),
        s => format!("{}d{:02}h", s / 86_400, (s % 86_400) / 3_600),
    }
}

/// Live log path for `pid`: `/tmp/zoe-proc-<euid>-<pid>.log` (per-user, per-process).
pub fn proc_log_path(pid: u32) -> PathBuf {
    #[cfg(unix)]
    {
        // SAFETY: geteuid has no preconditions and cannot fail.
        let uid = unsafe { libc::geteuid() };
        PathBuf::from(format!("/tmp/zoe-proc-{uid}-{pid}.log"))
    }
    #[cfg(not(unix))]
    {
        std::env::temp_dir().join(format!("zoe-proc-{pid}.log"))
    }
}

/// Regular file (not a symlink) owned by the current user.
fn is_own_regular_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if !meta.file_type().is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // SAFETY: geteuid has no preconditions and cannot fail.
        meta.uid() == unsafe { libc::geteuid() }
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Per-process live progress log at [`proc_log_path`], removed on drop.
/// Every operation is best-effort: a log that cannot be created silently becomes a no-op.
pub struct ProcLog {
    path: PathBuf,
    file: Option<File>,
}

impl ProcLog {
    pub fn create() -> Self {
        Self::create_at(proc_log_path(std::process::id()))
    }

    /// Log for a child process whose output the caller tees.
    pub fn create_for_pid(pid: u32) -> Self {
        Self::create_at(proc_log_path(pid))
    }

    fn create_at(path: PathBuf) -> Self {
        // A stale file from a recycled PID of ours is replaced; in sticky `/tmp` another user's
        // file (or symlink) cannot be removed, so `create_new` fails and logging is disabled.
        let _ = std::fs::remove_file(&path);
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        }
        let file = opts.open(&path).ok();
        Self { path, file }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Append one line (newlines inside `line` are kept) and flush immediately.
    pub fn write_line(&self, line: &str) {
        if let Some(mut f) = self.file.as_ref() {
            let _ = f.write_all(format!("{}\n", line.trim_end_matches('\n')).as_bytes());
            let _ = f.flush();
        }
    }

    /// Start the log over once it exceeds `max_bytes` (only its tail is ever read), so a chatty
    /// long-running command cannot fill the disk.
    pub fn restart_if_larger_than(&self, max_bytes: u64) {
        if let Some(mut f) = self.file.as_ref()
            && f.metadata().is_ok_and(|m| m.len() > max_bytes)
            && f.set_len(0).is_ok()
        {
            let _ = f.seek(SeekFrom::Start(0));
        }
    }
}

impl Drop for ProcLog {
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Last `max_lines` lines of a live log, reading at most the trailing `max_bytes`.
/// Control characters (ANSI escapes etc.) are stripped so the TUI cannot be garbled.
pub fn read_log_tail(path: &Path, max_lines: usize, max_bytes: usize) -> Vec<String> {
    if max_lines == 0 || !is_own_regular_file(path) {
        return Vec::new();
    }
    let Ok(mut f) = File::open(path) else {
        return Vec::new();
    };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let start = len.saturating_sub(max_bytes as u64);
    if f.seek(SeekFrom::Start(start)).is_err() {
        return Vec::new();
    }
    let mut buf = Vec::with_capacity((len - start) as usize);
    if f.take(max_bytes as u64).read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines: Vec<&str> = text.lines().collect();
    if start > 0 && !lines.is_empty() {
        // The first line was cut mid-way by the byte window.
        lines.remove(0);
    }
    let skip = lines.len().saturating_sub(max_lines);
    lines[skip..]
        .iter()
        .map(|l| {
            l.chars()
                .filter_map(|c| match c {
                    '\t' => Some(' '),
                    c if c.is_control() => None,
                    c => Some(c),
                })
                .collect()
        })
        .collect()
}

/// Send `SIGTERM` to `pid` and all of its descendants, then `SIGKILL` to those still running
/// [`TERMINATE_GRACE`] later (blocks until they exit or that elapses), but only if `pid` is still a descendant of
/// this process (guards against a PID that exited and was recycled by an unrelated program).
pub fn terminate_process(pid: u32) -> io::Result<()> {
    let me = std::process::id();
    if pid == me || pid == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "refusing to signal zoe itself"));
    }
    let raw = run_ps().ok_or_else(|| io::Error::other("cannot list processes (ps failed)"))?;
    if !descendant_pids(&raw, me).contains(&pid) {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("PID {pid} is no longer a subprocess of zoe"),
        ));
    }
    #[cfg(unix)]
    {
        let mut tracked = descendant_pids(&raw, pid);
        tracked.remove(&me);
        tracked.remove(&pid);
        let res = signal_pid(pid, libc::SIGTERM);
        for &child in &tracked {
            // Best-effort: it may already have exited along with its parent.
            let _ = signal_pid(child, libc::SIGTERM);
        }
        tracked.insert(pid);
        let deadline = std::time::Instant::now() + TERMINATE_GRACE;
        loop {
            // Without a fresh table, a tracked PID may have been recycled: do not signal it.
            let Some(raw) = run_ps() else { return res };
            let running: HashSet<u32> = parse_rows(&raw).iter().map(|r| r.pid).collect();
            tracked.retain(|p| running.contains(p));
            if tracked.is_empty() {
                return res;
            }
            if std::time::Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        for &survivor in &tracked {
            let _ = signal_pid(survivor, libc::SIGKILL);
        }
        res
    }
    #[cfg(not(unix))]
    {
        Err(io::Error::new(io::ErrorKind::Unsupported, "terminate is only supported on unix"))
    }
}

#[cfg(unix)]
fn signal_pid(pid: u32, sig: libc::c_int) -> io::Result<()> {
    // `kill(0)` and negative PIDs address whole groups.
    let pid = libc::pid_t::try_from(pid)
        .ok()
        .filter(|&p| p > 0)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "PID out of range"))?;
    // SAFETY: plain syscall on a validated single PID.
    if unsafe { libc::kill(pid, sig) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Signal every member of process group `pgid`; refuses zoe's own group and special values.
#[cfg(unix)]
fn signal_pgid(pgid: u32, sig: libc::c_int) -> io::Result<()> {
    // SAFETY: getpgrp has no preconditions and cannot fail.
    let own = unsafe { libc::getpgrp() };
    // Out-of-range values must not wrap: `kill(-(-1))` would hit init, `kill(-1)` everything.
    let pgid = libc::pid_t::try_from(pgid)
        .ok()
        .filter(|&p| p > 1 && p != own)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "refusing to signal this group"))?;
    // SAFETY: plain syscall on a validated group ID.
    if unsafe { libc::kill(-pgid, sig) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// `(leader is listed, some member is running)` for group `pgid` in `ps -o pid=,pgid=,stat=` rows.
#[cfg(unix)]
fn parse_group_rows(raw: &str, pgid: u32) -> (bool, bool) {
    let (mut leader, mut running) = (false, false);
    for line in raw.lines() {
        let mut fields = line.split_whitespace();
        let mut num = || fields.next()?.parse::<u32>().ok();
        let (Some(pid), Some(group)) = (num(), num()) else { continue };
        leader |= pid == pgid;
        running |= group == pgid && fields.next().is_some_and(|stat| !stat.starts_with('Z'));
    }
    (leader, running)
}

/// [`parse_group_rows`] of the live process table; `None` if `ps` is unavailable.
#[cfg(unix)]
fn scan_group(pgid: u32) -> Option<(bool, bool)> {
    let out = std::process::Command::new(ps_binary())
        .args(["-A", "-o", "pid=,pgid=,stat="])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| parse_group_rows(&String::from_utf8_lossy(&out.stdout), pgid))
}

/// Process group `pgid` still has a running (non-zombie) member.
pub(crate) fn pgid_has_members(pgid: u32) -> bool {
    #[cfg(unix)]
    {
        // The syscall settles the common (empty) case without spawning `ps`.
        signal_pgid(pgid, 0).is_ok() && scan_group(pgid).is_none_or(|(_, running)| running)
    }
    #[cfg(not(unix))]
    {
        let _ = pgid;
        false
    }
}

/// `SIGTERM` process group `pgid` (never zoe's own group, `0` or `1`), immediately followed by
/// `SIGKILL`, for callers that cannot wait. Best-effort.
pub(crate) fn kill_pgid(pgid: u32) {
    #[cfg(unix)]
    {
        let _ = signal_pgid(pgid, libc::SIGTERM);
        let _ = signal_pgid(pgid, libc::SIGKILL);
    }
    #[cfg(not(unix))]
    let _ = pgid;
}

/// `SIGTERM` every descendant of this process, wait up to `grace` for them to exit, then
/// `SIGKILL` the survivors. Blocking; returns as soon as none remain.
pub fn terminate_all_descendants(grace: std::time::Duration) {
    terminate_descendants_of(std::process::id(), grace);
}

fn terminate_descendants_of(root: u32, grace: std::time::Duration) {
    #[cfg(unix)]
    {
        let me = std::process::id();
        // Descendants seen so far that are still running. They stay tracked when their parent
        // dies first and they are reparented out of our tree.
        let mut tracked: HashSet<u32> = HashSet::new();
        let mut scan = || {
            let (raw, ps_pid) = run_ps_with_pid()?;
            tracked.extend(descendant_pids(&raw, root));
            let running: HashSet<u32> = parse_rows(&raw).iter().map(|r| r.pid).collect();
            tracked.retain(|p| running.contains(p) && ![0, me, ps_pid].contains(p));
            Some(tracked.clone())
        };
        let signal_all = |pids: &HashSet<u32>, sig| {
            for &pid in pids {
                let _ = signal_pid(pid, sig);
            }
        };
        let deadline = std::time::Instant::now() + grace;
        let Some(mut alive) = scan() else { return };
        signal_all(&alive, libc::SIGTERM);
        while !alive.is_empty() {
            if std::time::Instant::now() >= deadline {
                signal_all(&alive, libc::SIGKILL);
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
            match scan() {
                Some(now) => alive = now,
                None => return,
            }
        }
    }
    #[cfg(not(unix))]
    let _ = (root, grace);
}

// ---------------------------------------------------------------------------------------------
// Idle reaper: terminates descendants that have done nothing for `[procs].idle_reap_mins`.
// ---------------------------------------------------------------------------------------------

/// Minimum time between two process-table polls of [`IdleReaper::tick`].
const MIN_REAP_POLL_INTERVAL: Duration = Duration::from_secs(30);

/// `lsof` can hang (e.g. on a dead network mount); give up after this long.
const LSOF_TIMEOUT: Duration = Duration::from_secs(5);

/// [`PS_FORMAT`] plus the accumulated CPU time.
const PS_IDLE_FORMAT: &str = "pid=,ppid=,stat=,time=,etime=,command=";

/// One idle subtree terminated by [`IdleReaper::tick`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReapedIdle {
    pub pid: u32,
    pub label: String,
    pub idle_secs: u64,
}

/// A meaningful descendant and the totals of the subtree it heads.
#[derive(Debug, Clone)]
struct IdleCandidate {
    pid: u32,
    label: String,
    /// Age of the process; going backwards means the PID was recycled.
    etime_secs: u64,
    /// CPU time of the whole subtree.
    cputime_centis: u64,
    /// PIDs of the whole subtree, `pid` first.
    pids: Vec<u32>,
    /// Command lines of the whole subtree.
    commands: Vec<String>,
}

#[derive(Debug)]
struct IdleTrack {
    last_cputime_centis: u64,
    etime_secs: u64,
    idle_since: Instant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TcpActivity {
    Established,
    None,
    /// Could not be determined: never kill on this.
    Unknown,
}

/// Supervisor that terminates idle descendants. Poll [`IdleReaper::tick`] as often as convenient,
/// from a thread that may block.
pub struct IdleReaper {
    idle_after: Duration,
    /// Lowercased, non-empty.
    keep_patterns: Vec<String>,
    tracked: HashMap<u32, IdleTrack>,
    last_poll: Option<Instant>,
}

impl IdleReaper {
    pub fn new(cfg: &crate::config::ProcsConfig) -> Self {
        Self {
            idle_after: Duration::from_secs(cfg.idle_reap_mins.saturating_mul(60)),
            keep_patterns: cfg
                .keep_patterns
                .iter()
                .filter(|p| !p.trim().is_empty())
                .map(|p| p.to_lowercase())
                .collect(),
            tracked: HashMap::new(),
            last_poll: None,
        }
    }

    pub fn is_enabled(&self) -> bool {
        !self.idle_after.is_zero()
    }

    /// Terminate the descendants of `root_pid` that have been idle for long enough. A cheap no-op
    /// when disabled or within [`MIN_REAP_POLL_INTERVAL`] of the last poll; otherwise blocking.
    pub fn tick(&mut self, root_pid: u32) -> Vec<ReapedIdle> {
        let now = Instant::now();
        if !self.poll_due(now) {
            return Vec::new();
        }
        let Some((raw, _)) = run_ps_format(PS_IDLE_FORMAT) else {
            return Vec::new();
        };
        let candidates = idle_candidates(&raw, root_pid);
        self.evaluate_candidates(now, &candidates, established_tcp, terminate_process)
    }

    /// Whether to poll at `now`; if so, starts the next throttling interval.
    fn poll_due(&mut self, now: Instant) -> bool {
        let due = self.is_enabled()
            && self
                .last_poll
                .is_none_or(|t| now.duration_since(t) >= MIN_REAP_POLL_INTERVAL);
        if due {
            self.last_poll = Some(now);
        }
        due
    }

    /// Reaping a candidate takes its whole subtree down, so a match anywhere in it counts.
    fn is_kept(&self, c: &IdleCandidate) -> bool {
        c.commands.iter().any(|cmd| {
            let cmd = cmd.to_lowercase();
            self.keep_patterns.iter().any(|p| cmd.contains(p))
        })
    }

    fn evaluate_candidates(
        &mut self,
        now: Instant,
        candidates: &[IdleCandidate],
        mut has_active_tcp: impl FnMut(&[u32]) -> TcpActivity,
        mut kill: impl FnMut(u32) -> io::Result<()>,
    ) -> Vec<ReapedIdle> {
        if !self.is_enabled() {
            return Vec::new();
        }
        let candidates: Vec<&IdleCandidate> =
            candidates.iter().filter(|c| !self.is_kept(c)).collect();
        let present: HashSet<u32> = candidates.iter().map(|c| c.pid).collect();
        self.tracked.retain(|pid, _| present.contains(pid));

        let mut reaped = Vec::new();
        for c in candidates {
            let track = self.tracked.entry(c.pid).or_insert(IdleTrack {
                last_cputime_centis: c.cputime_centis,
                etime_secs: c.etime_secs,
                idle_since: now,
            });
            let recycled = c.etime_secs < track.etime_secs;
            track.etime_secs = c.etime_secs;
            if recycled || c.cputime_centis != track.last_cputime_centis {
                track.last_cputime_centis = c.cputime_centis;
                track.idle_since = now;
            }
            let idle = now.duration_since(track.idle_since);
            if idle < self.idle_after {
                continue;
            }
            match has_active_tcp(&c.pids) {
                TcpActivity::Established => track.idle_since = now,
                TcpActivity::Unknown => {}
                TcpActivity::None => {
                    self.tracked.remove(&c.pid);
                    // An error means it exited by itself meanwhile, or cannot be signalled.
                    if kill(c.pid).is_ok() {
                        reaped.push(ReapedIdle {
                            pid: c.pid,
                            label: c.label.clone(),
                            idle_secs: idle.as_secs(),
                        });
                    }
                }
            }
        }
        reaped
    }
}

/// Meaningful descendants of `root_pid` in [`PS_IDLE_FORMAT`] output. A subtree with an unreadable
/// CPU time is left out, as it cannot be proven idle.
fn idle_candidates(raw: &str, root_pid: u32) -> Vec<IdleCandidate> {
    let rows = parse_rows_with(raw, true);
    let kids = children_map(&rows);
    let by_pid: HashMap<u32, &PsRow> = rows.iter().map(|r| (r.pid, r)).collect();
    fold_rows(&rows, &kids, root_pid)
        .into_iter()
        .filter_map(|info| {
            let mut pids = vec![info.pid];
            pids.extend(descendants_in(&rows, &kids, info.pid));
            let subtree: Vec<&PsRow> = pids.iter().filter_map(|p| by_pid.get(p).copied()).collect();
            Some(IdleCandidate {
                pid: info.pid,
                label: info.label,
                etime_secs: by_pid.get(&info.pid)?.etime_secs,
                cputime_centis: subtree.iter().map(|r| r.cputime_centis).sum::<Option<u64>>()?,
                commands: subtree.iter().map(|r| r.command.clone()).collect(),
                pids,
            })
        })
        .collect()
}

/// Trusted absolute path of `lsof` (see [`ps_binary`]), if installed.
fn lsof_binary() -> Option<&'static str> {
    ["/usr/sbin/lsof", "/usr/bin/lsof"]
        .into_iter()
        .find(|p| Path::new(p).is_file())
}

/// Does any of `pids` hold an `ESTABLISHED` TCP connection? Without `lsof` there is no way to
/// tell, and CPU time alone decides.
fn established_tcp(pids: &[u32]) -> TcpActivity {
    let Some(lsof) = lsof_binary() else {
        return TcpActivity::None;
    };
    let list: Vec<String> = pids.iter().map(u32::to_string).collect();
    let child = std::process::Command::new(lsof)
        // `-w`: warnings would be indistinguishable from errors.
        .args(["-w", "-nP", "-a", "-p", &list.join(","), "-iTCP", "-sTCP:ESTABLISHED"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn();
    let Ok(mut child) = child else {
        return TcpActivity::Unknown;
    };
    let deadline = Instant::now() + LSOF_TIMEOUT;
    // Output that overflows the pipe also ends in the timeout, which errs on the safe side.
    while let Ok(None) = child.try_wait() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            // Reap it elsewhere: one stuck in the kernel may take a while to die.
            std::thread::spawn(move || child.wait());
            return TcpActivity::Unknown;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    match child.wait_with_output() {
        Ok(out) => interpret_lsof(
            out.status.code(),
            &String::from_utf8_lossy(&out.stdout),
            &String::from_utf8_lossy(&out.stderr),
        ),
        Err(_) => TcpActivity::Unknown,
    }
}

/// `lsof` exits with 1 both on errors and when any listed PID has nothing to report.
fn interpret_lsof(code: Option<i32>, stdout: &str, stderr: &str) -> TcpActivity {
    if stdout.contains("ESTABLISHED") {
        TcpActivity::Established
    } else if matches!(code, Some(0 | 1)) && stdout.trim().is_empty() && stderr.trim().is_empty() {
        TcpActivity::None
    } else {
        TcpActivity::Unknown
    }
}

// ---------------------------------------------------------------------------------------------
// Orphan lease: macOS has no `PR_SET_PDEATHSIG`, so a SIGKILLed zoe cannot take its children with
// it. Instead every zoe lists the process groups it owns in a file it keeps `flock`ed. The kernel
// drops the lock when zoe dies however it dies, so the next zoe that can take the lock knows the
// owner is gone and reaps what it left behind.
// ---------------------------------------------------------------------------------------------

/// One process group left behind by a dead zoe and terminated by [`reap_dead_leases`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReapedOrphan {
    pub owner_pid: u32,
    pub pgid: u32,
}

/// Process group registered in the lease for as long as this value lives; dropping it kills
/// the group and unregisters it.
pub(crate) struct OwnedPgid(u32);

impl OwnedPgid {
    pub(crate) fn register(pgid: u32) -> Self {
        register_owned_pgid(pgid);
        Self(pgid)
    }
}

impl Drop for OwnedPgid {
    fn drop(&mut self) {
        kill_pgid(self.0);
        unregister_owned_pgid(self.0);
    }
}

/// Dedicated OS-sandbox-protected directory for orphan process-group leases
/// (`~/.config/zoe/leases`). Protected from sandbox writes via `protected_write_paths` so a
/// sandboxed agent can never forge a dead lease to signal host processes (Red Line 1).
pub fn lease_dir() -> Option<PathBuf> {
    crate::secrets::config_dir().map(|d| d.join("leases"))
}

/// Ensure [`lease_dir`] exists with owner-only (`0700`) permissions.
pub fn ensure_lease_dir() -> Option<PathBuf> {
    let dir = lease_dir()?;
    std::fs::create_dir_all(&dir).ok()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
    }
    Some(dir)
}

#[cfg(unix)]
pub use lease::{
    init_lease, reap_dead_leases, register_owned_pgid, release_lease, terminate_leased_groups,
    unregister_owned_pgid,
};

#[cfg(not(unix))]
mod lease_stub {
    pub fn init_lease() {}
    pub fn register_owned_pgid(_pgid: u32) {}
    pub fn unregister_owned_pgid(_pgid: u32) {}
    pub fn release_lease() {}
    pub fn terminate_leased_groups() {}
    pub fn reap_dead_leases() -> Vec<super::ReapedOrphan> {
        Vec::new()
    }
}
#[cfg(not(unix))]
pub use lease_stub::*;

#[cfg(unix)]
mod lease {
    use super::{
        ReapedOrphan, ensure_lease_dir, is_own_regular_file, lease_dir, ps_binary, scan_group,
        signal_pgid,
    };
    use serde::{Deserialize, Serialize};
    use std::fs::{File, OpenOptions};
    use std::io::{self, Read};
    use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
    use std::os::unix::io::AsRawFd;
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, MutexGuard};
    use std::time::{Duration, Instant};

    /// A lease is a handful of short entries; never slurp more than this.
    const MAX_LEASE_BYTES: u64 = 1 << 20;
    /// How long reaped groups get between `SIGTERM` and `SIGKILL`.
    const REAP_GRACE: Duration = Duration::from_millis(500);

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub(super) struct Entry {
        pub(super) pgid: u32,
        /// Start time of the group leader, so a recycled PID is never mistaken for it.
        pub(super) lstart: String,
    }

    #[derive(Debug, Serialize, Deserialize)]
    pub(super) struct Lease {
        pub(super) owner_pid: u32,
        /// OS boot timestamp (seconds since Unix epoch) when the lease was created, so leases left
        /// in `~/.config/zoe/leases` across a reboot are deleted without signalling new-boot PIDs.
        #[serde(default)]
        pub(super) boot_time: Option<i64>,
        pub(super) entries: Vec<Entry>,
    }

    fn system_boot_time() -> Option<i64> {
        #[cfg(target_os = "macos")]
        {
            let mut mib = [libc::CTL_KERN, libc::KERN_BOOTTIME];
            let mut tv: libc::timeval = unsafe { std::mem::zeroed() };
            let mut len = std::mem::size_of::<libc::timeval>();
            // SAFETY: querying fixed-size `timeval` via `KERN_BOOTTIME`.
            let rc = unsafe {
                libc::sysctl(
                    mib.as_mut_ptr(),
                    mib.len() as libc::c_uint,
                    (&mut tv as *mut libc::timeval).cast(),
                    &mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            (rc == 0 && tv.tv_sec > 0).then_some(tv.tv_sec)
        }
        #[cfg(target_os = "linux")]
        {
            let stat = std::fs::read_to_string("/proc/stat").ok()?;
            stat.lines()
                .find_map(|l| l.strip_prefix("btime ")?.trim().parse::<i64>().ok())
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            None
        }
    }

    /// The open, `flock`ed lease file (the lock lives exactly as long as `file`).
    pub(super) struct LeaseHandle {
        path: PathBuf,
        file: File,
        lease: Lease,
    }

    static LEASE: Mutex<Option<LeaseHandle>> = Mutex::new(None);

    fn lease_slot() -> MutexGuard<'static, Option<LeaseHandle>> {
        LEASE.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn lease_prefix() -> String {
        // SAFETY: geteuid has no preconditions and cannot fail.
        format!("zoe-lease-{}-", unsafe { libc::geteuid() })
    }

    pub(super) fn lease_path_in_dir(dir: &Path, owner_pid: u32) -> PathBuf {
        dir.join(format!("{}{owner_pid}.json", lease_prefix()))
    }

    /// `ps` start time of `pid`; locale and timezone are pinned so that two zoe processes with
    /// different environments read the same string.
    pub(super) fn process_lstart(pid: u32) -> Option<String> {
        let out = std::process::Command::new(ps_binary())
            .args(["-p", &pid.to_string(), "-o", "lstart="])
            .env("LC_ALL", "C")
            .env("TZ", "UTC")
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .ok()?;
        let lstart = String::from_utf8_lossy(&out.stdout).trim().to_string();
        (out.status.success() && !lstart.is_empty()).then_some(lstart)
    }

    fn try_lock(file: &File) -> io::Result<()> {
        // SAFETY: valid open descriptor; LOCK_NB never blocks.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// `path` still names the inode behind `file` (nobody unlinked or replaced it meanwhile).
    fn is_same_file(file: &File, path: &Path) -> bool {
        match (file.metadata(), std::fs::symlink_metadata(path)) {
            (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
            _ => false,
        }
    }

    impl LeaseHandle {
        pub(super) fn create_in_dir(dir: &Path, owner_pid: u32) -> Option<Self> {
            let path = lease_path_in_dir(dir, owner_pid);
            // A concurrent reaper may lock (and unlink) the file between our open and flock.
            for attempt in 0..5 {
                if attempt > 0 {
                    std::thread::sleep(Duration::from_millis(10));
                }
                let file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .mode(0o600)
                    .custom_flags(libc::O_NOFOLLOW)
                    .open(&path)
                    .ok()?;
                if try_lock(&file).is_err()
                    || !is_own_regular_file(&path)
                    || !is_same_file(&file, &path)
                {
                    continue;
                }
                let handle = Self {
                    path,
                    file,
                    lease: Lease {
                        owner_pid,
                        boot_time: system_boot_time(),
                        entries: Vec::new(),
                    },
                };
                handle.save();
                return Some(handle);
            }
            None
        }

        pub(super) fn register(&mut self, pgid: u32) {
            let Some(lstart) = process_lstart(pgid) else { return };
            // Also forget groups that are gone by now (finished background jobs): the fewer stale
            // entries, the fewer recycled IDs to tell apart later.
            self.lease.entries.retain(|e| {
                e.pgid != pgid
                    && !signal_pgid(e.pgid, 0)
                        .is_err_and(|err| err.raw_os_error() == Some(libc::ESRCH))
            });
            self.lease.entries.push(Entry { pgid, lstart });
            self.save();
        }

        pub(super) fn unregister(&mut self, pgid: u32) {
            self.lease.entries.retain(|e| e.pgid != pgid);
            self.save();
        }

        /// Overwrite first and truncate second, so dying in between leaves a complete document
        /// (plus ignored trailing bytes) rather than an empty file.
        fn save(&self) {
            if let Ok(json) = serde_json::to_vec(&self.lease)
                && self.file.write_all_at(&json, 0).is_ok()
            {
                let _ = self.file.set_len(json.len() as u64);
            }
        }

        pub(super) fn release(self) {
            if is_same_file(&self.file, &self.path) {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }

    /// Create and lock this process's lease file. Until this succeeds, registering is a no-op.
    pub fn init_lease() {
        let mut slot = lease_slot();
        if slot.is_none()
            && let Some(dir) = ensure_lease_dir()
        {
            *slot = LeaseHandle::create_in_dir(&dir, std::process::id());
        }
    }

    /// Record a process group to be reaped by a later zoe should this one die without cleanup.
    pub fn register_owned_pgid(pgid: u32) {
        if let Some(handle) = lease_slot().as_mut() {
            handle.register(pgid);
        }
    }

    pub fn unregister_owned_pgid(pgid: u32) {
        if let Some(handle) = lease_slot().as_mut() {
            handle.unregister(pgid);
        }
    }

    /// Terminate every group still leased by this process, such as background jobs that outlived
    /// the `Bash` command that started them (reparented, so no longer our descendants). Blocking.
    pub fn terminate_leased_groups() {
        let entries = match lease_slot().as_mut() {
            Some(handle) => std::mem::take(&mut handle.lease.entries),
            None => return,
        };
        // The file keeps listing them until `release_lease`, in case we die halfway.
        reap_groups(entries);
    }

    /// Remove the lease file and drop its lock.
    pub fn release_lease() {
        if let Some(handle) = lease_slot().take() {
            handle.release();
        }
    }

    /// Terminate process groups left behind by zoe processes that died without cleanup.
    pub fn reap_dead_leases() -> Vec<ReapedOrphan> {
        let Some(dir) = lease_dir() else {
            return Vec::new();
        };
        reap_dead_leases_in_dir(&dir, std::process::id())
    }

    pub(super) fn reap_dead_leases_in_dir(dir: &Path, me: u32) -> Vec<ReapedOrphan> {
        let Ok(dir_entries) = std::fs::read_dir(dir) else {
            return Vec::new();
        };
        let prefix = lease_prefix();
        let mut reaped = Vec::new();
        for path in dir_entries.flatten().map(|e| e.path()) {
            let owner = path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_prefix(&prefix)?.strip_suffix(".json")?.parse::<u32>().ok());
            if let Some(owner_pid) = owner
                && owner_pid != me
            {
                reap_lease(&path, owner_pid, &mut reaped);
            }
        }
        reaped
    }

    /// Is the group now known as `e.pgid` the one that was leased? `leader` is the current start
    /// time of PID `e.pgid`; `scan` (see [`scan_group`]) is consulted only if there is none.
    pub(super) fn still_leased_group(
        e: &Entry,
        leader: Option<&str>,
        scan: impl FnOnce() -> Option<(bool, bool)>,
    ) -> bool {
        match leader {
            // A different start time means the PID was recycled.
            Some(lstart) => lstart == e.lstart,
            // The leader is gone, but a PGID cannot be reused while any member is alive, so
            // survivors are the leased group's. A leader that is listed after all has an unknown
            // start time: leave it alone.
            None => scan().is_some_and(|(leader_listed, running)| !leader_listed && running),
        }
    }

    fn should_reap(e: &Entry) -> bool {
        still_leased_group(e, process_lstart(e.pgid).as_deref(), || scan_group(e.pgid))
    }

    /// `SIGTERM` the leased groups, then `SIGKILL` what is left after [`REAP_GRACE`]. Returns the
    /// groups that were signalled.
    fn reap_groups(entries: Vec<Entry>) -> Vec<u32> {
        // `signal_pgid` refuses unsafe groups.
        let mut pending: Vec<Entry> = entries
            .into_iter()
            .filter(|e| should_reap(e) && signal_pgid(e.pgid, libc::SIGTERM).is_ok())
            .collect();
        let signalled = pending.iter().map(|e| e.pgid).collect();

        let deadline = Instant::now() + REAP_GRACE;
        loop {
            pending.retain(|e| signal_pgid(e.pgid, 0).is_ok());
            if pending.is_empty() || Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        for e in pending.iter().filter(|e| should_reap(e)) {
            let _ = signal_pgid(e.pgid, libc::SIGKILL);
        }
        signalled
    }

    fn reap_lease(path: &Path, owner_pid: u32, reaped: &mut Vec<ReapedOrphan>) {
        if !is_own_regular_file(path) {
            return;
        }
        let Ok(file) = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)
        else {
            return;
        };
        // A held lock means the owner is alive (or another zoe is already reaping this lease).
        if try_lock(&file).is_err() || !is_same_file(&file, path) {
            return;
        }
        let mut raw = Vec::new();
        let _ = (&file).take(MAX_LEASE_BYTES).read_to_end(&mut raw);
        // First JSON value only: see `LeaseHandle::save` about trailing bytes.
        let current_boot = system_boot_time();
        let entries = serde_json::Deserializer::from_slice(&raw)
            .into_iter::<Lease>()
            .next()
            .and_then(Result::ok)
            .filter(|l| match (l.boot_time, current_boot) {
                (Some(a), Some(b)) => a == b,
                _ => true,
            })
            .map(|l| l.entries)
            .unwrap_or_default();
        let groups = reap_groups(entries);
        reaped.extend(groups.into_iter().map(|pgid| ReapedOrphan { owner_pid, pgid }));
        // Still locked, so this cannot unlink the lease of a new zoe that reused the PID.
        let _ = std::fs::remove_file(path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOT: u32 = 100;

    fn table() -> String {
        [
            "    1     0 S 10-00:00:00 /sbin/launchd",
            "  100     1 S    01:00:00 /usr/local/bin/zoe",
            // Unrelated process tree: never reported.
            "  555     1 S       05:00 cargo build --release",
            // ACP harness through Seatbelt, with a helper daemon and a tool command below it.
            "  110   100 S    59:00 agy acp --dangerously-skip-permissions --disable-telemetry",
            "  111   110 S    58:00 /Applications/Antigravity.app/language_server_macos --port 1",
            "  112   111 S    57:00 node helper.js",
            "  120   110 S       01:12 /bin/zsh -c cargo build --release",
            "  121   120 S       01:11 /Users/u/.cargo/bin/cargo build --release",
            "  122   121 S       00:30 rustc --crate-name zoe",
            // `zoe delegate` behind `sh -c`, with its claude worker.
            "  130   100 S    1-02:03:04 sandbox-exec -p (version 1) /bin/sh -c zoe delegate --model opus fix it",
            "  131   130 S    1-02:03:03 /bin/sh -c zoe delegate --model opus fix it",
            "  132   131 S    1-02:03:02 /usr/local/bin/zoe delegate --model opus fix it",
            "  133   132 S    1-02:03:00 claude -p --input-format stream-json --model opus",
            // Idle shells and the poller's own `ps`.
            "  140   100 S       00:40 -zsh",
            "  141   100 S       00:18 /bin/bash -c sleep 1",
            "  142   141 S       00:18 sleep 30",
            "  150   100 S       00:00 ps -A -ww -o pid=,ppid=,stat=,etime=,command=",
            "  160   100 S       00:05 bash",
            // Persistent Claude Code client is plumbing; its tool command is not.
            "  170   100 S       10:00 claude -p --input-format stream-json --output-format stream-json",
            "  171   170 S       00:03 /bin/zsh -c npm run dev",
            "  172   171 S       00:03 node /repo/node_modules/.bin/vite",
            "  180   100 S       00:09 zoe review -p sol",
            // Exited-but-unreaped children (macOS `(agy)`, Linux `[agy] <defunct>`): never listed.
            "  190   100 Z       00:00 (agy)",
            "  191   100 Z+      00:00 [agy] <defunct>",
            "garbage line",
        ]
        .join("\n")
    }

    #[test]
    fn parse_ps_table_folds_and_filters_descendants() {
        let procs = parse_ps_table(&table(), ROOT);
        let summary: Vec<(u32, &str, &str)> = procs
            .iter()
            .map(|p| (p.pid, p.elapsed.as_str(), p.label.as_str()))
            .collect();
        assert_eq!(
            summary,
            vec![
                (132, "1d02h", "zoe delegate (opus) → claude"),
                (121, "1m11s", "cargo build --release"),
                (142, "18s", "sleep 30"),
                (180, "9s", "zoe review (sol)"),
                (172, "3s", "node /repo/node_modules/.bin/vite"),
            ]
        );
        let d = &procs[0];
        assert_eq!(d.ppid, 131);
        assert_eq!(d.command, "/usr/local/bin/zoe delegate --model opus fix it");
        assert!(d.log_path.is_none());
        assert!(procs.iter().all(|p| p.pid != 555 && p.pid != 150 && p.pid != 112));
    }

    #[test]
    fn parse_ps_table_handles_empty_and_cycles() {
        assert!(parse_ps_table("", ROOT).is_empty());
        let cyclic = "  200   201 S 00:01 sleep 1\n  201   200 S 00:01 sleep 2\n  202   100 S 00:01 sh -c x";
        assert!(parse_ps_table(cyclic, ROOT).is_empty());
    }

    #[test]
    fn parse_ps_table_excludes_zombies() {
        let raw = [
            " 1230   100 S+   00:05 sleep 30",
            " 1231   100 Z    00:00 (agy)",
            " 1232   100 Z+   00:00 [agy] <defunct>",
            " 1233   100 Zs   00:00 (cargo)",
        ]
        .join("\n");
        let pids: Vec<u32> = parse_ps_table(&raw, ROOT).iter().map(|p| p.pid).collect();
        assert_eq!(pids, vec![1230]);
        // Zombies are not signallable descendants either.
        let d = descendant_pids(&raw, ROOT);
        assert!(d.contains(&1230) && !d.contains(&1231) && !d.contains(&1232));
        // A row without a stat column no longer parses (etime would be read as stat).
        assert!(parse_rows("  1234   100 00:05 sleep 30").is_empty());
    }

    #[test]
    fn inherited_children_env_is_scoped_to_this_pid() {
        assert_eq!(parse_inherited_children("42:7,8, 9", 42), vec![7, 8, 9]);
        assert_eq!(parse_inherited_children("42:7,x,0,42", 42), vec![7]);
        assert!(parse_inherited_children("43:7,8", 42).is_empty());
        assert!(parse_inherited_children("7,8", 42).is_empty());
        assert!(parse_inherited_children("", 42).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn reap_pids_reaps_only_exited_listed_children() {
        // (A `waitpid(-1)` test would steal statuses from other tests' children.)
        let mut done = std::process::Command::new("true").spawn().unwrap();
        let mut live = std::process::Command::new("sleep").arg("30").spawn().unwrap();
        let (done_pid, live_pid) = (done.id(), live.id());
        let mut pending = vec![done_pid, live_pid];
        for _ in 0..500 {
            reap_pids(&mut pending);
            if !pending.contains(&done_pid) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(pending, vec![live_pid], "exited child reaped, running child kept");
        assert!(done.try_wait().is_err(), "status was consumed by reap_pids");
        live.kill().unwrap();
        live.wait().unwrap();
        reap_pids(&mut pending);
        assert!(pending.is_empty(), "ECHILD drops PIDs that are no longer ours");
    }

    #[test]
    fn delegate_label_variants() {
        assert_eq!(summarize("zoe delegate -m opus/claude-opus-5-5 do it"), "zoe delegate (opus/claude-opus-5-5)");
        assert_eq!(summarize("zoe delegate --model=sonnet x"), "zoe delegate (sonnet)");
        assert_eq!(summarize("/x/zoe delegate fix"), "zoe delegate");
        assert_eq!(summarize("zoe review --profile=codex"), "zoe review (codex)");
        assert_eq!(summarize("/usr/bin/python3 -m pytest -q"), "python3 -m pytest -q");
        let long = format!("cargo test {}", "x".repeat(200));
        let label = truncate_chars(&summarize(&long), LABEL_MAX_CHARS);
        assert_eq!(label.chars().count(), LABEL_MAX_CHARS);
        assert!(label.ends_with('…'));
    }

    #[test]
    fn etime_normalization() {
        let fmt = |s: &str| format_elapsed(parse_etime(s).unwrap());
        assert_eq!(fmt("00:18"), "18s");
        assert_eq!(fmt("01:12"), "1m12s");
        assert_eq!(fmt("01:05:09"), "1h05m");
        assert_eq!(fmt("1-02:03:04"), "1d02h");
        assert_eq!(fmt("7"), "7s");
        assert!(parse_etime("a:b").is_none());
        assert!(parse_etime("1:2:3:4").is_none());
    }

    #[test]
    fn descendant_pids_walks_full_tree() {
        let d = descendant_pids(&table(), ROOT);
        for pid in [110, 111, 112, 121, 122, 133, 150, 172] {
            assert!(d.contains(&pid), "{pid}");
        }
        assert!(!d.contains(&555) && !d.contains(&ROOT) && !d.contains(&1));
    }

    #[test]
    fn proc_log_create_write_tail_and_cleanup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("zoe-proc-test.log");
        std::fs::write(&path, "stale\n").unwrap();
        {
            let log = ProcLog::create_at(path.clone());
            assert_eq!(log.path(), path.as_path());
            for i in 0..30 {
                log.write_line(&format!("line {i}\x1b[0m"));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(&path).unwrap().permissions().mode();
                assert_eq!(mode & 0o777, 0o600);
            }
            let tail = read_log_tail(&path, 3, 64 * 1024);
            assert_eq!(tail, vec!["line 27[0m", "line 28[0m", "line 29[0m"]);
            // A tiny byte window drops the partial first line.
            let tail = read_log_tail(&path, 10, 16);
            assert_eq!(tail, vec!["line 29[0m"]);
            assert!(!read_log_tail(&path, 5, 1 << 20).iter().any(|l| l.contains("stale")));
        }
        assert!(!path.exists(), "log removed on drop");
        assert!(read_log_tail(&path, 5, 1024).is_empty());
    }

    #[test]
    fn proc_log_path_is_per_user_and_pid() {
        let p = proc_log_path(4242);
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with("zoe-proc-") && name.ends_with("-4242.log"), "{name}");
    }

    #[test]
    fn log_path_falls_back_to_nearest_ancestor_below_root() {
        let dir = tempfile::tempdir().unwrap();
        let file = |pid: u32| dir.path().join(format!("{pid}.log"));
        let log_of = |pid: u32| Some(file(pid)).filter(|p| is_own_regular_file(p));
        let parents: HashMap<u32, u32> =
            parse_rows(&table()).iter().map(|r| (r.pid, r.ppid)).collect();
        let find = |pid| find_log_path(pid, ROOT, &parents, log_of);

        // The root's own log never leaks into its children.
        std::fs::write(file(ROOT), "").unwrap();
        assert_eq!(find(121), None);
        // 121 (`cargo`) is surfaced; its `zsh -c` wrapper 120 owns the log.
        std::fs::write(file(120), "").unwrap();
        assert_eq!(find(121), Some(file(120)));
        assert_eq!(find(142), None, "unrelated subtree");
        // Its own log wins.
        std::fs::write(file(121), "").unwrap();
        assert_eq!(find(121), Some(file(121)));
        // Cycles and unknown parents terminate.
        let cyclic = HashMap::from([(1, 2), (2, 1)]);
        assert_eq!(find_log_path(1, ROOT, &cyclic, |_| None), None);
        assert_eq!(find_log_path(9, ROOT, &cyclic, |_| None), None);
    }

    #[cfg(unix)]
    #[test]
    fn scan_surfaces_wrapper_log_on_child_command() {
        use std::os::unix::process::CommandExt;
        if run_ps().is_none() {
            return; // `ps` is unavailable inside some sandboxes.
        }
        let mut sh = std::process::Command::new("/bin/sh")
            .args(["-c", "sleep 30; true"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .process_group(0)
            .spawn()
            .unwrap();
        let log = ProcLog::create_for_pid(sh.id());
        let mut found = None;
        for _ in 0..100 {
            found = scan_descendants(std::process::id())
                .into_iter()
                .find(|p| p.ppid == sh.id());
            if found.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        // SAFETY: signals the process group created above, whose leader is not yet reaped.
        unsafe { libc::killpg(sh.id() as libc::pid_t, libc::SIGKILL) };
        sh.wait().unwrap();
        assert_eq!(found.expect("child listed").log_path.as_deref(), Some(log.path()));
    }

    #[test]
    fn proc_log_restarts_past_size_limit() {
        let dir = tempfile::tempdir().unwrap();
        let log = ProcLog::create_at(dir.path().join("x.log"));
        log.write_line("0123456789");
        log.restart_if_larger_than(100);
        log.write_line("more");
        log.restart_if_larger_than(10);
        log.write_line("new");
        assert_eq!(std::fs::read_to_string(log.path()).unwrap(), "new\n");
    }

    #[test]
    fn terminate_refuses_non_descendants() {
        assert!(terminate_process(std::process::id()).is_err());
        assert!(terminate_process(1).is_err());
    }

    /// Running and not a zombie.
    #[cfg(unix)]
    fn is_running(pid: u32) -> bool {
        run_ps().is_some_and(|raw| parse_rows(&raw).iter().any(|r| r.pid == pid))
    }

    #[cfg(unix)]
    fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
        for _ in 0..200 {
            if cond() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        panic!("timed out: {what}");
    }

    /// Group-leading `sh -c script`, SIGKILLed as a group on drop so failures leak nothing.
    #[cfg(unix)]
    struct TestGroup(std::process::Child);

    #[cfg(unix)]
    impl TestGroup {
        fn spawn(script: &str) -> Self {
            use std::os::unix::process::CommandExt;
            let child = std::process::Command::new("/bin/sh")
                .args(["-c", script])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .process_group(0)
                .spawn()
                .unwrap();
            Self(child)
        }

        fn pid(&self) -> u32 {
            self.0.id()
        }

        /// Wait for `n` descendants and return them.
        fn descendants(&self, n: usize) -> Vec<u32> {
            let mut found = Vec::new();
            wait_until("descendants", || {
                found = descendant_pids(&run_ps().unwrap(), self.pid()).into_iter().collect();
                found.len() == n
            });
            found
        }
    }

    #[cfg(unix)]
    impl Drop for TestGroup {
        fn drop(&mut self) {
            let _ = signal_pgid(self.pid(), libc::SIGKILL);
            let _ = self.0.wait();
        }
    }

    #[cfg(unix)]
    #[test]
    fn terminate_process_kills_shell_and_grandchild() {
        if run_ps().is_none() {
            return; // `ps` is unavailable inside some sandboxes.
        }
        let sh = TestGroup::spawn("sleep 60 & wait");
        let grandchild = sh.descendants(1)[0];
        terminate_process(sh.pid()).unwrap();
        wait_until("shell and grandchild exit", || {
            !is_running(sh.pid()) && !is_running(grandchild)
        });
    }

    #[cfg(unix)]
    #[test]
    fn terminate_descendants_escalates_to_sigkill() {
        if run_ps().is_none() {
            return;
        }
        // (`terminate_all_descendants` itself would kill other tests' children.)
        // The middle shell dies on SIGTERM, orphaning a grandchild that ignores it.
        let root = TestGroup::spawn(
            "sh -c '(trap \"\" TERM; exec sleep 60) & wait' & wait; exec sleep 60",
        );
        // The trap must be in place before the signal: wait for the final `exec`.
        wait_until("grandchild exec", || {
            let raw = run_ps().unwrap();
            let d = descendant_pids(&raw, root.pid());
            d.len() == 2
                && parse_rows(&raw).iter().any(|r| d.contains(&r.pid) && r.command == "sleep 60")
        });
        let pids = root.descendants(2);
        terminate_descendants_of(root.pid(), std::time::Duration::from_millis(300));
        wait_until("descendants exit", || pids.iter().all(|&p| !is_running(p)));
        assert!(is_running(root.pid()), "the root itself is not signalled");
    }

    #[cfg(unix)]
    #[test]
    fn signal_pgid_refuses_unsafe_groups() {
        // SAFETY: getpgrp has no preconditions.
        let own = unsafe { libc::getpgrp() } as u32;
        for pgid in [0, 1, own, u32::MAX, u32::MAX - 1, 1 << 31] {
            let err = signal_pgid(pgid, 0).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "{pgid}");
        }
    }

    /// PID that owns the leases written by the tests below.
    #[cfg(unix)]
    const LEASE_OWNER: u32 = 4_000_001;

    /// Leave behind the lease of a zoe that died while owning `entries`.
    #[cfg(unix)]
    fn write_dead_lease(dir: &Path, entries: &[(u32, &str)]) -> PathBuf {
        let path = lease::lease_path_in_dir(dir, LEASE_OWNER);
        let lease = lease::Lease {
            owner_pid: LEASE_OWNER,
            boot_time: None,
            entries: entries
                .iter()
                .map(|&(pgid, lstart)| lease::Entry { pgid, lstart: lstart.to_string() })
                .collect(),
        };
        std::fs::write(&path, serde_json::to_vec(&lease).unwrap()).unwrap();
        path
    }

    #[cfg(unix)]
    #[test]
    fn lease_lifecycle_records_entries_and_removes_file() {
        use std::os::unix::fs::PermissionsExt;
        if run_ps().is_none() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let group = TestGroup::spawn("sleep 60; true");
        let path = lease::lease_path_in_dir(dir.path(), LEASE_OWNER);
        // Entries of a dead predecessor with the same PID are not carried over.
        write_dead_lease(dir.path(), &[(7, "stale"), (8, "stale")]);
        let mut handle = lease::LeaseHandle::create_in_dir(dir.path(), LEASE_OWNER).unwrap();
        let read = || -> lease::Lease {
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap()
        };
        assert!(read().entries.is_empty());

        handle.register(group.pid());
        handle.register(group.pid());
        let lease = read();
        assert_eq!(lease.owner_pid, LEASE_OWNER);
        assert_eq!(lease.entries.len(), 1);
        assert_eq!(lease.entries[0].pgid, group.pid());
        assert_eq!(Some(&lease.entries[0].lstart), lease::process_lstart(group.pid()).as_ref());

        handle.unregister(group.pid());
        assert!(read().entries.is_empty());
        handle.release();
        assert!(!path.exists());

        // Fresh files are private, and symlinks are never followed.
        let handle = lease::LeaseHandle::create_in_dir(dir.path(), LEASE_OWNER).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        handle.release();
        let target = dir.path().join("target");
        std::fs::write(&target, "keep").unwrap();
        std::os::unix::fs::symlink(&target, &path).unwrap();
        assert!(lease::LeaseHandle::create_in_dir(dir.path(), LEASE_OWNER).is_none());
        assert!(lease::reap_dead_leases_in_dir(dir.path(), 1).is_empty());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "keep");
    }

    #[cfg(unix)]
    #[test]
    fn reaper_skips_locked_lease_and_own_lease() {
        if run_ps().is_none() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let group = TestGroup::spawn("sleep 60; true");
        let path = lease::lease_path_in_dir(dir.path(), LEASE_OWNER);
        let mut handle = lease::LeaseHandle::create_in_dir(dir.path(), LEASE_OWNER).unwrap();
        handle.register(group.pid());
        assert!(lease::reap_dead_leases_in_dir(dir.path(), 1).is_empty());
        assert!(path.exists() && is_running(group.pid()), "owner is alive");

        drop(handle); // Unlocks without removing the file, like a crash.
        assert!(lease::reap_dead_leases_in_dir(dir.path(), LEASE_OWNER).is_empty());
        assert!(path.exists() && is_running(group.pid()), "own lease is skipped");
    }

    #[cfg(unix)]
    #[test]
    fn reaper_kills_groups_of_dead_owner_and_removes_lease() {
        if run_ps().is_none() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let group = TestGroup::spawn("sleep 60 & wait");
        let grandchild = group.descendants(1)[0];
        let mut handle = lease::LeaseHandle::create_in_dir(dir.path(), LEASE_OWNER).unwrap();
        handle.register(group.pid());
        drop(handle);
        let reaped = lease::reap_dead_leases_in_dir(dir.path(), 1);
        assert_eq!(reaped, vec![ReapedOrphan { owner_pid: LEASE_OWNER, pgid: group.pid() }]);
        wait_until("group exits", || !is_running(group.pid()) && !is_running(grandchild));
        assert!(!lease::lease_path_in_dir(dir.path(), LEASE_OWNER).exists());
    }

    #[cfg(unix)]
    #[test]
    fn reaper_kills_survivors_of_dead_leader() {
        if run_ps().is_none() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        // The survivor ignores SIGTERM, so this also covers escalation without a leader.
        let mut leader = std::mem::ManuallyDrop::new(TestGroup::spawn(
            "(trap '' TERM; exec sleep 60) & sleep 1",
        ));
        let mut handle = lease::LeaseHandle::create_in_dir(dir.path(), LEASE_OWNER).unwrap();
        handle.register(leader.pid());
        drop(handle);
        // Reap the leader, as launchd/init would once its zoe is gone.
        leader.0.wait().unwrap();
        // From here the group is only valid while the survivor lives.
        assert!(pgid_has_members(leader.pid()));
        let reaped = lease::reap_dead_leases_in_dir(dir.path(), 1);
        let mut gone = false;
        for _ in 0..200 {
            gone = !pgid_has_members(leader.pid());
            if gone {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        if !gone {
            kill_pgid(leader.pid());
        }
        assert!(gone, "survivor was not reaped");
        assert_eq!(reaped, vec![ReapedOrphan { owner_pid: LEASE_OWNER, pgid: leader.pid() }]);
    }

    /// The decision itself, so that it is covered where sandboxes forbid (setuid) `ps`.
    #[cfg(unix)]
    #[test]
    fn leased_group_is_identified_by_leader_or_survivors() {
        let e = lease::Entry { pgid: 70, lstart: "then".to_string() };
        let decide = |leader: Option<&str>, table: Option<&str>| {
            lease::still_leased_group(&e, leader, || table.map(|t| parse_group_rows(t, e.pgid)))
        };
        let survivor = Some("    1     1 Ss\n   71    70 S+\n");
        assert!(decide(Some("then"), None), "leader alive");
        assert!(!decide(Some("now"), survivor), "recycled PID");
        assert!(decide(None, survivor), "dead leader, live member");
        assert!(!decide(None, Some("   71    70 Z\n   72     7 S\n")), "only a zombie member");
        assert!(!decide(None, Some("   70    70 S\n")), "leader with unknown start time");
        assert!(!decide(None, Some("")), "empty group");
        assert!(!decide(None, None), "no `ps`");
    }

    #[cfg(unix)]
    #[test]
    fn terminate_process_escalates_to_sigkill() {
        if run_ps().is_none() {
            return;
        }
        let root = TestGroup::spawn("trap '' TERM; sleep 60 & exec sleep 61");
        // Both `exec`s done, so the inherited SIG_IGN is in place.
        wait_until("execs", || {
            let raw = run_ps().unwrap();
            let rows = parse_rows(&raw);
            let d = descendant_pids(&raw, root.pid());
            rows.iter().any(|r| r.pid == root.pid() && r.command == "sleep 61")
                && rows.iter().any(|r| d.contains(&r.pid) && r.command == "sleep 60")
        });
        let child = root.descendants(1)[0];
        terminate_process(root.pid()).unwrap();
        wait_until("both exit", || !is_running(root.pid()) && !is_running(child));
    }

    #[cfg(unix)]
    #[test]
    fn reaper_spares_recycled_pid_but_removes_lease() {
        if run_ps().is_none() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut group = TestGroup::spawn("sleep 60; true");
        let path = write_dead_lease(dir.path(), &[(group.pid(), "Thu Jan  1 00:00:00 1970")]);
        assert!(lease::reap_dead_leases_in_dir(dir.path(), 1).is_empty());
        assert!(!path.exists());
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(group.0.try_wait().unwrap().is_none(), "unrelated process was killed");

        // Corrupt leases are simply removed.
        std::fs::write(&path, "{not json").unwrap();
        assert!(lease::reap_dead_leases_in_dir(dir.path(), 1).is_empty());
        assert!(!path.exists());
    }

    #[test]
    fn cputime_parsing() {
        // macOS (the decimal separator follows the locale).
        assert_eq!(parse_cputime_centis("0:01.23"), Some(123));
        assert_eq!(parse_cputime_centis("0:01,23"), Some(123));
        assert_eq!(parse_cputime_centis("12:34.56"), Some(75_456));
        assert_eq!(parse_cputime_centis("123:00.00"), Some(738_000));
        assert_eq!(parse_cputime_centis("1:02:03"), Some(372_300));
        assert_eq!(parse_cputime_centis("0:00.5"), Some(50));
        // Linux.
        assert_eq!(parse_cputime_centis("00:00:05"), Some(500));
        assert_eq!(parse_cputime_centis("2-03:04:05"), Some(18_384_500));
        for bad in [
            "", "-", "5", "a:b", "1:2:3:4", "0:60", "0:-1", "+1:00", "0:01.", "0:01.234", "0:01.x",
            ":", "1-", "x-00:00:01", "99999999999999999-00:00:00",
        ] {
            assert_eq!(parse_cputime_centis(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn idle_candidates_sum_subtree_cpu_and_skip_plumbing() {
        let raw = [
            "  100     1 S  9:00.00 01:00:00 /usr/local/bin/zoe",
            "  110   100 S  5:00.00    59:00 agy acp",
            "  120   110 S  0:00.10    01:12 /bin/zsh -c cargo build",
            "  121   120 S  0:01.00    01:11 cargo build",
            "  122   121 S  0:02.50    00:30 rustc a",
            "  123   122 R  1:00.25    00:20 ld b",
            "  124   121 Z  0:07.00    00:30 (rustc)",
            "  130   100 S  0:04.00    10:00 claude -p --input-format stream-json",
            "  140   100 S  0:00.00    00:40 -zsh",
            // Unreadable CPU time below 150: cannot be proven idle.
            "  150   100 S  0:00.00    00:40 sleep 60",
            "  151   150 S        -    00:40 sleep 61",
            "  555     1 S  0:00.00    05:00 unrelated",
        ]
        .join("\n");
        let found = idle_candidates(&raw, ROOT);
        assert_eq!(found.len(), 1);
        let c = &found[0];
        assert_eq!((c.pid, c.label.as_str(), c.etime_secs), (121, "cargo build", 71));
        assert_eq!(c.cputime_centis, 100 + 250 + 6_025);
        assert_eq!(c.pids[0], 121);
        assert_eq!(c.pids.iter().copied().collect::<HashSet<_>>(), HashSet::from([121, 122, 123]));
        assert_eq!(
            c.commands.iter().map(String::as_str).collect::<HashSet<_>>(),
            HashSet::from(["cargo build", "rustc a", "ld b"])
        );
    }

    #[test]
    fn lsof_output_interpretation() {
        let line = "node 1 u 20u IPv4 0x0 0t0 TCP 127.0.0.1:1->127.0.0.1:2 (ESTABLISHED)\n";
        assert_eq!(interpret_lsof(Some(0), line, ""), TcpActivity::Established);
        // Another listed PID had nothing to report.
        assert_eq!(interpret_lsof(Some(1), line, ""), TcpActivity::Established);
        assert_eq!(interpret_lsof(Some(1), "", ""), TcpActivity::None);
        assert_eq!(interpret_lsof(Some(1), "", "lsof: illegal option\n"), TcpActivity::Unknown);
        assert_eq!(interpret_lsof(None, "", ""), TcpActivity::Unknown);
        assert_eq!(interpret_lsof(Some(2), "", ""), TcpActivity::Unknown);
    }

    fn mins(n: u64) -> Duration {
        Duration::from_secs(n * 60)
    }

    fn reaper(idle_reap_mins: u64, keep: &[&str]) -> IdleReaper {
        IdleReaper::new(&crate::config::ProcsConfig {
            idle_reap_mins,
            keep_patterns: keep.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        })
    }

    fn candidate(pid: u32, command: &str, cputime_centis: u64) -> IdleCandidate {
        IdleCandidate {
            pid,
            label: command.to_string(),
            etime_secs: 1_000,
            cputime_centis,
            pids: vec![pid, pid + 1],
            commands: vec![command.to_string()],
        }
    }

    /// Evaluate with a fixed TCP state; returns the reaped entries and every killed PID.
    fn evaluate(
        r: &mut IdleReaper,
        now: Instant,
        candidates: &[IdleCandidate],
        tcp: TcpActivity,
    ) -> (Vec<ReapedIdle>, Vec<u32>) {
        let mut killed = Vec::new();
        let reaped = r.evaluate_candidates(now, candidates, |_| tcp, |pid| {
            killed.push(pid);
            Ok(())
        });
        (reaped, killed)
    }

    #[test]
    fn idle_reaper_disabled_by_default() {
        let mut r = reaper(0, &[]);
        assert!(!r.is_enabled());
        assert!(reaper(1, &[]).is_enabled());
        assert!(r.tick(std::process::id()).is_empty());
        assert!(r.last_poll.is_none());
        let t0 = Instant::now();
        for now in [t0, t0 + mins(600)] {
            let (reaped, killed) = evaluate(&mut r, now, &[candidate(7, "x", 5)], TcpActivity::None);
            assert!(reaped.is_empty() && killed.is_empty());
        }
        assert!(r.tracked.is_empty());
    }

    #[test]
    fn idle_reaper_throttles_polls() {
        let mut r = reaper(10, &[]);
        let t0 = Instant::now();
        assert!(r.poll_due(t0));
        assert!(!r.poll_due(t0 + Duration::from_secs(29)));
        assert!(r.poll_due(t0 + Duration::from_secs(30)));
        assert!(!r.poll_due(t0 + Duration::from_secs(59)));
    }

    #[test]
    fn idle_reaper_reaps_only_after_unchanged_cpu_for_idle_after() {
        let mut r = reaper(10, &[]);
        let t0 = Instant::now();
        let c = [candidate(7, "vite", 5)];
        let just_before = t0 + mins(10) - Duration::from_secs(1);
        for now in [t0, t0 + mins(5), just_before] {
            assert_eq!(evaluate(&mut r, now, &c, TcpActivity::None), (vec![], vec![]));
        }
        let mut asked = Vec::new();
        let reaped = r.evaluate_candidates(
            t0 + mins(10),
            &c,
            |pids| {
                asked.push(pids.to_vec());
                TcpActivity::None
            },
            |_| Ok(()),
        );
        assert_eq!(reaped, [ReapedIdle { pid: 7, label: "vite".into(), idle_secs: 600 }]);
        assert_eq!(asked, [vec![7, 8]], "the whole subtree is checked for connections");
        assert!(r.tracked.is_empty());
    }

    #[test]
    fn idle_reaper_resets_when_cpu_advances() {
        let mut r = reaper(10, &[]);
        let t0 = Instant::now();
        evaluate(&mut r, t0, &[candidate(7, "x", 5)], TcpActivity::None);
        let busy = [candidate(7, "x", 6)];
        assert!(evaluate(&mut r, t0 + mins(10), &busy, TcpActivity::None).1.is_empty());
        assert!(evaluate(&mut r, t0 + mins(19), &busy, TcpActivity::None).1.is_empty());
        assert_eq!(evaluate(&mut r, t0 + mins(20), &busy, TcpActivity::None).1, [7]);

        // A total that drops (a busy child exited) is activity too.
        let mut r = reaper(10, &[]);
        evaluate(&mut r, t0, &busy, TcpActivity::None);
        let less = [candidate(7, "x", 1)];
        assert!(evaluate(&mut r, t0 + mins(10), &less, TcpActivity::None).1.is_empty());
    }

    #[test]
    fn idle_reaper_spares_active_tcp_and_resets_timer() {
        let mut r = reaper(10, &[]);
        let t0 = Instant::now();
        let c = [candidate(7, "x", 5)];
        evaluate(&mut r, t0, &c, TcpActivity::None);
        assert!(evaluate(&mut r, t0 + mins(10), &c, TcpActivity::Established).1.is_empty());
        assert!(evaluate(&mut r, t0 + mins(19), &c, TcpActivity::None).1.is_empty());
        assert_eq!(evaluate(&mut r, t0 + mins(20), &c, TcpActivity::None).1, [7]);
    }

    #[test]
    fn idle_reaper_skips_cycle_when_tcp_is_unknown() {
        let mut r = reaper(10, &[]);
        let t0 = Instant::now();
        let c = [candidate(7, "x", 5)];
        evaluate(&mut r, t0, &c, TcpActivity::None);
        assert!(evaluate(&mut r, t0 + mins(10), &c, TcpActivity::Unknown).1.is_empty());
        // The timer was not reset: the next conclusive answer decides.
        assert_eq!(evaluate(&mut r, t0 + mins(11), &c, TcpActivity::None).1, [7]);
    }

    #[test]
    fn idle_reaper_respects_keep_patterns() {
        let mut r = reaper(10, &["", "  ", "ViTe"]);
        let t0 = Instant::now();
        let mut parent = candidate(30, "npm run dev", 5);
        parent.commands.push("node .bin/vite".into());
        let c = [candidate(10, "node /x/VITE --port 1", 5), candidate(20, "sleep 60", 5), parent];
        evaluate(&mut r, t0, &c, TcpActivity::None);
        assert_eq!(evaluate(&mut r, t0 + mins(10), &c, TcpActivity::None).1, [20]);
    }

    #[test]
    fn idle_reaper_prunes_exited_pids() {
        let mut r = reaper(10, &[]);
        let t0 = Instant::now();
        let (a, b) = (candidate(7, "a", 5), candidate(17, "b", 5));
        evaluate(&mut r, t0, &[a.clone(), b.clone()], TcpActivity::None);
        assert_eq!(r.tracked.len(), 2);
        evaluate(&mut r, t0 + mins(1), std::slice::from_ref(&b), TcpActivity::None);
        assert_eq!(r.tracked.keys().copied().collect::<Vec<_>>(), [17]);
        // Back under the same PID: starts from scratch.
        assert_eq!(evaluate(&mut r, t0 + mins(10), &[a, b], TcpActivity::None).1, [17]);
    }

    #[test]
    fn idle_reaper_restarts_for_recycled_pid() {
        let mut r = reaper(10, &[]);
        let t0 = Instant::now();
        let mut c = candidate(7, "x", 0);
        evaluate(&mut r, t0, std::slice::from_ref(&c), TcpActivity::None);
        c.etime_secs = 3;
        assert!(evaluate(&mut r, t0 + mins(10), &[c], TcpActivity::None).1.is_empty());
    }

    #[test]
    fn idle_reaper_does_not_report_failed_kills() {
        let mut r = reaper(10, &[]);
        let t0 = Instant::now();
        let c = [candidate(7, "x", 5)];
        evaluate(&mut r, t0, &c, TcpActivity::None);
        let fail = |_| Err(io::Error::from(io::ErrorKind::NotFound));
        let reaped = r.evaluate_candidates(t0 + mins(10), &c, |_| TcpActivity::None, fail);
        assert!(reaped.is_empty() && r.tracked.is_empty());
    }
}
