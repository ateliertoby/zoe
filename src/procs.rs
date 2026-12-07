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

/// Max display width of [`SubprocessInfo::label`].
const LABEL_MAX_CHARS: usize = 72;

/// One meaningful running descendant of the observed root process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubprocessInfo {
    pub pid: u32,
    pub ppid: u32,
    /// Compact elapsed time (`18s`, `1m12s`, `1h05m`, `1d02h`).
    pub elapsed: String,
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

/// Run `ps`, returning its output and its own PID (so callers can drop the `ps` row itself).
fn run_ps_with_pid() -> Option<(String, u32)> {
    // `-A` (= BSD `-ax`) and `-ww` (no width truncation) behave the same on macOS and procps.
    let child = std::process::Command::new("ps")
        .args(["-A", "-ww", "-o", PS_FORMAT])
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
            let etime_secs = parse_etime(next_field())?;
            let command = rest.trim_end().to_string();
            // Zombies (`Z`, `Z+`; macOS `(agy)`, Linux `[agy] <defunct>`) have already exited:
            // they are not running work and cannot be signalled meaningfully.
            (!command.is_empty() && !stat.is_empty() && !stat.starts_with('Z')).then_some(PsRow {
                pid,
                ppid,
                etime_secs,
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
    let kids = children_map(&rows);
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
                && let Some(child) = first_worker_child(&rows, &kids, row.pid)
            {
                label = format!("{label} → {child}");
            }
            SubprocessInfo {
                pid: row.pid,
                ppid: row.ppid,
                elapsed: format_elapsed(row.etime_secs),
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
    let kids = children_map(&rows);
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

/// Send `SIGTERM` to `pid`, but only if it is still a descendant of this process (guards against
/// a PID that exited and was recycled by an unrelated program).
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
        let pid = i32::try_from(pid)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "PID out of range"))?;
        // SAFETY: plain syscall on a PID verified above to be our own descendant.
        if unsafe { libc::kill(pid, libc::SIGTERM) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        Err(io::Error::new(io::ErrorKind::Unsupported, "terminate is only supported on unix"))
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
}
