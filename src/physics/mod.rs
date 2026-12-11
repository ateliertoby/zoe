pub mod proxy;
pub mod sandbox;
pub mod snapshot;

use anyhow::Result;
use proxy::MitmProxy;
use sandbox::{SandboxBackend, SandboxConfig, build_program_command, build_shell_command};
use snapshot::{Snapshot, SnapshotEngine};
use std::path::{Path, PathBuf};
use std::process::{Output, Stdio};

/// Kills a command's whole process group unless disarmed, so grandchildren never outlive a
/// timed-out or cancelled `Bash` future. The group is leased meanwhile.
struct PgidGuard(Option<u32>);

impl PgidGuard {
    fn lease(pgid: Option<u32>) -> Self {
        let guard = Self(pgid);
        if let Some(pgid) = pgid {
            crate::procs::register_owned_pgid(pgid);
        }
        guard
    }

    /// The command completed: spare the group. Background jobs still running in it stay leased,
    /// so that zoe quitting or crashing cleans them up.
    fn disarm(&mut self) {
        if let Some(pgid) = self.0.take()
            && !crate::procs::pgid_has_members(pgid)
        {
            crate::procs::unregister_owned_pgid(pgid);
        }
    }
}

impl Drop for PgidGuard {
    fn drop(&mut self) {
        if let Some(pgid) = self.0 {
            crate::procs::kill_pgid(pgid);
            crate::procs::unregister_owned_pgid(pgid);
        }
    }
}

/// Run `cmd` to completion in its own process group, which dies with the returned future.
async fn output_in_group(mut cmd: tokio::process::Command) -> std::io::Result<Output> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }
    let child = cmd.spawn()?;
    let pgid = child.id();
    let wait = child.wait_with_output();
    tokio::pin!(wait);
    // Declared after `wait` to drop first: the group is signalled while the unreaped leader
    // still pins its ID.
    let mut guard = PgidGuard::lease(pgid);
    let output = wait.as_mut().await?;
    guard.disarm();
    Ok(output)
}

#[derive(Debug)]
pub struct RunOutcome {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub backend: SandboxBackend,
    pub step: usize,
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub deleted: Vec<String>,
    pub snapshot_ms: u128,
}

/// Unified runtime composing the three OS physics laws:
/// - Law 1 (Disk): Per-command APFS CoW snapshot + diff + rewind
/// - Law 2 (Process): `(allow default)` sandbox + 5 physical red lines
/// - Law 3 (Network): Local MITM HTTP/HTTPS guard (GET allow, mutating fail-fast 403 unless
///   the host is in `[guard].allow_hosts`)
pub struct PhysicsRuntime {
    workdir: PathBuf,
    snapshots: SnapshotEngine,
    proxy: MitmProxy,
    sandbox_enabled: bool,
    /// Operator-configured `[sandbox].protected_write_paths`, resolved to absolute paths.
    extra_protected_write_paths: Vec<PathBuf>,
}

impl PhysicsRuntime {
    /// Start with no pre-approved hosts and no config hot-reload (tests, one-off probes).
    pub async fn start(
        workdir: impl AsRef<Path>,
        store_dir: impl AsRef<Path>,
        sandbox_enabled: bool,
    ) -> Result<Self> {
        Self::start_with_guard(workdir, store_dir, sandbox_enabled, &[], &[], None).await
    }

    /// Start with `[guard].allow_hosts` and `[guard].allow_tcp`; `config_path` enables hot-reloading.
    pub async fn start_with_guard(
        workdir: impl AsRef<Path>,
        store_dir: impl AsRef<Path>,
        sandbox_enabled: bool,
        allow_hosts: &[String],
        allow_tcp: &[String],
        config_path: Option<PathBuf>,
    ) -> Result<Self> {
        let workdir = std::fs::canonicalize(workdir.as_ref())?;
        let snapshots = SnapshotEngine::open_or_init(&workdir, store_dir.as_ref())?;
        // Per-PID CA cert file so concurrent zoe processes in the same repo never overwrite
        // each other's ephemeral CA on disk (which would break TLS verification in children).
        let ca_path = snapshots
            .store_dir()
            .join(format!("ca-{}.pem", std::process::id()));
        let proxy = MitmProxy::start_with_tcp(ca_path, allow_hosts, allow_tcp, config_path).await?;

        Ok(Self {
            workdir,
            snapshots,
            proxy,
            sandbox_enabled,
            extra_protected_write_paths: Vec::new(),
        })
    }

    pub fn workdir(&self) -> &Path {
        &self.workdir
    }

    /// Replace the operator-configured write-protected paths (`[sandbox].protected_write_paths`).
    /// Leading `~/` is expanded and relative entries resolve against the workdir.
    pub fn set_extra_protected_write_paths(&mut self, paths: &[String]) {
        let mut resolved: Vec<PathBuf> = Vec::new();
        for raw in paths.iter().map(|p| p.trim()).filter(|p| !p.is_empty()) {
            // Re-collecting drops `.` segments and trailing slashes: Seatbelt matches literal
            // path strings, and paths that do not exist yet are never canonicalized.
            let path: PathBuf = self
                .workdir
                .join(crate::config::expand_tilde(raw))
                .components()
                .collect();
            if !resolved.contains(&path) {
                resolved.push(path);
            }
        }
        self.extra_protected_write_paths = resolved;
    }

    pub fn snapshots(&self) -> &SnapshotEngine {
        &self.snapshots
    }

    pub fn snapshots_mut(&mut self) -> &mut SnapshotEngine {
        &mut self.snapshots
    }

    pub fn proxy_port(&self) -> u16 {
        self.proxy.port()
    }

    pub fn ca_cert_path(&self) -> &Path {
        self.proxy.ca_cert_path()
    }

    /// Attach the interactive session that services `zoe workspace rename|switch` bridge calls.
    pub fn set_workspace_handler(
        &self,
        tx: tokio::sync::mpsc::Sender<proxy::WorkspaceBridgeCall>,
    ) {
        self.proxy.set_workspace_handler(tx);
    }

    /// Attach the interactive session that services `zoe wake` bridge calls.
    pub fn set_wake_handler(&self, tx: tokio::sync::mpsc::Sender<proxy::WakeBridgeCall>) {
        self.proxy.set_wake_handler(tx);
    }

    /// Allow `host` for the remainder of this process without modifying `config.toml`.
    pub fn allow_host_session(&self, host: &str) -> bool {
        self.proxy.allow_session(host)
    }

    /// Allow raw TCP `host:port` (bare host defaults to `:22`) for this process only.
    pub fn allow_tcp_session(&self, target: &str) -> Option<String> {
        self.proxy.allow_tcp_session(target)
    }

    /// Currently allowed hosts (persistent + session-only), sorted.
    pub fn allowed_hosts(&self) -> Vec<String> {
        self.proxy.allowed_hosts()
    }

    /// Currently allowed raw TCP endpoints (`host:port`, persistent + session-only), sorted.
    pub fn allowed_tcp(&self) -> Vec<String> {
        self.proxy.allowed_tcp()
    }

    fn sandbox_config(&self) -> SandboxConfig {
        let mut protected_write_paths = vec![self.snapshots.store_dir().to_path_buf()];
        // Protect `~/.config/zoe/config.toml` from sandbox writes so an agent cannot self-edit
        // `[guard].allow_hosts` to bypass Law 3.
        if let Some(cfg_path) = crate::config::default_config_path()
            && (cfg!(target_os = "macos") || cfg_path.exists())
        {
            protected_write_paths.push(cfg_path);
        }
        // Protect the `zoe verify` stamp so an agent cannot mark its own build as verified and
        // have `auto_reload = "verified"` run it unsandboxed.
        if let Some(stamp_path) = crate::config::verified_binary_stamp_path()
            && (cfg!(target_os = "macos") || stamp_path.exists())
        {
            protected_write_paths.push(stamp_path);
        }
        // Protect `~/.config/zoe/leases` from sandbox writes so an agent cannot forge a dead
        // orphan lease to make the next zoe launch signal host processes (Red Line 1).
        if let Some(ldir) = crate::procs::ensure_lease_dir() {
            protected_write_paths.push(ldir);
        }
        // Protect the workspace inbox: only host-side `zoe hook` may deliver events, so a
        // sandboxed agent can never forge, replay, or drop a queued hook by writing it directly.
        let inbox_dir = self.workdir.join(".zoe").join("inbox");
        if cfg!(target_os = "macos") || inbox_dir.exists() {
            protected_write_paths.push(inbox_dir);
        }
        // Protect `.zoe/hooks.toml` so an agent cannot rewrite its own trusted hook templates.
        let hooks_path = self.workdir.join(".zoe").join("hooks.toml");
        if cfg!(target_os = "macos") || hooks_path.exists() {
            protected_write_paths.push(hooks_path);
        }
        // Protect `~/.config/zoe/run` so wake sockets cannot be planted, replaced, or removed.
        if let Some(rdir) = crate::inbox::run_dir()
            && (cfg!(target_os = "macos") || rdir.exists())
        {
            protected_write_paths.push(rdir);
        }
        for p in &self.extra_protected_write_paths {
            if (cfg!(target_os = "macos") || p.exists()) && !protected_write_paths.contains(p) {
                protected_write_paths.push(p.clone());
            }
        }
        let mut protected_secret_paths = Vec::new();
        if let Some(sdir) = crate::secrets::secrets_dir() {
            let _ = crate::secrets::ensure_secrets_dir_at(&sdir);
            if cfg!(target_os = "macos") || sdir.exists() {
                protected_secret_paths.push(sdir);
            }
        }
        SandboxConfig {
            protected_write_paths,
            protected_secret_paths,
            proxy_port: Some(self.proxy.port()),
            ca_cert_path: Some(self.proxy.ca_cert_path().to_path_buf()),
            bridge_token: Some(self.proxy.bridge_token().to_string()),
            enabled: self.sandbox_enabled,
        }
    }

    /// Wrap a long-lived child (e.g. an ACP agent) in the same Law 2 sandbox, Law 3 proxy env,
    /// and API-key scrubbing as agent `Bash` commands, rooted at the workdir with all three
    /// stdio streams piped.
    pub fn build_sandboxed_command(&self, program: &str, args: &[String]) -> tokio::process::Command {
        let (mut cmd, _) = build_program_command(program, args, &self.workdir, &self.sandbox_config());
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd
    }

    /// Run an inspection command (e.g. `git diff`) under the same Law 2 confinement as agent
    /// commands, without recording a snapshot step. Returns `(exit_code, stdout, stderr)`.
    pub async fn run_readonly(&self, shell_cmd: &str) -> Result<(i32, Vec<u8>, Vec<u8>)> {
        let sandbox_cfg = self.sandbox_config();
        let (cmd, _) = build_shell_command(shell_cmd, &self.workdir, &sandbox_cfg);
        let output = output_in_group(cmd).await?;
        Ok((output.status.code().unwrap_or(-1), output.stdout, output.stderr))
    }

    /// Execute one shell command under all 3 physics laws and record its post-command snapshot.
    pub async fn run_command(&mut self, shell_cmd: &str) -> Result<RunOutcome> {
        let sandbox_cfg = self.sandbox_config();
        let (cmd, backend) = build_shell_command(shell_cmd, &self.workdir, &sandbox_cfg);
        let output = output_in_group(cmd).await?;
        let exit_code = output.status.code().unwrap_or(-1);
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();

        let snap: &Snapshot = self.snapshots.capture(shell_cmd)?;
        Ok(RunOutcome {
            exit_code,
            stdout,
            stderr,
            backend,
            step: snap.step,
            added: snap.diff.added.clone(),
            modified: snap.diff.modified.clone(),
            deleted: snap.diff.deleted.clone(),
            snapshot_ms: snap.duration_ms,
        })
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::time::Duration;

    fn exists(pid: i32) -> bool {
        // SAFETY: signal 0 only probes for existence.
        unsafe { libc::kill(pid, 0) == 0 }
    }

    /// PIDs written by a test command, one per line.
    fn read_pids(path: &Path) -> Vec<i32> {
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| l.trim().parse().ok())
            .collect()
    }

    async fn assert_all_exit(pids: &[i32]) {
        for _ in 0..200 {
            if !pids.iter().any(|&p| exists(p)) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        for &p in pids {
            // SAFETY: cleanup of processes this test started.
            unsafe { libc::kill(p, libc::SIGKILL) };
        }
        panic!("orphaned processes: {pids:?}");
    }

    /// The shell and a grandchild that ignores SIGTERM both record their PIDs, then hang.
    const HANG: &str = "(trap '' TERM; exec sleep 60) & echo $$ > pids; echo $! >> pids; wait";

    #[tokio::test]
    async fn timed_out_commands_leave_no_grandchildren() {
        let work = tempfile::tempdir().unwrap();
        let store = tempfile::tempdir().unwrap();
        // Unsandboxed so it also runs inside zoe's own (non-nestable) Seatbelt.
        let mut rt = PhysicsRuntime::start(work.path(), store.path(), false).await.unwrap();
        let pid_file = work.path().join("pids");
        let limit = Duration::from_millis(1000);

        assert!(tokio::time::timeout(limit, rt.run_command(HANG)).await.is_err());
        let pids = read_pids(&pid_file);
        assert_eq!(pids.len(), 2, "command started");
        assert_all_exit(&pids).await;

        std::fs::remove_file(&pid_file).unwrap();
        assert!(tokio::time::timeout(limit, rt.run_readonly(HANG)).await.is_err());
        let pids = read_pids(&pid_file);
        assert_eq!(pids.len(), 2, "command started");
        assert_all_exit(&pids).await;
    }

    #[tokio::test]
    async fn extra_protected_write_paths_reach_seatbelt_profile() {
        let work = tempfile::tempdir().unwrap();
        let store = tempfile::tempdir().unwrap();
        let mut rt = PhysicsRuntime::start(work.path(), store.path(), false).await.unwrap();
        let locked = rt.workdir().join("locked");
        std::fs::create_dir(&locked).unwrap();
        let missing = "zoe-test-missing/bin";
        let home_path = crate::config::expand_tilde(&format!("~/{missing}"));
        let store_dir = rt.snapshots().store_dir().to_path_buf();

        rt.set_extra_protected_write_paths(&[
            format!(" ~/{missing}/ "),
            "locked".into(),
            "./locked/".into(),
            locked.to_string_lossy().into_owned(),
            String::new(),
            "   ".into(),
            store_dir.to_string_lossy().into_owned(),
        ]);
        assert_eq!(
            rt.extra_protected_write_paths,
            [home_path.clone(), locked.clone(), store_dir.clone()]
        );

        let cfg = rt.sandbox_config();
        let count = |p: &Path| cfg.protected_write_paths.iter().filter(|q| *q == p).count();
        if let Some(stamp) = crate::config::verified_binary_stamp_path() {
            let want = cfg!(target_os = "macos") || stamp.exists();
            assert_eq!(count(&stamp), usize::from(want), "verified-binary stamp");
        }
        assert_eq!(count(&store_dir), 1, "built-in paths are not repeated");
        let profile = sandbox::macos_seatbelt_profile(&cfg);
        let has = |p: &Path| profile.contains(&format!("(subpath \"{}\")", p.display()));
        assert!(has(&locked), "{profile}");
        // Only Seatbelt can protect paths that do not exist yet.
        assert_eq!(has(&home_path), cfg!(target_os = "macos"), "{profile}");
    }

    #[tokio::test]
    async fn completed_command_keeps_detached_background_job() {
        let work = tempfile::tempdir().unwrap();
        let store = tempfile::tempdir().unwrap();
        let mut rt = PhysicsRuntime::start(work.path(), store.path(), false).await.unwrap();
        let out = rt
            .run_command("sleep 60 >/dev/null 2>&1 & echo $! > pids; echo hi; exit 3")
            .await
            .unwrap();
        assert_eq!((out.exit_code, out.stdout.as_str()), (3, "hi\n"));
        let pid = read_pids(&work.path().join("pids"))[0];
        assert!(exists(pid), "guard is disarmed on normal completion");
        // SAFETY: cleanup of the process started above.
        unsafe { libc::kill(pid, libc::SIGKILL) };
        assert_all_exit(&[pid]).await;
    }
}
