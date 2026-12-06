pub mod proxy;
pub mod sandbox;
pub mod snapshot;

use anyhow::Result;
use proxy::MitmProxy;
use sandbox::{SandboxBackend, SandboxConfig, build_program_command, build_shell_command};
use snapshot::{Snapshot, SnapshotEngine};
use std::path::{Path, PathBuf};
use std::process::Stdio;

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
        })
    }

    pub fn workdir(&self) -> &Path {
        &self.workdir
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
        let (mut cmd, _) = build_shell_command(shell_cmd, &self.workdir, &sandbox_cfg);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // A timed-out or cancelled `Bash` future must not orphan its child.
            .kill_on_drop(true);
        let output = cmd.output().await?;
        Ok((output.status.code().unwrap_or(-1), output.stdout, output.stderr))
    }

    /// Execute one shell command under all 3 physics laws and record its post-command snapshot.
    pub async fn run_command(&mut self, shell_cmd: &str) -> Result<RunOutcome> {
        let sandbox_cfg = self.sandbox_config();
        let (mut cmd, backend) = build_shell_command(shell_cmd, &self.workdir, &sandbox_cfg);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // A timed-out or cancelled `Bash` future must not orphan its child.
            .kill_on_drop(true);

        let output = cmd.output().await?;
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
