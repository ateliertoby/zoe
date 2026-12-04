use std::path::{Path, PathBuf};
use tokio::process::Command;

/// Configuration for Law 2 (Process Isolation: default-allow + 5 physical red lines).
#[derive(Debug, Clone)]
pub struct SandboxConfig {
    /// Directories the agent may read if needed, or never modify/delete (e.g. snapshot store).
    pub protected_write_paths: Vec<PathBuf>,
    /// Directories the agent may NEVER read or write (e.g. `~/.config/zoe/secrets`).
    pub protected_secret_paths: Vec<PathBuf>,
    /// Local MITM proxy port. When `Some`, all non-localhost IP outbound traffic is blocked
    /// at the OS level so every external request must traverse the proxy.
    pub proxy_port: Option<u16>,
    /// Path to zoe's ephemeral public CA certificate PEM (injected via env vars only).
    pub ca_cert_path: Option<PathBuf>,
    /// Per-process shared secret for localhost `/__zoe/review` bridge calls.
    pub bridge_token: Option<String>,
    /// Whether OS-level confinement is active.
    pub enabled: bool,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            protected_write_paths: Vec::new(),
            protected_secret_paths: Vec::new(),
            proxy_port: None,
            ca_cert_path: None,
            bridge_token: None,
            enabled: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxBackend {
    MacOsSeatbelt,
    /// Linux `bwrap` (bubblewrap): `--dev-bind / /` + `--unshare-pid` + `--ro-bind <store>` + `PR_SET_NO_NEW_PRIVS`.
    LinuxBubblewrap,
    /// Linux fallback without `bwrap`: enforces kernel `PR_SET_NO_NEW_PRIVS` (blocks sudo/su/setuid).
    LinuxNoNewPrivs,
    Disabled,
    UnsupportedOs,
}

fn sbpl_quote(path: &Path) -> String {
    let s = path.to_string_lossy();
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Generate the minimal macOS Seatbelt `(allow default)` profile enforcing the 4 red lines:
/// 1. Cannot kill/signal processes outside this sandbox.
/// 2. Cannot escalate privileges (`sudo`, `su`, `login`) or destroy OS snapshots (`tmutil`).
/// 3. Cannot write/delete zoe's protected safety-net directories (snapshot store, etc.).
/// 4. Cannot send raw IP traffic outside localhost (must pass through zoe's MITM proxy).
pub fn macos_seatbelt_profile(cfg: &SandboxConfig) -> String {
    let mut p = String::from(
        "(version 1)\n\
         (allow default)\n\n\
         ;; Red Line 1: Never signal/kill processes outside this sandbox\n\
         (deny signal)\n\
         (allow signal (target same-sandbox))\n\n\
         ;; Red Line 2: Never escalate privileges or destroy OS snapshots\n\
         (deny process-exec\n\
           (literal \"/usr/bin/sudo\")\n\
           (literal \"/usr/bin/su\")\n\
           (literal \"/usr/bin/login\")\n\
           (literal \"/usr/bin/tmutil\")\n\
           (literal \"/sbin/mount\"))\n",
    );

    if !cfg.protected_write_paths.is_empty() {
        p.push_str("\n;; Red Line 3: Never tamper with zoe's snapshot store / safety net\n");
        p.push_str("(deny file-write*");
        for path in &cfg.protected_write_paths {
            let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
            p.push_str(&format!("\n  (subpath {})", sbpl_quote(&resolved)));
        }
        p.push_str(")\n");
    }

    if !cfg.protected_secret_paths.is_empty() {
        p.push_str("\n;; Red Line 5: Never read or write zoe's secrets vault\n");
        p.push_str("(deny file-read* file-write*");
        for path in &cfg.protected_secret_paths {
            let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
            p.push_str(&format!("\n  (subpath {})", sbpl_quote(&resolved)));
        }
        p.push_str(")\n");
    }

    if cfg.proxy_port.is_some() {
        p.push_str(
            "\n;; Red Line 4: Force all external network traffic through zoe's local MITM proxy\n\
             ;; (Unix sockets and localhost dev servers remain 100% unrestricted)\n\
             (deny network-outbound (remote ip \"*:*\"))\n\
             (allow network-outbound (remote ip \"localhost:*\"))\n",
        );
    }

    p
}

/// Environment variables injected into sandboxed children so standard tools
/// route HTTP/HTTPS through zoe's local MITM proxy and trust its ephemeral CA
/// without ever touching the OS Keychain.
pub fn proxy_env_vars(proxy_port: u16, ca_cert_path: Option<&Path>) -> Vec<(&'static str, String)> {
    let proxy_url = format!("http://127.0.0.1:{proxy_port}");
    let mut vars = vec![
        ("HTTP_PROXY", proxy_url.clone()),
        ("HTTPS_PROXY", proxy_url.clone()),
        ("ALL_PROXY", proxy_url.clone()),
        ("http_proxy", proxy_url.clone()),
        ("https_proxy", proxy_url.clone()),
        ("all_proxy", proxy_url),
        ("ZOE_PROXY_PORT", proxy_port.to_string()),
        ("NO_PROXY", "localhost,127.0.0.1,::1".to_string()),
        ("no_proxy", "localhost,127.0.0.1,::1".to_string()),
        // Node.js 22.21+/24+ built-in `fetch()` / `node:http(s)` ignore `HTTP(S)_PROXY` unless
        // opted in; without it they dial out directly and hit the Seatbelt `EPERM`.
        ("NODE_USE_ENV_PROXY", "1".to_string()),
    ];
    if let Some(ca) = ca_cert_path {
        let ca_str = ca.to_string_lossy().into_owned();
        for key in [
            "SSL_CERT_FILE",
            "CURL_CA_BUNDLE",
            "REQUESTS_CA_BUNDLE",
            "NODE_EXTRA_CA_CERTS",
            "GIT_SSL_CAINFO",
            "CARGO_HTTP_CAINFO",
            "DENO_CERT",
        ] {
            vars.push((key, ca_str.clone()));
        }
    }
    vars
}

/// Build the Linux `bwrap` (bubblewrap) argument list matching zoe's `(allow default)` + red lines:
/// - `--dev-bind / /`: allow default full access to workspace, tools, Unix sockets, localhost
/// - `--unshare-pid --proc /proc --die-with-parent`: Red Line 1 (cannot see/kill host processes)
/// - `bwrap` sets `PR_SET_NO_NEW_PRIVS` in kernel: Red Line 2 (blocks sudo/su/setuid forever)
/// - `--ro-bind <store> <store>`: Red Line 3 (snapshot store mounted read-only at kernel level)
pub fn linux_bwrap_args(cfg: &SandboxConfig, workdir: &Path, shell_cmd: &str) -> Vec<String> {
    linux_bwrap_argv(cfg, workdir, "/bin/sh", &["-c".to_string(), shell_cmd.to_string()])
}

/// [`linux_bwrap_args`] for an arbitrary `program` + `argv` (e.g. a long-lived ACP agent).
pub fn linux_bwrap_argv(
    cfg: &SandboxConfig,
    workdir: &Path,
    program: &str,
    argv: &[String],
) -> Vec<String> {
    let mut args = vec![
        "--dev-bind".to_string(),
        "/".to_string(),
        "/".to_string(),
        "--unshare-pid".to_string(),
        "--proc".to_string(),
        "/proc".to_string(),
        "--die-with-parent".to_string(),
    ];
    for path in &cfg.protected_write_paths {
        let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
        let p = resolved.to_string_lossy().into_owned();
        args.push("--ro-bind".to_string());
        args.push(p.clone());
        args.push(p);
    }
    for path in &cfg.protected_secret_paths {
        let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
        let p = resolved.to_string_lossy().into_owned();
        args.push("--tmpfs".to_string());
        args.push(p);
    }
    args.push("--chdir".to_string());
    args.push(workdir.to_string_lossy().into_owned());
    args.push("--".to_string());
    args.push(program.to_string());
    args.extend(argv.iter().cloned());
    args
}

#[cfg(target_os = "linux")]
fn find_bwrap() -> Option<PathBuf> {
    for candidate in ["/usr/bin/bwrap", "/bin/bwrap", "/usr/local/bin/bwrap"] {
        let p = Path::new(candidate);
        if p.exists() {
            return Some(p.to_path_buf());
        }
    }
    None
}

/// Build a `tokio::process::Command` running `/bin/sh -c <shell_cmd>` wrapped in Law 2
/// confinement + Law 3 proxy env vars.
pub fn build_shell_command(
    shell_cmd: &str,
    workdir: &Path,
    cfg: &SandboxConfig,
) -> (Command, SandboxBackend) {
    build_program_command("/bin/sh", &["-c".to_string(), shell_cmd.to_string()], workdir, cfg)
}

/// Build a `tokio::process::Command` running `program args...` (resolved via `PATH`) wrapped
/// in Law 2 confinement + Law 3 proxy env vars, with host API keys scrubbed.
pub fn build_program_command(
    program: &str,
    args: &[String],
    workdir: &Path,
    cfg: &SandboxConfig,
) -> (Command, SandboxBackend) {
    let (mut cmd, backend) = if !cfg.enabled {
        let mut c = Command::new(program);
        c.args(args);
        (c, SandboxBackend::Disabled)
    } else if cfg!(target_os = "macos") {
        let profile = macos_seatbelt_profile(cfg);
        let mut c = Command::new("/usr/bin/sandbox-exec");
        c.arg("-p").arg(profile).arg(program).args(args);
        (c, SandboxBackend::MacOsSeatbelt)
    } else {
        #[cfg(target_os = "linux")]
        {
            if let Some(bwrap) = find_bwrap() {
                let mut c = Command::new(bwrap);
                c.args(linux_bwrap_argv(cfg, workdir, program, args));
                (c, SandboxBackend::LinuxBubblewrap)
            } else {
                // Fallback without bwrap: irreversibly set PR_SET_NO_NEW_PRIVS in child kernel state
                // so sudo/su/setuid privilege escalation is still impossible.
                let mut c = Command::new(program);
                c.args(args);
                unsafe {
                    c.pre_exec(|| {
                        if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                            return Err(std::io::Error::last_os_error());
                        }
                        Ok(())
                    });
                }
                (c, SandboxBackend::LinuxNoNewPrivs)
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let mut c = Command::new(program);
            c.args(args);
            (c, SandboxBackend::UnsupportedOs)
        }
    };

    cmd.current_dir(workdir);
    // Children run headless (pipes / agent PTYs): stop Node CLIs (`update-notifier`, npm,
    // Vercel CLI) from blocking on interactive `(Y/n)` upgrade prompts. Not `CI=1`, which
    // changes build/test behavior.
    cmd.env("NO_UPDATE_NOTIFIER", "1");
    for var in crate::secrets::SCRUBBED_ENV_VARS {
        cmd.env_remove(var);
    }
    if let Some(port) = cfg.proxy_port {
        for (k, v) in proxy_env_vars(port, cfg.ca_cert_path.as_deref()) {
            cmd.env(k, v);
        }
    }
    if let Some(tok) = &cfg.bridge_token {
        cmd.env("ZOE_BRIDGE_TOKEN", tok);
    }
    (cmd, backend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_starts_with_allow_default_and_has_five_red_lines() {
        let cfg = SandboxConfig {
            protected_write_paths: vec![PathBuf::from("/tmp/zoe-store-test")],
            protected_secret_paths: vec![PathBuf::from("/tmp/zoe-secrets-test")],
            proxy_port: Some(18080),
            ca_cert_path: Some(PathBuf::from("/tmp/zoe-ca.pem")),
            bridge_token: None,
            enabled: true,
        };
        let profile = macos_seatbelt_profile(&cfg);
        assert!(profile.starts_with("(version 1)\n(allow default)"));
        assert!(profile.contains("(deny signal)\n(allow signal (target same-sandbox))"));
        assert!(profile.contains("(literal \"/usr/bin/sudo\")"));
        assert!(profile.contains("(literal \"/usr/bin/tmutil\")"));
        assert!(profile.contains("(deny file-write*"));
        assert!(profile.contains("(deny file-read* file-write*"));
        assert!(profile.contains("(deny network-outbound (remote ip \"*:*\"))"));
        assert!(profile.contains("(allow network-outbound (remote ip \"localhost:*\"))"));
    }

    #[test]
    fn linux_bwrap_enforces_default_allow_pid_ro_store_and_hidden_secrets() {
        let cfg = SandboxConfig {
            protected_write_paths: vec![PathBuf::from("/var/zoe-store")],
            protected_secret_paths: vec![PathBuf::from("/home/u/.config/zoe/secrets")],
            proxy_port: Some(18080),
            ca_cert_path: None,
            bridge_token: None,
            enabled: true,
        };
        let args = linux_bwrap_args(&cfg, Path::new("/work"), "echo hi");
        assert!(args.windows(3).any(|w| w == ["--dev-bind", "/", "/"]));
        assert!(args.contains(&"--unshare-pid".to_string()));
        assert!(args.contains(&"--die-with-parent".to_string()));
        assert!(args.windows(3).any(|w| w == ["--ro-bind", "/var/zoe-store", "/var/zoe-store"]));
        assert!(args.windows(2).any(|w| w == ["--tmpfs", "/home/u/.config/zoe/secrets"]));
    }

    #[test]
    fn program_command_wraps_argv_sets_proxy_env_and_scrubs_secrets() {
        let cfg = SandboxConfig {
            protected_write_paths: vec![PathBuf::from("/tmp/zoe-store-test")],
            protected_secret_paths: Vec::new(),
            proxy_port: Some(4321),
            ca_cert_path: Some(PathBuf::from("/tmp/zoe-ca.pem")),
            bridge_token: Some("tok123".into()),
            enabled: true,
        };
        let argv = vec!["acp".to_string(), "--disable-telemetry".to_string()];
        let (cmd, backend) = build_program_command("agy", &argv, Path::new("/tmp"), &cfg);
        let std_cmd = cmd.as_std();
        let args: Vec<String> =
            std_cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(args.ends_with(&["agy".into(), "acp".into(), "--disable-telemetry".into()]), "{args:?}");
        if backend == SandboxBackend::MacOsSeatbelt {
            assert_eq!(std_cmd.get_program(), "/usr/bin/sandbox-exec");
            assert_eq!(args[0], "-p");
            assert!(args[1].starts_with("(version 1)\n(allow default)"));
        }
        assert_eq!(std_cmd.get_current_dir(), Some(Path::new("/tmp")));

        let envs: Vec<(String, Option<String>)> = std_cmd
            .get_envs()
            .map(|(k, v)| {
                (k.to_string_lossy().into_owned(), v.map(|v| v.to_string_lossy().into_owned()))
            })
            .collect();
        let get = |k: &str| envs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        assert_eq!(get("HTTPS_PROXY"), Some(Some("http://127.0.0.1:4321".into())));
        assert_eq!(get("NODE_EXTRA_CA_CERTS"), Some(Some("/tmp/zoe-ca.pem".into())));
        assert_eq!(get("NODE_USE_ENV_PROXY"), Some(Some("1".into())));
        assert_eq!(get("NO_UPDATE_NOTIFIER"), Some(Some("1".into())));
        for secret in crate::secrets::SCRUBBED_ENV_VARS {
            assert_eq!(get(secret), Some(None), "{secret} must be removed");
        }

        let (cmd, backend) = build_program_command(
            "agy",
            &argv,
            Path::new("/tmp"),
            &SandboxConfig { enabled: false, ..cfg },
        );
        assert_eq!(backend, SandboxBackend::Disabled);
        assert_eq!(cmd.as_std().get_program(), "agy");
        let no_update = cmd.as_std().get_envs().any(|(k, v)| {
            k == "NO_UPDATE_NOTIFIER" && v.is_some_and(|v| v == "1")
        });
        assert!(no_update, "NO_UPDATE_NOTIFIER must be set even with the sandbox disabled");
    }

    #[test]
    fn proxy_env_sets_ca_and_proxy_urls() {
        let vars = proxy_env_vars(9999, Some(Path::new("/tmp/ca.pem")));
        assert!(vars.iter().any(|(k, v)| *k == "HTTPS_PROXY" && v == "http://127.0.0.1:9999"));
        assert!(vars.iter().any(|(k, v)| *k == "SSL_CERT_FILE" && v == "/tmp/ca.pem"));
        assert!(vars.iter().any(|(k, v)| *k == "GIT_SSL_CAINFO" && v == "/tmp/ca.pem"));
        assert!(vars.iter().any(|(k, v)| *k == "NODE_USE_ENV_PROXY" && v == "1"));
    }
}
