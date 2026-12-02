use std::path::{Path, PathBuf};
use tokio::process::Command;

/// Configuration for Law 2 (Process Isolation: default-allow + 4 physical red lines).
#[derive(Debug, Clone)]
pub struct SandboxConfig {
    /// Directories the agent may read if needed, or never modify/delete (e.g. snapshot store).
    pub protected_write_paths: Vec<PathBuf>,
    /// Local MITM proxy port. When `Some`, all non-localhost IP outbound traffic is blocked
    /// at the OS level so every external request must traverse the proxy.
    pub proxy_port: Option<u16>,
    /// Path to zoe's ephemeral public CA certificate PEM (injected via env vars only).
    pub ca_cert_path: Option<PathBuf>,
    /// Whether OS-level confinement is active.
    pub enabled: bool,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            protected_write_paths: Vec::new(),
            proxy_port: None,
            ca_cert_path: None,
            enabled: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxBackend {
    MacOsSeatbelt,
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
        ("NO_PROXY", "localhost,127.0.0.1,::1".to_string()),
        ("no_proxy", "localhost,127.0.0.1,::1".to_string()),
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

/// Build a `tokio::process::Command` wrapped in Law 2 confinement + proxy env vars.
pub fn build_shell_command(
    shell_cmd: &str,
    workdir: &Path,
    cfg: &SandboxConfig,
) -> (Command, SandboxBackend) {
    let (mut cmd, backend) = if !cfg.enabled {
        let mut c = Command::new("/bin/sh");
        c.arg("-c").arg(shell_cmd);
        (c, SandboxBackend::Disabled)
    } else if cfg!(target_os = "macos") {
        let profile = macos_seatbelt_profile(cfg);
        let mut c = Command::new("/usr/bin/sandbox-exec");
        c.arg("-p")
            .arg(profile)
            .arg("/bin/sh")
            .arg("-c")
            .arg(shell_cmd);
        (c, SandboxBackend::MacOsSeatbelt)
    } else {
        // M4 will add Linux unprivileged user/pid/net namespace + Landlock backend.
        let mut c = Command::new("/bin/sh");
        c.arg("-c").arg(shell_cmd);
        (c, SandboxBackend::UnsupportedOs)
    };

    cmd.current_dir(workdir);
    if let Some(port) = cfg.proxy_port {
        for (k, v) in proxy_env_vars(port, cfg.ca_cert_path.as_deref()) {
            cmd.env(k, v);
        }
    }
    (cmd, backend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_starts_with_allow_default_and_has_four_red_lines() {
        let cfg = SandboxConfig {
            protected_write_paths: vec![PathBuf::from("/tmp/zoe-store-test")],
            proxy_port: Some(18080),
            ca_cert_path: Some(PathBuf::from("/tmp/zoe-ca.pem")),
            enabled: true,
        };
        let profile = macos_seatbelt_profile(&cfg);
        assert!(profile.starts_with("(version 1)\n(allow default)"));
        assert!(profile.contains("(deny signal)\n(allow signal (target same-sandbox))"));
        assert!(profile.contains("(literal \"/usr/bin/sudo\")"));
        assert!(profile.contains("(literal \"/usr/bin/tmutil\")"));
        assert!(profile.contains("(deny file-write*"));
        assert!(profile.contains("(deny network-outbound (remote ip \"*:*\"))"));
        assert!(profile.contains("(allow network-outbound (remote ip \"localhost:*\"))"));
    }

    #[test]
    fn proxy_env_sets_ca_and_proxy_urls() {
        let vars = proxy_env_vars(9999, Some(Path::new("/tmp/ca.pem")));
        assert!(vars.iter().any(|(k, v)| *k == "HTTPS_PROXY" && v == "http://127.0.0.1:9999"));
        assert!(vars.iter().any(|(k, v)| *k == "SSL_CERT_FILE" && v == "/tmp/ca.pem"));
        assert!(vars.iter().any(|(k, v)| *k == "GIT_SSL_CAINFO" && v == "/tmp/ca.pem"));
    }
}
