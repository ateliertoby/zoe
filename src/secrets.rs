use anyhow::{Context, Result, bail};
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// LLM API key env vars scrubbed from sandboxed child `Bash` processes so an agent
/// never accidentally leaks host keys via `env` / `printenv`.
pub const SCRUBBED_ENV_VARS: &[&str] = &[
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENCODE_GO_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "ANTHROPIC_API_KEY",
    "ZOE_API_KEY",
    "BRAVE_API_KEY",
    "TAVILY_API_KEY",
    "JINA_API_KEY",
];

/// Base zoe config directory (`$ZOE_CONFIG_DIR`, `$XDG_CONFIG_HOME/zoe`, or `~/.config/zoe`).
pub fn config_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("ZOE_CONFIG_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("zoe"));
    }
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(|h| PathBuf::from(h).join(".config").join("zoe"))
}

/// Dedicated OS-sandbox-protected secrets directory (`~/.config/zoe/secrets`).
///
/// Law 2 blocks all sandboxed `Bash` commands from reading or writing this directory,
/// and built-in tools (`Read` / `Edit` / `View`) reject any path resolving inside it.
pub fn secrets_dir() -> Option<PathBuf> {
    config_dir().map(|d| d.join("secrets"))
}

/// Ensure the secrets directory exists with `0700` owner-only permissions.
pub fn ensure_secrets_dir() -> Result<PathBuf> {
    let dir = secrets_dir().context("cannot determine home/config directory for zoe secrets")?;
    ensure_secrets_dir_at(&dir)?;
    Ok(dir)
}

pub fn ensure_secrets_dir_at(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir).with_context(|| format!("create secrets dir {}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

/// Path to the Codex ChatGPT OAuth credential JSON inside the protected secrets vault.
pub fn codex_auth_path() -> Result<PathBuf> {
    Ok(ensure_secrets_dir()?.join("codex_auth.json"))
}

pub fn validate_secret_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        bail!(
            "invalid secret name `{name}` (use only ASCII letters, digits, `-`, `_`, `.`)"
        );
    }
    Ok(())
}

fn secret_file_path(dir: &Path, name: &str) -> Result<PathBuf> {
    validate_secret_name(name)?;
    Ok(dir.join(format!("{name}.key")))
}

/// Atomically write an owner-only (`0600`) secret file without following symlinks.
pub fn write_private_file(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        ensure_secrets_dir_at(parent)?;
    }

    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("secret");
    let tmp = path.with_file_name(format!(
        ".{fname}.{}.{}.tmp",
        std::process::id(),
        NEXT_TMP.fetch_add(1, Ordering::Relaxed)
    ));

    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
        opts.custom_flags(libc::O_NOFOLLOW);
    }

    let mut file = opts
        .open(&tmp)
        .with_context(|| format!("create private temp file {}", tmp.display()))?;
    let write_res = file
        .write_all(bytes)
        .and_then(|()| file.sync_all())
        .with_context(|| format!("write secret {}", tmp.display()))
        .and_then(|()| {
            fs::rename(&tmp, path).with_context(|| {
                format!("rename {} -> {}", tmp.display(), path.display())
            })
        });
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_res
}

pub fn set_secret(name: &str, value: &str) -> Result<PathBuf> {
    let dir = ensure_secrets_dir()?;
    set_secret_in(&dir, name, value)
}

pub fn set_secret_in(dir: &Path, name: &str, value: &str) -> Result<PathBuf> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        bail!("secret value cannot be empty");
    }
    let path = secret_file_path(dir, name)?;
    write_private_file(&path, format!("{trimmed}\n").as_bytes())?;
    Ok(path)
}

pub fn get_secret(name: &str) -> Option<String> {
    let dir = secrets_dir()?;
    get_secret_in(&dir, name)
}

pub fn get_secret_in(dir: &Path, name: &str) -> Option<String> {
    let path = secret_file_path(dir, name).ok()?;
    let raw = fs::read_to_string(path).ok()?;
    let trimmed = raw.trim().to_string();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

pub fn delete_secret(name: &str) -> Result<bool> {
    let Some(dir) = secrets_dir() else {
        return Ok(false);
    };
    let path = secret_file_path(&dir, name)?;
    if !path.exists() {
        return Ok(false);
    }
    fs::remove_file(&path).with_context(|| format!("remove {}", path.display()))?;
    Ok(true)
}

/// List stored credential names (never their values).
pub fn list_secrets() -> Result<Vec<String>> {
    let Some(dir) = secrets_dir() else {
        return Ok(Vec::new());
    };
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut names = Vec::new();
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let path = entry.path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.starts_with('.') {
            continue;
        }
        if let Some(stem) = fname.strip_suffix(".key") {
            names.push(stem.to_string());
        } else if fname == "codex_auth.json" {
            names.push("codex (OAuth session)".to_string());
        }
    }
    names.sort();
    Ok(names)
}

/// Canonicalize a path even if leaf components do not exist yet, by resolving
/// the longest existing ancestor and appending the normalized remaining suffix.
fn resolve_best_effort(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    let mut suffix: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = path.to_path_buf();
    loop {
        if let Ok(canon) = fs::canonicalize(&cur) {
            let mut out = canon;
            for part in suffix.into_iter().rev() {
                out.push(part);
            }
            return out;
        }
        match cur.file_name() {
            Some(name) => {
                suffix.push(name.to_os_string());
                if !cur.pop() {
                    break;
                }
            }
            None => break,
        }
    }
    normalize_lexically(path)
}

fn normalize_lexically(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Returns `true` if `path` is or resolves inside `secrets_dir()` (including via symlinks).
pub fn is_inside_secrets(path: &Path) -> bool {
    let Some(sdir) = secrets_dir() else {
        return false;
    };
    is_inside_dir(path, &sdir)
}

pub fn is_inside_dir(path: &Path, protected_dir: &Path) -> bool {
    let norm_path = resolve_best_effort(path);
    let norm_dir = resolve_best_effort(protected_dir);
    if norm_path.starts_with(&norm_dir) {
        return true;
    }
    let lex_path = normalize_lexically(path);
    let lex_dir = normalize_lexically(protected_dir);
    lex_path.starts_with(&lex_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn set_get_and_private_mode() {
        let tmp = TempDir::new().unwrap();
        let sdir = tmp.path().join("secrets");
        let p = set_secret_in(&sdir, "gemini", "test-secret-value\n").unwrap();
        assert_eq!(get_secret_in(&sdir, "gemini").as_deref(), Some("test-secret-value"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
            let dir_mode = fs::metadata(&sdir).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
        }
    }

    #[test]
    fn rejects_invalid_secret_names() {
        assert!(validate_secret_name("../escape").is_err());
        assert!(validate_secret_name("a/b").is_err());
        assert!(validate_secret_name("").is_err());
        assert!(validate_secret_name("opencode-go").is_ok());
    }

    #[test]
    fn detects_direct_and_symlink_access_to_secrets() {
        let tmp = TempDir::new().unwrap();
        let sdir = tmp.path().join("secrets");
        let secret_file = set_secret_in(&sdir, "gemini", "secret-val").unwrap();
        assert!(is_inside_dir(&secret_file, &sdir));
        assert!(is_inside_dir(&sdir.join("nonexistent.key"), &sdir));
        assert!(!is_inside_dir(&tmp.path().join("other.txt"), &sdir));

        #[cfg(unix)]
        {
            let link = tmp.path().join("innocent.txt");
            std::os::unix::fs::symlink(&secret_file, &link).unwrap();
            assert!(is_inside_dir(&link, &sdir));
        }
    }
}
