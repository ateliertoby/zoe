//! Clipboard copy helper.
//! Uses the platform clipboard tool when running locally, falling back to OSC 52
//! for SSH / remote sessions or when no clipboard binary is available.

use base64::Engine;
use std::io::Write;
use std::process::{Command, Stdio};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Copied {
    Local,
    Osc52,
}

// Last text copied on this thread; tests must not touch the real clipboard.
#[cfg(test)]
thread_local! {
    pub static TEST_CLIPBOARD: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

pub fn copy(text: &str, out: &mut impl Write) -> Copied {
    #[cfg(test)]
    TEST_CLIPBOARD.set(Some(text.to_string()));
    if cfg!(test) {
        return Copied::Local;
    }

    let is_remote =
        std::env::var_os("SSH_TTY").is_some() || std::env::var_os("SSH_CONNECTION").is_some();

    if !is_remote {
        #[cfg(target_os = "macos")]
        {
            if pipe_command("pbcopy", &[], text) {
                return Copied::Local;
            }
        }
        #[cfg(target_os = "linux")]
        {
            if pipe_command("wl-copy", &[], text)
                || pipe_command("xclip", &["-selection", "clipboard"], text)
                || pipe_command("xsel", &["--clipboard", "--input"], text)
            {
                return Copied::Local;
            }
        }
    }

    write_osc52(text, out);
    Copied::Osc52
}

pub fn write_osc52(text: &str, out: &mut impl Write) {
    let b64 = base64::engine::general_purpose::STANDARD.encode(text.as_bytes());
    let _ = write!(out, "\x1b]52;c;{b64}\x07");
    let _ = out.flush();
}

fn pipe_command(program: &str, args: &[&str], text: &str) -> bool {
    let Ok(mut child) = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    let written = child
        .stdin
        .take()
        .is_some_and(|mut stdin| stdin.write_all(text.as_bytes()).is_ok());
    child.wait().is_ok_and(|s| s.success()) && written
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn osc52_encodes_utf8_and_cjk() {
        let mut buf = Vec::new();
        write_osc52("幫", &mut buf);
        assert_eq!(buf, b"\x1b]52;c;5bmr\x07");
    }
}
