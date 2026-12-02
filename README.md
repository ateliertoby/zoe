# zoe

A minimal, trust-first coding agent harness backed by **three OS physics laws** instead of a bureaucracy of allowlists and permission prompts.

## Philosophy

1. **Minimal tools**: `Bash` is the primary tool. Only add a dedicated tool when Bash cannot do it (`View` for images/media) or is significantly better (`Read` / `Edit`).
2. **Trust the agent, catch the physics**: Don't block local work. Separate everything into:
   - **Reversible** (local disk) → instant OS-native Copy-on-Write snapshots & per-command text/byte diffs.
   - **Irreversible** (external network writes / privilege escalation / killing host processes) → enforced at the OS & proxy boundary.

## The 3 Physics Laws

1. **Disk (`src/physics/snapshot.rs`)**: Per-command Copy-on-Write snapshots — macOS APFS `clonefile(2)`, Linux `FICLONE` reflinks (Btrfs/XFS) with ext4 fallback. Records exact unified text and binary byte-offset diffs between commands and rewinds instantaneously.
2. **Process (`src/physics/sandbox.rs`)**: `(allow default)` isolation with physical red lines:
   - **macOS**: Seatbelt `(allow default)` blocking outside `signal`, `sudo`/`su`/`tmutil`, snapshot store writes, and direct non-localhost IP bypass
   - **Linux (Ubuntu/Debian)**: `bwrap` (`sudo apt install bubblewrap`) with `--dev-bind / /`, `--unshare-pid`, `--ro-bind <store>`, plus kernel `PR_SET_NO_NEW_PRIVS` (enforced even without `bwrap`)
3. **Network (`src/physics/proxy.rs`)**: Cross-platform local MITM HTTP/HTTPS proxy with an ephemeral in-memory CA (injected via env vars only, never touches the system Keychain):
   - `GET` / `HEAD` / `OPTIONS` and `git fetch` (`POST .../git-upload-pack`) pass transparently
   - `POST` / `PUT` / `PATCH` / `DELETE` and `git push` (`POST .../git-receive-pack`) pause for one-key operator approval (`[a]` allow once / `[s]` allow host this session / `[d]` deny)

## Quick Start

Zero-config with an env var (`ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, `OPENAI_API_KEY`, or `ZOE_BASE_URL`):

```bash
cargo build --release
./target/release/zoe                  # Launch reading-first TUI
./target/release/zoe --resume latest  # Resume latest session
./target/release/zoe chat --plain     # Plain line REPL
./target/release/zoe ask "run tests"  # One-shot prompt
./target/release/zoe verify           # Live self-test of all 3 physics laws
```

Or define named model profiles and sub-agent guard exceptions in `~/.config/zoe/config.toml` (supports `reasoning_effort`, custom `headers` for OpenCode Go, and `[guard] allow_hosts` so sub-agents like `claude -p` or `codex exec` invoked via `Bash` don't trigger repeated prompts while all their disk edits remain snapshotted):

```toml
default_model = "deepseek"

[guard]
allow_hosts = ["api.anthropic.com", "chatgpt.com"]

[models.deepseek]
provider = "openai"
base_url = "https://api.deepseek.com/v1"
model = "deepseek-reasoner"

[models.opencode]
provider = "openai"
base_url = "https://opencode.ai/zen/go/v1"
model = "glm-5"
reasoning_effort = "medium"

[models.claude]
provider = "anthropic"
model = "claude-sonnet-4-20250514"
thinking_budget = 8000
```

## TUI Controls

- **Reading-first scroll**: Streaming anchors at the start of the active turn and never yanks your viewport to the bottom. Use mouse wheel, `PgUp`/`PgDn`, or `End` to jump down.
- **Folded thinking & tool calls**: Click any `▸ Thinking` / `▸ Bash` header with the mouse, or press `Ctrl+O` (toggle latest), `Ctrl+T` (toggle all), or `Esc` to enter Browse mode (`↑/↓` + `Enter`/`Space`).
- **Interactive Rewind**: Press `Ctrl+R` or type `/rewind` to browse snapshots, toggle text/byte diff (`b`), and restore (`Enter`).
- **Inline Network Guard**: When a command sends an irreversible `POST`/`DELETE`/`git push`, press `a` (allow once), `s` (allow host this session), or `d` (deny).
