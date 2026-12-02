# zoe

A minimal, trust-first coding agent harness backed by **three OS physics laws** instead of a bureaucracy of allowlists and permission prompts.

## Philosophy

1. **Minimal tools**: `Bash` is the primary tool. Only add a dedicated tool when Bash cannot do it (`View` for images/media) or is significantly better (`Read` / `Edit`).
2. **Trust the agent, catch the physics**: Don't block local work. Separate everything into:
   - **Reversible** (local disk) → instant OS-native Copy-on-Write snapshots & per-command text/byte diffs.
   - **Irreversible** (external network writes / privilege escalation / killing host processes / leaking credentials) → enforced at the OS & proxy boundary.

## The 3 Physics Laws

1. **Disk (`src/physics/snapshot.rs`)**: Per-command Copy-on-Write snapshots — macOS APFS `clonefile(2)`, Linux `FICLONE` reflinks (Btrfs/XFS) with ext4 fallback. Records exact unified text and binary byte-offset diffs between commands and rewinds instantaneously.
2. **Process (`src/physics/sandbox.rs`)**: `(allow default)` isolation with 5 physical red lines:
   - **macOS**: Seatbelt `(allow default)` blocking outside `signal`, `sudo`/`su`/`tmutil`, snapshot store writes, direct non-localhost IP bypass, and **read/write access to `~/.config/zoe/secrets/`**
   - **Linux (Ubuntu/Debian)**: `bwrap` (`sudo apt install bubblewrap`) with `--dev-bind / /`, `--unshare-pid`, `--ro-bind <store>`, `--tmpfs ~/.config/zoe/secrets`, plus kernel `PR_SET_NO_NEW_PRIVS`
   - Built-in `Read`/`Edit`/`View` tools also refuse symlink-resolved access to `secrets/`, and child `Bash` processes scrub LLM API key env vars automatically.
3. **Network (`src/physics/proxy.rs`)**: Cross-platform local MITM HTTP/HTTPS proxy with an ephemeral in-memory CA (injected via env vars only, never touches the system Keychain):
   - `GET` / `HEAD` / `OPTIONS` and `git fetch` (`POST .../git-upload-pack`) pass transparently
   - `POST` / `PUT` / `PATCH` / `DELETE` and `git push` (`POST .../git-receive-pack`) pause for one-key operator approval (`[a]` allow once / `[s]` allow host this session / `[d]` deny)

## Quick Start

### 1. Build & Verify Physics Laws
```bash
cargo build --release
./target/release/zoe verify
```

### 2. Store Credentials Privately (Hidden from Agent Sandbox)
```bash
./target/release/zoe auth set gemini       # Hidden prompt -> ~/.config/zoe/secrets/gemini.key (0600)
./target/release/zoe auth set opencode-go  # Hidden prompt -> ~/.config/zoe/secrets/opencode-go.key (0600)
./target/release/zoe auth set openrouter   # Optional backup
./target/release/zoe login codex           # OpenAI device-code OAuth -> ~/.config/zoe/secrets/codex_auth.json
./target/release/zoe auth list             # Verify stored names (never prints values)
```

### 3. Configure Profiles (`~/.config/zoe/config.toml`)
```toml
default_model = "gemini"

[guard]
# Pre-approve sub-agent APIs (e.g. `claude -p` invoked via Bash); all disk edits stay snapshotted.
allow_hosts = ["api.anthropic.com"]

[models.gemini]
provider = "gemini"
model = "gemini-2.5-pro"
reasoning_effort = "high"

[models.opencode]
provider = "opencode-go"
model = "glm-5"
reasoning_effort = "medium"

[models.codex]
provider = "codex"
model = "gpt-5.3-codex"
reasoning_effort = "high"

[models.openrouter]
provider = "openrouter"
model = "anthropic/claude-sonnet-4"
```

### 4. Run
```bash
./target/release/zoe                       # Launch TUI with default_model
./target/release/zoe -m codex              # Launch TUI with Codex subscription
./target/release/zoe -m opencode           # Launch TUI with OpenCode Go
./target/release/zoe --resume latest       # Resume latest session
./target/release/zoe --plain               # Plain line REPL
./target/release/zoe ask "run tests"       # One-shot prompt
```

## TUI Controls

- **Reading-first scroll**: Streaming anchors at the start of the active turn and never yanks your viewport to the bottom. Use mouse wheel, `PgUp`/`PgDn`, or `End` to jump down.
- **Folded thinking & tool calls**: Click any `▸ Thinking` / `▸ Bash` header with the mouse, or press `Ctrl+O` (toggle latest), `Ctrl+T` (toggle all), or `Esc` to enter Browse mode (`↑/↓` + `Enter`/`Space`).
- **Interactive Rewind**: Press `Ctrl+R` or type `/rewind` to browse snapshots, toggle text/byte diff (`b`), and restore (`Enter`).
- **Inline Network Guard**: When a command sends an irreversible `POST`/`DELETE`/`git push`, press `a` (allow once), `s` (allow host this session), or `d` (deny).
