# zoe

A minimal, trust-first coding agent harness backed by **three OS physics laws** instead of a bureaucracy of allowlists and permission prompts.

## Philosophy

1. **Minimal tools**: `Bash` is the primary tool. Only add a dedicated tool when Bash cannot do it (`View` for images/media; `Web` for keyed search, so API keys stay out of the sandbox) or is significantly better (`Read` / `Edit`).
2. **Trust the agent, catch the physics**: Don't block local work. Separate everything into:
   - **Reversible** (local disk) → instant OS-native Copy-on-Write snapshots & per-command text/byte diffs.
   - **Irreversible** (external network writes / privilege escalation / killing host processes / leaking credentials) → enforced at the OS & proxy boundary.

## The 3 Physics Laws

1. **Disk (`src/physics/snapshot.rs`)**: Per-command Copy-on-Write snapshots — macOS APFS `clonefile(2)`, Linux `FICLONE` reflinks (Btrfs/XFS) with ext4 fallback. Records exact unified text and binary byte-offset diffs between commands and rewinds instantaneously.
2. **Process (`src/physics/sandbox.rs`)**: `(allow default)` isolation with 5 physical red lines:
   - **macOS**: Seatbelt `(allow default)` blocking outside `signal`, `sudo`/`su`/`tmutil`, snapshot store writes, direct non-localhost IP bypass, and **read/write access to `~/.config/zoe/secrets/`**
   - **Linux (Ubuntu/Debian)**: `bwrap` (`sudo apt install bubblewrap`) with `--dev-bind / /`, `--unshare-pid`, `--ro-bind <store>`, `--tmpfs ~/.config/zoe/secrets`, plus kernel `PR_SET_NO_NEW_PRIVS`
   - Built-in `Read`/`Edit`/`View` tools also refuse symlink-resolved access to `secrets/`, `~/.config/zoe/config.toml` is read-only to the agent (sandbox + `Edit`), and child `Bash` processes scrub LLM/search API key env vars automatically.
3. **Network (`src/physics/proxy.rs`)**: Cross-platform local MITM HTTP/HTTPS proxy with a per-PID ephemeral in-memory CA (injected via env vars only, never touches the system Keychain):
   - `GET` / `HEAD` / `OPTIONS` and `git fetch` (`POST .../git-upload-pack`) pass transparently
   - `POST` / `PUT` / `PATCH` / `DELETE` and `git push` (`POST .../git-receive-pack`) **fail fast** with `403` and an actionable `[zoe-guard]` message — no permission modals — unless the host is in `[guard].allow_hosts`
   - `allow_hosts` hot-reloads: run `/allow [--session] <host>` right in chat or edit `~/.config/zoe/config.toml` and the next request passes, no restart needed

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
./target/release/zoe auth set brave        # Optional: Web search (or tavily / gemini; fallback order brave -> tavily -> gemini)
./target/release/zoe auth set jina         # Optional: higher rate limits for Web page reads (works keyless)
./target/release/zoe login codex           # OpenAI device-code OAuth -> ~/.config/zoe/secrets/codex_auth.json
./target/release/zoe auth list             # Verify stored names (never prints values)
```

The read-only `Web` tool (search via Brave/Tavily/Gemini grounding, or read a URL as Markdown via Jina Reader) runs in the main process, so these keys never enter the Bash sandbox; env vars `BRAVE_API_KEY` / `TAVILY_API_KEY` / `GEMINI_API_KEY` / `JINA_API_KEY` also work. Page reads refuse localhost/private hosts. Optional tuning: `[web]` with `fetch_cap` (16000 chars), `timeout_secs` (20), `gemini_model` (`gemini-2.5-flash`).

### 3. Configure Profiles (`~/.config/zoe/config.toml`)
```toml
default_model = "gemini"
max_tool_rounds = 100          # API tool-loop cap per turn (0 = unlimited); warns before stopping

[guard]
# Hosts allowed to receive mutating requests (e.g. sub-agent APIs like `claude -p` invoked via
# Bash). Everything else gets a 403. Edits take effect without restarting zoe.
allow_hosts = ["api.anthropic.com"]

[context]
compact_at_tokens = 300000     # soft threshold: auto-clear with brief (or auto-compact if brief is off) after the turn (0 = off)
compact_buffer_tokens = 50000  # hard ceiling = at + buffer: compact immediately mid-turn as a safety fuse

[cache]
keepwarm_secs = 0              # opt-in idle keepwarm (e.g. 240 for Anthropic 5m TTL; 0 = off for Gemini implicit cache)

[brief]
enabled = true                 # rolling .zoe/brief.md + recent tail, picked up by /clear
# profile = "deepseek"         # brief updater; default: `deepseek` if configured, else the active profile
max_chars = 8000               # hard cap so the brief stays crisp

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

# Any ACP v1 stdio agent (the built-in `agy` preset needs no profile).
[models.myacp]
provider = "acp"
command = "agy"                # default; `args` default to the `agy` preset's
args = ["acp", "--dangerously-skip-permissions", "--disable-telemetry"]
model = "claude-opus-5-5"
reasoning_effort = "high"      # sent as the ACP `thought_level` config option
```

#### ACP agents (Google Antigravity `agy`)
The built-in `agy` preset runs `agy acp --dangerously-skip-permissions --disable-telemetry` (model `gemini-4-neon`, effort `medium`) as an [ACP v1](https://agentclientprotocol.com) backend; it uses its own login, so no API key is needed. The agent runs its own tools, but the whole process lives inside zoe's Law 2 sandbox and Law 3 proxy, and every turn is captured as a Law 1 snapshot (`/rewind` works). `/model`, `/effort`, `/clear` (handoff into a fresh ACP session), `.zoe/history.md`, and the rolling brief (via a separate LLM profile such as `deepseek`) work as usual. Allow its OAuth/API hosts once:
```toml
[guard]
allow_hosts = ["oauth2.googleapis.com", "daily-cloudcode-pa.googleapis.com"]
```

### 4. Run
```bash
./target/release/zoe                       # Launch TUI with default_model
./target/release/zoe -m codex              # Launch TUI with Codex subscription
./target/release/zoe -m opencode           # Launch TUI with OpenCode Go
./target/release/zoe -m agy                # Launch TUI with Google Antigravity over ACP
./target/release/zoe --resume latest       # Resume latest session
./target/release/zoe --plain               # Plain line REPL
./target/release/zoe ask "run tests"       # One-shot prompt
```

## TUI Controls

- **Reading-first scroll**: Streaming anchors at the start of the active turn and never yanks your viewport to the bottom. Use mouse wheel, `PgUp`/`PgDn`, or `End` in Browse mode to jump down.
- **Drag-to-copy & click-to-fold**: Drag across conversation text to highlight and copy automatically (`pbcopy` / `wl-copy` / `xclip`, with OSC 52 fallback over SSH). Click any `▸ Thinking` / `▸ Bash` header (or press `Ctrl+O` / `Ctrl+T` / `Esc` Browse mode) to toggle folded blocks.
- **Multi-line & CJK input**: Bracketed paste keeps multi-line pastes in the prompt box; `Shift+Enter`, `Option+Enter`, or `Ctrl+J` inserts a newline. Wide characters (CJK/emoji) wrap and track the cursor accurately.
- **Markdown & CJK-aware tables**: Assistant replies render headings, fenced code blocks, lists, inline styles, and `unicode-width`-aligned tables with per-cell wrapping that stays compatible with drag-to-copy.
- **Interactive Rewind**: Press `Ctrl+R` or type `/rewind` to browse snapshots, toggle text/byte diff (`b`), and restore (`Enter`).
- **Live multi-model controls**: Press `/model` for a grouped modal picker (`↑/↓` select, `←/→` effort) or run `/model <profile>[/<model>] [effort]` directly (e.g. `/model agy/claude-opus-5-5 high`). The header shows `<profile> · <model> (<effort>)` alongside live `ctx` and `cached%`; switching `API → ACP` carries the 3-layer handoff automatically, and `--resume` restores your last active model and effort. Run `/review` for an independent cross-model diff review.
- **Fail-fast Network Guard & `/allow`**: Unapproved `POST`/`DELETE`/`git push` requests are refused with `403` and never interrupt you with a modal; the agent sees the `[zoe-guard]` message and reports it. Approve hosts anytime from chat via `/allow <host>` (persists to read-only `config.toml`) or `/allow --session <host>` (in-memory only).
- **Harness auto-clear & mid-turn safety fuse**: Past `compact_at_tokens` the model is told to finish its current step cleanly; at the end of the turn, when `[brief]` is enabled, `zoe` waits for the background brief update and performs a zero-main-model-cost 3-layer auto-clear (falling back to compaction if the brief is disabled or unavailable). Hitting the hard ceiling (`+ compact_buffer_tokens`) mid-turn compacts immediately so long tool loops never overflow. Shown as a foldable divider (`Ctrl+O`); manual `/compact [focus]` and `/clear` remain available anytime.
- **Rolling project brief (`.zoe/brief.md`)**: After every turn a non-blocking background request rewrites one explicit, human-readable file with four sections (current goal & why, settled decisions & constraints, repo state, active thread & next step), using the latest turn plus sandboxed `git log -n 5` / `git status -s` while preserving unchanged sections verbatim for prompt-cache stability. Failures only show a transient status note. The brief is never added to the system prompt, so ongoing conversation stays prompt-cached.
- **Searchable history log (`.zoe/history.md`)**: A deterministic, zero-LLM-cost Markdown rendering of the full session timeline from Turn 1 (verbatim user/assistant text, one-line `- [tool] Bash: ...` summaries, `--- [boundary: clear|compact] ---` dividers; thinking and raw tool output omitted). Rewritten atomically (symlinks refused) on startup/`--resume` and after every turn, `/clear`, and `/compact`. Grep it with `rg` or open it with `Read`.
- **`/clear` with 3-layer seamless pickup**: `/clear` starts a fresh context whose first message carries (1) a static pointer to `.zoe/history.md`, (2) `.zoe/brief.md`, and (3) the last 3 user↔assistant exchanges verbatim across seamless boundaries (≤4000 chars, no tool output) — ordered most-stable to least-stable to maximize prefix cache reuse — shown as a foldable divider. If no brief exists yet, it is generated first from the current context with the active model (reusing its warm prompt cache). The system prompt stays static. `/clear --blank` gives a truly empty context and resets the tail boundary. `/brief` shows the current brief, generating it if missing.
- **Idle cache keepwarm (opt-in)**: Set `[cache] keepwarm_secs = 240` for fixed-TTL providers (such as Anthropic's 5-minute prompt cache) to re-send the exact context prefix while idle without mutating session history. Off (`0`) by default since providers like Gemini 4 use server-managed implicit RAM caching where keep-alive pings do not guarantee retention. There is no time cap; when enabled it stops only if a ping observes zero cached tokens or after 2 consecutive errors, and resumes after your next turn.

## Instructions (`AGENTS.md`)

`zoe` loads instructions from two explicit files only (no hidden memory injection or background hooks):
1. `~/.config/zoe/AGENTS.md` — personal cross-project preferences (local only).
2. `<repo>/AGENTS.md` — project-specific conventions (checked into git).

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
