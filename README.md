# zoe

A minimal, trust-first coding agent harness backed by **three OS physics laws** instead of a bureaucracy of allowlists and permission prompts.

## Philosophy

1. **Minimal tools**: `Bash` is the primary tool. Only add a dedicated tool when Bash cannot do it (`View` for images/media; `Web` for keyed search, so API keys stay out of the sandbox) or is significantly better (`Read` / `Edit`).
2. **Trust the agent, catch the physics**: Don't block local work. Separate everything into:
   - **Reversible** (local disk) → instant OS-native Copy-on-Write snapshots & per-command text/byte diffs.
   - **Irreversible** (external network writes / privilege escalation / killing host processes / leaking credentials) → enforced at the OS & proxy boundary.

For the deeper rationale behind what `zoe` deliberately refuses to build (no allowlists, no subagent frameworks, no skill runtimes, no hidden magic), see [MARROW.md](MARROW.md).

## The 3 Physics Laws

1. **Disk (`src/physics/snapshot.rs`)**: Per-command Copy-on-Write snapshots — macOS APFS `clonefile(2)`, Linux `FICLONE` reflinks (Btrfs/XFS) with ext4 fallback. Records exact unified text and binary byte-offset diffs between commands and rewinds instantaneously.
2. **Process (`src/physics/sandbox.rs`)**: `(allow default)` isolation with 5 physical red lines:
   - **macOS**: Seatbelt `(allow default)` blocking outside `signal`, `sudo`/`su`/`tmutil`, snapshot store writes, direct non-localhost IP bypass, and **read/write access to `~/.config/zoe/secrets/`**
   - **Linux (Ubuntu/Debian)**: `bwrap` (`sudo apt install bubblewrap`) with `--dev-bind / /`, `--unshare-pid`, `--ro-bind <store>`, `--tmpfs ~/.config/zoe/secrets`, plus kernel `PR_SET_NO_NEW_PRIVS`
   - Built-in `Read`/`Edit`/`View` tools also refuse symlink-resolved access to `secrets/`, `~/.config/zoe/config.toml`, `~/.config/zoe/leases/`, and `~/.config/zoe/verified-binary.stamp` are protected from agent writes (sandbox + `Edit`), optional `[sandbox].protected_write_paths` can lock extra host paths, and child `Bash` processes scrub LLM/search API key env vars automatically.
3. **Network (`src/physics/proxy.rs`)**: Cross-platform local MITM HTTP/HTTPS proxy with a per-PID ephemeral in-memory CA (injected via env vars only, never touches the system Keychain):
   - `GET` / `HEAD` / `OPTIONS` and `git fetch` (`POST .../git-upload-pack`) pass transparently
   - `POST` / `PUT` / `PATCH` / `DELETE` and `git push` (`POST .../git-receive-pack`) **fail fast** with `403` and an actionable `[zoe-guard]` message — no permission modals — unless the host is in `[guard].allow_hosts`
   - Raw TCP / SSH `CONNECT` tunnels (e.g. `ssh`, `scp`, `git` over SSH via `ZOE_PROXY_PORT`) fail fast with `403` by default unless the `host:port` is in `[guard].allow_tcp`
   - Both `allow_hosts` and `allow_tcp` hot-reload: run `/allow [--session] <host>` or `/allow --ssh [--session] <host[:port]>` right in chat (or edit `~/.config/zoe/config.toml`) and the next request passes, no restart needed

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

#### Author's Setup: 4-Subscription Multi-Model Workflow
`zoe` is built to combine the strongest model from each subscription plan under one harness and one set of OS physics laws — picking the right model and effort for each role instead of forcing one model to do everything:

| Role | Profile | Subscription / Provider | Model & Effort | Used For |
| :--- | :--- | :--- | :--- | :--- |
| **Lead / Daily Driver** | `agy` | Google Antigravity (`acp`) | `gemini-4-neon` (`medium`) | Planning, spec & scope, 1–2 file edits, adversarial diff review, orchestration |
| **Heavy Builder** | `opus` | Claude Code (`claude-code`) | `opus` (`medium`) | Multi-file features & refactors via `zoe delegate` (or interactive `/model opus`) |
| **High-Risk Auditor** | `sol` | OpenAI Codex (`codex`) | `gpt-6.2-sol` (`high`) | Read-only security, sandbox & architecture reviews via `zoe review` / `/review` |
| **Fast Utility / Brief** | `deepseek` | OpenCode Go (`opencode-go`) | `deepseek-v4.1-flash` (`high`) | Background `.zoe/brief.md` updates after each turn and lightweight API runs |

```toml
default_model = "agy"
max_tool_rounds = 100          # API tool-loop cap per turn (0 = unlimited); warns before stopping
auto_reload = "off"            # rebuilt binary: "off" | "on_prompt" | "verified" (after `zoe verify`)

[guard]
# Outbound HTTPS hosts allowed to receive mutating requests from inside the sandbox.
# Only sandboxed CLI agents (agy ACP + claude-code) need entries here; Codex (`sol`) and
# OpenCode Go (`deepseek`) run in the main zoe process (and `zoe review` uses the local
# authenticated bridge), so chatgpt.com and OpenCode Go never need to be whitelisted.
allow_hosts = [
  "oauth2.googleapis.com",             # Antigravity (agy) OAuth
  "daily-cloudcode-pa.googleapis.com", # Antigravity (agy) API
  "api.anthropic.com",                 # Claude Code API
  "platform.claude.com",               # Claude Code OAuth token refresh
]

# Raw TCP / SSH endpoints allowed through the proxy (bare hosts default to :22).
# Keep public/irreversible targets (e.g. github.com:22) out of this list — approve them
# per-session only when needed via `/allow --ssh --session github.com:22`.
allow_tcp = [
  # "100.x.y.z:2222",                  # Private Gitea / Git server over Tailscale
  # "my-dev-box.local:22",             # Trusted LAN / Tailscale machine
]

[context]
compact_at_tokens = 300000     # soft threshold: auto-clear with brief after the turn (0 = off)
compact_buffer_tokens = 50000  # hard ceiling = at + buffer: compact immediately mid-turn

[cache]
keepwarm_secs = 0              # opt-in idle keepwarm (e.g. 240 for fixed-TTL caches; 0 = off)

[brief]
enabled = true                 # rolling .zoe/brief.md + recent tail, picked up by /clear
profile = "deepseek"           # fast background brief updater (defaults to `deepseek` if present)
max_chars = 8000               # hard cap so the brief stays crisp

[procs]
reap_orphans_on_start = true   # reap process groups left by crashed/SIGKILLed zoe sessions
idle_reap_mins = 0             # opt-in 24/7 idle subtree reaper (0 = off; requires 0 CPU + no TCP)
keep_patterns = []             # case-insensitive command substrings never auto-reaped

# [sandbox]
# protected_write_paths = ["~/Library/LaunchAgents", "~/.local/bin"]  # extra Law 2 read-only paths

# --- 4 Subscription Plans ---

# 1. Google Antigravity (ACP v1) — Lead / daily driver
[models.agy]
provider = "acp"
model = "gemini-4-neon"
reasoning_effort = "medium"

# 2. Claude Code (stream-json) — Heavy multi-file implementation (`zoe delegate` / `/model opus`)
[models.opus]
provider = "claude-code"
model = "opus"
reasoning_effort = "medium"

# 3. OpenAI Codex (OAuth) — High-blast-radius security & architecture review (`zoe review` / `/review`)
[models.sol]
provider = "codex"
model = "gpt-6.2-sol"
reasoning_effort = "high"

# 4. OpenCode Go — Background rolling brief & lightweight API runs
[models.deepseek]
provider = "opencode-go"
model = "deepseek-v4.1-flash"
reasoning_effort = "high"
```

#### Optional: Route SSH Through the Network Guard (`~/.ssh/config`)
Add these two lines at the top of `~/.ssh/config`. Outside `zoe` they are a no-op; inside `zoe`, `ssh`, `scp`, `rsync`, and `git` over SSH automatically route through `127.0.0.1:$ZOE_PROXY_PORT` so trusted `[guard].allow_tcp` hosts work seamlessly while unapproved hosts (like `github.com:22`) fail fast with `403`:

```sshconfig
Match exec "test -n \"$ZOE_PROXY_PORT\""
    ProxyCommand sh -c 'nc -X connect -x 127.0.0.1:$ZOE_PROXY_PORT "$1" "$2"' _ %h %p
```

#### Sandboxed CLI Backends (`acp` & `claude-code`)
Both `provider = "acp"` (defaulting to `agy acp --dangerously-skip-permissions --disable-telemetry`) and `provider = "claude-code"` (driving `claude` over its `stream-json` NDJSON protocol) use their own CLI logins — no API keys needed. Each agent runs its own tools, while the entire subprocess stays inside `zoe`'s Law 2 sandbox and Law 3 proxy, with Law 1 CoW snapshots on every turn (`/rewind`, `/clear` 3-layer handoff, `.zoe/history.md`, `.zoe/brief.md`, and `/quota` all work uniformly).

### 4. Run
```bash
./target/release/zoe                       # Launch TUI with default_model (`agy`; auto-scratch outside a repo)
./target/release/zoe -m opus               # Launch TUI with Claude Code (`claude-code`)
./target/release/zoe -m sol                # Launch TUI with Codex (`gpt-6.2-sol`)
./target/release/zoe -m deepseek           # Launch TUI with OpenCode Go (`deepseek-v4.1-flash`)
./target/release/zoe --resume latest       # Resume latest session (restores active model & effort)
./target/release/zoe --plain               # Plain line REPL
./target/release/zoe ask "run tests"       # One-shot prompt
./target/release/zoe delegate "<spec>"     # Delegate multi-file implementation to `[models.opus]`
./target/release/zoe review                # Independent read-only diff review via `[models.sol]`
./target/release/zoe hook --help           # Structured host-only hook integration & headless `--run`
./target/release/zoe wake --in 3m "<msg>"  # Schedule a session-scoped self-monitoring wake-up
./target/release/zoe workspace rename <p>  # Rename workspace & migrate session/snapshot state
./target/release/zoe workspace switch <p>  # Switch active session into another directory
```

## TUI Controls

- **Reading-first scroll, sticky prompt, & sticky input viewport**: Streaming anchors at the start of the active turn and never yanks your viewport to the bottom; long turns pin a compact framed prompt header (`turn N · HH:MM` + dashed cyan `↑ N rows` seam) at the top. The prompt box grows dynamically (6–12 rows) with a sticky cursor viewport, `↑N ↓M` overflow cues, and mouse-wheel scrolling.
- **Inline slash palette & per-model effort**: Typing `/` opens a frameless inline command palette (promoting `/reload` to the top whenever a new build is ready) with live `/model ` and `/effort ` argument completion backed by live ACP `thought_level` options, `config.toml` `efforts`, and provider defaults.
- **Full-screen drag-to-copy, `[wide]`/`[copy]`/`[run]`, & `! <cmd>` operator shell**: Drag across any region — header, output, status bar, or prompt box — to highlight and copy automatically (`pbcopy` / `wl-copy` / `xclip`, with OSC 52 fallback over SSH), with automatic gutter stripping and soft-wrap rejoining so wrapped commands paste intact. Click `[copy]` on any code/math block header or prompt top border to copy raw text; click `[run]` on a shell block to prefill `! <cmd>` into the prompt box (or type `! <cmd>` directly to run non-blocking host commands as clickable inline rows with a live output panel); click `[wide]` / `[wrap]` on an over-wide code block to unwrap it in place and immediately pan with `←/→` (or two-finger horizontal swipe); and click any `▸ Thinking` / `▸ Bash` header (or press `Ctrl+O` / `Ctrl+T` / `Shift+Tab` Browse mode, even while streaming) to toggle folded blocks — expanded tool calls render syntax-highlighted commands, red/green `Edit` diffs, and structured YAML-style JSON.
- **Mid-turn cancellation (`Esc` / `Ctrl+C`)**: Press `Esc` or `Ctrl+C` once while streaming to cancel the current turn cleanly across ACP, Claude Code, and native API backends without exiting `zoe`; press `Ctrl+C` again (or while idle) to exit.
- **OS subprocess observer (`/ps`), process hygiene, & 5-state tab titles**: Every child (`Bash`, `ACP`, `Claude`) runs in its own process group with `flock`-backed orphan leases under sandbox-protected `~/.config/zoe/leases` and an opt-in `[procs]` 24/7 idle reaper. Live descendants (`zoe delegate`, `zoe review`, `cargo build`, dev servers) appear immediately in a clickable footer pill and a tabbed live mini-terminal `/ps` view with full command inspection, live log tailing (`Enter`), drag-to-copy, and subtree kill (`k`: `SIGTERM` → `SIGKILL`). Idle agent subprocesses hibernate cleanly (zero idle timers/CPU) with a compact header badge, and terminal tab titles show 5 distinct states (`⠋` streaming, `◐` background work running ≥3s, `!` unseen error, `●` unseen completion, idle) plus native `OSC 9;4` sequences; customize per tab with `/title <label>`.
- **Multi-line CJK input, queueing, & prompt history**: Bracketed paste keeps multi-line pastes in the prompt box; `Shift+Enter`, `Option+Enter`, or `Ctrl+J` inserts a newline; click inside the prompt box to position the cursor. Wide characters (CJK/emoji) wrap and track the cursor accurately. Queue follow-up prompts while a turn is streaming, and step through past prompts (including rewound branches) with `↑`/`↓`.
- **Markdown, 2D LaTeX math, & CJK-aware tables**: Assistant replies render headings, fenced code blocks, lists, inline styles (including nested emphasis), 2D Unicode `MathBox` display math (matrices, `cases`, stacked fractions, operator limits, and `align`, with narrow-terminal fallback and raw LaTeX `[copy]`), word-aware CJK/English wrapping, and `unicode-width`-aligned tables with `<br>` line breaks and per-cell wrapping compatible with drag-to-copy.
- **Structured hooks (`zoe hook` / `/inbox`) & session-scoped `zoe wake` (`/wake`)**: External host tools can deliver structured, untrusted-wrapped events (`<untrusted_hook_data>`) into a workspace's event-driven Maildir inbox — running interactively or via headless `zoe hook --run` (observable live via `zoe -r`). Hook turns collapse by default into a clickable 2-line preview (retaining their toggle row in the sticky prompt when expanded). Inside a live session, `zoe wake --in <dur> <prompt>` schedules a single self-monitoring wake-up (capped at 3 consecutive autonomous wakes, cleared on `/clear` or exit, zero idle timers).
- **Inline rewind & branches**: Press `Ctrl+R` or type `/rewind` to pick a prompt right in the conversation: `Enter` undoes it on screen, in the model context, and on disk, and puts it back in the input box to edit and resend. Nothing is deleted: `↓` steps forward into undone turns, `←/→` (or clicking `◀ 2/2 ▶` on a turn rule) switches between branches, `t` shows the branch tree, `d` previews the file diff, and `m` limits it to chat or disk. `/timeline` browses the raw snapshots with text/byte diffs.
- **Live multi-model controls**: Press `/model` for a grouped modal picker (`↑/↓` select, `←/→` effort) or run `/model <profile>[/<model>] [effort]` directly (e.g. `/model agy/claude-opus-5-5 high`). The header shows `<profile> · <model> (<effort>)` alongside live `ctx` and `cached%`; switching `API → ACP` carries the 3-layer handoff automatically, and `--resume` restores your last active model and effort. Run `/review` for an independent cross-model diff review.
- **Fail-fast Network Guard & `/allow`**: Unapproved `POST`/`DELETE`/`git push` requests and raw TCP/SSH tunnels are refused with `403` and never interrupt you with a modal; the agent sees the `[zoe-guard]` message and reports it. Approve HTTP hosts via `/allow [--session] <host>` or SSH/TCP endpoints via `/allow --ssh [--session] <host[:port]>` right from chat.
- **Plan quota & in-place `/reload` (`auto_reload`)**: Run `/quota` for per-window usage and reset countdowns (`agy`, `codex`, `opencode-go`). When the binary on disk is rebuilt, the status bar shows `↑ new build · /reload`; typing `/reload` runs a `--version` preflight and Unix `exec()`s into the new build in the same terminal with `--resume`. Set `auto_reload = "on_prompt"` (or `"verified"`, requiring a full `zoe verify` stamp) to seamlessly reload on your next idle prompt while carrying it forward automatically.
- **Harness auto-clear & mid-turn safety fuse**: Past `compact_at_tokens` the model is told to finish its current step cleanly; at the end of the turn, when `[brief]` is enabled, `zoe` waits for the background brief update and performs a zero-main-model-cost 3-layer auto-clear (falling back to compaction if the brief is disabled or unavailable). Hitting the hard ceiling (`+ compact_buffer_tokens`) mid-turn compacts immediately so long tool loops never overflow. Shown as a foldable divider (`Ctrl+O`); manual `/compact [focus]` and `/clear` remain available anytime.
- **Rolling project brief (`.zoe/brief.md`)**: After every turn a non-blocking background request rewrites one explicit, human-readable file with four sections (current goal & why, settled decisions & constraints, repo state, active thread & next step), using the latest turn plus sandboxed `git log -n 5` / `git status -s` while preserving unchanged sections verbatim for prompt-cache stability. Failures only show a transient status note. The brief is never added to the system prompt, so ongoing conversation stays prompt-cached.
- **Searchable history log (`.zoe/history.md`)**: A deterministic, zero-LLM-cost Markdown rendering of the full session timeline from Turn 1 (verbatim user/assistant text, complete `- [tool] Bash: ...` commands, `--- [boundary: clear|compact] ---` dividers; thinking and raw tool output omitted). Rewritten atomically (symlinks refused) on startup/`--resume` and after every turn, `/clear`, and `/compact`. Grep it with `rg` or open it with `Read`.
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
