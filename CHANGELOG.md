# Changelog

All notable changes to `zoe` are documented in this file.

## [0.8.0] - 2026-12-11

### Added
- **Host-only structured hooks, Maildir inbox, & TUI Observe Mode (`src/inbox.rs`)**:
  - Replaces free-form messaging with the explicit `zoe hook` protocol (`<source>:<kind>` wrapped in `<untrusted_hook_data>`) backed by an event-driven Maildir inbox (`/inbox`, zero idle polling).
  - Adds `zoe hook --run` headless worker mode and TUI Observe Mode (`zoe -r` attaches read-only to a live headless hook run).
  - Hook turns collapse by default into a clickable 2-line preview (`▸ ⚡ <source>:<kind> · <ref>`) and keep the clickable toggle row pinned in the sticky held prompt when expanded.
  - Self-contained integration setup guide available via `zoe hook --help`.
- **Session-scoped self-monitoring timer (`zoe wake` / `/wake`)**:
  - Agents can schedule a single delayed wake-up (`zoe wake --in <duration> <prompt>`, `15s`–`24h`) via the authenticated local bridge (`/__zoe/wake`) without blocking the turn or spawning a persistent cron daemon.
  - Enforces hard guardrails (1 pending wake per session, max 3 consecutive autonomous wakes before requiring human input, cleared automatically on `/clear` or exit), zero idle timers when unset, and a static `⏰ HH:MM` footer badge.
- **2D Unicode `MathBox` display math layout (`src/tui/math.rs`)**:
  - Upgrades display math (`$$ ... $$`) from 1D line breaks to zero-dependency 2D Unicode layout supporting matrices (`pmatrix`/`bmatrix`/`Bmatrix`/`vmatrix`/`Vmatrix`/`array`), `cases`, stacked `\frac`, `\sum`/`\prod`/`\int`/`\lim` limits, tall `\left ... \right` delimiters, and `align` — gracefully falling back to 1D wrapping on narrow terminals while keeping `[copy]` raw LaTeX.
- **Opt-in `auto_reload` & verified binary stamping**:
  - Adds `auto_reload = "off" | "on_prompt" | "verified"` in `config.toml`: automatically prefights (`--version`) and reloads into a rebuilt binary on the next idle human prompt (carrying the prompt via `--continue-prompt`), deferring if background `! <cmd>` jobs or a pending `zoe wake` are active.
  - Full `zoe verify` runs stamp `~/.config/zoe/verified-binary.stamp` (write-protected by Law 2 and `Edit`) for `auto_reload = "verified"`.
- **User-configured `[sandbox].protected_write_paths`**:
  - Allows operators to lock additional host directories (e.g. `~/Library/LaunchAgents`, `~/.local/bin`, with `~/` expansion) into Law 2 write protection while preserving `(allow default)`.
- **Prompt queueing & `↑`/`↓` prompt history**:
  - Queue follow-up prompts while a turn is still streaming; navigate past prompts (including rewound branches) directly from the input bar with `↑`/`↓`.
- **Tabbed live mini-terminal `/ps`**:
  - Upgrades `/ps` into a tabbed live viewer with macOS scroll keys (`Fn+↑/↓`, `Option+↑/↓`) for inspecting background commands and delegated runs.
- **Crash-safe CoW snapshot compaction & retention (`src/physics/snapshot.rs`)**:
  - Compacts and prunes aged snapshot history atomically without risking timeline corruption.
- **Idle subprocess hibernation & zero-timer idle TUI**:
  - Hibernates idle agent subprocesses with a focus-scaled header badge, bounds MITM proxy cert caching, adapts process polling, and eliminates idle redraw timers, forks, and stale render-cache retention.

### Fixed
- **ACP `agy` account switch detection**: Detects active account switches and clears stale remote ACP sessions cleanly.
- **Inline rewind parking**: Parks inline rewind selection at the current prompt until the first `↑`/`↓` keypress.
- **Clickable & copyable `more-lines` badge**: Expanded truncated outputs can be toggled by click without `PgDn` and copied cleanly.

## [0.7.0] - 2026-12-09

### Added
- **Inline conversation tree `/rewind` & branch switching**:
  - `Ctrl+R` or `/rewind` enters inline prompt selection directly in the conversation (no full-screen modal): `↑`/`↓` step across prompts, `←`/`→` (or clicking `◀ i/n ▶` on a turn rule) switch sibling branches live, `d` previews the file diff, `t` opens the branch tree, `m` cycles scope (`both`/`chat`/`disk`), and `Enter` rewinds while prefilling the original prompt into the input box.
- **Operator shell escape (`! <cmd>`) & `[run]` code-block prefill**:
  - Run host shell commands directly from the prompt box via `! <cmd>` without interrupting or polluting the model's turn: jobs appear as clickable inline rows with a non-blocking overlay panel, live log tailing in `/ps`, and persistent operator shell notices across `/reload` and `--resume`.
  - Fenced shell code blocks render a one-click `[run]` button that prefills `! <cmd>` into the input box for review before pressing `Enter`.
- **In-place wide code-block panning & `Shift+Tab` Browse mode**:
  - Wide code blocks smart-wrap by default and expose inside-out header buttons (`[wide]` / `[wrap]`, `[copy]`, `[run]`). Clicking `[wide]` unwraps the block in place and focuses it so `←`/`→` (`h`/`l`/`0`/`$`) pan immediately alongside two-finger horizontal trackpad swipes.
  - Dedicated `Shift+Tab` toggles Browse mode cleanly (even while streaming); `Esc` is now strictly single-purpose (cancel turn while streaming, or exit Browse / menus / overlays).
- **3-layer OS process hygiene & opt-in 24/7 idle reaper (`[procs]`)**:
  - Isolates `Bash`, `ACP`, and `Claude` subprocesses in their own process groups (`process_group(0)`), escalates `/ps` `k` and normal/signal exits across the full descendant subtree (`SIGTERM` → grace → `SIGKILL`), and wraps exit cleanup in an RAII guard.
  - Tracks leased process groups in `flock`-locked files under sandbox-protected `~/.config/zoe/leases` (pinned with leader `lstart`, OS `boot_time`, and trusted absolute `/bin/ps`) so orphans from crashed or `SIGKILL`ed sessions are reaped on the next launch without violating Red Line 1.
  - Adds `[procs]` configuration (`reap_orphans_on_start = true`, `idle_reap_mins = 0`, `keep_patterns = []`) and a reusable `IdleReaper` in `src/procs.rs` that terminates long-idle subtrees only after continuous zero subtree CPU activity and no `ESTABLISHED` TCP connections (via trusted absolute `lsof`), surfacing every reap as an explicit TUI notice.
- **LaTeX math rendering in Markdown**: Zero-dependency styled Unicode rendering for inline and display LaTeX math with one-click `[copy]` of the raw LaTeX source.
- **Persistent remote ACP session resume across `/reload`**: Preserves and resumes remote ACP sessions seamlessly across in-place reloads.
- **Scratch workspace on bare launch & `/cd` session migration**: Launching `zoe` outside a project automatically creates an isolated scratch workspace; `/cd` moves the active session cleanly.
- **CJK & English word-aware wrapping**: Greedy word-aware wrapping across mixed CJK and English text.

### Changed
- **Bottom-anchored TUI chrome**: Enclosed input box directly beneath the conversation, embedded the animated streaming spinner in the input top rule, locked the footer to a single row below the input box (left-static, right-dynamic), and wrapped the header up to two rows on narrow terminals.

### Fixed
- **Case-tolerant shortcuts**: `Ctrl`/`Alt` chords and modal keys ignore CapsLock and accidental Shift case.
- **3-second tab background debounce**: Brief (`< 3s`) background probes no longer flicker the tab-title `◐` spinner, `OSC 9;4` background progress, or unfocused `●` completion dot, while `/ps` and the footer pill remain immediate.
- **ACP harness guidance**: Instructs ACP agents not to write artifacts under `~/.gemini/` and reminds all models to fence operator-runnable commands in ```` ```bash ```` blocks for `[copy]`/`[run]`.

## [0.6.0] - 2026-12-06

### Added
- **OS subprocess observer (`/ps`), live log tail, & 5-state tab titles (`src/procs.rs`)**:
  - Scans `zoe`'s live OS descendant process tree from outside the sandbox, folding wrapper shells and surfacing long-running background commands (`zoe delegate`, `zoe review`, `cargo build`, etc.) in a clickable status-bar pill (`⚙ <cmd> · <elapsed>`).
  - `/ps` modal shows full wrapped command details, per-PID live log tailing (`Enter`) for `zoe delegate` / `zoe review`, mouse click/wheel navigation, drag-to-copy, `c` to copy command, and `k` to send `SIGTERM` after verifying descendant ownership.
  - 5-state terminal tab titles (`⠋` streaming, `◐ ◓ ◑ ◒` background subprocess running, `!` unseen error, `●` unseen completion, idle) with matching native `OSC 9;4` progress/state sequences.
- **Inline slash command palette & per-model effort discovery**:
  - Typing `/` opens a frameless inline command palette anchored above the prompt line with smart `Enter` (executes zero-arg commands immediately, completes commands expecting arguments) and second-level argument completion for `/model ` and `/effort `.
  - When a rebuilt binary is detected, `/reload` is promoted to the top of the `/` palette (`/` → `Enter` reloads immediately).
  - 3-tier per-model effort discovery: live ACP `configOptions["thought_level"]` updates, explicit `[models.<name>].efforts` overrides in `config.toml`, and provider defaults — shared by `/effort ` completion and `/model` picker.
- **Frameless TUI continuity, sticky prompt framing, & sticky input viewport**:
  - Symmetric 2/2 horizontal content margins with full-width `──── turn N · HH:MM ─` rules, top-pinned sticky prompt framed by its turn rule and a dashed cyan seam (`↑ N rows`), and a sticky input viewport that grows dynamically (6–12 rows) with `↑N ↓M · row/total` overflow cues and mouse-wheel scrolling.
- **Two-tier session blob storage, windowed history, & rollover (`src/session.rs`)**:
  - Offloads large tool/thinking payloads to on-disk blobs, hydrates the latest window lazily with on-demand `▸ Load earlier history`, rolls over oversized session logs, and adds render caching with 30fps redraw pacing.
- **Seamless workspace rename & session switch (`src/workspace.rs`)**:
  - `zoe workspace rename <new-path>` (`/mv`) and `zoe workspace switch <target-dir>` (`/cd`) migrate active sessions and snapshot stores safely without breaking CoW state.
- **Design rationale (`MARROW.md`)**: Documented the concrete architectural rejections proven in `zoe` alongside the trade-offs accepted for each.

### Fixed
- **ACP in-band error recovery**: Detect in-band `⚠ NOT_FOUND (code 404)` / gRPC error banners streamed as text by `agy --acp`, prevent them from polluting `session.jsonl` or `/compact` summaries, and automatically reset the session (escalating to a fresh ACP subprocess on repeated failure).
- **Per-workspace `zoe delegate` lock**: Scope the non-blocking `flock` to the canonical workspace path so different repositories can delegate concurrently while same-workspace collisions still fail fast.
- **Reload zombie reaping**: Reap exited children before `/reload` `exec()` (and track inherited children across exec) while filtering `Z` state entries from `/ps`.
- **Resumed turn timestamps & absolute turn numbering**: Preserve `ts_unix_ms` across `--resume`/`/reload` and offset turn numbers by deferred windowed entries so long sessions no longer cap at `turn 60`.
- **macOS CJK word motion & Option-key editing**: Use `CFStringTokenizer` for CJK word movement/deletion and handle Option-key shortcuts cleanly without leaking Alt characters.
- **Chronological block order, partial-reply preservation, & MITM cert extensions**: Preserve block order on ACP resume, keep streamed partial replies on turn cancel, always show baseline context estimate in header, and emit `AKI` + `serverAuth` extensions on MITM certs.

## [0.5.0] - 2026-12-05

### Added
- **Human-friendly expanded tool views (`src/tui/tool_view.rs`)**: Expanded tool inputs and outputs now render with zero-dependency syntax formatting instead of raw escaped JSON — `Bash`/`execute`/`run_command` shows unescaped multi-line commands with `$ ` shell highlighting, `Edit` renders red/green diffs, `Write` shows numbered code previews, `Read`/`View` compact to one line, and arbitrary JSON renders as colorized YAML-like structures with real multi-line strings and diff/error output highlighting.
- **Full-screen drag-to-copy & one-click `[copy]`**:
  - Fenced code blocks display a clickable `┌─ <lang>  [copy]` header to copy the raw snippet cleanly with one click.
  - Mouse drag-to-copy now works across the entire TUI (header, conversation output, status bar, and prompt box) with automatic gutter stripping (`│ `, `in│ `, `out│ `) and soft-wrap rejoining so wrapped commands paste intact.
  - The prompt box adds a clickable `[copy]` button on its top border and click-to-position cursor support.
- **Mid-turn cancellation (`Esc` / `Ctrl+C`)**: Press `Esc` or the first `Ctrl+C` while streaming to cancel the active turn across ACP (`session/cancel` with 3-second graceful timeout and subprocess recovery), Claude Code, and native LLM backends without exiting `zoe`; a second `Ctrl+C` (or idle `Ctrl+C`/`Ctrl+D`) exits. Child `Bash` processes also enable `kill_on_drop(true)` so cancelled or timed-out commands leave no orphan shells.
- **Terminal tab titles & `/title`**: Automatically sets the terminal tab title (OSC 0/2) to `<dir> · zoe` (prefixed with `● ` while active/streaming), customizable per tab via `/title [label]`, and cleared on exit.
- **Single-instance `zoe delegate` lock**: Acquires a non-blocking per-user `flock` (`/tmp/zoe-delegate-<uid>.lock`, mode `0600`) so concurrent `zoe delegate` invocations fail fast with the holder's PID and workspace instead of colliding.

### Fixed
- **Node.js 22+/24+/26+ proxy & CLI update-prompt hangs**: Export `NODE_USE_ENV_PROXY=1` (so Node's built-in `fetch()` and `node:http(s)` route through `zoe`'s MITM proxy instead of hitting Seatbelt `EPERM`) and `NO_UPDATE_NOTIFIER=1` (preventing interactive `(Y/n)` upgrade prompts in PTYs without setting `CI=1`).
- **Sticky bottom on multi-line prompt growth**: Scrolling to the end of the conversation now snaps into `ScrollMode::Bottom` (and keeps finished turns pinned when already at the bottom), so growing the prompt box from 1 to 6 lines pushes from the top instead of hiding the last line of output.
- **Markdown tables `<br>` and nested emphasis**: Render HTML `<br>` / `<br/>` / `<br />` tags as real line breaks inside table cells (with accurate column-width calculation) and properly parse nested emphasis such as `*italic **bold***` and `***bold italic***`.

## [0.4.0] - 2026-12-03

### Added
- **First-class `claude-code` provider & `zoe delegate` CLI**: Native zero-dependency `stream-json` NDJSON integration (`src/claude.rs`) running Claude Code inside `zoe`'s three OS physics laws (live Thinking blocks, streaming text, tool cards, `ctx` fill, quota events, and CoW `/rewind`), paired with `zoe delegate` for structured multi-file implementation handoffs.
- **Localhost review bridge & `zoe review` CLI**: Per-process authenticated `POST /__zoe/review` endpoint (`ZOE_BRIDGE_TOKEN`) on the local proxy allowing sandboxed agents to request zero-tool, read-only reviews from `[models.sol]` via `zoe review` without exposing OAuth tokens or whitelisting `chatgpt.com`.
- **In-place `/reload` & automatic new-build detection**: Watches the running binary (`mtime`/`size`/`inode`), displays `↑ new build · /reload` in the status bar after rebuilds, verifies the new binary with `--version`, shuts down cleanly, and Unix `exec()`s in place with `--resume <session_id>`.
- **Opt-in raw TCP / SSH tunnels (`[guard].allow_tcp`)**: Allows explicitly approved `host:port` endpoints (trusted LAN/Tailscale hosts, private Git servers) via HTTP `CONNECT` passthrough while failing fast with `403` on unapproved SSH ports (`22`/`2222`, e.g. `github.com:22`). Supports `/allow --ssh [--session] <host[:port]>` and exports `ZOE_PROXY_PORT` for `~/.ssh/config`.
- **Plan quota tracking (`/quota`)**: Live header quota indicator and detailed `/quota` (`/usage`) breakdown with reset countdowns for `agy`, `codex`, and `opencode-go`.
- **Transient disconnect auto-retry**: Automatically retries transient stream and ACP disconnects with visible TUI notices.
- **`.zoeignore` & parallel CoW snapshots**: Support `.zoeignore` patterns, delta `timeline.jsonl`, parallel cloning, and startup progress reporting for large repositories.

### Performance
- **Constant-memory snapshot engine**: Keep only the current step's file map in memory and stream `timeline.jsonl` deltas with `BufReader` (reconstructing older steps on demand for `/diff` and `/rewind`), reducing RAM usage on large multi-step workspaces from ~1 GB+ to a flat `O(files)` footprint.

### Fixed
- **ACP `--resume` Thinking persistence**: Persist `agent_thought_chunk` blocks in session JSONL so Thinking blocks are restored on `--resume`.
- **Full tool commands in `.zoe/history.md`**: Record complete single-line and multi-line `Bash` commands (and ACP `execute` commands) plus full `Read`/`Edit`/`View`/`Web` arguments instead of truncating to 80-character TUI summaries.
- **Live ACP context window fill**: Show current context window usage in the TUI header rather than cumulative turn totals.
- **Multi-line TUI notice wrapping**: Split `Block::Notice` on `\n` before wrapping so `/quota`, `/allow`, and `/help` display cleanly without clipping.
- **Snapshot blob cleanup**: Remove partial uncommitted blob directories before capture.

## [0.3.0] - 2026-12-03

### Added
- **Read-only `Web` tool**: Fifth minimal tool (`Bash`, `Read`, `Edit`, `View`, `Web`) running in the main process so API keys stay in the Red Line 5 secrets vault (and are scrubbed from sandboxed Bash env vars). Supports `query` search via Brave, Tavily, and Gemini Google Search grounding (with `auto` fallback) and SSRF-guarded public `url` reads as clean Markdown via Jina Reader.
- **Native ACP v1 client backend (`agy` preset)**: Run Google Antigravity (`agy acp`) — or any ACP v1 stdio agent — directly inside `zoe` under all three OS physics laws (Law 2 sandbox + Law 3 proxy + Law 1 per-turn CoW snapshots for `/rewind`), with live `/effort` (`thought_level`), structured ACP tool call persistence for `--resume`, and 3-layer `/clear` handoffs.
- **Grouped `/model` picker & `<profile>/<model>` syntax**: Bare `/model` opens a grouped modal picker (Antigravity ACP, Gemini API, Codex, OpenCode Go, OpenRouter) with inline `←/→` effort selection. Also supports one-line `/model <profile>/<model> [effort]` overrides without editing `config.toml`, `<profile> · <model>` header track badges, and seamless 3-layer `API → ACP` handoff.
- **TUI Markdown & CJK-aware tables**: Zero-dependency Markdown renderer (`src/tui/markdown.rs`) for assistant replies with headings, code blocks, lists, inline styles, and `unicode-width`-aligned wrapped tables compatible with streaming and drag-to-copy.
- **In-chat `/allow` & read-only `config.toml`**: Protect `~/.config/zoe/config.toml` from agent writes in Seatbelt, `bwrap`, and `Edit`; approve hosts anytime without modals via `/allow <host>` (persists while preserving comments) or `/allow --session <host>` (in-memory only).
- **Persistent active model on `--resume`**: Record `/model` and `/effort` switches in the session JSONL log and restore the last active track, model, and effort automatically on `--resume` (unless overridden by CLI flags).
- **Configurable `max_tool_rounds`**: Top-level `max_tool_rounds` in `config.toml` (default `100`, `0` = unlimited) with a wrap-up hint before the final round and a visible `[harness]` notice if reached instead of stopping silently.

### Fixed
- **Per-PID ephemeral CA cert (`ca-<pid>.pem`)**: Prevent concurrent `zoe` instances in the same repo from overwriting each other's MITM CA cert on disk (fixes `CERT_SIGNATURE_FAILURE` in child processes).
- **`--resume latest` selection**: Pick the most-recently-updated (`mtime`) non-empty session instead of sorting by creation time, and keep one-shot `zoe ask` ephemeral so CLI tests never hijack `--resume latest`.
- **Built-in preset switching**: Prevent `default_model` from bleeding its profile name/settings into built-in preset switches (e.g. switching to `agy`).

## [0.2.0] - 2026-12-03

### Added
- **3-layer seamless `/clear` handoff**: Combines (1) a static pointer to `.zoe/history.md`, (2) the rolling `.zoe/brief.md`, and (3) the last 3 user↔assistant exchanges verbatim across seamless boundaries — ordered most-stable to least-stable to maximize prefix prompt-cache reuse. `/clear --blank` starts a clean slate and resets the tail boundary.
- **Rolling project brief (`.zoe/brief.md`) & `/brief`**: Non-blocking end-of-turn background brief updater (configurable via `[brief]`, defaults to `deepseek` if configured) that merges the latest turn and sandboxed `git` state while preserving unchanged sections verbatim for cache stability. Never injected into the static system prompt.
- **Deterministic searchable log (`.zoe/history.md`)**: Zero-LLM-cost Markdown rendering of the full session timeline from Turn 1 (verbatim user/assistant text, one-line tool summaries, and boundary dividers), rewritten atomically with symlink protection on startup/`--resume` and after every turn, `/clear`, and `/compact`.
- **Single-timeline `/compact` and `/clear` boundaries**: Stay in one continuous conversation per project with collapsible boundary dividers (`Ctrl+O`) instead of fragmenting into disposable sessions.
- **End-of-turn auto-clear & mid-turn safety fuse**: Reaching `compact_at_tokens` (default `300_000`) triggers a zero-main-model-cost 3-layer auto-clear after the background brief finishes (falling back to compaction if disabled/unavailable); hitting `compact_at_tokens + compact_buffer_tokens` (`+50_000`) mid-turn compacts immediately so long tool loops never overflow.
- **Live multi-model controls**: `/model` and `/effort` live switching, `/review` independent cross-model diff reviews, and compact header `ctx` + `cached%` display.
- **Opt-in idle cache keepwarm**: `[cache].keepwarm_secs` (default `0`, opt-in for fixed-TTL providers such as Anthropic) re-sends the exact context prefix without mutating session history, pausing automatically when cache is cold or after 2 errors.

### Changed
- **Fail-fast Law 3 network guard**: Removed interactive UI confirmation popups (`Overlay::Guard`). Read-only requests and hot-reloaded `[guard].allow_hosts` pass freely; unapproved outbound mutations fail fast with `403` and an actionable `[zoe-guard]` message.

## [0.1.0] - 2026-12-02

### Added
- Initial public release of `zoe`: single self-contained Rust coding agent harness with 4 minimal tools (`Bash`, `Read`, `Edit`, `View`).
- **Three OS physics laws**:
  - Law 1 (Disk): APFS `clonefile(2)` / Linux `FICLONE` CoW snapshots with per-command text/byte diffs and interactive `/rewind`.
  - Law 2 (Process): Allow-default Seatbelt (macOS) / `bwrap` (Linux) sandbox with 5 physical red lines, including isolated `~/.config/zoe/secrets/` vault.
  - Law 3 (Network): Local ephemeral-CA MITM HTTP/HTTPS proxy separating read-only fetches from mutating requests.
- Multi-provider LLM support (Gemini, OpenCode Go, OpenRouter, Anthropic, OpenAI Codex OAuth).
- Reading-first TUI with collapsible thinking/tool blocks, bracketed paste, CJK cursor layout, drag-to-copy (native clipboard + OSC 52), and two-layer `AGENTS.md` loading.
- Dual-licensed under `MIT OR Apache-2.0`.
