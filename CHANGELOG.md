# Changelog

All notable changes to `zoe` are documented in this file.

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
