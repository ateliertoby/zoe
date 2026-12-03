# Changelog

All notable changes to `zoe` are documented in this file.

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
