# MARROW

Why `zoe` is built the way it is — and, more importantly, why it deliberately **refuses** most of what mainstream coding-agent harnesses build.

This file is not a roadmap and is never injected into the model's system prompt. Every entry here must obey three rules:

1. **Earned in code, not theory.** Only record decisions already proven in this repository.
2. **Name the trade-off.** Every rejection has a real cost; state it plainly.
3. **Stay short.** If a principle cannot be defended in a few paragraphs, it is probably ideology, not engineering.

---

## 1. OS Physics, Not Allowlists

**Mainstream approach:** Regex command allowlists, AST bash parsers, and modal "Allow this command? [y/N]" prompts.

**Why we reject it:** Shell commands are Turing-complete; allowlists are trivially bypassed by indirection and train operators to spam Enter until they approve something destructive. Prompts destroy flow without providing real isolation.

**What `zoe` does instead:** Separate actions by **reversibility** and enforce boundaries at the OS level:
- **Reversible (local disk):** Instant Copy-on-Write snapshots (`clonefile(2)` / `FICLONE`) with per-command diffs and rewind (`src/physics/snapshot.rs`).
- **Irreversible (host & network):** An `(allow default)` sandbox with five hard red lines (`src/physics/sandbox.rs`) plus a local MITM proxy (`src/physics/proxy.rs`) that passes reads and fails fast (`403`) on unapproved writes or SSH tunnels.

**Trade-off accepted:** Requires platform-specific OS plumbing (Seatbelt on macOS, `bwrap` on Linux) and cannot nest Seatbelt inside Seatbelt. We accept OS complexity once in the harness so the agent and operator stay free inside it.

---

## 2. Subprocesses, Not Subagents

**Mainstream approach:** First-class "subagent" frameworks with bespoke lifecycles, message buses, registries, and orchestration DSLs.

**Why we reject it:** A subagent is an unnecessary abstraction over something UNIX solved fifty years ago. Running another model to implement a spec or audit a diff is just spawning a long-running child process in the same workspace.

**What `zoe` does instead:** Treat delegation as plain CLI subprocesses (`zoe delegate`, `zoe review`) with a per-workspace `flock`, and expose all live descendant processes directly from the OS process tree via the footer pill and `/ps` (`src/procs.rs`). Any long-running command — a delegated model, `cargo build`, or a dev server — appears in one unified view with live log tailing, process-group isolation, and orphan lease cleanup.

**Trade-off accepted:** No built-in multi-agent DAG choreography or shared in-memory agent bus. When coordination is needed, files on disk, git diffs, and exit codes are already the most inspectable protocol.

---

## 3. Good CLIs & Plain Files, Not Skill Frameworks

**Mainstream approach:** Dedicated "skill" subsystems with discovery directories, YAML frontmatter, auto-injection heuristics, and custom loaders (or heavy MCP servers for local tools).

**Why we reject it:** A "skill" is just cached prompt text loaded on demand. `zoe` already has the complete orthogonal set of primitives:
- **Active input:** the chat prompt (operator asks directly).
- **Passive index:** `AGENTS.md` (a single line noting that a tool exists).
- **On-demand detail:** `Bash` (`<cli> --help`) and `Read` (a plain Markdown file if workflow conventions need more than `--help`).

Adding a skill framework duplicates these primitives, hides what entered the context window, and encourages stuffing bloated instructions into magic directories instead of designing better tools.

**What `zoe` does instead:** Put the craft into the CLI itself. A well-designed CLI with crisp subcommands, self-explanatory `--help`, predictable stdout, and actionable error messages *is* its own skill description — usable by any agent on any harness with zero configuration. (External tools you ship to the broader ecosystem may still publish a `SKILL.md` or MCP adapter to meet the market where it is; `zoe` itself does not need to build a skill runtime.)

**Trade-off accepted:** Demands real CLI design discipline from the tool author, and relies on the model to run `--help` or `Read` a guide on demand rather than having instructions silently pre-injected.

---

## 4. Five Tools, Not Fifty

**Mainstream approach:** Specialized tools for everything — `grep`, `glob`, `ls`, `git_status`, `git_diff`, `run_tests`, `find_symbol`, `apply_patch`, etc.

**Why we reject it:** Every extra tool bloats the schema, fragments model competence across overlapping interfaces, and lags behind standard UNIX tools the model already knows deeply.

**What `zoe` does instead:** Keep the tool surface strictly at five: `Bash`, `Read`, `Edit`, `View`, `Web`. `Bash` is the primary tool. A dedicated tool earns its place only when `Bash` physically cannot do the job (`View` for images/media; `Web` for keyed search so API keys never enter the sandbox) or is dramatically cleaner and safer (`Read` / `Edit`).

**Trade-off accepted:** Less structured per-tool UI chrome for niche operations. In exchange, the system prompt stays lean and every UNIX skill the model has transfers directly.

---

## 5. Explicit Over Magic

**Mainstream approach:** Hidden auto-memory databases, silent lifecycle hooks, background prompt rewriting, and quiet fallbacks when a backend fails.

**Why we reject it:** When an agent behaves strangely, invisible state makes debugging impossible. Silent fallbacks mask broken assumptions until they cause real damage.

**What `zoe` does instead:**
- Every persistent artifact is a plain, inspectable file (`~/.config/zoe/config.toml`, `AGENTS.md`, `.zoe/brief.md`, `.jsonl` session logs).
- No hidden auto-memory or implicit hook injection.
- Errors surface fast and loud (`403 [zoe-guard]`, explicit in-band ACP error detection, fail-fast per-workspace lock) instead of being swallowed.

**Trade-off accepted:** Fewer "it magically remembered my preference from three weeks ago" demos. Operators write down the rules they actually want in `AGENTS.md` — and always know exactly what the model sees.

---

## 6. One Binary, Zero Friction

**Mainstream approach:** Multi-package monorepos, Node/Python runtime chains, background daemons, and heavyweight UI chrome.

**Why we reject it:** A harness you live in all day should start instantly, compile cleanly, and get out of the way of the text.

**What `zoe` does instead:** A single self-contained Rust package with zero external workspace dependencies. Changes to `zoe` itself hot-swap in place via `/reload` (`exec()`), keeping the session alive. The TUI stays frameless and density-first so terminal real estate belongs to code and conversation, not boxes.

**Trade-off accepted:** No plugin ecosystem or dynamically loaded extensions. Features earn their way into the single binary or stay outside as standalone CLIs.
