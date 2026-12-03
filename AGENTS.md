# zoe — Project Instructions

## Architecture Boundaries
- Keep `zoe` a single, self-contained Rust package with zero external workspace dependencies.
- Keep the tool surface strictly minimal: `Bash`, `Read`, `Edit`, `View`, `Web`. Do not add redundant single-purpose tools.
- Enforce safety through the three OS physics laws (CoW disk snapshots, allow-default process sandbox with five red lines, and local MITM network guard) rather than command allowlists.
- Keep the system prompt lean; never add hidden auto-memory or implicit hook injection.

## Verification
- Run `cargo test --lib` and `cargo build --release` (0 warnings) before committing.
- Note: when running inside `zoe`'s own Seatbelt sandbox, nested `zoe verify` cannot apply a second Seatbelt profile; run `cargo run -- verify` from an outer terminal when touching `src/physics/`.

## Git & Commit Style
- Never run `git push` without explicit operator instruction.
- One logical topic per commit.
- Write all commit messages in English using the format:

```text
<type>(<scope>): <imperative summary of what changed, <= 72 chars>

<1-2 short paragraphs explaining WHY: root cause, constraint, or trade-off
for a maintainer reading git log later.>

Planned-By: <Model Display Name> <effort>
Implemented-By: <Model Display Name> <effort>
Reviewed-By: <Model Display Name> <effort>
```

- `type`: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`.
- `scope`: module or subsystem name (`tui`, `proxy`, `sandbox`, `snapshot`, `acp`, `openai`, `codex`, `config`, `secrets`, `agent`, `session`, `cli`).
- Trailers: use `Planned-By`, `Implemented-By`, and `Reviewed-By` to credit each participating model role (or `Co-Authored-By` for single-model commits). Only add `Reviewed-By` when an independent reviewer (different from the planner/implementer) reviewed the change; do not duplicate the same model across `Planned-By` and `Reviewed-By`. Always use the human-readable model display name and reasoning effort (no synthetic email, no session URLs). Omit effort if unknown.
- Never commit local paths, credentials, or private handoff notes into public history.
