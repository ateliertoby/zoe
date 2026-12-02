# zoe

A minimal, trust-first coding agent harness backed by **three OS physics laws** instead of a bureaucracy of allowlists and permission prompts.

## Philosophy

1. **Minimal tools**: `Bash` is the primary tool. Only add a dedicated tool when Bash cannot do it (`View` for images/media) or is significantly better (`Read` / `Edit`).
2. **Trust the agent, catch the physics**: Don't block local work. Separate everything into:
   - **Reversible** (local disk) → instant OS-native Copy-on-Write snapshots & per-command byte/text diffs.
   - **Irreversible** (external network writes / privilege escalation / killing host processes) → enforced at the OS & proxy boundary.

## The 3 Physics Laws

1. **Disk (`src/physics/snapshot.rs`)**: Per-command APFS `clonefile(2)` CoW snapshots (macOS; Linux `overlayfs` in M4). Records exact text and byte-level diffs between commands and rewinds instantaneously.
2. **Process (`src/physics/sandbox.rs`)**: `(allow default)` isolation with only 4 physical red lines:
   - Cannot signal/kill processes outside the sandbox
   - Cannot escalate privileges (`sudo`/`su`/`tmutil`)
   - Cannot tamper with `zoe`'s snapshot store
   - Cannot bypass `zoe`'s local MITM proxy for external IP traffic
3. **Network (`src/physics/proxy.rs`)**: Local MITM HTTP/HTTPS proxy with an ephemeral in-memory CA (injected via env vars only, never touches the system Keychain):
   - `GET` / `HEAD` / `OPTIONS` and `git fetch` (`POST .../git-upload-pack`) pass transparently
   - `POST` / `PUT` / `PATCH` / `DELETE` and `git push` (`POST .../git-receive-pack`) pause for one-key operator approval

## Quick Test (M1)

```bash
cargo test
cargo run -- verify
```
