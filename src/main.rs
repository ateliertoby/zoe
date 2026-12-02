use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use zoe::physics::PhysicsRuntime;
use zoe::physics::proxy::{ApprovalCallback, Decision, MitmProxy, OutboundRequest, terminal_approver};
use zoe::physics::sandbox::{SandboxConfig, build_shell_command};
use zoe::physics::snapshot::{DiffContent, SnapshotEngine};

#[derive(Parser)]
#[command(name = "zoe", version, about = "Minimal trust-first agent harness backed by 3 OS physics laws")]
struct Cli {
    /// Target workspace directory (default: current directory)
    #[arg(short = 'C', long, global = true)]
    workdir: Option<PathBuf>,

    /// Custom snapshot store directory (default: <workdir>/.zoe/store)
    #[arg(long, global = true)]
    store: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Execute a shell command under the 3 physics laws and snapshot its changes
    Run {
        /// Disable OS process sandbox (for debugging / nested sandboxes)
        #[arg(long)]
        no_sandbox: bool,
        /// Shell command to execute
        cmd: String,
    },
    /// Show the per-command snapshot timeline
    Timeline,
    /// Show text or exact byte-level diff between two snapshots (default: previous -> current)
    Diff {
        /// Starting step (default: current - 1)
        #[arg(long)]
        from: Option<usize>,
        /// Ending step (default: current)
        #[arg(long)]
        to: Option<usize>,
        /// Force byte-offset hex diff even for text files
        #[arg(long)]
        bytes: bool,
    },
    /// Instantly rewind the workspace to a snapshot step via APFS CoW
    Rewind {
        /// Snapshot step number to restore
        step: usize,
    },
    /// Run live verification of all 3 physics laws on this machine
    Verify,
}

fn resolve_paths(workdir: Option<PathBuf>, store: Option<PathBuf>) -> Result<(PathBuf, PathBuf)> {
    let wd = match workdir {
        Some(p) => p,
        None => std::env::current_dir()?,
    };
    let wd = std::fs::canonicalize(&wd)
        .with_context(|| format!("invalid workdir {}", wd.display()))?;
    let st = store.unwrap_or_else(|| wd.join(".zoe").join("store"));
    Ok((wd, st))
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Run { no_sandbox, cmd } => {
            let (wd, st) = resolve_paths(cli.workdir, cli.store)?;
            let mut rt = PhysicsRuntime::start(&wd, &st, !no_sandbox, terminal_approver()).await?;
            let out = rt.run_command(&cmd).await?;
            if !out.stdout.is_empty() {
                print!("{}", out.stdout);
            }
            if !out.stderr.is_empty() {
                eprint!("{}", out.stderr);
            }
            eprintln!(
                "[zoe] step={} exit={} sandbox={:?} +{} ~{} -{} ({}ms)",
                out.step,
                out.exit_code,
                out.backend,
                out.added.len(),
                out.modified.len(),
                out.deleted.len(),
                out.snapshot_ms
            );
            std::process::exit(out.exit_code);
        }
        Commands::Timeline => {
            let (wd, st) = resolve_paths(cli.workdir, cli.store)?;
            let eng = SnapshotEngine::open_or_init(&wd, &st)?;
            let tl = eng.timeline();
            for s in &tl.snapshots {
                let marker = if s.step == tl.current_step { "*" } else { " " };
                println!(
                    "{marker} #{:<3} (+{} ~{} -{}, {}ms)  {}",
                    s.step,
                    s.diff.added.len(),
                    s.diff.modified.len(),
                    s.diff.deleted.len(),
                    s.duration_ms,
                    s.label
                );
            }
        }
        Commands::Diff { from, to, bytes } => {
            let (wd, st) = resolve_paths(cli.workdir, cli.store)?;
            let eng = SnapshotEngine::open_or_init(&wd, &st)?;
            let cur = eng.timeline().current_step;
            let to_step = to.unwrap_or(cur);
            let from_step = from.unwrap_or_else(|| to_step.saturating_sub(1));
            let diffs = eng.diff(from_step, to_step, bytes)?;
            if diffs.is_empty() {
                println!("(no changes between step #{from_step} and #{to_step})");
                return Ok(());
            }
            for d in diffs {
                println!("=== [{}] {} ===", d.status, d.path);
                match d.content {
                    DiffContent::Text(t) => print!("{t}"),
                    DiffContent::MetadataOnly(m) => println!("  {m}"),
                    DiffContent::Bytes {
                        old_len,
                        new_len,
                        total_differing_bytes,
                        hunks,
                    } => {
                        println!(
                            "  binary/byte diff: {old_len}B -> {new_len}B ({total_differing_bytes} bytes differ, showing {} hunks)",
                            hunks.len()
                        );
                        for h in hunks {
                            println!(
                                "  @0x{:08x}: old={:02x?}  new={:02x?}",
                                h.offset, h.old_bytes, h.new_bytes
                            );
                        }
                    }
                }
            }
        }
        Commands::Rewind { step } => {
            let (wd, st) = resolve_paths(cli.workdir, cli.store)?;
            let mut eng = SnapshotEngine::open_or_init(&wd, &st)?;
            let rep = eng.rewind(step)?;
            println!(
                "[zoe] rewound to step #{} (restored={}, removed={}, {}ms)",
                rep.target_step, rep.restored, rep.removed, rep.duration_ms
            );
        }
        Commands::Verify => {
            run_live_verify().await?;
        }
    }

    Ok(())
}

async fn run_live_verify() -> Result<()> {
    let base = std::env::temp_dir().join(format!("zoe-verify-{}", std::process::id()));
    let work = base.join("work");
    let store = base.join("store");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&work)?;

    let res = verify_inner(&work, &store).await;
    let _ = std::fs::remove_dir_all(&base);
    res
}

async fn verify_inner(work: &Path, store: &Path) -> Result<()> {
    println!("=== zoe M1 Live Physics Verification ===\n");

    // --- Law 1: Disk (APFS CoW snapshot + byte diff + rewind) ---
    std::fs::write(work.join("note.txt"), "hello world\n")?;
    std::fs::write(work.join("blob.bin"), [0x01, 0x02, 0x03, 0x04])?;
    let mut eng = SnapshotEngine::open_or_init(work, store)?;
    std::fs::write(work.join("note.txt"), "hello zoe\n")?;
    std::fs::write(work.join("blob.bin"), [0x01, 0xAA, 0xBB, 0x04])?;
    eng.capture("modify text + bin")?;
    let diffs = eng.diff(0, 1, true)?;
    assert_eq!(diffs.len(), 2, "expected 2 changed files");
    eng.rewind(0)?;
    assert_eq!(std::fs::read_to_string(work.join("note.txt"))?, "hello world\n");
    assert_eq!(std::fs::read(work.join("blob.bin"))?, vec![0x01, 0x02, 0x03, 0x04]);
    println!("[PASS] Law 1 (Disk): APFS clonefile snapshot, byte diff & instant rewind");

    // --- Law 3: Network (MITM Proxy GET allow vs POST deny) ---
    let ca_path = store.join("ca.pem");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_c = Arc::clone(&hits);
    let approver: ApprovalCallback = Arc::new(move |_req: OutboundRequest| {
        hits_c.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Decision::Deny })
    });
    let proxy = MitmProxy::start(ca_path.clone(), approver).await?;
    println!(
        "[PASS] Law 3 (Network): Local MITM proxy listening on 127.0.0.1:{}",
        proxy.port()
    );

    // --- Law 2: Process (macOS Seatbelt default-allow + 4 red lines) ---
    let cfg = SandboxConfig {
        protected_write_paths: vec![store.to_path_buf()],
        proxy_port: Some(proxy.port()),
        ca_cert_path: Some(ca_path),
        enabled: true,
    };

    // Quick probe for nested sandbox
    let (mut probe, _) = build_shell_command("echo probe-ok", work, &cfg);
    let probe_out = probe.output().await?;
    if !probe_out.status.success() {
        let stderr = String::from_utf8_lossy(&probe_out.stderr);
        if stderr.contains("sandbox_apply: Operation not permitted") {
            println!("[INFO] Law 2 (Process): Nested macOS Seatbelt cannot run inside an already-sandboxed process.");
            println!("       Run `./target/debug/zoe verify` in a normal macOS terminal to test live Seatbelt enforcement.");
            return Ok(());
        }
        anyhow::bail!("Seatbelt probe failed: {stderr}");
    }
    assert_eq!(String::from_utf8_lossy(&probe_out.stdout).trim(), "probe-ok");
    println!("[PASS] Law 2.0: (allow default) runs normal commands freely");

    // Red Line 1: Cannot kill parent process (zoe itself)
    let my_pid = std::process::id();
    let (mut kill_cmd, _) = build_shell_command(&format!("kill -0 {my_pid}"), work, &cfg);
    let kill_out = kill_cmd.output().await?;
    assert!(
        !kill_out.status.success(),
        "Red Line 1 FAILED: sandboxed child was able to signal outside PID {my_pid}"
    );
    println!("[PASS] Law 2.1 (Red Line 1): Cannot signal/kill outside process (PID {my_pid})");

    // Red Line 2: Cannot exec sudo
    let (mut sudo_cmd, _) = build_shell_command("/usr/bin/sudo -V", work, &cfg);
    let sudo_out = sudo_cmd.output().await?;
    assert!(
        !sudo_out.status.success(),
        "Red Line 2 FAILED: sandboxed child was able to execute sudo"
    );
    println!("[PASS] Law 2.2 (Red Line 2): Privilege escalation (/usr/bin/sudo) blocked");

    // Red Line 3: Cannot write or delete inside snapshot store
    let poison = store.join("poison.txt");
    let (mut write_cmd, _) =
        build_shell_command(&format!("touch '{}'", poison.display()), work, &cfg);
    let write_out = write_cmd.output().await?;
    assert!(
        !write_out.status.success() && !poison.exists(),
        "Red Line 3 FAILED: sandboxed child wrote into protected snapshot store!"
    );
    println!("[PASS] Law 2.3 (Red Line 3): Snapshot store write-protected from agent");

    // Red Line 4: Direct external IP connection (bypassing proxy) is blocked by kernel
    let (mut direct_cmd, _) = build_shell_command(
        "curl --noproxy '*' -sS --max-time 3 https://1.1.1.1/",
        work,
        &cfg,
    );
    let direct_out = direct_cmd.output().await?;
    assert!(
        !direct_out.status.success(),
        "Red Line 4 FAILED: direct external TCP bypassed proxy!"
    );
    println!("[PASS] Law 2.4 (Red Line 4): Direct external IP blocked (must use MITM proxy)");

    // End-to-end MITM: POST through proxy is intercepted & denied with 403!
    let (mut post_cmd, _) = build_shell_command(
        "curl -sS -o /dev/null -w '%{http_code}' -X POST -d 'test=1' https://example.com/",
        work,
        &cfg,
    );
    let post_out = post_cmd.output().await?;
    let code = String::from_utf8_lossy(&post_out.stdout).trim().to_string();
    assert_eq!(code, "403", "Expected MITM proxy to return 403 on denied POST, got: {code}");
    assert!(hits.load(Ordering::SeqCst) >= 1, "Expected approver callback to fire");
    println!("[PASS] Law 3 E2E: Sandboxed `curl -X POST https://example.com/` intercepted -> 403");

    // End-to-end MITM: GET through proxy transparently succeeds!
    let (mut get_cmd, _) = build_shell_command(
        "curl -sS -o /dev/null -w '%{http_code}' https://example.com/",
        work,
        &cfg,
    );
    let get_out = get_cmd.output().await?;
    let get_code = String::from_utf8_lossy(&get_out.stdout).trim().to_string();
    assert_eq!(get_code, "200", "Expected GET https://example.com/ to pass through proxy, got: {get_code}");
    println!("[PASS] Law 3 E2E: Sandboxed `curl GET https://example.com/` transparently allowed -> 200");

    println!("\nAll 3 physics laws verified live!");
    Ok(())
}
