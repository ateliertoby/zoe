use anyhow::{Context, Result, anyhow};
use bytes::Bytes;
use http::{Method, Request, Response, StatusCode, Uri};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::client::conn::http1 as client_http1;
use hyper::server::conn::http1 as server_http1;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use rcgen::{
    BasicConstraints, Certificate, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa,
    KeyPair, KeyUsagePurpose,
};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName};
use rustls::{ClientConfig, RootCertStore, ServerConfig};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot};
use tokio_rustls::{TlsAcceptor, TlsConnector};

/// Law 3 guard policy: which hosts may receive irreversible (mutating) outbound requests.
///
/// There are no interactive prompts: anything not pre-approved in `[guard].allow_hosts` fails
/// fast with `403`. When a host misses the in-memory set, `config_path` (if any) is re-read once
/// so operator edits to `config.toml` take effect without restarting zoe.
pub struct GuardPolicy {
    allow_hosts: RwLock<HashSet<String>>,
    allow_tcp: RwLock<HashSet<String>>,
    config_path: Option<PathBuf>,
}

impl GuardPolicy {
    pub fn new(allow_hosts: &[String], config_path: Option<PathBuf>) -> Self {
        Self::new_with_tcp(allow_hosts, &[], config_path)
    }

    pub fn new_with_tcp(
        allow_hosts: &[String],
        allow_tcp: &[String],
        config_path: Option<PathBuf>,
    ) -> Self {
        Self {
            allow_hosts: RwLock::new(normalize_hosts(allow_hosts)),
            allow_tcp: RwLock::new(normalize_tcp_targets(allow_tcp)),
            config_path,
        }
    }

    /// Whether `host` may receive mutating requests, hot-reloading `config.toml` on a miss.
    pub fn is_allowed(&self, host: &str) -> bool {
        let key = host.trim().to_ascii_lowercase();
        if self.allow_hosts.read().unwrap().contains(&key) {
            return true;
        }
        let Some(path) = self.config_path.as_deref() else {
            return false;
        };
        // A missing or malformed config simply keeps the current (fail-closed) set.
        let Ok(cfg) = crate::config::load_file_config(Some(path)) else {
            return false;
        };
        let fresh = normalize_hosts(&cfg.guard.allow_hosts);
        let allowed = fresh.contains(&key);
        self.allow_hosts.write().unwrap().extend(fresh);
        allowed
    }

    /// Whether raw TCP CONNECT passthrough to `host:port` is pre-approved (e.g. SSH),
    /// hot-reloading `config.toml` on a miss.
    pub fn is_tcp_allowed(&self, host: &str, port: u16) -> bool {
        let key = format_tcp_key(host, port);
        if self.allow_tcp.read().unwrap().contains(&key) {
            return true;
        }
        let Some(path) = self.config_path.as_deref() else {
            return false;
        };
        let Ok(cfg) = crate::config::load_file_config(Some(path)) else {
            return false;
        };
        let fresh = normalize_tcp_targets(&cfg.guard.allow_tcp);
        let allowed = fresh.contains(&key);
        self.allow_tcp.write().unwrap().extend(fresh);
        allowed
    }

    /// Allow `host` for the remainder of this process without modifying `config.toml`.
    pub fn allow_session(&self, host: &str) -> bool {
        let key = host.trim().to_ascii_lowercase();
        if key.is_empty() {
            return false;
        }
        self.allow_hosts.write().unwrap().insert(key)
    }

    /// Allow raw TCP `host:port` (bare host defaults to `:22`) for this process only.
    pub fn allow_tcp_session(&self, target: &str) -> Option<String> {
        let key = crate::config::normalize_tcp_target(target)?;
        self.allow_tcp.write().unwrap().insert(key.clone());
        Some(key)
    }

    /// Sorted snapshot of all currently allowed hosts (including any hot-reloaded from config).
    pub fn allowed_hosts(&self) -> Vec<String> {
        if let Some(path) = self.config_path.as_deref()
            && let Ok(cfg) = crate::config::load_file_config(Some(path))
        {
            self.allow_hosts
                .write()
                .unwrap()
                .extend(normalize_hosts(&cfg.guard.allow_hosts));
        }
        let mut hosts: Vec<String> = self.allow_hosts.read().unwrap().iter().cloned().collect();
        hosts.sort();
        hosts
    }

    /// Sorted snapshot of all currently allowed raw TCP endpoints (`host:port`).
    pub fn allowed_tcp(&self) -> Vec<String> {
        if let Some(path) = self.config_path.as_deref()
            && let Ok(cfg) = crate::config::load_file_config(Some(path))
        {
            self.allow_tcp
                .write()
                .unwrap()
                .extend(normalize_tcp_targets(&cfg.guard.allow_tcp));
        }
        let mut targets: Vec<String> = self.allow_tcp.read().unwrap().iter().cloned().collect();
        targets.sort();
        targets
    }
}

fn normalize_hosts(hosts: &[String]) -> HashSet<String> {
    hosts
        .iter()
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| !h.is_empty())
        .collect()
}

fn normalize_tcp_targets(targets: &[String]) -> HashSet<String> {
    targets
        .iter()
        .filter_map(|t| crate::config::normalize_tcp_target(t))
        .collect()
}

fn format_tcp_key(host: &str, port: u16) -> String {
    let bare = host
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if bare.contains(':') {
        format!("[{bare}]:{port}")
    } else {
        format!("{bare}:{port}")
    }
}

fn display_url(scheme: &str, host: &str, port: u16, path: &str) -> String {
    let default_port = (scheme == "https" && port == 443) || (scheme == "http" && port == 80);
    if default_port {
        format!("{scheme}://{host}{path}")
    } else {
        format!("{scheme}://{host}:{port}{path}")
    }
}

/// Plain-text `403` body returned to the sandboxed client for a blocked mutating request.
pub fn blocked_message(method: &str, url: &str) -> String {
    format!(
        "[zoe-guard] Blocked irreversible outbound request: {method} {url} \
         (host not in [guard].allow_hosts in ~/.config/zoe/config.toml)\n"
    )
}

/// Plain-text `403` body returned for a blocked raw TCP/SSH CONNECT tunnel.
pub fn blocked_tcp_message(host: &str, port: u16) -> String {
    format!(
        "[zoe-guard] Blocked outbound TCP/SSH connection: {host}:{port} \
         (not in [guard].allow_tcp in ~/.config/zoe/config.toml; \
         use /allow --tcp {host}:{port} or /allow --tcp --session {host}:{port})\n"
    )
}

/// Classify whether an HTTP method + path is safe (read-only) vs irreversible.
pub fn is_safe_readonly(method: &Method, path: &str) -> bool {
    if matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS) {
        return true;
    }
    // Git smart-HTTP fetch/clone uses POST .../git-upload-pack (strictly read-only).
    // Git push uses POST .../git-receive-pack (irreversible -> NOT safe).
    if *method == Method::POST && path.split('?').next().unwrap_or(path).ends_with("/git-upload-pack") {
        return true;
    }
    false
}

/// Upper bound on cached per-host leaf TLS configs; least-recently-used hosts are evicted so a
/// long-lived proxy touching many hosts cannot grow without bound.
const MAX_CERT_CACHE_ENTRIES: usize = 256;

/// Ephemeral in-memory Certificate Authority.
/// Private key NEVER touches disk; only the public cert PEM is written for child env vars.
pub struct CertAuthority {
    ca_cert: Certificate,
    ca_key: KeyPair,
    ca_der: CertificateDer<'static>,
    ca_pem: String,
    /// Per-host leaf config plus its last-use tick on `clock` (LRU, capped at
    /// [`MAX_CERT_CACHE_ENTRIES`]). Hits only take the read lock and bump the tick.
    cache: RwLock<HashMap<String, (Arc<ServerConfig>, AtomicU64)>>,
    clock: AtomicU64,
}

impl CertAuthority {
    pub fn generate() -> Result<Self> {
        install_crypto_provider();
        let mut params = CertificateParams::default();
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        params.use_authority_key_identifier_extension = true;
        params.key_usages = vec![
            KeyUsagePurpose::KeyCertSign,
            KeyUsagePurpose::CrlSign,
            KeyUsagePurpose::DigitalSignature,
        ];
        params
            .distinguished_name
            .push(DnType::CommonName, "zoe local proxy CA");
        params
            .distinguished_name
            .push(DnType::OrganizationName, "zoe");

        let ca_key = KeyPair::generate()?;
        let ca_cert = params.self_signed(&ca_key)?;
        let ca_der = ca_cert.der().clone();
        let ca_pem = ca_cert.pem();

        Ok(Self {
            ca_cert,
            ca_key,
            ca_der,
            ca_pem,
            cache: RwLock::new(HashMap::new()),
            clock: AtomicU64::new(0),
        })
    }

    pub fn cert_pem(&self) -> &str {
        &self.ca_pem
    }

    pub fn cert_der(&self) -> CertificateDer<'static> {
        self.ca_der.clone()
    }

    pub fn write_public_cert(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, &self.ca_pem)?;
        Ok(())
    }

    fn sign_leaf(&self, host: &str) -> Result<(Certificate, KeyPair)> {
        let mut leaf_params = CertificateParams::new(vec![host.to_string()])?;
        leaf_params
            .distinguished_name
            .push(DnType::CommonName, host);
        // Required by strict RFC 5280 verifiers (e.g. OpenSSL 3.x / Python 3.13+ VERIFY_X509_STRICT).
        leaf_params.use_authority_key_identifier_extension = true;
        leaf_params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
        leaf_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
        let leaf_key = KeyPair::generate()?;
        let leaf_cert = leaf_params.signed_by(&leaf_key, &self.ca_cert, &self.ca_key)?;
        Ok((leaf_cert, leaf_key))
    }

    pub fn server_config_for_host(&self, host: &str) -> Result<Arc<ServerConfig>> {
        let key = host.to_ascii_lowercase();
        if let Some((existing, used)) = self.cache.read().unwrap().get(&key) {
            used.store(self.tick(), Ordering::Relaxed);
            return Ok(Arc::clone(existing));
        }

        let (leaf_cert, leaf_key) = self.sign_leaf(host)?;

        let cert_chain = vec![leaf_cert.der().clone(), self.ca_der.clone()];
        let priv_key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(leaf_key.serialize_der()));

        let mut cfg = ServerConfig::builder()
            .with_no_client_auth()
            .with_single_cert(cert_chain, priv_key)?;
        cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
        let arc = Arc::new(cfg);

        self.cache_insert(key, Arc::clone(&arc));
        Ok(arc)
    }

    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    /// Insert under the write lock, evicting the least-recently-used host when full.
    fn cache_insert(&self, key: String, cfg: Arc<ServerConfig>) {
        let mut map = self.cache.write().unwrap();
        if !map.contains_key(&key) && map.len() >= MAX_CERT_CACHE_ENTRIES {
            let oldest = map
                .iter()
                .min_by_key(|(_, (_, used))| used.load(Ordering::Relaxed))
                .map(|(k, _)| k.clone());
            if let Some(oldest) = oldest {
                map.remove(&oldest);
            }
        }
        map.insert(key, (cfg, AtomicU64::new(self.tick())));
    }
}

/// Origin-form localhost bridge path exposed on `MitmProxy` so sandboxed agents can request
/// an independent, read-only review from the parent zoe process without accessing `secrets/`
/// or adding reviewer API hosts to `[guard].allow_hosts`.
pub const REVIEW_BRIDGE_PATH: &str = "/__zoe/review";
/// Per-process shared secret header required on `/__zoe/review` requests.
pub const BRIDGE_TOKEN_HEADER: &str = "x-zoe-token";
/// Hard cap on `/__zoe/review` JSON request body size (256 KiB).
const MAX_REVIEW_BRIDGE_BODY: usize = 256 * 1024;

/// Origin-form localhost bridge path letting sandboxed agents ask the attached interactive zoe
/// session to rename the workspace or move the session into another directory.
pub const WORKSPACE_BRIDGE_PATH: &str = "/__zoe/workspace";
/// How long `/__zoe/workspace` waits for the interactive session to accept or refuse a move.
const WORKSPACE_BRIDGE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WorkspaceBridgeRequest {
    pub action: crate::workspace::WorkspaceAction,
    pub target: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WorkspaceBridgeResponse {
    pub ok: bool,
    pub new_workdir: String,
    pub message: String,
}

/// A workspace move request forwarded to the interactive session; `reply` carries the verdict.
pub struct WorkspaceBridgeCall {
    pub req: WorkspaceBridgeRequest,
    pub reply: oneshot::Sender<Result<WorkspaceBridgeResponse, String>>,
}

/// Origin-form localhost bridge path letting sandboxed agents deliver an event into an
/// allowlisted peer workspace's inbox (`zoe send`); see `crate::inbox`.
pub const SEND_BRIDGE_PATH: &str = "/__zoe/send";

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SendBridgeRequest {
    pub target: String,
    pub body: String,
    pub from: Option<String>,
    pub reply_to: Option<String>,
    pub correlation: Option<String>,
    pub hop: Option<u32>,
    pub max_hops: Option<u32>,
    #[serde(default)]
    pub allow_self: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SendBridgeResponse {
    pub ok: bool,
    pub peer: String,
    pub target: String,
}

/// How long `/__zoe/*` waits to read a JSON request body.
const BRIDGE_BODY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

type WorkspaceHandler = Arc<Mutex<Option<mpsc::Sender<WorkspaceBridgeCall>>>>;

#[derive(serde::Deserialize)]
struct ReviewBridgeRequest {
    profile: Option<String>,
    context: Option<String>,
    payload: String,
}

#[derive(serde::Serialize)]
struct ReviewBridgeResponse {
    reviewer: String,
    review: String,
}

fn generate_bridge_token() -> String {
    use std::io::Read;
    let mut bytes = [0u8; 16];
    let filled = fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .is_ok();
    if !filled {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default();
        let pid = std::process::id() as u128;
        bytes = (nanos ^ (pid << 64)).to_le_bytes();
    }
    let mut hex = String::with_capacity(32);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

struct ProxyState {
    ca: Arc<CertAuthority>,
    upstream_tls: Arc<ClientConfig>,
    policy: Arc<GuardPolicy>,
    bridge_token: String,
    workspace_handler: WorkspaceHandler,
    /// Workspace this proxy serves (sender identity and self-send guard for `/__zoe/send`).
    workdir: Arc<RwLock<Option<PathBuf>>>,
}

/// Running handle for Law 3 (Local MITM HTTP/HTTPS Irreversible Guard).
pub struct MitmProxy {
    addr: SocketAddr,
    ca_cert_path: PathBuf,
    policy: Arc<GuardPolicy>,
    bridge_token: String,
    workspace_handler: WorkspaceHandler,
    workdir: Arc<RwLock<Option<PathBuf>>>,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl MitmProxy {
    /// Start the proxy with a pre-approved host list and an optional `config.toml` path used
    /// to hot-reload `[guard].allow_hosts` and `[guard].allow_tcp`.
    pub async fn start(
        ca_cert_path: PathBuf,
        allow_hosts: &[String],
        config_path: Option<PathBuf>,
    ) -> Result<Self> {
        Self::start_with_tcp(ca_cert_path, allow_hosts, &[], config_path).await
    }

    /// Start the proxy with both `[guard].allow_hosts` and `[guard].allow_tcp`.
    pub async fn start_with_tcp(
        ca_cert_path: PathBuf,
        allow_hosts: &[String],
        allow_tcp: &[String],
        config_path: Option<PathBuf>,
    ) -> Result<Self> {
        Self::start_with_options(
            ca_cert_path,
            GuardPolicy::new_with_tcp(allow_hosts, allow_tcp, config_path),
            Vec::new(),
        )
        .await
    }

    /// Start the proxy, optionally trusting extra upstream root CAs (used by offline tests).
    pub async fn start_with_options(
        ca_cert_path: PathBuf,
        policy: GuardPolicy,
        extra_upstream_roots: Vec<CertificateDer<'static>>,
    ) -> Result<Self> {
        install_crypto_provider();
        let ca = Arc::new(CertAuthority::generate()?);
        ca.write_public_cert(&ca_cert_path)
            .with_context(|| format!("write public CA cert to {}", ca_cert_path.display()))?;

        let mut root_store = RootCertStore::empty();
        root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        for cert in extra_upstream_roots {
            root_store.add(cert)?;
        }
        let mut upstream_tls = ClientConfig::builder()
            .with_root_certificates(root_store)
            .with_no_client_auth();
        upstream_tls.alpn_protocols = vec![b"http/1.1".to_vec()];

        let policy = Arc::new(policy);
        let bridge_token = generate_bridge_token();
        let workspace_handler: WorkspaceHandler = Arc::new(Mutex::new(None));
        let workdir = Arc::new(RwLock::new(None));
        let state = Arc::new(ProxyState {
            ca,
            upstream_tls: Arc::new(upstream_tls),
            policy: Arc::clone(&policy),
            bridge_token: bridge_token.clone(),
            workspace_handler: Arc::clone(&workspace_handler),
            workdir: Arc::clone(&workdir),
        });

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => break,
                    accepted = listener.accept() => {
                        let Ok((stream, _peer)) = accepted else { continue };
                        let st = Arc::clone(&state);
                        tokio::spawn(async move {
                            let io = TokioIo::new(stream);
                            let svc = service_fn(move |req| {
                                let st = Arc::clone(&st);
                                async move { handle_proxy_request(st, req).await }
                            });
                            let _ = server_http1::Builder::new()
                                .preserve_header_case(true)
                                .title_case_headers(true)
                                .serve_connection(io, svc)
                                .with_upgrades()
                                .await;
                        });
                    }
                }
            }
        });

        Ok(Self {
            addr,
            ca_cert_path,
            policy,
            bridge_token,
            workspace_handler,
            workdir,
            shutdown_tx: Some(shutdown_tx),
        })
    }

    /// Record the workspace this proxy serves (enables `POST /__zoe/send`).
    pub fn set_workdir(&self, workdir: PathBuf) {
        *self.workdir.write().unwrap_or_else(|e| e.into_inner()) = Some(workdir);
    }

    /// Attach the interactive session that services `POST /__zoe/workspace` requests.
    pub fn set_workspace_handler(&self, tx: mpsc::Sender<WorkspaceBridgeCall>) {
        *self
            .workspace_handler
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(tx);
    }

    pub fn port(&self) -> u16 {
        self.addr.port()
    }

    pub fn bridge_token(&self) -> &str {
        &self.bridge_token
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn ca_cert_path(&self) -> &Path {
        &self.ca_cert_path
    }

    pub fn allow_session(&self, host: &str) -> bool {
        self.policy.allow_session(host)
    }

    pub fn allow_tcp_session(&self, target: &str) -> Option<String> {
        self.policy.allow_tcp_session(target)
    }

    pub fn allowed_hosts(&self) -> Vec<String> {
        self.policy.allowed_hosts()
    }

    pub fn allowed_tcp(&self) -> Vec<String> {
        self.policy.allowed_tcp()
    }
}

impl Drop for MitmProxy {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let _ = fs::remove_file(&self.ca_cert_path);
    }
}

fn install_crypto_provider() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}

async fn handle_proxy_request(
    state: Arc<ProxyState>,
    req: Request<Incoming>,
) -> std::result::Result<Response<Full<Bytes>>, hyper::Error> {
    if req.method() == Method::CONNECT {
        let Some(authority) = req.uri().authority().cloned() else {
            return Ok(text_response(StatusCode::BAD_REQUEST, "missing CONNECT authority\n"));
        };
        let host = authority.host().to_string();
        let port = authority.port_u16().unwrap_or(443);

        // Pre-approved raw TCP endpoints (e.g. trusted SSH servers in `[guard].allow_tcp`)
        // bypass TLS MITM and get a direct bidirectional TCP tunnel.
        if state.policy.is_tcp_allowed(&host, port) {
            let dial_host = host
                .trim_start_matches('[')
                .trim_end_matches(']')
                .to_string();
            let mut upstream = match TcpStream::connect((dial_host.as_str(), port)).await {
                Ok(s) => s,
                Err(e) => {
                    return Ok(text_response(
                        StatusCode::BAD_GATEWAY,
                        format!("[zoe-guard] TCP connect to {host}:{port} failed: {e}\n"),
                    ));
                }
            };
            tokio::spawn(async move {
                if let Ok(upgraded) = hyper::upgrade::on(req).await {
                    let mut client = TokioIo::new(upgraded);
                    let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
                }
            });
            return Ok(Response::builder()
                .status(StatusCode::OK)
                .body(Full::new(Bytes::new()))
                .unwrap());
        }

        // Standard SSH ports fail fast with 403 when not in `[guard].allow_tcp` so `ssh`
        // surfaces a clear `[zoe-guard]` error instead of an opaque TLS handshake failure.
        if matches!(port, 22 | 2222) {
            return Ok(text_response(
                StatusCode::FORBIDDEN,
                blocked_tcp_message(&host, port),
            ));
        }

        let st = Arc::clone(&state);

        tokio::spawn(async move {
            if let Ok(upgraded) = hyper::upgrade::on(req).await {
                if let Err(e) = serve_mitm_tunnel(st, upgraded, host, port).await {
                    let _ = e;
                }
            }
        });

        return Ok(Response::builder()
            .status(StatusCode::OK)
            .body(Full::new(Bytes::new()))
            .unwrap());
    }

    // Localhost-only review bridge: origin-form `POST /__zoe/review` authenticated by per-process
    // `ZOE_BRIDGE_TOKEN` so sandboxed agents can request a tool-free review without secret access.
    if req.uri().authority().is_none() && req.uri().path() == REVIEW_BRIDGE_PATH {
        return Ok(handle_review_bridge(state, req).await);
    }
    if req.uri().authority().is_none() && req.uri().path() == WORKSPACE_BRIDGE_PATH {
        return Ok(handle_workspace_bridge(state, req).await);
    }
    if req.uri().authority().is_none() && req.uri().path() == SEND_BRIDGE_PATH {
        return Ok(handle_send_bridge(state, req).await);
    }

    // Plain HTTP proxy request: http://host[:port]/path
    let uri = req.uri().clone();
    let Some(authority) = uri.authority() else {
        return Ok(text_response(StatusCode::BAD_REQUEST, "expected absolute URI\n"));
    };
    let host = authority.host().to_string();
    let port = authority.port_u16().unwrap_or(80);
    let path = uri
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/".to_string());

    Ok(guard_and_forward(state, "http", host, port, path, req).await)
}

/// Shared `/__zoe/*` bridge gate: POST only, valid `X-Zoe-Token`, body <= 256 KiB.
async fn read_bridge_body(
    state: &ProxyState,
    req: Request<Incoming>,
    tag: &str,
) -> std::result::Result<Vec<u8>, Response<Full<Bytes>>> {
    if req.method() != Method::POST {
        return Err(text_response(
            StatusCode::METHOD_NOT_ALLOWED,
            format!("[{tag}] expected POST\n"),
        ));
    }
    let provided = req
        .headers()
        .get(BRIDGE_TOKEN_HEADER)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if provided.is_empty() || provided != state.bridge_token {
        return Err(text_response(
            StatusCode::FORBIDDEN,
            format!("[{tag}] invalid or missing X-Zoe-Token\n"),
        ));
    }

    let mut body_bytes = Vec::new();
    let mut incoming = req.into_body();
    let read_res = tokio::time::timeout(BRIDGE_BODY_TIMEOUT, async {
        while let Some(frame_res) = incoming.frame().await {
            let Ok(frame) = frame_res else {
                return Err(text_response(
                    StatusCode::BAD_REQUEST,
                    format!("[{tag}] failed to read request body\n"),
                ));
            };
            if let Some(data) = frame.data_ref() {
                if body_bytes.len().saturating_add(data.len()) > MAX_REVIEW_BRIDGE_BODY {
                    return Err(text_response(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        format!("[{tag}] request body exceeds 256 KiB limit\n"),
                    ));
                }
                body_bytes.extend_from_slice(data);
            }
        }
        Ok(body_bytes)
    })
    .await;
    match read_res {
        Ok(res) => res,
        Err(_) => Err(text_response(
            StatusCode::REQUEST_TIMEOUT,
            format!("[{tag}] timed out reading request body\n"),
        )),
    }
}

fn json_response<T: serde::Serialize>(value: &T) -> Response<Full<Bytes>> {
    let json = serde_json::to_vec(value).unwrap_or_default();
    Response::builder()
        .status(StatusCode::OK)
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(json)))
        .unwrap()
}

async fn handle_workspace_bridge(
    state: Arc<ProxyState>,
    req: Request<Incoming>,
) -> Response<Full<Bytes>> {
    let body_bytes = match read_bridge_body(&state, req, "zoe-workspace").await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let parsed: WorkspaceBridgeRequest = match serde_json::from_slice(&body_bytes) {
        Ok(r) => r,
        Err(e) => {
            return text_response(
                StatusCode::BAD_REQUEST,
                format!("[zoe-workspace] invalid JSON body: {e}\n"),
            );
        }
    };
    let handler = state
        .workspace_handler
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let Some(handler) = handler else {
        return text_response(
            StatusCode::BAD_REQUEST,
            "[zoe-workspace] no interactive zoe session attached to handle workspace move\n",
        );
    };
    let (reply, reply_rx) = oneshot::channel();
    match handler.try_send(WorkspaceBridgeCall { req: parsed, reply }) {
        Ok(()) => {}
        Err(mpsc::error::TrySendError::Full(_)) => {
            return text_response(
                StatusCode::TOO_MANY_REQUESTS,
                "[zoe-workspace] another workspace request is already queued\n",
            );
        }
        Err(mpsc::error::TrySendError::Closed(_)) => {
            return text_response(
                StatusCode::BAD_REQUEST,
                "[zoe-workspace] no interactive zoe session attached to handle workspace move\n",
            );
        }
    }
    match tokio::time::timeout(WORKSPACE_BRIDGE_TIMEOUT, reply_rx).await {
        Ok(Ok(Ok(resp))) => json_response(&resp),
        Ok(Ok(Err(msg))) => text_response(
            StatusCode::BAD_REQUEST,
            format!("[zoe-workspace] {}\n", msg.trim_end()),
        ),
        Ok(Err(_)) => text_response(
            StatusCode::BAD_REQUEST,
            "[zoe-workspace] interactive zoe session dropped the request\n",
        ),
        Err(_) => text_response(
            StatusCode::GATEWAY_TIMEOUT,
            "[zoe-workspace] timed out waiting for the interactive zoe session\n",
        ),
    }
}

async fn handle_send_bridge(
    state: Arc<ProxyState>,
    req: Request<Incoming>,
) -> Response<Full<Bytes>> {
    let body_bytes = match read_bridge_body(&state, req, "zoe-send").await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let parsed: SendBridgeRequest = match serde_json::from_slice(&body_bytes) {
        Ok(r) => r,
        Err(e) => {
            return text_response(
                StatusCode::BAD_REQUEST,
                format!("[zoe-send] invalid JSON body: {e}\n"),
            );
        }
    };
    let Some(workdir) = state
        .workdir
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
    else {
        return text_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "[zoe-send] this zoe proxy has no workspace attached\n",
        );
    };
    // Re-read config on every call so operator edits to `[events.peers]` apply immediately.
    let cfg = match crate::config::load_file_config(state.policy.config_path.as_deref()) {
        Ok(c) => c,
        Err(e) => {
            return text_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("[zoe-send] failed to load config: {e:#}\n"),
            );
        }
    };
    // Sandboxed senders may only reach operator-allowlisted peers, never arbitrary paths.
    let Some((peer, target_dir)) = cfg.events.resolve_peer(&parsed.target) else {
        return text_response(
            StatusCode::FORBIDDEN,
            format!(
                "[zoe-send] `{}` is not a configured peer. Ask the operator to add it under \
                 [events.peers] in ~/.config/zoe/config.toml (e.g. `name = \"/path/to/workspace\"`).\n",
                parsed.target.trim()
            ),
        );
    };
    let target_dir = match fs::canonicalize(&target_dir) {
        Ok(p) if p.is_dir() => p,
        _ => {
            return text_response(
                StatusCode::BAD_REQUEST,
                format!(
                    "[zoe-send] peer `{peer}` directory {} does not exist\n",
                    target_dir.display()
                ),
            );
        }
    };
    let own = fs::canonicalize(&workdir).unwrap_or_else(|_| workdir.clone());
    if target_dir == own && !parsed.allow_self {
        return text_response(
            StatusCode::BAD_REQUEST,
            "[zoe-send] refused: target is the current workspace (pass --self to override)\n",
        );
    }
    let from = parsed
        .from
        .filter(|f| !f.trim().is_empty())
        .unwrap_or_else(|| {
            own.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "zoe".into())
        });
    if parsed.hop == Some(0) {
        return text_response(
            StatusCode::BAD_REQUEST,
            "[zoe-send] refused: hop must be >= 1\n",
        );
    }
    // The operator-owned `[events].default_max_hops` is a hard ceiling for sandboxed callers:
    // they may tighten the loop guard but never disable (0) or raise it.
    let ceiling = cfg.events.default_max_hops;
    let max_hops = if ceiling > 0 {
        if parsed.max_hops == Some(0) {
            return text_response(
                StatusCode::BAD_REQUEST,
                "[zoe-send] refused: max_hops cannot be 0\n",
            );
        }
        parsed.max_hops.map_or(ceiling, |m| m.min(ceiling))
    } else {
        parsed.max_hops.unwrap_or(0)
    };
    let event = crate::inbox::InboxEvent {
        from,
        reply_to: parsed.reply_to.filter(|r| !r.trim().is_empty()),
        correlation: parsed.correlation.filter(|c| !c.trim().is_empty()),
        hop: parsed.hop.unwrap_or(1),
        max_hops,
        ts_unix_ms: crate::inbox::now_unix_ms(),
        body: parsed.body,
    };
    let dir = target_dir.clone();
    let res = tokio::task::spawn_blocking(move || crate::inbox::enqueue(&dir, &event)).await;
    match res {
        Ok(Ok(_)) => json_response(&SendBridgeResponse {
            ok: true,
            peer,
            target: target_dir.display().to_string(),
        }),
        Ok(Err(e)) => text_response(StatusCode::BAD_REQUEST, format!("[zoe-send] {e:#}\n")),
        Err(e) => text_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("[zoe-send] enqueue task failed: {e}\n"),
        ),
    }
}

async fn handle_review_bridge(
    state: Arc<ProxyState>,
    req: Request<Incoming>,
) -> Response<Full<Bytes>> {
    let body_bytes = match read_bridge_body(&state, req, "zoe-review").await {
        Ok(b) => b,
        Err(resp) => return resp,
    };

    let parsed: ReviewBridgeRequest = match serde_json::from_slice(&body_bytes) {
        Ok(r) => r,
        Err(e) => {
            return text_response(
                StatusCode::BAD_REQUEST,
                format!("[zoe-review] invalid JSON body: {e}\n"),
            );
        }
    };
    if parsed.payload.trim().is_empty() {
        return text_response(
            StatusCode::BAD_REQUEST,
            "[zoe-review] empty review payload\n",
        );
    }

    match crate::agent::run_configured_review(
        parsed.profile.as_deref(),
        &parsed.payload,
        parsed.context.as_deref(),
    )
    .await
    {
        Ok((reviewer, review)) => {
            json_response(&ReviewBridgeResponse { reviewer, review })
        }
        Err(e) => text_response(StatusCode::BAD_GATEWAY, format!("[zoe-review] {e}\n")),
    }
}

async fn serve_mitm_tunnel(
    state: Arc<ProxyState>,
    upgraded: hyper::upgrade::Upgraded,
    host: String,
    port: u16,
) -> Result<()> {
    let server_cfg = state.ca.server_config_for_host(&host)?;
    let acceptor = TlsAcceptor::from(server_cfg);
    let tls_stream = acceptor.accept(TokioIo::new(upgraded)).await?;

    let io = TokioIo::new(tls_stream);
    let host_arc = Arc::new(host);
    let svc = service_fn(move |req: Request<Incoming>| {
        let st = Arc::clone(&state);
        let h = Arc::clone(&host_arc);
        async move {
            let path = req
                .uri()
                .path_and_query()
                .map(|pq| pq.as_str().to_string())
                .unwrap_or_else(|| "/".to_string());
            Ok::<_, hyper::Error>(
                guard_and_forward(st, "https", (*h).clone(), port, path, req).await,
            )
        }
    });

    server_http1::Builder::new()
        .preserve_header_case(true)
        .serve_connection(io, svc)
        .await?;
    Ok(())
}

async fn guard_and_forward(
    state: Arc<ProxyState>,
    scheme: &str,
    host: String,
    port: u16,
    path: String,
    req: Request<Incoming>,
) -> Response<Full<Bytes>> {
    let method = req.method().clone();
    let headers = req.headers().clone();

    let body_bytes = match req.into_body().collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return text_response(
                StatusCode::BAD_GATEWAY,
                format!("[zoe-guard] failed reading request body: {e}\n"),
            );
        }
    };

    if !is_safe_readonly(&method, &path) && !state.policy.is_allowed(&host) {
        return text_response(
            StatusCode::FORBIDDEN,
            blocked_message(method.as_str(), &display_url(scheme, &host, port, &path)),
        );
    }

    match forward_upstream(&state, scheme, &host, port, &path, method, headers, body_bytes).await {
        Ok(resp) => resp,
        Err(e) => text_response(
            StatusCode::BAD_GATEWAY,
            format!("[zoe-guard] upstream error for {scheme}://{host}:{port}{path}: {e}\n"),
        ),
    }
}

#[allow(clippy::too_many_arguments)]
async fn forward_upstream(
    state: &ProxyState,
    scheme: &str,
    host: &str,
    port: u16,
    path: &str,
    method: Method,
    headers: http::HeaderMap,
    body: Bytes,
) -> Result<Response<Full<Bytes>>> {
    let tcp = TcpStream::connect((host, port))
        .await
        .with_context(|| format!("connect {host}:{port}"))?;

    let target_uri: Uri = path.parse().unwrap_or_else(|_| Uri::from_static("/"));
    let mut builder = Request::builder().method(method).uri(target_uri);
    for (name, val) in &headers {
        // Strip hop-by-hop proxy headers.
        if name.as_str().eq_ignore_ascii_case("proxy-connection")
            || name.as_str().eq_ignore_ascii_case("proxy-authorization")
        {
            continue;
        }
        builder = builder.header(name, val);
    }
    if !headers.contains_key(http::header::HOST) {
        let host_hdr = if (scheme == "https" && port == 443) || (scheme == "http" && port == 80) {
            host.to_string()
        } else {
            format!("{host}:{port}")
        };
        builder = builder.header(http::header::HOST, host_hdr);
    }
    let out_req = builder.body(Full::new(body))?;

    let resp = if scheme == "https" {
        let connector = TlsConnector::from(Arc::clone(&state.upstream_tls));
        let server_name = ServerName::try_from(host.to_string())
            .map_err(|_| anyhow!("invalid TLS server name: {host}"))?;
        let tls = connector.connect(server_name, tcp).await?;
        let (mut sender, conn) = client_http1::handshake(TokioIo::new(tls)).await?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        sender.send_request(out_req).await?
    } else {
        let (mut sender, conn) = client_http1::handshake(TokioIo::new(tcp)).await?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        sender.send_request(out_req).await?
    };

    let (parts, incoming) = resp.into_parts();
    let resp_bytes = incoming.collect().await?.to_bytes();
    Ok(Response::from_parts(parts, Full::new(resp_bytes)))
}

fn text_response(status: StatusCode, msg: impl Into<String>) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .header(http::header::CONTENT_TYPE, "text/plain; charset=utf-8")
        .body(Full::new(Bytes::from(msg.into())))
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn classify_readonly_vs_irreversible() {
        assert!(is_safe_readonly(&Method::GET, "/anything"));
        assert!(is_safe_readonly(&Method::HEAD, "/anything"));
        assert!(is_safe_readonly(&Method::OPTIONS, "/anything"));
        assert!(is_safe_readonly(&Method::POST, "/org/repo.git/git-upload-pack"));
        assert!(!is_safe_readonly(&Method::POST, "/org/repo.git/git-receive-pack"));
        assert!(!is_safe_readonly(&Method::POST, "/api/v1/deploy"));
        assert!(!is_safe_readonly(&Method::PUT, "/bucket/object"));
        assert!(!is_safe_readonly(&Method::PATCH, "/issues/1"));
        assert!(!is_safe_readonly(&Method::DELETE, "/repos/x/y"));
    }

    #[test]
    fn ca_generates_and_caches_leaf_certs() {
        let ca = CertAuthority::generate().unwrap();
        assert!(ca.cert_pem().contains("BEGIN CERTIFICATE"));
        let c1 = ca.server_config_for_host("example.com").unwrap();
        let c2 = ca.server_config_for_host("EXAMPLE.COM").unwrap();
        assert!(Arc::ptr_eq(&c1, &c2));
    }

    #[test]
    fn cert_cache_is_bounded_and_evicts_least_recently_used() {
        let ca = CertAuthority::generate().unwrap();
        let keep = ca.server_config_for_host("keep.example").unwrap();
        for i in 0..MAX_CERT_CACHE_ENTRIES + 4 {
            ca.server_config_for_host(&format!("h{i}.example")).unwrap();
            // Touching `keep` makes it the most recently used host every round.
            assert!(Arc::ptr_eq(&keep, &ca.server_config_for_host("KEEP.example").unwrap()));
            assert!(ca.cache.read().unwrap().len() <= MAX_CERT_CACHE_ENTRIES);
        }
        let map = ca.cache.read().unwrap();
        assert_eq!(map.len(), MAX_CERT_CACHE_ENTRIES);
        assert!(map.contains_key("keep.example"), "recently touched host survives");
        for i in 0..5 {
            assert!(!map.contains_key(&format!("h{i}.example")), "oldest untouched h{i} evicted");
        }
        assert!(map.contains_key(&format!("h{}.example", MAX_CERT_CACHE_ENTRIES + 3)));
    }

    #[test]
    fn guard_policy_hot_reloads_allow_hosts_from_config() {
        let tmp = TempDir::new().unwrap();
        let cfg = tmp.path().join("config.toml");
        let policy = GuardPolicy::new(&["API.Example.com ".into()], Some(cfg.clone()));
        assert!(policy.is_allowed("api.example.com"));
        // Missing config file stays fail-closed.
        assert!(!policy.is_allowed("hooks.example.com"));

        std::fs::write(&cfg, "[guard]\nallow_hosts = [\"Hooks.Example.com\"]\n").unwrap();
        assert!(policy.is_allowed("hooks.example.com"));
        assert!(policy.is_allowed("api.example.com"), "startup hosts are kept");
        assert!(!policy.is_allowed("evil.example.com"));

        // Malformed config never opens the guard.
        std::fs::write(&cfg, "[guard\nallow_hosts = [\"evil.example.com\"]").unwrap();
        assert!(!policy.is_allowed("evil.example.com"));
        assert!(!GuardPolicy::new(&[], None).is_allowed("hooks.example.com"));
    }

    #[test]
    fn blocked_message_is_actionable() {
        assert_eq!(
            blocked_message("POST", &display_url("https", "x.io", 443, "/api")),
            "[zoe-guard] Blocked irreversible outbound request: POST https://x.io/api \
             (host not in [guard].allow_hosts in ~/.config/zoe/config.toml)\n"
        );
        assert_eq!(display_url("http", "h", 8080, "/p"), "http://h:8080/p");
    }

    /// Full offline TLS-to-TLS MITM test:
    /// Client -> HTTPS CONNECT -> Zoe MITM Proxy -> Upstream HTTPS server
    /// Verifies GET and git-upload-pack pass, POST / git-receive-pack fail fast with 403,
    /// and a host added to `config.toml` at runtime is allowed without restarting the proxy.
    #[tokio::test]
    async fn mitm_https_allows_get_and_blocks_post_with_hot_reload() {
        install_crypto_provider();
        let tmp = TempDir::new().unwrap();

        // 1. Spin up a real local upstream HTTPS server on 127.0.0.1
        let upstream_ca = CertAuthority::generate().unwrap();
        let upstream_tls_cfg = upstream_ca.server_config_for_host("127.0.0.1").unwrap();
        let upstream_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_port = upstream_listener.local_addr().unwrap().port();

        tokio::spawn(async move {
            let acceptor = TlsAcceptor::from(upstream_tls_cfg);
            loop {
                let Ok((tcp, _)) = upstream_listener.accept().await else { break };
                let acc = acceptor.clone();
                tokio::spawn(async move {
                    if let Ok(tls) = acc.accept(tcp).await {
                        let svc = service_fn(|req: Request<Incoming>| async move {
                            let msg = format!("upstream-ok {} {}", req.method(), req.uri().path());
                            Ok::<_, hyper::Error>(Response::new(Full::new(Bytes::from(msg))))
                        });
                        let _ = server_http1::Builder::new()
                            .serve_connection(TokioIo::new(tls), svc)
                            .await;
                    }
                });
            }
        });

        // 2. Start Zoe MITM Proxy with an empty allow list and a hot-reloadable config path.
        let cfg_path = tmp.path().join("config.toml");
        let ca_path = tmp.path().join("zoe-ca.pem");
        let proxy = MitmProxy::start_with_options(
            ca_path.clone(),
            GuardPolicy::new(&[], Some(cfg_path.clone())),
            vec![upstream_ca.cert_der()],
        )
        .await
        .unwrap();

        // Helper: perform HTTPS request through proxy via `curl` (async so tokio tasks keep running!)
        let proxy_port = proxy.port();
        let run_curl = |method: &'static str, path: &'static str, data: Option<&'static str>| {
            let ca = ca_path.clone();
            async move {
                let mut cmd = tokio::process::Command::new("curl");
                cmd.env_remove("NO_PROXY")
                    .env_remove("no_proxy")
                    .arg("-sS")
                    .arg("--max-time")
                    .arg("5")
                    .arg("--noproxy")
                    .arg("")
                    .arg("-w")
                    .arg("\n%{http_code}")
                    .arg("-X")
                    .arg(method)
                    .arg("--proxy")
                    .arg(format!("http://127.0.0.1:{proxy_port}"))
                    .arg("--cacert")
                    .arg(&ca);
                if let Some(d) = data {
                    cmd.arg("-d").arg(d);
                }
                cmd.arg(format!("https://127.0.0.1:{upstream_port}{path}"));
                let out = cmd.output().await.expect("curl must exist on macOS");
                assert!(
                    out.status.success(),
                    "curl failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                String::from_utf8_lossy(&out.stdout).into_owned()
            }
        };

        // GET -> passes transparently.
        let get_res = run_curl("GET", "/docs/index.html", None).await;
        assert!(get_res.contains("upstream-ok GET /docs/index.html"), "got: {get_res}");
        assert!(get_res.trim_end().ends_with("200"));

        // POST /git-upload-pack (git fetch) -> passes transparently.
        let fetch_res = run_curl("POST", "/repo.git/git-upload-pack", Some("want")).await;
        assert!(fetch_res.contains("upstream-ok POST /repo.git/git-upload-pack"));

        // POST /api/mutate -> fails fast with an actionable 403 (no prompt, no upstream hit).
        let post_deny = run_curl("POST", "/api/mutate", Some("secret=1")).await;
        assert!(
            post_deny.contains(&format!(
                "[zoe-guard] Blocked irreversible outbound request: POST https://127.0.0.1:{upstream_port}/api/mutate"
            )),
            "got: {post_deny}"
        );
        assert!(post_deny.contains("[guard].allow_hosts"));
        assert!(!post_deny.contains("upstream-ok"));
        assert!(post_deny.trim_end().ends_with("403"));

        // git push -> blocked too.
        let push_deny = run_curl("POST", "/repo.git/git-receive-pack", Some("packdata")).await;
        assert!(push_deny.trim_end().ends_with("403"), "got: {push_deny}");

        // Operator adds the host to config.toml -> allowed on the next request, no restart.
        std::fs::write(&cfg_path, "[guard]\nallow_hosts = [\"127.0.0.1\"]\n").unwrap();
        let push_ok = run_curl("POST", "/repo.git/git-receive-pack", Some("packdata")).await;
        assert!(push_ok.contains("upstream-ok POST /repo.git/git-receive-pack"), "got: {push_ok}");
        assert!(push_ok.trim_end().ends_with("200"));
        let del_ok = run_curl("DELETE", "/api/item/1", None).await;
        assert!(del_ok.trim_end().ends_with("200"), "got: {del_ok}");
    }

    #[tokio::test]
    async fn connect_raw_tcp_blocks_unlisted_ssh_and_tunnels_allowed_target() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // Start a local dummy TCP echo server simulating an SSH server banner + echo.
        let echo_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let echo_port = echo_listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            while let Ok((mut s, _)) = echo_listener.accept().await {
                tokio::spawn(async move {
                    let _ = s.write_all(b"SSH-2.0-zoe-test\r\n").await;
                    let mut buf = [0u8; 64];
                    if let Ok(n) = s.read(&mut buf).await
                        && n > 0
                    {
                        let _ = s.write_all(&buf[..n]).await;
                    }
                });
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let cfg_path = dir.path().join("config.toml");
        let ca_path = dir.path().join("ca.pem");
        let proxy = MitmProxy::start_with_tcp(ca_path, &[], &[], Some(cfg_path.clone()))
            .await
            .unwrap();
        let proxy_addr = proxy.addr();

        // 1. Unlisted SSH port 22 fails fast with 403 and actionable [zoe-guard] message.
        {
            let mut stream = TcpStream::connect(proxy_addr).await.unwrap();
            stream
                .write_all(b"CONNECT github.com:22 HTTP/1.1\r\nHost: github.com:22\r\n\r\n")
                .await
                .unwrap();
            let mut resp = vec![0u8; 1024];
            let n = stream.read(&mut resp).await.unwrap();
            let text = String::from_utf8_lossy(&resp[..n]);
            assert!(text.starts_with("HTTP/1.1 403"), "got: {text}");
            assert!(text.contains("[guard].allow_tcp"), "got: {text}");
        }

        // 2. Allow the echo server via session-only allow_tcp_session -> raw TCP tunnel works.
        let target = format!("127.0.0.1:{echo_port}");
        assert_eq!(proxy.allow_tcp_session(&target).as_deref(), Some(target.as_str()));
        {
            let mut stream = TcpStream::connect(proxy_addr).await.unwrap();
            let req = format!("CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n");
            stream.write_all(req.as_bytes()).await.unwrap();

            // Read HTTP 200 response header (plus any immediately pipelined SSH banner).
            let mut buf = Vec::new();
            let mut chunk = [0u8; 256];
            let header_end = loop {
                let n = stream.read(&mut chunk).await.unwrap();
                assert!(n > 0, "unexpected EOF before CONNECT 200");
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
            };
            let hdr = String::from_utf8_lossy(&buf[..header_end]);
            assert!(hdr.starts_with("HTTP/1.1 200"), "got: {hdr}");

            let mut banner = buf[header_end..].to_vec();
            while !banner.ends_with(b"\n") {
                let n = stream.read(&mut chunk).await.unwrap();
                assert!(n > 0);
                banner.extend_from_slice(&chunk[..n]);
            }
            assert_eq!(String::from_utf8_lossy(&banner), "SSH-2.0-zoe-test\r\n");

            stream.write_all(b"ping").await.unwrap();
            let mut pong = [0u8; 4];
            stream.read_exact(&mut pong).await.unwrap();
            assert_eq!(&pong, b"ping");
        }
    }

    #[tokio::test]
    async fn review_bridge_enforces_method_token_and_validation() {
        let dir = tempfile::tempdir().unwrap();
        let ca_path = dir.path().join("ca.pem");
        let proxy = MitmProxy::start(ca_path, &[], None).await.unwrap();
        let url = format!("http://127.0.0.1:{}{REVIEW_BRIDGE_PATH}", proxy.port());
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        // 1. GET -> 405 Method Not Allowed
        let r = client.get(&url).send().await.unwrap();
        assert_eq!(r.status(), StatusCode::METHOD_NOT_ALLOWED);

        // 2. Missing token -> 403 Forbidden
        let r = client
            .post(&url)
            .body(r#"{"payload":"diff"}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::FORBIDDEN);

        // 3. Wrong token -> 403 Forbidden
        let r = client
            .post(&url)
            .header(BRIDGE_TOKEN_HEADER, "wrong-token")
            .body(r#"{"payload":"diff"}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::FORBIDDEN);

        // 4. Valid token + empty payload -> 400 Bad Request
        let r = client
            .post(&url)
            .header(BRIDGE_TOKEN_HEADER, proxy.bridge_token())
            .body(r#"{"payload":"   "}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);

        // 5. Oversized payload -> 413 Payload Too Large
        let huge = "a".repeat(MAX_REVIEW_BRIDGE_BODY + 64);
        let r = client
            .post(&url)
            .header(BRIDGE_TOKEN_HEADER, proxy.bridge_token())
            .body(huge)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn workspace_bridge_enforces_token_and_forwards_to_handler() {
        let dir = tempfile::tempdir().unwrap();
        let proxy = MitmProxy::start(dir.path().join("ca.pem"), &[], None).await.unwrap();
        let url = format!("http://127.0.0.1:{}{WORKSPACE_BRIDGE_PATH}", proxy.port());
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let body = r#"{"action":"switch","target":"../other"}"#;

        // Missing / wrong token -> 403.
        let r = client.post(&url).body(body).send().await.unwrap();
        assert_eq!(r.status(), StatusCode::FORBIDDEN);
        let r = client
            .post(&url)
            .header(BRIDGE_TOKEN_HEADER, "wrong-token")
            .body(body)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::FORBIDDEN);

        // Valid token, no handler attached -> 400.
        let r = client
            .post(&url)
            .header(BRIDGE_TOKEN_HEADER, proxy.bridge_token())
            .body(body)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
        assert!(r.text().await.unwrap().contains("no interactive zoe session"));

        // Attached handler: accept a switch, refuse a rename.
        let (tx, mut rx) = mpsc::channel::<WorkspaceBridgeCall>(4);
        proxy.set_workspace_handler(tx);
        tokio::spawn(async move {
            while let Some(call) = rx.recv().await {
                let res = match call.req.action {
                    crate::workspace::WorkspaceAction::Switch => Ok(WorkspaceBridgeResponse {
                        ok: true,
                        new_workdir: format!("/resolved/{}", call.req.target),
                        message: "switching".into(),
                    }),
                    crate::workspace::WorkspaceAction::Rename => Err("nope".to_string()),
                };
                let _ = call.reply.send(res);
            }
        });
        let r = client
            .post(&url)
            .header(BRIDGE_TOKEN_HEADER, proxy.bridge_token())
            .body(body)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let resp: WorkspaceBridgeResponse = r.json().await.unwrap();
        assert!(resp.ok);
        assert_eq!(resp.new_workdir, "/resolved/../other");
        assert_eq!(resp.message, "switching");

        let r = client
            .post(&url)
            .header(BRIDGE_TOKEN_HEADER, proxy.bridge_token())
            .body(r#"{"action":"rename","target":"x"}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
        assert_eq!(r.text().await.unwrap(), "[zoe-workspace] nope\n");
    }

    #[tokio::test]
    async fn send_bridge_enforces_token_allowlist_self_guard_and_loop_guard() {
        let dir = tempfile::tempdir().unwrap();
        let own = dir.path().join("own");
        let peer = dir.path().join("peer");
        let stranger = dir.path().join("stranger");
        for d in [&own, &peer, &stranger] {
            fs::create_dir(d).unwrap();
        }
        let cfg_path = dir.path().join("config.toml");
        fs::write(
            &cfg_path,
            format!(
                "[events]\ndefault_max_hops = 2\n[events.peers]\npeer = {:?}\nme = {:?}\n",
                peer.to_string_lossy(),
                own.to_string_lossy()
            ),
        )
        .unwrap();
        let proxy = MitmProxy::start(dir.path().join("ca.pem"), &[], Some(cfg_path))
            .await
            .unwrap();
        let url = format!("http://127.0.0.1:{}{SEND_BRIDGE_PATH}", proxy.port());
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let post = |token: &str, body: serde_json::Value| {
            client
                .post(&url)
                .header(BRIDGE_TOKEN_HEADER, token.to_string())
                .json(&body)
                .send()
        };
        let token = proxy.bridge_token().to_string();

        // Wrong token -> 403.
        let r = post("wrong-token", serde_json::json!({"target":"peer","body":"hi"})).await.unwrap();
        assert_eq!(r.status(), StatusCode::FORBIDDEN);

        // No workspace attached yet -> 503.
        let r = post(&token, serde_json::json!({"target":"peer","body":"hi"})).await.unwrap();
        assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE);
        proxy.set_workdir(own.clone());

        // Unconfigured peer name or path -> 403, nothing delivered.
        for target in ["nobody", stranger.to_str().unwrap()] {
            let r = post(&token, serde_json::json!({"target":target,"body":"hi"})).await.unwrap();
            assert_eq!(r.status(), StatusCode::FORBIDDEN, "{target}");
            assert!(r.text().await.unwrap().contains("[events.peers]"));
        }
        assert_eq!(crate::inbox::pending_count(&stranger), 0);

        // Valid peer -> 200 and the event is on disk with defaults applied.
        let r = post(
            &token,
            serde_json::json!({"target":"peer","body":"fixed","correlation":"gitea:x#1"}),
        )
        .await
        .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let resp: SendBridgeResponse = r.json().await.unwrap();
        assert!(resp.ok);
        assert_eq!(resp.peer, "peer");
        let pending = crate::inbox::list_pending(&peer);
        assert_eq!(pending.len(), 1);
        let ev = &pending[0].1;
        assert_eq!((ev.from.as_str(), ev.body.as_str()), ("own", "fixed"));
        assert_eq!((ev.hop, ev.max_hops), (1, 2));
        assert_eq!(ev.correlation.as_deref(), Some("gitea:x#1"));

        // Self-send (by allowlisted name or path) is refused unless `allow_self`.
        for target in ["me", own.to_str().unwrap()] {
            let r = post(&token, serde_json::json!({"target":target,"body":"loop"})).await.unwrap();
            assert_eq!(r.status(), StatusCode::BAD_REQUEST, "{target}");
            assert!(r.text().await.unwrap().contains("current workspace"));
        }
        assert_eq!(crate::inbox::pending_count(&own), 0);
        let r = post(&token, serde_json::json!({"target":"me","body":"loop","allow_self":true}))
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        assert_eq!(crate::inbox::pending_count(&own), 1);

        // Loop guard: hop beyond max_hops (configured default 2) -> 400.
        let r = post(&token, serde_json::json!({"target":"peer","body":"x","hop":3})).await.unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
        assert!(r.text().await.unwrap().contains("loop guard"));
        assert_eq!(crate::inbox::pending_count(&peer), 1);
    }

    #[tokio::test]
    async fn send_bridge_max_hops_is_capped_by_operator_ceiling() {
        let dir = tempfile::tempdir().unwrap();
        let own = dir.path().join("own");
        let peer = dir.path().join("peer");
        for d in [&own, &peer] {
            fs::create_dir(d).unwrap();
        }
        let cfg_path = dir.path().join("config.toml");
        fs::write(
            &cfg_path,
            format!(
                "[events]\ndefault_max_hops = 3\n[events.peers]\npeer = {:?}\n",
                peer.to_string_lossy()
            ),
        )
        .unwrap();
        let proxy = MitmProxy::start(dir.path().join("ca.pem"), &[], Some(cfg_path))
            .await
            .unwrap();
        proxy.set_workdir(own.clone());
        let url = format!("http://127.0.0.1:{}{SEND_BRIDGE_PATH}", proxy.port());
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let token = proxy.bridge_token().to_string();
        let post = |body: serde_json::Value| {
            client
                .post(&url)
                .header(BRIDGE_TOKEN_HEADER, token.clone())
                .json(&body)
                .send()
        };

        // A sandboxed caller cannot disable the loop guard.
        let r = post(serde_json::json!({"target":"peer","body":"x","max_hops":0})).await.unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
        assert!(r.text().await.unwrap().contains("max_hops cannot be 0"));

        // hop 0 is refused.
        let r = post(serde_json::json!({"target":"peer","body":"x","hop":0})).await.unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);

        // Raising max_hops above the ceiling is clamped to 3, so hop 4 trips the loop guard.
        let r = post(serde_json::json!({"target":"peer","body":"x","max_hops":99,"hop":4}))
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
        assert!(r.text().await.unwrap().contains("max_hops 3"));
        assert_eq!(crate::inbox::pending_count(&peer), 0);

        // Within the ceiling: delivered with the clamped value; lower values are kept.
        let r = post(serde_json::json!({"target":"peer","body":"x","max_hops":99,"hop":3}))
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let r = post(serde_json::json!({"target":"peer","body":"y","max_hops":2})).await.unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let mut hops: Vec<_> = crate::inbox::list_pending(&peer)
            .into_iter()
            .map(|(_, e)| (e.hop, e.max_hops))
            .collect();
        hops.sort();
        assert_eq!(hops, [(1, 2), (3, 3)]);
    }

    #[test]
    fn cert_authority_emits_aki_and_server_auth_extensions() {
        // DER-encoded OIDs required by OpenSSL 3.x / Python 3.13+ VERIFY_X509_STRICT:
        // - 2.5.29.35 (Authority Key Identifier)
        // - 2.5.29.14 (Subject Key Identifier)
        // - 1.3.6.1.5.5.7.3.1 (id-kp-serverAuth)
        const OID_AKI: &[u8] = &[0x06, 0x03, 0x55, 0x1d, 0x23];
        const OID_SKI: &[u8] = &[0x06, 0x03, 0x55, 0x1d, 0x0e];
        const OID_SERVER_AUTH: &[u8] = &[0x06, 0x08, 0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01];

        let ca = CertAuthority::generate().unwrap();
        let ca_der = ca.cert_der();
        assert!(
            ca_der.as_ref().windows(OID_SKI.len()).any(|w| w == OID_SKI),
            "CA cert must include Subject Key Identifier"
        );
        assert!(
            ca_der.as_ref().windows(OID_AKI.len()).any(|w| w == OID_AKI),
            "CA cert must include Authority Key Identifier"
        );

        let (leaf_cert, _leaf_key) = ca.sign_leaf("api.github.com").unwrap();
        let leaf_der = leaf_cert.der();
        assert!(
            leaf_der.as_ref().windows(OID_AKI.len()).any(|w| w == OID_AKI),
            "leaf cert must include Authority Key Identifier"
        );
        assert!(
            leaf_der
                .as_ref()
                .windows(OID_SERVER_AUTH.len())
                .any(|w| w == OID_SERVER_AUTH),
            "leaf cert must include serverAuth Extended Key Usage"
        );
    }
}
