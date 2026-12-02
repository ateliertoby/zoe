use anyhow::{Context, Result, anyhow};
use bytes::Bytes;
use http::{Method, Request, Response, StatusCode, Uri};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::client::conn::http1 as client_http1;
use hyper::server::conn::http1 as server_http1;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use rcgen::{BasicConstraints, Certificate, CertificateParams, DnType, IsCa, KeyPair, KeyUsagePurpose};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName};
use rustls::{ClientConfig, RootCertStore, ServerConfig};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
use tokio_rustls::{TlsAcceptor, TlsConnector};

/// Metadata about an intercepted irreversible outbound HTTP(S) request.
#[derive(Debug, Clone)]
pub struct OutboundRequest {
    pub scheme: String,
    pub method: String,
    pub host: String,
    pub port: u16,
    pub path: String,
    pub content_type: Option<String>,
    pub body_len: usize,
    pub body_preview: String,
    pub is_git_push: bool,
}

impl OutboundRequest {
    pub fn display_url(&self) -> String {
        let default_port = (self.scheme == "https" && self.port == 443)
            || (self.scheme == "http" && self.port == 80);
        if default_port {
            format!("{}://{}{}", self.scheme, self.host, self.path)
        } else {
            format!("{}://{}:{}{}", self.scheme, self.host, self.port, self.path)
        }
    }
}

/// Operator decision when an irreversible outbound request is intercepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    AllowOnce,
    AllowHostSession,
    Deny,
}

/// Callback invoked whenever an irreversible outbound request arrives.
pub type ApprovalCallback =
    Arc<dyn Fn(OutboundRequest) -> std::pin::Pin<Box<dyn std::future::Future<Output = Decision> + Send>> + Send + Sync>;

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

/// Ephemeral in-memory Certificate Authority.
/// Private key NEVER touches disk; only the public cert PEM is written for child env vars.
pub struct CertAuthority {
    ca_cert: Certificate,
    ca_key: KeyPair,
    ca_der: CertificateDer<'static>,
    ca_pem: String,
    cache: RwLock<HashMap<String, Arc<ServerConfig>>>,
}

impl CertAuthority {
    pub fn generate() -> Result<Self> {
        install_crypto_provider();
        let mut params = CertificateParams::default();
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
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

    pub fn server_config_for_host(&self, host: &str) -> Result<Arc<ServerConfig>> {
        let key = host.to_ascii_lowercase();
        if let Some(existing) = self.cache.read().unwrap().get(&key) {
            return Ok(Arc::clone(existing));
        }

        let mut leaf_params = CertificateParams::new(vec![host.to_string()])?;
        leaf_params
            .distinguished_name
            .push(DnType::CommonName, host);
        let leaf_key = KeyPair::generate()?;
        let leaf_cert = leaf_params.signed_by(&leaf_key, &self.ca_cert, &self.ca_key)?;

        let cert_chain = vec![leaf_cert.der().clone(), self.ca_der.clone()];
        let priv_key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(leaf_key.serialize_der()));

        let mut cfg = ServerConfig::builder()
            .with_no_client_auth()
            .with_single_cert(cert_chain, priv_key)?;
        cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
        let arc = Arc::new(cfg);

        self.cache.write().unwrap().insert(key, Arc::clone(&arc));
        Ok(arc)
    }
}

struct ProxyState {
    ca: Arc<CertAuthority>,
    upstream_tls: Arc<ClientConfig>,
    approver: ApprovalCallback,
    session_allowed_hosts: RwLock<HashSet<String>>,
}

/// Running handle for Law 3 (Local MITM HTTP/HTTPS Irreversible Guard).
pub struct MitmProxy {
    addr: SocketAddr,
    ca_cert_path: PathBuf,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl MitmProxy {
    pub async fn start(ca_cert_path: PathBuf, approver: ApprovalCallback) -> Result<Self> {
        Self::start_with_options(ca_cert_path, approver, &[], Vec::new()).await
    }

    pub async fn start_with_allow_hosts(
        ca_cert_path: PathBuf,
        approver: ApprovalCallback,
        allow_hosts: &[String],
    ) -> Result<Self> {
        Self::start_with_options(ca_cert_path, approver, allow_hosts, Vec::new()).await
    }

    /// Start the proxy, optionally trusting extra upstream root CAs (used by offline tests).
    pub async fn start_with_extra_roots(
        ca_cert_path: PathBuf,
        approver: ApprovalCallback,
        extra_upstream_roots: Vec<CertificateDer<'static>>,
    ) -> Result<Self> {
        Self::start_with_options(ca_cert_path, approver, &[], extra_upstream_roots).await
    }

    pub async fn start_with_options(
        ca_cert_path: PathBuf,
        approver: ApprovalCallback,
        allow_hosts: &[String],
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

        let allowed: HashSet<String> = allow_hosts
            .iter()
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect();

        let state = Arc::new(ProxyState {
            ca,
            upstream_tls: Arc::new(upstream_tls),
            approver,
            session_allowed_hosts: RwLock::new(allowed),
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
            shutdown_tx: Some(shutdown_tx),
        })
    }

    pub fn port(&self) -> u16 {
        self.addr.port()
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn ca_cert_path(&self) -> &Path {
        &self.ca_cert_path
    }
}

impl Drop for MitmProxy {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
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

    if !is_safe_readonly(&method, &path) {
        let host_key = host.to_ascii_lowercase();
        let already_allowed = state
            .session_allowed_hosts
            .read()
            .unwrap()
            .contains(&host_key);

        if !already_allowed {
            let preview_slice = &body_bytes[..body_bytes.len().min(512)];
            let body_preview = match std::str::from_utf8(preview_slice) {
                Ok(s) => s.to_string(),
                Err(_) => format!("<binary {} bytes>", body_bytes.len()),
            };
            let is_git_push = method == Method::POST
                && path
                    .split('?')
                    .next()
                    .unwrap_or(&path)
                    .ends_with("/git-receive-pack");

            let info = OutboundRequest {
                scheme: scheme.to_string(),
                method: method.as_str().to_string(),
                host: host.clone(),
                port,
                path: path.clone(),
                content_type: headers
                    .get(http::header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .map(|s| s.to_string()),
                body_len: body_bytes.len(),
                body_preview,
                is_git_push,
            };

            match (state.approver)(info.clone()).await {
                Decision::AllowOnce => {}
                Decision::AllowHostSession => {
                    state.session_allowed_hosts.write().unwrap().insert(host_key);
                }
                Decision::Deny => {
                    return text_response(
                        StatusCode::FORBIDDEN,
                        format!(
                            "[zoe-guard] Blocked irreversible request: {} {} (denied by operator)\n",
                            info.method,
                            info.display_url()
                        ),
                    );
                }
            }
        }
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

/// Interactive `/dev/tty` approver for CLI usage (works even if child stdin/stdout are piped).
pub fn terminal_approver() -> ApprovalCallback {
    Arc::new(|req: OutboundRequest| {
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                use std::io::{BufRead, BufReader, Write};
                let tag = if req.is_git_push { "GIT PUSH" } else { &req.method };
                eprintln!("\n┌─ [zoe-guard] Irreversible outbound request intercepted ─");
                eprintln!("│  {tag} {}", req.display_url());
                if let Some(ct) = &req.content_type {
                    eprintln!("│  Content-Type: {ct} ({} bytes)", req.body_len);
                } else if req.body_len > 0 {
                    eprintln!("│  Body: {} bytes", req.body_len);
                }
                if !req.body_preview.is_empty() {
                    let single = req.body_preview.replace('\n', " ");
                    let capped = if single.len() > 160 {
                        format!("{}...", &single[..160])
                    } else {
                        single
                    };
                    eprintln!("│  Payload: {capped}");
                }
                eprint!("└─ [a] allow once  [s] allow host this session  [d] deny > ");
                let _ = std::io::stderr().flush();

                let mut line = String::new();
                if let Ok(tty) = fs::File::open("/dev/tty") {
                    let mut reader = BufReader::new(tty);
                    let _ = reader.read_line(&mut line);
                } else {
                    let _ = std::io::stdin().read_line(&mut line);
                }
                match line.trim().to_ascii_lowercase().as_str() {
                    "a" | "y" | "yes" => Decision::AllowOnce,
                    "s" => Decision::AllowHostSession,
                    _ => Decision::Deny,
                }
            })
            .await
            .unwrap_or(Decision::Deny)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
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

    /// Full offline TLS-to-TLS MITM test:
    /// Client -> HTTPS CONNECT -> Zoe MITM Proxy -> Upstream HTTPS server
    /// Verifies GET auto-passes, POST is intercepted & denied/allowed by callback,
    /// and git-upload-pack passes while git-receive-pack is intercepted.
    #[tokio::test]
    async fn mitm_https_allows_get_and_guards_post() {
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

        // 2. Start Zoe MITM Proxy that denies first POST, allows second POST
        let intercepted = Arc::new(AtomicUsize::new(0));
        let intercepted_clone = Arc::clone(&intercepted);
        let approver: ApprovalCallback = Arc::new(move |req: OutboundRequest| {
            let cnt = intercepted_clone.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                assert_eq!(req.method, "POST");
                if cnt == 0 { Decision::Deny } else { Decision::AllowOnce }
            })
        });

        let ca_path = tmp.path().join("zoe-ca.pem");
        let proxy = MitmProxy::start_with_extra_roots(
            ca_path.clone(),
            approver,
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

        // GET -> auto-allowed (0 interceptions)
        let get_res = run_curl("GET", "/docs/index.html", None).await;
        assert!(get_res.contains("upstream-ok GET /docs/index.html"), "got: {get_res}");
        assert!(get_res.trim_end().ends_with("200"));
        assert_eq!(intercepted.load(Ordering::SeqCst), 0);

        // POST /git-upload-pack (git fetch) -> auto-allowed (0 interceptions)
        let fetch_res = run_curl("POST", "/repo.git/git-upload-pack", Some("want")).await;
        assert!(fetch_res.contains("upstream-ok POST /repo.git/git-upload-pack"));
        assert_eq!(intercepted.load(Ordering::SeqCst), 0);

        // POST /api/mutate -> intercepted #1 -> DENIED (403)
        let post_deny = run_curl("POST", "/api/mutate", Some("secret=1")).await;
        assert!(post_deny.contains("[zoe-guard] Blocked irreversible request"), "got: {post_deny}");
        assert!(post_deny.trim_end().ends_with("403"));
        assert_eq!(intercepted.load(Ordering::SeqCst), 1);

        // POST /repo.git/git-receive-pack (git push) -> intercepted #2 -> ALLOWED (200)
        let push_ok = run_curl("POST", "/repo.git/git-receive-pack", Some("packdata")).await;
        assert!(push_ok.contains("upstream-ok POST /repo.git/git-receive-pack"), "got: {push_ok}");
        assert!(push_ok.trim_end().ends_with("200"));
        assert_eq!(intercepted.load(Ordering::SeqCst), 2);
    }
}
