//! Production asynchronous network daemon (`tachibana serve`) built on Tokio, Axum,
//! Tower-HTTP, and optional native Rustls TLS.
//!
//! Serves:
//! - Authenticated Web SPA + Login Gate (`GET /`, `/themes.css`, `/assets/*`)
//! - Session & Bearer Auth (`/api/auth/me`, `/api/auth/login`, `/api/auth/token-login`, `/api/auth/logout`)
//! - Unified Bus API (`/api/call`, `/api/v1/call`, `/api/cancel`, `/api/v1/cancel`, `/api/events`, `/api/v1/events`)
//!   with optional `"node"` multi-node cluster routing
//! - Streamable HTTP MCP endpoint (`POST /mcp`, `GET /mcp`) with Bearer auth, RBAC, and artifact resources
//! - Operational probes (`GET /healthz`, `GET /readyz`, `GET /api/v1/info`)

use crate::auth::{ct_eq, Principal, Role};
use crate::bus::{self, Caller};
use crate::mcp;
use crate::ops::{self, Ctx};
use crate::web::assets::{self, Assets};
use anyhow::{anyhow, Context, Result};
use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, Path, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, Request, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::{broadcast, mpsc, watch, OwnedSemaphorePermit, Semaphore};
use tokio_stream::wrappers::ReceiverStream;
use tower_http::compression::CompressionLayer;
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;

pub const SESSION_COOKIE: &str = "tachibana_session";
pub const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_SSE_STREAMS: usize = 128;
const MAX_SSE_PER_PRINCIPAL: usize = 16;
const MAX_TLS_CONNS: usize = 512;
const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const EVENT_BROADCAST_CAP: usize = 4096;

#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub bind: SocketAddr,
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    pub trust_proxy: bool,
    pub allow_origins: Vec<String>,
    pub assets: Option<PathBuf>,
    pub selftest: bool,
}

impl Default for ServeOptions {
    fn default() -> Self {
        Self {
            bind: SocketAddr::from(([127, 0, 0, 1], crate::web::DEFAULT_PORT)),
            tls_cert: None,
            tls_key: None,
            trust_proxy: false,
            allow_origins: Vec::new(),
            assets: None,
            selftest: false,
        }
    }
}

struct AppState {
    ctx: Arc<Ctx>,
    assets: Assets,
    themes_css: String,
    tls_enabled: bool,
    trust_proxy: bool,
    allow_origins: Vec<String>,
    shutdown_tx: watch::Sender<bool>,
    stopping: AtomicBool,
    event_tx: broadcast::Sender<bus::Event>,
    sse_global: Arc<Semaphore>,
    sse_per_principal: Mutex<HashMap<String, usize>>,
}

impl AppState {
    fn new(
        ctx: Arc<Ctx>,
        assets: Assets,
        tls_enabled: bool,
        options: &ServeOptions,
        shutdown_tx: watch::Sender<bool>,
    ) -> Arc<Self> {
        let (event_tx, _) = broadcast::channel(EVENT_BROADCAST_CAP);
        let state = Arc::new(Self {
            ctx,
            assets,
            themes_css: assets::themes_css(),
            tls_enabled,
            trust_proxy: options.trust_proxy,
            allow_origins: options.allow_origins.clone(),
            shutdown_tx,
            stopping: AtomicBool::new(false),
            event_tx,
            sse_global: Arc::new(Semaphore::new(MAX_SSE_STREAMS)),
            sse_per_principal: Mutex::new(HashMap::new()),
        });
        spawn_event_bridge(&state);
        state
    }
}

/// Spawns a single shared background thread that pumps synchronous `Bus` events into the
/// async `tokio::sync::broadcast` channel, replacing per-subscriber OS threads.
fn spawn_event_bridge(state: &Arc<AppState>) {
    let st = state.clone();
    let _ = std::thread::Builder::new()
        .name("sse-bus-bridge".into())
        .spawn(move || {
            let mut sub = st.ctx.bus.subscribe(None, &[]);
            while !st.stopping.load(Ordering::Relaxed) {
                if let Some(ev) = sub.next(Duration::from_millis(250)) {
                    let _ = st.event_tx.send(ev);
                }
            }
        });
}

struct SseGuard {
    _permit: OwnedSemaphorePermit,
    state: Arc<AppState>,
    principal_id: String,
}

impl Drop for SseGuard {
    fn drop(&mut self) {
        let mut counts = self.state.sse_per_principal.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(n) = counts.get_mut(&self.principal_id) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                counts.remove(&self.principal_id);
            }
        }
    }
}

pub struct RunningServer {
    pub addr: SocketAddr,
    pub tls: bool,
    shutdown_tx: watch::Sender<bool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl RunningServer {
    pub fn base_url(&self) -> String {
        let scheme = if self.tls { "https" } else { "http" };
        format!("{scheme}://{}", self.addr)
    }

    pub fn stop(&mut self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Starts `tachibana serve` in a background Tokio runtime (used by tests and embedded callers).
pub fn spawn_background(ctx: Arc<Ctx>, options: ServeOptions) -> Result<RunningServer> {
    let assets = Assets::open(options.assets.as_deref(), options.selftest)?;
    let tls = options.tls_cert.is_some() && options.tls_key.is_some();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<SocketAddr>>();

    let state = AppState::new(ctx, assets, tls, &options, shutdown_tx.clone());

    let join = std::thread::Builder::new()
        .name("tachibana-serve".into())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
                Ok(rt) => rt,
                Err(e) => {
                    let _ = ready_tx.send(Err(anyhow!("building tokio runtime: {e}")));
                    return;
                }
            };
            rt.block_on(async move {
                if let Err(e) = serve_async(state, options, shutdown_rx, Some(ready_tx)).await {
                    tracing::error!("tachibana serve exited with error: {e:#}");
                }
            });
        })?;

    let addr = ready_rx
        .recv()
        .map_err(|_| anyhow!("server thread exited before binding"))??;
    Ok(RunningServer { addr, tls, shutdown_tx, join: Some(join) })
}

/// Runs `tachibana serve` blocking until Ctrl-C / SIGTERM / admin `/api/quit`.
pub fn serve_blocking(
    ctx: Arc<Ctx>,
    options: ServeOptions,
    on_ready: impl FnOnce(SocketAddr, bool) + Send + 'static,
) -> Result<()> {
    let assets = Assets::open(options.assets.as_deref(), options.selftest)?;
    let tls = options.tls_cert.is_some() && options.tls_key.is_some();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let state = AppState::new(ctx.clone(), assets, tls, &options, shutdown_tx.clone());

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("building tokio runtime")?;

    rt.block_on(async move {
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<SocketAddr>>();
        let sig_tx = shutdown_tx.clone();
        tokio::spawn(async move {
            let _ = tokio::signal::ctrl_c().await;
            let _ = sig_tx.send(true);
        });
        let notify = std::thread::spawn(move || {
            if let Ok(Ok(addr)) = ready_rx.recv() {
                on_ready(addr, tls);
            }
        });
        let res = serve_async(state, options, shutdown_rx, Some(ready_tx)).await;
        let _ = notify.join();
        ctx.shutdown();
        res
    })
}

async fn serve_async(
    state: Arc<AppState>,
    options: ServeOptions,
    mut shutdown_rx: watch::Receiver<bool>,
    ready_tx: Option<std::sync::mpsc::Sender<Result<SocketAddr>>>,
) -> Result<()> {
    let listener = match TcpListener::bind(options.bind).await {
        Ok(l) => l,
        Err(e) => {
            let err = anyhow!("cannot bind {}: {e}", options.bind);
            if let Some(tx) = ready_tx {
                let _ = tx.send(Err(anyhow!("{err}")));
            }
            return Err(err);
        }
    };
    let local_addr = listener.local_addr()?;
    let scheme = if state.tls_enabled { "https" } else { "http" };
    let local_url = if local_addr.ip().is_unspecified() {
        format!("{scheme}://127.0.0.1:{}", local_addr.port())
    } else {
        format!("{scheme}://{local_addr}")
    };
    state.ctx.cluster.set_local_url(local_url.as_str());
    let router = build_router(state.clone());

    if let (Some(cert_path), Some(key_path)) = (&options.tls_cert, &options.tls_key) {
        let acceptor = build_tls_acceptor(cert_path, key_path)?;
        if let Some(tx) = ready_tx {
            let _ = tx.send(Ok(local_addr));
        }
        serve_tls(listener, acceptor, router, &mut shutdown_rx).await?;
    } else {
        if let Some(tx) = ready_tx {
            let _ = tx.send(Ok(local_addr));
        }
        axum::serve(listener, router.into_make_service_with_connect_info::<SocketAddr>())
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.wait_for(|v| *v).await;
            })
            .await
            .context("axum serve error")?;
    }
    state.stopping.store(true, Ordering::SeqCst);
    Ok(())
}

fn build_tls_acceptor(cert_path: &PathBuf, key_path: &PathBuf) -> Result<tokio_rustls::TlsAcceptor> {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    let cert_file = std::fs::File::open(cert_path)
        .with_context(|| format!("opening TLS cert {}", cert_path.display()))?;
    let mut cert_reader = std::io::BufReader::new(cert_file);
    let certs: Vec<_> = rustls_pemfile::certs(&mut cert_reader)
        .collect::<std::io::Result<Vec<_>>>()
        .context("reading TLS certificates")?;
    if certs.is_empty() {
        return Err(anyhow!("no certificates found in {}", cert_path.display()));
    }
    let key_file = std::fs::File::open(key_path)
        .with_context(|| format!("opening TLS key {}", key_path.display()))?;
    let mut key_reader = std::io::BufReader::new(key_file);
    let key = rustls_pemfile::private_key(&mut key_reader)
        .context("reading TLS private key")?
        .ok_or_else(|| anyhow!("no private key found in {}", key_path.display()))?;
    let mut cfg = rustls::ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .context("configuring rustls ServerConfig")?;
    cfg.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(tokio_rustls::TlsAcceptor::from(Arc::new(cfg)))
}

async fn serve_tls(
    listener: TcpListener,
    acceptor: tokio_rustls::TlsAcceptor,
    router: Router,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<()> {
    use hyper_util::rt::{TokioExecutor, TokioIo};
    use hyper_util::server::conn::auto::Builder;
    use hyper_util::service::TowerToHyperService;

    let conn_limit = Arc::new(Semaphore::new(MAX_TLS_CONNS));

    loop {
        tokio::select! {
            _ = shutdown_rx.wait_for(|v| *v) => break,
            accept = listener.accept() => {
                let Ok((stream, peer_addr)) = accept else { continue };
                let Ok(permit) = conn_limit.clone().try_acquire_owned() else {
                    tracing::warn!("TLS connection cap ({MAX_TLS_CONNS}) reached; dropping {peer_addr}");
                    drop(stream);
                    continue;
                };
                let acceptor = acceptor.clone();
                let app = router.clone();
                tokio::spawn(async move {
                    let _permit = permit;
                    let tls_stream = match tokio::time::timeout(TLS_HANDSHAKE_TIMEOUT, acceptor.accept(stream)).await {
                        Ok(Ok(s)) => s,
                        Ok(Err(_)) | Err(_) => return,
                    };
                    let io = TokioIo::new(tls_stream);
                    let svc = tower::service_fn(move |mut req: Request<hyper::body::Incoming>| {
                        req.extensions_mut().insert(ConnectInfo(peer_addr));
                        let app = app.clone();
                        async move {
                            let req = req.map(Body::new);
                            tower::ServiceExt::oneshot(app, req).await
                        }
                    });
                    let _ = Builder::new(TokioExecutor::new())
                        .serve_connection(io, TowerToHyperService::new(svc))
                        .await;
                });
            }
        }
    }
    Ok(())
}

fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        // Operational probes
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/api/v1/info", get(server_info))
        // Web SPA & theme assets (Login Gate renders inside SPA)
        .route("/", get(index_html))
        .route("/themes.css", get(themes_css))
        .route("/assets/{name}", get(asset_file))
        .route("/favicon.ico", get(favicon_ico))
        // Authentication routes
        .route("/api/auth/me", get(auth_me))
        .route("/api/auth/login", post(auth_login))
        .route("/api/auth/token-login", post(auth_token_login))
        .route("/api/auth/logout", post(auth_logout))
        // Bus API (both /api/* for SPA and /api/v1/* for networked CLI/TUI/Cluster clients)
        .route("/api/call", post(api_call))
        .route("/api/v1/call", post(api_call))
        .route("/api/cancel", post(api_cancel))
        .route("/api/v1/cancel", post(api_cancel))
        .route("/api/events", get(api_events))
        .route("/api/v1/events", get(api_events))
        .route("/api/quit", post(api_quit))
        // Streamable HTTP MCP endpoint
        .route("/mcp", post(mcp_post).get(mcp_get))
        .layer(middleware::from_fn_with_state(state.clone(), security_headers_middleware))
        .layer(RequestBodyLimitLayer::new(MAX_BODY_BYTES))
        .layer(CompressionLayer::new())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

// ---- security headers & CORS middleware ----------------------------------------------------

async fn security_headers_middleware(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let origin = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let is_options = req.method() == Method::OPTIONS;
    let allowed_origin = origin
        .as_deref()
        .filter(|o| state.allow_origins.iter().any(|a| a == "*" || a == o))
        .map(str::to_string);

    if is_options {
        if let Some(o) = allowed_origin {
            let mut resp = StatusCode::NO_CONTENT.into_response();
            let h = resp.headers_mut();
            if let Ok(v) = HeaderValue::from_str(&o) {
                h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, v);
            }
            h.insert(header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("GET, POST, OPTIONS"));
            h.insert(
                header::ACCESS_CONTROL_ALLOW_HEADERS,
                HeaderValue::from_static("Authorization, Content-Type, X-Tachibana-Token, X-Tachibana-Client"),
            );
            h.insert(header::ACCESS_CONTROL_ALLOW_CREDENTIALS, HeaderValue::from_static("true"));
            return resp;
        }
        return StatusCode::METHOD_NOT_ALLOWED.into_response();
    }

    let mut resp = next.run(req).await;
    let h = resp.headers_mut();
    if !h.contains_key(header::CONTENT_SECURITY_POLICY) {
        h.insert(
            header::CONTENT_SECURITY_POLICY,
            HeaderValue::from_static("default-src 'none'; script-src 'self'; style-src 'self'; style-src-elem 'self'; style-src-attr 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"),
        );
    }
    h.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    h.insert(header::REFERRER_POLICY, HeaderValue::from_static("no-referrer"));
    h.insert("cross-origin-resource-policy", HeaderValue::from_static("same-origin"));
    h.insert("cross-origin-opener-policy", HeaderValue::from_static("same-origin"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if state.tls_enabled {
        h.insert(
            header::STRICT_TRANSPORT_SECURITY,
            HeaderValue::from_static("max-age=31536000; includeSubDomains"),
        );
    }
    if let Some(o) = allowed_origin {
        if let Ok(v) = HeaderValue::from_str(&o) {
            h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, v);
            h.insert(header::ACCESS_CONTROL_ALLOW_CREDENTIALS, HeaderValue::from_static("true"));
        }
    }
    resp
}

// ---- auth extractors -----------------------------------------------------------------------

fn extract_cookie(headers: &HeaderMap, name: &str) -> Option<String> {
    let raw = headers.get(header::COOKIE)?.to_str().ok()?;
    for part in raw.split(';') {
        if let Some((k, v)) = part.trim().split_once('=') {
            if k.trim() == name {
                return Some(v.trim().to_string());
            }
        }
    }
    None
}

fn extract_bearer(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    raw.strip_prefix("Bearer ")
        .or_else(|| raw.strip_prefix("bearer "))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn client_ip(state: &AppState, headers: &HeaderMap, peer: SocketAddr) -> String {
    if state.trust_proxy {
        if let Some(xff) = headers.get("x-forwarded-for").and_then(|v| v.to_str().ok()) {
            // Take the rightmost non-empty IP (the entry appended by the trusted reverse proxy)
            // rather than the client-controlled leftmost entry so clients cannot spoof past
            // the login rate limiter.
            if let Some(rightmost) = xff.split(',').rev().map(str::trim).find(|s| !s.is_empty()) {
                return rightmost.to_string();
            }
        }
    }
    peer.ip().to_string()
}

fn is_https(state: &AppState, headers: &HeaderMap) -> bool {
    if state.tls_enabled {
        return true;
    }
    if state.trust_proxy {
        if let Some(proto) = headers.get("x-forwarded-proto").and_then(|v| v.to_str().ok()) {
            return proto.eq_ignore_ascii_case("https");
        }
    }
    false
}

struct AuthContext {
    principal: Principal,
    csrf_token: Option<String>,
    via_bearer: bool,
}

fn authenticate(
    state: &AppState,
    headers: &HeaderMap,
    require_csrf_for_cookie: bool,
) -> std::result::Result<AuthContext, (StatusCode, Json<Value>)> {
    // 1. Bearer API key (programmatic CLI, TUI, Cluster peers, Autonomous Agents / HTTP MCP)
    if let Some(token) = extract_bearer(headers) {
        return state
            .ctx
            .auth
            .authenticate_bearer(&token)
            .map(|principal| AuthContext { principal, csrf_token: None, via_bearer: true })
            .map_err(|e| {
                (
                    StatusCode::UNAUTHORIZED,
                    Json(json!({"ok": false, "error": {"kind": "unauthorized", "message": format!("{e:#}")}})),
                )
            });
    }

    // 2. Browser session cookie + CSRF header
    if let Some(cookie) = extract_cookie(headers, SESSION_COOKIE) {
        if let Some((principal, csrf)) = state.ctx.auth.lookup_session(&cookie) {
            if require_csrf_for_cookie {
                let got = headers
                    .get("x-tachibana-token")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("");
                if !ct_eq(got, &csrf) {
                    return Err((
                        StatusCode::FORBIDDEN,
                        Json(json!({"ok": false, "error": {"kind": "forbidden", "message": "missing or invalid X-Tachibana-Token CSRF header"}})),
                    ));
                }
            }
            return Ok(AuthContext { principal, csrf_token: Some(csrf), via_bearer: false });
        }
    }

    Err((
        StatusCode::UNAUTHORIZED,
        Json(json!({"ok": false, "error": {"kind": "unauthorized", "message": "authentication required"}})),
    ))
}

fn cookie_header(secret: &str, secure: bool, clear: bool) -> HeaderValue {
    let sec = if secure { "; Secure" } else { "" };
    let val = if clear {
        format!("{SESSION_COOKIE}=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0{sec}")
    } else {
        format!("{SESSION_COOKIE}={secret}; HttpOnly; SameSite=Strict; Path=/{sec}")
    };
    HeaderValue::from_str(&val).unwrap_or_else(|_| HeaderValue::from_static(""))
}

// ---- probes & assets -----------------------------------------------------------------------

async fn healthz() -> Json<Value> {
    Json(json!({"ok": true, "status": "healthy"}))
}

async fn readyz(State(state): State<Arc<AppState>>) -> Json<Value> {
    let (_, node_name, _) = state.ctx.cluster.local_identity();
    let models = state.ctx.entries().len();
    Json(json!({"ok": true, "status": "ready", "node": node_name, "models": models}))
}

async fn server_info(State(state): State<Arc<AppState>>) -> Json<Value> {
    let (node_id, node_name, tags) = state.ctx.cluster.local_identity();
    let pubkey = state.ctx.cluster.local_pubkey();
    Json(json!({
        "name": ops::TOOL_NAME,
        "version": ops::TOOL_VERSION,
        "mode": "auth",
        "tls": state.tls_enabled,
        "mcp_endpoint": "/mcp",
        "node": {"id": node_id, "name": node_name, "tags": tags, "pubkey": pubkey},
    }))
}

async fn index_html(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let csrf = extract_cookie(&headers, SESSION_COOKIE)
        .and_then(|c| state.ctx.auth.lookup_session(&c))
        .map(|(_, tok)| tok)
        .unwrap_or_default();
    let theme = state
        .ctx
        .read_settings(|s| s.text(crate::settings::key::THEME))
        .unwrap_or_default();
    let nonce = crate::web::assets::new_csp_nonce();
    let body = state.assets.index_with_nonce(&csrf, &theme, Some(&nonce));
    let csp = format!(
        "default-src 'none'; script-src 'self'; style-src 'self' 'nonce-{nonce}'; style-src-elem 'self' 'nonce-{nonce}'; style-src-attr 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    );
    let csp_val = HeaderValue::from_str(&csp).unwrap_or_else(|_| {
        HeaderValue::from_static("default-src 'none'; script-src 'self'; style-src 'self'; style-src-elem 'self'; style-src-attr 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
    });
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8")),
            (header::CONTENT_SECURITY_POLICY, csp_val),
        ],
        body,
    )
        .into_response()
}

async fn themes_css(State(state): State<Arc<AppState>>) -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, HeaderValue::from_static("text/css; charset=utf-8"))],
        state.themes_css.clone(),
    )
        .into_response()
}

async fn favicon_ico() -> StatusCode {
    StatusCode::NO_CONTENT
}

async fn asset_file(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(name): Path<String>,
) -> Response {
    let accept_gzip = headers
        .get_all(header::ACCEPT_ENCODING)
        .iter()
        .any(|v| assets::accepts_gzip(v.to_str().ok()));
    match state.assets.file_encoded(&name, accept_gzip) {
        Some(asset) => {
            let mut resp = (
                StatusCode::OK,
                [(header::CONTENT_TYPE, HeaderValue::from_static(asset.content_type))],
                asset.bytes,
            )
                .into_response();
            if asset.gzip {
                let h = resp.headers_mut();
                h.insert(header::CONTENT_ENCODING, HeaderValue::from_static("gzip"));
                h.insert(header::VARY, HeaderValue::from_static("Accept-Encoding"));
            }
            resp
        }
        None => (StatusCode::NOT_FOUND, "Not found").into_response(),
    }
}

// ---- auth routes ---------------------------------------------------------------------------

async fn auth_me(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let (node_id, node_name, tags) = state.ctx.cluster.local_identity();
    match authenticate(&state, &headers, false) {
        Ok(auth) => (
            StatusCode::OK,
            Json(json!({
                "authenticated": true,
                "mode": "auth",
                "csrf_token": auth.csrf_token,
                "principal": {
                    "id": auth.principal.id,
                    "name": auth.principal.name,
                    "role": auth.principal.role,
                    "auth_method": auth.principal.auth_method,
                },
                "node": {"id": node_id, "name": node_name, "tags": tags},
            })),
        )
            .into_response(),
        Err(_) => (
            StatusCode::UNAUTHORIZED,
            Json(json!({
                "authenticated": false,
                "mode": "auth",
                "node": {"id": node_id, "name": node_name, "tags": tags},
            })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct LoginReq {
    username: String,
    password: String,
}

async fn auth_login(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(req): Json<LoginReq>,
) -> Response {
    let ip = client_ip(&state, &headers, peer);
    let secure = is_https(&state, &headers);
    let (node_id, node_name, tags) = state.ctx.cluster.local_identity();
    let auth_mgr = state.ctx.auth.clone();
    let username = req.username;
    let password = req.password;
    let auth_res = match tokio::task::spawn_blocking(move || {
        auth_mgr.authenticate_password(&ip, &username, &password)
    })
    .await
    {
        Ok(res) => res,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"authenticated": false, "error": format!("auth worker error: {e}")})),
            )
                .into_response();
        }
    };
    match auth_res {
        Ok((secret, csrf, principal)) => {
            state.ctx.auth.record_audit(&principal, "web", "auth_login", true, None, None, Some(node_name.clone()));
            let mut resp = (
                StatusCode::OK,
                Json(json!({
                    "authenticated": true,
                    "mode": "auth",
                    "csrf_token": csrf,
                    "principal": {
                        "id": principal.id,
                        "name": principal.name,
                        "role": principal.role,
                        "auth_method": principal.auth_method,
                    },
                    "node": {"id": node_id, "name": node_name, "tags": tags},
                })),
            )
                .into_response();
            resp.headers_mut().insert(header::SET_COOKIE, cookie_header(&secret, secure, false));
            resp
        }
        Err(e) => {
            let msg = format!("{e:#}");
            let status = if msg.contains("too many") { StatusCode::TOO_MANY_REQUESTS } else { StatusCode::UNAUTHORIZED };
            (status, Json(json!({"authenticated": false, "error": msg}))).into_response()
        }
    }
}

#[derive(Deserialize)]
struct TokenLoginReq {
    token: String,
}

async fn auth_token_login(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(req): Json<TokenLoginReq>,
) -> Response {
    let ip = client_ip(&state, &headers, peer);
    let secure = is_https(&state, &headers);
    let (node_id, node_name, tags) = state.ctx.cluster.local_identity();
    match state.ctx.auth.login_with_bearer(&ip, &req.token) {
        Ok((secret, csrf, principal)) => {
            state.ctx.auth.record_audit(&principal, "web", "auth_token_login", true, None, None, Some(node_name.clone()));
            let mut resp = (
                StatusCode::OK,
                Json(json!({
                    "authenticated": true,
                    "mode": "auth",
                    "csrf_token": csrf,
                    "principal": {
                        "id": principal.id,
                        "name": principal.name,
                        "role": principal.role,
                        "auth_method": principal.auth_method,
                    },
                    "node": {"id": node_id, "name": node_name, "tags": tags},
                })),
            )
                .into_response();
            resp.headers_mut().insert(header::SET_COOKIE, cookie_header(&secret, secure, false));
            resp
        }
        Err(e) => {
            let msg = format!("{e:#}");
            let status = if msg.contains("too many") { StatusCode::TOO_MANY_REQUESTS } else { StatusCode::UNAUTHORIZED };
            (status, Json(json!({"authenticated": false, "error": msg}))).into_response()
        }
    }
}

async fn auth_logout(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let secure = is_https(&state, &headers);
    if let Some(cookie) = extract_cookie(&headers, SESSION_COOKIE) {
        state.ctx.auth.revoke_session(&cookie);
    }
    let mut resp = (StatusCode::OK, Json(json!({"ok": true}))).into_response();
    resp.headers_mut().insert(header::SET_COOKIE, cookie_header("", secure, true));
    resp
}

// ---- bus API routes ------------------------------------------------------------------------

#[derive(Deserialize)]
struct CallBody {
    op: String,
    #[serde(default)]
    arguments: Value,
    #[serde(default)]
    call_id: Option<String>,
    #[serde(default)]
    scope: Option<String>,
    /// Optional target cluster node (`"local"`, peer name/id, or `"auto"`).
    #[serde(default)]
    node: Option<String>,
}

async fn api_call(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<CallBody>,
) -> Response {
    let auth = match authenticate(&state, &headers, true) {
        Ok(a) => a,
        Err(err) => return err.into_response(),
    };
    let hop = match headers.get("x-tachibana-hop") {
        None => 0u8,
        Some(v) => match v.to_str().ok().and_then(|s| s.trim().parse::<u8>().ok()) {
            Some(h) => h,
            None => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"ok": false, "error": {"kind": "bad_args", "message": "invalid X-Tachibana-Hop header"}})),
                )
                    .into_response();
            }
        },
    };
    if hop >= crate::cluster::MAX_CLUSTER_HOPS {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": {"kind": "bad_args", "message": format!("cluster hop limit exceeded ({hop} >= {})", crate::cluster::MAX_CLUSTER_HOPS)}
            })),
        )
            .into_response();
    }
    let visited: Vec<String> = headers
        .get("x-tachibana-visited")
        .and_then(|v| v.to_str().ok())
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    if !visited.is_empty() {
        let (local_id, local_name, _) = state.ctx.cluster.local_identity();
        if visited.iter().any(|v| v == &local_name || v == &local_id) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": {"kind": "bad_args", "message": format!("cluster routing loop detected for node {local_name:?}")}
                })),
            )
                .into_response();
        }
    }
    let raw_client = headers
        .get("x-tachibana-client")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.trim().is_empty() && s.len() <= 64)
        .unwrap_or("client");
    // Bind client scope namespace to the authenticated principal so tenants cannot spoof each other
    let bound_client = format!("{}:{raw_client}", auth.principal.id);
    let interactive = !auth.via_bearer && auth.principal.role >= Role::Operator;
    let mut caller = Caller::new(if auth.via_bearer { "api" } else { "web" }, bound_client, interactive)
        .with_principal(auth.principal);
    if let Some(scope) = body.scope.filter(|s| !s.trim().is_empty()) {
        caller = caller.in_scope(scope);
    }
    let arguments = if body.arguments.is_null() { json!({}) } else { body.arguments };
    let op_name = body.op;
    let call_id = body.call_id;
    let target_node = body.node;
    let ctx = state.ctx.clone();

    let result = tokio::task::spawn_blocking(move || {
        crate::cluster::with_hop_guard(hop, visited, move || {
            if let Some(node) = target_node.as_deref().map(str::trim).filter(|n| !n.is_empty() && !ctx.cluster.is_local_name(n)) {
                ctx.cluster
                    .dispatch(&ctx, &caller, node, &op_name, arguments, 180)
                    .map(|(_, v)| v)
            } else {
                let cid = call_id.unwrap_or_else(|| ctx.bus.new_call_id(&caller.client));
                ctx.call(&caller, &cid, &op_name, arguments)
            }
        })
    })
    .await;

    match result {
        Ok(Ok(v)) => (StatusCode::OK, Json(json!({"ok": true, "result": v}))).into_response(),
        Ok(Err(e)) => {
            let status = if ops::is_forbidden(&e) { StatusCode::FORBIDDEN } else { StatusCode::OK };
            (status, Json(json!({"ok": false, "error": bus::error_json(&e)}))).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"ok": false, "error": {"kind": "failed", "message": format!("worker error: {e}")}})),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct CancelBody {
    call_id: String,
}

async fn api_cancel(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<CancelBody>,
) -> Response {
    let auth = match authenticate(&state, &headers, true) {
        Ok(a) => a,
        Err(err) => return err.into_response(),
    };
    match state.ctx.bus.cancel_for_principal(
        &body.call_id,
        &auth.principal.id,
        auth.principal.role == Role::Admin,
    ) {
        Ok(cancelled) => (StatusCode::OK, Json(json!({"ok": true, "cancelled": cancelled}))).into_response(),
        Err(msg) => (
            StatusCode::FORBIDDEN,
            Json(json!({"ok": false, "error": {"kind": "forbidden", "message": msg}})),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct EventsQuery {
    #[serde(default)]
    after: Option<u64>,
    #[serde(default)]
    topics: Option<String>,
}

fn format_sse_event(ev: &bus::Event) -> SseEvent {
    let payload = json!({"topic": ev.topic, "at_ms": ev.at_ms, "data": ev.data});
    SseEvent::default()
        .id(ev.seq.to_string())
        .event(ev.kind)
        .data(payload.to_string())
}

async fn api_events(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<EventsQuery>,
) -> Response {
    let auth = match authenticate(&state, &headers, false) {
        Ok(a) => a,
        Err(err) => return err.into_response(),
    };
    let permit = match state.sse_global.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"ok": false, "error": {"kind": "failed", "message": "server SSE stream capacity reached"}})),
            )
                .into_response();
        }
    };
    {
        let mut counts = state.sse_per_principal.lock().unwrap_or_else(|p| p.into_inner());
        let entry = counts.entry(auth.principal.id.clone()).or_insert(0);
        if *entry >= MAX_SSE_PER_PRINCIPAL {
            return (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({"ok": false, "error": {"kind": "failed", "message": "per-principal SSE stream limit reached"}})),
            )
                .into_response();
        }
        *entry += 1;
    }
    let guard = SseGuard {
        _permit: permit,
        state: state.clone(),
        principal_id: auth.principal.id.clone(),
    };
    let is_admin = auth.principal.role == Role::Admin;
    let principal_id = auth.principal.id;
    let topics: Vec<String> = q
        .topics
        .as_deref()
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();

    // Subscribe to the shared broadcast channel BEFORE draining historical replay so no
    // events published in between are missed.
    let mut bcast_rx = state.event_tx.subscribe();
    let replay: Vec<bus::Event> = if q.after.is_some() {
        let mut sub = state.ctx.bus.subscribe(q.after, &topics);
        let mut buf = Vec::new();
        while let Some(ev) = sub.next(Duration::ZERO) {
            if bus::event_visible_to(&ev, &principal_id, is_admin) {
                buf.push(ev);
            }
        }
        buf
    } else {
        Vec::new()
    };

    let (tx, rx) = mpsc::channel::<std::result::Result<SseEvent, Infallible>>(256);
    let mut shutdown_rx = state.shutdown_tx.subscribe();
    let check_state = state.clone();

    tokio::spawn(async move {
        let _guard = guard;
        let mut last_seq = 0u64;
        for ev in replay {
            last_seq = last_seq.max(ev.seq);
            if tx.send(Ok(format_sse_event(&ev))).await.is_err() {
                return;
            }
        }
        let mut recheck_tick = tokio::time::interval_at(
            tokio::time::Instant::now() + Duration::from_secs(2),
            Duration::from_secs(2),
        );
        recheck_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            if *shutdown_rx.borrow() {
                break;
            }
            tokio::select! {
                _ = tx.closed() => break,
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
                _ = recheck_tick.tick() => {
                    if check_state.ctx.auth.recheck_principal(&principal_id).is_none() {
                        break;
                    }
                }
                recv = bcast_rx.recv() => {
                    match recv {
                        Ok(ev) => {
                            let Some(fresh) = check_state.ctx.auth.recheck_principal(&principal_id) else {
                                break;
                            };
                            let is_admin = fresh.role == Role::Admin;
                            if ev.seq <= last_seq {
                                continue;
                            }
                            if !ev.is_gap() && !bus::topic_matches(&topics, &ev.topic) {
                                continue;
                            }
                            if !bus::event_visible_to(&ev, &principal_id, is_admin) {
                                continue;
                            }
                            last_seq = ev.seq;
                            if tx.send(Ok(format_sse_event(&ev))).await.is_err() {
                                break;
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(skipped)) => {
                            if check_state.ctx.auth.recheck_principal(&principal_id).is_none() {
                                break;
                            }
                            let gap = SseEvent::default()
                                .id(last_seq.to_string())
                                .event(bus::GAP_KIND)
                                .data(json!({"topic": bus::GAP_TOPIC, "at_ms": 0, "data": {"lagged": skipped}}).to_string());
                            if tx.send(Ok(gap)).await.is_err() {
                                break;
                            }
                        }
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
            }
        }
    });

    let stream = ReceiverStream::new(rx);
    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text("keepalive"))
        .into_response()
}

async fn api_quit(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let auth = match authenticate(&state, &headers, true) {
        Ok(a) => a,
        Err(err) => return err.into_response(),
    };
    if !auth.principal.role.can_satisfy(Role::Admin) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"ok": false, "error": {"kind": "forbidden", "message": "server shutdown requires role admin"}})),
        )
            .into_response();
    }
    state.stopping.store(true, Ordering::SeqCst);
    let _ = state.shutdown_tx.send(true);
    (StatusCode::OK, Json(json!({"ok": true}))).into_response()
}

// ---- Streamable HTTP MCP (/mcp) ------------------------------------------------------------

async fn mcp_post(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let auth = match authenticate(&state, &headers, true) {
        Ok(a) => a,
        Err(err) => return err.into_response(),
    };
    let msg: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"jsonrpc": "2.0", "error": {"code": -32700, "message": format!("Parse error: {e}")}})),
            )
                .into_response();
        }
    };
    let caller = Caller::new("mcp", format!("mcp:{}", auth.principal.id), false)
        .with_principal(auth.principal);
    let ctx = state.ctx.clone();
    let res = tokio::task::spawn_blocking(move || mcp::handle_http_jsonrpc(&ctx, &caller, msg)).await;
    match res {
        Ok(Some(reply)) => (StatusCode::OK, Json(reply)).into_response(),
        Ok(None) => StatusCode::ACCEPTED.into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"jsonrpc": "2.0", "error": {"code": -32603, "message": format!("internal error: {e}")}})),
        )
            .into_response(),
    }
}

async fn mcp_get(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    // Streamable HTTP MCP SSE channel for server-initiated notifications & bus events
    api_events(State(state), headers, Query(EventsQuery { after: None, topics: None })).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use tower::ServiceExt;

    #[tokio::test]
    async fn router_csp_has_font_src_and_assets_are_not_double_compressed() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/root_tiny");
        let ctx = Ctx::open(root).expect("open fixture ctx");
        let assets = Assets::open(None, false).expect("open embedded assets");
        let (shutdown_tx, _shutdown_rx) = watch::channel(false);
        let state = AppState::new(ctx, assets, false, &ServeOptions::default(), shutdown_tx);
        let router = build_router(state.clone());

        // 1. Both `/` and `/healthz` include `font-src 'self';` in Content-Security-Policy.
        let index_resp = router
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(index_resp.status(), StatusCode::OK);
        let index_csp = index_resp
            .headers()
            .get(header::CONTENT_SECURITY_POLICY)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        assert!(index_csp.contains("font-src 'self';"), "index CSP missing font-src: {index_csp}");
        let index_bytes = axum::body::to_bytes(index_resp.into_body(), usize::MAX).await.unwrap();
        let index_html = String::from_utf8_lossy(&index_bytes).into_owned();

        let health_resp = router
            .clone()
            .oneshot(Request::builder().uri("/healthz").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(health_resp.status(), StatusCode::OK);
        let health_csp = health_resp
            .headers()
            .get(header::CONTENT_SECURITY_POLICY)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        assert!(health_csp.contains("font-src 'self';"), "middleware CSP missing font-src: {health_csp}");

        // 2. When a built page is embedded, `/assets/{name}` with `Accept-Encoding: gzip`
        //    is served single-gzipped (NOT double-compressed by CompressionLayer) and matches
        //    the uncompressed body after a single gunzip pass.
        if assets::BUILT {
            let start = index_html.find("/assets/").expect("index references an asset");
            let end = index_html[start..].find('"').expect("closing quote") + start;
            let asset_uri = &index_html[start..end];

            let gz_resp = router
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(asset_uri)
                        .header(header::ACCEPT_ENCODING, "gzip")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(gz_resp.status(), StatusCode::OK);
            assert_eq!(
                gz_resp.headers().get(header::CONTENT_ENCODING).and_then(|v| v.to_str().ok()),
                Some("gzip")
            );
            let vary = gz_resp
                .headers()
                .get(header::VARY)
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default();
            assert!(
                vary.to_ascii_lowercase().contains("accept-encoding"),
                "expected Vary: Accept-Encoding, got {vary:?}"
            );
            let gz_bytes = axum::body::to_bytes(gz_resp.into_body(), usize::MAX).await.unwrap();

            let plain_resp = router
                .oneshot(Request::builder().uri(asset_uri).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(plain_resp.status(), StatusCode::OK);
            assert!(plain_resp.headers().get(header::CONTENT_ENCODING).is_none());
            let plain_bytes = axum::body::to_bytes(plain_resp.into_body(), usize::MAX).await.unwrap();

            let mut dec = flate2::read::GzDecoder::new(gz_bytes.as_ref());
            let mut decoded = Vec::new();
            dec.read_to_end(&mut decoded).expect("single gzip pass decodes cleanly");
            assert_eq!(decoded, plain_bytes.as_ref(), "CompressionLayer must not double-compress pre-gzipped assets");
        }

        state.stopping.store(true, Ordering::SeqCst);
    }
}
