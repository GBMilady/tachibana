//! The web server: the fourth front end, and the thinnest. A transport around `Ctx::call`
//! and `Bus::subscribe`, plus the files of the page; a hand-written HTTP/1.1 server on
//! `std::net::TcpListener`, loopback only, with no crate added.
//!
//! What the server does with the bus, and nothing else:
//!
//! | Route | Bus |
//! |---|---|
//! | `POST /api/call` `{op, arguments?, call_id?, scope?}` | `ctx.open_call(&Caller::web(client).in_scope(scope), call_id, op)` then `run(arguments)`; the answer is `{"ok": true, "result": ..}` or `{"ok": false, "error": bus::error_json(&e)}`, status 200 either way |
//! | `POST /api/cancel` `{call_id}` | `ctx.bus.cancel(call_id)`; answers `{"ok": true, "cancelled": bool}` |
//! | `GET /api/events?after=<seq>&topics=<csv>` | one `ctx.bus.subscribe(after, topics)`; each `Event` as `id: <seq>` / `event: <kind>` / `data: {topic, at_ms, data}` |
//! | `POST /api/quit` | `ctx.shutdown()`, then the server ends |
//! | a client that has had no open stream and no call in flight for the grace time (60 s) | `ctx.drop_client(client)` |
//!
//! `client` is the page's `X-Tachibana-Client` header: one browser window. `result` is
//! byte for byte what `tools/call` puts in `structuredContent`: both are what `Ctx::call`
//! returned. There is no behaviour here: a request is parsed into an op, its arguments and
//! its caller, and the answer is written out.
//!
//! **Who may ask** (`route`, in this order; every refusal is a status and one fixed
//! sentence, and the request did nothing):
//!
//! 1. `Host` is exactly `127.0.0.1:<port>` or `localhost:<port>`: else 403. This is what
//!    stops a foreign name that points at loopback.
//! 2. `OPTIONS` is 405: there is no CORS, and no `Access-Control-*` header is ever sent.
//! 3. `GET /?k=<code>` with an unspent code opens a session: the cookie is set and the page
//!    it answers only moves on to `/`. The code is the whole authority of that request.
//! 4. Every other request carries the session cookie (`HttpOnly`, `SameSite=Strict`): else 403.
//! 5. `Sec-Fetch-Site`, when the browser sends it, is `same-origin`, or `none` for a page
//!    or file (an address typed or opened from outside a page): else 403.
//! 6. `Origin`, when present, is `http://` + the `Host`; on a `POST` it must be present: else 403.
//! 7. The path is one of a fixed table (404) under its one method (405).
//! 8. `/api/*` also carries the session's request token in `X-Tachibana-Token` (403), a
//!    client id in `X-Tachibana-Client` (400) and, on a `POST`, `Content-Type:
//!    application/json` (415). A form or a plain cross-site request can send none of these.
//!
//! Nothing in this module prints: `main.rs` prints the address it is handed.

pub(crate) mod assets;
mod http;
mod session;
mod stream;

use crate::bus::{self, Caller};
use crate::ops::Ctx;
use anyhow::{anyhow, Result};
use http::{Conn, Next, Request, Response};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub use assets::BUILT as PAGE_BUILT;

/// The port `tachibana web` listens on when `--port` is not given.
pub const DEFAULT_PORT: u16 = 7164;
/// Connections served at once; one more is answered 503 and closed.
pub const MAX_CONNECTIONS: usize = 32;
/// Event streams open at once.
pub const MAX_STREAMS: usize = 12;
/// How long a client with no open stream and no call in flight is kept before it is gone.
pub const CLIENT_GRACE: Duration = Duration::from_secs(60);
/// The header that names the browser window a request comes from.
pub const CLIENT_HEADER: &str = "x-tachibana-client";
/// The header that carries the session's request token.
pub const TOKEN_HEADER: &str = "x-tachibana-token";

/// A cancel that arrives before its call is remembered this long (two connections are
/// not ordered: Stop can overtake Send).
const CANCEL_MEMORY: Duration = Duration::from_secs(30);
const CANCEL_MEMORY_MAX: usize = 256;
/// Refusals of a connection over the limit that are being written at once; past this a
/// connection over the limit is closed without a word.
const MAX_TURNED_AWAY: usize = 8;
/// How long `stop` lets answers that are being written finish. Calls were cancelled
/// before the wait begins, so this is the time an op has to notice that.
const STOP_PATIENCE: Duration = Duration::from_secs(5);

/// How the server is started (`tachibana web [--port N] [--open] [--assets DIR] [--selftest]`).
/// The settings flags are not here: they decide how `main.rs` opens the context.
#[derive(Debug, Clone)]
pub struct Options {
    /// The port on `127.0.0.1`; 0 picks a free one. The address is never anything but
    /// loopback, and no option changes that.
    pub port: u16,
    /// Hand the first address to the system's opener (`open`, `xdg-open`, `cmd /c start`).
    pub open: bool,
    /// Serve the page from this directory instead of the embedded copy (development).
    pub assets: Option<PathBuf>,
    /// Also serve the page's self-test chunk (`/?selftest=1`).
    pub selftest: bool,
    /// How long a client that has gone quiet is kept (`CLIENT_GRACE`).
    pub client_grace: Duration,
}

impl Default for Options {
    fn default() -> Self {
        Self { port: DEFAULT_PORT, open: false, assets: None, selftest: false, client_grace: CLIENT_GRACE }
    }
}

struct Inner {
    ctx: Arc<Ctx>,
    /// Whether the context is this server's own (`tachibana web`, `serve`): then the page's
    /// stop stops the context too. A server another front end hosts on its own context
    /// (`start`: the TUI's "Open in a browser") stops only itself and its page's clients.
    owns_ctx: bool,
    addr: SocketAddr,
    sessions: Mutex<session::Sessions>,
    assets: assets::Assets,
    themes_css: String,
    clients: stream::Clients,
    grace: Duration,
    stopping: AtomicBool,
    /// Set by `POST /api/quit`: the stop was asked for by the page.
    quit: AtomicBool,
    listener_closed: (Mutex<bool>, Condvar),
    ended: (Mutex<bool>, Condvar),
    conns: Mutex<HashMap<u64, TcpStream>>,
    next_conn: AtomicU64,
    streams: AtomicUsize,
    turned_away: AtomicUsize,
    /// Requests being answered right now (streams are not counted: they end by themselves).
    answering: AtomicUsize,
    /// Cancels that found no call yet, as `(client, call_id)`. The lock also orders three
    /// things against each other: the registration of a call, a cancel of it (`call`,
    /// `cancel`), and the dropping of a client that went away (`reap`), so that a call is
    /// never registered for a client while that client's last life is being cleared.
    early_cancels: Mutex<Vec<(String, String, Instant)>>,
}

/// A running server: its address, a fresh address for one more browser, and its stop.
pub struct Server {
    inner: Arc<Inner>,
}

impl Server {
    /// The loopback address it listens on (the port that was picked for `port: 0`).
    pub fn addr(&self) -> SocketAddr {
        self.inner.addr
    }

    /// `http://127.0.0.1:<port>/?k=<code>` with a new single-use code: the only thing that
    /// opens a session. The session secret is never in an address.
    pub fn address(&self) -> Result<String> {
        let code = self.inner.sessions.lock().unwrap_or_else(|p| p.into_inner()).new_code()?;
        Ok(format!("http://127.0.0.1:{}/?k={code}", self.inner.addr.port()))
    }

    /// Stops the server without stopping the context (the TUI that hosts it goes on):
    /// closes the listener and every connection, and drops the clients it served
    /// (`Ctx::drop_client`).
    pub fn stop(&self) {
        self.inner.stop();
    }

    /// Whether the server has ended.
    pub fn ended(&self) -> bool {
        *self.inner.ended.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Whether the page asked the server to stop (`POST /api/quit`).
    pub fn quit_asked(&self) -> bool {
        self.inner.quit.load(Ordering::SeqCst)
    }

    /// Waits up to `wait` for the server to end; whether it has.
    pub fn wait_for(&self, wait: Duration) -> bool {
        let (lock, cv) = &self.inner.ended;
        let guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        *cv.wait_timeout_while(guard, wait, |ended| !*ended).unwrap_or_else(|p| p.into_inner()).0
    }

    /// Blocks until the server has ended (`POST /api/quit`, `stop`, or `q` on stdin when
    /// `serve` reads it).
    pub fn wait(self) -> Result<()> {
        while !self.wait_for(Duration::from_secs(3600)) {}
        Ok(())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.inner.stop();
    }
}

/// Binds the listener and starts serving `ctx` on threads of its own. Fails, and says why,
/// when the port is taken or the system gives no randomness for the secrets (it never
/// falls back to a time or a process id). The context stays the caller's: the page's
/// "Stop the server" stops this server and drops its page's clients, and leaves the rest of
/// the context (the caller's own runs and jobs) alone.
pub fn start(ctx: Arc<Ctx>, options: Options) -> Result<Server> {
    start_on(ctx, options, false)
}

fn start_on(ctx: Arc<Ctx>, options: Options, owns_ctx: bool) -> Result<Server> {
    let assets = assets::Assets::open(options.assets.as_deref(), options.selftest)?;
    // asked before anything listens: a server without secrets never opens a port
    session::secret()?;
    // loopback, and nothing else: no option names another address
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, options.port)).map_err(|e| anyhow!("cannot listen on 127.0.0.1:{}: {e}", options.port))?;
    let addr = listener.local_addr()?;
    let inner = Arc::new(Inner {
        ctx,
        owns_ctx,
        addr,
        sessions: Mutex::new(session::Sessions::default()),
        assets,
        themes_css: assets::themes_css(),
        clients: stream::Clients::default(),
        grace: options.client_grace,
        stopping: AtomicBool::new(false),
        quit: AtomicBool::new(false),
        listener_closed: (Mutex::new(false), Condvar::new()),
        ended: (Mutex::new(false), Condvar::new()),
        conns: Mutex::new(HashMap::new()),
        next_conn: AtomicU64::new(1),
        streams: AtomicUsize::new(0),
        turned_away: AtomicUsize::new(0),
        answering: AtomicUsize::new(0),
        early_cancels: Mutex::new(Vec::new()),
    });
    let accepting = inner.clone();
    std::thread::Builder::new().name("web-accept".into()).spawn(move || accepting.accept(listener))?;
    let reaping = inner.clone();
    std::thread::Builder::new().name("web-clients".into()).spawn(move || reaping.reap())?;
    Ok(Server { inner })
}

/// What `tachibana web` runs: `start`, then `announce` with the first address (which
/// `main.rs` prints as `tachibana web: <address>`), then lines of `input` until the server
/// ends: `q` stops it gracefully (`Ctx::shutdown`), any other line announces a fresh
/// address, end of input is ignored. Returns when the server has ended.
///
/// `input` is read on a thread of its own, which a read that never returns cannot hold
/// the server's end back from.
pub fn serve(ctx: Arc<Ctx>, options: Options, input: impl std::io::BufRead + Send + 'static, announce: &mut dyn FnMut(&str)) -> Result<()> {
    let open = options.open;
    let server = start_on(ctx.clone(), options, true)?;
    let first = server.address()?;
    announce(&first);
    if open {
        open_in_browser(&first);
    }
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::Builder::new().name("web-stdin".into()).spawn(move || {
        for line in input.lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    })?;
    let mut input_open = true;
    while !server.ended() {
        if !input_open {
            server.wait_for(Duration::from_millis(200));
            continue;
        }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(line) if line.trim() == "q" => {
                ctx.shutdown();
                server.stop();
            }
            Ok(_) => announce(&server.address()?),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            // end of input: it can run detached
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => input_open = false,
        }
    }
    Ok(())
}

/// Hands an address to the system's opener. A system without one opens nothing: the
/// address was announced.
fn open_in_browser(address: &str) {
    let mut command = if cfg!(target_os = "macos") {
        std::process::Command::new("open")
    } else if cfg!(windows) {
        let mut c = std::process::Command::new("cmd");
        c.args(["/c", "start", ""]);
        c
    } else {
        std::process::Command::new("xdg-open")
    };
    let _ = command.arg(address).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).spawn();
}

// ---- what a request comes to ---------------------------------------------------------------

enum Out {
    Answer(Response),
    /// The response stays open and carries events.
    Stream { client: String, sub: bus::Subscription },
    /// Answer, then stop the context and the server.
    Quit(Response),
}

fn refuse(status: u16, why: &'static str) -> Out {
    Out::Answer(Response::text(status, why))
}

const NO_SESSION: &str = "This address opens nothing by itself: use the address the server printed, which carries the code that opens a session.";
const NOT_FROM_THE_PAGE: &str = "This request did not come from the server's own page.";

/// A client id as the page makes one: letters, digits, `.`, `_`, `-`; 1 to 64 of them.
fn is_client(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// `%XX` decoded; none when the text is not valid.
fn percent_decode(text: &str) -> Option<String> {
    let b = text.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hex = std::str::from_utf8(b.get(i + 1..i + 3)?).ok()?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

struct Answering<'a>(&'a AtomicUsize);

impl<'a> Answering<'a> {
    fn new(n: &'a AtomicUsize) -> Self {
        n.fetch_add(1, Ordering::SeqCst);
        Self(n)
    }
}

impl Drop for Answering<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Inner {
    fn port(&self) -> u16 {
        self.addr.port()
    }

    fn cookie_name(&self) -> String {
        format!("tachibana_{}", self.port())
    }

    // ---- connections ----

    fn accept(self: Arc<Self>, listener: TcpListener) {
        for incoming in listener.incoming() {
            if self.stopping.load(Ordering::SeqCst) {
                break;
            }
            let Ok(stream) = incoming else {
                std::thread::sleep(Duration::from_millis(10));
                continue;
            };
            let full = self.conns.lock().unwrap_or_else(|p| p.into_inner()).len() >= MAX_CONNECTIONS;
            if full {
                self.turn_away(stream);
                continue;
            }
            let id = self.next_conn.fetch_add(1, Ordering::Relaxed);
            if let Ok(clone) = stream.try_clone() {
                self.conns.lock().unwrap_or_else(|p| p.into_inner()).insert(id, clone);
            }
            let me = self.clone();
            let spawned = std::thread::Builder::new().name("web-conn".into()).spawn(move || {
                me.connection(stream);
                me.conns.lock().unwrap_or_else(|p| p.into_inner()).remove(&id);
            });
            if spawned.is_err() {
                self.conns.lock().unwrap_or_else(|p| p.into_inner()).remove(&id);
            }
        }
        // (the listener closes here; `stop` waits for this before marking the server ended,
        // so `server.wait_for` never observes an open listening socket on a busy runner)
        drop(listener);
        let (lock, cv) = &self.listener_closed;
        *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
        cv.notify_all();
    }

    /// A connection over the limit: 503, written so that it arrives, on a thread of its
    /// own so that accepting goes on; when too many of those are busy, a plain close.
    fn turn_away(self: &Arc<Self>, stream: TcpStream) {
        if self.turned_away.fetch_add(1, Ordering::SeqCst) >= MAX_TURNED_AWAY {
            self.turned_away.fetch_sub(1, Ordering::SeqCst);
            return;
        }
        let me = self.clone();
        let spawned = std::thread::Builder::new().name("web-full".into()).spawn(move || {
            Conn::new(stream).refuse(&Response::text(503, "The server is serving as many connections as it takes."));
            me.turned_away.fetch_sub(1, Ordering::SeqCst);
        });
        if spawned.is_err() {
            self.turned_away.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn connection(self: &Arc<Self>, stream: TcpStream) {
        let mut conn = Conn::new(stream);
        let mut first = true;
        while !self.stopping.load(Ordering::SeqCst) {
            let request = match conn.read_request(first) {
                Next::Request(r) => r,
                Next::Refuse(r) => {
                    conn.refuse(&r.into());
                    return;
                }
                Next::Closed => return,
            };
            first = false;
            let answering = Answering::new(&self.answering);
            match self.route(&request) {
                Out::Answer(response) => {
                    if conn.send(&response, false).is_err() {
                        return;
                    }
                }
                Out::Quit(response) => {
                    let _ = conn.send(&response, true);
                    drop(answering);
                    self.quit.store(true, Ordering::SeqCst);
                    let me = self.clone();
                    // off this connection's thread: stopping closes this connection too
                    let _ = std::thread::Builder::new().name("web-quit".into()).spawn(move || {
                        // (a context another front end hosts the server on is not the page's to stop)
                        if me.owns_ctx {
                            me.ctx.shutdown();
                        }
                        me.stop();
                    });
                    return;
                }
                Out::Stream { client, sub } => {
                    drop(answering);
                    self.stream(&mut conn, &client, sub);
                    return;
                }
            }
        }
    }

    fn stream(&self, conn: &mut Conn, client: &str, sub: bus::Subscription) {
        if self.streams.fetch_add(1, Ordering::SeqCst) >= MAX_STREAMS {
            self.streams.fetch_sub(1, Ordering::SeqCst);
            let _ = conn.send(&Response::text(503, "The server has as many event streams open as it takes."), true);
            return;
        }
        let _busy = self.clients.enter(client);
        let head = http::head(200, "text/event-stream", None, &[], true);
        use std::io::Write;
        if conn.stream.write_all(head.as_bytes()).and_then(|_| conn.stream.flush()).is_ok() {
            stream::run(&mut conn.stream, sub, &self.stopping);
        }
        self.streams.fetch_sub(1, Ordering::SeqCst);
    }

    /// The clients that went away: told to the context off every request's thread.
    fn reap(self: Arc<Self>) {
        while !self.stopping.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(200).min(self.grace.max(Duration::from_millis(10))));
            // Under the lock a call registers under: a client is taken out of the table and
            // cleared in one step, so a call of its that arrives meanwhile waits and then
            // starts on a client of that name that has nothing (and is not cancelled with
            // the old one's calls). A client with a call in flight is never gone, so nothing
            // that is cleared here is waited for by a caller.
            let mut early = self.early_cancels.lock().unwrap_or_else(|p| p.into_inner());
            for client in self.clients.take_gone(self.grace) {
                self.ctx.drop_client(&client);
            }
            early.retain(|(_, _, at)| at.elapsed() < CANCEL_MEMORY);
        }
    }

    fn stop(&self) {
        if self.stopping.swap(true, Ordering::SeqCst) {
            return;
        }
        // wakes the accept loop, which then ends
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_secs(1));
        // the clients this server served go: their calls are cancelled, so their answers
        // are written now, their runs closed, their scopes dropped
        for client in self.clients.take_all() {
            self.ctx.drop_client(&client);
        }
        let t0 = Instant::now();
        while self.answering.load(Ordering::SeqCst) > 0 && t0.elapsed() < STOP_PATIENCE {
            std::thread::sleep(Duration::from_millis(5));
        }
        for (_, s) in self.conns.lock().unwrap_or_else(|p| p.into_inner()).drain() {
            let _ = s.shutdown(Shutdown::Both);
        }
        // ensure the accept thread has dropped the listening socket before notifying `ended`
        let (l_lock, l_cv) = &self.listener_closed;
        let l_t0 = Instant::now();
        loop {
            let guard = l_lock.lock().unwrap_or_else(|p| p.into_inner());
            if *guard || l_t0.elapsed() >= STOP_PATIENCE {
                break;
            }
            let (guard, _) = l_cv.wait_timeout(guard, Duration::from_millis(25)).unwrap_or_else(|p| p.into_inner());
            if *guard {
                break;
            }
            drop(guard);
            let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(100));
        }
        // only now has it ended: whoever waits for that (the process, about to exit) must
        // not overtake an answer
        let (lock, cv) = &self.ended;
        *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
        cv.notify_all();
    }

    // ---- who may ask ----

    fn route(&self, r: &Request) -> Out {
        let host = r.header("host").unwrap_or_default();
        if host != format!("127.0.0.1:{}", self.port()) && host != format!("localhost:{}", self.port()) {
            return refuse(403, "This server answers only under its own loopback address.");
        }
        if r.method == "OPTIONS" {
            return Out::Answer(Response::text(405, "This server takes no requests from other origins.").with("Allow", "GET, POST"));
        }
        if r.method == "GET" && r.path == "/" {
            if let Some(code) = r.query_value("k") {
                match self.sessions.lock().unwrap_or_else(|p| p.into_inner()).spend(code) {
                    Ok(Some(cookie)) => {
                        // the next request is the browser's own, so the strict cookie goes with it
                        return Out::Answer(Response::new(200, http::HTML, assets::MOVE_ON).with("Set-Cookie", format!("{}={cookie}; HttpOnly; SameSite=Strict; Path=/", self.cookie_name())));
                    }
                    Ok(None) => {}
                    Err(_) => return refuse(503, "The system gave no randomness for a session."),
                }
            }
        }
        let token = r.cookie(&self.cookie_name()).and_then(|c| self.sessions.lock().unwrap_or_else(|p| p.into_inner()).token_of(c));
        let Some(token) = token else { return refuse(403, NO_SESSION) };
        let api = r.path.starts_with("/api/");
        if let Some(site) = r.header("sec-fetch-site") {
            if !(site == "same-origin" || (site == "none" && !api)) {
                return refuse(403, NOT_FROM_THE_PAGE);
            }
        }
        match r.header("origin") {
            Some(origin) if origin == format!("http://{host}") => {}
            Some(_) => return refuse(403, NOT_FROM_THE_PAGE),
            None if r.method == "POST" => return refuse(403, NOT_FROM_THE_PAGE),
            None => {}
        }
        let method = match r.path.as_str() {
            "/" | "/themes.css" | "/api/events" | "/api/auth/me" => "GET",
            "/api/call" | "/api/cancel" | "/api/quit" => "POST",
            p if p.starts_with("/assets/") => "GET",
            _ => return refuse(404, "There is nothing at this address."),
        };
        if r.method != method {
            return Out::Answer(Response::text(405, "This address does not take that method.").with("Allow", method));
        }
        if !api {
            return self.file(r, &token);
        }
        if !r.header(TOKEN_HEADER).map(|t| session::same(t, &token)).unwrap_or(false) {
            return refuse(403, NOT_FROM_THE_PAGE);
        }
        if r.method == "POST" {
            let json = r.header("content-type").map(|c| c.split(';').next().unwrap_or_default().trim().eq_ignore_ascii_case("application/json")).unwrap_or(false);
            if !json {
                return refuse(415, "The body of a request to the API is JSON.");
            }
        }
        let Some(client) = r.header(CLIENT_HEADER).filter(|c| is_client(c)) else {
            return refuse(400, "A request to the API names its window: 1 to 64 letters, digits, dots, dashes or underscores.");
        };
        match r.path.as_str() {
            "/api/auth/me" => {
                let (node_id, node_name, tags) = self.ctx.cluster.local_identity();
                Out::Answer(Response::json(&json!({
                    "authenticated": true,
                    "mode": "local",
                    "csrf_token": token,
                    "principal": {
                        "id": "local",
                        "name": "local",
                        "role": "admin",
                        "auth_method": "local",
                    },
                    "node": {"id": node_id, "name": node_name, "tags": tags},
                })))
            }
            "/api/call" => self.call(client, &r.body),
            "/api/cancel" => self.cancel(client, &r.body),
            "/api/events" => self.events(client, r),
            _ => Out::Quit(Response::json(&json!({"ok": true}))),
        }
    }

    // ---- the page ----

    fn file(&self, r: &Request, token: &str) -> Out {
        match r.path.as_str() {
            "/" => {
                let theme = self.ctx.read_settings(|s| s.text(crate::settings::key::THEME)).unwrap_or_default();
                let nonce = assets::new_csp_nonce();
                let body = self.assets.index_with_nonce(token, &theme, Some(&nonce));
                Out::Answer(Response::new(200, http::HTML, body).with("Content-Security-Policy", http::page_csp(&nonce)))
            }
            "/themes.css" => Out::Answer(Response::new(200, http::CSS, self.themes_css.clone())),
            path => {
                let accept_gzip = r
                    .headers
                    .iter()
                    .filter(|(n, _)| n == "accept-encoding")
                    .any(|(_, v)| assets::accepts_gzip(Some(v)));
                match path.strip_prefix("/assets/").and_then(|name| self.assets.file_encoded(name, accept_gzip)) {
                    Some(asset) => {
                        let mut resp = Response::new(200, asset.content_type, asset.bytes);
                        if asset.gzip {
                            resp = resp
                                .with("Content-Encoding", "gzip")
                                .with("Vary", "Accept-Encoding");
                        }
                        Out::Answer(resp)
                    }
                    None => refuse(404, "There is nothing at this address."),
                }
            }
        }
    }

    // ---- the bus ----

    fn call(&self, client: &str, body: &[u8]) -> Out {
        const NOT_A_CALL: &str = "The body is not a call: {op, arguments?, call_id?, scope?} with arguments an object.";
        let Ok(Value::Object(mut body)) = serde_json::from_slice::<Value>(body) else { return refuse(400, NOT_A_CALL) };
        let op = body.remove("op");
        let arguments = body.remove("arguments").unwrap_or_else(|| json!({}));
        let call_id = body.remove("call_id");
        let scope = body.remove("scope");
        let node = body.remove("node");
        let node_ok = matches!(&node, None | Some(Value::Null)) || matches!(&node, Some(Value::String(s)) if s.is_empty() || s == "local");
        let label = |v: Option<Value>, max: usize| match v {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) if !s.is_empty() && s.len() <= max && !s.chars().any(char::is_control) => Ok(Some(s)),
            Some(_) => Err(()),
        };
        let (Some(Value::String(op)), true, Ok(call_id), Ok(scope), true, true) =
            (op, arguments.is_object(), label(call_id, 128), label(scope, 64), node_ok, body.is_empty())
        else {
            return refuse(400, NOT_A_CALL);
        };
        let mut caller = Caller::web(client);
        if let Some(scope) = scope {
            caller = caller.in_scope(scope);
        }
        let call_id = call_id.unwrap_or_else(|| self.ctx.bus.new_call_id(client));
        // Registered on this thread, under the lock a cancel takes: a cancel that overtook
        // this request is found here, one that comes later finds the call on the bus. The
        // client is entered under it too (see `reap`).
        let (_busy, opened) = {
            let mut early = self.early_cancels.lock().unwrap_or_else(|p| p.into_inner());
            let busy = self.clients.enter(client);
            let opened = self.ctx.open_call(&caller, &call_id, &op);
            let before = early.len();
            early.retain(|(c, id, _)| !(c == client && *id == call_id));
            // A call that arrives while the server is being stopped is answered as
            // cancelled: the stop cancelled what was in flight when it began, and this one
            // was not yet. (The flag is set before that cancel, and read after this call
            // is registered, so one of the two always reaches it.)
            let stopping = self.quit.load(Ordering::SeqCst) || self.stopping.load(Ordering::SeqCst);
            if opened.is_ok() && (early.len() != before || stopping) {
                self.ctx.bus.cancel(&call_id);
            }
            (busy, opened)
        };
        let answer = match opened.and_then(|call| call.run(arguments)) {
            Ok(result) => json!({"ok": true, "result": result}),
            Err(e) => json!({"ok": false, "error": bus::error_json(&e)}),
        };
        Out::Answer(Response::json(&answer))
    }

    fn cancel(&self, client: &str, body: &[u8]) -> Out {
        let call_id = match serde_json::from_slice::<Value>(body) {
            Ok(Value::Object(o)) if o.len() == 1 => o.get("call_id").and_then(|v| v.as_str()).filter(|s| !s.is_empty() && s.len() <= 128).map(str::to_string),
            _ => None,
        };
        let Some(call_id) = call_id else { return refuse(400, "The body is not a cancel: {call_id}.") };
        let mut early = self.early_cancels.lock().unwrap_or_else(|p| p.into_inner());
        let cancelled = self.ctx.bus.cancel(&call_id);
        if !cancelled {
            // its call may still be on its way: remembered for a while, then forgotten
            early.retain(|(_, _, at)| at.elapsed() < CANCEL_MEMORY);
            if early.len() >= CANCEL_MEMORY_MAX {
                early.remove(0);
            }
            early.push((client.to_string(), call_id, Instant::now()));
        }
        Out::Answer(Response::json(&json!({"ok": true, "cancelled": cancelled})))
    }

    fn events(&self, client: &str, r: &Request) -> Out {
        const BAD: &str = "The query is not a subscription: after=<sequence number>, topics=<comma-separated prefixes>.";
        let after = match r.query_value("after") {
            None | Some("") => None,
            Some(a) => match a.parse::<u64>() {
                Ok(n) => Some(n),
                Err(_) => return refuse(400, BAD),
            },
        };
        let Some(topics) = percent_decode(r.query_value("topics").unwrap_or_default()) else { return refuse(400, BAD) };
        let topics: Vec<String> = topics.split(',').filter(|t| !t.is_empty()).map(str::to_string).collect();
        if topics.len() > 64 || topics.iter().any(|t| t.chars().any(char::is_control)) {
            return refuse(400, BAD);
        }
        Out::Stream { client: client.to_string(), sub: self.ctx.bus.subscribe(after, &topics) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn client_ids_and_decoding() {
        for good in ["w", "win-3f9a.b_c", &"a".repeat(64)] {
            assert!(is_client(good), "{good}");
        }
        for bad in ["", "a b", "a/b", "a#1", "\u{e9}", &"a".repeat(65)] {
            assert!(!is_client(bad), "{bad}");
        }
        assert_eq!(percent_decode("run%3Ar1%2Fa,call:x%231").as_deref(), Some("run:r1/a,call:x#1"));
        assert_eq!(percent_decode("").as_deref(), Some(""));
        for bad in ["%", "%2", "%zz", "%ff"] {
            assert!(percent_decode(bad).is_none(), "{bad}");
        }
    }
}
