//! The Web door: the spawned binary serving `tachibana web`, driven over HTTP
//! (`POST /api/call`, `POST /api/cancel`, `GET /api/events`) by a client written on
//! `std::net` alone. `doors::all` asks `open`, and `door_tests!` expands `web_door_test!`,
//! so every behaviour test of the bus also runs through this door.
//!
//! The server is started as the door of the user's own front end with no settings file:
//! `--root <fixture root> web --no-settings --port 0`, a `HOME` of its own, nothing of
//! `doors::ENV_READ` in its environment but `doors::PINNED`. That is the context
//! `InProcess::open` opens, served by another process.
//!
//! `http` below is also what `tests/web.rs` attacks the server with: requests are written
//! byte by byte as the test says, so a test can send what no browser would.

use super::doors::{self, Door, Outcome, BIN, ENV_READ, PATIENCE, PINNED};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::time::{Duration, Instant};
use tachibana::bus::{self, Event};

/// The client name of the Web door: what it sends as `X-Tachibana-Client`, and so the label
/// of its memory-guard scope in results.
pub const WEB_CLIENT: &str = "door-web";

// ---- a small HTTP client ---------------------------------------------------------------------------

pub mod http {
    use super::*;

    /// A response as it arrived.
    #[derive(Debug, Clone)]
    pub struct Reply {
        pub status: u16,
        /// Names in lower case, in order.
        pub headers: Vec<(String, String)>,
        pub body: Vec<u8>,
    }

    impl Reply {
        pub fn header(&self, name: &str) -> Option<&str> {
            self.headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
        }

        pub fn text(&self) -> String {
            String::from_utf8_lossy(&self.body).into_owned()
        }

        pub fn json(&self) -> Value {
            serde_json::from_slice(&self.body).unwrap_or_else(|e| panic!("the body is not JSON ({e}): {}", self.text()))
        }
    }

    pub fn connect(port: u16) -> TcpStream {
        let s = TcpStream::connect(("127.0.0.1", port)).unwrap_or_else(|e| panic!("connect to 127.0.0.1:{port}: {e}"));
        s.set_nodelay(true).unwrap();
        s
    }

    /// A request as bytes: the request line, `headers` exactly as given (nothing is added,
    /// not even `Host` or `Content-Length`), a blank line, the body.
    pub fn raw(method: &str, target: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
        let mut out = format!("{method} {target} HTTP/1.1\r\n").into_bytes();
        for (name, value) in headers {
            out.extend_from_slice(format!("{name}: {value}\r\n").as_bytes());
        }
        out.extend_from_slice(b"\r\n");
        out.extend_from_slice(body);
        out
    }

    /// Reads the head of a response: the status and the headers. What follows stays in `r`.
    pub fn read_head(r: &mut impl BufRead) -> Option<(u16, Vec<(String, String)>)> {
        let mut line = String::new();
        if r.read_line(&mut line).ok()? == 0 {
            return None;
        }
        let status: u16 = line.split(' ').nth(1)?.trim().parse().ok()?;
        let mut headers = Vec::new();
        loop {
            line.clear();
            if r.read_line(&mut line).ok()? == 0 {
                return None;
            }
            let l = line.trim_end_matches(['\r', '\n']);
            if l.is_empty() {
                return Some((status, headers));
            }
            let (name, value) = l.split_once(':')?;
            headers.push((name.to_ascii_lowercase(), value.trim().to_string()));
        }
    }

    /// Reads one response with a `Content-Length` off a connection; none when the peer
    /// closed, reset or said nothing within `wait`.
    pub fn read_reply(stream: &TcpStream, wait: Duration) -> Option<Reply> {
        stream.set_read_timeout(Some(wait)).ok()?;
        let mut r = BufReader::new(stream);
        let (status, headers) = read_head(&mut r)?;
        let length: usize = headers.iter().find(|(n, _)| n == "content-length").and_then(|(_, v)| v.parse().ok())?;
        let mut body = vec![0u8; length];
        r.read_exact(&mut body).ok()?;
        Some(Reply { status, headers, body })
    }

    /// One request on a connection of its own: the bytes are written, the response read.
    /// (A server that answers before it has read everything may close while the rest is
    /// still being written: that write's failure is not the test's.)
    pub fn exchange(port: u16, request: &[u8], wait: Duration) -> Option<Reply> {
        let mut s = connect(port);
        let _ = s.write_all(request);
        let _ = s.flush();
        read_reply(&s, wait)
    }

    /// `%XX` for everything but letters, digits, `-`, `.`, `_`, `~`, `:` and `,`.
    pub fn percent(text: &str) -> String {
        text.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-._~:,".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
    }
}

// ---- the server ------------------------------------------------------------------------------------

/// A spawned `tachibana web` with one session opened: what a browser has after it followed
/// the printed address.
pub struct Web {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<String>,
    pub port: u16,
    /// `tachibana_<port>=<secret>`: the `Cookie` header's value.
    pub cookie: String,
    /// The session's request token, read from the `<meta>` of `/`.
    pub token: String,
    pub client: String,
    dir: PathBuf,
    next: u64,
    in_flight: HashMap<String, TcpStream>,
    cursors: HashMap<String, u64>,
}

impl Web {
    /// The door: `--no-settings`, the fixture root, a `HOME` of its own.
    pub fn open(tag: &str) -> Self {
        Self::start(tag, &["--no-settings"], &[])
    }

    /// As `open` with the flags after `web` and extra environment of the test's own.
    pub fn start(tag: &str, flags: &[&str], env: &[(&str, &str)]) -> Self {
        let (mut me, address) = Self::spawn(tag, flags, env);
        me.sign_in(&address);
        me
    }

    /// Starts the server and returns it with the address it printed, not yet followed: no
    /// session is open (`cookie` and `token` are empty).
    pub fn spawn(tag: &str, flags: &[&str], env: &[(&str, &str)]) -> (Self, String) {
        let dir = doors::door_dir("web", tag);
        Self::spawn_in(dir, flags, env)
    }

    /// As `spawn`, in a directory the test made (its `home/` is the server's `HOME`).
    pub fn spawn_in(dir: PathBuf, flags: &[&str], env: &[(&str, &str)]) -> (Self, String) {
        let home = dir.join("home");
        let mut command = Command::new(BIN);
        for name in ENV_READ {
            command.env_remove(name);
        }
        let mut child = command
            .args(["--root", doors::root().to_str().unwrap(), "web", "--port", "0"])
            .args(flags)
            .env("HOME", &home)
            .env("XDG_CONFIG_HOME", home.join(".config"))
            .env(PINNED.0, PINNED.1)
            .envs(env.iter().copied())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn the web server");
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let mut me = Self { child, stdin, lines, port: 0, cookie: String::new(), token: String::new(), client: WEB_CLIENT.to_string(), dir, next: 1, in_flight: HashMap::new(), cursors: HashMap::new() };
        let address = me.printed().unwrap_or_else(|| panic!("web: the server printed no address (exit: {:?})", me.child.try_wait()));
        me.port = address.strip_prefix("http://127.0.0.1:").and_then(|rest| rest.split('/').next()).and_then(|p| p.parse().ok()).unwrap_or_else(|| panic!("web: not an address: {address}"));
        (me, address)
    }

    /// The next line the server printed, as an address (`tachibana web: <address>`).
    pub fn printed(&mut self) -> Option<String> {
        let line = self.lines.recv_timeout(Duration::from_secs(60)).ok()?;
        Some(line.strip_prefix("tachibana web: ").unwrap_or_else(|| panic!("web: stdout carries something that is not an address: {line:?}")).to_string())
    }

    /// Whether the server has printed anything more (it must not, unless asked).
    pub fn printed_more(&mut self, wait: Duration) -> Option<String> {
        self.lines.recv_timeout(wait).ok()
    }

    /// Writes a line to the server's standard input.
    pub fn type_line(&mut self, line: &str) {
        let w = self.stdin.as_mut().expect("the server's stdin is open");
        writeln!(w, "{line}").unwrap();
        w.flush().unwrap();
    }

    /// Closes the server's standard input (end of input: the server goes on).
    pub fn close_stdin(&mut self) {
        drop(self.stdin.take());
    }

    pub fn host(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    pub fn origin_header(&self) -> String {
        format!("http://{}", self.host())
    }

    /// Follows an address as a browser does: the code is spent for the cookie, then `/` is
    /// read for the request token.
    pub fn sign_in(&mut self, address: &str) {
        let (cookie, token) = self.session(address).unwrap_or_else(|| panic!("web: the address opened no session: {address}"));
        self.cookie = cookie;
        self.token = token;
    }

    /// The cookie and token a fresh address opens; none when it opens nothing.
    pub fn session(&self, address: &str) -> Option<(String, String)> {
        let target = address.strip_prefix(&format!("http://{}", self.host()))?;
        let host = self.host();
        let r = http::exchange(self.port, &http::raw("GET", target, &[("Host", &host)], b""), PATIENCE)?;
        if r.status != 200 {
            return None;
        }
        let cookie = r.header("set-cookie")?.split(';').next()?.trim().to_string();
        let page = http::exchange(self.port, &http::raw("GET", "/", &[("Host", &host), ("Cookie", &cookie)], b""), PATIENCE)?;
        let text = page.text();
        let token = text.split("<meta name=\"tachibana-token\" content=\"").nth(1)?.split('"').next()?.to_string();
        Some((cookie, token))
    }

    /// The headers of a request of the page to the API: everything the server asks for.
    pub fn api_headers(&self, body: Option<&[u8]>) -> Vec<(String, String)> {
        let mut h = vec![("Host".to_string(), self.host()), ("Cookie".to_string(), self.cookie.clone()), ("X-Tachibana-Token".to_string(), self.token.clone()), ("X-Tachibana-Client".to_string(), self.client.clone()), ("Sec-Fetch-Site".to_string(), "same-origin".to_string())];
        if let Some(body) = body {
            h.push(("Origin".to_string(), self.origin_header()));
            h.push(("Content-Type".to_string(), "application/json".to_string()));
            h.push(("Content-Length".to_string(), body.len().to_string()));
        }
        h
    }

    /// A `POST` to the API as the page sends it, as bytes.
    pub fn post_bytes(&self, path: &str, body: &Value) -> Vec<u8> {
        let body = serde_json::to_vec(body).unwrap();
        let headers = self.api_headers(Some(&body));
        let headers: Vec<(&str, &str)> = headers.iter().map(|(n, v)| (n.as_str(), v.as_str())).collect();
        http::raw("POST", path, &headers, &body)
    }

    /// A `POST` to the API and its answer.
    pub fn post(&self, path: &str, body: &Value) -> http::Reply {
        http::exchange(self.port, &self.post_bytes(path, body), PATIENCE).unwrap_or_else(|| panic!("web: no answer to POST {path}"))
    }

    /// A `GET` as the page sends it (the API's headers on `/api/*`, the cookie elsewhere).
    pub fn get(&self, target: &str) -> http::Reply {
        let headers = if target.starts_with("/api/") { self.api_headers(None) } else { vec![("Host".to_string(), self.host()), ("Cookie".to_string(), self.cookie.clone())] };
        let headers: Vec<(&str, &str)> = headers.iter().map(|(n, v)| (n.as_str(), v.as_str())).collect();
        http::exchange(self.port, &http::raw("GET", target, &headers, b""), PATIENCE).unwrap_or_else(|| panic!("web: no answer to GET {target}"))
    }

    /// Opens an event stream and returns it after its head: lines of server-sent events follow.
    pub fn open_stream(&self, after: Option<u64>, topics: &[&str]) -> (u16, BufReader<TcpStream>) {
        let mut target = format!("/api/events?topics={}", http::percent(&topics.join(",")));
        if let Some(a) = after {
            target.push_str(&format!("&after={a}"));
        }
        let headers = self.api_headers(None);
        let headers: Vec<(&str, &str)> = headers.iter().map(|(n, v)| (n.as_str(), v.as_str())).collect();
        let mut s = http::connect(self.port);
        s.write_all(&http::raw("GET", &target, &headers, b"")).unwrap();
        s.set_read_timeout(Some(PATIENCE)).unwrap();
        let mut r = BufReader::new(s);
        let (status, _) = http::read_head(&mut r).expect("web: the event stream answered");
        (status, r)
    }

    /// The next event of a stream; none at its end or when `wait` ran out. Comment lines
    /// (the keep-alive) are passed over.
    pub fn next_event(r: &mut BufReader<TcpStream>, wait: Duration) -> Option<Event> {
        let deadline = Instant::now() + wait;
        let (mut id, mut kind, mut data) = (None, None, None);
        let mut line = String::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            r.get_ref().set_read_timeout(Some(left)).ok()?;
            line.clear();
            if r.read_line(&mut line).ok()? == 0 {
                return None;
            }
            let l = line.trim_end_matches(['\r', '\n']);
            if l.is_empty() {
                if let (Some(id), Some(kind), Some(data)) = (id.take(), kind.take(), data.take()) {
                    let data: Value = data;
                    return Some(Event { seq: id, topic: data["topic"].as_str().unwrap_or_default().to_string(), kind: bus::intern(kind), at_ms: data["at_ms"].as_u64().unwrap_or(0), data: data["data"].clone(), owner: None });
                }
                continue;
            }
            if let Some(v) = l.strip_prefix("id: ") {
                id = v.parse::<u64>().ok();
            } else if let Some(v) = l.strip_prefix("event: ") {
                kind = Some(bus::intern(v));
            } else if let Some(v) = l.strip_prefix("data: ") {
                data = serde_json::from_str(v).ok();
            }
        }
    }

    /// Whether the server's process has ended, and with which code.
    pub fn exited(&mut self, wait: Duration) -> Option<i32> {
        let t0 = Instant::now();
        loop {
            if let Some(st) = self.child.try_wait().unwrap() {
                return Some(st.code().unwrap_or(-1));
            }
            if t0.elapsed() > wait {
                return None;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn outcome(reply: &http::Reply) -> Outcome {
        assert_eq!(reply.status, 200, "web: a call that reached the server answers 200: {}", reply.text());
        let v = reply.json();
        if v["ok"] == json!(true) {
            return Outcome::Ok(v["result"].clone());
        }
        let message = v["error"]["message"].as_str().unwrap_or_default().to_string();
        match v["error"]["kind"].as_str() {
            Some("bad_args") => Outcome::BadArgs(message),
            Some("resource_refused") => Outcome::Refused(v["error"]["assessment"].clone()),
            Some("cancelled") => Outcome::Cancelled,
            _ => Outcome::Failed(message),
        }
    }
}

impl Drop for Web {
    fn drop(&mut self) {
        // `q` is the graceful stop; a server that does not take it is killed
        if let Some(mut w) = self.stdin.take() {
            let _ = writeln!(w, "q");
            let _ = w.flush();
        }
        if self.exited(Duration::from_secs(5)).is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Door for Web {
    fn name(&self) -> &'static str {
        "web"
    }
    fn origin(&self) -> &'static str {
        "web"
    }
    fn client(&self) -> String {
        self.client.clone()
    }
    fn interactive(&self) -> bool {
        true
    }
    fn dir(&self) -> &Path {
        &self.dir
    }

    fn begin(&mut self, op: &str, arguments: Value) -> String {
        // (the id is made as `Bus::new_call_id` makes one: the client and a counter)
        let id = format!("{}#{}", self.client, self.next);
        self.next += 1;
        let mut s = http::connect(self.port);
        s.write_all(&self.post_bytes("/api/call", &json!({"op": op, "arguments": arguments, "call_id": id}))).expect("web: write the call");
        s.flush().unwrap();
        self.in_flight.insert(id.clone(), s);
        id
    }

    fn end(&mut self, call_id: &str) -> Outcome {
        let s = self.in_flight.remove(call_id).unwrap_or_else(|| panic!("web: no call {call_id} in flight"));
        let reply = http::read_reply(&s, PATIENCE).unwrap_or_else(|| panic!("web: no answer to call {call_id}"));
        Self::outcome(&reply)
    }

    fn cancel(&mut self, call_id: &str) {
        let r = self.post("/api/cancel", &json!({"call_id": call_id}));
        assert_eq!(r.status, 200, "web: cancel {call_id}: {}", r.text());
    }

    fn events(&mut self, topics: &[&str], until: &dyn Fn(&Event) -> bool) -> Vec<Event> {
        let key = topics.join(",");
        let after = self.cursors.get(&key).copied().unwrap_or(0);
        let (status, mut r) = self.open_stream(Some(after), topics);
        assert_eq!(status, 200, "web: the event stream on {key:?}");
        let (mut out, t0) = (Vec::new(), Instant::now());
        loop {
            let left = PATIENCE.saturating_sub(t0.elapsed());
            let e = Self::next_event(&mut r, left).unwrap_or_else(|| panic!("web: the awaited event on {key:?} did not arrive; got {out:?}"));
            assert!(!e.is_gap(), "web: the test fell behind the ring: {}", e.data);
            self.cursors.insert(key.clone(), e.seq);
            let last = until(&e);
            out.push(e);
            if last {
                return out;
            }
        }
    }
}

/// The Web door on an equal context (the fixture root, `--no-settings`, `--port 0`, its
/// own `doors::door_dir("web", tag)`).
pub fn open(tag: &str) -> Option<Box<dyn Door>> {
    Some(Box::new(Web::open(tag)))
}

/// The `web` instance of a behaviour test inside `door_tests!`.
#[macro_export]
macro_rules! web_door_test {
    ($name:ident, $body:path) => {
        #[test]
        fn web() {
            let mut door = $crate::common::door_web::open(stringify!($name)).expect("the Web door");
            $body(door.as_mut());
        }
    };
}
