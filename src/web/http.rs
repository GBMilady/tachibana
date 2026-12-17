//! HTTP/1.1 as far as this server speaks it: a parser with limits and a writer that puts
//! the same policy headers on every response.
//!
//! The surface is deliberately small. Two methods are served; a body is read only when
//! its `Content-Length` says how long it is; `Transfer-Encoding` is refused; a request
//! target is taken as it is (nothing is decoded, nothing is joined to a directory: the
//! routes are a fixed table in `mod.rs`). Every limit is a deadline or a size checked
//! before more is read, and past a limit the connection gets a status, one fixed sentence,
//! and is closed.

use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::time::{Duration, Instant};

/// The request line: method, target and version.
pub const MAX_LINE: usize = 4 * 1024;
/// The header block after the request line.
pub const MAX_HEAD: usize = 16 * 1024;
pub const MAX_HEADER_LINES: usize = 64;
pub const MAX_BODY: usize = 8 * 1024 * 1024;
/// From the first byte of a request (for a new connection: from its accept) to the end of its head.
pub const HEAD_TIME: Duration = Duration::from_secs(10);
/// From the end of the head to the end of the body.
pub const BODY_TIME: Duration = Duration::from_secs(30);
/// Between two requests of one connection.
pub const IDLE_TIME: Duration = Duration::from_secs(60);
/// One write. A peer that stops reading does not hold a thread for longer.
pub const WRITE_TIME: Duration = Duration::from_secs(30);
/// How long unread request bytes are drained after a refusal, so the status arrives.
pub const LINGER_TIME: Duration = Duration::from_secs(2);

/// The headers every response carries, whatever it is: a page, a file, an answer of the
/// API or a refusal. No `Access-Control-*` header is ever among them.
///
/// Scripts remain strictly `'self'` with zero inline execution. Style elements allow only
/// `'self'` (or a per-request cryptographic nonce on the HTML document via `page_csp`),
/// while inline `style` attributes are allowed for third-party canvas/UI layout transforms
/// (React Flow, Radix Popper/Tooltip, TanStack Virtual).
pub const POLICY: [(&str, &str); 6] = [
    ("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; style-src-elem 'self'; style-src-attr 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Cache-Control", "no-store"),
];

/// Content-Security-Policy for the HTML document response, adding a per-request style nonce
/// for dynamic style-sheet engines (CodeMirror 6 `style-mod`). `script-src` stays strictly `'self'`.
pub fn page_csp(nonce: &str) -> String {
    format!(
        "default-src 'none'; script-src 'self'; style-src 'self' 'nonce-{nonce}'; style-src-elem 'self' 'nonce-{nonce}'; style-src-attr 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )
}

/// A request as it arrived: nothing decoded, header names in lower case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub method: String,
    /// The target up to its first `?`.
    pub path: String,
    /// What follows the first `?` (empty when there is none).
    pub query: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    /// The value of a header (the first of that name).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    /// The value of a query key (`a=1&b=2`; nothing is decoded).
    pub fn query_value(&self, key: &str) -> Option<&str> {
        self.query.split('&').find_map(|pair| {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            (k == key).then_some(v)
        })
    }

    /// The value of a cookie in the `Cookie` headers.
    pub fn cookie(&self, name: &str) -> Option<&str> {
        self.headers.iter().filter(|(n, _)| n == "cookie").flat_map(|(_, v)| v.split(';')).find_map(|pair| {
            let (k, v) = pair.trim().split_once('=')?;
            (k == name).then_some(v)
        })
    }
}

/// Why a request was not served: the status and one fixed sentence. Never a secret, never
/// a path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Refusal {
    pub status: u16,
    pub why: &'static str,
}

pub const fn refusal(status: u16, why: &'static str) -> Refusal {
    Refusal { status, why }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn is_token(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)
}

/// Reads a head (everything before the blank line) into a request without its body, and
/// the length of the body that follows.
pub fn parse_head(head: &[u8]) -> Result<(Request, usize), Refusal> {
    const BAD: Refusal = refusal(400, "The request is not HTTP/1.1 as this server reads it.");
    let line_end = find(head, b"\r\n").unwrap_or(head.len());
    if line_end > MAX_LINE {
        return Err(refusal(400, "The request line is too long."));
    }
    let line = std::str::from_utf8(&head[..line_end]).map_err(|_| BAD)?;
    let mut parts = line.split(' ');
    let (Some(method), Some(target), Some(version), None) = (parts.next(), parts.next(), parts.next(), parts.next()) else { return Err(BAD) };
    if method.is_empty() || method.len() > 16 || !method.bytes().all(|b| b.is_ascii_uppercase()) || version != "HTTP/1.1" {
        return Err(BAD);
    }
    if !target.starts_with('/') || !target.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return Err(BAD);
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let block = if line_end + 2 <= head.len() { &head[line_end + 2..] } else { &head[head.len()..] };
    if block.len() > MAX_HEAD {
        return Err(refusal(431, "The request's headers are too large."));
    }
    let mut headers: Vec<(String, String)> = Vec::new();
    if !block.is_empty() {
        let text = std::str::from_utf8(block).map_err(|_| BAD)?;
        for l in text.split("\r\n") {
            if headers.len() == MAX_HEADER_LINES {
                return Err(refusal(431, "The request has too many headers."));
            }
            // (a folded line, a bare line feed or return, a control character: none is read around)
            let Some((name, value)) = l.split_once(':') else { return Err(BAD) };
            if name.is_empty() || !name.bytes().all(is_token) || value.bytes().any(|b| (b < 0x20 && b != b'\t') || b == 0x7f) {
                return Err(BAD);
            }
            headers.push((name.to_ascii_lowercase(), value.trim_matches([' ', '\t']).to_string()));
        }
    }
    let count = |name: &str| headers.iter().filter(|(n, _)| n == name).count();
    if count("transfer-encoding") > 0 {
        return Err(refusal(400, "Transfer-Encoding is not accepted: send a Content-Length."));
    }
    if count("host") != 1 || count("content-length") > 1 {
        return Err(refusal(400, "The request needs one Host and at most one Content-Length."));
    }
    let length = match headers.iter().find(|(n, _)| n == "content-length") {
        None => 0,
        Some((_, v)) => {
            if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                return Err(BAD);
            }
            // (a length too long to be a number is too large, not malformed)
            match v.parse::<u64>() {
                Ok(n) if n <= MAX_BODY as u64 => n as usize,
                _ => return Err(refusal(413, "The request body is too large.")),
            }
        }
    };
    Ok((Request { method: method.to_string(), path: path.to_string(), query: query.to_string(), headers, body: Vec::new() }, length))
}

/// What reading the next request of a connection came to.
#[derive(Debug)]
pub enum Next {
    Request(Request),
    /// Refuse with this, then close.
    Refuse(Refusal),
    /// The peer closed, or said nothing between two requests: close without a word.
    Closed,
}

enum Fill {
    Data,
    Eof,
    Timeout,
    Failed,
}

/// One connection: the socket and what was read from it and not yet used.
pub struct Conn {
    pub stream: TcpStream,
    buf: Vec<u8>,
}

impl Conn {
    pub fn new(stream: TcpStream) -> Self {
        let _ = stream.set_write_timeout(Some(WRITE_TIME));
        let _ = stream.set_nodelay(true);
        Self { stream, buf: Vec::new() }
    }

    /// Reads once, waiting no longer than until `deadline`.
    fn fill(&mut self, deadline: Instant) -> Fill {
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || self.stream.set_read_timeout(Some(left)).is_err() {
                return Fill::Timeout;
            }
            let mut chunk = [0u8; 16 * 1024];
            return match self.stream.read(&mut chunk) {
                Ok(0) => Fill::Eof,
                Ok(n) => {
                    self.buf.extend_from_slice(&chunk[..n]);
                    Fill::Data
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => Fill::Timeout,
                Err(_) => Fill::Failed,
            };
        }
    }

    /// The next request. The budgets are deadlines, not timeouts of single reads: a peer
    /// that sends a byte a second runs out of time like one that sends nothing.
    pub fn read_request(&mut self, first: bool) -> Next {
        const SLOW: Refusal = refusal(408, "The request took too long to arrive.");
        let begun = Instant::now();
        if self.buf.is_empty() {
            match self.fill(begun + if first { HEAD_TIME } else { IDLE_TIME }) {
                Fill::Data => {}
                Fill::Timeout if first => return Next::Refuse(SLOW),
                _ => return Next::Closed,
            }
        }
        let deadline = if first { begun + HEAD_TIME } else { Instant::now() + HEAD_TIME };
        let end = loop {
            if let Some(i) = find(&self.buf, b"\r\n\r\n") {
                break i;
            }
            if find(&self.buf, b"\r\n").is_none() && self.buf.len() > MAX_LINE {
                return Next::Refuse(refusal(400, "The request line is too long."));
            }
            if self.buf.len() > MAX_LINE + MAX_HEAD + 8 {
                return Next::Refuse(refusal(431, "The request's headers are too large."));
            }
            match self.fill(deadline) {
                Fill::Data => {}
                Fill::Timeout => return Next::Refuse(SLOW),
                Fill::Eof | Fill::Failed => return Next::Closed,
            }
        };
        let (mut request, length) = match parse_head(&self.buf[..end]) {
            Ok(x) => x,
            Err(r) => return Next::Refuse(r),
        };
        let body_at = end + 4;
        let deadline = Instant::now() + BODY_TIME;
        while self.buf.len() < body_at + length {
            match self.fill(deadline) {
                Fill::Data => {}
                Fill::Timeout => return Next::Refuse(SLOW),
                Fill::Eof | Fill::Failed => return Next::Closed,
            }
        }
        request.body = self.buf[body_at..body_at + length].to_vec();
        self.buf.drain(..body_at + length);
        Next::Request(request)
    }

    /// Writes a response.
    pub fn send(&mut self, response: &Response, close: bool) -> std::io::Result<()> {
        let mut out = head(response.status, response.content_type, Some(response.body.len()), &response.headers, close).into_bytes();
        out.extend_from_slice(&response.body);
        self.stream.write_all(&out)?;
        self.stream.flush()
    }

    /// Writes a refusal and closes so that it arrives: the write half is shut and what the
    /// peer is still sending is read and dropped for a bounded time. (Closing with unread
    /// bytes in the socket makes the system reset the connection, and the peer may then
    /// never see the status.)
    pub fn refuse(&mut self, response: &Response) {
        if self.send(response, true).is_err() {
            return;
        }
        let _ = self.stream.shutdown(Shutdown::Write);
        let deadline = Instant::now() + LINGER_TIME;
        self.buf.clear();
        while let Fill::Data = self.fill(deadline) {
            self.buf.clear();
        }
    }
}

/// A response with a body of known length.
#[derive(Debug, Clone)]
pub struct Response {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
    pub headers: Vec<(&'static str, String)>,
}

pub const TEXT: &str = "text/plain; charset=utf-8";
pub const HTML: &str = "text/html; charset=utf-8";
pub const JSON: &str = "application/json";
pub const CSS: &str = "text/css; charset=utf-8";

impl Response {
    pub fn new(status: u16, content_type: &'static str, body: impl Into<Vec<u8>>) -> Self {
        Self { status, content_type, body: body.into(), headers: Vec::new() }
    }

    /// A status and one fixed sentence.
    pub fn text(status: u16, sentence: &str) -> Self {
        Self::new(status, TEXT, format!("{sentence}\n"))
    }

    pub fn json(value: &serde_json::Value) -> Self {
        Self::new(200, JSON, serde_json::to_vec(value).unwrap_or_else(|_| b"null".to_vec()))
    }

    pub fn with(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.headers.push((name, value.into()));
        self
    }
}

impl From<Refusal> for Response {
    fn from(r: Refusal) -> Self {
        Response::text(r.status, r.why)
    }
}

pub fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

/// The head of a response: the status line, the policy headers, the content type, the
/// length when there is one (a stream has none and ends when it is closed), and whether
/// the connection goes on.
pub fn head(status: u16, content_type: &str, length: Option<usize>, extra: &[(&'static str, String)], close: bool) -> String {
    let mut out = format!("HTTP/1.1 {status} {}\r\n", reason(status));
    for (name, value) in POLICY {
        if extra.iter().any(|(n, _)| n.eq_ignore_ascii_case(name)) {
            continue;
        }
        out.push_str(&format!("{name}: {value}\r\n"));
    }
    out.push_str(&format!("Content-Type: {content_type}\r\n"));
    if let Some(n) = length {
        out.push_str(&format!("Content-Length: {n}\r\n"));
    }
    for (name, value) in extra {
        out.push_str(&format!("{name}: {value}\r\n"));
    }
    out.push_str(if close { "Connection: close\r\n\r\n" } else { "Connection: keep-alive\r\n\r\n" });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(head: &str) -> Result<(Request, usize), Refusal> {
        parse_head(head.as_bytes())
    }

    fn status(head: &str) -> u16 {
        parse(head).err().map(|r| r.status).unwrap_or(200)
    }

    #[test]
    fn a_plain_request_is_read_as_it_is() {
        let (r, n) = parse("POST /api/call?x=1&k=abc HTTP/1.1\r\nHost: 127.0.0.1:7164\r\nContent-Length: 12\r\nX-Tachibana-Token:  t \r\nCookie: a=1; tachibana_7164=s3; b=2").unwrap();
        assert_eq!((r.method.as_str(), r.path.as_str(), r.query.as_str(), n), ("POST", "/api/call", "x=1&k=abc", 12));
        assert_eq!(r.header("host"), Some("127.0.0.1:7164"));
        assert_eq!(r.header("x-tachibana-token"), Some("t"));
        assert_eq!((r.query_value("k"), r.query_value("x"), r.query_value("y")), (Some("abc"), Some("1"), None));
        assert_eq!((r.cookie("tachibana_7164"), r.cookie("b"), r.cookie("c")), (Some("s3"), Some("2"), None));
        // nothing is decoded: an encoded slash stays three characters of one path
        let (r, _) = parse("GET /assets%2Fx/../y HTTP/1.1\r\nHost: h").unwrap();
        assert_eq!(r.path, "/assets%2Fx/../y");
    }

    #[test]
    fn what_is_not_this_servers_http_is_refused() {
        for head in [
            "GET / HTTP/1.0\r\nHost: h",
            "GET  / HTTP/1.1\r\nHost: h",
            "get / HTTP/1.1\r\nHost: h",
            "GET http://127.0.0.1/ HTTP/1.1\r\nHost: h",
            "GET * HTTP/1.1\r\nHost: h",
            "GET /a b HTTP/1.1\r\nHost: h",
            "GET /\u{e9} HTTP/1.1\r\nHost: h",
            "GET / HTTP/1.1",
            "GET / HTTP/1.1\r\nHost: h\r\nHost: h",
            "GET / HTTP/1.1\r\nHost: h\r\n folded: x",
            "GET / HTTP/1.1\r\nHost: h\r\nno colon",
            "GET / HTTP/1.1\r\nHost: h\r\nbad name: x",
            "GET / HTTP/1.1\r\nHost: h\r\nX: a\nb",
            "POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 1\r\nContent-Length: 1",
            "POST / HTTP/1.1\r\nHost: h\r\nContent-Length: -1",
            "POST / HTTP/1.1\r\nHost: h\r\nContent-Length: 1x",
            "POST / HTTP/1.1\r\nHost: h\r\nContent-Length: ",
            "POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked",
            "POST / HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: identity\r\nContent-Length: 1",
        ] {
            assert_eq!(status(head), 400, "{head:?}");
        }
    }

    #[test]
    fn the_limits_are_where_they_are_said_to_be() {
        let line = |n: usize| format!("GET /{} HTTP/1.1\r\nHost: h", "a".repeat(n - "GET / HTTP/1.1".len()));
        assert_eq!(status(&line(MAX_LINE)), 200);
        assert_eq!(status(&line(MAX_LINE + 1)), 400);
        let lines = |n: usize| format!("GET / HTTP/1.1\r\nHost: h{}", "\r\nX-A: b".repeat(n - 1));
        assert_eq!(status(&lines(MAX_HEADER_LINES)), 200);
        assert_eq!(status(&lines(MAX_HEADER_LINES + 1)), 431);
        let block = |n: usize| format!("GET / HTTP/1.1\r\nHost: h\r\nX-A: {}", "b".repeat(n - "Host: h\r\nX-A: ".len()));
        assert_eq!(status(&block(MAX_HEAD)), 200);
        assert_eq!(status(&block(MAX_HEAD + 1)), 431);
        let body = |n: usize| format!("POST / HTTP/1.1\r\nHost: h\r\nContent-Length: {n}");
        assert_eq!(parse(&body(MAX_BODY)).unwrap().1, MAX_BODY);
        assert_eq!(status(&body(MAX_BODY + 1)), 413);
        assert_eq!(status(&body(usize::MAX)), 413);
        assert_eq!(status(&format!("POST / HTTP/1.1\r\nHost: h\r\nContent-Length: {}", "9".repeat(40))), 413);
    }

    #[test]
    fn every_head_carries_the_policy_and_no_cors() {
        for (status, close) in [(200, false), (403, true), (404, true), (503, true)] {
            let h = head(status, TEXT, Some(3), &[("Set-Cookie", "a=b".to_string())], close);
            for (name, value) in POLICY {
                assert!(h.contains(&format!("\r\n{name}: {value}\r\n")), "{status}: {name}");
            }
            assert!(!h.to_ascii_lowercase().contains("access-control"));
            assert!(h.starts_with(&format!("HTTP/1.1 {status} ")) && h.ends_with("\r\n\r\n"));
            assert_eq!(h.contains("Connection: close"), close);
        }
        assert!(!head(200, "text/event-stream", None, &[], true).contains("Content-Length"));
        assert!(POLICY[0].1.contains("font-src 'self';"));
        assert!(page_csp("abcd").contains("font-src 'self';"));
    }
}
