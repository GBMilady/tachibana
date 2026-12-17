//! The web server, attacked and used over real sockets: the spawned binary
//! (`tachibana web`) and a client written on `std::net` that sends exactly the bytes a
//! test names, so that a test can send what no browser would.
//!
//! The first part is one test per rule of the server's security (the numbers are those of
//! the design's list; 14 and 15 are about the page's own source and belong to the page's
//! tests). The second part is the transport: envelopes, the event stream, clients, the
//! process's standard input and output, the page's files.
//!
//! Every server here runs on `--port 0`, the fixture root and a `HOME` of its own, with
//! `--no-settings` or a settings file in a temporary directory, and is stopped when its
//! test ends, failed or not (`Web`'s drop). Nothing reads the user's settings, and nothing
//! is written under a models root.

mod common;

use common::door_web::http::{self, Reply};
use common::door_web::Web;
use common::doors::{self, Door, Outcome, PATIENCE};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(30);

/// What every response must carry (the server's own table is private: these are the
/// values the design fixes, spelled out again).
const POLICY: [(&str, &str); 6] = [
    ("content-security-policy", "default-src 'none'; script-src 'self'; style-src 'self'; style-src-elem 'self'; style-src-attr 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
    ("x-content-type-options", "nosniff"),
    ("referrer-policy", "no-referrer"),
    ("cross-origin-resource-policy", "same-origin"),
    ("cross-origin-opener-policy", "same-origin"),
    ("cache-control", "no-store"),
];

fn headers<'a>(pairs: &'a [(String, String)]) -> Vec<(&'a str, &'a str)> {
    pairs.iter().map(|(n, v)| (n.as_str(), v.as_str())).collect()
}

/// The page's own headers for a request, with some replaced, removed (`None`) or added.
fn with(base: Vec<(String, String)>, changes: &[(&str, Option<&str>)]) -> Vec<(String, String)> {
    let mut out = base;
    for (name, value) in changes {
        out.retain(|(n, _)| !n.eq_ignore_ascii_case(name));
        if let Some(v) = value {
            out.push((name.to_string(), v.to_string()));
        }
    }
    out
}

/// A `POST /api/call` of `op` as the page sends it, with header changes.
fn call_with(w: &Web, op: &str, arguments: Value, changes: &[(&str, Option<&str>)]) -> Reply {
    let body = serde_json::to_vec(&json!({"op": op, "arguments": arguments})).unwrap();
    let h = with(w.api_headers(Some(&body)), changes);
    http::exchange(w.port, &http::raw("POST", "/api/call", &headers(&h), &body), WAIT).expect("an answer")
}

fn call(w: &Web, op: &str, arguments: Value) -> Value {
    let r = call_with(w, op, arguments, &[]);
    assert_eq!(r.status, 200, "{op}: {}", r.text());
    let v = r.json();
    assert_eq!(v["ok"], true, "{op}: {v}");
    v["result"].clone()
}

/// A `GET` with exactly these headers.
fn get_with(w: &Web, target: &str, h: &[(String, String)]) -> Reply {
    http::exchange(w.port, &http::raw("GET", target, &headers(h), b""), WAIT).expect("an answer")
}

fn page_headers(w: &Web) -> Vec<(String, String)> {
    vec![("Host".to_string(), w.host()), ("Cookie".to_string(), w.cookie.clone())]
}

/// The value of a session setting as `settings_get` shows it (none when it is not set).
fn session_value(w: &Web, key: &str) -> Value {
    call(w, "settings_get", json!({}))["session"].get(key).cloned().unwrap_or(Value::Null)
}

/// The labels of the memory-guard scopes the server's governor has.
fn scope_labels(w: &Web) -> Vec<String> {
    call(w, "resources", json!({}))["status"]["policy"]["sessions"].as_array().map(|s| s.iter().filter_map(|x| x["label"].as_str().map(str::to_string)).collect()).unwrap_or_default()
}

/// The secret of the cookie (after `name=`).
fn secret_of(cookie: &str) -> &str {
    cookie.split_once('=').map(|(_, v)| v).unwrap_or(cookie)
}

// ---- 1 -----------------------------------------------------------------------------------------------

#[test]
fn binds_loopback_only() {
    let w = Web::open("loopback");
    assert!(get_with(&w, "/", &page_headers(&w)).status == 200);
    // in process: the address a server says it listens on
    let ctx = doors::interactive_ctx();
    for port in [0u16] {
        let server = tachibana::web::start(ctx.clone(), tachibana::web::Options { port, ..Default::default() }).expect("the server starts");
        assert!(server.addr().ip().is_loopback() && server.addr().ip().to_string() == "127.0.0.1", "{}", server.addr());
        assert!(server.address().unwrap().starts_with(&format!("http://127.0.0.1:{}/?k=", server.addr().port())));
        server.stop();
    }
    // from outside loopback: the machine's own other address, when it has one
    let other = std::net::UdpSocket::bind("0.0.0.0:0").and_then(|s| s.connect("192.0.2.1:9").and_then(|_| s.local_addr())).map(|a| a.ip());
    match other {
        Ok(ip) if !ip.is_loopback() && !ip.is_unspecified() => {
            let reached = TcpStream::connect_timeout(&std::net::SocketAddr::new(ip, w.port), Duration::from_secs(2));
            assert!(reached.is_err(), "the server answers on {ip}:{}, which is not loopback", w.port);
        }
        _ => println!("SKIP(tool): web.rs::binds_loopback_only: this machine has no address but loopback"),
    }
}

// ---- 2 -----------------------------------------------------------------------------------------------

#[test]
fn no_cookie_no_answer() {
    let w = Web::open("no-cookie");
    let body = serde_json::to_vec(&json!({"op": "settings_set", "arguments": {"values": {"sampling.max_tokens": 7}, "scope": "session"}})).unwrap();
    let quit = b"{}".to_vec();
    for cookie in [None, Some("tachibana_1=0000"), Some(&*format!("{}0", w.cookie)), Some(&*w.cookie.replace('=', "=x"))] {
        let change: Vec<(&str, Option<&str>)> = vec![("Cookie", cookie)];
        let mut replies = Vec::new();
        for target in ["/", "/themes.css", "/assets/app.js", "/api/events?topics=", "/nope", "/?k=", "/?k=0000"] {
            replies.push((target, get_with(&w, target, &with(w.api_headers(None), &change))));
        }
        for (target, body) in [("/api/call", &body), ("/api/cancel", &body), ("/api/quit", &quit)] {
            let h = with(w.api_headers(Some(body)), &change);
            replies.push((target, http::exchange(w.port, &http::raw("POST", target, &headers(&h), body), WAIT).expect("an answer")));
        }
        for (target, r) in replies {
            assert_eq!(r.status, 403, "{target} with cookie {cookie:?}: {}", r.text());
            let text = r.text();
            assert!(!text.contains(secret_of(&w.cookie)) && !text.contains(&w.token), "{target}: a refusal names a secret");
            assert!(r.header("set-cookie").is_none(), "{target}: a refusal sets a cookie");
        }
    }
    // nothing ran, and the server was not stopped
    assert_eq!(session_value(&w, "sampling.max_tokens"), Value::Null);
}

// ---- 3 -----------------------------------------------------------------------------------------------

#[test]
fn the_code_works_once() {
    let (mut w, address) = Web::spawn("code", &["--no-settings"], &[]);
    let code = address.split("?k=").nth(1).unwrap().to_string();
    assert_eq!(code.len(), 64);
    let host = w.host();
    let follow = |target: &str| http::exchange(w.port, &http::raw("GET", target, &[("Host", &host)], b""), WAIT).expect("an answer");
    // wrong codes first: they neither open anything nor spend the real one
    let mut near = code.clone().into_bytes();
    near[63] = if near[63] == b'0' { b'1' } else { b'0' };
    for wrong in ["", "0", &code[..63], &format!("{code}0"), std::str::from_utf8(&near).unwrap(), &"f".repeat(64), &"f".repeat(3000)] {
        let r = follow(&format!("/?k={wrong}"));
        assert_eq!(r.status, 403, "a wrong code ({} characters) opened something", wrong.len());
        assert!(r.header("set-cookie").is_none());
    }
    let first = follow(&format!("/?k={code}"));
    assert_eq!(first.status, 200);
    let cookie = first.header("set-cookie").expect("the code sets the cookie").to_string();
    assert!(cookie.starts_with(&format!("tachibana_{}=", w.port)), "{cookie}");
    for attribute in ["; HttpOnly", "; SameSite=Strict", "; Path=/"] {
        assert!(cookie.contains(attribute), "{cookie}");
    }
    assert!(!cookie.contains("Domain") && !cookie.contains("Max-Age") && !cookie.contains("Expires"), "a session cookie, bound to this host: {cookie}");
    assert!(first.header("location").is_none(), "the hand-off is not a redirect");
    let (body, secret) = (first.text(), secret_of(cookie.split(';').next().unwrap()).to_string());
    assert!(secret.len() == 64 && secret != code);
    assert!(!body.contains(&code) && !body.contains(&secret), "{body}");
    assert!(body.contains("<meta http-equiv=\"refresh\" content=\"0;url=/\">") && !body.contains("<script"), "{body}");
    // spent
    let second = follow(&format!("/?k={code}"));
    assert_eq!(second.status, 403);
    assert!(second.header("set-cookie").is_none());
    // the session it opened works, and a fresh address opens another without ending it
    w.cookie = cookie.split(';').next().unwrap().to_string();
    let page = get_with(&w, "/", &page_headers(&w));
    assert_eq!(page.status, 200);
    w.token = page.text().split("<meta name=\"tachibana-token\" content=\"").nth(1).unwrap().split('"').next().unwrap().to_string();
    assert_eq!(call(&w, "tokenize", json!({"text": "x"}))["count"], 1);
    w.type_line("another");
    let fresh = w.printed().expect("a line on stdin prints a fresh address");
    assert!(fresh != address && fresh.starts_with(&format!("http://{host}/?k=")));
    let (cookie2, token2) = w.session(&fresh).expect("the fresh address opens a session");
    assert!(cookie2 != w.cookie && token2 != w.token);
    assert_eq!(call(&w, "tokenize", json!({"text": "x"}))["count"], 1, "the first session goes on");
    // a spent code in an address that carries a good cookie is the page, and sets nothing
    let again = get_with(&w, &format!("/?k={code}"), &page_headers(&w));
    assert!(again.status == 200 && again.header("set-cookie").is_none() && again.text().contains("tachibana-token"));
}

// ---- 4 -----------------------------------------------------------------------------------------------

#[test]
fn the_secret_is_never_in_an_address() {
    let (mut w, address) = Web::spawn("secret", &["--no-settings"], &[]);
    let host = w.host();
    let hand_off = http::exchange(w.port, &http::raw("GET", address.strip_prefix(&format!("http://{host}")).unwrap(), &[("Host", &host)], b""), WAIT).unwrap();
    w.cookie = hand_off.header("set-cookie").unwrap().split(';').next().unwrap().to_string();
    let index = get_with(&w, "/", &page_headers(&w));
    w.token = index.text().split("<meta name=\"tachibana-token\" content=\"").nth(1).unwrap().split('"').next().unwrap().to_string();
    let (secret, token) = (secret_of(&w.cookie).to_string(), w.token.clone());
    assert!(secret.len() == 64 && token.len() == 64 && secret != token);
    // the token is in the page's meta once, and the cookie's secret nowhere in a body
    assert_eq!(index.text().matches(&token).count(), 1);
    assert!(!index.text().contains(&secret));
    let mut seen = vec![("hand-off", hand_off), ("index", index)];
    seen.push(("themes", get_with(&w, "/themes.css", &page_headers(&w))));
    seen.push(("404", get_with(&w, "/nope", &page_headers(&w))));
    seen.push(("403", get_with(&w, "/", &[("Host".to_string(), host.clone())])));
    seen.push(("405", http::exchange(w.port, &http::raw("OPTIONS", "/api/call", &headers(&w.api_headers(None)), b""), WAIT).unwrap()));
    for op in ["settings_get", "resources", "models", "describe"] {
        seen.push((op, call_with(&w, op, json!({}), &[])));
    }
    seen.push(("bad token", call_with(&w, "tokenize", json!({"text": "x"}), &[("X-Tachibana-Token", Some("nope"))])));
    seen.push(("echo", call_with(&w, "tokenize", json!({"text": format!("{secret} {token}"), "nope": 1}), &[])));
    for (what, r) in &seen {
        assert!(r.header("location").is_none(), "{what}: a Location header");
        for (name, value) in &r.headers {
            let in_cookie = *what == "hand-off" && name == "set-cookie";
            assert!(in_cookie || !value.contains(&secret), "{what}: the cookie's secret is in the header {name}");
            assert!(!value.contains(&token), "{what}: the request token is in the header {name}");
        }
        let text = r.text();
        if *what != "echo" {
            assert!(!text.contains(&secret), "{what}: the cookie's secret is in the body");
            assert!(*what == "index" || !text.contains(&token), "{what}: the request token is in the body");
        }
        assert!(!text.contains("?k="), "{what}: an address with a code is in the body");
    }
}

// ---- 5 -----------------------------------------------------------------------------------------------

#[test]
fn foreign_host_is_refused() {
    let w = Web::open("host");
    let port = w.port;
    for host in [format!("evil.example:{port}"), "127.0.0.1.evil.example".to_string(), format!("127.0.0.1.evil.example:{port}"), "127.0.0.1".to_string(), "localhost".to_string(), format!("127.0.0.1:{}", port.wrapping_add(1)), format!("[::1]:{port}"), format!("0.0.0.0:{port}"), format!("127.1:{port}"), format!("LOCALHOST:{port}"), format!("127.0.0.1:{port}."), format!("user@127.0.0.1:{port}"), String::new()] {
        let r = call_with(&w, "settings_set", json!({"values": {"sampling.max_tokens": 7}, "scope": "session"}), &[("Host", Some(&host))]);
        assert_eq!(r.status, 403, "Host: {host:?}: {}", r.text());
        assert_eq!(get_with(&w, "/", &with(page_headers(&w), &[("Host", Some(&host))])).status, 403, "Host: {host:?}");
        assert_eq!(get_with(&w, "/api/events?topics=", &with(w.api_headers(None), &[("Host", Some(&host))])).status, 403, "Host: {host:?}");
    }
    assert_eq!(session_value(&w, "sampling.max_tokens"), Value::Null, "a refused request ran");
    // the server's two own names
    let local = format!("localhost:{port}");
    let r = call_with(&w, "tokenize", json!({"text": "x"}), &[("Host", Some(&local)), ("Origin", Some(&format!("http://{local}")))]);
    assert_eq!((r.status, r.json()["ok"].as_bool()), (200, Some(true)));
    // an origin that names the server's other name is not this request's origin
    let r = call_with(&w, "tokenize", json!({"text": "x"}), &[("Host", Some(&local))]);
    assert_eq!(r.status, 403, "Host localhost with Origin 127.0.0.1");
    // no Host at all, or two: not a request
    for head in [vec![("Cookie", w.cookie.as_str())], vec![("Host", w.host().leak() as &str), ("Host", "evil.example"), ("Cookie", w.cookie.as_str())]] {
        assert_eq!(http::exchange(port, &http::raw("GET", "/", &head, b""), WAIT).unwrap().status, 400);
    }
}

// ---- 6 -----------------------------------------------------------------------------------------------

#[test]
fn foreign_origin_is_refused() {
    let w = Web::open("origin");
    let port = w.port;
    let set = json!({"values": {"sampling.max_tokens": 7}, "scope": "session"});
    for origin in [Some(format!("http://127.0.0.1:{}", port.wrapping_add(1))), Some("null".to_string()), Some(format!("https://127.0.0.1:{port}")), Some(format!("http://localhost:{port}")), Some(format!("http://127.0.0.1:{port}/")), Some(format!("http://evil.example:{port}")), Some("http://127.0.0.1".to_string()), Some(String::new()), None] {
        let r = call_with(&w, "settings_set", set.clone(), &[("Origin", origin.as_deref())]);
        assert_eq!(r.status, 403, "Origin: {origin:?}: {}", r.text());
        let body = b"{}".to_vec();
        let h = with(w.api_headers(Some(&body)), &[("Origin", origin.as_deref())]);
        assert_eq!(http::exchange(port, &http::raw("POST", "/api/quit", &headers(&h), &body), WAIT).unwrap().status, 403, "quit with Origin: {origin:?}");
        // a GET that names a foreign origin is refused too; one that names none is a page load
        if let Some(o) = &origin {
            assert_eq!(get_with(&w, "/", &with(page_headers(&w), &[("Origin", Some(o))])).status, 403, "GET with Origin: {o:?}");
        }
    }
    assert_eq!(session_value(&w, "sampling.max_tokens"), Value::Null, "a refused request ran");
    call(&w, "settings_set", set);
    assert_eq!(session_value(&w, "sampling.max_tokens"), json!(7));
}

// ---- 7 -----------------------------------------------------------------------------------------------

#[test]
fn same_site_is_not_same_origin() {
    let (mut w, address) = Web::spawn("fetch-site", &["--no-settings"], &[]);
    let host = w.host();
    // the one exception: the code route takes a link clicked anywhere
    let target = address.strip_prefix(&format!("http://{host}")).unwrap();
    let hand_off = http::exchange(w.port, &http::raw("GET", target, &[("Host", &host), ("Sec-Fetch-Site", "cross-site")], b""), WAIT).unwrap();
    assert_eq!(hand_off.status, 200, "a link from another site spends the code");
    w.cookie = hand_off.header("set-cookie").unwrap().split(';').next().unwrap().to_string();
    let index = get_with(&w, "/", &with(page_headers(&w), &[("Sec-Fetch-Site", Some("none"))]));
    assert_eq!(index.status, 200, "an address typed by the user loads the page");
    w.token = index.text().split("<meta name=\"tachibana-token\" content=\"").nth(1).unwrap().split('"').next().unwrap().to_string();
    let set = json!({"values": {"sampling.max_tokens": 7}, "scope": "session"});
    for site in ["same-site", "cross-site", "none", "", "same-origin, same-origin", "SAME-ORIGIN"] {
        let r = call_with(&w, "settings_set", set.clone(), &[("Sec-Fetch-Site", Some(site))]);
        assert_eq!(r.status, 403, "Sec-Fetch-Site: {site:?} on the API: {}", r.text());
        assert_eq!(get_with(&w, "/api/events?topics=", &with(w.api_headers(None), &[("Sec-Fetch-Site", Some(site))])).status, 403, "the stream with {site:?}");
    }
    for site in ["same-site", "cross-site"] {
        for target in ["/", "/themes.css", "/assets/app.js"] {
            assert_eq!(get_with(&w, target, &with(page_headers(&w), &[("Sec-Fetch-Site", Some(site))])).status, 403, "{target} with {site}");
        }
    }
    assert_eq!(session_value(&w, "sampling.max_tokens"), Value::Null, "a refused request ran");
    // a browser too old to send the header is held by the other rules alone
    assert_eq!(call_with(&w, "tokenize", json!({"text": "x"}), &[("Sec-Fetch-Site", None)]).status, 200);
}

// ---- 8 -----------------------------------------------------------------------------------------------

#[test]
fn a_simple_request_cannot_call() {
    let w = Web::open("simple");
    let set = json!({"values": {"sampling.max_tokens": 7}, "scope": "session"});
    let jobs_before = call(&w, "jobs", json!({}));
    let wrong = w.token.replace(|c: char| c.is_ascii_digit(), "a");
    for (changes, status) in [
        (vec![("X-Tachibana-Token", None)], 403),
        (vec![("X-Tachibana-Token", Some(""))], 403),
        (vec![("X-Tachibana-Token", Some(wrong.as_str()))], 403),
        (vec![("X-Tachibana-Token", Some(secret_of(&w.cookie)))], 403),
        (vec![("Content-Type", Some("text/plain"))], 415),
        (vec![("Content-Type", Some("application/x-www-form-urlencoded"))], 415),
        (vec![("Content-Type", Some("multipart/form-data; boundary=x"))], 415),
        (vec![("Content-Type", None)], 415),
        (vec![("X-Tachibana-Client", None)], 400),
        (vec![("X-Tachibana-Client", Some("a window"))], 400),
    ] {
        for (op, arguments) in [("settings_set", set.clone()), ("bench", json!({"models": ["tiny-dense"], "new_tokens": 4, "repeats": 1, "warmup": 0, "seed": 1}))] {
            let r = call_with(&w, op, arguments, &changes);
            assert_eq!(r.status, status, "{op} with {changes:?}: {}", r.text());
        }
    }
    assert_eq!(session_value(&w, "sampling.max_tokens"), Value::Null, "a refused request set a value");
    assert_eq!(call(&w, "jobs", json!({}))["jobs"], jobs_before["jobs"], "a refused request started a job");
    // a charset beside the type is still the type
    assert_eq!(call_with(&w, "tokenize", json!({"text": "x"}), &[("Content-Type", Some("application/json; charset=utf-8"))]).status, 200);
    // a body that is not a call is refused before anything runs
    for body in ["", "x", "[]", "\"op\"", "{}", "{\"op\": 3}", "{\"op\": \"tokenize\", \"arguments\": []}", "{\"op\": \"tokenize\", \"arguments\": {\"text\": \"x\"}, \"more\": 1}", "{\"op\": \"tokenize\", \"call_id\": \"\"}", "{\"op\": \"tokenize\", \"scope\": 3}"] {
        let h = w.api_headers(Some(body.as_bytes()));
        let r = http::exchange(w.port, &http::raw("POST", "/api/call", &headers(&h), body.as_bytes()), WAIT).unwrap();
        assert_eq!(r.status, 400, "body {body:?}: {}", r.text());
    }
}

// ---- 9 -----------------------------------------------------------------------------------------------

#[test]
fn the_event_stream_needs_the_token() {
    let w = Web::open("stream-token");
    let target = "/api/events?topics=call:";
    for (changes, status) in [
        (vec![("X-Tachibana-Token", None)], 403),
        (vec![("X-Tachibana-Token", Some("0"))], 403),
        (vec![("Cookie", None)], 403),
        (vec![("X-Tachibana-Client", None)], 400),
    ] {
        let r = get_with(&w, target, &with(w.api_headers(None), &changes));
        assert_eq!(r.status, status, "{changes:?}: {}", r.text());
        assert!(r.header("content-type").map(|c| c.starts_with("text/plain")).unwrap_or(false));
    }
    for bad in ["/api/events?after=x", "/api/events?after=-1", "/api/events?topics=%zz", "/api/events?topics=%ff"] {
        assert_eq!(get_with(&w, bad, &w.api_headers(None)).status, 400, "{bad}");
    }
    // a `POST` is not how a stream is read
    let h = w.api_headers(Some(b"{}"));
    assert_eq!(http::exchange(w.port, &http::raw("POST", target, &headers(&h), b"{}"), WAIT).unwrap().status, 405);
    // with everything it asks for: a stream, and what happens next is on it
    let (status, mut stream) = w.open_stream(None, &["call:"]);
    assert_eq!(status, 200);
    call(&w, "tokenize", json!({"text": "x"}));
    let e = Web::next_event(&mut stream, WAIT).expect("an event of the call");
    assert!(e.topic.starts_with("call:") && e.seq > 0, "{e:?}");
}

// ---- 10, 11 ------------------------------------------------------------------------------------------

/// A response of every kind the server has: pages, files, answers of the API, and a
/// refusal of every status, the parser's included.
fn one_of_everything(w: &Web) -> Vec<(String, Reply)> {
    let mut out: Vec<(String, Reply)> = Vec::new();
    let cors = [("Origin", Some("https://evil.example")), ("Access-Control-Request-Method", Some("POST")), ("Access-Control-Request-Headers", Some("x-tachibana-token, content-type"))];
    let host = w.host();
    out.push(("index".into(), get_with(w, "/", &page_headers(w))));
    out.push(("themes".into(), get_with(w, "/themes.css", &page_headers(w))));
    out.push(("no asset".into(), get_with(w, "/assets/none.js", &page_headers(w))));
    out.push(("404".into(), get_with(w, "/nope", &page_headers(w))));
    out.push(("403 no cookie".into(), get_with(w, "/", &[("Host".to_string(), host.clone())])));
    out.push(("403 host".into(), get_with(w, "/", &with(page_headers(w), &[("Host", Some("evil.example"))]))));
    out.push(("403 origin".into(), get_with(w, "/", &with(page_headers(w), &cors[..1]))));
    out.push(("405 get".into(), get_with(w, "/api/call", &w.api_headers(None))));
    for target in ["/", "/api/call", "/api/events", "/nope", "*"] {
        for h in [with(w.api_headers(None), &cors), with(vec![("Host".to_string(), host.clone())], &cors)] {
            if let Some(r) = http::exchange(w.port, &http::raw("OPTIONS", target, &headers(&h), b""), WAIT) {
                out.push((format!("OPTIONS {target}"), r));
            }
        }
    }
    out.push(("call".into(), call_with(w, "tokenize", json!({"text": "x"}), &[])));
    out.push(("call, bad arguments".into(), call_with(w, "tokenize", json!({"bogus": 1}), &[])));
    out.push(("call, cors".into(), call_with(w, "tokenize", json!({"text": "x"}), &cors[1..])));
    out.push(("403 token".into(), call_with(w, "tokenize", json!({"text": "x"}), &[("X-Tachibana-Token", None)])));
    out.push(("415".into(), call_with(w, "tokenize", json!({"text": "x"}), &[("Content-Type", Some("text/plain"))])));
    out.push(("400 body".into(), w.post("/api/call", &json!([]))));
    out.push(("cancel".into(), w.post("/api/cancel", &json!({"call_id": "none"}))));
    out.push(("hand-off refused".into(), get_with(w, "/?k=0", &[("Host".to_string(), host.clone())])));
    // the parser's refusals
    out.push(("400 not http".into(), http::exchange(w.port, b"GET / HTTP/1.0\r\nHost: x\r\n\r\n", WAIT).unwrap()));
    out.push(("431".into(), http::exchange(w.port, format!("GET / HTTP/1.1\r\nHost: {host}\r\nX-A: {}\r\n\r\n", "a".repeat(17 * 1024)).as_bytes(), WAIT).unwrap()));
    out.push(("413".into(), http::exchange(w.port, format!("POST /api/call HTTP/1.1\r\nHost: {host}\r\nContent-Length: 9000000\r\n\r\n").as_bytes(), WAIT).unwrap()));
    out
}

#[test]
fn no_cors_headers_anywhere() {
    let w = Web::open("cors");
    let all = one_of_everything(&w);
    assert!(all.len() >= 25);
    for (what, r) in &all {
        for (name, _) in &r.headers {
            assert!(!name.starts_with("access-control"), "{what}: {name}");
        }
        if what.starts_with("OPTIONS") {
            let expected = if what.ends_with('*') { 400 } else { 405 };
            assert_eq!(r.status, expected, "{what}: {}", r.text());
        }
    }
    // and the stream's head
    let mut s = http::connect(w.port);
    s.write_all(&http::raw("GET", "/api/events?topics=", &headers(&with(w.api_headers(None), &[("Origin", Some(&w.origin_header()))])), b"")).unwrap();
    let mut r = std::io::BufReader::new(s);
    let (status, head) = http::read_head(&mut r).unwrap();
    assert_eq!(status, 200);
    assert!(head.iter().all(|(n, _)| !n.starts_with("access-control")));
}

#[test]
fn every_response_carries_the_policy() {
    let w = Web::open("policy");
    let mut seen_status = std::collections::BTreeSet::new();
    for (what, r) in one_of_everything(&w) {
        seen_status.insert(r.status);
        for (name, value) in POLICY {
            if what == "index" && name == "content-security-policy" {
                let body = r.text();
                let marker = "<meta name=\"tachibana-csp-nonce\" content=\"";
                let start = body.find(marker).expect("index carries tachibana-csp-nonce meta") + marker.len();
                let end = body[start..].find('"').expect("closing quote") + start;
                let nonce = &body[start..end];
                assert_eq!(nonce.len(), 32, "nonce should be 32 hex chars: {nonce}");
                assert!(nonce.bytes().all(|b| b.is_ascii_hexdigit()), "nonce must be hex: {nonce}");
                let expected = format!(
                    "default-src 'none'; script-src 'self'; style-src 'self' 'nonce-{nonce}'; style-src-elem 'self' 'nonce-{nonce}'; style-src-attr 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
                );
                assert_eq!(r.header(name), Some(expected.as_str()), "index CSP mismatch");
            } else {
                assert_eq!(r.header(name), Some(value), "{what} ({}): {name}", r.status);
            }
            assert_eq!(r.headers.iter().filter(|(n, _)| n == name).count(), 1, "{what}: {name} once");
        }
        assert!(r.header("content-type").is_some() && r.header("content-length").is_some(), "{what}");
        assert!(r.header("server").is_none() && r.header("x-powered-by").is_none(), "{what}: the server names itself");
    }
    // Two GET / responses carry distinct per-request CSP nonces.
    let idx1 = get_with(&w, "/", &page_headers(&w));
    let idx2 = get_with(&w, "/", &page_headers(&w));
    assert_ne!(idx1.header("content-security-policy"), idx2.header("content-security-policy"), "CSP nonces must rotate per request");
    for status in [200, 400, 403, 404, 405, 413, 415, 431] {
        assert!(seen_status.contains(&status), "no response with status {status} was looked at: {seen_status:?}");
    }
    let (status, mut stream) = w.open_stream(None, &[]);
    assert_eq!(status, 200);
    drop(stream.get_mut().shutdown(std::net::Shutdown::Both));
    let mut s = http::connect(w.port);
    s.write_all(&http::raw("GET", "/api/events?topics=", &headers(&w.api_headers(None)), b"")).unwrap();
    let mut r = std::io::BufReader::new(s);
    let (_, head) = http::read_head(&mut r).unwrap();
    for (name, value) in POLICY {
        assert_eq!(head.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str()), Some(value), "the stream: {name}");
    }
    assert_eq!(head.iter().find(|(n, _)| n == "content-type").map(|(_, v)| v.as_str()), Some("text/event-stream"));
}

// ---- 12 ----------------------------------------------------------------------------------------------

#[test]
fn parser_limits() {
    let w = Web::open("limits");
    let host = w.host();
    let alive = |what: &str| assert_eq!(call(&w, "tokenize", json!({"text": "x"}))["count"], 1, "the server stopped serving after {what}");
    let one = |what: &str, request: Vec<u8>, status: u16| {
        let r = http::exchange(w.port, &request, WAIT).unwrap_or_else(|| panic!("{what}: the connection was closed without a status"));
        assert_eq!(r.status, status, "{what}: {}", r.text());
        assert_eq!(r.header("connection"), Some("close"), "{what}");
        alive(what);
    };
    one("a 5 KiB request line", format!("GET /{} HTTP/1.1\r\nHost: {host}\r\n\r\n", "a".repeat(5 * 1024)).into_bytes(), 400);
    one("a request line that never ends", format!("GET /{}", "a".repeat(6 * 1024)).into_bytes(), 400);
    one("65 header lines", format!("GET / HTTP/1.1\r\nHost: {host}\r\n{}\r\n", "X-A: b\r\n".repeat(64)).into_bytes(), 431);
    one("a 17 KiB head", format!("GET / HTTP/1.1\r\nHost: {host}\r\nX-A: {}\r\n\r\n", "b".repeat(17 * 1024)).into_bytes(), 431);
    one("a head that never ends", format!("GET / HTTP/1.1\r\nHost: {host}\r\n{}", "X-A: b\r\n".repeat(4000)).into_bytes(), 431);
    // a 9 MiB body, all of it sent: refused on its length alone, and the status arrives
    let mut big = w.post_bytes("/api/call", &json!({"op": "tokenize", "arguments": {"text": "x".repeat(9 * 1024 * 1024)}}));
    one("a 9 MiB body", std::mem::take(&mut big), 413);
    let h = with(w.api_headers(Some(b"")), &[("Content-Length", None), ("Transfer-Encoding", Some("chunked"))]);
    one("a chunked body", http::raw("POST", "/api/call", &headers(&h), b"2\r\n{}\r\n0\r\n\r\n"), 400);
    let mut h = w.api_headers(Some(b"{}"));
    h.push(("Content-Length".to_string(), "2".to_string()));
    one("two Content-Lengths", http::raw("POST", "/api/call", &headers(&h), b"{}"), 400);
    one("a negative Content-Length", http::raw("POST", "/api/call", &headers(&with(w.api_headers(Some(b"{}")), &[("Content-Length", Some("-2"))])), b"{}"), 400);
    one("a folded header", format!("GET / HTTP/1.1\r\nHost: {host}\r\nX-A: a\r\n b\r\n\r\n").into_bytes(), 400);
    one("HTTP/1.0", format!("GET / HTTP/1.0\r\nHost: {host}\r\n\r\n").into_bytes(), 400);
    one("not HTTP", b"\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03 hello\r\n\r\n".to_vec(), 400);
    // 33 connections: the 33rd gets its status while 32 are held open, and then a place is free again
    {
        let held: Vec<TcpStream> = (0..32).map(|_| http::connect(w.port)).collect();
        // (a connection counts once the server has taken it: the next request on the first shows it has)
        let mut first = &held[0];
        first.write_all(&http::raw("GET", "/themes.css", &headers(&page_headers(&w)), b"")).unwrap();
        assert_eq!(http::read_reply(first, WAIT).map(|r| r.status), Some(200));
        let t0 = Instant::now();
        let r = loop {
            let r = http::exchange(w.port, &http::raw("GET", "/", &headers(&page_headers(&w)), b""), WAIT);
            match r {
                Some(r) if r.status == 503 => break r,
                _ => assert!(t0.elapsed() < Duration::from_secs(5), "the 33rd connection was served"),
            }
        };
        assert_eq!(r.header("connection"), Some("close"));
        for (name, value) in POLICY {
            assert_eq!(r.header(name), Some(value), "the 503: {name}");
        }
        drop(held);
    }
    let t0 = Instant::now();
    while http::exchange(w.port, &http::raw("GET", "/themes.css", &headers(&page_headers(&w)), b""), WAIT).map(|r| r.status) != Some(200) {
        assert!(t0.elapsed() < Duration::from_secs(10), "no place came free after the held connections closed");
        std::thread::sleep(Duration::from_millis(20));
    }
    alive("33 connections");
    // a head sent one byte a second: the budget is a deadline, so it runs out
    let mut s = http::connect(w.port);
    let slow = format!("GET / HTTP/1.1\r\nHost: {host}\r\nCookie: {}\r\n\r\n", w.cookie).into_bytes();
    let t0 = Instant::now();
    let mut reply = None;
    for b in &slow {
        if s.write_all(&[*b]).is_err() {
            break;
        }
        s.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        let mut probe = [0u8; 1];
        match s.peek(&mut probe) {
            Ok(n) if n > 0 => {
                reply = http::read_reply(&s, WAIT);
                break;
            }
            Ok(_) => break,
            Err(_) => {}
        }
        assert!(t0.elapsed() < Duration::from_secs(25), "a head sent a byte a second was waited for past its budget");
    }
    let reply = reply.expect("the slow head gets a status");
    assert_eq!(reply.status, 408, "{}", reply.text());
    assert!(t0.elapsed() >= Duration::from_secs(9) && t0.elapsed() < Duration::from_secs(16), "after {:?}", t0.elapsed());
    alive("a slow head");
    // a body that stops arriving is closed in its time too; here only that the server goes on
    let mut half = http::connect(w.port);
    half.write_all(&w.post_bytes("/api/call", &json!({"op": "tokenize", "arguments": {"text": "abcdef"}}))[..120]).unwrap();
    alive("half a request");
    drop(half);
}

// ---- 13 ----------------------------------------------------------------------------------------------

#[test]
fn only_known_routes() {
    let assets = doors::door_dir("web", "routes-assets");
    std::fs::create_dir_all(assets.join("assets/deep")).unwrap();
    std::fs::write(assets.join("index.html"), "<!doctype html><html><head></head><body>built page</body></html>").unwrap();
    std::fs::write(assets.join("outside.txt"), "outside the assets directory").unwrap();
    std::fs::write(assets.join("assets/app.js"), "console.log(1)").unwrap();
    std::fs::write(assets.join("assets/selftest-1.js"), "selftest").unwrap();
    std::fs::write(assets.join("assets/deep/inner.js"), "deep").unwrap();
    std::fs::write(assets.join("assets/tool.exe"), "no").unwrap();
    let w = Web::start("routes", &["--no-settings", "--assets", assets.to_str().unwrap()], &[]);
    let get = |target: &str| get_with(&w, target, &page_headers(&w));
    for target in [
        "/../Cargo.toml", "/js/../../x", "//", "///", "/.", "/..", "/%2e%2e/Cargo.toml", "/index.html", "/outside.txt", "/assets", "/assets/", "/assets/.", "/assets/..", "/assets/../index.html", "/assets/../outside.txt",
        "/assets/..%2Foutside.txt", "/assets/%2e%2e/outside.txt", "/assets%2Fapp.js", "/assets/deep/inner.js", "/assets/deep%2Finner.js", "/assets/deep", "/assets//app.js", "/assets/app.js/", "/assets/APP.JS", "/assets/app.js%00",
        "/assets/tool.exe", "/assets/selftest-1.js", "/assets/missing.js", "/api", "/api/", "/api/call/", "/api/call/x", "/API/call", "/themes.css/", "/favicon.ico", "/.git/config", "/assets/.env",
    ] {
        let r = get(target);
        assert_eq!(r.status, 404, "{target}: {}", r.text());
        assert!(!r.text().contains("outside") && !r.text().contains("deep"), "{target}");
    }
    // a query changes nothing about which file is meant
    assert_eq!(get("/assets/app.js?x=../../outside.txt").text(), "console.log(1)");
    assert_eq!(get("/assets/app.js").header("content-type"), Some("text/javascript; charset=utf-8"));
    assert!(get("/").text().contains("built page") && get("/?selftest=1").text().contains("built page"));
    // a target that is no path is no request
    for target in ["assets/app.js", "http://127.0.0.1/assets/app.js", "*", "/a b"] {
        assert_eq!(http::exchange(w.port, &http::raw("GET", target, &headers(&page_headers(&w)), b""), WAIT).unwrap().status, 400, "{target}");
    }
    // methods a route does not take
    for (method, target) in [("POST", "/"), ("HEAD", "/"), ("PUT", "/api/call"), ("DELETE", "/api/call"), ("GET", "/api/quit"), ("GET", "/api/cancel"), ("TRACE", "/"), ("PATCH", "/themes.css")] {
        let h = with(w.api_headers(Some(b"{}")), &[]);
        let r = http::exchange(w.port, &http::raw(method, target, &headers(&h), b"{}"), WAIT).unwrap();
        assert_eq!(r.status, 405, "{method} {target}: {}", r.text());
        assert!(r.header("allow").is_some());
    }
    // the self-test chunk is served only by a server that was started for it
    let st = Web::start("routes-selftest", &["--no-settings", "--assets", assets.to_str().unwrap(), "--selftest"], &[]);
    assert_eq!(get_with(&st, "/assets/selftest-1.js", &page_headers(&st)).text(), "selftest");
    drop((w, st));
    let _ = std::fs::remove_dir_all(&assets);
}

// ---- 16 ----------------------------------------------------------------------------------------------

#[test]
fn quit_is_graceful() {
    let mut w = Web::open("quit");
    let out = w.dir().join("bench");
    call(&w, "model_info", json!({"model": "tiny-dense"}));
    let job = call(&w, "bench", json!({"models": ["tiny-dense", "tiny-moe"], "new_tokens": 2000, "repeats": 200, "warmup": 0, "seed": 1, "out_dir": out.to_str().unwrap()}));
    let job_id = job["job_id"].as_str().expect("the job's status").to_string();
    let (status, mut stream) = w.open_stream(None, &["job:", "call:"]);
    assert_eq!(status, 200);
    let big = "the wired is a second layer of reality ".repeat(60_000);
    let in_flight = w.begin("score", json!({"model": "tiny-dense", "text": big}));
    // wait until the in-flight call is registered on the bus so /api/quit cannot beat its 2.3 MB body parse
    let call_topic = tachibana::bus::call_topic(&in_flight);
    let t0 = Instant::now();
    loop {
        assert!(t0.elapsed() < WAIT, "in-flight call never started");
        if let Some(ev) = Web::next_event(&mut stream, Duration::from_secs(1)) {
            if ev.topic == call_topic && ev.kind == "started" {
                break;
            }
        }
    }
    // wait until the job runs, so that it is a running job that is stopped
    let t0 = Instant::now();
    while call(&w, "job_status", json!({"job_id": job_id}))["state"] == "queued" {
        assert!(t0.elapsed() < WAIT, "the job never started");
        std::thread::sleep(Duration::from_millis(10));
    }
    let r = w.post("/api/quit", &json!({}));
    assert_eq!((r.status, r.json()), (200, json!({"ok": true})));
    assert_eq!(w.end(&in_flight), Outcome::Cancelled, "a call in flight is answered as cancelled before the server goes");
    assert_eq!(w.exited(Duration::from_secs(20)), Some(0), "the process ends, and with 0");
    // the stream ended with the server, and the job recorded that it was cancelled
    let t0 = Instant::now();
    while Web::next_event(&mut stream, Duration::from_secs(5)).is_some() {
        assert!(t0.elapsed() < WAIT);
    }
    let status: Value = serde_json::from_str(&std::fs::read_to_string(out.join(&job_id).join("status.json")).expect("the job's status file")).unwrap();
    assert_eq!(status["state"], "cancelled", "{status}");
    assert!(TcpStream::connect(("127.0.0.1", w.port)).is_err(), "nothing listens after the stop");
    assert!(w.printed_more(Duration::from_millis(100)).is_none(), "stdout carried more than the address");
}

// ---- the transport ------------------------------------------------------------------------------------

#[test]
fn a_call_answers_200_with_one_envelope_per_outcome() {
    let mut w = Web::open("envelope");
    let ok = call_with(&w, "tokenize", json!({"text": "The Wired", "bos": true}), &[]);
    assert_eq!(ok.header("content-type"), Some("application/json"));
    let v = ok.json();
    assert_eq!(v.as_object().unwrap().keys().collect::<Vec<_>>(), ["ok", "result"]);
    assert_eq!(v["result"]["count"], 5);
    // the result is the op's own object: what the in-process door returns for the same call
    let mut local = doors::InProcess::open("envelope");
    let same = local.call("tokenize", json!({"text": "The Wired", "bos": true})).ok("tokenize");
    assert_eq!(doors::scrub(&v["result"], w.dir(), &w.client), doors::scrub(&same, local.dir(), &local.client()));
    for (op, arguments, kind, says) in [
        ("tokenize", json!({"bogus": 1}), "bad_args", "bogus"),
        ("no_such_op", json!({}), "bad_args", "unknown operation"),
        ("job_status", json!({"job_id": "nope"}), "failed", "no job"),
    ] {
        let r = call_with(&w, op, arguments, &[]);
        assert_eq!(r.status, 200, "{op}: a request that reached the op answers 200");
        let v = r.json();
        assert_eq!((v["ok"].as_bool(), v["error"]["kind"].as_str()), (Some(false), Some(kind)), "{op}: {v}");
        assert!(v["error"]["message"].as_str().unwrap().contains(says) && v.get("result").is_none(), "{op}: {v}");
    }
    // cancelled: a long call, stopped through the other route
    call(&w, "model_info", json!({"model": "tiny-dense"}));
    let id = w.begin("score", json!({"model": "tiny-dense", "text": "the wired is a second layer of reality ".repeat(60_000)}));
    let t0 = Instant::now();
    loop {
        let c = w.post("/api/cancel", &json!({"call_id": id})).json();
        assert_eq!(c["ok"], true);
        if c["cancelled"] == true {
            break;
        }
        assert!(t0.elapsed() < WAIT, "the call never showed up to be cancelled");
    }
    assert_eq!(w.end(&id), Outcome::Cancelled);
    assert_eq!(w.post("/api/cancel", &json!({"call_id": id})).json(), json!({"ok": true, "cancelled": false}), "a call that has ended is not there to cancel");
    // refused by the memory guard: the assessment comes with it
    // (a machine with an absurd headroom: every plan is short of memory, on any machine)
    let starved = Web::start("envelope-starved", &["--no-settings"], &[("TACHIBANA_MEM_HEADROOM_MB", "1000000000")]);
    let r = call_with(&starved, "generate", json!({"model": "tiny-dense", "prompt": "x", "max_tokens": 2, "seed": 1}), &[]).json();
    assert_eq!((r["ok"].as_bool(), r["error"]["kind"].as_str()), (Some(false), Some("resource_refused")), "{r}");
    assert!(r["error"]["assessment"].is_object() && r["error"]["message"].is_string(), "{r}");
    // a scope is the caller's memory-guard scope
    let scoped = serde_json::to_vec(&json!({"op": "resources", "arguments": {}, "scope": "arena"})).unwrap();
    let r = http::exchange(w.port, &http::raw("POST", "/api/call", &headers(&w.api_headers(Some(&scoped))), &scoped), WAIT).unwrap();
    assert_eq!(r.json()["ok"], true, "{}", r.text());
    // cancel bodies that are not cancels
    for body in ["{}", "[]", "{\"call_id\": 3}", "{\"call_id\": \"\"}", "{\"call_id\": \"a\", \"more\": 1}"] {
        let h = w.api_headers(Some(body.as_bytes()));
        assert_eq!(http::exchange(w.port, &http::raw("POST", "/api/cancel", &headers(&h), body.as_bytes()), WAIT).unwrap().status, 400, "{body}");
    }
}

#[test]
fn one_connection_serves_many_requests() {
    let w = Web::open("keep-alive");
    let mut s = http::connect(w.port);
    for i in 0..20 {
        let text = format!("request {i}");
        s.write_all(&w.post_bytes("/api/call", &json!({"op": "tokenize", "arguments": {"text": text}}))).unwrap();
        let r = http::read_reply(&s, WAIT).expect("an answer on the same connection");
        assert_eq!(r.header("connection"), Some("keep-alive"));
        assert_eq!(r.json()["result"]["text"], text, "{}", r.text());
    }
    // two requests written at once are answered in order
    let mut two = w.post_bytes("/api/call", &json!({"op": "tokenize", "arguments": {"text": "first"}}));
    two.extend(w.post_bytes("/api/call", &json!({"op": "tokenize", "arguments": {"text": "second"}})));
    s.write_all(&two).unwrap();
    s.set_read_timeout(Some(WAIT)).unwrap();
    let mut r = std::io::BufReader::new(&s);
    for text in ["first", "second"] {
        let (status, head) = http::read_head(&mut r).unwrap();
        let length: usize = head.iter().find(|(n, _)| n == "content-length").unwrap().1.parse().unwrap();
        let mut body = vec![0u8; length];
        r.read_exact(&mut body).unwrap();
        assert_eq!((status, serde_json::from_slice::<Value>(&body).unwrap()["result"]["text"].as_str()), (200, Some(text)));
    }
}

#[test]
fn the_event_stream_resumes_from_a_cursor() {
    let w = Web::open("resume");
    for text in ["a", "b", "c"] {
        call(&w, "tokenize", json!({"text": text}));
    }
    // from the start: everything so far, in order
    let (_, mut all) = w.open_stream(Some(0), &["call:"]);
    let mut seen = Vec::new();
    while seen.len() < 6 {
        seen.push(Web::next_event(&mut all, WAIT).expect("the events of three calls"));
    }
    assert!(seen.windows(2).all(|p| p[0].seq < p[1].seq));
    assert_eq!(seen.iter().map(|e| e.kind).collect::<Vec<_>>(), ["started", "finished", "started", "finished", "started", "finished"]);
    assert!(seen.iter().all(|e| e.topic.starts_with("call:") && e.data.is_object()));
    // from a cursor: only what came after it
    let (_, mut rest) = w.open_stream(Some(seen[3].seq), &["call:"]);
    assert_eq!(Web::next_event(&mut rest, WAIT).unwrap(), seen[4]);
    assert_eq!(Web::next_event(&mut rest, WAIT).unwrap(), seen[5]);
    // with no cursor: from now on
    let (_, mut now) = w.open_stream(None, &["call:"]);
    assert!(Web::next_event(&mut now, Duration::from_millis(300)).is_none(), "nothing is replayed to a reader that names no cursor");
    call(&w, "tokenize", json!({"text": "d"}));
    let next = Web::next_event(&mut now, WAIT).unwrap();
    assert!(next.seq > seen[5].seq && next.kind == "started");
    assert_eq!(Web::next_event(&mut rest, WAIT).unwrap(), next, "an open stream goes on");
    // topics are prefixes: a stream of another topic has none of this
    let (_, mut other) = w.open_stream(Some(0), &["job:", "run:"]);
    assert!(Web::next_event(&mut other, Duration::from_millis(300)).is_none());
    // a cursor from another life of the server: one gap, then the stream goes on
    let (_, mut stale) = w.open_stream(Some(next.seq + 1_000_000), &["call:"]);
    let gap = Web::next_event(&mut stale, WAIT).unwrap();
    assert!(gap.is_gap() && gap.data["from"] == 1, "{gap:?}");
    call(&w, "tokenize", json!({"text": "e"}));
    assert_eq!(Web::next_event(&mut stale, WAIT).unwrap().kind, "started");
}

#[test]
fn a_reader_that_fell_behind_the_ring_is_told() {
    let w = Web::open("ring");
    // one stream that follows the calls: each call is two events, so the last one read
    // says how far the stream has come
    let (_, mut tail) = w.open_stream(None, &["call:"]);
    let mut last = 0;
    let mut after_calls = |n: usize| {
        for _ in 0..2 * n {
            last = Web::next_event(&mut tail, WAIT).expect("the events of a call").seq;
        }
        last
    };
    // runs are the cheapest events there are: a token each
    let (t0, mut runs) = (Instant::now(), 0);
    let end = loop {
        let id = call(&w, "run_start", json!({"sides": [{"model": "tiny-dense"}, {"model": "tiny-moe"}], "prompt": "The Wired is", "max_tokens": 4096, "seed": runs, "pace": false}))["run_id"].as_str().unwrap().to_string();
        let state = call(&w, "run_state", json!({"run_id": id, "tokens": false, "wait_ms": 25000}));
        assert_ne!(state["state"], "running", "{state}");
        call(&w, "run_close", json!({"run_id": id}));
        runs += 1;
        let last = after_calls(3);
        if last > tachibana::bus::RING as u64 + 1000 {
            break last;
        }
        assert!(t0.elapsed() < PATIENCE, "{runs} runs did not fill the ring ({last} events)");
    };
    let (_, mut s) = w.open_stream(Some(1), &[]);
    let gap = Web::next_event(&mut s, WAIT).expect("the gap");
    assert!(gap.is_gap(), "{gap:?}");
    let (from, to) = (gap.data["from"].as_u64().unwrap(), gap.data["to"].as_u64().unwrap());
    assert!(from == 2 && to >= end - tachibana::bus::RING as u64 && to < end, "{gap:?} with {end} events after {runs} runs");
    // then what is still held, in order and without a hole, up to where the stream was
    let mut expect = to + 1;
    while expect <= end {
        let e = Web::next_event(&mut s, WAIT).unwrap_or_else(|| panic!("event {expect} of {end}"));
        assert_eq!(e.seq, expect);
        expect += 1;
    }
}

#[test]
fn two_windows_are_two_clients() {
    let mut a = Web::open("windows");
    // a second window of the same browser: the same session, another client id
    let b_client = "window-b";
    let as_b = |op: &str, arguments: Value| {
        let body = serde_json::to_vec(&json!({"op": op, "arguments": arguments})).unwrap();
        let h = with(a.api_headers(Some(&body)), &[("X-Tachibana-Client", Some(b_client))]);
        let v = http::exchange(a.port, &http::raw("POST", "/api/call", &headers(&h), &body), WAIT).unwrap().json();
        assert_eq!(v["ok"], true, "{op}: {v}");
        v["result"].clone()
    };
    let run = call(&a, "run_start", json!({"sides": [{"model": "tiny-dense"}], "prompt": "The Wired is", "max_tokens": 4, "seed": 5, "pace": false}));
    let run_id = run["run_id"].as_str().unwrap().to_string();
    let ids = |v: &Value| v["runs"].as_array().map(|r| r.iter().map(|x| x["run_id"].as_str().unwrap().to_string()).collect::<Vec<_>>()).unwrap_or_default();
    assert_eq!(ids(&call(&a, "run_state", json!({}))), [run_id.clone()]);
    assert!(ids(&as_b("run_state", json!({}))).is_empty(), "a run belongs to the window that started it");
    // what is the app's is shared: a session value set in one window is read in the other
    as_b("settings_set", json!({"values": {"sampling.max_tokens": 9}, "scope": "session"}));
    assert_eq!(session_value(&a, "sampling.max_tokens"), json!(9));
    // each window has its own memory-guard scope, named after it
    let scopes = scope_labels(&a);
    assert!(scopes.contains(&a.client) && scopes.contains(&b_client.to_string()), "{scopes:?}");
    assert_eq!(call(&a, "resources", json!({}))["session"]["label"], a.client);
    assert_eq!(as_b("resources", json!({}))["session"]["label"], b_client);
    // and the change the second window made reached the first window's stream
    let events = a.events(&["settings"], &|e| e.kind == "changed");
    assert_eq!(events.last().unwrap().topic, "settings");
}

#[test]
fn a_window_that_goes_away_loses_its_runs() {
    let mut w = Web::start("gone", &["--no-settings", "--client-grace", "1"], &[]);
    let gone = "window-gone";
    let as_gone = |w: &Web, op: &str, arguments: Value| {
        let body = serde_json::to_vec(&json!({"op": op, "arguments": arguments})).unwrap();
        let h = with(w.api_headers(Some(&body)), &[("X-Tachibana-Client", Some(gone))]);
        let v = http::exchange(w.port, &http::raw("POST", "/api/call", &headers(&h), &body), WAIT).unwrap().json();
        assert_eq!(v["ok"], true, "{op}: {v}");
        v["result"].clone()
    };
    // the window: a stream, a run at N64 pace (it would take minutes), a session policy
    let h = with(w.api_headers(None), &[("X-Tachibana-Client", Some(gone))]);
    let mut stream = http::connect(w.port);
    stream.write_all(&http::raw("GET", "/api/events?topics=run:", &headers(&h), b"")).unwrap();
    let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
    assert_eq!(http::read_head(&mut reader).map(|(s, _)| s), Some(200));
    let run_id = as_gone(&w, "run_start", json!({"sides": [{"model": "tiny-dense"}], "prompt": "The Wired is", "max_tokens": 4096, "seed": 5, "pace": true}))["run_id"].as_str().unwrap().to_string();
    assert_eq!(as_gone(&w, "run_state", json!({"run_id": run_id, "tokens": false}))["state"], "running");
    let labels = scope_labels;
    as_gone(&w, "resources_policy", json!({"scope": "session", "policy": "off"}));
    assert_eq!(as_gone(&w, "resources", json!({}))["session"]["policy"], "off");
    assert!(labels(&w).contains(&gone.to_string()));
    // while its stream is open it is there, however long the grace time
    std::thread::sleep(Duration::from_millis(2500));
    assert_eq!(as_gone(&w, "run_state", json!({"run_id": run_id, "tokens": false}))["state"], "running", "a window with an open stream was dropped");
    // the window closes
    drop(reader);
    stream.shutdown(std::net::Shutdown::Both).unwrap();
    drop(stream);
    let closed = w.events(&["run:"], &|e| e.kind == "closed" && e.topic.contains(&run_id));
    assert!(closed.iter().any(|e| e.kind == "closed"), "the run of a window that went away is closed");
    let t0 = Instant::now();
    while labels(&w).contains(&gone.to_string()) {
        assert!(t0.elapsed() < WAIT, "the scope of a window that went away is still there: {:?}", labels(&w));
        std::thread::sleep(Duration::from_millis(50));
    }
    // a window of that name that comes later starts from nothing: no run, no policy
    assert_eq!(as_gone(&w, "resources", json!({}))["session"]["policy"], Value::Null);
    assert_eq!(as_gone(&w, "run_state", json!({}))["runs"], json!([]));
    // the other window is untouched, and the app goes on
    assert!(labels(&w).contains(&w.client));
    assert_eq!(call(&w, "tokenize", json!({"text": "x"}))["count"], 1);
}

#[test]
fn stdin_stdout_and_the_stop() {
    let (mut w, address) = Web::spawn("stdio", &["--no-settings"], &[]);
    assert!(address.starts_with(&format!("http://127.0.0.1:{}/?k=", w.port)) && w.port != 0 && w.port != tachibana::web::DEFAULT_PORT, "{address}");
    assert!(w.printed_more(Duration::from_millis(300)).is_none(), "one line at start, and nothing else");
    w.sign_in(&address);
    assert_eq!(call(&w, "tokenize", json!({"text": "x"}))["count"], 1);
    assert!(w.printed_more(Duration::from_millis(100)).is_none(), "serving prints nothing");
    // any line but q: a fresh address
    w.type_line("");
    let second = w.printed().unwrap();
    w.type_line("quit");
    let third = w.printed().unwrap();
    assert!(second != address && third != second && w.session(&third).is_some() && w.session(&second).is_some());
    // q stops it, with 0, and nothing more is printed
    w.type_line("q");
    assert_eq!(w.exited(Duration::from_secs(20)), Some(0));
    assert!(w.printed_more(Duration::from_millis(100)).is_none());
    // end of input is not a stop: a server without a terminal goes on
    let mut detached = Web::open("stdio-detached");
    detached.close_stdin();
    std::thread::sleep(Duration::from_millis(400));
    assert_eq!(detached.exited(Duration::from_millis(1)), None, "the server ended when its input did");
    assert_eq!(call(&detached, "tokenize", json!({"text": "x"}))["count"], 1);
    // ... and the page can still stop it
    assert_eq!(detached.post("/api/quit", &json!({})).status, 200);
    assert_eq!(detached.exited(Duration::from_secs(20)), Some(0));
}

#[test]
fn what_cannot_start_says_why() {
    let holder = Web::open("taken");
    let run = |args: &[&str]| {
        let home = holder.dir().join("home");
        let out = std::process::Command::new(doors::BIN).args(["--root", doors::root().to_str().unwrap()]).args(args).env("HOME", &home).env("XDG_CONFIG_HOME", home.join(".config")).stdin(std::process::Stdio::null()).output().expect("run the binary");
        (out.status.code(), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let port = holder.port.to_string();
    let (code, stdout, stderr) = run(&["web", "--no-settings", "--port", &port]);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stdout.is_empty() && stderr.contains(&format!("cannot listen on 127.0.0.1:{port}")), "{stdout} / {stderr}");
    for (args, says) in [
        (vec!["web", "--no-settings", "--port", "70000"], "--port"),
        (vec!["web", "--no-settings", "--port"], "--port needs a value"),
        (vec!["web", "--no-settings", "--bind", "0.0.0.0"], "unexpected argument"),
        (vec!["web", "--no-settings", "--host", "0.0.0.0"], "unexpected argument"),
        (vec!["web", "--no-settings", "--settings-write"], "--settings-write"),
        (vec!["web", "--no-settings", "--settings", "shared"], "--no-settings excludes"),
        (vec!["web", "--no-settings", "--assets", holder.dir().join("none").to_str().unwrap(), "--port", "0"], "holds no index.html"),
        (vec!["--mem-guard", "off", "web", "--no-settings"], "--mem-guard"),
    ] {
        let (code, stdout, stderr) = run(&args);
        assert!(stdout.is_empty() && stderr.contains(says), "{args:?}: {stdout} / {stderr}");
        assert!(matches!(code, Some(1 | 2)), "{args:?}: {code:?}");
    }
}

#[test]
fn the_page_carries_the_theme_and_the_sheet_is_the_table() {
    let w = Web::open("theme");
    let page = get_with(&w, "/", &page_headers(&w)).text();
    assert!(page.contains(&format!("<html data-theme=\"{}\"", tachibana::themes::DEFAULT)), "{page}");
    call(&w, "settings_set", json!({"values": {"display.theme": "night"}, "scope": "session"}));
    assert!(get_with(&w, "/", &page_headers(&w)).text().contains("<html data-theme=\"night\""));
    let css = get_with(&w, "/themes.css", &page_headers(&w));
    assert_eq!(css.header("content-type"), Some("text/css; charset=utf-8"));
    let text = css.text();
    for t in tachibana::themes::THEMES {
        let block = text.lines().find(|l| l.starts_with(&format!("[data-theme=\"{}\"]", t.name))).unwrap_or_else(|| panic!("no block for {}", t.name));
        for r in tachibana::themes::Role::ALL {
            assert!(block.contains(&format!("--{}:{};", r.name(), t.hex(r))), "{} {}", t.name, r.name());
        }
    }
    // without a built page the binary says so, on a page that needs nothing the policy forbids
    if !tachibana::web::PAGE_BUILT {
        assert!(page.contains("built without the page") && !page.contains("<script") && !page.contains("style="));
    }
}

#[test]
fn a_server_inside_another_front_end_stops_without_stopping_it() {
    // what the terminal's "Open in a browser" does: a server on a context that goes on
    let ctx = doors::interactive_ctx();
    let server = tachibana::web::start(ctx.clone(), tachibana::web::Options { port: 0, ..Default::default() }).unwrap();
    let port = server.addr().port();
    let address = server.address().unwrap();
    let host = format!("127.0.0.1:{port}");
    let hand_off = http::exchange(port, &http::raw("GET", address.strip_prefix(&format!("http://{host}")).unwrap(), &[("Host", &host)], b""), WAIT).unwrap();
    let cookie = hand_off.header("set-cookie").unwrap().split(';').next().unwrap().to_string();
    let index = http::exchange(port, &http::raw("GET", "/", &[("Host", &host), ("Cookie", &cookie)], b""), WAIT).unwrap().text();
    let token = index.split("<meta name=\"tachibana-token\" content=\"").nth(1).unwrap().split('"').next().unwrap().to_string();
    let post = |op: &str, arguments: Value| {
        let body = serde_json::to_vec(&json!({"op": op, "arguments": arguments})).unwrap();
        let length = body.len().to_string();
        let origin = format!("http://{host}");
        let h = [("Host", host.as_str()), ("Cookie", cookie.as_str()), ("X-Tachibana-Token", token.as_str()), ("X-Tachibana-Client", "page"), ("Origin", origin.as_str()), ("Content-Type", "application/json"), ("Content-Length", length.as_str())];
        http::exchange(port, &http::raw("POST", "/api/call", &h, &body), WAIT).map(|r| r.json())
    };
    // a run started in the page is in the books of the front end's own context
    let run = post("run_start", json!({"sides": [{"model": "tiny-dense"}], "prompt": "The Wired is", "max_tokens": 4096, "seed": 5, "pace": true})).unwrap();
    let run_id = run["result"]["run_id"].as_str().unwrap_or_else(|| panic!("{run}")).to_string();
    let host_caller = tachibana::bus::Caller::tui("the-terminal");
    let seen = ctx.call(&host_caller, "t1", "resources", json!({})).unwrap();
    let labels: Vec<&str> = seen["status"]["policy"]["sessions"].as_array().unwrap().iter().filter_map(|s| s["label"].as_str()).collect();
    assert!(labels.contains(&"page"), "{labels:?}");
    assert_eq!(ctx.runs.of_client("page").len(), 1);
    // stopped: nothing listens, the page's run is closed and its scope gone; the context lives
    server.stop();
    assert!(server.wait_for(Duration::from_secs(10)) && server.ended() && !server.quit_asked());
    assert!(TcpStream::connect(("127.0.0.1", port)).is_err());
    assert!(ctx.runs.of_client("page").is_empty(), "the run {run_id} outlived the server that served its window");
    let seen = ctx.call(&host_caller, "t2", "resources", json!({})).unwrap();
    assert!(!seen["status"]["policy"]["sessions"].as_array().unwrap().iter().any(|s| s["label"] == "page"), "{seen}");
    assert_eq!(ctx.call(&host_caller, "t3", "tokenize", json!({"text": "x"})).unwrap()["count"], 1);
    // a second server on the same context, on a new port, with new secrets
    let again = tachibana::web::start(ctx.clone(), tachibana::web::Options { port: 0, ..Default::default() }).unwrap();
    let h = [("Host", &*format!("127.0.0.1:{}", again.addr().port())), ("Cookie", cookie.as_str())];
    assert_eq!(http::exchange(again.addr().port(), &http::raw("GET", "/", &h, b""), WAIT).unwrap().status, 403, "an old cookie opens nothing on a new server");
}

#[test]
fn the_page_does_not_stop_a_context_it_does_not_own() {
    // the terminal's "Open in a browser": the page's Stop ends the server, not the terminal's work
    let ctx = doors::interactive_ctx();
    let server = tachibana::web::start(ctx.clone(), tachibana::web::Options { port: 0, ..Default::default() }).unwrap();
    let port = server.addr().port();
    let host = format!("127.0.0.1:{port}");
    let address = server.address().unwrap();
    let hand_off = http::exchange(port, &http::raw("GET", address.strip_prefix(&format!("http://{host}")).unwrap(), &[("Host", &host)], b""), WAIT).unwrap();
    let cookie = hand_off.header("set-cookie").unwrap().split(';').next().unwrap().to_string();
    let index = http::exchange(port, &http::raw("GET", "/", &[("Host", &host), ("Cookie", &cookie)], b""), WAIT).unwrap().text();
    let token = index.split("<meta name=\"tachibana-token\" content=\"").nth(1).unwrap().split('"').next().unwrap().to_string();
    // the terminal's own long job
    let terminal = tachibana::bus::Caller::tui("the-terminal");
    let job = ctx.call(&terminal, "t1", "bench", json!({"models": ["tiny-dense", "tiny-moe"], "new_tokens": 2000, "repeats": 200, "warmup": 0, "seed": 1})).unwrap();
    let job_id = job["job_id"].as_str().unwrap().to_string();
    // the page stops the server
    let origin = format!("http://{host}");
    let h = [("Host", host.as_str()), ("Cookie", cookie.as_str()), ("X-Tachibana-Token", token.as_str()), ("X-Tachibana-Client", "page"), ("Origin", origin.as_str()), ("Content-Type", "application/json"), ("Content-Length", "2")];
    assert_eq!(http::exchange(port, &http::raw("POST", "/api/quit", &h, b"{}"), WAIT).unwrap().status, 200);
    assert!(server.wait_for(Duration::from_secs(10)) && server.quit_asked());
    assert!(TcpStream::connect(("127.0.0.1", port)).is_err(), "the server stopped");
    // and the terminal's job goes on
    let status = ctx.call(&terminal, "t2", "job_status", json!({"job_id": job_id})).unwrap();
    assert!(matches!(status["state"].as_str(), Some("queued" | "running")), "the page stopped the terminal's job: {status}");
    ctx.call(&terminal, "t3", "job_cancel", json!({"job_id": job_id})).unwrap();
}

#[test]
fn assets_serve_fonts_and_precompressed_gzip() {
    // 1. Font MIME types served from --assets DIR (uncompressed).
    let assets = doors::door_dir("web", "fonts-assets");
    std::fs::create_dir_all(assets.join("assets")).unwrap();
    std::fs::write(assets.join("index.html"), "<!doctype html><html><head></head><body>fonts</body></html>").unwrap();
    std::fs::write(assets.join("assets/katex.woff2"), b"WOFF2").unwrap();
    std::fs::write(assets.join("assets/katex.woff"), b"WOFF1").unwrap();
    std::fs::write(assets.join("assets/katex.ttf"), b"TTF00").unwrap();
    let w_dir = Web::start("fonts", &["--no-settings", "--assets", assets.to_str().unwrap()], &[]);
    for (file, mime, expected) in [
        ("katex.woff2", "font/woff2", b"WOFF2".as_slice()),
        ("katex.woff", "font/woff", b"WOFF1".as_slice()),
        ("katex.ttf", "font/ttf", b"TTF00".as_slice()),
    ] {
        let r = get_with(&w_dir, &format!("/assets/{file}"), &with(page_headers(&w_dir), &[("Accept-Encoding", Some("gzip"))]));
        assert_eq!(r.status, 200, "{file}");
        assert_eq!(r.header("content-type"), Some(mime), "{file}");
        assert!(r.header("content-encoding").is_none(), "disk assets are not gzip-encoded: {file}");
        assert_eq!(r.body.as_slice(), expected, "{file}");
    }
    drop(w_dir);
    let _ = std::fs::remove_dir_all(&assets);

    // 2. Embedded assets serve pre-compressed gzip when Accept-Encoding includes gzip,
    //    and decompress transparently when it does not.
    if tachibana::web::PAGE_BUILT {
        let w = Web::open("gzip-assets");
        let index = get_with(&w, "/", &page_headers(&w));
        assert_eq!(index.status, 200);
        assert!(index.header("content-security-policy").unwrap_or_default().contains("font-src 'self';"));
        let html = index.text();
        let start = html.find("/assets/").expect("embedded index references at least one /assets/ file");
        let end = html[start..].find('"').expect("closing quote for /assets/ path") + start;
        let asset_path = &html[start..end];

        let gz = get_with(&w, asset_path, &with(page_headers(&w), &[("Accept-Encoding", Some("br, gzip"))]));
        assert_eq!(gz.status, 200, "{asset_path}");
        assert_eq!(gz.header("content-encoding"), Some("gzip"), "{asset_path}");
        assert_eq!(gz.header("vary"), Some("Accept-Encoding"), "{asset_path}");
        assert!(gz.body.starts_with(&[0x1f, 0x8b]), "{asset_path} gzip magic");

        let plain = get_with(&w, asset_path, &page_headers(&w));
        assert_eq!(plain.status, 200, "{asset_path}");
        assert!(plain.header("content-encoding").is_none(), "{asset_path}");

        let mut dec = flate2::read::GzDecoder::new(gz.body.as_slice());
        let mut decoded = Vec::new();
        dec.read_to_end(&mut decoded).expect("decode gzipped embedded asset");
        assert_eq!(decoded, plain.body, "{asset_path} gzip payload must match uncompressed body");
        assert!(gz.body.len() < plain.body.len(), "{asset_path} gzip should shrink JS/CSS payload");
    }
}
