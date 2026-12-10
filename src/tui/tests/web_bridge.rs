//! Tools, "Open in a browser" (`web_bridge.rs`): the entry starts the web server on the
//! app's own context, the status line names its address, and leaving stops it. No test
//! here opens a browser (a test build has no opener; the tests hand in one that keeps
//! what it was given) and none names a port: the server picks a free one.
//!
//! The page is played by a few lines of `std::net`: a browser that opens the address,
//! reads the page for its token and calls operations.

use super::support::*;
use crate::tui::keymap::Does;
use crate::tui::mouse::Act;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::Mutex;

const TOOLS: usize = 5;
const ID: &str = "tools.browser";
const WAIT: Duration = Duration::from_secs(30);

/// The app on the hermetic root, in the playground, with an opener that keeps what it is
/// handed.
fn app_with_opener() -> (App, Arc<Mutex<Vec<String>>>) {
    let (_probe, mut a) = lab_app(64 * GIB);
    a.switch_view(View::Playground);
    let opened = Arc::new(Mutex::new(Vec::new()));
    let keep = opened.clone();
    a.web.set_opener(move |address| keep.lock().unwrap().push(address.to_string()));
    (a, opened)
}

/// Chooses the entry from the keyboard: the Tools menu, the cursor down to it, Enter.
fn choose(a: &mut App) {
    let at = a.menu_entries(TOOLS).iter().position(|it| it.id == ID).expect("Tools has the entry");
    a.menu_bar_open(Some(TOOLS));
    key(a, KeyCode::Home);
    for _ in 0..at {
        key(a, KeyCode::Down);
    }
    assert_eq!(a.menu, Some(at));
    key(a, KeyCode::Enter);
    assert_eq!((a.menu, a.menu_open), (None, None), "the menu is closed");
}

/// The address the status line starts with.
fn address_in(status: &str) -> String {
    let address = status.split(' ').next().unwrap_or_default().to_string();
    assert!(address.starts_with("http://127.0.0.1:") && address.contains("/?k="), "the status line starts with the address: {status}");
    address
}

/// One request on a connection of its own, and its answer: the status, the head as it
/// came, the body.
fn exchange(port: u16, method: &str, target: &str, headers: &[(&str, &str)], body: &[u8]) -> (u16, String, Vec<u8>) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap_or_else(|e| panic!("connect to 127.0.0.1:{port}: {e}"));
    s.set_read_timeout(Some(WAIT)).unwrap();
    let mut request = format!("{method} {target} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n");
    for (name, value) in headers {
        request.push_str(&format!("{name}: {value}\r\n"));
    }
    if method == "POST" {
        request.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    request.push_str("\r\n");
    s.write_all(request.as_bytes()).unwrap();
    s.write_all(body).unwrap();
    let mut r = BufReader::new(&s);
    let (mut head, mut line) = (String::new(), String::new());
    while r.read_line(&mut line).unwrap_or(0) > 2 {
        head.push_str(&line);
        line.clear();
    }
    let status = head.split(' ').nth(1).and_then(|code| code.parse().ok()).unwrap_or_else(|| panic!("no answer to {method} {target}: {head:?}"));
    let length = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").and_then(|n| n.trim().parse::<usize>().ok())).unwrap_or(0);
    let mut answer = vec![0u8; length];
    r.read_exact(&mut answer).unwrap();
    (status, head, answer)
}

/// A browser window that opened an address: its session cookie, the page's token, and
/// the name it calls under.
struct Page {
    port: u16,
    cookie: String,
    token: String,
    client: &'static str,
}

impl Page {
    /// Opens `address` (spending its code) and reads the page.
    fn open(address: &str, client: &'static str) -> Page {
        let (host, target) = address.strip_prefix("http://").unwrap().split_once('/').unwrap();
        let port: u16 = host.strip_prefix("127.0.0.1:").expect("the address is on the loopback address").parse().unwrap();
        let (status, head, _) = exchange(port, "GET", &format!("/{target}"), &[], b"");
        assert_eq!(status, 200, "the address opens a session: {head}");
        let cookie = head.lines().find_map(|l| l.to_ascii_lowercase().starts_with("set-cookie:").then(|| l[11..].trim().split(';').next().unwrap().to_string())).expect("a session cookie");
        let (status, _, index) = exchange(port, "GET", "/", &[("Cookie", &cookie)], b"");
        assert_eq!(status, 200);
        let index = String::from_utf8_lossy(&index).into_owned();
        let token = index.split("<meta name=\"tachibana-token\" content=\"").nth(1).expect("the page carries its token").split('"').next().unwrap().to_string();
        Page { port, cookie, token, client }
    }

    fn post(&self, path: &str, body: Value) -> Value {
        let origin = format!("http://127.0.0.1:{}", self.port);
        let headers = [("Cookie", self.cookie.as_str()), ("X-Tachibana-Token", self.token.as_str()), ("X-Tachibana-Client", self.client), ("Origin", origin.as_str()), ("Content-Type", "application/json")];
        let (status, head, answer) = exchange(self.port, "POST", path, &headers, &serde_json::to_vec(&body).unwrap());
        assert_eq!(status, 200, "{path}: {head}");
        serde_json::from_slice(&answer).unwrap()
    }

    /// An operation, called as the page calls it.
    fn call(&self, op: &str, arguments: Value) -> Value {
        self.post("/api/call", json!({"op": op, "arguments": arguments}))
    }
}

/// Whether nothing listens on the port (asked for a few seconds: a listener that is being
/// closed takes a moment to be gone).
fn nothing_listens(port: u16) -> bool {
    let t0 = Instant::now();
    while TcpStream::connect(("127.0.0.1", port)).is_ok() {
        if t0.elapsed() > Duration::from_secs(10) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    true
}

/// The labels of the memory-guard scopes in the app's own `resources`, read through the
/// app's client as every view reads it.
fn scopes(a: &App) -> Vec<String> {
    let seen = a.client.call(None, "resources", json!({})).unwrap();
    seen["status"]["policy"]["sessions"].as_array().unwrap().iter().filter_map(|s| s["label"].as_str().map(str::to_string)).collect()
}

/// The row: in the Tools menu after Resources, in every view, with its tip and its line of
/// the key reference; its effect is the terminal's own, and it has no key.
#[test]
fn the_entry_is_in_the_tools_menu_of_every_view_and_in_the_key_reference() {
    let rows: Vec<&tachibana::ui::Action> = tachibana::ui::ACTIONS.iter().filter(|r| r.id == ID).collect();
    assert_eq!(rows.len(), 1, "one row, for every view");
    let row = rows[0];
    assert_eq!((row.label, row.menu, row.views.len(), row.keys.len(), row.web.is_none()), ("Open in a browser", Some("Tools"), 0, 0, true));
    assert_eq!(row.effect.to_json(), json!({"kind": "local", "name": ID}), "a local effect: the terminal's own");
    let at = tachibana::ui::ACTIONS.iter().position(|r| r.id == ID).unwrap();
    assert_eq!(tachibana::ui::ACTIONS[at - 1].id, "tools.resources", "after Resources");
    let help = row.help.expect("a line of the key reference");
    let (_probe, mut a) = lab_app(64 * GIB);
    for v in View::ALL {
        a.switch_view(v);
        let items = a.menu_entries(TOOLS);
        assert_eq!((items[0].id, items[1].id, items[2].id), (keymap::ID_MEMORY, "tools.resources", ID), "{v:?}");
        let it = &items[2];
        assert_eq!((it.label.as_str(), it.key, it.value.as_str(), it.enabled, it.sep), ("Open in a browser", "", "", true, false), "{v:?}");
        // choosing it performs the terminal's own act (it has no key to type)
        let bound = a.keymap.iter().find(|r| r.id == ID).unwrap().clone();
        assert_eq!((it.does, a.row_act(&bound, 1)), (Does::Row(a.keymap.iter().position(|r| r.id == ID).unwrap()), Some(Act::Browser)), "{v:?}");
        assert_eq!(it.tip, row.tip, "{v:?}: the foot is the row's tip");
        assert!(items[3].sep, "{v:?}: the rule before the groups follows it");
        // the key reference: the line, with no key, in the first section (it applies here)
        assert!(a.help_sections()[0].1.contains(&("", help)), "{v:?}");
        // the balloon of the entry
        let tip = a.tip_text(&Tip::Action(ID)).unwrap();
        assert_eq!((tip.title.as_str(), tip.text.as_slice()), ("Open in a browser", [row.tip.to_string()].as_slice()), "{v:?}");
    }
    // drawn: the open menu shows the entry and its foot, the key reference its line
    a.switch_view(View::Playground);
    a.menu_bar_open(Some(TOOLS));
    key(&mut a, KeyCode::Home);
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Down);
    let s = screen(&mut a, W, H);
    assert!(s.contains("Open in a browser") && s.contains("Starts the web page of this app"), "{s}");
    key(&mut a, KeyCode::Esc);
    a.help_open();
    assert!(screen(&mut a, 200, 50).contains("Tools, Open in a browser: this app as a page in a browser"), "the key reference");
    // nothing of this started a server
    assert_eq!(a.web.port(), None);
}

/// The whole of it. Nothing listens until the entry is chosen; then a server runs on the
/// app's own context, the status line and the opener have its address on the loopback
/// address, and a run started through that server is in the app's own books. Chosen
/// again: another address of the same server. Left: nothing listens, the page's run is
/// closed, and the context goes on.
#[test]
fn the_entry_serves_the_apps_own_context_and_leaving_stops_the_server() {
    let (mut a, opened) = app_with_opener();
    assert_eq!(a.web.port(), None, "nothing listens before the entry is chosen");
    choose(&mut a);
    let port = a.web.port().expect("a server runs");
    let first = address_in(&a.status);
    assert!(first.starts_with(&format!("http://127.0.0.1:{port}/?k=")), "{first}");
    assert_eq!(first.len(), format!("http://127.0.0.1:{port}/?k=").len() + 64, "the code is whole");
    assert_eq!(*opened.lock().unwrap(), [first.clone()], "the opener was handed the address of the status line, once");
    assert_eq!(a.status_kind(), StatusKind::Plain);
    // on the status row: whole where the terminal is wide, its start (the loopback address
    // and the port) where it is not
    let wide = screen(&mut a, 200, 50);
    assert!(wide.contains(&first) && wide.contains("opened in a browser"), "{wide}");
    let narrow = screen(&mut a, 80, 24);
    assert!(narrow.contains(&format!("http://127.0.0.1:{port}/?k=")) && !narrow.contains(&first), "{narrow}");
    // the code is on no event of the bus and in no setting
    let code = first.rsplit('=').next().unwrap().to_string();
    let status = a.status.clone();
    a.drain();
    assert!(a.test_events.iter().all(|e| !serde_json::to_string(e).unwrap().contains(&code)), "the address went over the bus");
    assert!(!a.client.call(None, "settings_get", json!({})).unwrap().to_string().contains(&code));
    assert_eq!(a.status, status, "the address stays on the status line");

    // the page: a run started through the server is a run of the app's own context
    let page = Page::open(&first, "page");
    assert!(!scopes(&a).contains(&"page".to_string()));
    let run = page.call("run_start", json!({"sides": [{"model": "tiny-dense"}], "prompt": "The Wired is", "max_tokens": 4096, "seed": 5, "pace": true}));
    let run_id = run["result"]["run_id"].as_str().unwrap_or_else(|| panic!("{run}")).to_string();
    assert!(scopes(&a).contains(&"page".to_string()), "the page's scope is in the app's own `resources`: {:?}", scopes(&a));
    let runs = a.ctx.runs.of_client("page");
    assert_eq!(runs.len(), 1, "the run {run_id} is in the app's books");
    // and the app hears it on its own subscription, as it hears its own runs
    a.drain();
    assert!(a.test_events.iter().any(|e| e.topic == tachibana::bus::run_topic(&run_id)), "the app's subscription carries the page's run");
    // what the app asks is what the page is answered: one context
    let theirs = page.call("run_state", json!({"run_id": run_id}));
    assert_eq!(theirs["result"]["run_id"], run_id.as_str(), "{theirs}");
    let ours = a.client.call(None, "jobs", json!({})).unwrap();
    assert_eq!(page.call("jobs", json!({}))["result"]["jobs"], ours["jobs"]);

    // chosen again: a fresh address of the same server, for one more browser
    choose(&mut a);
    let second = address_in(&a.status);
    assert_ne!(second, first, "a fresh single-use code");
    assert!(second.starts_with(&format!("http://127.0.0.1:{port}/?k=")), "the same port: {second}");
    assert_eq!(a.web.port(), Some(port), "the same server");
    assert_eq!(*opened.lock().unwrap(), [first.clone(), second.clone()]);
    assert_eq!(a.ctx.runs.of_client("page").len(), 1, "the first window's run goes on");
    let other = Page::open(&second, "page-2");
    assert_eq!(other.call("tokenize", json!({"text": "x"}))["result"]["count"], 1);
    // (an address opens once)
    assert_eq!(exchange(port, "GET", first.split_once(&port.to_string()).unwrap().1, &[], b"").0, 403);

    // leaving: what `tui::run` does on its way out
    a.web.stop();
    assert_eq!(a.web.port(), None);
    assert!(nothing_listens(port), "the server outlived the app's leaving");
    assert!(a.ctx.runs.of_client("page").is_empty(), "the run of a window went with the server that served it");
    assert!(!scopes(&a).iter().any(|s| s.starts_with("page")), "{:?}", scopes(&a));
    // the context goes on: the app is still a client of it
    assert_eq!(a.client.call(None, "tokenize", json!({"text": "x"})).unwrap()["count"], 1);
    // stopping twice is nothing
    a.web.stop();

    // and the entry starts a server again, with secrets of its own
    choose(&mut a);
    let again = a.web.port().expect("a new server");
    let third = address_in(&a.status);
    let (status, _, _) = exchange(again, "GET", "/", &[("Cookie", &page.cookie)], b"");
    assert_eq!(status, 403, "a cookie of the stopped server opens nothing");
    assert_eq!(Page::open(&third, "page").call("tokenize", json!({"text": "x"}))["result"]["count"], 1);
    // the app goes (as it does when `run` returns): its server goes with it
    drop(a);
    assert!(nothing_listens(again), "a server outlived its app");
}

/// The other way out: a panic that unwinds through the app (the terminal guard of `run`
/// restores the screen; the app is dropped on the way). The server stops there too.
#[test]
fn a_panic_that_unwinds_through_the_app_stops_the_server() {
    let port = Arc::new(Mutex::new(None));
    let told = port.clone();
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let (_probe, mut a) = lab_app(64 * GIB);
        // (the act itself, as a click on the entry performs it)
        a.act(Act::Browser);
        let port = a.web.port().expect("a server runs");
        assert!(TcpStream::connect(("127.0.0.1", port)).is_ok(), "it listens");
        *told.lock().unwrap() = Some(port);
        // an unwind without the panic hook's message: the event loop failing with the app alive
        std::panic::resume_unwind(Box::new("the event loop failed"));
    }));
    assert!(unwound.is_err());
    let port = port.lock().unwrap().expect("the server had started");
    assert!(nothing_listens(port), "the server outlived the unwind");
}

/// The page's Help, "Stop the server" ends the server the app hosts (and, as for every
/// front end, stops what is running in the context). The app goes on, and the entry then
/// starts a new server instead of handing out an address of the one that ended.
#[test]
fn after_the_page_stopped_the_server_the_entry_starts_a_new_one() {
    let (mut a, opened) = app_with_opener();
    choose(&mut a);
    let port = a.web.port().unwrap();
    let page = Page::open(&address_in(&a.status), "page");
    assert_eq!(page.post("/api/quit", json!({})), json!({"ok": true}));
    let t0 = Instant::now();
    while a.web.port().is_some() {
        assert!(t0.elapsed() < WAIT, "the server did not end");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(nothing_listens(port));
    // the context was told to stop what runs, and goes on
    assert_eq!(a.client.call(None, "tokenize", json!({"text": "x"})).unwrap()["count"], 1);
    choose(&mut a);
    let again = a.web.port().expect("a new server");
    let address = address_in(&a.status);
    assert!(address.starts_with(&format!("http://127.0.0.1:{again}/?k=")));
    assert_eq!(opened.lock().unwrap().len(), 2);
    assert_eq!(Page::open(&address, "page").call("tokenize", json!({"text": "x"}))["result"]["count"], 1);
}
