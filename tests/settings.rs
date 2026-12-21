//! Settings: hermetic unless the command line says otherwise, and one precedence chain.
//!
//! Every run of the binary here has `HOME` and `XDG_CONFIG_HOME` pointed at a directory of
//! its own under the system temp dir, and the variables that tune the memory guard or name
//! a models root removed, so neither the developer's configuration directory nor their
//! shell reaches a test. In-process contexts are on a `resources::FixedProbe` and are
//! handed their settings from a file under a temp dir.
//!
//! A run of the binary that loads a model does not depend on how much memory the machine
//! has free either: such a call carries the memory guard's own override for that call
//! (`--mem-guard off` after the command, `mem_guard` in the arguments; before a short form,
//! which takes no flag after it, for that run). It is given call by call and not to every
//! run, because the runs that ask what the guard and the settings say (`resources`,
//! `settings_get`) must see them as they are; a run under a profile whose policy is `warn`
//! is not refused in the first place.

mod common;

use common::door_web::Web;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tachibana::ops::{self, guard, Ctx, JobCtl, OpDef, OpKind};
use tachibana::resources::{self, FixedProbe, Governor, GovernorConfig, Policy};
use tachibana::settings::{self, key, Reader, Settings, Source, DEFS};

const BIN: &str = env!("CARGO_BIN_EXE_tachibana");
const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

/// Variables of the developer's shell that would change what a run does.
const SCRUBBED: [&str; 9] = ["TACHIBANA_MEM_GUARD", "TACHIBANA_MEM_HEADROOM_MB", "TACHIBANA_MEM_SAFETY", "TACHIBANA_MEM_LIMIT_MB", "TACHIBANA_MOUSE", "LAIN_MODELS_ROOT", "NO_COLOR", "COLORTERM", "APPDATA"];

fn root() -> String {
    format!("{}/tests/fixtures/root_tiny", env!("CARGO_MANIFEST_DIR"))
}

static TEMPS: AtomicUsize = AtomicUsize::new(0);

fn temp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("tachibana-settings-{tag}-{}-{}", std::process::id(), TEMPS.fetch_add(1, Ordering::SeqCst)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A user of their own: a home directory and a configuration directory under the temp dir.
struct Home {
    dir: PathBuf,
}

impl Home {
    fn new(tag: &str) -> Self {
        let dir = temp(tag);
        std::fs::create_dir_all(dir.join("home")).unwrap();
        std::fs::create_dir_all(dir.join("xdg")).unwrap();
        Self { dir }
    }

    /// The settings file this user's TUI reads.
    fn user_file(&self) -> PathBuf {
        self.dir.join("xdg").join("tachibana").join("settings.json")
    }

    /// Where it would be without `XDG_CONFIG_HOME`.
    fn home_file(&self) -> PathBuf {
        self.dir.join("home").join(".config").join("tachibana").join("settings.json")
    }

    /// Writes the user's settings file, in both places it could be looked for.
    fn write_user(&self, text: &str) {
        for f in [self.user_file(), self.home_file()] {
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(&f, text).unwrap();
        }
    }

    fn cmd(&self) -> Command {
        let mut c = Command::new(BIN);
        for name in SCRUBBED {
            c.env_remove(name);
        }
        c.env("HOME", self.dir.join("home")).env("XDG_CONFIG_HOME", self.dir.join("xdg"));
        c
    }

    /// The binary on the fixture root.
    fn run(&self, args: &[&str]) -> Output {
        self.cmd().args(["--root", &root()]).args(args).output().unwrap()
    }

    fn run_env(&self, args: &[&str], env: &[(&str, &str)]) -> Output {
        self.cmd().args(["--root", &root()]).args(args).envs(env.iter().copied()).output().unwrap()
    }

    /// The result object of a run with `--json`.
    fn json(&self, args: &[&str]) -> Value {
        self.json_env(args, &[])
    }

    fn json_env(&self, args: &[&str], env: &[(&str, &str)]) -> Value {
        let o = self.run_env(&[&["--json"], args].concat(), env);
        assert!(o.status.success(), "{args:?} exited {:?}: {}", o.status.code(), stderr(&o));
        serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{args:?}: stdout is not one JSON object ({e}): {}", stdout(&o)))
    }

    /// A run that must be a usage error; returns what it said.
    fn usage_error(&self, args: &[&str]) -> String {
        let o = self.run(args);
        assert_eq!(o.status.code(), Some(2), "{args:?}: {}", stderr(&o));
        stderr(&o)
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn sha256(path: &Path) -> String {
    tachibana::hash::sha256_hex(&std::fs::read(path).unwrap())
}

/// Takes out what differs between two runs of the same call: the clock, the timings, and
/// the IDs that carry a random suffix.
fn scrub(v: &mut Value) {
    match v {
        Value::Object(o) => {
            for k in ["generated_utc", "mac_tps", "prime_ms", "gen_tps", "load_ms", "elapsed_s", "queued_s", "job_id", "session_id", "process_rss_bytes"] {
                o.remove(k);
            }
            o.values_mut().for_each(scrub);
        }
        Value::Array(a) => a.iter_mut().for_each(scrub),
        _ => {}
    }
}

fn scrubbed(mut v: Value) -> Value {
    scrub(&mut v);
    v
}

// ---- an MCP client ---------------------------------------------------------------------------

struct Client {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<String>,
    stash: HashMap<String, Value>,
    next: u64,
    instructions: String,
}

impl Client {
    /// Starts `tachibana --root <fixture> mcp <args>` for a user, with the handshake done.
    fn start(home: &Home, args: &[&str]) -> Self {
        Self::start_env(home, args, &[])
    }

    fn start_env(home: &Home, args: &[&str], env: &[(&str, &str)]) -> Self {
        let mut child = home.cmd().args(["--root", &root()]).arg("mcp").args(args).envs(env.iter().copied()).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().expect("spawn the mcp server");
        let stdin = child.stdin.take();
        let out = child.stdout.take().unwrap();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let mut c = Self {
            child,
            stdin,
            rx,
            stash: HashMap::new(),
            next: 1,
            instructions: String::new(),
        };
        let init = c.request("initialize", json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "tests", "version": "0"}}));
        c.instructions = init["result"]["instructions"].as_str().unwrap().to_string();
        c
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next;
        self.next += 1;
        let w = self.stdin.as_mut().unwrap();
        writeln!(w, "{}", json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})).unwrap();
        w.flush().unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            if let Some(v) = self.stash.remove(&id.to_string()) {
                return v;
            }
            let line = self.rx.recv_timeout(deadline.saturating_duration_since(Instant::now())).unwrap_or_else(|_| panic!("no answer to {method}"));
            let v: Value = serde_json::from_str(&line).unwrap();
            self.stash.insert(v["id"].to_string(), v);
        }
    }

    /// A tool's structured result, or the text of its error.
    fn tool(&mut self, name: &str, arguments: Value) -> Result<Value, String> {
        let r = self.request("tools/call", json!({"name": name, "arguments": arguments}));
        if let Some(e) = r.get("error") {
            return Err(e["message"].as_str().unwrap_or_default().to_string());
        }
        let res = &r["result"];
        if res["isError"] == json!(true) {
            Err(res["content"][0]["text"].as_str().unwrap_or_default().to_string())
        } else {
            Ok(res["structuredContent"].clone())
        }
    }

    /// Submits a job op and waits for it: the finished `job_status` object.
    fn job(&mut self, name: &str, arguments: Value) -> Value {
        let mut st = self.tool(name, arguments).unwrap();
        let deadline = Instant::now() + Duration::from_secs(120);
        while st["state"] == "queued" || st["state"] == "running" {
            assert!(Instant::now() < deadline, "{name} did not finish: {st}");
            st = self.tool("job_status", json!({"job_id": st["job_id"], "wait_ms": 2000})).unwrap();
        }
        st
    }

    fn tools(&mut self) -> Value {
        self.request("tools/list", json!({}))["result"]["tools"].clone()
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        drop(self.stdin.take());
        let _ = self.child.wait();
    }
}

// ---- in-process contexts ---------------------------------------------------------------------

/// A context on a fake machine with room for everything, on the given settings.
fn ctx_env(st: Settings, env_policy: Option<Policy>) -> Arc<Ctx> {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 32 * GIB, 8));
    let cfg = GovernorConfig {
        headroom_bytes: Some(0),
        safety_factor: 1.0,
        worker_overhead_bytes: 0,
        probe_ttl_ms: 0,
        ..Default::default()
    };
    Ctx::open_with_settings(root().into(), Governor::new(probe, cfg, env_policy), st).unwrap()
}

fn ctx(st: Settings) -> Arc<Ctx> {
    ctx_env(st, None)
}

fn call(ctx: &Ctx, op: &str, arguments: Value) -> Value {
    ops::run_op(ctx, op, arguments, &JobCtl::new("test")).unwrap_or_else(|e| panic!("{op}: {e:#}"))
}

fn call_err(ctx: &Ctx, op: &str, arguments: Value) -> String {
    format!("{:#}", ops::run_op(ctx, op, arguments, &JobCtl::new("test")).expect_err("an error"))
}

/// The settings a headless run would load from a file with this text.
fn headless(dir: &Path, text: &str, profile: Option<&str>) -> Settings {
    let path = dir.join("settings.json");
    std::fs::write(&path, text).unwrap();
    Settings::load_headless(&path, profile, true).unwrap()
}

/// What `fill` supplies for `arguments` of `op`, and the arguments after it.
fn filled(st: &Settings, op: &str, mut arguments: Value) -> (Value, Value) {
    let applied = st.fill_on(ops::find_op(op).unwrap(), &mut arguments, &|| 8);
    (Value::Object(applied.values), arguments)
}

/// The user's file of most tests: saved values of every scope, a profile that extends the
/// built-ins and one that extends the saved values, and a profile the TUI uses.
const USER: &str = r#"{
  "schema": "tachibana/settings/v1",
  "values": {"sampling.temperature": 0.0, "sampling.top_p": 0.5, "sampling.max_tokens": 5, "sampling.seed": 9, "sampling.seed_random": false,
             "sampling.precision": "fp32", "display.theme": "night", "threads.default": 3, "chat.reply_cap": 6, "chat.ctx_cap": 96,
             "chat.kv_mode": "reset", "chat.system": "the saved system prompt", "memory.safety": 1.3},
  "profiles": {
    "agent-eval": {"extends": "builtin", "values": {"sampling.temperature": 0.0, "sampling.seed": 42, "sampling.seed_random": false, "threads.default": 4}},
    "n64-strict": {"extends": "shared", "values": {"sampling.precision": "n64-qat", "sampling.top_k": 2, "memory.policy": "warn", "chat.reply_cap": 7, "chat.system": "the profile's system prompt"}}
  },
  "tui": {"profile": "agent-eval", "last_view": "chat"}
}"#;

// ---- hermetic by default -----------------------------------------------------------------------

/// A value of a setting that is valid and is not its default.
fn non_default(d: &settings::Def) -> Value {
    match d.kind {
        settings::Kind::Text => json!("a hostile system prompt"),
        settings::Kind::Dir { .. } => json!("/nonexistent/hostile"),
        settings::Kind::Paths => json!(["/nonexistent/hostile.json"]),
        settings::Kind::Sort => json!("ppl desc"),
        settings::Kind::ProfileName => json!("hostile"),
        _ => {
            let up = d.step(&d.default_value(), 1);
            if up == d.default_value() {
                d.step(&d.default_value(), -1)
            } else {
                up
            }
        }
    }
}

/// A settings file with every setting away from its default (saved, and again in a profile
/// the file says the app uses), some values that cannot be read, and a key nobody knows.
fn hostile_file() -> String {
    let mut values = Map::new();
    for d in DEFS.iter().filter(|d| d.key != key::PROFILE) {
        let v = non_default(d);
        assert!(v != d.default_value() && d.check(&v).is_ok(), "{}: {v}", d.key);
        values.insert(d.key.to_string(), v);
    }
    let profile = values.clone();
    values.insert(key::TOP_P.into(), json!("wide"));
    values.insert(key::MEM_SAFETY.into(), json!(99));
    values.insert(key::CHAT_KV_MODE.into(), json!("telepathy"));
    values.insert(key::THEME.into(), json!(7));
    values.insert("no.such.setting".into(), json!(true));
    json!({"schema": settings::SCHEMA, "values": values, "profiles": {"hostile": {"extends": "shared", "values": profile}}, "tui": {"profile": "hostile", "last_view": "lab"}}).to_string()
}

/// The standing rule of section 11: a headless run reads no settings file unless its own
/// command line says so. Three users run the same calls: one with no settings file, one
/// whose file has every setting at another value (and values that cannot be read), one
/// whose file is not JSON. The last two also carry environment variables that look as if
/// they might select a file or a profile. Every result is the same, and none carries a
/// `settings` block.
#[test]
fn a_hostile_settings_file_never_reaches_a_headless_run() {
    let clean = Home::new("clean");
    let hostile = Home::new("hostile");
    hostile.write_user(&hostile_file());
    let garbage = Home::new("garbage");
    garbage.write_user("{ this is not a settings file");
    // the hostile file really is hostile: asked for, it is refused for the values it cannot read
    let refused = hostile.usage_error(&["--settings", "shared", "models"]);
    for k in [key::TOP_P, key::MEM_SAFETY, key::CHAT_KV_MODE, key::THEME] {
        assert!(refused.contains(k), "{k}: {refused}");
    }
    let file = hostile.user_file();
    let file = file.to_str().unwrap();
    let lures = [("TACHIBANA_SETTINGS", file), ("TACHIBANA_SETTINGS_FILE", file), ("TACHIBANA_CONFIG", file), ("TACHIBANA_PROFILE", "hostile"), ("TACHIBANA_SETTINGS_WRITE", "1")];

    let script = r#"{"model": "tiny-dense", "steps": [{"user": "hi"}, {"user": "who are you?"}], "seed": 3, "mem_guard": "off"}"#;
    let calls: Vec<Vec<&str>> = vec![
        vec!["--json", "generate", "--model", "tiny-dense", "--prompt", "The Wired is", "--seed", "5", "--per-token", "--mem-guard", "off"],
        vec!["--json", "call", "generate", r#"{"model": "tiny-moe", "prompt": "hello", "seed": 7, "mem_guard": "off"}"#],
        vec!["--json", "--mem-guard", "off", "gen", "--model", "tiny-moe", "--max", "6"],
        vec!["--json", "score", "--model", "tiny-dense", "--text", "the wired is not merely a network of computers", "--mem-guard", "off"],
        vec!["--json", "tokenize", "--text", "hello lain"],
        vec!["--json", "models"],
        vec!["--json", "call", "chat_script", script],
        vec!["--json", "--mem-guard", "off", "chat", "--model", "tiny-dense", "--auto", "1", "--seed", "4"],
        vec!["--json", "call", "chat_open", r#"{"model": "tiny-dense", "mem_guard": "off"}"#],
        vec!["--json", "settings_get"],
        vec!["--json", "--no-settings", "settings_get"],
        vec!["--mem-guard", "off", "gen", "--model", "tiny-dense", "--max", "6"],
        vec!["list"],
        vec!["--help"],
    ];
    for args in &calls {
        let a = clean.run(args);
        assert!(a.status.success(), "{args:?}: {}", stderr(&a));
        // the same user twice: what is compared below is all that a run decides
        let again = clean.run(args);
        for (who, o) in [("again", again), ("hostile", hostile.run_env(args, &lures)), ("garbage", garbage.run_env(args, &lures))] {
            assert!(o.status.success(), "{who} {args:?}: {}", stderr(&o));
            if args[0] == "--json" {
                let (x, y): (Value, Value) = (serde_json::from_slice(&a.stdout).unwrap(), serde_json::from_slice(&o.stdout).unwrap());
                assert_eq!(scrubbed(x), scrubbed(y.clone()), "{who} {args:?}");
                // `settings_get` lists the settings under that name; no other result has the member
                assert!(args.contains(&"settings_get") || y.get("settings").is_none(), "{who} {args:?}: a settings block");
                if args.contains(&"settings_get") {
                    assert_eq!((&y["mode"], &y["profile"], &y["file"], &y["sha256"]), (&json!("builtin"), &Value::Null, &Value::Null, &Value::Null), "{who}");
                    assert!(y["settings"].as_array().unwrap().iter().all(|r| r["source"] == "builtin" || r["source"] == "command_line"), "{who}: {}", y["settings"]);
                }
            } else {
                assert_eq!(stdout(&a), stdout(&o), "{who} {args:?}");
            }
        }
    }
    // the governor and the thread default are as without a file
    let pick = |v: Value| json!([v["effective_policy"], v["effective_scope"], v["status"]["config"], v["status"]["policy"], v["default_threads"], v.get("settings")]);
    let want = pick(clean.json(&["resources"]));
    assert_eq!(want[1], "default");
    assert_eq!(pick(hostile.json_env(&["resources"], &lures)), want);
    assert_eq!(pick(garbage.json_env(&["resources"], &lures)), want);

    // the MCP server: the same tools, the same instructions, the same answers
    let mut servers: Vec<Client> = vec![Client::start(&clean, &[]), Client::start_env(&hostile, &[], &lures), Client::start_env(&garbage, &[], &lures)];
    let tools = servers[0].tools();
    let instructions = servers[0].instructions.clone();
    let answers = |c: &mut Client| -> Vec<Value> {
        let g = c.tool("generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "seed": 5, "mem_guard": "off"})).unwrap();
        // (the override of `chat_open` is the session's own policy: it covers the turn)
        let o = c.tool("chat_open", json!({"model": "tiny-dense", "seed": 1, "mem_guard": "off"})).unwrap();
        let t = c.tool("chat_send", json!({"session_id": o["session_id"], "user": "hello"})).unwrap();
        let s = c.job("chat_script", json!({"model": "tiny-dense", "steps": [{"user": "hi"}], "seed": 3, "mem_guard": "off"}));
        let get = c.tool("settings_get", json!({})).unwrap();
        for r in [&g, &o, &t, &s, &s["result"]] {
            assert!(r.get("settings").is_none(), "a settings block: {r}");
        }
        assert_eq!(s["state"], "done", "{s}");
        [g, o, t, s["result"].clone(), get].into_iter().map(scrubbed).collect()
    };
    let want = answers(&mut servers[0]);
    for c in servers.iter_mut().skip(1) {
        assert_eq!(c.tools(), tools);
        assert_eq!(c.instructions, instructions);
        assert_eq!(answers(c), want);
    }
    drop(servers);
    // and nobody's file was touched
    assert_eq!(std::fs::read_to_string(hostile.user_file()).unwrap(), hostile_file());
    assert_eq!(std::fs::read_to_string(garbage.home_file()).unwrap(), "{ this is not a settings file");
    assert!(!clean.user_file().exists() && !clean.home_file().exists(), "a run without settings wrote a settings file");
    for home in [&hostile, &garbage] {
        assert_eq!(std::fs::read_dir(home.user_file().parent().unwrap()).unwrap().count(), 1);
    }
}

/// The gate's two `web` cases. The web server is the user's own front end, so unlike a
/// headless run it does read a settings file and may save to it; what the gate proves is
/// that it reads and writes only what its own command line and its own home say. With
/// `--no-settings` under a hostile home every answer is the clean user's and no file is
/// touched. Without the flag it reads its home's file and no other, whatever the
/// environment names. A file that cannot be read does not stop it: it starts on the
/// built-in settings, says why, saves nothing, and leaves the file as it is.
#[test]
fn a_hostile_settings_file_reaches_the_web_server_only_through_its_own_home() {
    let clean = Home::new("web-clean");
    let hostile = Home::new("web-hostile");
    hostile.write_user(&hostile_file());
    let garbage = Home::new("web-garbage");
    garbage.write_user("{ this is not a settings file");
    let own = Home::new("web-own");
    own.write_user(USER);
    let lure = hostile.user_file();
    let lure = lure.to_str().unwrap();
    let lures = [("TACHIBANA_SETTINGS", lure), ("TACHIBANA_SETTINGS_FILE", lure), ("TACHIBANA_CONFIG", lure), ("TACHIBANA_PROFILE", "hostile"), ("TACHIBANA_SETTINGS_WRITE", "1")];
    // a server in a home's own directories (the door's server has `<dir>/home` as its HOME)
    let serve = |home: &Home, flags: &[&str], env: &[(&str, &str)]| -> Web {
        let xdg = home.dir.join("xdg");
        let mut all: Vec<(&str, &str)> = vec![("XDG_CONFIG_HOME", xdg.to_str().unwrap())];
        all.extend_from_slice(env);
        let (mut w, address) = Web::spawn_in(home.dir.clone(), flags, &all);
        w.sign_in(&address);
        w
    };
    let ask = |w: &Web, op: &str, arguments: Value| -> Value {
        let v = w.post("/api/call", &json!({"op": op, "arguments": arguments})).json();
        assert_eq!(v["ok"], true, "{op}: {v}");
        v["result"].clone()
    };
    let page = |w: &Web| w.get("/").text();
    // a row that no settings file gave: built in, the command line's root, or the one
    // variable the door gives every server (no memory headroom, `doors::PINNED`)
    let from_no_file = |r: &Value| r["source"] == "builtin" || r["source"] == "command_line" || (r["source"] == "environment" && r["key"] == key::MEM_HEADROOM_MB);

    // ---- with --no-settings: the clean user's answers under every home ----
    let answers = |w: &Web| -> Vec<Value> {
        let get = ask(w, "settings_get", json!({}));
        assert_eq!((&get["mode"], &get["profile"], &get["file"], &get["sha256"], &get["save_target"]), (&json!("builtin"), &Value::Null, &Value::Null, &Value::Null, &Value::Null));
        assert_eq!(get["interactive"], true);
        assert_eq!(get["problems"], json!([]));
        assert!(get["settings"].as_array().unwrap().iter().all(|r| from_no_file(r)), "{}", get["settings"]);
        let g = ask(w, "generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "seed": 5, "mem_guard": "off"}));
        let r = ask(w, "resources", json!({}));
        let picked = json!([r["effective_policy"], r["effective_scope"], r["status"]["config"], r["default_threads"]]);
        // a save has nowhere to go, and says so; the value is in force for this run
        let save = ask(w, "settings_set", json!({"values": {"sampling.max_tokens": 9}, "scope": "saved"}));
        assert_eq!(save["not_saved"], "this run has no settings file", "{save}");
        assert!(page(w).contains(&format!("<html data-theme=\"{}\"", tachibana::themes::DEFAULT)));
        [get, g, picked, ask(w, "models", json!({}))].into_iter().map(scrubbed).collect()
    };
    let plain = serve(&clean, &["--no-settings"], &[]);
    let want = answers(&plain);
    for (who, home) in [("hostile", &hostile), ("garbage", &garbage), ("own", &own)] {
        let w = serve(home, &["--no-settings"], &lures);
        assert_eq!(answers(&w), want, "{who}");
        // (the door removes its directory when it goes: the files are looked at first)
        let text = match who {
            "hostile" => hostile_file(),
            "garbage" => "{ this is not a settings file".to_string(),
            _ => USER.to_string(),
        };
        // (a home's file is written in both places a configuration directory can be)
        for file in [home.user_file(), home.home_file()] {
            assert_eq!(std::fs::read_to_string(&file).unwrap(), text, "{who}: {} was touched", file.display());
            assert_eq!(std::fs::read_dir(file.parent().unwrap()).unwrap().count(), 1, "{who}: a file beside the settings file");
        }
        // the server goes; its home stays for the next case
        keep(w);
    }
    assert!(!clean.user_file().exists() && !clean.home_file().exists(), "a run without settings wrote a settings file");
    keep(plain);

    // ---- without the flag: this home's file, and no other ----
    let w = serve(&own, &[], &lures);
    let get = ask(&w, "settings_get", json!({}));
    let own_file = own.user_file();
    assert_eq!(get["file"], own_file.to_str().unwrap(), "{get}");
    assert_eq!(get["save_target"], own_file.to_str().unwrap());
    assert_eq!(get["problems"], json!([]));
    let row = |get: &Value, k: &str| get["settings"].as_array().unwrap().iter().find(|r| r["key"] == k).cloned().unwrap_or_else(|| panic!("no row {k}"));
    assert_eq!(row(&get, key::THEME)["value"], "night");
    assert_ne!(row(&get, key::THEME)["source"], "builtin");
    assert!(page(&w).contains("<html data-theme=\"night\""));
    // nothing of the hostile file, which every lure names, is in force
    let hostile_values: Value = serde_json::from_str(&hostile_file()).unwrap();
    for r in get["settings"].as_array().unwrap() {
        let k = r["key"].as_str().unwrap();
        let from_user = serde_json::from_str::<Value>(USER).unwrap()["values"].get(k).is_some();
        if !from_user && r["source"] != "command_line" && r["source"] != "environment" {
            assert_ne!(Some(&r["value"]), hostile_values["values"].get(k).filter(|v| **v != r["default"]), "{k} comes from the file the environment named");
        }
    }
    // a save goes to this home's file and to no other
    let save = ask(&w, "settings_set", json!({"values": {"sampling.max_tokens": 11}, "scope": "saved"}));
    assert!(save.get("not_saved").is_none() && save["saved"].is_object(), "{save}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&own_file).unwrap()).unwrap();
    assert_eq!(saved["values"]["sampling.max_tokens"], 11);
    assert_eq!(saved["values"]["display.theme"], "night", "a save keeps what it did not change");
    assert_eq!(std::fs::read_to_string(hostile.user_file()).unwrap(), hostile_file());
    assert_eq!(std::fs::read_to_string(own.home_file()).unwrap(), USER, "the save went to the configuration directory in force, and nowhere else");
    keep(w);

    // ---- a file that cannot be read: the server starts, says why, saves nothing ----
    let w = serve(&garbage, &[], &[]);
    let get = ask(&w, "settings_get", json!({}));
    assert_eq!((&get["mode"], &get["file"], &get["save_target"]), (&json!("builtin"), &Value::Null, &Value::Null), "{get}");
    let problems = get["problems"].as_array().unwrap();
    assert!(problems.len() == 1 && problems[0]["message"].as_str().unwrap().contains("settings.json") && problems[0]["message"].as_str().unwrap().contains("not valid JSON"), "{problems:?}");
    assert!(get["settings"].as_array().unwrap().iter().all(|r| from_no_file(r)));
    let save = ask(&w, "settings_set", json!({"values": {"sampling.max_tokens": 9}, "scope": "saved"}));
    assert_eq!(save["not_saved"], "this run has no settings file", "{save}");
    for file in [garbage.user_file(), garbage.home_file()] {
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "{ this is not a settings file", "{} was touched", file.display());
        assert_eq!(std::fs::read_dir(file.parent().unwrap()).unwrap().count(), 1);
    }
    keep(w);

    // ---- a file with values that cannot be read, as the user's own: read as the terminal
    // reads it (what can be read is in force, each value that cannot is named and is not),
    // and left as it is until the user saves ----
    let w = serve(&hostile, &[], &[]);
    let get = ask(&w, "settings_get", json!({}));
    assert_eq!(get["file"], hostile.user_file().to_str().unwrap());
    let named: Vec<&str> = get["problems"].as_array().unwrap().iter().filter_map(|p| p["key"].as_str()).collect();
    for k in [key::TOP_P, key::MEM_SAFETY, key::CHAT_KV_MODE, key::THEME] {
        assert!(named.contains(&k), "{k} is not named: {named:?}");
        // (the value in force is one the setting takes: the saved one where that can be
        // read, else the built-in)
        let r = row(&get, k);
        assert!(settings::def(k).unwrap().check(&r["value"]).is_ok(), "{k}: {} is in force", r["value"]);
    }
    let theme = row(&get, key::THEME)["value"].as_str().expect("the theme in force is a name").to_string();
    assert!(tachibana::themes::theme(&theme).is_some() && page(&w).contains(&format!("<html data-theme=\"{theme}\"")), "a theme that is no theme reached the page");
    for file in [hostile.user_file(), hostile.home_file()] {
        assert_eq!(std::fs::read_to_string(&file).unwrap(), hostile_file(), "{} was touched", file.display());
        assert_eq!(std::fs::read_dir(file.parent().unwrap()).unwrap().count(), 1);
    }
    keep(w);
}

/// Stops a door's server and keeps its directory: the door removes its directory when it
/// is dropped, and here that directory is a home that the test goes on to look at.
fn keep(mut w: Web) {
    w.type_line("q");
    assert_eq!(w.exited(Duration::from_secs(20)), Some(0));
    std::mem::forget(w);
}

/// A context nobody handed settings has the built-in ones, whatever the process
/// environment says, and its results are what they were.
#[test]
fn a_context_starts_on_built_in_settings() {
    let c = ctx(Settings::builtin());
    let plain = Ctx::open_with(root().into(), c.governor.clone()).unwrap();
    assert!(plain.settings().is_plain() && plain.settings().mode() == "builtin" && plain.settings().save_to.is_none());
    assert!(plain.protected_settings_file().is_none() && !plain.settings_write_allowed());
    assert_eq!(plain.default_threads(), 8);
    let r = call(&plain, "generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "seed": 5, "max_tokens": 4}));
    assert!(r.get("settings").is_none());
    let get = call(&plain, "settings_get", json!({}));
    assert_eq!((&get["mode"], &get["file"], &get["sha256"], &get["write_allowed"]), (&json!("builtin"), &Value::Null, &Value::Null, &json!(false)));
    assert_eq!(get["settings"].as_array().unwrap().len(), DEFS.len());
    assert_eq!(get["schema"], "lain-eval/settings_get/v1");
}

// ---- opt in: --settings and --profile ----------------------------------------------------------

/// The inverse: with `--settings shared` or `--profile`, arguments left out are filled, the
/// result says which file at which hash and what was applied, and an argument given wins.
#[test]
fn shared_and_profile_fill_what_was_left_out_and_the_result_says_so() {
    let home = Home::new("optin");
    home.write_user(USER);
    let file = home.user_file();
    let (path, hash) = (file.to_str().unwrap().to_string(), sha256(&file));
    let gen = ["generate", "--model", "tiny-dense", "--prompt", "The Wired is", "--mem-guard", "off"];

    // shared: the saved shared values; not the app's theme, not the TUI's own seed, and not
    // the profile the TUI uses
    let r = home.json(&[&["--settings", "shared"], &gen[..]].concat());
    assert_eq!(
        r["settings"],
        json!({"mode": "shared", "profile": null, "file": path, "sha256": hash,
               "applied": {"temperature": 0.0, "top_p": 0.5, "max_tokens": 5, "variant": {"quant": "fp32"}, "threads.default": 3, "memory.safety": 1.3}})
    );
    assert_eq!((&r["generated"], &r["variant"]["quant"]), (&json!(5), &json!("fp32")));
    assert_ne!(r["seed"], 9, "the saved seed is the TUI's own");
    // an argument that is given always wins, and is not listed
    let r = home.json(&[&["--settings", "shared"], &gen[..], &["--max-tokens", "2", "--temperature", "0.9", "--qat"]].concat());
    assert_eq!(r["settings"]["applied"], json!({"top_p": 0.5, "threads.default": 3, "memory.safety": 1.3}));
    assert_eq!((&r["generated"], &r["variant"]["quant"]), (&json!(2), &json!("n64")));
    // the same result without the file, by sending what was applied as arguments
    let with = home.json(&[&["--settings", "shared"], &gen[..], &["--seed", "11", "--per-token"]].concat());
    let without = home.json(&[&gen[..], &["--seed", "11", "--per-token", "--temperature", "0", "--top-p", "0.5", "--max-tokens", "5", "--fp32"]].concat());
    assert!(without.get("settings").is_none());
    assert_eq!((&with["text"], &with["tokens"]), (&without["text"], &without["tokens"]));

    // a profile that extends the built-ins: its own values, nothing saved
    let r = home.json(&[&["--profile", "agent-eval"], &gen[..], &["--max-tokens", "3"]].concat());
    assert_eq!(r["settings"], json!({"mode": "profile", "profile": "agent-eval", "file": path, "sha256": hash, "applied": {"temperature": 0.0, "seed": 42, "threads.default": 4}}));
    assert_eq!((&r["seed"], &r["variant"]["quant"]), (&json!(42), &json!("n64")));
    // one that extends shared: its values over the saved shared ones
    let r = home.json(&["--settings", "shared", "--profile", "n64-strict", "generate", "--model", "tiny-moe", "--prompt", "The Wired is"]);
    assert_eq!(r["settings"]["mode"], "profile");
    assert_eq!(r["settings"]["applied"], json!({"temperature": 0.0, "top_p": 0.5, "max_tokens": 5, "variant": {"quant": "n64", "top_k": 2}, "threads.default": 3, "memory.policy": "warn", "memory.safety": 1.3}));
    assert_eq!(r["variant"], json!({"quant": "n64", "top_k": 2, "label": "N64-QAT k=2"}));
    // `call` is filled the same way, and --no-settings is the built-ins whatever the file says
    let r = home.json(&["--profile", "agent-eval", "call", "generate", r#"{"model": "tiny-dense", "prompt": "x", "max_tokens": 2, "seed": 8, "mem_guard": "off"}"#]);
    assert_eq!(r["settings"]["applied"], json!({"temperature": 0.0, "threads.default": 4}));
    assert_eq!(r["seed"], 8);
    assert!(home.json(&[&["--no-settings"], &gen[..], &["--max-tokens", "2"]].concat()).get("settings").is_none());

    // a file kept with a project, given by path, with a profile of its own
    let project = home.dir.join("project.settings.json");
    std::fs::write(&project, r#"{"schema": "tachibana/settings/v1", "values": {"sampling.max_tokens": 3}, "profiles": {"ci": {"extends": "shared", "values": {"sampling.temperature": 0.2}}}}"#).unwrap();
    let r = home.json(&[&["--settings", project.to_str().unwrap(), "--profile", "ci"], &gen[..]].concat());
    assert_eq!(r["settings"], json!({"mode": "profile", "profile": "ci", "file": project.to_str().unwrap(), "sha256": sha256(&project), "applied": {"temperature": 0.2, "max_tokens": 3}}));
    assert_eq!(r["generated"], 3);

    // the short forms: a typed flag, then the settings, then the short form's own default
    let r = home.json(&["--profile", "n64-strict", "gen", "--model", "tiny-moe", "--temp", "0.9"]);
    assert_eq!(r["settings"]["applied"], json!({"top_p": 0.5, "max_tokens": 5, "variant": {"quant": "n64", "top_k": 2}, "threads.default": 3, "memory.policy": "warn", "memory.safety": 1.3}));
    assert_eq!((&r["seed"], &r["generated"], &r["variant"]["label"]), (&json!(42), &json!(5), &json!("N64-QAT k=2")), "gen's own seed where the profile sets none");
    let r = home.json(&["--profile", "agent-eval", "--mem-guard", "off", "gen", "--model", "tiny-dense", "--max", "3"]);
    assert_eq!((&r["settings"]["applied"]["seed"], &r["variant"]["quant"], &r["generated"]), (&json!(42), &json!("fp32"), &json!(3)), "gen's own FP32 where the profile sets no precision");
    let r = home.json(&["--settings", "shared", "--mem-guard", "off", "chat", "--model", "tiny-dense", "--auto", "1", "--seed", "2", "--reply", "9"]);
    assert_eq!(r["settings"]["applied"], json!({"temperature": 0.0, "top_p": 0.5, "variant": {"quant": "fp32"}, "config": {"ctx_cap": 96, "kv_mode": "reset"}, "threads.default": 3, "memory.safety": 1.3}));
    let cfg = &r["state"]["config"];
    assert_eq!((&cfg["reply_cap"], &cfg["ctx_cap"], &cfg["kv_mode"], &cfg["system"]), (&json!(9), &json!(96), &json!("reset"), &json!("")), "--reply wins; the saved system prompt is the TUI's own");
    // human output is the op's as ever; the block is in the result object
    let o = home.run(&["--profile", "agent-eval", "--mem-guard", "off", "gen", "--model", "tiny-dense", "--max", "3"]);
    assert!(o.status.success() && stderr(&o).contains("seed 42") && stderr(&o).contains("FP32"), "{}", stderr(&o));
}

/// What a headless run says when its settings cannot be had, and that it leaves the file alone.
#[test]
fn settings_that_cannot_be_read_stop_a_headless_run_and_are_left_alone() {
    let home = Home::new("errors");
    // nothing saved yet: `shared` is then the built-ins, and a profile cannot be found
    let r = home.json(&["--settings", "shared", "generate", "--model", "tiny-dense", "--prompt", "x", "--max-tokens", "2", "--mem-guard", "off"]);
    assert!(r.get("settings").is_none());
    assert_eq!(home.json(&["--settings", "shared", "settings_get"])["mode"], "shared");
    assert!(home.usage_error(&["--profile", "nobody", "models"]).contains("no profile \"nobody\""));
    assert!(!home.user_file().exists(), "looking for the user's file created it");

    home.write_user(USER);
    assert!(home.usage_error(&["--settings", "/no/such/dir/settings.json", "models"]).contains("does not exist"));
    let e = home.usage_error(&["--profile", "nobody", "models"]);
    assert!(e.contains("no profile \"nobody\"") && e.contains("agent-eval, n64-strict"), "{e}");
    assert!(home.usage_error(&["--no-settings", "--settings", "shared", "models"]).contains("--no-settings excludes"));
    assert!(home.usage_error(&["--settings"]).contains("--settings needs a value"));
    assert!(home.usage_error(&["--profile"]).contains("--profile needs a profile name"));
    // the flags belong before the command; after it they are the op's own arguments
    let e = home.usage_error(&["generate", "--model", "tiny-dense", "--prompt", "x", "--settings", "shared"]);
    assert!(e.contains("unknown flag --settings") && e.contains("goes before the command"), "{e}");

    // a value that cannot be read: a usage error naming the key
    let bad = home.dir.join("bad.json");
    std::fs::write(&bad, r#"{"schema": "tachibana/settings/v1", "values": {"sampling.top_p": 7, "display.theme": "night"}, "profiles": {"p": {"values": {"chat.stop": "never"}}}}"#).unwrap();
    let e = home.usage_error(&["--settings", bad.to_str().unwrap(), "models"]);
    assert!(e.contains("sampling.top_p must be a number, 0.05 to 1") && e.contains("profiles.p: chat.stop must be one of"), "{e}");
    // a key this version does not know is reported and kept; the run goes on
    let newer = home.dir.join("newer.json");
    std::fs::write(&newer, r#"{"schema": "tachibana/settings/v1", "values": {"sampling.max_tokens": 2, "future.key": 1}}"#).unwrap();
    let o = home.run(&["--json", "--settings", newer.to_str().unwrap(), "generate", "--model", "tiny-dense", "--prompt", "x", "--mem-guard", "off"]);
    assert!(o.status.success() && stderr(&o).contains("settings: future.key is not a setting this version knows"), "{}", stderr(&o));
    // a file that is not a settings file of this version: refused whole, never rewritten
    for (text, why) in [("{ nope", "not valid JSON"), (r#"{"schema": "tachibana/settings/v9", "values": {}}"#, "another version"), (r#"{"values": {}}"#, "no \"schema\" member")] {
        home.write_user(text);
        for args in [vec!["--settings", "shared", "models"], vec!["--profile", "agent-eval", "models"], vec!["--settings", "shared", "mcp"]] {
            let e = home.usage_error(&args);
            assert!(e.contains(why) && e.contains("left as it is"), "{args:?}: {e}");
        }
        // the TUI's entry does not refuse it: it comes up on the built-in defaults with no
        // save target and says why. Here it gets as far as finding that it has no
        // terminal, after the settings were read; the file is as it was (below)
        let o = home.run(&[]);
        let e = stderr(&o);
        assert!(o.status.code() == Some(1) && e.contains(why) && e.contains("--no-settings") && e.contains("the TUI needs a terminal"), "{:?}: {e}", o.status.code());
        // and with --no-settings it does not look at the file at all
        let o = home.run(&["--no-settings"]);
        assert!(o.status.code() == Some(1) && !stderr(&o).contains("settings:") && stderr(&o).contains("the TUI needs a terminal"), "{}", stderr(&o));
        assert_eq!(std::fs::read_to_string(home.user_file()).unwrap(), text);
        assert_eq!(std::fs::read_dir(home.user_file().parent().unwrap()).unwrap().count(), 1);
        // without the flags a headless run does not even look
        assert!(home.run(&["models"]).status.success());
    }
    // the TUI's own flag errors come before anything is read
    assert!(home.usage_error(&["--settings-write"]).contains("--settings-write is for a headless run"));
    assert!(home.usage_error(&["--mem-guard", "off"]).contains("--mem-guard before a command"));
    assert!(home.usage_error(&["--no-settings", "--profile", "x"]).contains("--no-settings excludes"));
}

/// One CLI process is one session: a `settings_set` line of a batch holds for the lines
/// after it, and for nothing else.
#[test]
fn a_batch_keeps_its_session_settings_for_the_lines_after() {
    let home = Home::new("batch");
    home.write_user(USER);
    let batch = home.dir.join("lines.jsonl");
    let gen = r#"{"op": "generate", "arguments": {"model": "tiny-dense", "prompt": "The Wired is", "seed": 2}, "mem_guard": "off"}"#;
    std::fs::write(&batch, format!("{gen}\n{}\n{gen}\n{}\n", r#"{"op": "settings_set", "arguments": {"values": {"sampling.max_tokens": 3}}}"#, r#"{"op": "settings_set", "arguments": {"values": {"memory.policy": "off"}}}"#)).unwrap();
    let o = home.run(&["call", "--batch", batch.to_str().unwrap()]);
    let lines: Vec<Value> = stdout(&o).lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(o.status.code(), Some(2), "the refused line is a usage error: {}", stdout(&o));
    assert!(lines[0]["result"].get("settings").is_none() && lines[0]["result"]["generated"].as_u64().unwrap() > 3, "{}", lines[0]);
    assert_eq!(lines[1]["result"]["session"], json!({"sampling.max_tokens": 3}));
    assert_eq!((&lines[2]["result"]["generated"], &lines[2]["result"]["settings"]), (&json!(3), &json!({"mode": "builtin", "profile": null, "file": null, "sha256": null, "applied": {"max_tokens": 3}, "session": ["max_tokens"]})));
    assert!(lines[3]["ok"] == false && lines[3]["error"].as_str().unwrap().contains("resources_policy"), "{}", lines[3]);
    // the next process starts without it
    assert!(home.json(&["generate", "--model", "tiny-dense", "--prompt", "x", "--max-tokens", "2", "--mem-guard", "off"]).get("settings").is_none());
    assert_eq!(std::fs::read_to_string(home.user_file()).unwrap(), USER);
}

// ---- the three MCP modes ----------------------------------------------------------------------

#[test]
fn the_three_mcp_modes() {
    let home = Home::new("modes");
    home.write_user(USER);
    let file = home.user_file();
    let (path, hash) = (file.to_str().unwrap().to_string(), sha256(&file));
    let mut defaults = Client::start(&home, &[]);
    let mut shared = Client::start(&home, &["--settings", "shared"]);
    let mut profile = Client::start(&home, &["--profile", "agent-eval"]);
    // settings never rewrite a schema, and the instructions say what may happen
    let tools = defaults.tools();
    assert_eq!(tools.as_array().unwrap().len(), ops::OPS.len());
    assert_eq!(shared.tools(), tools);
    assert_eq!(profile.tools(), tools);
    assert!(defaults.instructions.contains("defaults for arguments left out may come from a settings profile") && defaults.instructions.contains("`settings_get`"));
    assert_eq!(shared.instructions, defaults.instructions);
    for name in ["settings_get", "settings_set", "settings_write"] {
        let t = tools.as_array().unwrap().iter().find(|t| t["name"] == name).unwrap_or_else(|| panic!("{name} is not a tool"));
        assert_eq!(t["inputSchema"]["additionalProperties"], false);
    }

    let gen = json!({"model": "tiny-dense", "prompt": "The Wired is", "mem_guard": "off"});
    // defaults: nothing read, nothing filled
    let get = defaults.tool("settings_get", json!({})).unwrap();
    assert_eq!((&get["mode"], &get["profile"], &get["file"], &get["sha256"]), (&json!("builtin"), &Value::Null, &Value::Null, &Value::Null));
    assert!(defaults.tool("generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 3, "mem_guard": "off"})).unwrap().get("settings").is_none());
    // shared: the owner's saved shared values
    let get = shared.tool("settings_get", json!({})).unwrap();
    assert_eq!((&get["mode"], &get["profile"], &get["file"], &get["sha256"]), (&json!("shared"), &Value::Null, &json!(path), &json!(hash)));
    let row = |get: &Value, k: &str| get["settings"].as_array().unwrap().iter().find(|r| r["key"] == k).unwrap().clone();
    let t = row(&get, key::TEMPERATURE);
    assert_eq!((&t["value"], &t["source"], &t["scope"], &t["read"], &t["settable"]), (&json!(0.0), &json!("saved"), &json!("shared"), &json!(true), &json!(true)));
    let seed = row(&get, key::SEED);
    assert_eq!((&seed["value"], &seed["source"], &seed["scope"], &seed["read"]), (&json!(42), &json!("builtin"), &json!("profile"), &json!(false)), "the TUI's own seed is not passed on");
    let theme = row(&get, key::THEME);
    assert_eq!((&theme["value"], &theme["source"], &theme["scope"], &theme["read"], &theme["settable"]), (&json!("tokyo-night"), &json!("builtin"), &json!("app"), &json!(false), &json!(false)));
    assert_eq!(row(&get, key::MEM_SAFETY)["value"], 1.3);
    assert_eq!(get["profiles"].as_array().unwrap().iter().map(|p| p["name"].clone()).collect::<Vec<_>>(), [json!("agent-eval"), json!("n64-strict")]);
    let r = shared.tool("generate", gen.clone()).unwrap();
    assert_eq!(r["settings"]["applied"], json!({"temperature": 0.0, "top_p": 0.5, "max_tokens": 5, "variant": {"quant": "fp32"}, "threads.default": 3, "memory.safety": 1.3}));
    assert_eq!((&r["settings"]["mode"], &r["settings"]["file"], &r["settings"]["sha256"], &r["generated"]), (&json!("shared"), &json!(path), &json!(hash), &json!(5)));
    // profile: that profile's values
    let get = profile.tool("settings_get", json!({})).unwrap();
    assert_eq!((&get["mode"], &get["profile"], &get["file"]), (&json!("profile"), &json!("agent-eval"), &json!(path)));
    let seed = row(&get, key::SEED);
    assert_eq!((&seed["value"], &seed["source"], &seed["from"], &seed["read"]), (&json!(42), &json!("profile"), &json!("profile agent-eval"), &json!(true)));
    assert_eq!((row(&get, key::TEMPERATURE)["saved"].clone(), row(&get, key::MAX_TOKENS)["source"].clone()), (json!(0.0), json!("builtin")), "extends builtin: the saved max tokens are not read");
    let r = profile.tool("generate", json!({"model": "tiny-dense", "prompt": "The Wired is", "max_tokens": 3, "mem_guard": "off"})).unwrap();
    assert_eq!(r["settings"], json!({"mode": "profile", "profile": "agent-eval", "file": path, "sha256": hash, "applied": {"temperature": 0.0, "seed": 42, "threads.default": 4}}));

    // a job: filled when it is submitted, reported in its result
    let st = profile.job("chat_script", json!({"model": "tiny-dense", "steps": [{"user": "hi"}], "config": {"reply_cap": 4}, "mem_guard": "off"}));
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(st["result"]["settings"]["applied"], json!({"temperature": 0.0, "threads.default": 4}), "chat seeds follow chat.seed_random, which the profile leaves on");
    let st = shared.job("chat_script", json!({"model": "tiny-dense", "steps": [{"user": "hi"}], "seed": 1, "config": {"reply_cap": 4}, "mem_guard": "off"}));
    assert_eq!(st["result"]["settings"]["applied"]["config"], json!({"ctx_cap": 96, "kv_mode": "reset"}), "{st}");
    assert_eq!((&st["result"]["state"]["config"]["ctx_cap"], &st["result"]["state"]["config"]["reply_cap"]), (&json!(96), &json!(4)));

    // settings_set: this connection only, in memory; results say `session`
    let s = defaults.tool("settings_set", json!({"values": {"sampling.max_tokens": 4, "sampling.seed_random": false, "sampling.seed": 77}, "scope": "session"})).unwrap();
    assert_eq!((&s["scope"], &s["set"]), (&json!("session"), &json!({"sampling.max_tokens": 4, "sampling.seed_random": false, "sampling.seed": 77})));
    let r = defaults.tool("generate", gen.clone()).unwrap();
    assert_eq!(r["settings"], json!({"mode": "builtin", "profile": null, "file": null, "sha256": null, "applied": {"max_tokens": 4, "seed": 77}, "session": ["max_tokens", "seed"]}));
    assert_eq!((&r["generated"], &r["seed"]), (&json!(4), &json!(77)));
    let get = defaults.tool("settings_get", json!({})).unwrap();
    assert_eq!((row(&get, key::MAX_TOKENS)["source"].clone(), get["session"]["sampling.seed"].clone()), (json!("session"), json!(77)));
    // over a profile, the session wins and the rest is still the profile's
    profile.tool("settings_set", json!({"values": {"sampling.temperature": 0.4}})).unwrap();
    let r = profile.tool("generate", json!({"model": "tiny-dense", "prompt": "x", "max_tokens": 2, "mem_guard": "off"})).unwrap();
    assert_eq!((&r["settings"]["applied"], &r["settings"]["session"]), (&json!({"temperature": 0.4, "seed": 42, "threads.default": 4}), &json!(["temperature"])));
    // null clears; an argument given still wins
    let s = defaults.tool("settings_set", json!({"values": {"sampling.max_tokens": null, "sampling.seed_random": null}})).unwrap();
    assert_eq!((&s["cleared"], &s["session"]), (&json!(["sampling.max_tokens", "sampling.seed_random"]), &json!({"sampling.seed": 77})));
    assert!(defaults.tool("generate", json!({"model": "tiny-dense", "prompt": "x", "max_tokens": 2, "mem_guard": "off"})).unwrap().get("settings").is_none(), "a seed alone fixes nothing");
    // what settings_set does not take
    let e = defaults.tool("settings_set", json!({"values": {"memory.policy": "off"}})).unwrap_err();
    assert!(e.contains("resources_policy"), "{e}");
    for (values, why) in [
        (json!({"display.theme": "night"}), "read by the TUI only"),
        (json!({"memory.safety": 1.5}), "configures the run when it starts"),
        (json!({"paths.models_root": "/x"}), "configures the run when it starts"),
        (json!({"no.such": 1}), "is not a setting"),
        (json!({"sampling.temperature": "hot"}), "must be a number, 0 to 2"),
        (json!({"sampling.max_tokens": 9, "sampling.top_p": 5}), "sampling.top_p must be"),
    ] {
        let e = defaults.tool("settings_set", json!({"values": values})).unwrap_err();
        assert!(e.contains(why), "{values}: {e}");
    }
    assert!(defaults.tool("settings_set", json!({"values": {}, "scope": "process"})).unwrap_err().contains("scope must be \"session\""));
    assert_eq!(defaults.tool("settings_get", json!({})).unwrap()["session"], json!({"sampling.seed": 77}), "a refused call sets nothing, not even its valid half");
    // the other connections never saw any of it, and no file changed
    assert_eq!(shared.tool("settings_get", json!({})).unwrap()["session"], json!({}));
    drop((defaults, shared, profile));
    assert_eq!(std::fs::read_to_string(home.user_file()).unwrap(), USER);
}

// ---- settings_write ----------------------------------------------------------------------------

/// `settings_write` writes where it is told and nowhere else, and never the owner's file
/// unless the owner's harness started the server with `--settings-write`.
#[test]
fn settings_write_takes_an_explicit_path_and_guards_the_owners_file() {
    let home = Home::new("write");
    home.write_user(USER);
    let owner = home.user_file();
    let project = home.dir.join("project").join("tachibana.settings.json");
    let pp = project.to_str().unwrap().to_string();
    let mut c = Client::start(&home, &["--profile", "agent-eval"]);

    // no path, no write
    for args in [json!({}), json!({"values": {"sampling.temperature": 0.2}}), json!({"path": ""}), json!({"path": pp}), json!({"path": pp, "from": "memory"}), json!({"path": pp, "values": {}, "extends": "shared"})] {
        assert!(c.tool("settings_write", args.clone()).is_err(), "{args}");
    }
    assert!(!project.exists());
    // a profile for a project, in a new file
    let w = c.tool("settings_write", json!({"path": pp, "profile": "ci", "values": {"sampling.temperature": 0.2, "sampling.seed": 42, "sampling.seed_random": false}})).unwrap();
    assert_eq!((&w["path"], &w["created"], &w["profile"], &w["extends"], &w["sha256"]), (&json!(pp), &json!(true), &json!("ci"), &json!("builtin"), &json!(sha256(&project))));
    // what is in force for this connection (the profile, and a session value), as the file's own values
    c.tool("settings_set", json!({"values": {"sampling.max_tokens": 6}})).unwrap();
    let w = c.tool("settings_write", json!({"path": pp, "from": "effective", "values": {"sampling.top_p": 0.8, "sampling.seed": null}})).unwrap();
    assert_eq!((&w["created"], &w["from_session"]), (&json!(false), &json!(["sampling.max_tokens"])));
    let written: Value = serde_json::from_str(&std::fs::read_to_string(&project).unwrap()).unwrap();
    assert_eq!(
        written,
        json!({"schema": "tachibana/settings/v1",
               "values": {"sampling.temperature": 0.0, "sampling.max_tokens": 6, "sampling.top_p": 0.8, "threads.default": 4},
               "profiles": {"ci": {"extends": "builtin", "values": {"sampling.temperature": 0.2, "sampling.seed": 42, "sampling.seed_random": false}}},
               "tui": {}}),
        "the default-equal seed_random=false of the profile in force is not a difference from the built-ins for the file's own values"
    );
    assert_eq!(std::fs::read_dir(project.parent().unwrap()).unwrap().count(), 1, "no temporary file is left");
    // a run loads it by path
    let r = home.json(&["--settings", &pp, "--profile", "ci", "generate", "--model", "tiny-dense", "--prompt", "x", "--max-tokens", "2", "--mem-guard", "off"]);
    assert_eq!(r["settings"]["applied"], json!({"temperature": 0.2, "seed": 42}));
    // an existing profile is updated, the rest of the file stays
    let w = c.tool("settings_write", json!({"path": pp, "profile": "ci", "extends": "shared", "values": {"sampling.temperature": null, "chat.reply_cap": 9}})).unwrap();
    assert_eq!((&w["removed"], &w["extends"]), (&json!(["sampling.temperature"]), &json!("shared")));
    let written: Value = serde_json::from_str(&std::fs::read_to_string(&project).unwrap()).unwrap();
    assert_eq!(written["profiles"]["ci"], json!({"extends": "shared", "values": {"sampling.seed": 42, "sampling.seed_random": false, "chat.reply_cap": 9}}));
    assert_eq!(written["values"]["sampling.top_p"], 0.8);
    // a value that cannot be a setting, and a file that is not a settings file: nothing is written
    assert!(c.tool("settings_write", json!({"path": pp, "values": {"sampling.temperature": 9}})).unwrap_err().contains("0 to 2"));
    assert!(c.tool("settings_write", json!({"path": pp, "values": {"no.such": 1}})).unwrap_err().contains("is not a setting"));
    let notes = home.dir.join("notes.json");
    std::fs::write(&notes, r#"{"my": "notes"}"#).unwrap();
    let e = c.tool("settings_write", json!({"path": notes.to_str().unwrap(), "values": {"sampling.temperature": 0.2}})).unwrap_err();
    assert!(e.contains("no \"schema\" member") && e.contains("left as it is"), "{e}");
    assert_eq!(std::fs::read_to_string(&notes).unwrap(), r#"{"my": "notes"}"#);

    // the owner's file: refused, however the path is spelled, and the refusal says how
    let spelled = [owner.to_str().unwrap().to_string(), format!("{}/tachibana/../tachibana/SETTINGS.json", home.dir.join("xdg").display())];
    for p in &spelled {
        let e = c.tool("settings_write", json!({"path": p, "values": {"sampling.temperature": 1.9}})).unwrap_err();
        assert!(e.contains("refused") && e.contains("the settings file the TUI reads") && e.contains("--settings-write"), "{p}: {e}");
    }
    assert_eq!(std::fs::read_to_string(&owner).unwrap(), USER);
    assert_eq!(c.tool("settings_get", json!({})).unwrap()["write_allowed"], false);
    // so is it for a server in defaults mode, which read nothing, and for the CLI
    let mut plain = Client::start(&home, &[]);
    assert!(plain.tool("settings_write", json!({"path": spelled[0], "from": "effective"})).unwrap_err().contains("--settings-write"));
    let o = home.run(&["settings_write", "--path", &spelled[0], "--values", r#"{"sampling.temperature": 1.9}"#]);
    assert!(o.status.code() == Some(1) && stderr(&o).contains("--settings-write"), "{:?} {}", o.status.code(), stderr(&o));
    assert_eq!(std::fs::read_to_string(&owner).unwrap(), USER);
    // the copy under HOME is not the file this user's TUI reads (XDG_CONFIG_HOME is set): an explicit path like any other
    assert!(plain.tool("settings_write", json!({"path": home.home_file().to_str().unwrap(), "values": {"sampling.temperature": 1.1}})).is_ok());

    // started with --settings-write, the server may; what it does not name stays
    let mut trusted = Client::start(&home, &["--settings-write"]);
    assert_eq!(trusted.tool("settings_get", json!({})).unwrap()["write_allowed"], true);
    let w = trusted.tool("settings_write", json!({"path": spelled[0], "values": {"sampling.temperature": 1.9, "display.theme": "silver"}})).unwrap();
    assert_eq!(w["created"], false);
    let now: Value = serde_json::from_str(&std::fs::read_to_string(&owner).unwrap()).unwrap();
    let was: Value = serde_json::from_str(USER).unwrap();
    assert_eq!((&now["values"]["sampling.temperature"], &now["values"]["display.theme"]), (&json!(1.9), &json!("silver")));
    assert_eq!((&now["profiles"], &now["tui"], &now["values"]["chat.system"]), (&was["profiles"], &was["tui"], &was["values"]["chat.system"]));
    // an owner who has never saved: no file and no directory yet. The path is the same
    // file however it is spelled, and nothing is created
    let fresh = Home::new("write-fresh");
    let mut f = Client::start(&fresh, &[]);
    let target = fresh.user_file();
    let real = std::fs::canonicalize(fresh.dir.join("xdg")).unwrap();
    for p in [target.to_str().unwrap().to_string(), format!("{}/tachibana/../tachibana/settings.json", fresh.dir.join("xdg").display()), format!("{}/tachibana/settings.json", real.display()), format!("{}/x/../Tachibana/./SETTINGS.json", real.display())] {
        let e = f.tool("settings_write", json!({"path": p, "values": {"sampling.temperature": 1.9}})).unwrap_err();
        assert!(e.contains("refused") && e.contains("--settings-write"), "{p}: {e}");
    }
    assert_eq!(std::fs::read_dir(fresh.dir.join("xdg")).unwrap().count(), 0, "the refused write made the directory");
    drop(f);
    // on the command line, after the command, --profile is the op's own argument
    let cli = home.dir.join("cli.json");
    let r = home.json(&["settings_write", "--path", cli.to_str().unwrap(), "--profile", "p", "--values", r#"{"threads.default": "all"}"#]);
    assert_eq!((&r["profile"], &r["written"]), (&json!("p"), &json!({"threads.default": "all"})));
    assert_eq!(home.json(&["--settings", cli.to_str().unwrap(), "--profile", "p", "settings_get"])["profile"], "p");
}

// ---- the precedence table, row by row ------------------------------------------------------------

const CHAIN: &str = r#"{
  "schema": "tachibana/settings/v1",
  "values": {"sampling.temperature": 0.3, "sampling.top_p": 0.5, "sampling.max_tokens": 6, "sampling.precision": "fp32", "sampling.top_k": 4,
             "sampling.seed": 9, "sampling.seed_random": false, "chat.seed_random": false,
             "chat.reply_cap": 6, "chat.kv_mode": "reset", "chat.ctx_cap": 96, "chat.system": "saved", "chat.episodes": false,
             "threads.default": 3},
  "profiles": {
    "over": {"extends": "shared", "values": {"sampling.temperature": 0.1, "sampling.max_tokens": 7, "sampling.top_k": 2, "chat.reply_cap": 7, "chat.system": "from the profile", "threads.default": 4}},
    "alone": {"extends": "builtin", "values": {"sampling.max_tokens": 7}},
    "seeded": {"extends": "builtin", "values": {"sampling.seed_random": false}},
    "seed-only": {"extends": "builtin", "values": {"sampling.seed": 7}},
    "chat-seeded": {"extends": "builtin", "values": {"chat.seed_random": false, "sampling.seed": 21}}
  }
}"#;

/// Row 1: temperature, top-p, max new tokens, precision, MoE top-k. The op argument, then
/// the session (`settings_set`), then the profile, then the saved shared values, then the
/// built-in default (the op's own).
#[test]
fn precedence_of_the_sampling_arguments() {
    let dir = temp("row1");
    let base = json!({"model": "tiny-moe", "prompt": "The Wired is"});
    // 8 built in: nothing is filled, the op keeps its own defaults
    assert_eq!(filled(&Settings::builtin(), "generate", base.clone()), (json!({}), base.clone()));
    // 7 saved
    let saved = headless(&dir, CHAIN, None);
    assert_eq!(filled(&saved, "generate", base.clone()).0, json!({"temperature": 0.3, "top_p": 0.5, "max_tokens": 6, "variant": {"quant": "fp32", "top_k": 4}}));
    // 6 profile, over the saved values it extends; one that extends the built-ins hides them
    let mut over = headless(&dir, CHAIN, Some("over"));
    assert_eq!(filled(&over, "generate", base.clone()).0, json!({"temperature": 0.1, "top_p": 0.5, "max_tokens": 7, "variant": {"quant": "fp32", "top_k": 2}}));
    assert_eq!(filled(&headless(&dir, CHAIN, Some("alone")), "generate", base.clone()).0, json!({"max_tokens": 7}));
    // 3 session; `native` is the model's own top-k, so the session takes the profile's 2 away
    over.set_session(key::TEMPERATURE, json!(0.9)).unwrap();
    over.set_session(key::TOP_K, json!("native")).unwrap();
    over.set_session(key::PRECISION, json!("n64-qat")).unwrap();
    assert_eq!(filled(&over, "generate", base.clone()).0, json!({"temperature": 0.9, "top_p": 0.5, "max_tokens": 7, "variant": {"quant": "n64"}}));
    // 1 the call: what is given is never touched, and a variant or sides of its own keep the settings' variant out
    let given = json!({"model": "tiny-moe", "prompt": "x", "temperature": 1.5, "top_p": 0.95, "max_tokens": 2, "variant": {"top_k": 1}});
    assert_eq!(filled(&over, "generate", given.clone()), (json!({}), given));
    let sides = json!({"models": [{"model": "tiny-moe"}, {"model": "tiny-dense", "variant": {"quant": "fp32"}}], "prompt": "x"});
    let (applied, after) = filled(&saved, "generate", sides.clone());
    assert_eq!((applied, &after["models"], after.get("variant")), (json!({"temperature": 0.3, "top_p": 0.5, "max_tokens": 6}), &sides["models"], None));
    // an argument the op does not declare at the top level is not invented, and nothing goes inside a spec
    assert_eq!(filled(&saved, "score", json!({"model": "tiny-moe", "text": "x"})).0, json!({"variant": {"quant": "fp32", "top_k": 4}}));
    let spec = json!({"models": ["tiny-moe"], "spec": {"datasets": []}});
    assert_eq!(filled(&saved, "suite", spec.clone()), (json!({}), spec));
    assert_eq!(filled(&saved, "compare", json!({"a": {"model": "tiny-moe"}, "b": {"model": "tiny-dense"}, "prompt": "x"})).0, json!({"temperature": 0.3, "top_p": 0.5, "max_tokens": 6}));

    // through the ops layer: the same values, and the result says which came from the session
    let c = ctx(over);
    // a fixed seed: an unseeded run draws one, and the tiny model then sometimes stops before the cap
    let r = call(&c, "generate", json!({"model": "tiny-moe", "prompt": "The Wired is", "seed": 3}));
    assert_eq!(r["settings"]["applied"], json!({"temperature": 0.9, "top_p": 0.5, "max_tokens": 7, "variant": {"quant": "n64"}, "threads.default": 4}));
    assert_eq!(r["settings"]["session"], json!(["temperature", "variant.quant"]));
    assert_eq!((&r["generated"], &r["variant"]), (&json!(7), &json!({"quant": "n64", "top_k": 2, "label": "N64-QAT"})), "the model's own top-k");
    // the many-model form has its own argument plumbing: sampling is filled, the sides keep their variants
    let r = call(&c, "generate", json!({"models": [{"model": "tiny-moe"}, {"model": "tiny-dense", "variant": {"quant": "fp32"}}], "prompt": "x", "seed": 3}));
    assert_eq!((&r["settings"]["applied"], &r["settings"]["session"]), (&json!({"temperature": 0.9, "top_p": 0.5, "max_tokens": 7, "threads.default": 4}), &json!(["temperature"])));
    let sides = r["results"].as_array().unwrap();
    assert_eq!((&sides[0]["generated"], &sides[0]["variant"]["quant"], &sides[1]["variant"]["quant"], sides[0].get("settings")), (&json!(7), &json!("n64"), &json!("fp32"), None));
    let r = call(&c, "generate", json!({"model": "tiny-moe", "prompt": "x", "max_tokens": 2, "seed": 3, "variant": {"quant": "fp32", "top_k": 1}}));
    assert_eq!((&r["generated"], &r["variant"]["top_k"], &r["settings"]["applied"]), (&json!(2), &json!(1), &json!({"temperature": 0.9, "top_p": 0.5, "threads.default": 4})));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Row 2: the seed. The op argument, the session, the profile; the saved value is the
/// TUI's own and is not passed to a headless run; built in, a headless run draws one.
#[test]
fn precedence_of_the_seed() {
    let dir = temp("row2");
    // (everything else is given, so only the seed is left to fill)
    let base = json!({"model": "tiny-dense", "prompt": "x", "max_tokens": 2, "temperature": 1.0, "top_p": 0.9, "variant": {"quant": "n64"}});
    // 8 built in: drawn at random, and returned
    let plain = ctx(Settings::builtin());
    let r = call(&plain, "generate", base.clone());
    assert!(r["seed"].is_u64() && r.get("settings").is_none());
    // 7 saved (seed 9, random off): the TUI reads its own, a headless run does not
    assert_eq!(filled(&headless(&dir, CHAIN, None), "generate", base.clone()).0, json!({}));
    let app = Settings::load(&dir.join("settings.json"), None).unwrap();
    assert_eq!((app.reader(), filled(&app, "generate", base.clone()).0), (Reader::App, json!({"seed": 9})));
    // 6 profile: only one that sets "random seed" to off fixes the seed
    assert_eq!(filled(&headless(&dir, CHAIN, Some("seeded")), "generate", base.clone()).0, json!({"seed": 42}), "the built-in seed");
    assert_eq!(filled(&headless(&dir, CHAIN, Some("seed-only")), "generate", base.clone()).0, json!({}), "a seed without the switch fixes nothing");
    assert_eq!(filled(&headless(&dir, CHAIN, Some("over")), "generate", base.clone()).0, json!({}), "the saved switch is not read through a profile either");
    // 3 session
    let mut st = headless(&dir, CHAIN, Some("seeded"));
    st.set_session(key::SEED, json!(11)).unwrap();
    assert_eq!(filled(&st, "generate", base.clone()).0, json!({"seed": 11}));
    st.set_session(key::SEED_RANDOM, json!(true)).unwrap();
    assert_eq!(filled(&st, "generate", base.clone()).0, json!({}), "the session switched random back on");
    st.clear_session(key::SEED_RANDOM);
    // 1 the call
    let c = ctx(st);
    let r = call(&c, "generate", base.clone());
    assert_eq!((&r["seed"], &r["settings"]["applied"], &r["settings"]["session"]), (&json!(11), &json!({"seed": 11}), &json!(["seed"])));
    let mut with_seed = base.clone();
    with_seed["seed"] = json!(5);
    let r = call(&c, "generate", with_seed);
    assert!(r["seed"] == 5 && r.get("settings").is_none());
    // every op that declares a seed follows the same switch
    assert_eq!(filled(&c.settings(), "bench", json!({"models": ["tiny-dense"]})).0, json!({"seed": 11}));
    // the ops that start a conversation follow "random seed every turn" instead
    assert_eq!(filled(&c.settings(), "chat_open", json!({"model": "tiny-dense"})).0, json!({}));
    let chat = headless(&dir, CHAIN, Some("chat-seeded"));
    for op in ["chat_open", "chat_script", "chat_load"] {
        assert_eq!(filled(&chat, op, json!({"model": "tiny-dense"})).0, json!({"seed": 21}), "{op}");
    }
    assert_eq!(filled(&chat, "generate", base.clone()).0, json!({}));
    // a turn of a conversation that exists is the session's own business: never filled
    let turn = json!({"session_id": "chat-1", "user": "hi"});
    assert_eq!(filled(&chat, "chat_send", turn.clone()), (json!({}), turn));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Row 3: the Chat group. The `config` of `chat_open` / `chat_script`, field by field; the
/// session; the profile; the saved shared values; the built-in default. A conversation
/// that is open keeps its own configuration.
#[test]
fn precedence_of_the_chat_group() {
    let dir = temp("row3");
    let open = json!({"model": "tiny-dense", "seed": 1});
    // 8 built in
    let r = call(&ctx(Settings::builtin()), "chat_open", open.clone());
    assert_eq!((&r["config"]["reply_cap"], &r["config"]["kv_mode"], &r["config"]["ctx_cap"], &r["config"]["episodes"]), (&json!(128), &json!("stream"), &json!(128), &json!(true)));
    // 7 saved: the shared fields; the system prompt is a `profile` setting and is not passed on
    let saved = headless(&dir, CHAIN, None);
    assert_eq!(filled(&saved, "chat_open", open.clone()).0, json!({"temperature": 0.3, "top_p": 0.5, "variant": {"quant": "fp32", "top_k": 4}, "config": {"ctx_cap": 96, "reply_cap": 6, "kv_mode": "reset", "episodes": false}}));
    // 6 profile
    let mut over = headless(&dir, CHAIN, Some("over"));
    assert_eq!(filled(&over, "chat_script", open.clone()).0["config"], json!({"ctx_cap": 96, "reply_cap": 7, "kv_mode": "reset", "episodes": false, "system": "from the profile"}));
    // 3 session
    over.set_session(key::CHAT_REPLY_CAP, json!(8)).unwrap();
    over.set_session(key::CHAT_CTX_CAP, json!("model")).unwrap();
    assert_eq!(filled(&over, "chat_open", open.clone()).0["config"], json!({"reply_cap": 8, "kv_mode": "reset", "episodes": false, "system": "from the profile"}), "the model's own context cap is nothing to send");
    // 1 the call, field by field
    let c = ctx(over);
    let r = call(&c, "chat_open", json!({"model": "tiny-dense", "seed": 1, "config": {"reply_cap": 9, "system": ""}}));
    assert_eq!(r["settings"]["applied"]["config"], json!({"kv_mode": "reset", "episodes": false}));
    assert_eq!(r["settings"].get("session"), None);
    let cfg = &r["config"];
    assert_eq!((&cfg["reply_cap"], &cfg["system"], &cfg["kv_mode"], &cfg["ctx_cap"], &cfg["episodes"]), (&json!(9), &json!(""), &json!("reset"), &json!(128), &json!(false)));
    let r = call(&c, "chat_open", open.clone());
    assert_eq!((&r["config"]["reply_cap"], &r["config"]["system"], &r["settings"]["session"]), (&json!(8), &json!("from the profile"), &json!(["config.reply_cap"])));
    // the conversation's own configuration: a later settings_set does not reach it, chat_edit does
    let id = r["session_id"].clone();
    call(&c, "settings_set", json!({"values": {"chat.reply_cap": 20, "chat.kv_mode": "prefix"}}));
    let st = call(&c, "chat_state", json!({"session_id": id}));
    assert_eq!((&st["config"]["reply_cap"], &st["config"]["kv_mode"]), (&json!(8), &json!("reset")));
    assert!(st["settings"]["applied"].get("config").is_none());
    call(&c, "chat_edit", json!({"session_id": id, "op": "set_config", "args": {"reply_cap": 12}}));
    assert_eq!(call(&c, "chat_state", json!({"session_id": id}))["config"]["reply_cap"], 12);
    // the ops that take a config of another kind are left alone
    for op in ["budget", "scenario", "recall"] {
        let (applied, _) = filled(&c.settings(), op, json!({"model": "tiny-dense"}));
        assert!(applied.get("config").is_none(), "{op}: {applied}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A job submitted over MCP is filled before its memory is planned, and its result still
/// says what was filled (`Ctx::prefill`).
#[test]
fn a_job_is_planned_from_its_filled_arguments() {
    let dir = temp("job");
    let c = ctx(headless(&dir, CHAIN, None));
    let op = ops::find_op("chat_script").unwrap();
    let plain = json!({"model": "tiny-dense", "steps": [{"user": "hi", "scripted_reply": "<mood:idle>hi."}], "seed": 1});
    let cfg = c.resolve("tiny-dense").unwrap().cfg.unwrap();
    let session_bytes = |arguments: &Value| -> u64 { guard::plan_for(&c, op, arguments).items.iter().filter(|i| i.kind == resources::Kind::Session).map(|i| i.bytes).sum() };
    assert_eq!(session_bytes(&plain), resources::estimate_session(&cfg, 128).total_bytes);
    let mut arguments = plain.clone();
    c.prefill(op, &mut arguments);
    assert_eq!(arguments["config"]["ctx_cap"], 96);
    assert!(arguments[ops::SETTINGS_TICKET].is_u64());
    assert_eq!(session_bytes(&arguments), resources::estimate_session(&cfg, 96).total_bytes, "the plan is for the context cap the job will run with");
    // run as the job manager runs it: the ticket is taken off and the result reports the fill
    let job = c.jobs.submit(&c, op, arguments.clone());
    c.jobs.wait(&job, Duration::from_secs(60));
    let st = job.status(true, false);
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(st["result"]["settings"]["applied"]["config"], json!({"ctx_cap": 96, "reply_cap": 6, "kv_mode": "reset", "episodes": false}));
    assert_eq!(st["result"]["state"]["config"]["ctx_cap"], 96);
    // a ticket is good once, and one nobody issued is an unknown argument like any other
    assert!(call_err(&c, "chat_script", arguments).contains("__settings_ticket"));
    let mut forged = plain.clone();
    forged[ops::SETTINGS_TICKET] = json!(12345);
    assert!(call_err(&c, "chat_script", forged).contains("__settings_ticket"));
    // with built-in settings prefill changes nothing
    let b = ctx(Settings::builtin());
    let mut untouched = plain.clone();
    b.prefill(op, &mut untouched);
    assert_eq!(untouched, plain);
    let _ = std::fs::remove_dir_all(&dir);
}

const GUARD: &str = r#"{
  "schema": "tachibana/settings/v1",
  "values": {"memory.policy": "warn", "memory.headroom_mb": 64, "memory.safety": 1.3},
  "profiles": {"loose": {"extends": "builtin", "values": {"memory.policy": "off", "memory.headroom_mb": 32, "memory.safety": 1.5}},
               "bare": {"extends": "shared", "values": {}}}
}"#;

/// Rows 4 and 5: the memory guard. Policy: the `mem_guard` argument, the job, the session,
/// the process, `TACHIBANA_MEM_GUARD`, the profile, the saved settings, `enforce`.
/// Headroom and safety factor: the environment, the profile, the saved settings, the
/// built-in rule. `docs/resources-policy.md` has the chain; the settings are its two new
/// links, below the environment.
#[test]
fn precedence_of_the_memory_guard() {
    let dir = temp("row4");
    let scope_of = |c: &Ctx, arguments: Value| -> (Value, Value) {
        let r = call(c, "resources", arguments);
        (r["effective_policy"].clone(), r["effective_scope"].clone())
    };
    // 8 default, 7 saved, 6 profile
    assert_eq!(scope_of(&ctx(Settings::builtin()), json!({})), (json!("enforce"), json!("default")));
    let saved = ctx(headless(&dir, GUARD, None));
    assert_eq!(scope_of(&saved, json!({})), (json!("warn"), json!("settings")));
    assert_eq!(scope_of(&ctx(headless(&dir, GUARD, Some("bare"))), json!({})), (json!("warn"), json!("settings")), "a profile that extends shared and sets none");
    let c = ctx(headless(&dir, GUARD, Some("loose")));
    assert_eq!(scope_of(&c, json!({})), (json!("off"), json!("profile")));
    let r = call(&c, "resources", json!({}));
    assert_eq!((&r["status"]["policy"]["profile"], r["status"]["policy"].get("settings")), (&json!("off"), None));
    assert_eq!(r["settings"]["applied"], json!({"memory.policy": "off", "memory.headroom_mb": 32, "memory.safety": 1.5}));
    assert_eq!((r["status"]["config"]["headroom_bytes"].as_u64(), r["status"]["config"]["safety_factor"].as_f64()), (Some(32 * MIB), Some(1.5)));
    assert_eq!(call(&saved, "resources", json!({}))["status"]["config"]["headroom_bytes"], 64 * MIB);
    // an assessment names the new scopes
    let pre = call(&c, "resources_preflight", json!({"op": "generate", "arguments": {"model": "tiny-dense", "prompt": "x"}}));
    assert_eq!((&pre["assessment"]["policy"], &pre["assessment"]["policy_scope"], &pre["assessment"]["safety_factor"]), (&json!("off"), &json!("profile"), &json!(1.5)));
    assert_eq!(call(&saved, "resources_preflight", json!({"op": "generate", "arguments": {"model": "tiny-dense", "prompt": "x"}}))["assessment"]["policy_scope"], "settings");
    // 5 the environment outranks the profile
    let e = ctx_env(headless(&dir, GUARD, Some("loose")), Some(Policy::Enforce));
    assert_eq!(scope_of(&e, json!({})), (json!("enforce"), json!("environment")));
    assert!(call(&e, "resources", json!({}))["settings"]["applied"].get("memory.policy").is_none(), "the profile's policy is not the one in force");
    // 4 the process, 3 the session, 2 the job, 1 the call
    call(&e, "resources_policy", json!({"scope": "process", "policy": "warn"}));
    assert_eq!(scope_of(&e, json!({})), (json!("warn"), json!("process")));
    call(&e, "resources_policy", json!({"scope": "session", "policy": "off"}));
    assert_eq!(scope_of(&e, json!({})), (json!("off"), json!("session")));
    let job = call(&e, "resources_preflight", json!({"op": "bench", "arguments": {"models": ["tiny-dense"], "mem_guard": "warn"}}));
    assert_eq!((&job["assessment"]["policy"], &job["assessment"]["policy_scope"]), (&json!("warn"), &json!("job")));
    assert_eq!(scope_of(&e, json!({"mem_guard": "enforce"})), (json!("enforce"), json!("invocation")));
    // and back down the chain as each link is cleared
    call(&e, "resources_policy", json!({"scope": "session", "policy": "clear"}));
    call(&e, "resources_policy", json!({"scope": "process", "policy": "clear"}));
    assert_eq!(scope_of(&e, json!({})), (json!("enforce"), json!("environment")));
    // settings_get says where the three come from
    let row = |c: &Ctx, k: &str| call(c, "settings_get", json!({}))["settings"].as_array().unwrap().iter().find(|r| r["key"] == k).unwrap().clone();
    assert_eq!((row(&c, key::MEM_POLICY)["value"].clone(), row(&c, key::MEM_POLICY)["from"].clone()), (json!("off"), json!("profile loose")));
    assert_eq!((row(&e, key::MEM_POLICY)["value"].clone(), row(&e, key::MEM_POLICY)["source"].clone()), (json!("enforce"), json!("environment")));
    assert_eq!((row(&saved, key::MEM_HEADROOM_MB)["value"].clone(), row(&saved, key::MEM_HEADROOM_MB)["source"].clone()), (json!(64), json!("saved")));
    assert_eq!((row(&c, key::MEM_SAFETY)["value"].clone(), row(&c, key::MEM_SAFETY)["source"].clone()), (json!(1.5), json!("profile")));

    // the real variables, through the binary: they outrank the file, each on its own
    let home = Home::new("row5");
    home.write_user(GUARD);
    let pick = |v: &Value| (v["effective_policy"].clone(), v["effective_scope"].clone(), v["status"]["config"]["headroom_bytes"].clone(), v["status"]["config"]["safety_factor"].clone());
    let none = home.json(&["resources"]);
    assert_eq!(pick(&none), (json!("enforce"), json!("default"), Value::Null, json!(1.1)));
    let shared = home.json(&["--settings", "shared", "resources"]);
    assert_eq!(pick(&shared), (json!("warn"), json!("settings"), json!(64 * MIB), json!(1.3)));
    assert_eq!(shared["status"]["policy"]["settings"], "warn");
    let loose = home.json(&["--profile", "loose", "resources"]);
    assert_eq!(pick(&loose), (json!("off"), json!("profile"), json!(32 * MIB), json!(1.5)));
    let env = [("TACHIBANA_MEM_GUARD", "enforce"), ("TACHIBANA_MEM_HEADROOM_MB", "16"), ("TACHIBANA_MEM_SAFETY", "1.2")];
    let all = home.json_env(&["--profile", "loose", "resources"], &env);
    assert_eq!(pick(&all), (json!("enforce"), json!("environment"), json!(16 * MIB), json!(1.2)));
    assert!(all.get("settings").is_none(), "nothing of the profile is in force");
    let one = home.json_env(&["--profile", "loose", "resources"], &[("TACHIBANA_MEM_SAFETY", "1.2"), ("TACHIBANA_MEM_HEADROOM_MB", "a lot")]);
    assert_eq!(pick(&one), (json!("off"), json!("profile"), json!(32 * MIB), json!(1.2)), "a variable that cannot be read outranks nothing");
    assert_eq!(one["settings"]["applied"], json!({"memory.policy": "off", "memory.headroom_mb": 32}));
    let rows = home.json_env(&["--profile", "loose", "settings_get"], &env);
    let row = |k: &str| rows["settings"].as_array().unwrap().iter().find(|r| r["key"] == k).unwrap().clone();
    for (k, v) in [(key::MEM_POLICY, json!("enforce")), (key::MEM_HEADROOM_MB, json!(16)), (key::MEM_SAFETY, json!(1.2))] {
        assert_eq!((row(k)["value"].clone(), row(k)["source"].clone()), (v, json!("environment")), "{k}");
    }
    // the command line's two places: before the command the session, after it the call
    assert_eq!(pick(&home.json(&["--profile", "loose", "--mem-guard", "warn", "resources"])).1, "session");
    assert_eq!(pick(&home.json(&["--mem-guard", "warn", "--profile", "loose", "resources"])).1, "session");
    assert_eq!(pick(&home.json(&["--profile", "loose", "resources", "--mem-guard", "enforce"])).1, "invocation");
    let _ = std::fs::remove_dir_all(&dir);
}

fn echo_schema() -> Value {
    json!({"type": "object", "properties": {"threads": {"type": "integer"}, "label": {"type": "string"}}, "additionalProperties": false})
}

fn echo_workers_schema() -> Value {
    json!({"type": "object", "properties": {"workers": {"type": "integer"}}, "additionalProperties": false})
}

fn echo(ctx: &Ctx, a: Value, _ctl: &JobCtl) -> anyhow::Result<Value> {
    Ok(ctx.finish("echo", json!({"got": a}), &[]))
}

/// An op with a thread argument of its own (none of the registry has one at the top level
/// today: theirs are inside `spec`, which the default thread count reaches instead).
static ECHO: OpDef = OpDef {
    name: "echo",
    summary: "Test op.",
    kind: OpKind::Sync,
    schema: echo_schema,
    run: echo,
};
static ECHO_WORKERS: OpDef = OpDef {
    name: "echo_workers",
    summary: "Test op.",
    kind: OpKind::Sync,
    schema: echo_workers_schema,
    run: echo,
};

/// Row 7: threads for a job. The op argument, the session, the profile, the saved
/// settings, then cores divided by running jobs.
#[test]
fn precedence_of_the_thread_default() {
    let dir = temp("row7");
    let run = |c: &Ctx, op: &'static OpDef, arguments: Value| ops::run_def(c, op, arguments, &JobCtl::new("test")).unwrap();
    // 8 built in: the cores (8 on the test machine) divided among the running jobs
    let b = ctx(Settings::builtin());
    assert_eq!((b.default_threads(), call(&b, "resources", json!({}))["default_threads"].clone()), (8, json!(8)));
    assert!(run(&b, &ECHO, json!({})).get("settings").is_none());
    // 7 saved, 6 profile
    let saved = ctx(headless(&dir, CHAIN, None));
    assert_eq!((saved.default_threads(), call(&saved, "resources", json!({}))["default_threads"].clone()), (3, json!(3)));
    let over = ctx(headless(&dir, CHAIN, Some("over")));
    assert_eq!(over.default_threads(), 4);
    // a wrapped tool's spec is given the default, as before; the result lists the setting by key
    let r = call(&over, "resources", json!({}));
    assert_eq!(r["settings"]["applied"], json!({"threads.default": 4}));
    // 3 session: a number, every core, and back to the profile
    call(&over, "settings_set", json!({"values": {"threads.default": 2}}));
    assert_eq!(over.default_threads(), 2);
    let r = run(&over, &ECHO, json!({"label": "x"}));
    assert_eq!((&r["got"], &r["settings"]["applied"], &r["settings"]["session"]), (&json!({"label": "x", "threads": 2}), &json!({"threads": 2}), &json!(["threads"])), "an op with a thread argument is filled by name");
    assert_eq!(run(&over, &ECHO_WORKERS, json!({}))["got"], json!({"workers": 2}));
    call(&over, "settings_set", json!({"values": {"threads.default": "all"}}));
    assert_eq!((over.default_threads(), run(&over, &ECHO, json!({}))["got"].clone()), (8, json!({"threads": 8})));
    call(&over, "settings_set", json!({"values": {"threads.default": "auto"}}));
    assert_eq!(over.default_threads(), 8, "auto: the cores divided among the running jobs");
    let r = run(&over, &ECHO, json!({}));
    assert_eq!((&r["got"], r["settings"]["applied"].get("threads")), (&json!({}), None), "auto leaves the op's own default");
    call(&over, "settings_set", json!({"values": {"threads.default": null}}));
    assert_eq!(over.default_threads(), 4);
    // 1 the call
    let r = run(&over, &ECHO, json!({"threads": 6}));
    assert_eq!(r["got"], json!({"threads": 6}));
    assert!(r.get("settings").is_none(), "nothing of the settings held for this call: {r}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Row 8: the models root. `--root`, `LAIN_MODELS_ROOT`, the profile, the saved settings,
/// `library/` beside the binary.
#[test]
fn precedence_of_the_models_root() {
    let home = Home::new("row8");
    let good = root();
    let file = |saved: &str, profile: &str| json!({"schema": settings::SCHEMA, "values": {"paths.models_root": saved}, "profiles": {"p": {"extends": "shared", "values": {"paths.models_root": profile}}, "q": {"extends": "shared", "values": {}}}}).to_string();
    let run = |args: &[&str], env: &[(&str, &str)]| home.cmd().args(args).envs(env.iter().copied()).output().unwrap();
    let root_of = |o: &Output| -> Value { serde_json::from_slice::<Value>(&o.stdout).unwrap_or_else(|e| panic!("{e}: {}", stderr(o))) };
    // 7 saved
    home.write_user(&file(&good, "/nonexistent/from-the-profile"));
    let o = run(&["--json", "--settings", "shared", "models"], &[]);
    assert!(o.status.success(), "{}", stderr(&o));
    assert_eq!((&root_of(&o)["root"], &root_of(&o)["settings"]["applied"]), (&json!(good), &json!({"paths.models_root": good})));
    assert_eq!(root_of(&run(&["--json", "--profile", "q", "models"], &[]))["root"], good, "through a profile that extends shared");
    // 6 the profile outranks it
    let o = run(&["--settings", "shared", "--profile", "p", "models"], &[]);
    assert!(o.status.code() == Some(2) && stderr(&o).contains("/nonexistent/from-the-profile"), "{}", stderr(&o));
    home.write_user(&file("/nonexistent/saved", &good));
    assert_eq!(root_of(&run(&["--json", "--profile", "p", "models"], &[]))["root"], good);
    let o = run(&["--settings", "shared", "models"], &[]);
    assert!(o.status.code() == Some(2) && stderr(&o).contains("/nonexistent/saved"), "{}", stderr(&o));
    // 5 the environment outranks both, and then the result does not list the setting
    let o = run(&["--json", "--settings", "shared", "models"], &[("LAIN_MODELS_ROOT", &good)]);
    assert!(o.status.success(), "{}", stderr(&o));
    assert!(root_of(&o)["root"] == good.as_str() && root_of(&o).get("settings").is_none());
    let o = run(&["--profile", "p", "models"], &[("LAIN_MODELS_ROOT", "/nonexistent/env")]);
    assert!(o.status.code() == Some(2) && stderr(&o).contains("/nonexistent/env"), "{}", stderr(&o));
    // 1 --root outranks the environment
    let o = run(&["--json", "--root", &good, "--settings", "shared", "models"], &[("LAIN_MODELS_ROOT", "/nonexistent/env")]);
    assert!(root_of(&o)["root"] == good.as_str() && root_of(&o).get("settings").is_none());
    // settings_get: the root in force and where it comes from
    let row = |o: &Output| root_of(o)["settings"].as_array().unwrap().iter().find(|r| r["key"] == key::MODELS_ROOT).unwrap().clone();
    let from = |r: Value| (r["value"].clone(), r["source"].clone());
    assert_eq!(from(row(&run(&["--json", "--root", &good, "--profile", "p", "settings_get"], &[("LAIN_MODELS_ROOT", "/nonexistent/env")]))), (json!(good), json!("command_line")));
    assert_eq!(from(row(&run(&["--json", "--profile", "p", "settings_get"], &[("LAIN_MODELS_ROOT", &good)]))), (json!(good), json!("environment")));
    let r = row(&run(&["--json", "--profile", "p", "settings_get"], &[]));
    assert_eq!((from(r.clone()), r["saved"].clone()), ((json!(good), json!("profile")), json!("/nonexistent/saved")));
    // 8 without any of them, and without settings: `library/` as ever (the saved root is not read)
    let o = run(&["--json", "models"], &[]);
    match o.status.code() {
        Some(0) => assert!(root_of(&o)["root"].as_str().unwrap().ends_with("library") && root_of(&o).get("settings").is_none()),
        _ => assert!(stderr(&o).contains("models root library does not exist"), "{}", stderr(&o)),
    }
}

/// Row 9: the reports, flag-ledger and browse directories are the TUI's. A headless run
/// never reads them, from the file or from a profile: a path there is always explicit.
#[test]
fn the_tui_directories_never_become_a_default_location() {
    let home = Home::new("row9");
    let (reports, flags) = (home.dir.join("reports"), home.dir.join("flags"));
    let dirs = json!({"paths.reports": reports.to_str().unwrap(), "paths.flags": flags.to_str().unwrap(), "paths.browse": "last", "eval.files": ["/nonexistent/prompts.json"]});
    home.write_user(&json!({"schema": settings::SCHEMA, "values": dirs, "profiles": {"p": {"extends": "shared", "values": dirs}}}).to_string());
    let mut c = Client::start(&home, &["--profile", "p"]);
    let e = c.tool("eval", json!({"models": ["tiny-dense"]})).unwrap_err();
    assert!(e.contains("out_dir is required"), "{e}");
    assert!(c.tool("flags_list", json!({})).unwrap_err().contains("ledger"));
    assert!(c.tool("flags_export", json!({"ledger": flags.to_str().unwrap()})).is_err());
    let get = c.tool("settings_get", json!({})).unwrap();
    for k in [key::REPORTS, key::FLAGS, key::BROWSE, key::EVAL_FILES] {
        let r = get["settings"].as_array().unwrap().iter().find(|r| r["key"] == k).unwrap();
        assert_eq!((&r["read"], &r["source"], &r["value"], r.get("saved")), (&json!(false), &json!("builtin"), &settings::def(k).unwrap().default_value(), None), "{k}");
    }
    // the generation result of such a run has nothing applied: no shared value is set
    assert!(c.tool("generate", json!({"model": "tiny-dense", "prompt": "x", "max_tokens": 2, "mem_guard": "off"})).unwrap().get("settings").is_none());
    drop(c);
    assert!(!reports.exists() && !flags.exists());
    // the TUI does read them: its profile, then its saved value, then the default place
    let app = Settings::load(&home.user_file(), Some("p")).unwrap();
    assert_eq!(app.lookup(key::REPORTS), (json!(reports.to_str().unwrap()), Source::Profile("p".into())));
    assert_eq!(app.path(key::REPORTS), Some(reports.clone()));
    assert_eq!((app.path(key::BROWSE), app.text(key::BROWSE)), (None, Some("last".into())));
    let app = Settings::load(&home.user_file(), None).unwrap();
    assert_eq!(app.lookup(key::FLAGS), (json!(flags.to_str().unwrap()), Source::Saved));
    assert_eq!(Settings::builtin().path(key::REPORTS), None, "the default place is under the models root: the caller's to join");
}

/// Rows 6, 10, 11, 12 and the rule under every row: for each setting and each reader, the
/// links in order. Session, environment (where the setting has a variable), profile,
/// saved, built in; a headless run skips what its scope does not let it read.
#[test]
fn every_setting_follows_the_chain_for_its_scope() {
    let dir = temp("chain");
    // every setting saved, and again in a profile that extends shared
    let mut values = Map::new();
    for d in DEFS.iter().filter(|d| d.key != key::PROFILE) {
        values.insert(d.key.to_string(), non_default(d));
    }
    let text = json!({"schema": settings::SCHEMA, "values": values, "profiles": {"p": {"extends": "shared", "values": values}, "b": {"extends": "builtin", "values": {}}}}).to_string();
    let path = dir.join("settings.json");
    std::fs::write(&path, &text).unwrap();
    // every variable of the table set to something readable
    let env = |name: &str| -> Option<String> {
        Some(
            match name {
                "TACHIBANA_MEM_GUARD" => "off",
                "TACHIBANA_MEM_HEADROOM_MB" => "8",
                "TACHIBANA_MEM_SAFETY" => "1.05",
                "TACHIBANA_MEM_LIMIT_MB" => "512",
                "TACHIBANA_MOUSE" => "0",
                "NO_COLOR" => "1",
                "LAIN_MODELS_ROOT" => "/nonexistent/env",
                _ => return None,
            }
            .to_string(),
        )
    };
    let with_env: Vec<&str> = vec![key::MEM_POLICY, key::MEM_HEADROOM_MB, key::MEM_SAFETY, key::ARENA_LIMIT_MB, key::MOUSE, key::DEPTH, key::MODELS_ROOT];
    for d in DEFS.iter().filter(|d| !d.env.is_empty()) {
        assert!(with_env.contains(&d.key), "{} names {:?}: the test must set it", d.key, d.env);
    }
    for d in DEFS.iter().filter(|d| d.key != key::PROFILE) {
        let v = non_default(d);
        let profile = Source::Profile("p".into());
        // built in, for both readers, and with nothing but the built-ins also under the environment's variables of the app
        for st in [Settings::builtin(), Settings::builtin_headless()] {
            assert_eq!(st.lookup(d.key), (d.default_value(), Source::BuiltIn), "{}: built in", d.key);
        }
        // the TUI reads every scope
        let mut app = Settings::load(&path, Some("p")).unwrap();
        assert_eq!(app.lookup(d.key), (v.clone(), profile.clone()), "{}: the profile", d.key);
        app.use_profile(None).unwrap();
        assert_eq!(app.lookup(d.key), (v.clone(), Source::Saved), "{}: saved", d.key);
        app.use_profile(Some("b")).unwrap();
        let want = if d.scope == settings::Scope::App { (v.clone(), Source::Saved) } else { (d.default_value(), Source::BuiltIn) };
        assert_eq!(app.lookup(d.key), want, "{}: under a profile that extends the built-ins", d.key);
        app.use_profile(Some("p")).unwrap();
        app.capture_env(&env);
        if with_env.contains(&d.key) {
            assert_eq!(app.source(d.key), Source::Environment, "{}: the environment outranks the profile", d.key);
            assert_eq!(app.row(d.key).unwrap().saved, Some(v.clone()), "{}: the saved value is still shown", d.key);
        } else {
            assert_eq!(app.source(d.key), profile, "{}", d.key);
        }
        app.set_session(d.key, d.default_value()).unwrap();
        assert_eq!(app.lookup(d.key), (d.default_value(), Source::Session), "{}: the session outranks the environment", d.key);
        assert_eq!(app.to_file_json()["values"][d.key], v, "{}: neither is saved", d.key);

        // a headless run reads what its scope lets it
        let shared = Settings::load_headless(&path, None, true).unwrap();
        let in_profile = Settings::load_headless(&path, Some("p"), true).unwrap();
        match d.scope {
            settings::Scope::App => {
                for st in [&shared, &in_profile] {
                    assert_eq!(st.lookup(d.key), (d.default_value(), Source::BuiltIn), "{}: never headless", d.key);
                    assert!(st.explicit(d.key).is_none() && !st.row(d.key).unwrap().read);
                }
                let mut st = in_profile.clone();
                st.capture_env(&env);
                assert_eq!(st.source(d.key), Source::BuiltIn, "{}: nor its variable", d.key);
            }
            settings::Scope::Shared => {
                assert_eq!(shared.lookup(d.key), (v.clone(), Source::Saved), "{}", d.key);
                assert_eq!(in_profile.lookup(d.key), (v.clone(), profile.clone()), "{}", d.key);
            }
            settings::Scope::Profile => {
                assert_eq!(shared.lookup(d.key), (d.default_value(), Source::BuiltIn), "{}: the TUI's own saved value is not passed on", d.key);
                assert_eq!(in_profile.lookup(d.key), (v.clone(), profile.clone()), "{}", d.key);
            }
        }
    }
    // the profile the app uses: the command line, then what the file stores, then none
    let with_tui = text.replace("\"schema\"", "\"tui\": {\"profile\": \"b\"}, \"schema\"");
    std::fs::write(&path, &with_tui).unwrap();
    assert_eq!(Settings::load(&path, Some("p")).unwrap().lookup(key::PROFILE), (json!("p"), Source::CommandLine));
    assert_eq!(Settings::load(&path, None).unwrap().lookup(key::PROFILE), (json!("b"), Source::Saved));
    assert_eq!(Settings::load_headless(&path, None, true).unwrap().profile_name(), None, "a headless run does not follow the app's profile");
    assert_eq!(Settings::builtin().lookup(key::PROFILE), (Value::Null, Source::BuiltIn));
    let _ = std::fs::remove_dir_all(&dir);
}
