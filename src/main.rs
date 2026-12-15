//! `tachibana`: the interactive TUI by default; every operation of `tachibana::ops` as
//! a subcommand; `mcp` serves the same operations to agent harnesses over stdio.
//!
//! No operation logic lives here: this file parses arguments into an op's JSON argument
//! object, runs the op, and renders its result object (or prints it with `--json`).
//! Exit codes: 0 success, 1 runtime failure, 2 usage error.

mod tui;

use anyhow::Result;
use tachibana::ops::{self, bad, guard, Ctx, JobCtl, Note, OpDef, OpKind};
use tachibana::registry;
use tachibana::settings::{self, Settings, Source};
use tachibana::variant::{parse_quant, quant_name, Accept};
use serde_json::{json, Map, Value};
use std::io::Write;
use std::sync::{Arc, Mutex};

const HEAD: &str = "\
tachibana — test, compare and evaluate N64 language models

USAGE
  tachibana [--root DIR]                    interactive TUI
  tachibana [--connect URL --token TOK]     TUI, CLI, or MCP as a remote network client
  tachibana <command> [flags] [--json]      run one operation headless
  tachibana call <op> '<json arguments>'    run an operation with JSON arguments
  tachibana mcp [--root DIR]                MCP server on stdio for agent harnesses
  tachibana web [--port N] [--open]         local browser app on 127.0.0.1 only;
                                            prints the single-use URL that opens a session
  tachibana serve [flags]                   production async network daemon (auth, RBAC,
                                            TLS, Streamable HTTP /mcp, cluster mesh)
  tachibana auth <subcommand>               manage users and scoped Bearer API keys

  --root DIR        models root (else $LAIN_MODELS_ROOT, else ./library)
  --json            print the operation's result object and nothing else on stdout
  --connect URL     connect TUI, CLI, or stdio MCP to a remote `tachibana serve` daemon
                    (else $TACHIBANA_URL)
  --token TOKEN     Bearer API key (`tch_...`) for --connect (else $TACHIBANA_TOKEN)
  --node NAME       target cluster node name or 'auto' when using --connect
  --insecure        accept self-signed TLS certificates when using --connect
  --provider ID=URL attach an external OpenAI-compatible / llama-server provider
                    (repeatable; e.g. llama=http://127.0.0.1:8080; else $TACHIBANA_PROVIDERS)
  --provider-key K  optional Bearer API key for --provider registrations
  --provider-logprobs request top-k logprobs from --provider servers when per_token is set
  --provider-timeout S HTTP timeout in seconds for --provider servers (default 300)

SERVE (after serve: production network daemon)
  --bind ADDR           socket address to bind (default 127.0.0.1:7164; e.g. 0.0.0.0:7164)
  --tls-cert FILE       PEM certificate chain for native Rustls HTTPS
  --tls-key FILE        PEM private key for native Rustls HTTPS
  --trust-proxy         honor X-Forwarded-For / X-Forwarded-Proto from a reverse proxy
  --allow-origin URL    add an allowed browser Origin for CORS (repeatable)
  --auth-file FILE      persistent auth store path (default <config>/tachibana/auth.json)
  --audit-file FILE     append-only JSONL audit log path (default <config>/tachibana/audit.jsonl)
  --cluster-file FILE   persistent peer registry path (default <config>/tachibana/cluster.json)
  --schedules-file FILE persistent schedules path (default <config>/tachibana/schedules.json)
  --data-dir DIR        writable workspace root for non-admin sandbox (repeatable)
  --node-name NAME      human-readable cluster node name (default hostname)
  --node-tag TAG        tag for this node in cluster discovery (repeatable)
  --peer NAME=URL       register a cluster peer at startup (repeatable; use --peer-token)
  --peer-token TOKEN    default Bearer token for --peer registrations
  --admin-user NAME     bootstrap admin username if auth store is empty (default admin)
  --admin-password PW   bootstrap admin password (else $TACHIBANA_ADMIN_PASSWORD or random)
  --assets DIR          serve a built page from DIR instead of the embedded copy
  --selftest            also serve the page's self-test (/?selftest=1)

AUTH (after auth: offline / bootstrap credential management)
  auth init [--auth-file FILE] [--admin-user NAME] [--admin-password PW]
  auth user add --username NAME --password PW [--role viewer|researcher|operator|admin]
  auth user delete --username NAME
  auth user list
  auth key create --label NAME [--role ...] [--max-calls N] [--max-wall-ms MS]
  auth key revoke --id ID
  auth key list

WEB (after web; the settings flags are the TUI's)
  --port N                 the port on 127.0.0.1 (default 7164; 0 picks a free one)
  --open                   hand the address to the system's browser
  --assets DIR             serve a built page from DIR instead of the one in the binary
  --selftest               also serve the page's self-test (/?selftest=1)
  --client-grace SECONDS   how long a window that went quiet keeps its runs (default 60)

SETTINGS (before the command; for mcp and web also after it)
  --settings shared|FILE   read the user's settings file (shared) or FILE
  --profile NAME           use that profile of the file (the user's file unless --settings FILE)
  --no-settings            built-in defaults only: nothing is read, nothing is saved
  --settings-write         a headless run may write the settings file the TUI reads

SHORT FORMS (human output)
  list                                           models found under <root>/models
  gen   --model ID [--prompt TEXT] [--chat] [--system TEXT] [--temp T] [--top-p P]
        [--max N] [--seed S] [--qat] [--k K]     one completion on stdout
  chat  --model ID [--script FILE] [--auto N] [--ctx N] [--kv reset|prefix|stream]
        [--card verbose|compact|off] [--no-episodes] [--history N|fit|all] [--reply N]
        [--stop eos|eos+end|eos+end+roles] [--system TEXT] [--prefill TEXT] [--temp T]
        [--top-p P] [--seed S] [--fp32] [--k K]  multi-turn chat with the agent memory;
                                                 script lines start with '>' (user) or
                                                 '<' (scripted assistant reply)
  bench [--model ID]... [--tokens N] [--repeats N] [--warmup N] [--prompt-tokens N]...
        [--seed S] [--out DIR]                   generation speed: median and spread
  eval  [--model ID]... [--file F]... [--out DIR] [--no-builtin]
                                                 CE / PPL / sparsity / expert load;
                                                 writes <out>/<job_id>/ (default <root>/reports)
  verify [--model ID]...                         golden_check.json comparison; exit 1 on a miss
  score --model ID (--text TEXT | --file F)      exact CE / PPL of a text
  chat_flag --session-file F --scope reply|window|conversation --label good|bad
        [--turn N] [--tags a,b] [--note TEXT] [--rating 1..5] [--corrected-reply TEXT]
        [--model ID] [--ledger DIR]              flag a saved chat (default ledger <root>/flags)
  flags_list / flags_get --id ID / flags_export [--out DIR] [--ledger DIR]
                                                 read a ledger; export it for training
                                                 (default <ledger>/export)

OPERATIONS (flags are the argument names: --max-tokens 64, --per-token, --models A --models B;
            --fp32 / --qat / --k N set the variant; objects and arrays may be given as JSON)
";

fn help() -> String {
    let mut s = HEAD.to_string();
    for op in ops::OPS {
        let kind = if op.kind == OpKind::Job { " (job)" } else { "" };
        let first = op.summary.split(". ").next().unwrap_or(op.summary).trim_end_matches('.');
        s.push_str(&format!("  {:<20} {}{}\n", op.name, first, kind));
    }
    s.push_str("\nMemory guard: every load, session and job is checked against free memory; nothing else limits how many run at once.\n  --mem-guard enforce|warn|off  after a command: that call (a job: everything it starts); before it: the whole run\n  TACHIBANA_MEM_GUARD=warn|off  always; `resources` shows the policy in force, `resources_policy` sets it until exit\n  call --batch FILE             one {\"op\", \"arguments\", \"mem_guard\"?} per line, run in order in one process (- = stdin)\n");
    s.push_str("\nSettings: the TUI and the web UI read and write <config>/tachibana/settings.json ($XDG_CONFIG_HOME, else ~/.config). A headless run\n(a command, call, mcp) reads no settings file unless its own command line says so; no environment variable does.\n  --settings shared|FILE, --profile NAME   arguments left out are filled from the saved shared values or the profile;\n                                           the result then carries a `settings` block (file, SHA-256, what was applied)\n  settings_get                             what this run reads, and every setting with its value and where it comes from\n");
    s.push_str("\nExit codes: 0 success, 1 runtime failure, 2 usage error, 3 refused by the memory guard.\n");
    s
}

struct Args {
    rest: Vec<String>,
}

impl Args {
    /// Removes `--name VALUE` (every occurrence) and returns the values.
    fn values(&mut self, name: &str) -> Result<Vec<String>> {
        let mut out = Vec::new();
        while let Some(i) = self.rest.iter().position(|a| a == name) {
            if i + 1 >= self.rest.len() {
                return Err(bad(format!("{name} needs a value")));
            }
            out.push(self.rest.remove(i + 1));
            self.rest.remove(i);
        }
        Ok(out)
    }
    fn value(&mut self, name: &str) -> Result<Option<String>> {
        Ok(self.values(name)?.pop())
    }
    fn parsed<T: std::str::FromStr>(&mut self, name: &str) -> Result<Option<T>> {
        match self.value(name)? {
            Some(v) => v.parse().map(Some).map_err(|_| bad(format!("{name}: cannot parse {v:?}"))),
            None => Ok(None),
        }
    }
    fn flag(&mut self, name: &str) -> bool {
        match self.rest.iter().position(|a| a == name) {
            Some(i) => {
                self.rest.remove(i);
                true
            }
            None => false,
        }
    }
    fn done(&self) -> Result<()> {
        match self.rest.first() {
            Some(a) => Err(bad(format!("unexpected argument {a:?} (see --help)"))),
            None => Ok(()),
        }
    }
}

// ---- flags -> an op's argument object -------------------------------------------------------

fn scalar(ty: &str, raw: &str, flag: &str) -> Result<Value> {
    match ty {
        "integer" => raw.parse::<i64>().map(|v| json!(v)).map_err(|_| bad(format!("{flag}: {raw:?} is not an integer"))),
        "number" => raw.parse::<f64>().map(|v| json!(v)).map_err(|_| bad(format!("{flag}: {raw:?} is not a number"))),
        "boolean" => raw.parse::<bool>().map(|v| json!(v)).map_err(|_| bad(format!("{flag}: {raw:?} is not true or false"))),
        _ => Ok(json!(raw)),
    }
}

/// Maps `--flag value` pairs onto the argument object an op's schema describes.
fn flags_to_args(op: &OpDef, a: &mut Args) -> Result<Value> {
    let schema = ops::op_schema(op);
    let empty = Map::new();
    let props = schema.get("properties").and_then(|p| p.as_object()).unwrap_or(&empty);
    let mut out = Map::new();
    let mut variant = Map::new();
    let rest = std::mem::take(&mut a.rest);
    let mut it = rest.into_iter().peekable();
    while let Some(flag) = it.next() {
        let Some(name) = flag.strip_prefix("--") else {
            return Err(bad(format!("{}: unexpected argument {flag:?} (flags start with --; see --help)", op.name)));
        };
        let mut key = name.replace('-', "_");
        if props.contains_key("variant") {
            match key.as_str() {
                // `--fp32`, `--qat`, `--n64`: a spelling of `quant` as a flag of its own
                "fp32" | "qat" | "n64" => {
                    let quant = parse_quant(&key, Accept::AnyCase).map_err(bad)?;
                    variant.insert("quant".into(), json!(quant_name(quant)));
                    continue;
                }
                "quant" => {
                    let v = it.next().ok_or_else(|| bad("--quant needs a value"))?;
                    variant.insert("quant".into(), json!(v));
                    continue;
                }
                "k" | "top_k" => {
                    let v = it.next().ok_or_else(|| bad(format!("{flag} needs a value")))?;
                    variant.insert("top_k".into(), scalar("integer", &v, &flag)?);
                    continue;
                }
                _ => {}
            }
        }
        // today's short flags
        if key == "out" && props.contains_key("out_dir") {
            key = "out_dir".into();
        }
        if key == "model" && !props.contains_key("model") && props.contains_key("models") {
            key = "models".into();
        }
        if key == "file" && !props.contains_key("file") && props.contains_key("files") {
            key = "files".into();
        }
        let Some(prop) = props.get(&key) else {
            let hint = if SETTINGS_FLAGS.contains(&flag.as_str()) { format!("; {flag} goes before the command") } else { String::new() };
            return Err(bad(format!("{}: unknown flag {flag} (arguments: {}){hint}", op.name, props.keys().map(|k| format!("--{}", k.replace('_', "-"))).collect::<Vec<_>>().join(" "))));
        };
        let ty = prop.get("type");
        let ty_is = |t: &str| ty.map(|x| x == t || x.as_array().map(|a| a.iter().any(|y| y == t)).unwrap_or(false)).unwrap_or(false);
        if ty_is("boolean") {
            let v = match it.peek().map(|s| s.as_str()) {
                Some("true") | Some("false") => it.next().unwrap() == "true",
                _ => true,
            };
            out.insert(key, json!(v));
            continue;
        }
        let raw = it.next().ok_or_else(|| bad(format!("{flag} needs a value")))?;
        if ty_is("array") {
            // items that are one of several shapes (a tagged enum) are given as JSON
            let items = prop.get("items");
            let item_ty = items.and_then(|i| i.get("type")).and_then(|t| t.as_str()).unwrap_or(if items.map(|i| i.get("anyOf").is_some()).unwrap_or(false) { "object" } else { "string" });
            let entry = out.entry(key).or_insert_with(|| json!([]));
            if raw.trim_start().starts_with('[') {
                *entry = serde_json::from_str(&raw).map_err(|e| bad(format!("{flag}: not a JSON array: {e}")))?;
            } else if item_ty == "object" {
                let v: Value = serde_json::from_str(&raw).map_err(|e| bad(format!("{flag}: not JSON: {e}")))?;
                entry.as_array_mut().unwrap().push(v);
            } else {
                entry.as_array_mut().unwrap().push(scalar(item_ty, &raw, &flag)?);
            }
        } else if ty_is("object") && !ty_is("string") {
            out.insert(key, serde_json::from_str(&raw).map_err(|e| bad(format!("{flag}: not a JSON object: {e}")))?);
        } else if ty_is("object") || (ty.is_none() && prop.get("anyOf").is_some()) {
            // a path or an object (`suite_compare --a`), or one of several shapes: JSON when
            // it is JSON, the text otherwise
            let v = match raw.trim_start().starts_with(['{', '[']).then(|| serde_json::from_str::<Value>(&raw)) {
                Some(Ok(v)) => v,
                Some(Err(e)) => return Err(bad(format!("{flag}: not JSON: {e}"))),
                None => json!(raw),
            };
            out.insert(key, v);
        } else if ty_is("integer") && raw.parse::<i64>().is_ok() {
            out.insert(key, scalar("integer", &raw, &flag)?);
        } else if ty_is("number") && !ty_is("string") {
            out.insert(key, scalar("number", &raw, &flag)?);
        } else if ty_is("integer") && !ty_is("string") {
            out.insert(key, scalar("integer", &raw, &flag)?);
        } else {
            out.insert(key, json!(raw));
        }
    }
    if !variant.is_empty() {
        // flags refine a --variant given as JSON
        let mut v = out.remove("variant").and_then(|v| v.as_object().cloned()).unwrap_or_default();
        v.extend(variant);
        out.insert("variant".into(), Value::Object(v));
    }
    Ok(Value::Object(out))
}

// ---- today's short forms -------------------------------------------------------------------

const AUTO_MESSAGES: [&str; 8] = [
    "hey, are you still awake?",
    "my name is Kirt and i like the hum of old monitors",
    "tell me about packet routing",
    "what do you think protocol 7 really is?",
    "remember that my cat is named Mika",
    "do you remember what i told you about my cat?",
    "i trust you. what happens when everyone is connected?",
    "it is late. what are you doing right now?",
];

/// `gen` keeps its flags and defaults (FP32 unless `--qat`, seed 42). Only what was typed
/// is set here; `short_defaults` adds the rest after the settings had their turn.
fn gen_args(a: &mut Args) -> Result<Value> {
    let model = a.value("--model")?.ok_or_else(|| bad("gen needs --model ID"))?;
    let chat = a.flag("--chat");
    let mut o = Map::new();
    o.insert("model".into(), json!(model));
    o.insert("chat".into(), json!(chat));
    if let Some(s) = a.value("--system")? {
        o.insert("system".into(), json!(s));
    }
    let prompt = a.value("--prompt")?.unwrap_or_else(|| if chat { "are you still awake? it's 3am.".into() } else { "Residual connections carry information across layers; they".into() });
    o.insert("prompt".into(), json!(prompt));
    if let Some(t) = a.parsed::<f32>("--temp")? {
        o.insert("temperature".into(), json!(t));
    }
    if let Some(p) = a.parsed::<f32>("--top-p")? {
        o.insert("top_p".into(), json!(p));
    }
    if let Some(n) = a.parsed::<usize>("--max")? {
        o.insert("max_tokens".into(), json!(n));
    }
    if let Some(seed) = a.parsed::<u64>("--seed")? {
        o.insert("seed".into(), json!(seed));
    }
    let mut variant = Map::new();
    if a.flag("--qat") {
        variant.insert("quant".into(), json!("n64"));
    }
    if let Some(k) = a.parsed::<usize>("--k")? {
        variant.insert("top_k".into(), json!(k));
    }
    if !variant.is_empty() {
        o.insert("variant".into(), Value::Object(variant));
    }
    o.insert("per_token".into(), json!(true));
    a.done()?;
    Ok(Value::Object(o))
}

/// The defaults of the short forms, for what neither a typed flag nor the settings gave:
/// `gen` samples at 0.7 / 0.9 for 128 tokens with seed 42 on FP32, `chat` at 0.7 / 0.9 on
/// N64-QAT, `bench` with seed 42. Without settings this is all of them, as it always was.
fn short_defaults(cmd: &str, op: &OpDef, arguments: &mut Value) {
    let Some(o) = arguments.as_object_mut() else { return };
    let mut default = |name: &str, v: Value| {
        if o.get(name).map(|x| x.is_null()).unwrap_or(true) {
            o.insert(name.to_string(), v);
        }
    };
    let quant = match cmd {
        "gen" => {
            default("temperature", json!(0.7f32));
            default("top_p", json!(0.9f32));
            default("max_tokens", json!(128));
            default("seed", json!(42));
            Some("fp32")
        }
        "chat" => {
            default("temperature", json!(0.7f32));
            default("top_p", json!(0.9f32));
            Some("n64")
        }
        _ => {
            if op.name == "bench" && cmd != "call" {
                default("seed", json!(42));
            }
            None
        }
    };
    if let Some(quant) = quant {
        default("variant", json!({}));
        if let Some(v) = o.get_mut("variant").and_then(|v| v.as_object_mut()) {
            v.entry("quant").or_insert(json!(quant));
        }
    }
}

/// `chat` keeps its flags: a script file, or `--auto N` canned messages (default 4).
fn chat_args(a: &mut Args) -> Result<Value> {
    let model = a.value("--model")?.ok_or_else(|| bad("chat needs --model ID"))?;
    let script = a.value("--script")?;
    let auto: Option<usize> = a.parsed("--auto")?;
    let mut config = Map::new();
    if let Some(c) = a.parsed::<usize>("--ctx")? {
        config.insert("ctx_cap".into(), json!(c));
    }
    for (flag, key) in [("--kv", "kv_mode"), ("--card", "card"), ("--stop", "stop"), ("--system", "system"), ("--prefill", "prefill")] {
        if let Some(v) = a.value(flag)? {
            config.insert(key.into(), json!(v));
        }
    }
    if a.flag("--no-episodes") {
        config.insert("episodes".into(), json!(false));
    }
    if let Some(h) = a.value("--history")? {
        config.insert("history".into(), h.parse::<u64>().map(|n| json!(n)).unwrap_or_else(|_| json!(h)));
    }
    if let Some(r) = a.parsed::<usize>("--reply")? {
        config.insert("reply_cap".into(), json!(r));
    }
    let mut o = Map::new();
    o.insert("model".into(), json!(model));
    o.insert("config".into(), Value::Object(config));
    if let Some(t) = a.parsed::<f32>("--temp")? {
        o.insert("temperature".into(), json!(t));
    }
    if let Some(p) = a.parsed::<f32>("--top-p")? {
        o.insert("top_p".into(), json!(p));
    }
    if let Some(s) = a.parsed::<u64>("--seed")? {
        o.insert("seed".into(), json!(s));
    }
    let mut variant = Map::new();
    if a.flag("--fp32") {
        variant.insert("quant".into(), json!("fp32"));
    }
    if let Some(k) = a.parsed::<usize>("--k")? {
        variant.insert("top_k".into(), json!(k));
    }
    if !variant.is_empty() {
        o.insert("variant".into(), Value::Object(variant));
    }
    a.done()?;
    match (&script, auto) {
        (Some(path), None) | (Some(path), Some(0)) => {
            o.insert("script_path".into(), json!(path));
        }
        (Some(_), Some(_)) => return Err(bad("chat: give --script or --auto, not both")),
        (None, n) => {
            let steps: Vec<Value> = (0..n.unwrap_or(4)).map(|i| json!({"user": AUTO_MESSAGES[i % AUTO_MESSAGES.len()]})).collect();
            o.insert("steps".into(), Value::Array(steps));
        }
    }
    Ok(Value::Object(o))
}

// ---- human rendering of result objects -----------------------------------------------------

fn f(v: &Value, d: usize) -> String {
    v.as_f64().map(|x| format!("{x:.d$}")).unwrap_or_else(|| "—".into())
}

fn s(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}

fn variant_label(v: &Value) -> &str {
    v.get("variant").and_then(|x| x.get("label")).and_then(|x| x.as_str()).unwrap_or_else(|| v.get("variant").and_then(|x| x.as_str()).unwrap_or(""))
}

/// ` · adapter NAME (FMT, scale S, reference_checked true|false)` when a result was
/// computed under an adapter, else nothing: the two facts that say the numbers are not the
/// base model's, and whether the PyTorch reference checked such a run.
fn adapter_note(r: &Value) -> String {
    match r.get("adapter").filter(|a| a.is_object()) {
        Some(a) => format!(" · adapter {} ({}, scale {}, reference_checked {})", s(&a["name"]), s(&a["weight_fmt"]), a["scale"], a["reference_checked"]),
        None => String::new(),
    }
}

fn print_models(r: &Value) {
    println!("{:<26} {:<7} {:>7} {:>8} {:>8} {:>8}  GEOMETRY / STATUS", "ID", "ARCH", "PARAMS", "RDRAM MB", "N64 tps", "VAL CE");
    for m in r["models"].as_array().into_iter().flatten() {
        let params = m["params"].as_f64().map(|p| format!("{:.1}M", p / 1e6)).unwrap_or_else(|| "—".into());
        let status = match s(&m["support"]["status"]) {
            "ok" => s(&m["geometry"]).to_string(),
            "warn" => format!("{}  [warn: {}]", s(&m["geometry"]), s(&m["support"]["reason"])),
            _ => format!("UNSUPPORTED: {}", s(&m["support"]["reason"])),
        };
        println!("{:<26} {:<7} {:>7} {:>8} {:>8} {:>8}  {}", s(&m["id"]), s(&m["arch"]), params, f(&m["rdram_mb"], 2), f(&m["n64_tps"], 1), f(&m["val_ce"], 4), status);
    }
}

fn print_eval_row(r: &Value) {
    println!("{:<26} {:<12} {:>9} {:>9} {:>9}% {:>9} {:>8} {:>9}", s(&r["model_id"]), s(&r["variant"]), f(&r["ce"], 4), f(&r["ppl"], 2), f(&r["relu2_active_pct"], 2), f(&r["mac_tps"], 0), f(&r["n64_tps"], 1), f(&r["val_ce"], 4));
    if let Some(load) = r["expert_load"].as_array() {
        let total: f64 = load.iter().filter_map(|c| c.as_f64()).sum::<f64>().max(1.0);
        let shares: Vec<String> = load.iter().map(|c| format!("{:.0}", 100.0 * c.as_f64().unwrap_or(0.0) / total)).collect();
        println!("{:<26} {:<12} expert load % [{}]", "", "", shares.join(" "));
    }
}

fn print_bench_row(r: &Value) {
    let g = &r["gen_tps"];
    let p = &r["prime_tps"];
    println!(
        "{:<26} {:<12} {:>6} {:>9} {:>7} {:>9} {:>11} {:>8} {:>8}",
        s(&r["model_id"]),
        variant_label(r),
        r["prompt_tokens"].as_u64().unwrap_or(0),
        f(&g["median"], 0),
        format!("±{}", f(&g["stddev"], 0)),
        format!("{}–{}", f(&g["min"], 0), f(&g["max"], 0)),
        f(&p["median"], 0),
        f(&r["load_ms"], 0),
        f(&r["n64_tps"], 1)
    );
}

fn print_turn(t: &Value) {
    println!("\n#{} you  ▸ {}", t["index"].as_u64().unwrap_or(0), s(&t["user"]));
    if let Some(n) = t["notice"].as_str() {
        println!("   !! {n}");
        return;
    }
    let mood = t["mood"].as_str().map(|m| format!("[{m}] ")).unwrap_or_default();
    println!("   model ▸ {}{}", mood, s(&t["visible"]).trim_end());
    if t["raw"] != t["visible"] {
        println!("   raw  ▸ {}", s(&t["raw"]).trim_end());
    }
    if !s(&t["card"]).is_empty() {
        println!("   card ▸ {}", s(&t["card"]));
    }
    let st = &t["stats"];
    let n = |k: &str| st[k].as_u64().unwrap_or(0);
    let folded = st.get("folded").map(|x| format!(" · folded (kept {}, cut {})", x["kept_tail"], x["cut"])).unwrap_or_default();
    let n64 = t.get("n64_est").map(|e| format!(" · N64 est. TTFT {}s + reply {}s", f(&e["ttft_s"], 1), f(&e["reply_s"], 1))).unwrap_or_default();
    println!(
        "   ctx {}/{} · prompt {} · reused {} · fed {} · gen {} · shifts {}{} · turns in ctx {} (dropped {}) · {} tok/s{} · seed {} · stop {}",
        n("ctx_used"),
        n("ctx_cap"),
        n("prompt_tokens"),
        n("reused"),
        n("fed"),
        n("generated"),
        n("shifts"),
        folded,
        n("turns_in_context"),
        n("turns_dropped"),
        f(&st["gen_tps"], 0),
        n64,
        n("seed"),
        s(&t["stop"])
    );
}

fn print_verify_model(m: &Value) {
    if let Some(e) = m["error"].as_str() {
        println!("{:<26} ERROR: {e}", s(&m["model_id"]));
        return;
    }
    for v in m["variants"].as_array().into_iter().flatten() {
        let ok = |b: &Value| if b == &json!(true) { "ok" } else { "MISS" };
        println!("{:<26} {:<8} top8 MAE {:>9.2e}  max {:>9.2e}  argmax {:<4} top5 {:<4} {}", s(&m["model_id"]), s(&v["variant"]), v["top8_mae"].as_f64().unwrap_or(f64::NAN), v["max_err"].as_f64().unwrap_or(f64::NAN), ok(&v["argmax_ok"]), ok(&v["top5_ok"]), if v["pass"] == json!(true) { "PASS" } else { "FAIL" });
    }
}

/// What the human-output sink prints as an op produces items.
fn human_item(op: &str, v: &Value) {
    match op {
        "generate" => {
            print!("{}", s(&v["piece"]));
            let _ = std::io::stdout().flush();
        }
        "eval" => print_eval_row(v),
        "bench" => print_bench_row(v),
        "chat_script" => print_turn(v),
        "verify" => print_verify_model(v),
        _ => {}
    }
}

/// The multi-model forms (`models` on generate / score, `sides` on compare) have no human
/// table: their result object is printed as it is.
fn is_multi(v: &Value) -> bool {
    v.get("models").map(|m| m.is_array()).unwrap_or(false) && v.get("model").is_none() || v.get("results").is_some() || v.get("sides").map(|s| s.is_array()).unwrap_or(false)
}

fn human_header(op: &str, a: &Value) {
    if matches!(op, "generate" | "score" | "compare") && is_multi(a) {
        return;
    }
    match op {
        "generate" => {
            let text = if a["chat"] == json!(true) {
                tachibana::gen::chat_prompt(a["system"].as_str().unwrap_or(tachibana::gen::DEFAULT_SYSTEM), &[tachibana::gen::Turn { user: s(&a["prompt"]).to_string(), lain: None }])
            } else {
                s(&a["prompt"]).to_string()
            };
            print!("{text}");
            let _ = std::io::stdout().flush();
        }
        "eval" => println!("{:<26} {:<12} {:>9} {:>9} {:>10} {:>9} {:>8} {:>9}", "MODEL", "VARIANT", "CE", "PPL", "ReLU² act", "Mac tok/s", "N64 tps", "val CE"),
        "bench" => {
            println!("generation speed: sampled (temperature 0.8, top-p 0.95), no stop tokens; median of the measured runs");
            println!("{:<26} {:<12} {:>6} {:>9} {:>7} {:>9} {:>11} {:>8} {:>8}", "MODEL", "MODE", "prompt", "gen tok/s", "stddev", "min–max", "prime tok/s", "load ms", "N64 tps");
        }
        _ => {}
    }
}

fn human_footer(op: &str, r: &Value) {
    if matches!(op, "generate" | "score" | "compare") && is_multi(r) {
        println!("{}", serde_json::to_string_pretty(r).unwrap_or_default());
        return;
    }
    match op {
        "models" => print_models(r),
        "generate" => {
            println!();
            if r.get("provider").is_some() {
                let dflash = r
                    .pointer("/timings/draft_n")
                    .and_then(Value::as_u64)
                    .filter(|&n| n > 0)
                    .map(|n| {
                        let acc = r.pointer("/timings/draft_n_accepted").and_then(Value::as_u64).unwrap_or(0);
                        format!(" · draft {acc}/{n} ({:.1}%)", acc as f64 * 100.0 / n as f64)
                    })
                    .unwrap_or_default();
                let reasoning_note = r
                    .get("reasoning")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(|s| format!(" · reasoning {} chars", s.len()))
                    .unwrap_or_default();
                eprintln!(
                    "[{} · {} · {} tokens ({}) · {:.1} tok/s{}{reasoning_note} · seed {}]",
                    s(&r["model_id"]),
                    s(&r["provider"]["format"]),
                    r["generated"],
                    s(&r["stop_reason"]),
                    r["mac_tps"].as_f64().unwrap_or(0.0),
                    dflash,
                    r["seed"]
                );
            } else {
                eprintln!(
                    "[{} · {}{} · {} tokens ({}) · {} tok/s on this Mac{} · mean logprob {} · mean entropy {} nats · seed {}]",
                    s(&r["model_id"]),
                    variant_label(r),
                    adapter_note(r),
                    r["generated"],
                    s(&r["stop_reason"]),
                    f(&r["mac_tps"], 0),
                    r["n64_tps"].as_f64().map(|t| format!(", {t} on N64")).unwrap_or_default(),
                    f(&r["mean_logprob"], 3),
                    f(&r["mean_entropy"], 3),
                    r["seed"]
                );
            }
        }
        "eval" => println!("\nreport: {}\n        {}", s(&r["artifacts"]["md"]), s(&r["artifacts"]["json"])),
        "bench" => {
            println!("seed {} · {} {} · {} cores{}", r["seed"], s(&r["host"]["os"]), s(&r["host"]["arch"]), r["host"]["cores"], if r["contended"] == json!(true) { " · CONTENDED: another operation ran meanwhile" } else { "" });
            if let Some(p) = r["artifacts"]["json"].as_str() {
                println!("result: {p}");
            }
        }
        "verify" => println!("{} (tolerances: top-8 MAE < {:e}, max < {:e}, identical argmax and top-5)", if r["pass"] == json!(true) { "all variants pass" } else { "FAILED" }, r["mae_tolerance"].as_f64().unwrap_or(0.0), r["max_tolerance"].as_f64().unwrap_or(0.0)),
        "score" => println!(
            "{} · {}{} · CE {} nats · PPL {} · {} tokens in {} window(s){} · {} tok/s",
            s(&r["model_id"]),
            variant_label(r),
            adapter_note(r),
            f(&r["ce"], 4),
            f(&r["ppl"], 2),
            r["tokens_scored"],
            r["windows"],
            r["relu2_active_pct"].as_f64().map(|p| format!(" · ReLU² active {p:.2}%")).unwrap_or_default(),
            f(&r["mac_tps"], 0)
        ),
        "chat_script" => {
            let st = &r["state"];
            let b = &st["bond"];
            println!("\n── state ──");
            println!("user {:?} nick {:?} · bond {} (aff {}, trust {}, play {}, wired {}) · mood {} · boot {}", s(&st["user_name"]), s(&st["user_nick"]), s(&b["tier"]), b["affinity"], b["trust"], b["playfulness"], b["wired_sync"], s(&st["mood"]), st["boot"]);
            for m in st["memory"].as_array().into_iter().flatten() {
                println!("  mem {:>2} {:<7} {:<15} {}  (imp {}, val {}{}{})", m["index"], s(&m["kind"]), s(&m["key"]), s(&m["text"]), m["importance"], m["valence"], if m["pinned"] == json!(true) { ", pinned" } else { "" }, if m["model"] == json!(true) { ", model" } else { "" });
            }
            for (i, ep) in st["episodes"].as_array().into_iter().flatten().enumerate().take(6) {
                println!("  ep  {i:>2} {}", s(&ep["summary"]));
            }
            for t in st["tools"].as_array().into_iter().flatten() {
                println!("  tool {} = {}  (sim: chat_memory.c does not execute <tool:> yet)", s(&t["key"]), s(&t["value"]));
            }
            let emitted: Vec<String> = st["specials_emitted"].as_object().map(|o| o.iter().map(|(k, c)| format!("{k}×{c}")).collect()).unwrap_or_default();
            println!("specials emitted by the model: {}", if emitted.is_empty() { "none".to_string() } else { emitted.join(" ") });
            let tot = &r["totals"];
            println!(
                "turns {} · transcript {} tokens · fed {} · reused {} · generated {} · N64 INT8 KV at cap {:.0} KiB{}",
                st["turns"],
                st["transcript_tokens"],
                tot["fed"],
                tot["reused"],
                tot["generated"],
                st["n64_kv_bytes_at_cap"].as_f64().unwrap_or(0.0) / 1024.0,
                st["mood_first_rate"].as_f64().map(|x| format!(" · mood-first {:.0}%", x * 100.0)).unwrap_or_default()
            );
            if let Some(log) = st["log"].as_array().filter(|l| !l.is_empty()) {
                println!("── log (last {}) ──", log.len().min(12));
                for l in log.iter().rev().take(12).rev() {
                    println!("  {}", s(l));
                }
            }
        }
        // no table for this op: the result object itself
        _ => println!("{}", serde_json::to_string_pretty(r).unwrap_or_default()),
    }
}

/// Runs an op inline and prints its result: the object with `--json`, a rendering otherwise.
fn run(ctx: &Arc<Ctx>, op: &'static OpDef, arguments: Value, json_out: bool) -> Result<i32> {
    let name = op.name;
    let last = Mutex::new(String::new());
    // the table header (or the prompt) goes out with the first item, once the op has
    // accepted its arguments
    let header = Arc::new(std::sync::atomic::AtomicBool::new(json_out));
    let (header2, args2) = (header.clone(), arguments.clone());
    let job_id = ops::new_job_id(name);
    let ctl = JobCtl::with_sink(job_id, move |note: &Note| match note {
        Note::Item(v) if !json_out => {
            if !header2.swap(true, std::sync::atomic::Ordering::SeqCst) {
                human_header(name, &args2);
            }
            human_item(name, v)
        }
        Note::Progress { label, .. } if json_out => {
            // progress on stderr, one line per stage
            let mut l = last.lock().unwrap();
            if *l != *label {
                eprintln!("[{name}] {label}");
                *l = label.to_string();
            }
        }
        _ => {}
    });
    let result = match ops::run_op(ctx, name, arguments.clone(), &ctl) {
        Ok(r) => r,
        // refused by the memory guard: the structured refusal, exit code 3
        Err(e) if guard::refusal(&e).is_some() => {
            let a = guard::refusal(&e).unwrap();
            if json_out {
                println!("{}", serde_json::to_string_pretty(&guard::refusal_json(a))?);
            } else {
                eprintln!("refused: {}", a.message);
                for o in &a.overrides {
                    eprintln!("  - {o}");
                }
            }
            return Ok(3);
        }
        Err(e) => return Err(e),
    };
    if let Some(w) = result.get("resource_warning").and_then(|w| w.get("message")).and_then(|m| m.as_str()) {
        if !json_out {
            eprintln!("warning: {w}");
        }
    }
    if json_out {
        println!("{}", serde_json::to_string_pretty(&result)?);
    } else {
        if !header.swap(true, std::sync::atomic::Ordering::SeqCst) {
            human_header(name, &arguments);
        }
        human_footer(name, &result);
    }
    // a verification that ran but found a mismatch is a failure of the command
    Ok(if name == "verify" && result["pass"] != json!(true) { 1 } else { 0 })
}

/// `call --batch FILE`: one `{"op": name, "arguments": {...}, "mem_guard"?: policy}` per line,
/// run in order in one process (so a `resources_policy {scope: "process"}` line holds for the
/// lines after it). Prints one `{"op", "ok", "result" | "error"}` object per line. The exit
/// code is the worst of the lines: 3 refused, 2 usage, 1 failed, 0.
fn batch(ctx: &Arc<Ctx>, file: &str) -> Result<i32> {
    let text = if file == "-" { std::io::read_to_string(std::io::stdin())? } else { std::fs::read_to_string(file).map_err(|e| bad(format!("call --batch: reading {file}: {e}")))? };
    let mut worst = 0;
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (name, r) = (|| -> (String, Result<Value>) {
            let v: Value = match serde_json::from_str(line) {
                Ok(v) => v,
                Err(e) => return (String::new(), Err(bad(format!("line {}: not JSON: {e}", n + 1)))),
            };
            let Some(name) = v.get("op").and_then(|o| o.as_str()).map(str::to_string) else {
                return (String::new(), Err(bad(format!("line {}: \"op\" (string) is required", n + 1))));
            };
            let mut arguments = v.get("arguments").cloned().unwrap_or_else(|| json!({}));
            if !arguments.is_object() {
                return (name, Err(bad(format!("line {}: \"arguments\" must be an object", n + 1))));
            }
            // a mem_guard beside "op" covers that line
            if let Some(g) = v.get("mem_guard") {
                arguments["mem_guard"] = g.clone();
            }
            let ctl = JobCtl::new(ops::new_job_id(&name));
            let r = ops::run_op(ctx, &name, arguments, &ctl);
            (name, r)
        })();
        let (code, out) = match r {
            Ok(result) => (0, json!({"op": name, "ok": true, "result": result})),
            Err(e) if guard::refusal(&e).is_some() => {
                let mut o = guard::refusal_json(guard::refusal(&e).unwrap());
                o["op"] = json!(name);
                o["ok"] = json!(false);
                (3, o)
            }
            Err(e) if ops::is_bad_args(&e) => (2, json!({"op": name, "ok": false, "error": format!("usage error: {e:#}")})),
            Err(e) => (1, json!({"op": name, "ok": false, "error": format!("{e:#}")})),
        };
        worst = worst.max(code);
        println!("{}", serde_json::to_string(&out)?);
    }
    Ok(worst)
}

/// The flags that say which settings a run reads. They are read from the command line and
/// from nowhere else: no environment variable selects a settings file or a profile.
const SETTINGS_FLAGS: [&str; 4] = ["--settings", "--profile", "--no-settings", "--settings-write"];

#[derive(Default)]
struct SettingsFlags {
    /// `--settings shared|FILE`.
    file: Option<String>,
    /// `--profile NAME`.
    profile: Option<String>,
    /// `--no-settings`.
    none: bool,
    /// `--settings-write`.
    write: bool,
}

impl SettingsFlags {
    /// Takes one settings flag off the front of the arguments; false when the front is
    /// something else.
    fn take_front(&mut self, a: &mut Args) -> Result<bool> {
        let Some(flag) = a.rest.first().cloned() else { return Ok(false) };
        match flag.as_str() {
            "--settings" | "--profile" => {
                if a.rest.len() < 2 {
                    return Err(bad(if flag == "--settings" { "--settings needs a value: shared, or a settings file" } else { "--profile needs a profile name" }));
                }
                let v = a.rest.remove(1);
                a.rest.remove(0);
                if flag == "--settings" {
                    self.file = Some(v);
                } else {
                    self.profile = Some(v);
                }
            }
            "--no-settings" => {
                a.rest.remove(0);
                self.none = true;
            }
            "--settings-write" => {
                a.rest.remove(0);
                self.write = true;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Takes the settings flags from anywhere in what is left (after `mcp`, which has no
    /// arguments of its own).
    fn take_all(&mut self, a: &mut Args) -> Result<()> {
        if let Some(v) = a.value("--settings")? {
            self.file = Some(v);
        }
        if let Some(v) = a.value("--profile")? {
            self.profile = Some(v);
        }
        self.none |= a.flag("--no-settings");
        self.write |= a.flag("--settings-write");
        Ok(())
    }

    fn check(&self) -> Result<()> {
        if self.none && (self.file.is_some() || self.profile.is_some()) {
            return Err(bad("--no-settings excludes --settings and --profile"));
        }
        if self.file.as_deref().map(|f| f.trim().is_empty()).unwrap_or(false) {
            return Err(bad("--settings needs a value: shared, or a settings file"));
        }
        Ok(())
    }

    /// The file the flags name: the user's own for `shared` (or no `--settings`), which
    /// may not exist yet; else the given one.
    fn path(&self) -> Result<(std::path::PathBuf, bool)> {
        match self.file.as_deref() {
            None | Some(settings::SHARED) => {
                let path = settings::user_path().ok_or_else(|| bad("there is no configuration directory to look in (XDG_CONFIG_HOME, HOME and APPDATA are unset): give --settings FILE"))?;
                Ok((path, false))
            }
            Some(file) => Ok((registry::expand_home(file), true)),
        }
    }

    /// The settings of a headless run: built-in defaults unless the command line asked for
    /// a file or a profile. A file that cannot be read whole, a value in it that cannot
    /// be read, or a profile it does not have is a usage error; the file is left alone.
    fn headless(&self) -> Result<Settings> {
        self.check()?;
        if self.none || (self.file.is_none() && self.profile.is_none()) {
            return Ok(Settings::builtin_headless());
        }
        let (path, must_exist) = self.path()?;
        let st = Settings::load_headless(&path, self.profile.as_deref(), must_exist)?;
        for p in st.problems() {
            eprintln!("settings: {}", p.message);
        }
        Ok(st)
    }

    /// The settings of the TUI: the user's file (or `--settings FILE`) with every scope
    /// read and saves going back to it; `--no-settings` is the built-in defaults with no
    /// save target. A file that cannot be read does not stop the TUI: it starts on the
    /// built-in defaults with no save target (so the file is left as it is) and shows the
    /// reason on its status line; the same lines go to stderr, where they are still to be
    /// read after the TUI has given the terminal back.
    fn tui(&self) -> Result<Settings> {
        self.check()?;
        if self.write {
            return Err(bad("--settings-write is for a headless run (a command or mcp); the TUI writes its own settings file"));
        }
        if self.none {
            return Ok(Settings::builtin());
        }
        let st = match self.path() {
            Ok((path, _)) => Settings::load_or_refuse(&path, self.profile.as_deref()),
            // nowhere to look and nothing asked for: built-in defaults, nothing saved
            Err(_) if self.file.is_none() && self.profile.is_none() => Settings::builtin(),
            Err(e) => return Err(e),
        };
        for p in st.problems() {
            eprintln!("settings: {}", p.message);
        }
        Ok(st)
    }
}

/// Resolves the models root (`--root`, the environment, the settings, `library/`) and
/// records in the settings what outranks them, so `settings_get` and the Settings tab can
/// say where a value comes from.
fn root_of(root_flag: Option<&str>, st: &mut Settings) -> Result<std::path::PathBuf> {
    st.capture_env(&|name| std::env::var(name).ok());
    if let Some(flag) = root_flag {
        st.outrank(settings::key::MODELS_ROOT, json!(flag), Source::CommandLine);
    }
    let (root, _) = registry::resolve_root_from(root_flag, st.models_root().as_deref()).map_err(|e| bad(format!("{e:#}")))?;
    Ok(root)
}

/// The context of a headless run on its settings. `settings_write` may not write the
/// settings file the TUI reads unless `--settings-write` was given, in every mode.
fn open(root: std::path::PathBuf, st: Settings, flags: &SettingsFlags) -> Result<Arc<Ctx>> {
    let ctx = Ctx::open(root)?;
    ctx.set_settings(st);
    ctx.protect_settings_file(settings::user_path());
    ctx.allow_settings_write(flags.write);
    Ok(ctx)
}

struct ProviderFlags {
    specs: Vec<String>,
    api_key: Option<String>,
    supports_logprobs: bool,
    timeout_secs: Option<u64>,
}

impl ProviderFlags {
    fn take(a: &mut Args) -> Result<Self> {
        let specs = a.values("--provider")?;
        let api_key = a.value("--provider-key")?;
        let supports_logprobs = a.flag("--provider-logprobs");
        let timeout_secs = match a.value("--provider-timeout")? {
            Some(v) => Some(v.parse::<u64>().ok().filter(|&n| n >= 1).ok_or_else(|| bad(format!("--provider-timeout must be >= 1, got {v:?}")))?),
            None => None,
        };
        Ok(Self { specs, api_key, supports_logprobs, timeout_secs })
    }

    fn apply(&self, ctx: &Ctx) -> Result<()> {
        ctx.register_provider_specs(&self.specs, self.api_key.clone(), self.supports_logprobs, self.timeout_secs)
    }
}

/// `tachibana web [--port N] [--open] [--assets DIR] [--selftest] [--client-grace SECONDS]`:
/// the user's own front end in a browser. Its settings are the TUI's (the user's file, or
/// `--settings FILE`, or `--no-settings` for the built-in defaults and no save target), and
/// a settings file that cannot be read does not stop it. Standard output carries the
/// address, one line, and nothing else; a further line on standard input that is not `q`
/// prints a fresh one (for a second browser), `q` stops the server.
fn web(mut a: Args, mut flags: SettingsFlags, root_flag: Option<&str>, session_guard: bool, prov: &ProviderFlags) -> Result<i32> {
    use tachibana::web;
    flags.take_all(&mut a)?;
    let mut options = web::Options::default();
    if let Some(v) = a.value("--port")? {
        options.port = v.parse().map_err(|_| bad(format!("--port must be a port number 0..=65535 (0 picks a free one), got {v:?}")))?;
    }
    if let Some(v) = a.value("--assets")? {
        options.assets = Some(registry::expand_home(&v));
    }
    if let Some(v) = a.value("--client-grace")? {
        let seconds: f64 = v.parse().ok().filter(|s: &f64| s.is_finite() && *s >= 0.0 && *s <= 86_400.0).ok_or_else(|| bad(format!("--client-grace must be seconds 0..=86400, got {v:?}")))?;
        options.client_grace = std::time::Duration::from_secs_f64(seconds);
    }
    options.open = a.flag("--open");
    options.selftest = a.flag("--selftest");
    a.done()?;
    if session_guard {
        return Err(bad("--mem-guard before a command sets the policy of a headless run; the web server follows TACHIBANA_MEM_GUARD, and its page sets a policy per view"));
    }
    if flags.write {
        return Err(bad("--settings-write is for a headless run (a command or mcp); the web server saves to its own settings file"));
    }
    let mut st = flags.tui()?;
    let root = root_of(root_flag, &mut st)?;
    // a form or a settings export never lands on a settings file: this run's own, and the user's
    let protect = st.file().map(std::path::Path::to_path_buf).or_else(settings::user_path);
    let ctx = Ctx::open(root)?;
    prov.apply(&ctx)?;
    ctx.set_settings(st);
    ctx.protect_settings_file(protect);
    let mut announce = |address: &str| {
        println!("tachibana web: {address}");
        let _ = std::io::stdout().flush();
    };
    web::serve(ctx, options, std::io::BufReader::new(std::io::stdin()), &mut announce)?;
    Ok(0)
}

/// `tachibana serve [...]`: production async Tokio/Axum network daemon with Argon2id +
/// scoped API key authentication, RBAC/ACL, path sandboxing, optional native TLS,
/// Streamable HTTP `/mcp`, and multi-node Cluster Mesh federation.
fn serve_cmd(mut a: Args, mut flags: SettingsFlags, root_flag: Option<&str>, session_guard: Option<tachibana::resources::Policy>, prov: &ProviderFlags) -> Result<i32> {
    use tachibana::auth;
    use tachibana::server::{self, ServeOptions};

    flags.take_all(&mut a)?;
    let mut opts = ServeOptions::default();
    if let Some(v) = a.value("--bind")? {
        opts.bind = v.parse().map_err(|_| bad(format!("--bind must be HOST:PORT (e.g. 0.0.0.0:7164), got {v:?}")))?;
    }
    if let Some(v) = a.value("--tls-cert")? {
        opts.tls_cert = Some(registry::expand_home(&v));
    }
    if let Some(v) = a.value("--tls-key")? {
        opts.tls_key = Some(registry::expand_home(&v));
    }
    if opts.tls_cert.is_some() != opts.tls_key.is_some() {
        return Err(bad("pass both --tls-cert and --tls-key together"));
    }
    opts.trust_proxy = a.flag("--trust-proxy");
    opts.selftest = a.flag("--selftest");
    if let Some(v) = a.value("--assets")? {
        opts.assets = Some(registry::expand_home(&v));
    }
    // Repeatable flags go through `values`: `value` consumes every occurrence and keeps
    // only the last, so looping on it silently drops all but one.
    opts.allow_origins.extend(a.values("--allow-origin")?);
    let auth_file = a.value("--auth-file")?.map(|v| registry::expand_home(&v)).or_else(auth::default_auth_path);
    let audit_file = a.value("--audit-file")?.map(|v| registry::expand_home(&v)).or_else(auth::default_audit_path);
    let cluster_file = a.value("--cluster-file")?.map(|v| registry::expand_home(&v)).or_else(auth::default_cluster_path);
    let schedules_file = a.value("--schedules-file")?.map(|v| registry::expand_home(&v)).or_else(tachibana::scheduler::default_schedules_path);
    let mut data_dirs: Vec<_> = a.values("--data-dir")?.iter().map(|d| registry::expand_home(d)).collect();
    let node_name = a.value("--node-name")?;
    let node_tags = tachibana::cluster::merge_tags(a.values("--node-tag")?);
    let backend_opt = a.value("--backend")?;
    if let Some(ref b) = backend_opt {
        if tachibana::gpu::BackendPreference::parse(b).is_none() {
            return Err(bad(format!("--backend must be auto|cpu|simd|metal|cuda|rocm|wgpu, got {b:?}")));
        }
        std::env::set_var("TACHIBANA_BACKEND", b);
    }
    let peers = a.values("--peer")?;
    let peer_token = a.value("--peer-token")?;
    let admin_user = a.value("--admin-user")?.unwrap_or_else(|| "admin".into());
    let admin_password = a.value("--admin-password")?.or_else(|| std::env::var("TACHIBANA_ADMIN_PASSWORD").ok());
    a.done()?;

    // Initialize structured tracing if RUST_LOG is set
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "tachibana=info,tower_http=info".into()))
        .with_writer(std::io::stderr)
        .try_init();

    let mut st = flags.tui()?;
    let root = root_of(root_flag, &mut st)?;
    if data_dirs.is_empty() {
        data_dirs.push(root.join("reports"));
        data_dirs.push(root.join("files"));
        data_dirs.push(root.join("flags"));
    }
    let protect = st.file().map(std::path::Path::to_path_buf).or_else(settings::user_path);
    let ctx = Ctx::open(root)?;
    prov.apply(&ctx)?;
    ctx.set_settings(st);
    ctx.protect_settings_file(protect);
    ctx.session.set_policy(session_guard);

    ctx.auth.configure(auth_file.clone(), audit_file.clone(), data_dirs, true)?;
    let bootstrap = ctx.auth.ensure_bootstrap_admin(&admin_user, admin_password.as_deref())?;

    let scheme = if opts.tls_cert.is_some() { "https" } else { "http" };
    let public_url = format!("{scheme}://{}", opts.bind);
    ctx.cluster.configure(node_name, Some(public_url), node_tags, cluster_file)?;
    ctx.scheduler.configure(schedules_file)?;
    ctx.scheduler.ensure_worker(&ctx);
    for spec in peers {
        let Some((name, url)) = spec.split_once('=') else {
            return Err(bad(format!("--peer must be NAME=URL, got {spec:?}")));
        };
        ctx.cluster.upsert_peer_from_cli(name, url, peer_token.clone())?;
    }

    let (_, resolved_node, _) = ctx.cluster.local_identity();
    server::serve_blocking(ctx, opts, move |addr, tls| {
        let proto = if tls { "https" } else { "http" };
        println!("tachibana serve: {proto}://{addr} (node={resolved_node}, mcp={proto}://{addr}/mcp)");
        if let Some(p) = &auth_file {
            println!("  auth store: {}", p.display());
        }
        if let Some((u, pw)) = &bootstrap {
            println!("  [BOOTSTRAP ADMIN CREATED] username={u} password={pw}");
            println!("  Change or rotate this password after signing in, or mint scoped API keys via `auth_key_create`.");
        }
        let _ = std::io::stdout().flush();
    })?;
    Ok(0)
}

/// `tachibana auth <init|user|key> ...`: manage persistent credentials and API keys offline.
fn auth_cmd(mut a: Args, json_out: bool) -> Result<i32> {
    use tachibana::auth::{self, AuthManager, Budget, Role};
    let auth_file = a.value("--auth-file")?.map(|v| registry::expand_home(&v)).or_else(auth::default_auth_path);
    let mgr = AuthManager::new_in_memory();
    mgr.configure(auth_file.clone(), None, Vec::new(), true)?;

    let sub = if !a.rest.is_empty() { a.rest.remove(0) } else { return Err(bad("auth needs a subcommand: init, user, or key")) };
    match sub.as_str() {
        "init" => {
            let user = a.value("--admin-user")?.unwrap_or_else(|| "admin".into());
            let pw = a.value("--admin-password")?.or_else(|| std::env::var("TACHIBANA_ADMIN_PASSWORD").ok());
            a.done()?;
            match mgr.ensure_bootstrap_admin(&user, pw.as_deref())? {
                Some((u, pass)) => {
                    if json_out {
                        println!("{}", serde_json::to_string_pretty(&json!({"created": true, "username": u, "password": pass, "auth_file": auth_file}))?);
                    } else {
                        println!("Initialized auth store with admin user `{u}` password `{pass}`");
                    }
                }
                None => {
                    if json_out {
                        println!("{}", serde_json::to_string_pretty(&json!({"created": false, "message": "auth store already has active users"}))?);
                    } else {
                        println!("Auth store already has active users.");
                    }
                }
            }
            Ok(0)
        }
        "user" => {
            let act = if !a.rest.is_empty() { a.rest.remove(0) } else { return Err(bad("auth user needs: add, delete, or list")) };
            match act.as_str() {
                "add" => {
                    let username = a.value("--username")?.ok_or_else(|| bad("--username is required"))?;
                    let password = a.value("--password")?;
                    let role_s = a.value("--role")?.unwrap_or_else(|| "researcher".into());
                    let role = Role::parse(&role_s).ok_or_else(|| bad(format!("invalid --role {role_s:?}")))?;
                    a.done()?;
                    let rec = mgr.upsert_user(&username, password.as_deref(), role, true)?;
                    if json_out {
                        println!("{}", serde_json::to_string_pretty(&rec.public_json())?);
                    } else {
                        println!("Saved user `{}` (role={})", rec.username, rec.role);
                    }
                    Ok(0)
                }
                "delete" => {
                    let username = a.value("--username")?.ok_or_else(|| bad("--username is required"))?;
                    a.done()?;
                    let deleted = mgr.delete_user(&username)?;
                    println!("{}", if json_out { json!({"username": username, "deleted": deleted}).to_string() } else if deleted { format!("Deleted user `{username}`") } else { format!("User `{username}` not found") });
                    Ok(0)
                }
                "list" => {
                    a.done()?;
                    let users: Vec<Value> = mgr.list_users().iter().map(|u| u.public_json()).collect();
                    if json_out {
                        println!("{}", serde_json::to_string_pretty(&users)?);
                    } else {
                        for u in mgr.list_users() {
                            println!("  {:<20} {:<12} active={}", u.username, u.role, u.active);
                        }
                    }
                    Ok(0)
                }
                other => Err(bad(format!("unknown auth user action {other:?} (add, delete, list)"))),
            }
        }
        "key" => {
            let act = if !a.rest.is_empty() { a.rest.remove(0) } else { return Err(bad("auth key needs: create, revoke, or list")) };
            match act.as_str() {
                "create" => {
                    let label = a.value("--label")?.ok_or_else(|| bad("--label is required"))?;
                    let role_s = a.value("--role")?.unwrap_or_else(|| "researcher".into());
                    let role = Role::parse(&role_s).ok_or_else(|| bad(format!("invalid --role {role_s:?}")))?;
                    let max_calls = a.value("--max-calls")?.map(|v| v.parse::<u64>().map_err(|_| bad("--max-calls must be integer"))).transpose()?;
                    let max_wall_ms = a.value("--max-wall-ms")?.map(|v| v.parse::<u64>().map_err(|_| bad("--max-wall-ms must be integer"))).transpose()?;
                    let budget = if max_calls.is_some() || max_wall_ms.is_some() { Some(Budget { max_calls, max_wall_ms }) } else { None };
                    a.done()?;
                    let (rec, secret) = mgr.create_key(&label, role, None, Vec::new(), budget, None, Some("cli".into()))?;
                    if json_out {
                        println!("{}", serde_json::to_string_pretty(&json!({"key": rec.public_json(), "token": secret}))?);
                    } else {
                        println!("Created API key `{}` (id={}, role={})", rec.label, rec.id, rec.role);
                        println!("TOKEN (shown once): {secret}");
                    }
                    Ok(0)
                }
                "revoke" => {
                    let id = a.value("--id")?.ok_or_else(|| bad("--id is required"))?;
                    a.done()?;
                    let ok = mgr.revoke_key(&id)?;
                    println!("{}", if json_out { json!({"id": id, "revoked": ok}).to_string() } else if ok { format!("Revoked key `{id}`") } else { format!("Key `{id}` not found") });
                    Ok(0)
                }
                "list" => {
                    a.done()?;
                    let keys: Vec<Value> = mgr.list_keys().iter().map(|k| k.public_json()).collect();
                    if json_out {
                        println!("{}", serde_json::to_string_pretty(&keys)?);
                    } else {
                        for k in mgr.list_keys() {
                            println!("  {:<22} {:<14} {:<11} revoked={} label={}", k.id, k.prefix, k.role, k.revoked, k.label);
                        }
                    }
                    Ok(0)
                }
                other => Err(bad(format!("unknown auth key action {other:?} (create, revoke, list)"))),
            }
        }
        other => Err(bad(format!("unknown auth subcommand {other:?} (init, user, key)"))),
    }
}

fn real_main() -> Result<i32> {
    let mut a = Args { rest: std::env::args().skip(1).collect() };
    if a.rest.iter().any(|x| x == "--help" || x == "-h") {
        print!("{}", help());
        return Ok(0);
    }
    let root_flag = a.value("--root")?;
    let json_out = a.flag("--json");
    let connect_url = a.value("--connect")?.or_else(|| std::env::var("TACHIBANA_URL").ok().filter(|s| !s.trim().is_empty()));
    let connect_token = a.value("--token")?.or_else(|| std::env::var("TACHIBANA_TOKEN").ok().filter(|s| !s.trim().is_empty()));
    let connect_node = a.value("--node")?;
    let connect_insecure = a.flag("--insecure");
    let prov_flags = ProviderFlags::take(&mut a)?;
    // before the command: the settings flags, and `--mem-guard P`, the policy of this
    // whole run (the session scope; after the command it is that op's `mem_guard` argument)
    let mut flags = SettingsFlags::default();
    let mut session_guard = None;
    loop {
        if flags.take_front(&mut a)? {
            continue;
        }
        if a.rest.first().map(|x| x == "--mem-guard").unwrap_or(false) {
            a.rest.remove(0);
            if a.rest.is_empty() {
                return Err(bad("--mem-guard needs a value: enforce, warn or off"));
            }
            let v = a.rest.remove(0);
            session_guard = Some(tachibana::resources::Policy::parse(&v).ok_or_else(|| bad(format!("--mem-guard must be enforce, warn or off, got {v:?}")))?);
            continue;
        }
        break;
    }
    let cmd = if a.rest.first().map(|x| !x.starts_with('-')).unwrap_or(false) { Some(a.rest.remove(0)) } else { None };
    let Some(cmd) = cmd else {
        if session_guard.is_some() {
            return Err(bad("--mem-guard before a command sets the policy of a headless run; the TUI follows TACHIBANA_MEM_GUARD"));
        }
        a.done()?;
        // the last step before the TUI, after every argument has been checked: its settings
        let mut st = flags.tui()?;
        let root = root_of(root_flag.as_deref(), &mut st)?;
        if let Some(url) = connect_url {
            let mut cfg = tachibana::client::RemoteConfig::new(url, connect_token, "tui")?;
            cfg.node = connect_node;
            cfg.insecure_tls = connect_insecure;
            let remote = tachibana::client::RemoteClient::connect(cfg)?;
            tui::run_remote(root, st, remote)?;
        } else {
            tui::run(root, st)?;
        }
        return Ok(0);
    };
    if cmd == "serve" {
        return serve_cmd(a, flags, root_flag.as_deref(), session_guard, &prov_flags);
    }
    if cmd == "auth" {
        return auth_cmd(a, json_out);
    }
    if cmd == "mcp" {
        flags.take_all(&mut a)?;
        a.done()?;
        if let Some(url) = connect_url {
            let mut cfg = tachibana::client::RemoteConfig::new(url, connect_token, "mcp-bridge")?;
            cfg.node = connect_node;
            cfg.insecure_tls = connect_insecure;
            let remote = tachibana::client::RemoteClient::connect(cfg)?;
            tachibana::mcp::serve_remote(remote, std::io::stdin().lock(), std::io::stdout())?;
            return Ok(0);
        }
        let mut st = flags.headless()?;
        let ctx = open(root_of(root_flag.as_deref(), &mut st)?, st, &flags)?;
        prov_flags.apply(&ctx)?;
        ctx.session.set_policy(session_guard);
        tachibana::mcp::serve(ctx, std::io::stdin().lock(), std::io::stdout())?;
        return Ok(0);
    }
    if cmd == "web" {
        return web(a, flags, root_flag.as_deref(), session_guard.is_some(), &prov_flags);
    }
    // Remote CLI execution when --connect / TACHIBANA_URL is set
    if let Some(url) = connect_url {
        let mut cfg = tachibana::client::RemoteConfig::new(url, connect_token, "cli")?;
        cfg.node = connect_node;
        cfg.insecure_tls = connect_insecure;
        let remote = tachibana::client::RemoteClient::connect(cfg)?;
        let (op_name, arguments): (String, Value) = match cmd.as_str() {
            "call" => {
                if a.rest.is_empty() {
                    return Err(bad("call needs an operation name: tachibana --connect URL call <op> '<json>'"));
                }
                let name = a.rest.remove(0);
                let raw = if a.rest.is_empty() { "{}".to_string() } else { a.rest.remove(0) };
                a.done()?;
                let v: Value = serde_json::from_str(&raw).map_err(|e| bad(format!("call {name}: arguments are not JSON: {e}")))?;
                (name, v)
            }
            "list" => {
                a.done()?;
                ("models".into(), json!({}))
            }
            "gen" => ("generate".into(), gen_args(&mut a)?),
            "chat" => ("chat_script".into(), chat_args(&mut a)?),
            other => {
                let op = ops::find_op(other).ok_or_else(|| bad(format!("unknown command {other:?} (see --help)")))?;
                (op.name.to_string(), flags_to_args(op, &mut a)?)
            }
        };
        let res = remote.call(None, &op_name, arguments)?;
        println!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(0);
    }
    let mut st = flags.headless()?;
    let root = root_of(root_flag.as_deref(), &mut st)?;
    let (op_name, arguments): (String, Option<Value>) = match cmd.as_str() {
        "call" => {
            if a.rest.is_empty() {
                return Err(bad("call needs an operation name: tachibana call <op> '<json arguments>'"));
            }
            if a.rest[0] == "--batch" {
                a.rest.remove(0);
                if a.rest.is_empty() {
                    return Err(bad("call --batch needs a file of JSON lines (- for stdin)"));
                }
                let file = a.rest.remove(0);
                a.done()?;
                let ctx = open(root, st, &flags)?;
                prov_flags.apply(&ctx)?;
                ctx.set_origin("cli");
                ctx.session.set_policy(session_guard);
                return batch(&ctx, &file);
            }
            let name = a.rest.remove(0);
            let raw = if a.rest.is_empty() { "{}".to_string() } else { a.rest.remove(0) };
            a.done()?;
            let v: Value = serde_json::from_str(&raw).map_err(|e| bad(format!("call {name}: arguments are not JSON: {e}")))?;
            if !v.is_object() {
                return Err(bad(format!("call {name}: arguments must be a JSON object")));
            }
            (name, Some(v))
        }
        "list" => {
            a.done()?;
            ("models".into(), Some(json!({})))
        }
        "gen" => ("generate".into(), Some(gen_args(&mut a)?)),
        "chat" => ("chat_script".into(), Some(chat_args(&mut a)?)),
        other => (other.to_string(), None),
    };
    let op = ops::find_op(&op_name).ok_or_else(|| bad(format!("unknown command {op_name:?} (see --help)")))?;
    let mut arguments = match arguments {
        Some(v) => v,
        None => {
            // today's `bench --tokens N` and `eval --no-builtin`
            if op.name == "bench" {
                for x in a.rest.iter_mut() {
                    if x == "--tokens" {
                        *x = "--new-tokens".into();
                    }
                }
            }
            let no_builtin = op.name == "eval" && a.flag("--no-builtin");
            let mut v = flags_to_args(op, &mut a)?;
            if no_builtin {
                v["builtin"] = json!(false);
            }
            v
        }
    };
    let ctx = open(root, st, &flags)?;
    prov_flags.apply(&ctx)?;
    ctx.set_origin("cli");
    ctx.session.set_policy(session_guard);
    // a typed flag, then the settings (when this run reads any), then the CLI's own
    // defaults where an op has none: the short forms' sampling, reports under the root, a
    // fixed bench seed, the flag ledger under the root (`call` passes its JSON through
    // untouched, and is filled when it runs)
    if cmd != "call" {
        ctx.prefill(op, &mut arguments);
        short_defaults(&cmd, op, &mut arguments);
    }
    if op.name == "eval" && cmd != "call" && arguments.get("out_dir").is_none() {
        arguments["out_dir"] = json!(ctx.root.join("reports").display().to_string());
    }
    let takes_ledger = ops::op_schema(op).get("properties").map(|p| p.get("ledger").is_some()).unwrap_or(false);
    if takes_ledger && cmd != "call" {
        if arguments.get("ledger").is_none() {
            arguments["ledger"] = json!(tachibana::flag::default_dir(&ctx.root).display().to_string());
        }
        if op.name == "flags_export" && arguments.get("out_dir").is_none() {
            let ledger = registry::expand_home(arguments["ledger"].as_str().unwrap_or_default());
            arguments["out_dir"] = json!(ledger.join("export").display().to_string());
        }
    }
    run(&ctx, op, arguments, json_out)
}

fn main() {
    let code = match real_main() {
        Ok(code) => code,
        Err(e) => {
            if ops::is_bad_args(&e) {
                eprintln!("usage error: {e:#}");
                2
            } else {
                eprintln!("error: {e:#}");
                1
            }
        }
    };
    let _ = std::io::stdout().flush();
    std::process::exit(code);
}
