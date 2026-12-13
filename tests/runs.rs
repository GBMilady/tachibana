//! Runs: a generation as a session on the bus (`run_plan`, `run_start`, `run_retune`,
//! `run_stop`, `run_state`, `run_flag`, `run_close`, `prompts`).
//!
//! Each behaviour is one test body, run through every door (`run_tests!` below: in process
//! and over MCP, and over the web once that door exists). What a body compares a run with
//! is `tui_worker` and its neighbours: the calls the terminal UI's own worker makes for its
//! playground and its arena, written out here from the library's parts, so that a run
//! through `run_*` is held against what the terminal UI produces for the same model,
//! prompt, seed and settings. `the_tui_worker_is_what_was_written_out_here` keeps that
//! copy honest for as long as the terminal UI has a worker of its own.
//!
//! Hermetic and independent of the machine: the fixture root; the memory guard pinned (a
//! fixed probe in process, `TACHIBANA_MEM_GUARD=off` for the spawned binary); a fixed seed
//! wherever text or counts are compared; files only under each door's temporary directory;
//! the tests of pacing that assert exact times run on a manual clock.

mod common;

use common::doors::{self, as_read, scrub, Door, InProcess, Mcp, Outcome};
use serde_json::{json, Value};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tachibana::bus::{self, Caller, Event, ManualClock};
use tachibana::gen::{self, GenEvent, GenParams, Side, StopReason};
use tachibana::model::QuantMode;
use tachibana::ops::{self, Ctx, JobCtl};
use tachibana::resources::{self, FixedProbe, Governor, GovernorConfig};
use tachibana::runs::{RETUNE_SEED_MUL, RETUNE_TAG};
use tachibana::sample::{SampleParams, TokenStat};
use tachibana::settings::{self, Settings};
use tachibana::tok::Utf8Stream;

const GIB: u64 = 1 << 30;
const PROMPT: &str = "The Wired is";

// ---- contexts that do not depend on the machine ------------------------------------------------

/// A machine with room for everything, whatever the real one has free.
fn roomy() -> (Arc<FixedProbe>, Governor) {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 32 * GIB, 8));
    let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() };
    (probe.clone(), Governor::new(probe, cfg, None))
}

/// The context of the user's own front end (built-in settings, every scope readable, the
/// fixture root named on the command line), on `governor` and, when given, a manual clock.
fn ctx_on(governor: Governor, clock: Option<Arc<ManualClock>>) -> Arc<Ctx> {
    let ctx = match clock {
        Some(clock) => Ctx::open_with_clock(doors::root(), governor, clock),
        None => Ctx::open_with(doors::root(), governor),
    }
    .expect("the fixture root opens");
    let mut s = Settings::builtin();
    s.capture_env(&|_| None);
    s.outrank(settings::key::MODELS_ROOT, json!(doors::root().to_str().unwrap()), settings::Source::CommandLine);
    ctx.set_settings(s);
    ctx
}

fn in_process(tag: &str) -> InProcess {
    InProcess::on(ctx_on(roomy().1, None), Caller::tui(doors::IN_PROCESS_CLIENT), doors::door_dir("in-process", tag))
}

/// The spawned binary with the memory guard switched off, the documented way: no load of a
/// test waits for or is refused by what the machine has free.
fn mcp(tag: &str) -> Mcp {
    Mcp::start(tag, &[], &[(resources::ENV_GUARD, "off")])
}

/// A door on a manual clock: nothing paced is published until the test moves the clock.
fn on_manual_clock(tag: &str) -> (Arc<ManualClock>, InProcess) {
    let clock = ManualClock::new();
    let ctx = ctx_on(roomy().1, Some(clock.clone()));
    (clock, InProcess::on(ctx, Caller::tui(doors::IN_PROCESS_CLIENT), doors::door_dir("in-process", tag)))
}

/// Each behaviour once per door, on contexts whose memory guard cannot refuse.
macro_rules! run_tests {
    ($($name:ident => $body:path),* $(,)?) => {
        $(
            mod $name {
                #[allow(unused_imports)]
                use super::*;
                #[test]
                fn in_process() {
                    let mut door = super::in_process(stringify!($name));
                    $body(&mut door);
                }
                #[test]
                fn mcp() {
                    let mut door = super::mcp(stringify!($name));
                    $body(&mut door);
                }
                $crate::web_door_test!($name, $body);
            }
        )*
    };
}

// ---- what the terminal UI's worker does --------------------------------------------------------

/// A piece of a pane's output (`tui::Tok`).
#[derive(Debug, Clone)]
struct PaneTok {
    text: String,
    stat: TokenStat,
    special: bool,
    marker: bool,
}

/// What `App::on_gen` keeps of a pane (`tui::Pane`).
#[derive(Default)]
struct Pane {
    toks: Vec<PaneTok>,
    utf8: Utf8Stream,
    prev: Option<u32>,
    prime: Option<(usize, f64, usize)>,
    done: Option<StopReason>,
    mac_tps: f64,
}

impl Pane {
    fn gen_ids(&self) -> Vec<u32> {
        self.toks.iter().filter(|t| !t.marker).map(|t| t.stat.id).collect()
    }
    fn gen_count(&self) -> usize {
        self.toks.iter().filter(|t| !t.marker).count()
    }
    /// `Pane::truncate_to_shown`.
    fn truncate_to(&mut self, shown: usize, prompt: &[u32]) {
        self.toks.truncate(shown);
        self.utf8 = Utf8Stream::default();
        self.prev = self.toks.iter().rev().find(|t| !t.marker).map(|t| t.stat.id).or(prompt.last().copied());
    }
}

/// One thing the worker told the app, in the order it did.
#[derive(Debug, Clone)]
enum Told {
    Primed { side: usize, prompt_tokens: usize, dropped: usize },
    Token { side: usize, tok: PaneTok },
    Done { side: usize, reason: StopReason },
}

/// The context the reference side of every comparison runs on.
fn reference() -> &'static Arc<Ctx> {
    static CTX: OnceLock<Arc<Ctx>> = OnceLock::new();
    CTX.get_or_init(|| ctx_on(roomy().1, None))
}

/// `App::eff_k`: the top-k a model runs with under the app's override; none for a dense model.
fn eff_k(model: &str, k_override: Option<usize>) -> Option<usize> {
    let e = reference().resolve(model).unwrap();
    let c = e.cfg.as_ref()?;
    if !c.is_moe() {
        return None;
    }
    Some(k_override.filter(|&k| k <= c.n_experts).unwrap_or(c.n_experts_active))
}

/// `App::params`.
fn tui_params(temperature: f32, top_p: f32, max_tokens: usize, seed: u64) -> GenParams {
    GenParams { sample: SampleParams { temperature, top_p }, max_tokens, seed, stop: GenParams::default_stop() }
}

/// The worker thread of `App::spawn_gen` and the app's `on_gen` behind it: one `gen::Side`
/// per pane, `gen::run` on the prompt, and each event folded into its pane.
fn tui_worker(specs: &[(&str, QuantMode, Option<usize>)], prompt: &[u32], params: &GenParams, panes: &mut [Pane]) -> Vec<Told> {
    let ctx = reference();
    let sides: Vec<Side> = specs.iter().map(|(id, quant, k)| Side { model: ctx.model(id).unwrap().1, quant: *quant, top_k: *k }).collect();
    let cancel = AtomicBool::new(false);
    let mut told = Vec::new();
    gen::run(&sides, prompt, params, &cancel, |ev| match ev {
        GenEvent::Primed { side, prompt_tokens, dropped, seconds } => {
            panes[side].prime = Some((prompt_tokens, seconds, dropped));
            told.push(Told::Primed { side, prompt_tokens, dropped });
        }
        GenEvent::Token { side, index, stat, gen_seconds } => {
            let pane = &mut panes[side];
            let special = ctx.tok.is_special(stat.id) && ctx.tok.is_control(stat.id);
            let text = pane.utf8.push(ctx.tok.decode_token(pane.prev, stat.id));
            pane.prev = Some(stat.id);
            let tok = PaneTok { text, stat, special, marker: false };
            pane.toks.push(tok.clone());
            if gen_seconds > 0.0 {
                pane.mac_tps = (index + 1) as f64 / gen_seconds;
            }
            told.push(Told::Token { side, tok });
        }
        GenEvent::Done { side, reason, .. } => {
            panes[side].done = Some(reason);
            told.push(Told::Done { side, reason });
        }
    });
    told
}

/// `App::start_playground` / `arena::launch_arena`: the prompt as the app tokenizes it and
/// one pane per side, each starting from the prompt's last token.
fn tui_start(text: &str, sides: usize) -> (Vec<u32>, Vec<Pane>) {
    let ids = reference().tok.encode(text, true, false);
    let panes = (0..sides).map(|_| Pane { prev: ids.last().copied(), ..Default::default() }).collect();
    (ids, panes)
}

/// `App::live_retune` for a pane that shows `shown` tokens: what was not shown is dropped,
/// the marker is appended, and the worker goes on from the prompt plus the shown tokens for
/// the tokens that are left, from the derived seed. Returns what the new worker told.
fn tui_retune(pane: &mut Pane, shown: usize, marker: &str, spec: (&str, QuantMode, Option<usize>), prompt: &[u32], mut params: GenParams, max_tokens: usize, seed: u64) -> Vec<Told> {
    pane.truncate_to(shown, prompt);
    let generated = pane.gen_count();
    let remaining = max_tokens.saturating_sub(generated);
    let mut ctx = prompt.to_vec();
    ctx.extend(pane.gen_ids());
    pane.toks.push(PaneTok { text: format!("[{marker}]"), stat: TokenStat::default(), special: true, marker: true });
    if remaining == 0 {
        pane.done = Some(StopReason::MaxTokens);
        return Vec::new();
    }
    pane.done = None;
    params.max_tokens = remaining;
    params.seed = seed.wrapping_add(generated as u64).wrapping_mul(0x9E3779B97F4A7C15);
    tui_worker(&[spec], &ctx, &params, std::slice::from_mut(pane))
}

/// `App::prefix_of`.
fn tui_prefix(ids: &[u32]) -> Vec<(String, bool)> {
    let tok = &reference().tok;
    let mut out: Vec<(String, bool)> = Vec::new();
    let mut utf8 = Utf8Stream::default();
    let mut prev = None;
    for &id in ids {
        if id == tok.bos && prev.is_none() {
            prev = Some(id);
            continue;
        }
        let special = tok.is_special(id) && tok.is_control(id);
        let text = utf8.push(tok.decode_token(prev, id));
        prev = Some(id);
        match out.last_mut() {
            Some((s, sp)) if *sp == special => s.push_str(&text),
            _ => out.push((text, special)),
        }
    }
    out
}

/// The parts of the terminal UI's worker that `tui_worker` and its neighbours write out,
/// each as it stands in `src/tui`. While the terminal UI has a worker of its own, a change
/// to any of them fails here, so the copy above (and the library's, in `src/runs.rs`)
/// cannot drift from it unseen. When the terminal UI has become a client of `run_*`, its
/// worker is gone and so is the need for the comparison.
#[test]
fn the_tui_worker_is_what_was_written_out_here() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tui");
    let mut source = String::new();
    for f in std::fs::read_dir(&dir).expect("src/tui").flatten() {
        if f.path().extension().map(|e| e == "rs").unwrap_or(false) {
            source.push_str(&std::fs::read_to_string(f.path()).unwrap());
        }
    }
    if !source.contains("fn spawn_gen(") {
        println!("the terminal UI has no worker of its own any more: it runs through run_*, and there is nothing left to hold the transcription against");
        return;
    }
    let flat = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let source = flat(&source);
    let parts: [(&str, &str); 22] = [
        ("spawn_gen: one gen::Side per pane", "Ok(model) => sides.push(Side { model, quant: *quant, top_k: *k }),"),
        ("spawn_gen: one session reservation per pane at the model's own context", "match ctx.hold_sessions_with(&side.model, 0, 1, &label, &ov) {"),
        ("spawn_gen: the reservation's label", "JobKind::Arena => format!(\"arena pane {} on {}\", arena::slot_label(i), e.id), _ => format!(\"playground on {}\", e.id),"),
        ("spawn_gen: gen::run", "gen::run(&sides, &prompt, &params, &cancel, |ev| {"),
        ("params", "GenParams { sample: SampleParams { temperature: self.temperature, top_p: self.top_p }, max_tokens, seed, stop: GenParams::default_stop() }"),
        ("eff_k", "Some(self.k_override.filter(|&k| k <= c.n_experts).unwrap_or(c.n_experts_active))"),
        ("start_playground: the prompt", "let ids = self.tok.encode(&text, true, false);"),
        ("launch_arena: the prompt", "let ids = self.tok.encode(&self.input.text, true, false);"),
        ("on_gen: a control special", "let special = tok.is_special(stat.id) && tok.is_control(stat.id);"),
        ("on_gen: the piece", "let text = pane.utf8.push(tok.decode_token(pane.prev, stat.id));"),
        ("on_gen: tok/s", "pane.mac_tps = (index + 1) as f64 / gen_seconds;"),
        ("truncate_to_shown", "self.prev = self.toks.iter().rev().find(|t| !t.marker).map(|t| t.stat.id).or(self.prompt.last().copied());"),
        ("live_retune: what is left", "let remaining = max_tokens.saturating_sub(generated);"),
        ("live_retune: the marker", "pane.toks.push(Tok { text: format!(\"[{marker}]\"), stat: TokenStat::default(), special: true, marker: true });"),
        ("live_retune: the derived seed", "let params = self.params(remaining, self.seed.wrapping_add(generated as u64).wrapping_mul(0x9E3779B97F4A7C15));"),
        ("tick: pacing", "(true, Some(tps)) if tps > 0.0 => p.revealed = (p.revealed + dt * tps).min(n),"),
        ("arena_plan: twins of a MoE", "let ks: Vec<usize> = [2usize, 4, 1, 3, 6, 8].into_iter().filter(|k| *k <= n_experts).collect();"),
        ("arena_plan: twins of any other model", "quant = if nth % 2 == 0 { QuantMode::FP32 } else { QuantMode::N64 };"),
        ("mem_preflight: the estimate", "let bytes = size.saturating_mul(2);"),
        ("arena_summary: perplexity and the first difference", "ppl: (-lp).exp(), mean_entropy: h, mac_tps: self.panes[i].mac_tps, n64_tps: self.panes[i].n64_tps, first_div: (0..common).find(|&x| t[x].stat.id != toks[0][x].stat.id),"),
        ("pane_generation: the prompt of a record", "prompt_ids: &pane.prompt,"),
        ("flag_pane: the tag of a retuned run", "verdict.tags.push(\"live_retune\".into());"),
    ];
    for (what, part) in parts {
        assert!(source.contains(&flat(part)), "the terminal UI's worker changed ({what}): bring `tui_worker` and its neighbours in tests/runs.rs and the library's copy in src/runs.rs in line with it. Not found: {part}");
    }
    assert_eq!((RETUNE_SEED_MUL, RETUNE_TAG), (0x9E3779B97F4A7C15, "live_retune"));
}

// ---- helpers of the bodies ---------------------------------------------------------------------

fn ok(d: &mut dyn Door, op: &str, args: Value) -> Value {
    let what = format!("{} {op} {args}", d.name());
    d.call(op, args).ok(&what)
}

fn ended(e: &Event) -> bool {
    e.kind == "state" && e.data["state"] != "running"
}

/// The events of a run that this door has not handed out yet, up to the first that `until` holds for.
fn stream(d: &mut dyn Door, run_id: &str, until: &dyn Fn(&Event) -> bool) -> Vec<Event> {
    d.events(&[&bus::run_topic(run_id)], until)
}

/// Events as comparable values: kind and data, without what measures time. How many
/// tokens waited behind the pace when one was shown (`pending`) is a matter of when the
/// worker ran, as a time is: every token carries it, and it is not compared here
/// (`a_token_says_how_many_still_wait` holds it to the count).
fn plain(d: &dyn Door, events: &[Event]) -> Vec<Value> {
    events
        .iter()
        .map(|e| {
            let mut v = scrub(&json!({"kind": e.kind, "data": e.data}), d.dir(), &d.client());
            if e.kind == "token" {
                assert!(v["data"]["pending"].is_u64(), "{}: a token carries pending: {}", d.name(), e.data);
                v["data"].as_object_mut().unwrap().remove("pending");
            }
            v
        })
        .collect()
}

/// The events of a door against the events worked out here, both through the same scrub;
/// the first that differs is named.
fn same_events(d: &dyn Door, events: &[Event], expected: &[Value]) {
    let (got, want) = (plain(d, events), expected.iter().map(|e| scrub(e, d.dir(), &d.client())).collect::<Vec<_>>());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g, w, "{}: event {i} of {} (expected {})", d.name(), got.len(), want.len());
    }
    assert_eq!(got.len(), want.len(), "{}: the kinds published: {:?}", d.name(), events.iter().map(|e| e.kind).collect::<Vec<_>>());
}

fn token_value(side: usize, index: usize, t: &PaneTok) -> Value {
    as_read(&json!({"side": side, "index": index, "id": t.stat.id, "piece": t.text, "special": t.special, "logprob": t.stat.logprob, "entropy": t.stat.entropy, "rank": t.stat.rank}))
}

fn prefix_value(prefix: &[(String, bool)]) -> Value {
    Value::Array(prefix.iter().map(|(text, special)| json!({"text": text, "special": special})).collect())
}

/// What the worker told, as the events a run publishes for it. `counts` holds how many
/// tokens each side had shown before (after a retune: what was kept).
fn told_events(told: &[Told], prefix: &[(String, bool)], counts: &mut [usize]) -> Vec<Value> {
    told.iter()
        .map(|t| match t {
            Told::Primed { side, prompt_tokens, dropped } => json!({"kind": "primed", "data": {"side": side, "prompt_tokens": prompt_tokens, "dropped": dropped, "prefix": prefix_value(prefix)}}),
            Told::Token { side, tok } => {
                counts[*side] += 1;
                json!({"kind": "token", "data": token_value(*side, counts[*side] - 1, tok)})
            }
            Told::Done { side, reason } => json!({"kind": "done", "data": {"side": side, "reason": reason.label(), "generated": counts[*side]}}),
        })
        .collect()
}

fn state_event(state: &str) -> Value {
    json!({"kind": "state", "data": {"state": state}})
}

/// The tokens of one side of a `run_state` as `(id, piece, logprob, entropy, rank)` rows, markers left out.
fn side_tokens(state: &Value, side: usize) -> Vec<Value> {
    state["sides"][side]["tokens"].as_array().expect("tokens").iter().filter(|t| t.get("marker").is_none()).cloned().collect()
}

fn ids_of(tokens: &[Value]) -> Vec<u64> {
    tokens.iter().map(|t| t["id"].as_u64().unwrap()).collect()
}

fn pane_tokens(pane: &Pane) -> Vec<Value> {
    pane.toks.iter().map(|t| if t.marker { json!({"marker": t.text}) } else { as_read(&json!({"id": t.stat.id, "piece": t.text, "special": t.special, "logprob": t.stat.logprob, "entropy": t.stat.entropy, "rank": t.stat.rank})) }).collect()
}

fn start(d: &mut dyn Door, args: Value) -> (String, Value) {
    let r = ok(d, "run_start", args);
    (r["run_id"].as_str().expect("run_id").to_string(), r)
}

/// Waits, for a minute at most, until `holds` does: for what another thread is about to do.
fn settles(what: &str, holds: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !holds() {
        assert!(t0.elapsed() < Duration::from_secs(60), "{what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Waits until the run has ended and returns its state with every token.
fn finished(d: &mut dyn Door, run_id: &str) -> Value {
    let t0 = Instant::now();
    loop {
        let s = ok(d, "run_state", json!({"run_id": run_id, "wait_ms": 20000}));
        if s["state"] != "running" {
            return s;
        }
        assert!(t0.elapsed() < doors::PATIENCE, "{}: run {run_id} did not end: {s}", d.name());
    }
}

// ---- a run streams -----------------------------------------------------------------------------

/// `run_start` with a fixed seed publishes `state`, `primed`, every `token` and `done` on
/// `run:<run_id>`: exactly what the terminal UI's worker tells its panes for the same
/// model, prompt, seed and settings (ids, pieces, specials, log-probability, entropy, rank,
/// the primed prompt, the stop reason), which is also what `generate` and `compare` sample.
fn a_run_streams_the_same_tokens(d: &mut dyn Door) {
    // one side, as the playground runs it
    let (id, started) = start(d, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 12, "seed": 5}));
    let events = stream(d, &id, &ended);
    let (prompt, mut panes) = tui_start(PROMPT, 1);
    let spec = [("tiny-dense", QuantMode::N64, eff_k("tiny-dense", None))];
    let told = tui_worker(&spec, &prompt, &tui_params(0.7, 0.9, 12, 5), &mut panes);
    let mut expected = vec![state_event("running")];
    expected.extend(told_events(&told, &tui_prefix(&prompt), &mut [0]));
    expected.push(state_event("finished"));
    same_events(d, &events, &expected);
    assert!(panes[0].gen_count() > 0 && events.iter().all(|e| e.topic == bus::run_topic(&id)));
    assert!(events.iter().filter(|e| e.kind == "token").all(|e| e.data["pending"] == 0), "{}: an unpaced run shows a token as it is sampled, nothing waits", d.name());
    assert_eq!((started["state"].as_str(), started["seed"].as_u64(), started["prompt"].as_str(), started["prompt_tokens"].as_u64()), (Some("running"), Some(5), Some(PROMPT), Some(prompt.len() as u64)));
    assert_eq!(started["sides"], json!([{"side": 0, "model_id": "tiny-dense", "variant": {"quant": "n64", "top_k": null, "label": "N64-QAT"}, "n64_tps": 30.0}]));
    assert_eq!(started["schema"], "lain-eval/run_start/v1");
    // the state is the truth the events are deltas of
    let state = finished(d, &id);
    assert_eq!(state["sides"][0]["tokens"], Value::Array(pane_tokens(&panes[0])), "{}", d.name());
    assert_eq!(state["sides"][0]["text"], panes[0].toks.iter().map(|t| t.text.as_str()).collect::<String>());
    assert_eq!((state["state"].as_str(), state["retuned"].as_bool(), state["sides"][0]["generated"].as_u64(), state["sides"][0]["pending"].as_u64()), (Some("finished"), Some(false), Some(panes[0].gen_count() as u64), Some(0)));
    assert_eq!(state["sides"][0]["stop_reason"], panes[0].done.unwrap().label());
    assert_eq!(state["sides"][0]["prefix"], prefix_value(&tui_prefix(&prompt)));
    let primed = panes[0].prime.unwrap();
    assert_eq!((state["sides"][0]["prime"]["prompt_tokens"].as_u64(), state["sides"][0]["prime"]["dropped"].as_u64()), (Some(primed.0 as u64), Some(primed.2 as u64)));
    assert_eq!(state["params"], as_read(&json!({"temperature": 0.7f32, "top_p": 0.9f32, "max_tokens": 12, "stop": "eos+end", "chat": false, "pace": false})));
    // `generate` with those arguments samples the same tokens
    let g = ok(d, "generate", json!({"model": "tiny-dense", "prompt": PROMPT, "max_tokens": 12, "seed": 5, "per_token": true}));
    let run_tokens = side_tokens(&state, 0);
    assert_eq!(ids_of(g["tokens"].as_array().unwrap()), ids_of(&run_tokens), "{}", d.name());
    for (a, b) in g["tokens"].as_array().unwrap().iter().zip(&run_tokens) {
        assert_eq!((&a["piece"], &a["logprob"], &a["entropy"], &a["rank"]), (&b["piece"], &b["logprob"], &b["entropy"], &b["rank"]));
    }
    assert_eq!(g["stop_reason"], state["sides"][0]["stop_reason"]);

    // three sides in lockstep, as the arena runs them: a MoE at its own top-k and at
    // another, and a dense model in FP32, one token per side per round
    let sides = json!([{"model": "tiny-moe"}, {"model": "tiny-moe", "variant": {"quant": "fp32", "top_k": 1}}, {"model": "tiny-dense", "variant": {"quant": "fp32"}}]);
    let (id, started) = start(d, json!({"sides": sides, "prompt": PROMPT, "temperature": 0.8, "top_p": 0.95, "max_tokens": 9, "seed": 11}));
    let events = stream(d, &id, &ended);
    let (prompt, mut panes) = tui_start(PROMPT, 3);
    let specs = [("tiny-moe", QuantMode::N64, eff_k("tiny-moe", None)), ("tiny-moe", QuantMode::FP32, eff_k("tiny-moe", Some(1))), ("tiny-dense", QuantMode::FP32, eff_k("tiny-dense", None))];
    assert_eq!((specs[0].2, specs[1].2, specs[2].2), (Some(2), Some(1), None), "a MoE always runs with an explicit top-k");
    let told = tui_worker(&specs, &prompt, &tui_params(0.8, 0.95, 9, 11), &mut panes);
    let mut expected = vec![state_event("running")];
    expected.extend(told_events(&told, &tui_prefix(&prompt), &mut [0, 0, 0]));
    expected.push(state_event("finished"));
    same_events(d, &events, &expected);
    assert_eq!(started["sides"].as_array().unwrap().iter().map(|s| s["variant"]["label"].as_str().unwrap()).collect::<Vec<_>>(), ["N64-QAT k=2", "FP32 k=1", "FP32"]);
    let state = finished(d, &id);
    for (i, pane) in panes.iter().enumerate() {
        assert_eq!(state["sides"][i]["tokens"], Value::Array(pane_tokens(pane)), "{} side {i}", d.name());
    }
    // `compare` with those sides samples the same tokens on every side
    let c = ok(d, "compare", json!({"sides": sides, "prompt": PROMPT, "temperature": 0.8, "top_p": 0.95, "max_tokens": 9, "seed": 11}));
    for i in 0..3 {
        assert_eq!(ids_of(c["sides"][i]["tokens"].as_array().unwrap()), ids_of(&side_tokens(&state, i)), "{} side {i}", d.name());
    }

    // a seed left out is drawn and returned; chat wraps the prompt; stop "none" runs to the end
    let (id, started) = start(d, json!({"sides": [{"model": "tiny-dense"}], "prompt": "are you awake?", "chat": true, "system": "You are Lain.", "stop": "none", "max_tokens": 5}));
    assert!(started["seed"].as_u64().unwrap() < 1_000_000_000);
    assert_eq!(started["prompt"], "<|sys|>You are Lain.<|end|>\n<|user|>are you awake?<|end|>\n<|lain|>");
    let state = finished(d, &id);
    assert_eq!((state["sides"][0]["generated"].as_u64(), state["sides"][0]["stop_reason"].as_str(), state["params"]["stop"].as_str()), (Some(5), Some("max tokens"), Some("none")));
    assert!(state["sides"][0]["prefix"].as_array().unwrap().iter().any(|p| p["special"] == true), "the specials of the prompt are told apart: {}", state["sides"][0]["prefix"]);

    // wrong arguments are usage errors, and start nothing
    for bad in [
        json!({"sides": [], "prompt": PROMPT}),
        json!({"sides": [{"model": "no-such-model"}], "prompt": PROMPT}),
        json!({"sides": [{"model": "tiny-moe", "variant": {"top_k": 9}}], "prompt": PROMPT}),
        json!({"sides": [{"model": "tiny-dense", "variant": {"quant": "int4"}}], "prompt": PROMPT}),
        json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "stop": "never"}),
        json!({"sides": [{"model": "tiny-dense", "adapter_scale": 1.0}], "prompt": PROMPT}),
        json!({"sides": [{"model": "tiny-dense"}]}),
        json!({"prompt": PROMPT}),
        json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "lockstep": true}),
    ] {
        assert!(matches!(d.call("run_start", bad.clone()), Outcome::BadArgs(_)), "{}: {bad}", d.name());
    }
    assert_eq!(ok(d, "run_state", json!({}))["runs"].as_array().unwrap().len(), 3, "{}: a refused start leaves no run", d.name());
}

// ---- pacing ------------------------------------------------------------------------------------

/// A paced run shows each side's tokens at that model's N64 speed: on the real clock no
/// token is published before one token time after the one before it, counted from the
/// moment the prompt was fed; a run without `pace` shows them as they are sampled; and a
/// stop drops what was not shown yet.
fn pacing_follows_the_clock(d: &mut dyn Door) {
    let args = |pace: bool, max: usize| json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": max, "seed": 5, "stop": "none", "pace": pace});
    // tiny-dense: 30 tokens a second on the N64
    let gap_ms = 1000.0 / 30.0;
    let (id, _) = start(d, args(true, 6));
    let events = stream(d, &id, &ended);
    let primed = events.iter().find(|e| e.kind == "primed").expect("primed").at_ms as f64;
    let tokens: Vec<&Event> = events.iter().filter(|e| e.kind == "token").collect();
    assert_eq!(tokens.len(), 6, "{}: every token is shown in the end", d.name());
    for (i, t) in tokens.iter().enumerate() {
        // (`at_ms` is whole milliseconds: one of slack for each of the two stamps)
        assert!(t.at_ms as f64 - primed >= (i + 1) as f64 * gap_ms - 2.0, "{}: token {i} was shown {} ms after the prompt was fed, before its time ({:.1} ms)", d.name(), t.at_ms as f64 - primed, (i + 1) as f64 * gap_ms);
        assert_eq!(t.data["index"], i);
    }
    assert_eq!(events.iter().map(|e| e.kind).collect::<Vec<_>>(), ["state", "primed", "token", "token", "token", "token", "token", "token", "done", "state"], "{}: a side's done comes behind its tokens", d.name());
    // the same run without pace: the same tokens, as they are sampled
    let (unpaced, _) = start(d, args(false, 6));
    let state = finished(d, &unpaced);
    assert_eq!(ids_of(&side_tokens(&state, 0)), tokens.iter().map(|t| t.data["id"].as_u64().unwrap()).collect::<Vec<_>>(), "{}", d.name());
    // a stop drops what was not shown: a hundred tokens were sampled at once, few were due
    let (id, _) = start(d, args(true, 100));
    stream(d, &id, &|e| e.kind == "token" && e.data["index"] == 1);
    let stopped = ok(d, "run_stop", json!({"run_id": id}));
    let shown = stopped["sides"][0]["generated"].as_u64().unwrap();
    assert!((2..100).contains(&shown), "{}: {shown} of 100 were shown when it was stopped", d.name());
    assert_eq!((stopped["state"].as_str(), stopped["sides"][0]["pending"].as_u64(), stopped["sides"][0]["stop_reason"].as_str()), (Some("stopped"), Some(0), Some("stopped")));
    std::thread::sleep(Duration::from_millis(120));
    let later = ok(d, "run_state", json!({"run_id": id}));
    assert_eq!(later["sides"][0]["tokens"], stopped["sides"][0]["tokens"], "{}: nothing is shown after the stop", d.name());
    // pacing switched off in mid-stream shows what is queued at once
    let (id, _) = start(d, args(true, 100));
    stream(d, &id, &|e| e.kind == "token" && e.data["index"] == 0);
    let r = ok(d, "run_retune", json!({"run_id": id, "pace": false}));
    assert_eq!((r["pace"].as_bool(), r["continued"].as_bool(), r.get("marker")), (Some(false), Some(false), None));
    let rest = stream(d, &id, &ended);
    let late: Vec<u64> = rest.iter().filter(|e| e.kind == "token" && e.data["index"].as_u64().unwrap() >= 60).map(|e| e.at_ms).collect();
    assert_eq!(late.len(), 40);
    assert!(late[39] - late[0] < 400, "{}: the last forty tokens came within {} ms; at N64 speed they are 1.3 s apart", d.name(), late[39] - late[0]);
    let state = finished(d, &id);
    assert_eq!((state["state"].as_str(), state["sides"][0]["generated"].as_u64(), state["params"]["pace"].as_bool()), (Some("finished"), Some(100), Some(false)));
}

/// A `token` says how many tokens of its side still wait behind the pace at the moment it
/// is shown: what `run_state` answers as that side's `pending` right after, per side (each
/// side has its own lane), through a switch of the pace and after a retune, which drops
/// what waited.
#[test]
fn a_token_says_how_many_still_wait() {
    let (clock, mut d) = on_manual_clock("pending");
    let pending = |d: &mut InProcess, id: &str| -> Vec<u64> { ok(d, "run_state", json!({"run_id": id, "tokens": false}))["sides"].as_array().unwrap().iter().map(|s| s["pending"].as_u64().unwrap()).collect() };
    let sampled = |d: &mut InProcess, id: &str, want: &[u64]| {
        let t0 = Instant::now();
        while pending(d, id) != want {
            assert!(t0.elapsed() < Duration::from_secs(60), "the worker did not sample {want:?}: {:?}", pending(d, id));
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    let drain = |sub: &mut bus::Subscription| -> Vec<Event> { std::iter::from_fn(|| sub.next(Duration::ZERO)).collect() };
    // two sides at their own speeds (30 and 40 tokens a second), six tokens each
    let (id, _) = start(&mut d, json!({"sides": [{"model": "tiny-dense"}, {"model": "tiny-moe"}], "prompt": PROMPT, "max_tokens": 6, "seed": 5, "stop": "none", "pace": true}));
    sampled(&mut d, &id, &[6, 6]);
    let mut sub = d.ctx.bus.subscribe(Some(0), &[bus::run_topic(&id)]);
    drain(&mut sub);
    let (mut shown, mut steps) = ([0u64; 2], 0);
    while shown != [3, 4] {
        steps += 1;
        assert!(steps < 5000, "{shown:?} after {steps} ms");
        clock.advance(Duration::from_millis(1));
        let now = drain(&mut sub);
        let after = pending(&mut d, &id);
        for side in 0..2 {
            // (a millisecond holds at most one token of a side)
            let tokens: Vec<&Event> = now.iter().filter(|e| e.kind == "token" && e.data["side"] == side).collect();
            assert!(tokens.len() <= 1);
            if let Some(t) = tokens.first() {
                assert_eq!((t.data["index"].as_u64(), t.data["pending"].as_u64()), (Some(shown[side]), Some(5 - shown[side])), "side {side}: {}", t.data);
                assert_eq!(t.data["pending"], after[side], "side {side}: what the state says right after");
                shown[side] += 1;
            }
        }
    }
    // the pace switched off: what waits is shown at once, each token with what is behind it
    ok(&mut d, "run_retune", json!({"run_id": id, "pace": false}));
    clock.advance(Duration::ZERO);
    let rest = drain(&mut sub);
    for (side, from) in [(0u64, 3u64), (1, 4)] {
        let left: Vec<u64> = rest.iter().filter(|e| e.kind == "token" && e.data["side"] == side).map(|e| e.data["pending"].as_u64().unwrap()).collect();
        assert_eq!(left, (0..6 - from).rev().collect::<Vec<_>>(), "side {side}");
    }
    assert_eq!(pending(&mut d, &id), [0, 0]);

    // a retune drops what waited: the next token counts what was sampled since
    let (id, _) = start(&mut d, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 8, "seed": 5, "stop": "none", "pace": true}));
    sampled(&mut d, &id, &[8]);
    let mut sub = d.ctx.bus.subscribe(Some(0), &[bus::run_topic(&id)]);
    let gap = Duration::from_secs_f64(1.0 / 30.0);
    clock.advance(gap * 2);
    let first: Vec<u64> = drain(&mut sub).iter().filter(|e| e.kind == "token").map(|e| e.data["pending"].as_u64().unwrap()).collect();
    assert_eq!(first, [7, 6]);
    let r = ok(&mut d, "run_retune", json!({"run_id": id, "variant": {"quant": "fp32"}}));
    assert_eq!((r["generated"].as_u64(), r["dropped"].as_u64()), (Some(2), Some(6)), "{r}");
    sampled(&mut d, &id, &[6]);
    drain(&mut sub);
    clock.advance(gap);
    let next: Vec<(u64, u64)> = drain(&mut sub).iter().filter(|e| e.kind == "token").map(|e| (e.data["index"].as_u64().unwrap(), e.data["pending"].as_u64().unwrap())).collect();
    assert_eq!(next, [(2, 5)], "the third token of the run, with the five sampled since the retune behind it");
}

/// The same on a manual clock, to the nanosecond: a token is due one token time after the
/// later of the moment it was sampled and the token before it; nothing is published before
/// its due time and everything at it; a stop drops what was not due; and the times are
/// those of the terminal UI's tick (`revealed += dt * tps`, capped at what was sampled).
#[test]
fn pacing_on_a_manual_clock() {
    let (clock, mut d) = on_manual_clock("pacing-manual");
    let gap = Duration::from_secs_f64(1.0 / 30.0);
    let queued = |d: &mut InProcess, id: &str, n: u64| {
        // the worker samples in real time, far faster than the clock (which stands still)
        let t0 = Instant::now();
        loop {
            let s = ok(d, "run_state", json!({"run_id": id, "tokens": false}));
            if s["sides"][0]["pending"] == n {
                return;
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "the worker did not sample {n} tokens: {s}");
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    let shown = |d: &mut InProcess, id: &str| ok(d, "run_state", json!({"run_id": id}))["sides"][0]["generated"].as_u64().unwrap();
    let (id, _) = start(&mut d, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 8, "seed": 5, "stop": "none", "pace": true}));
    queued(&mut d, &id, 8);
    // sampled, and nothing shown: the clock has not moved
    let mut sub = d.ctx.bus.subscribe(Some(0), &[bus::run_topic(&id)]);
    let mut seen = Vec::new();
    while let Some(e) = sub.next(Duration::ZERO) {
        seen.push(e.kind);
    }
    assert_eq!(seen, ["state", "primed"]);
    assert_eq!(clock.advance(gap - Duration::from_nanos(1)), 0, "one nanosecond before its time the first token is not shown");
    assert_eq!(shown(&mut d, &id), 0);
    assert_eq!(clock.advance(Duration::from_nanos(1)), 1, "at its time it is");
    assert_eq!(clock.advance(gap * 3 - Duration::from_nanos(1)), 2);
    assert_eq!(clock.advance(Duration::from_nanos(1)), 1);
    assert_eq!(shown(&mut d, &id), 4);
    let mid = ok(&mut d, "run_state", json!({"run_id": id}));
    assert_eq!((mid["state"].as_str(), mid["sides"][0]["pending"].as_u64(), mid["sides"][0].get("stop_reason")), (Some("running"), Some(4), None), "the worker is done long before the run is");
    // the terminal UI's tick on the same arrivals (all at once): token i is shown when
    // `revealed`, advanced by dt * tps and capped at what was sampled, passes i + 1
    let (tps, dt, mut revealed, mut tick_shown_at) = (30.0f64, 0.0005f64, 0.0f64, Vec::new());
    for step in 1..=2000 {
        revealed = (revealed + dt * tps).min(8.0);
        while tick_shown_at.len() < (revealed + 1e-9).floor() as usize {
            tick_shown_at.push(step as f64 * dt);
        }
    }
    assert_eq!(tick_shown_at.len(), 8);
    for (i, at) in tick_shown_at.iter().enumerate() {
        assert!((at - (i + 1) as f64 * gap.as_secs_f64()).abs() <= dt, "token {i}: the tick shows it at {at:.4} s, the run at {:.4} s", (i + 1) as f64 * gap.as_secs_f64());
    }
    // the rest one by one, each at its time and not a nanosecond before; the side's done
    // comes with the last
    for i in 4..8 {
        assert_eq!(clock.advance(gap - Duration::from_nanos(1)), 0, "token {i}");
        assert_eq!(clock.advance(Duration::from_nanos(1)), if i == 7 { 2 } else { 1 }, "token {i}");
    }
    let end = finished(&mut d, &id);
    assert_eq!((end["state"].as_str(), end["sides"][0]["generated"].as_u64(), end["sides"][0]["stop_reason"].as_str()), (Some("finished"), Some(8), Some("max tokens")));
    let times: Vec<u64> = d.ctx.bus.subscribe(Some(0), &[bus::run_topic(&id)]).next_all().iter().filter(|e| e.kind == "token").map(|e| e.at_ms).collect();
    assert_eq!(times[4..], (5..=8u32).map(|i| (gap * i).as_millis() as u64).collect::<Vec<_>>()[..], "token i is published at (i + 1) / 30 s on the bus clock");

    // a stop drops what was not due, and nothing of it is ever published
    let (id, _) = start(&mut d, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 8, "seed": 5, "stop": "none", "pace": true}));
    queued(&mut d, &id, 8);
    assert_eq!(clock.advance(gap * 2), 2);
    let stopped = ok(&mut d, "run_stop", json!({"run_id": id}));
    assert_eq!((stopped["state"].as_str(), stopped["sides"][0]["generated"].as_u64(), stopped["sides"][0]["pending"].as_u64(), stopped["sides"][0]["stop_reason"].as_str()), (Some("stopped"), Some(2), Some(0), Some("stopped")));
    assert_eq!(clock.advance(Duration::from_secs(3600)), 0);
    let all = d.ctx.bus.subscribe(Some(0), &[bus::run_topic(&id)]).next_all();
    assert_eq!(all.iter().map(|e| e.kind).collect::<Vec<_>>(), ["state", "primed", "token", "token", "done", "state"]);
    assert_eq!((all[4].data["reason"].as_str(), all[4].data["generated"].as_u64(), all[5].data["state"].as_str()), (Some("stopped"), Some(2), Some("stopped")));
    assert_eq!(side_tokens(&stopped, 0), all[2..4].iter().map(|e| { let mut t = e.data.clone(); for k in ["side", "index", "gen_seconds", "mac_tps", "pending"] { t.as_object_mut().unwrap().remove(k); } t }).collect::<Vec<_>>(), "what the state keeps is what subscribers saw");

    // pacing switched off shows what is queued at once; switched on again it paces what follows
    let (id, _) = start(&mut d, json!({"sides": [{"model": "tiny-dense"}, {"model": "tiny-moe"}], "prompt": PROMPT, "max_tokens": 6, "seed": 5, "stop": "none", "pace": true}));
    let t0 = Instant::now();
    while ok(&mut d, "run_state", json!({"run_id": id, "tokens": false}))["sides"].as_array().unwrap().iter().any(|s| s["pending"] != 6) {
        assert!(t0.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(2));
    }
    // each side at its own model's speed: 30 and 40 tokens a second
    assert_eq!(clock.advance(Duration::from_millis(51)), 3, "after 51 ms: one token of the 30 tok/s side, two of the 40 tok/s side");
    let s = ok(&mut d, "run_state", json!({"run_id": id, "tokens": false}));
    assert_eq!((s["sides"][0]["generated"].as_u64(), s["sides"][1]["generated"].as_u64()), (Some(1), Some(2)));
    let r = ok(&mut d, "run_retune", json!({"run_id": id, "pace": false}));
    assert_eq!(r["pace"], false);
    assert_eq!(clock.advance(Duration::ZERO), 5 + 4 + 2, "everything queued, and each side's done");
    assert_eq!(finished(&mut d, &id)["state"], "finished");
    assert!(matches!(d.call("run_retune", json!({"run_id": id})), Outcome::BadArgs(m) if m.contains("variant or pace")));
}

trait NextAll {
    fn next_all(self) -> Vec<Event>;
}

impl NextAll for bus::Subscription {
    /// Everything that is published already.
    fn next_all(mut self) -> Vec<Event> {
        let mut out = Vec::new();
        while let Some(e) = self.next(Duration::ZERO) {
            out.push(e);
        }
        out
    }
}

// ---- retune ------------------------------------------------------------------------------------

/// `run_retune {variant}` in mid-stream: what was sampled and not shown is dropped, a
/// marker is published, and the run goes on from the prompt plus the shown tokens under
/// the new variant, with the seed derived from the run's seed and what was shown and for
/// the tokens that are left: exactly the terminal UI's live retune. A later flag carries
/// the tag `live_retune`.
fn retune_continues_from_what_was_shown(d: &mut dyn Door) {
    let ledger = d.dir().join("ledger").to_str().unwrap().to_string();
    let (max, seed) = (100usize, 7u64);
    let (id, _) = start(d, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": max, "seed": seed, "stop": "none", "pace": true}));
    let before = stream(d, &id, &|e| e.kind == "token" && e.data["index"] == 3);
    let r = ok(d, "run_retune", json!({"run_id": id, "variant": {"quant": "fp32"}}));
    let shown = r["generated"].as_u64().unwrap() as usize;
    let dropped = r["dropped"].as_u64().unwrap() as usize;
    assert_eq!((r["marker"].as_str(), r["continued"].as_bool(), &r["variant"]), (Some("[FP32]"), Some(true), &json!({"quant": "fp32", "top_k": null, "label": "FP32"})), "{}", d.name());
    assert!(shown >= 4 && dropped >= 1 && shown + dropped <= max, "{}: {shown} shown, {dropped} dropped of {max}", d.name());
    // the rest at once
    ok(d, "run_retune", json!({"run_id": id, "pace": false}));
    let after = stream(d, &id, &ended);
    let state = finished(d, &id);

    // what the terminal UI does with the same pane: the first worker, then the retune at `shown`
    let (prompt, mut panes) = tui_start(PROMPT, 1);
    let mut params = tui_params(0.7, 0.9, max, seed);
    params.stop = Vec::new();
    tui_worker(&[("tiny-dense", QuantMode::N64, None)], &prompt, &params, &mut panes);
    assert_eq!(panes[0].gen_count(), max);
    let first: Vec<PaneTok> = panes[0].toks[..shown].to_vec();
    let told = tui_retune(&mut panes[0], shown, "FP32", ("tiny-dense", QuantMode::FP32, None), &prompt, params.clone(), max, seed);
    assert_eq!(panes[0].gen_count(), max, "the retuned run samples the tokens that were left");
    assert!(panes[0].toks[shown].marker && panes[0].toks[shown].text == "[FP32]");
    assert_ne!(panes[0].gen_ids()[shown..], { let (_, mut p) = tui_start(PROMPT, 1); tui_worker(&[("tiny-dense", QuantMode::N64, None)], &prompt, &params, &mut p); p[0].gen_ids()[shown..].to_vec() }[..], "the continuation is not the old one");

    // the stream: the shown tokens, then marker, the new priming, the continuation, done
    let all: Vec<Event> = before.iter().chain(&after).cloned().collect();
    let mut expected = vec![state_event("running"), json!({"kind": "primed", "data": {"side": 0, "prompt_tokens": prompt.len(), "dropped": 0, "prefix": prefix_value(&tui_prefix(&prompt))}})];
    expected.extend(first.iter().enumerate().map(|(i, t)| json!({"kind": "token", "data": token_value(0, i, t)})));
    expected.push(json!({"kind": "marker", "data": {"side": 0, "text": "[FP32]", "variant": {"quant": "fp32", "top_k": null, "label": "FP32"}}}));
    expected.extend(told_events(&told, &tui_prefix(&prompt), &mut [shown]));
    expected.push(state_event("finished"));
    same_events(d, &all, &expected);
    let reprimed = all.iter().filter(|e| e.kind == "primed").nth(1).expect("primed again");
    assert_eq!(reprimed.data["prompt_tokens"], prompt.len() + shown, "the KV cache is primed again from the prompt plus the shown tokens");
    // the derived seed, spelled out: the continuation is `gen::run` from that seed
    let derived = (seed + shown as u64).wrapping_mul(RETUNE_SEED_MUL);
    let (mut again, mut context) = (vec![Pane { prev: panes[0].toks[..shown].last().map(|t| t.stat.id), ..Default::default() }], prompt.clone());
    context.extend(first.iter().map(|t| t.stat.id));
    let mut p2 = params.clone();
    (p2.max_tokens, p2.seed) = (max - shown, derived);
    tui_worker(&[("tiny-dense", QuantMode::FP32, None)], &context, &p2, &mut again);
    assert_eq!(again[0].gen_ids(), panes[0].gen_ids()[shown..]);

    // the state: the marker stands between what was shown and what followed
    assert_eq!(state["sides"][0]["tokens"], Value::Array(pane_tokens(&panes[0])), "{}", d.name());
    assert_eq!((state["retuned"].as_bool(), state["sides"][0]["generated"].as_u64(), &state["sides"][0]["variant"]["label"], state["sides"][0]["stop_reason"].as_str()), (Some(true), Some(max as u64), &json!("FP32"), Some("max tokens")));
    assert_eq!(state["sides"][0]["prime"]["prompt_tokens"], prompt.len() + shown);

    // a flag on it says the statistics are from two settings, and records what it ran last
    let flagged = ok(d, "run_flag", json!({"run_id": id, "label": "good", "tags": "kept, kept", "ledger": ledger}));
    assert_eq!(flagged["report"]["flag"]["tags"], json!(["kept", RETUNE_TAG]), "{}: {flagged}", d.name());
    let record = ok(d, "flags_get", json!({"ledger": ledger, "id": flagged["flag_ids"][0]}))["report"].clone();
    let g = &record["generation"];
    assert_eq!((g["quant"].as_str(), g["seed"].as_u64(), g["max_new"].as_u64(), g["tokens"].as_array().map(|t| t.len()), g["prompt_ids"].as_array().map(|p| p.len())), (Some("FP32"), Some(seed), Some(max as u64), Some(max), Some(prompt.len())), "{}: {record}", d.name());
    assert_eq!(ids_of(g["tokens"].as_array().unwrap()), panes[0].gen_ids().iter().map(|i| *i as u64).collect::<Vec<_>>());
    // a run that was not retuned carries no such tag
    let (plain_run, _) = start(d, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 4, "seed": 5}));
    finished(d, &plain_run);
    let unmarked = ok(d, "run_flag", json!({"run_id": plain_run, "label": "good", "ledger": ledger}));
    assert!(unmarked["report"]["flag"].get("tags").is_none(), "{}: {unmarked}", d.name());

    // top-k of a MoE in mid-stream: the marker names it; what is left out stays
    let (id, _) = start(d, json!({"sides": [{"model": "tiny-moe", "variant": {"quant": "fp32"}}], "prompt": PROMPT, "max_tokens": max, "seed": seed, "stop": "none", "pace": true}));
    stream(d, &id, &|e| e.kind == "token" && e.data["index"] == 1);
    assert!(matches!(d.call("run_retune", json!({"run_id": id, "variant": {"top_k": 9}})), Outcome::BadArgs(m) if m.contains("top_k 9 outside 1..=4")), "{}", d.name());
    assert!(matches!(d.call("run_retune", json!({"run_id": id, "variant": {"quant": "int4"}})), Outcome::BadArgs(_)), "{}", d.name());
    let same = ok(d, "run_retune", json!({"run_id": id, "variant": {"quant": "fp32", "top_k": 2}}));
    assert_eq!((same["continued"].as_bool(), same.get("marker")), (Some(false), None), "{}: the run's own variant changes nothing", d.name());
    let r = ok(d, "run_retune", json!({"run_id": id, "variant": {"top_k": 1}, "pace": false}));
    assert_eq!((r["marker"].as_str(), &r["variant"], r["pace"].as_bool()), (Some("[k=1]"), &json!({"quant": "fp32", "top_k": 1, "label": "FP32 k=1"}), Some(false)), "{}", d.name());
    let k_shown = r["generated"].as_u64().unwrap() as usize;
    let state = finished(d, &id);
    let (prompt, mut panes) = tui_start(PROMPT, 1);
    tui_worker(&[("tiny-moe", QuantMode::FP32, Some(2))], &prompt, &params, &mut panes);
    tui_retune(&mut panes[0], k_shown, "k=1", ("tiny-moe", QuantMode::FP32, Some(1)), &prompt, params.clone(), max, seed);
    assert_eq!(state["sides"][0]["tokens"], Value::Array(pane_tokens(&panes[0])), "{}", d.name());
    // both at once
    let (id, _) = start(d, json!({"sides": [{"model": "tiny-moe"}], "prompt": PROMPT, "max_tokens": max, "seed": seed, "stop": "none", "pace": true}));
    stream(d, &id, &|e| e.kind == "token" && e.data["index"] == 0);
    let r = ok(d, "run_retune", json!({"run_id": id, "variant": {"quant": "fp32", "top_k": 4}, "pace": false}));
    assert_eq!(r["marker"], "[FP32 k=4]", "{}", d.name());
    assert_eq!(finished(d, &id)["sides"][0]["generated"], max as u64);

    // a run that has ended is not retuned, and a run of several sides never is
    let again = ok(d, "run_retune", json!({"run_id": id, "variant": {"quant": "n64"}}));
    assert_eq!((again["continued"].as_bool(), again.get("marker"), &again["variant"]["label"]), (Some(false), None, &json!("FP32 k=4")), "{}", d.name());
    let (two, _) = start(d, json!({"sides": [{"model": "tiny-dense"}, {"model": "tiny-moe"}], "prompt": PROMPT, "max_tokens": 4, "seed": 5}));
    assert!(matches!(d.call("run_retune", json!({"run_id": two, "variant": {"quant": "fp32"}})), Outcome::BadArgs(m) if m.contains("one-sided")), "{}", d.name());
    assert!(matches!(d.call("run_retune", json!({"run_id": "run-0-0000", "pace": true})), Outcome::Failed(m) if m.contains("no run")), "{}", d.name());
}

/// A retune on a manual clock, where what is shown at the moment of the call is exact: the
/// tokens that were queued are dropped, the marker is published at once, and the
/// continuation is paced from the moment of the retune. With no token left to sample the
/// run ends at the marker.
#[test]
fn retune_on_a_manual_clock() {
    let (clock, mut d) = on_manual_clock("retune-manual");
    let gap = Duration::from_secs_f64(1.0 / 30.0);
    let pending = |d: &mut InProcess, id: &str, n: u64| {
        let t0 = Instant::now();
        while ok(d, "run_state", json!({"run_id": id, "tokens": false}))["sides"][0]["pending"] != n {
            assert!(t0.elapsed() < Duration::from_secs(60), "the worker did not sample {n} tokens");
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    let (id, _) = start(&mut d, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 8, "seed": 5, "stop": "none", "pace": true}));
    pending(&mut d, &id, 8);
    assert_eq!(clock.advance(gap * 3), 3);
    let reserved = d.ctx.governor.reserved_bytes();
    let r = ok(&mut d, "run_retune", json!({"run_id": id, "variant": {"quant": "fp32"}}));
    assert_eq!((r["generated"].as_u64(), r["dropped"].as_u64(), r["continued"].as_bool(), r["marker"].as_str()), (Some(3), Some(5), Some(true), Some("[FP32]")));
    // (the five that were dropped are gone from the lane: what is queued now is the new worker's)
    pending(&mut d, &id, 5);
    settles("the worker that sampled the rest gives its reservation back", || d.ctx.governor.reserved_bytes() == reserved);
    let kinds = |d: &InProcess, id: &str| d.ctx.bus.subscribe(Some(0), &[bus::run_topic(id)]).next_all().iter().map(|e| e.kind).collect::<Vec<_>>();
    assert_eq!(kinds(&d, &id), ["state", "primed", "token", "token", "token", "marker", "primed"]);
    assert_eq!(clock.advance(gap - Duration::from_nanos(1)), 0);
    assert_eq!(clock.advance(Duration::from_nanos(1)), 1, "the continuation is paced from the moment it was sampled");
    assert_eq!(clock.advance(gap * 4), 5);
    let state = finished(&mut d, &id);
    let (prompt, mut panes) = tui_start(PROMPT, 1);
    let mut params = tui_params(0.7, 0.9, 8, 5);
    params.stop = Vec::new();
    tui_worker(&[("tiny-dense", QuantMode::N64, None)], &prompt, &params, &mut panes);
    tui_retune(&mut panes[0], 3, "FP32", ("tiny-dense", QuantMode::FP32, None), &prompt, params.clone(), 8, 5);
    assert_eq!(state["sides"][0]["tokens"], Value::Array(pane_tokens(&panes[0])));
    assert_eq!((state["state"].as_str(), state["retuned"].as_bool()), (Some("finished"), Some(true)));

    // retuned again, back: two markers, and the continuation of the continuation
    let (id, _) = start(&mut d, json!({"sides": [{"model": "tiny-moe"}], "prompt": PROMPT, "max_tokens": 9, "seed": 2, "stop": "none", "pace": true}));
    let gap = Duration::from_secs_f64(1.0 / 40.0);
    pending(&mut d, &id, 9);
    assert_eq!(clock.advance(gap * 2), 2);
    let one = ok(&mut d, "run_retune", json!({"run_id": id, "variant": {"top_k": 4}}));
    assert_eq!((one["generated"].as_u64(), one["dropped"].as_u64(), one["marker"].as_str()), (Some(2), Some(7), Some("[k=4]")));
    pending(&mut d, &id, 7);
    assert_eq!(clock.advance(gap * 3), 3);
    let two = ok(&mut d, "run_retune", json!({"run_id": id, "variant": {"quant": "fp32", "top_k": 2}}));
    assert_eq!((two["generated"].as_u64(), two["dropped"].as_u64(), two["marker"].as_str(), two["variant"]["label"].as_str()), (Some(5), Some(4), Some("[FP32 k=2]"), Some("FP32 k=2")));
    pending(&mut d, &id, 4);
    assert_eq!(clock.advance(gap * 4), 5);
    let state = finished(&mut d, &id);
    let (prompt, mut panes) = tui_start(PROMPT, 1);
    let mut params = tui_params(0.7, 0.9, 9, 2);
    params.stop = Vec::new();
    tui_worker(&[("tiny-moe", QuantMode::N64, Some(2))], &prompt, &params, &mut panes);
    tui_retune(&mut panes[0], 2, "k=4", ("tiny-moe", QuantMode::N64, Some(4)), &prompt, params.clone(), 9, 2);
    // (the pane now holds two tokens, the marker and the continuation: five tokens and the marker are shown)
    tui_retune(&mut panes[0], 6, "FP32 k=2", ("tiny-moe", QuantMode::FP32, Some(2)), &prompt, params.clone(), 9, 2);
    assert_eq!(state["sides"][0]["tokens"], Value::Array(pane_tokens(&panes[0])));
    assert_eq!(state["sides"][0]["tokens"].as_array().unwrap().iter().filter_map(|t| t.get("marker")).collect::<Vec<_>>(), ["[k=4]", "[FP32 k=2]"]);
    assert_eq!((state["sides"][0]["generated"].as_u64(), state["sides"][0]["prime"]["prompt_tokens"].as_u64()), (Some(9), Some(prompt.len() as u64 + 5)));
    // a run that has ended is not retuned
    let none = ok(&mut d, "run_retune", json!({"run_id": id, "variant": {"quant": "n64"}}));
    assert_eq!((none["continued"].as_bool(), none.get("marker"), none["generated"].as_u64()), (Some(false), None, Some(9)));
}

// ---- the plan ----------------------------------------------------------------------------------

/// `run_plan` resolves the slots of an arena into sides: auto follows the defaults, a slot
/// with a setting of its own keeps it, two auto slots of one model are told apart, a default
/// top-k a model does not have falls back to the model's own, no slots at all gives the
/// default ones, and nothing is loaded for any of it.
fn the_plan_resolves_slots(d: &mut dyn Door) {
    let sides = |p: &Value| p["sides"].as_array().unwrap().iter().map(|s| (s["slot"].as_u64().unwrap(), s["model_id"].as_str().unwrap().to_string(), s["variant"]["label"].as_str().unwrap().to_string(), s["own"].as_bool().unwrap(), s["resolved"].as_str().unwrap().to_string())).collect::<Vec<_>>();
    let row = |slot: u64, model: &str, label: &str, own: bool, resolved: &str| (slot, model.to_string(), label.to_string(), own, resolved.to_string());
    // auto and own; tiny-moe has four experts and runs two of them by default
    let p = ok(d, "run_plan", json!({"slots": [{"model": "tiny-dense"}, {"model": "tiny-moe"}, {"model": "tiny-moe", "top_k": 3}, {"model": "tiny-dense", "quant": "fp32"}]}));
    assert_eq!(sides(&p), [row(0, "tiny-dense", "N64-QAT", false, "default"), row(1, "tiny-moe", "N64-QAT k=2", false, "default"), row(2, "tiny-moe", "N64-QAT k=3", true, "explicit"), row(3, "tiny-dense", "FP32", true, "explicit")], "{}", d.name());
    assert_eq!(p["slots"], json!([{"model": "tiny-dense", "quant": null, "top_k": null}, {"model": "tiny-moe", "quant": null, "top_k": null}, {"model": "tiny-moe", "quant": null, "top_k": 3}, {"model": "tiny-dense", "quant": "fp32", "top_k": null}]));
    assert_eq!((p["problems"].as_array().map(|a| a.len()), p.get("ask_first"), p["preflight"]["verdict"].as_str(), p["schema"].as_str()), (Some(0), None, Some("ok"), Some("lain-eval/run_plan/v1")), "{}: {p}", d.name());
    assert_eq!(p["sides"][1]["display_name"], "Tiny MoE (fixture)");
    // the defaults are the strip's precision and top-k
    let p = ok(d, "run_plan", json!({"slots": [{"model": "tiny-dense"}, {"model": "tiny-moe"}, {"model": "tiny-moe", "quant": "n64"}], "defaults": {"quant": "fp32", "top_k": 4}}));
    assert_eq!(sides(&p), [row(0, "tiny-dense", "FP32", false, "default"), row(1, "tiny-moe", "FP32 k=4", false, "default"), row(2, "tiny-moe", "N64-QAT k=4", true, "explicit")], "{}", d.name());
    // the twin rule: auto slots of one MoE run k=2, k=4, k=1, k=3; of a dense model FP32, then N64-QAT
    let p = ok(d, "run_plan", json!({"slots": [{"model": "tiny-moe"}, {"model": "tiny-dense"}, {"model": "tiny-moe"}, {"model": "tiny-dense"}, {"model": "tiny-moe"}, {"model": "tiny-moe"}, {"model": "tiny-moe"}, {"model": "tiny-dense"}]}));
    assert_eq!(sides(&p).iter().map(|s| (s.2.as_str(), s.4.as_str())).collect::<Vec<_>>(), [("N64-QAT k=2", "twin"), ("FP32", "twin"), ("N64-QAT k=4", "twin"), ("N64-QAT", "twin"), ("N64-QAT k=1", "twin"), ("N64-QAT k=3", "twin"), ("N64-QAT k=2", "twin"), ("FP32", "twin")], "{}", d.name());
    // a default top-k the model does not have: the model's own, and the side says so;
    // the slot's own out of range is a usage error
    let p = ok(d, "run_plan", json!({"slots": [{"model": "tiny-moe"}, {"model": "tiny-dense"}], "defaults": {"top_k": 9}}));
    assert_eq!(sides(&p), [row(0, "tiny-moe", "N64-QAT k=2", false, "fallback"), row(1, "tiny-dense", "N64-QAT", false, "default")], "{}", d.name());
    assert!(matches!(d.call("run_plan", json!({"slots": [{"model": "tiny-moe", "top_k": 9}]})), Outcome::BadArgs(m) if m.contains("top_k 9 outside 1..=4")), "{}", d.name());
    // no slots: the first two models that can be run
    for args in [json!({}), json!({"start": "first-two"}), json!({"start": "last-used"}), json!({"defaults": {"quant": "n64"}})] {
        let p = ok(d, "run_plan", args);
        assert_eq!(sides(&p), [row(0, "tiny-dense", "N64-QAT", false, "default"), row(1, "tiny-moe", "N64-QAT k=2", false, "default")], "{}", d.name());
    }
    // a slot that cannot run is a problem of that slot; the others are resolved
    let p = ok(d, "run_plan", json!({"slots": [{"model": "no-such-model"}, {"model": "tiny-dense"}, {"model": "tiny-dense", "adapter_scale": 0.5}]}));
    assert_eq!(sides(&p), [row(1, "tiny-dense", "FP32", false, "twin")], "{}", d.name());
    assert_eq!(p["problems"].as_array().unwrap().iter().map(|x| x["slot"].as_u64().unwrap()).collect::<Vec<_>>(), [0, 2]);
    assert!(p["problems"][0]["message"].as_str().unwrap().contains("no-such-model") && p["problems"][1]["message"].as_str().unwrap().contains("adapter_scale"), "{p}");
    for bad in [json!({"start": "all"}), json!({"slots": [{"model": "tiny-dense", "quant": "int4"}]}), json!({"defaults": {"top_k": 0}}), json!({"slots": [{}]}), json!({"sides": []})] {
        assert!(matches!(d.call("run_plan", bad.clone()), Outcome::BadArgs(_)), "{}: {bad}", d.name());
    }
    // nothing was loaded for any of it
    assert_eq!(ok(d, "models_loaded", json!({}))["models"], json!([]), "{}", d.name());
    assert_eq!(ok(d, "run_state", json!({}))["runs"], json!([]));
    // and the sides of a plan are what `run_start` takes
    let p = ok(d, "run_plan", json!({"slots": [{"model": "tiny-moe"}, {"model": "tiny-moe"}, {"model": "tiny-dense", "quant": "fp32"}]}));
    assert_eq!(p["run_sides"], json!([{"model": "tiny-moe", "variant": {"quant": "n64", "top_k": 2}}, {"model": "tiny-moe", "variant": {"quant": "n64", "top_k": 4}}, {"model": "tiny-dense", "variant": {"quant": "fp32"}}]));
    let (id, started) = start(d, json!({"sides": p["run_sides"], "prompt": PROMPT, "max_tokens": 3, "seed": 1}));
    assert_eq!(started["sides"].as_array().unwrap().iter().map(|s| s["variant"].clone()).collect::<Vec<_>>(), p["sides"].as_array().unwrap().iter().map(|s| s["variant"].clone()).collect::<Vec<_>>(), "{}", d.name());
    assert_eq!(finished(d, &id)["state"], "finished");
}

/// The two verdicts a plan carries besides the sides: the arena's own ask-first budget
/// (the setting `memory.arena_limit_mb`: twice the weights file of every model that is not
/// loaded yet) and what the memory guard would say to the loads and sessions.
#[test]
fn the_plan_asks_first_and_reports_the_guard() {
    let mut d = in_process("ask-first");
    let slots = json!({"slots": [{"model": "tiny-dense"}, {"model": "tiny-moe"}, {"model": "tiny-dense"}]});
    let size = |model: &str| std::fs::metadata(doors::root().join("models").join(model).join("model.safetensors")).unwrap().len();
    let (dense, moe) = (size("tiny-dense"), size("tiny-moe"));
    // off unless the setting sets a budget
    assert!(ok(&mut d, "run_plan", slots.clone()).get("ask_first").is_none());
    // one MiB: both models together are over it
    d.ctx.update_settings(|s| s.set(settings::key::ARENA_LIMIT_MB, json!(1))).unwrap();
    assert!(2 * (dense + moe) > 1 << 20 && 2 * moe.max(dense) <= 64 << 20, "the fixture models are what this test takes them for");
    let p = ok(&mut d, "run_plan", slots.clone());
    assert_eq!(p["ask_first"], json!({"limit_bytes": 1 << 20, "estimate_bytes": 2 * (dense + moe), "exceeded": true, "models": [{"model_id": "tiny-dense", "bytes": 2 * dense}, {"model_id": "tiny-moe", "bytes": 2 * moe}]}));
    // a model that is loaded costs nothing more
    ok(&mut d, "model_info", json!({"model": "tiny-dense"}));
    let p = ok(&mut d, "run_plan", slots.clone());
    assert_eq!((p["ask_first"]["estimate_bytes"].as_u64(), &p["ask_first"]["models"]), (Some(2 * moe), &json!([{"model_id": "tiny-moe", "bytes": 2 * moe}])));
    d.ctx.update_settings(|s| s.set(settings::key::ARENA_LIMIT_MB, json!(64))).unwrap();
    let p = ok(&mut d, "run_plan", slots.clone());
    assert_eq!((p["ask_first"]["limit_bytes"].as_u64(), p["ask_first"]["exceeded"].as_bool(), p["preflight"]["verdict"].as_str()), (Some(64 << 20), Some(false), Some("ok")));
    // the slots the arena was last run with, when it is asked for them: those that can still
    // be run, filled up to two
    let last = |d: &mut InProcess, remembered: Value| {
        d.ctx.update_settings(|s| s.set_state("arena_slots", remembered));
        ok(d, "run_plan", json!({"start": "last-used"}))["sides"].as_array().unwrap().iter().map(|s| format!("{} {}", s["model_id"].as_str().unwrap(), s["variant"]["label"].as_str().unwrap())).collect::<Vec<_>>()
    };
    assert_eq!(last(&mut d, json!(["tiny-moe", "a-model-that-is-gone", "tiny-dense"])), ["tiny-moe N64-QAT k=2", "tiny-dense N64-QAT"]);
    assert_eq!(last(&mut d, json!(["tiny-moe"])), ["tiny-moe N64-QAT k=2", "tiny-moe N64-QAT k=4"], "one remembered slot is filled up with the second runnable model, which is the same one: twins");
    assert_eq!(last(&mut d, json!(["tiny-dense", "tiny-moe", "tiny-dense"])), ["tiny-dense FP32", "tiny-moe N64-QAT k=2", "tiny-dense N64-QAT"]);
    assert_eq!(last(&mut d, json!([])), ["tiny-dense N64-QAT", "tiny-moe N64-QAT k=2"]);
    assert_eq!(ok(&mut d, "run_plan", json!({"start": "first-two"}))["sides"].as_array().unwrap().iter().map(|s| s["model_id"].as_str().unwrap().to_string()).collect::<Vec<_>>(), ["tiny-dense", "tiny-moe"], "remembered slots are not asked for");
    // the guard: a machine with nothing free refuses, with its numbers; the plan is still made
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 1000, 8));
    let starved = Governor::new(probe, GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() }, None);
    let mut s = InProcess::on(ctx_on(starved, None), Caller::tui(doors::IN_PROCESS_CLIENT), doors::door_dir("in-process", "ask-first-starved"));
    let p = ok(&mut s, "run_plan", slots.clone());
    assert_eq!((p["preflight"]["verdict"].as_str(), p["sides"].as_array().map(|a| a.len())), (Some("refuse"), Some(3)), "{p}");
    assert!(p["preflight"]["assessment"]["needed_bytes"].as_u64().unwrap() > 1000 && p["preflight"]["assessment"]["shortfall_bytes"].as_u64().unwrap() > 0, "{p}");
    // and the run itself is refused with the same kind of assessment; nothing is left behind
    let Outcome::Refused(a) = s.call("run_start", json!({"sides": p["run_sides"], "prompt": PROMPT})) else { panic!("a starved machine starts no run") };
    assert!(a["needed_bytes"].as_u64().unwrap() > 0, "{a}");
    assert_eq!((s.ctx.runs.len(), s.ctx.governor.reserved_bytes()), (0, 0));
    // "run anyway (this run)" is the common mem_guard on the call
    let (id, _) = start(&mut s, json!({"sides": p["run_sides"], "prompt": PROMPT, "max_tokens": 3, "seed": 1, "mem_guard": "off"}));
    assert_eq!(finished(&mut s, &id)["state"], "finished");
    assert_eq!(ok(&mut s, "run_plan", json!({"slots": slots["slots"], "mem_guard": "off"}))["preflight"]["verdict"], "ok");
}

// ---- comparison --------------------------------------------------------------------------------

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
}

/// `run_state.compare`: the pair table and the summary of all sides, against values worked
/// out here from the tokens, and against `compare`'s pairs where both define the figure.
fn comparison_figures(d: &mut dyn Door) {
    let sides = json!([{"model": "tiny-dense"}, {"model": "tiny-moe"}, {"model": "tiny-dense", "variant": {"quant": "fp32"}}, {"model": "tiny-dense"}]);
    let args = json!({"sides": sides, "prompt": PROMPT, "temperature": 0.9, "top_p": 0.95, "max_tokens": 16, "seed": 21});
    let (id, _) = start(d, args.clone());
    finished(d, &id);
    let state = ok(d, "run_state", json!({"run_id": id, "compare": {"a": 0, "b": 2}}));
    let cmp = &state["compare"];
    let toks: Vec<Vec<Value>> = (0..4).map(|i| side_tokens(&state, i)).collect();
    let (id_of, lp, h) = (|t: &Value| t["id"].as_u64().unwrap(), |t: &Value| t["logprob"].as_f64().unwrap(), |t: &Value| t["entropy"].as_f64().unwrap());
    assert!(toks.iter().all(|t| !t.is_empty()), "every side said something");
    // the summary of every side: count, mean log-probability, perplexity of its own sample,
    // mean entropy, and where it first differs from side 0
    for (i, t) in toks.iter().enumerate() {
        let row = &cmp["summary"][i];
        let mean_lp = t.iter().map(lp).sum::<f64>() / t.len() as f64;
        let mean_h = t.iter().map(h).sum::<f64>() / t.len() as f64;
        let common = t.len().min(toks[0].len());
        let differs = (0..common).find(|&x| id_of(&t[x]) != id_of(&toks[0][x]));
        assert_eq!((row["side"].as_u64(), row["n"].as_u64(), row["differs_at"].as_u64()), (Some(i as u64), Some(t.len() as u64), differs.map(|x| x as u64)), "{} side {i}: {row}", d.name());
        assert!(close(row["mean_logprob"].as_f64().unwrap(), mean_lp) && close(row["ppl"].as_f64().unwrap(), (-mean_lp).exp()) && close(row["mean_entropy"].as_f64().unwrap(), mean_h), "{} side {i}: {row}", d.name());
        assert!(row["mac_tps"].as_f64().unwrap() > 0.0 && row["n64_tps"].is_number());
    }
    assert_eq!(cmp["summary"][0]["differs_at"], Value::Null, "side 0 does not differ from itself");
    assert_eq!(cmp["summary"][3]["differs_at"], Value::Null, "the same model, variant and seed samples the same tokens");
    // agreement: the share of positions, over the common length, with the same token
    for i in 0..4 {
        for j in 0..4 {
            let common = toks[i].len().min(toks[j].len());
            let same = (0..common).filter(|&x| id_of(&toks[i][x]) == id_of(&toks[j][x])).count();
            assert!(close(cmp["agreement"][i][j].as_f64().unwrap(), same as f64 / common as f64), "{} agreement {i} {j}", d.name());
        }
    }
    assert_eq!((cmp["agreement"][0][0].as_f64(), cmp["agreement"][0][3].as_f64()), (Some(1.0), Some(1.0)));
    // the pair table of sides 0 and 2: token, log-p and H on each side, and the difference
    let (pair, a, b) = (&cmp["pair"], &toks[0], &toks[2]);
    let common = a.len().min(b.len());
    let rows = pair["rows"].as_array().unwrap();
    assert_eq!((pair["a"].as_u64(), pair["b"].as_u64(), pair["common"].as_u64(), rows.len()), (Some(0), Some(2), Some(common as u64), a.len().max(b.len())));
    assert_eq!(pair["same_tokens"], (0..common).filter(|&x| id_of(&a[x]) == id_of(&b[x])).count());
    assert_eq!(pair["first_difference"].as_u64(), (0..common).find(|&x| id_of(&a[x]) != id_of(&b[x])).map(|x| x as u64));
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row["index"], i);
        for (key, t) in [("a", a.get(i)), ("b", b.get(i))] {
            match t {
                Some(t) => assert_eq!((&row[key]["id"], &row[key]["piece"], &row[key]["special"], &row[key]["logprob"], &row[key]["entropy"]), (&t["id"], &t["piece"], &t["special"], &t["logprob"], &t["entropy"]), "{} row {i} {key}", d.name()),
                None => assert!(row.get(key).is_none()),
            }
        }
        match (a.get(i), b.get(i)) {
            // (the difference of the two log-probabilities, in the precision they are measured
            // in; a number read back from text may be one unit in the last place away)
            (Some(x), Some(y)) => assert!(close(row["delta"].as_f64().unwrap(), (lp(y) as f32 - lp(x) as f32) as f64), "{} row {i}: {row}", d.name()),
            _ => assert!(row.get("delta").is_none()),
        }
    }
    // against `compare` with those arguments, where both define the figure
    let mut c_args = args.clone();
    c_args["per_token"] = json!(false);
    let c = ok(d, "compare", c_args);
    for (i, row) in cmp["summary"].as_array().unwrap().iter().enumerate() {
        let side = &c["sides"][i];
        assert_eq!((side["generated"].as_u64(), side["mean_logprob"].as_f64(), side["mean_entropy"].as_f64()), (row["n"].as_u64(), row["mean_logprob"].as_f64(), row["mean_entropy"].as_f64()), "{} side {i}", d.name());
    }
    let pairs = c["pairs"].as_array().unwrap();
    assert_eq!(pairs.len(), 6);
    for p in pairs {
        let (i, j) = (p["a"].as_u64().unwrap() as usize, p["b"].as_u64().unwrap() as usize);
        assert!(p["common"].as_u64().unwrap() > 0);
        assert_eq!((cmp["agreement"][i][j].as_f64(), cmp["agreement"][j][i].as_f64()), (p["agreement"].as_f64(), p["agreement"].as_f64()), "{} pair {i} {j}", d.name());
        let asked = ok(d, "run_state", json!({"run_id": id, "tokens": false, "compare": {"a": i, "b": j}}));
        assert_eq!((&asked["compare"]["pair"]["common"], &asked["compare"]["pair"]["same_tokens"], &asked["compare"]["pair"]["first_difference"]), (&p["common"], &p["same_tokens"], &p["first_divergence"]), "{} pair {i} {j}", d.name());
        assert!(asked["sides"][0].get("tokens").is_none());
    }
    // `true` is sides 0 and 1; none is asked for, none is given; a side the run has not is a usage error
    let default = ok(d, "run_state", json!({"run_id": id, "compare": true}));
    assert_eq!((default["compare"]["pair"]["a"].as_u64(), default["compare"]["pair"]["b"].as_u64()), (Some(0), Some(1)));
    for none in [json!({"run_id": id}), json!({"run_id": id, "compare": false})] {
        assert!(ok(d, "run_state", none).get("compare").is_none());
    }
    for bad in [json!({"run_id": id, "compare": {"a": 0, "b": 4}}), json!({"run_id": id, "compare": {"c": 1}}), json!({"run_id": id, "compare": "all"}), json!({"run_id": id, "wait_ms": 99_999_999})] {
        assert!(matches!(d.call("run_state", bad.clone()), Outcome::BadArgs(_)), "{}: {bad}", d.name());
    }
    // a one-sided run compares with itself
    let (one, _) = start(d, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 4, "seed": 5}));
    finished(d, &one);
    let alone = ok(d, "run_state", json!({"run_id": one, "compare": true}));
    assert_eq!((alone["compare"]["pair"]["a"].as_u64(), alone["compare"]["pair"]["b"].as_u64(), &alone["compare"]["agreement"]), (Some(0), Some(0), &json!([[1.0]])));
}

/// Two sides with nothing in common have no agreement: `null`, where `compare` says 1.0.
/// On a manual clock a paced run that is stopped at once has shown nothing.
#[test]
fn nothing_in_common_is_null() {
    let (clock, mut d) = on_manual_clock("nothing-in-common");
    let (id, _) = start(&mut d, json!({"sides": [{"model": "tiny-dense"}, {"model": "tiny-moe"}], "prompt": PROMPT, "max_tokens": 6, "seed": 5, "stop": "none", "pace": true}));
    let t0 = Instant::now();
    while ok(&mut d, "run_state", json!({"run_id": id, "tokens": false}))["sides"].as_array().unwrap().iter().any(|s| s["pending"] != 6) {
        assert!(t0.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(2));
    }
    // 30 ms: one token of the 40 tok/s side, none of the 30 tok/s side
    assert_eq!(clock.advance(Duration::from_millis(30)), 1);
    let s = ok(&mut d, "run_state", json!({"run_id": id, "compare": true}));
    assert_eq!(s["compare"]["agreement"], json!([[null, null], [null, 1.0]]));
    assert_eq!((s["compare"]["pair"]["common"].as_u64(), s["compare"]["pair"]["same_tokens"].as_u64(), &s["compare"]["pair"]["first_difference"], s["compare"]["pair"]["rows"].as_array().map(|r| r.len())), (Some(0), Some(0), &Value::Null, Some(1)));
    assert!(s["compare"]["pair"]["rows"][0].get("a").is_none() && s["compare"]["pair"]["rows"][0].get("delta").is_none() && s["compare"]["pair"]["rows"][0]["b"].is_object());
    assert_eq!((s["compare"]["summary"][0]["n"].as_u64(), s["compare"]["summary"][0]["mean_logprob"].as_f64(), s["compare"]["summary"][0]["ppl"].as_f64(), &s["compare"]["summary"][1]["differs_at"]), (Some(0), Some(0.0), Some(1.0), &Value::Null));
    // a winner needs every side ended
    let ledger = d.dir().join("ledger").to_str().unwrap().to_string();
    assert!(matches!(d.call("run_flag", json!({"run_id": id, "winner": 1, "ledger": ledger})), Outcome::Failed(m) if m.contains("still running")));
    ok(&mut d, "run_close", json!({"run_id": id}));
}

// ---- stop, flag --------------------------------------------------------------------------------

/// `run_stop` keeps what was shown: the state says `stopped` with exactly the tokens the
/// stream carried, and the run can still be read and flagged.
fn a_stopped_run_keeps_what_was_shown(d: &mut dyn Door) {
    let ledger = d.dir().join("ledger").to_str().unwrap().to_string();
    let (id, _) = start(d, json!({"sides": [{"model": "tiny-dense"}, {"model": "tiny-moe", "variant": {"quant": "fp32"}}], "prompt": PROMPT, "max_tokens": 100, "seed": 9, "stop": "none", "pace": true}));
    let before = stream(d, &id, &|e| e.kind == "token" && e.data["side"] == 0 && e.data["index"] == 2);
    // it cannot be flagged while it runs
    assert!(matches!(d.call("run_flag", json!({"run_id": id, "label": "good", "ledger": ledger})), Outcome::Failed(m) if m.contains("still running")), "{}", d.name());
    let stopped = ok(d, "run_stop", json!({"run_id": id}));
    assert_eq!((stopped["state"].as_str(), stopped["schema"].as_str()), (Some("stopped"), Some("lain-eval/run_stop/v1")));
    // the whole stream: what the state keeps of each side is what was published for it
    let all: Vec<Event> = before.into_iter().chain(stream(d, &id, &ended)).collect();
    for side in 0..2usize {
        let published: Vec<Value> = all.iter().filter(|e| e.kind == "token" && e.data["side"] == side).map(|e| { let mut t = e.data.clone(); for k in ["side", "index", "gen_seconds", "mac_tps", "pending"] { t.as_object_mut().unwrap().remove(k); } t }).collect();
        let s = &stopped["sides"][side];
        assert_eq!(s["tokens"], Value::Array(published.clone()), "{} side {side}", d.name());
        assert_eq!((s["generated"].as_u64(), s["pending"].as_u64(), s["stop_reason"].as_str()), (Some(published.len() as u64), Some(0), Some("stopped")), "{} side {side}", d.name());
        assert!(published.len() < 100, "{}: side {side} was stopped before its end", d.name());
        let done = all.iter().find(|e| e.kind == "done" && e.data["side"] == side).expect("each side is done");
        assert_eq!((done.data["reason"].as_str(), done.data["generated"].as_u64()), (Some("stopped"), Some(published.len() as u64)));
    }
    assert!(stopped["sides"][0]["generated"].as_u64().unwrap() >= 3);
    assert_eq!(all.last().map(|e| (e.kind, e.data["state"].as_str())), Some(("state", Some("stopped"))));
    // what the terminal UI's worker samples for those sides: the shown tokens are its first
    let (prompt, mut panes) = tui_start(PROMPT, 2);
    let mut params = tui_params(0.7, 0.9, 100, 9);
    params.stop = Vec::new();
    tui_worker(&[("tiny-dense", QuantMode::N64, None), ("tiny-moe", QuantMode::FP32, Some(2))], &prompt, &params, &mut panes);
    for side in 0..2 {
        let n = stopped["sides"][side]["generated"].as_u64().unwrap() as usize;
        assert_eq!(stopped["sides"][side]["tokens"], Value::Array(pane_tokens(&panes[side])[..n].to_vec()), "{} side {side}", d.name());
    }
    // stopping again changes nothing, and neither does time
    std::thread::sleep(Duration::from_millis(80));
    let again = ok(d, "run_stop", json!({"run_id": id}));
    assert_eq!((&again["sides"], &again["state"]), (&stopped["sides"], &stopped["state"]), "{}", d.name());
    assert_eq!(ok(d, "run_state", json!({"run_id": id}))["sides"], stopped["sides"]);

    // it can be flagged: one side good or bad, with everything a record needs
    let n0 = stopped["sides"][0]["generated"].as_u64().unwrap() as usize;
    let bad = ok(d, "run_flag", json!({"run_id": id, "side": 0, "label": "bad", "tags": ["loop", "loop"], "note": "it loops", "rating": 2, "corrected_reply": "a second layer of reality", "ledger": ledger}));
    assert_eq!((bad["schema"].as_str(), bad["run_id"].as_str(), bad["flag_ids"].as_array().map(|a| a.len()), bad["report"]["records"].as_u64()), (Some("lain-eval/run_flag/v1"), Some(id.as_str()), Some(1), Some(1)), "{}: {bad}", d.name());
    assert_eq!((bad["report"]["flag"]["id"].as_str(), bad["report"]["flag"]["label"].as_str(), bad["report"]["flag"]["kind"].as_str(), &bad["report"]["flag"]["tags"]), (bad["flag_ids"][0].as_str(), Some("bad"), Some("generation"), &json!(["loop"])));
    assert_eq!(bad["report"]["flag"]["source"], d.origin(), "{}: the flag names the door it came through", d.name());
    let record = ok(d, "flags_get", json!({"ledger": ledger, "id": bad["flag_ids"][0]}))["report"].clone();
    let g = &record["generation"];
    assert_eq!((g["model"]["id"].as_str(), g["quant"].as_str(), g.get("top_k"), g["seed"].as_u64(), g["max_new"].as_u64(), g["stop"].as_str()), (Some("tiny-dense"), Some("N64-QAT"), None, Some(9), Some(100), Some("cancelled")), "{}: {record}", d.name());
    assert_eq!(ids_of(g["tokens"].as_array().unwrap()), panes[0].gen_ids()[..n0].iter().map(|i| *i as u64).collect::<Vec<_>>());
    assert_eq!(g["prompt_ids"].as_array().unwrap().iter().map(|i| i.as_u64().unwrap() as u32).collect::<Vec<_>>(), prompt);
    assert!(g["model"]["weights_sha256"].is_string() && g["model"]["tokenizer_sha256"].is_string());
    assert_eq!((record["corrected_reply"].as_str(), record["note"].as_str(), record["rating"].as_f64(), record["label"].as_str()), (Some("a second layer of reality"), Some("it loops"), Some(2.0), Some("bad")));
    // a winner: one record, one preference against each other side, the sides as records
    let won = ok(d, "run_flag", json!({"run_id": id, "winner": 1, "tags": ["picked"], "note": "better", "ledger": ledger}));
    let pick = ok(d, "flags_get", json!({"ledger": ledger, "id": won["flag_ids"][0]}))["report"].clone();
    assert_eq!((pick["kind"].as_str(), pick["arena"]["slots"].as_array().map(|s| s.len()), pick["arena"]["winner"].as_u64(), &pick["arena"]["preferences"], &pick["tags"], pick["note"].as_str()), (Some("arena"), Some(2), Some(1), &json!([{"chosen": 1, "rejected": 0}]), &json!(["picked"]), Some("better")), "{}: {pick}", d.name());
    assert_eq!((pick["arena"]["slots"][1]["quant"].as_str(), pick["arena"]["slots"][1]["top_k"].as_u64(), pick["arena"]["slots"][1]["model"]["id"].as_str()), (Some("FP32"), Some(2), Some("tiny-moe")));
    for side in 0..2 {
        let n = stopped["sides"][side]["generated"].as_u64().unwrap() as usize;
        assert_eq!(ids_of(pick["arena"]["slots"][side]["tokens"].as_array().unwrap()), panes[side].gen_ids()[..n].iter().map(|i| *i as u64).collect::<Vec<_>>(), "{} slot {side}", d.name());
    }
    // the run remembers what was flagged, and said so on its topic
    let state = ok(d, "run_state", json!({"run_id": id, "tokens": false}));
    assert_eq!(state["flags"], json!([{"side": 0, "label": "bad", "flag_id": bad["flag_ids"][0]}, {"winner": 1, "flag_id": won["flag_ids"][0]}]), "{}", d.name());
    assert_eq!((state["sides"][0].get("flagged"), state["sides"][1]["flagged"].as_str()), (None, Some("winner")));
    let flags = d.events(&[&bus::run_topic(&id)], &|e| e.kind == "flag" && e.data.get("winner").is_some());
    assert_eq!(flags.iter().filter(|e| e.kind == "flag").map(|e| e.data.clone()).collect::<Vec<_>>(), [json!({"side": 0, "label": "bad", "flag_ids": bad["flag_ids"]}), json!({"winner": 1, "flag_ids": won["flag_ids"]})], "{}", d.name());
    // what is wrong with a flag is a usage error and writes nothing
    for wrong in [
        json!({"run_id": id, "ledger": ledger}),
        json!({"run_id": id, "label": "good", "winner": 0, "ledger": ledger}),
        json!({"run_id": id, "label": "fine", "ledger": ledger}),
        json!({"run_id": id, "label": "good", "side": 2, "ledger": ledger}),
        json!({"run_id": id, "winner": 2, "ledger": ledger}),
        json!({"run_id": id, "winner": 0, "rating": 3, "ledger": ledger}),
        json!({"run_id": id, "label": "good", "ledger": " "}),
        json!({"run_id": id, "label": "good"}),
        json!({"run_id": id, "label": "good", "tags": [1], "ledger": ledger}),
    ] {
        assert!(matches!(d.call("run_flag", wrong.clone()), Outcome::BadArgs(_)), "{}: {wrong}", d.name());
    }
    assert_eq!(ok(d, "flags_list", json!({"ledger": ledger}))["report"]["records"], 2, "{}", d.name());
    // a winner needs two sides
    let (one, _) = start(d, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 3, "seed": 5}));
    finished(d, &one);
    assert!(matches!(d.call("run_flag", json!({"run_id": one, "winner": 0, "ledger": ledger})), Outcome::BadArgs(m) if m.contains("two sides")), "{}", d.name());
}

// ---- the runs of a client ----------------------------------------------------------------------

/// `run_state {}` lists the caller's runs, oldest first; `run_close` stops a run, says
/// `closed` on its topic and forgets it; `replace` closes the run a view showed before.
fn runs_are_listed_closed_and_replaced(d: &mut dyn Door) {
    let list = |d: &mut dyn Door| ok(d, "run_state", json!({}))["runs"].as_array().unwrap().iter().map(|r| (r["run_id"].as_str().unwrap().to_string(), r["state"].as_str().unwrap().to_string())).collect::<Vec<_>>();
    assert!(list(d).is_empty());
    let one = json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 4, "seed": 5});
    let (a, _) = start(d, one.clone());
    finished(d, &a);
    let (b, _) = start(d, json!({"sides": [{"model": "tiny-dense"}, {"model": "tiny-moe"}], "prompt": PROMPT, "max_tokens": 100, "seed": 5, "stop": "none", "pace": true}));
    assert_eq!(list(d), [(a.clone(), "finished".to_string()), (b.clone(), "running".to_string())], "{}", d.name());
    let listed = ok(d, "run_state", json!({}));
    assert_eq!(listed["runs"][1]["sides"], json!([{"side": 0, "model_id": "tiny-dense", "variant": {"quant": "n64", "top_k": null, "label": "N64-QAT"}}, {"side": 1, "model_id": "tiny-moe", "variant": {"quant": "n64", "top_k": 2, "label": "N64-QAT k=2"}}]));
    assert!(listed["runs"][0]["started_utc"].is_string() && listed["runs"][0].get("tokens").is_none());
    assert!(a.starts_with("run-") && b.starts_with("run-") && a != b);
    // closing the running one: stopped, closed, forgotten
    let closed = ok(d, "run_close", json!({"run_id": b}));
    assert_eq!((closed["run_id"].as_str(), closed["closed"].as_bool(), closed["schema"].as_str()), (Some(b.as_str()), Some(true), Some("lain-eval/run_close/v1")));
    let events = stream(d, &b, &|e| e.kind == "closed");
    let tail: Vec<&str> = events.iter().rev().take(4).map(|e| e.kind).collect();
    assert_eq!(tail, ["closed", "state", "done", "done"], "{}: a run that is closed while it runs is stopped first", d.name());
    assert_eq!(events[events.len() - 2].data["state"], "stopped");
    assert_eq!(list(d), [(a.clone(), "finished".to_string())], "{}", d.name());
    for op in ["run_state", "run_stop", "run_close"] {
        assert!(matches!(d.call(op, json!({"run_id": b})), Outcome::Failed(m) if m.contains("no run")), "{}: {op} of a closed run", d.name());
    }
    // replace: the run the view showed before goes, the new one comes
    let mut next = one.clone();
    next["replace"] = json!(a);
    let (c, _) = start(d, next.clone());
    assert_eq!(list(d).iter().map(|r| r.0.clone()).collect::<Vec<_>>(), [c.clone()], "{}", d.name());
    assert_eq!(stream(d, &a, &|e| e.kind == "closed").last().map(|e| e.kind), Some("closed"));
    // (a run that is gone already is nothing to close)
    let (e, _) = start(d, next);
    finished(d, &c);
    finished(d, &e);
    assert_eq!(list(d), [(c, "finished".to_string()), (e, "finished".to_string())], "{}", d.name());
}

/// The built-in prompts and those of the given files, with the token count a run of each
/// would feed; a file that cannot be read as prompts is a usage error naming it.
fn prompts_list_the_presets(d: &mut dyn Door) {
    let p = ok(d, "prompts", json!({}));
    let prompts = p["prompts"].as_array().unwrap();
    assert_eq!(prompts.iter().map(|x| (x["id"].as_str().unwrap(), x["category"].as_str().unwrap(), x["mode"].as_str().unwrap(), x["source"].as_str().unwrap())).collect::<Vec<_>>(), [("wired", "Prose", "complete", "eval_prompts.json"), ("memory", "Technical", "complete", "eval_prompts.json"), ("navi_chat", "Chat", "chat", "eval_prompts.json")], "{}", d.name());
    assert_eq!((p["files"].as_array().map(|f| f.len()), p["schema"].as_str()), (Some(0), Some("lain-eval/prompts/v1")));
    for x in prompts {
        assert_eq!(x["tokens"], ok(d, "tokenize", json!({"text": x["text"], "bos": true}))["count"], "{}: {}", d.name(), x["id"]);
    }
    // a preset is run as it is: the run feeds as many tokens as the list says
    let (id, started) = start(d, json!({"sides": [{"model": "tiny-dense"}], "prompt": prompts[2]["text"], "max_tokens": 2, "seed": 1}));
    assert_eq!(started["prompt_tokens"], prompts[2]["tokens"]);
    assert_eq!(finished(d, &id)["sides"][0]["prime"]["prompt_tokens"], prompts[2]["tokens"]);
    // files: one prompt a line, and a whole text
    let lines = d.dir().join("more.jsonl");
    std::fs::write(&lines, "{\"text\": \"The Wired is\", \"id\": \"w\", \"category\": \"Mine\"}\n\"Present day\"\n").unwrap();
    let text = d.dir().join("essay.txt");
    std::fs::write(&text, "Present day, present time.").unwrap();
    let both = ok(d, "prompts", json!({"builtin": false, "files": [lines.to_str().unwrap(), text.to_str().unwrap()]}));
    assert_eq!(both["prompts"].as_array().unwrap().iter().map(|x| (x["id"].as_str().unwrap(), x["category"].as_str().unwrap(), x["source"].as_str().unwrap())).collect::<Vec<_>>(), [("w", "Mine", "more.jsonl"), ("more:2", "Custom", "more.jsonl"), ("essay", "Custom", "essay.txt")], "{}", d.name());
    assert_eq!(both["files"], json!([{"path": lines.to_str().unwrap(), "prompts": 2}, {"path": text.to_str().unwrap(), "prompts": 1}]));
    assert_eq!(ok(d, "prompts", json!({"files": [text.to_str().unwrap()]}))["prompts"].as_array().unwrap().len(), 4, "{}: with the built-in ones by default", d.name());
    assert_eq!(ok(d, "prompts", json!({"builtin": false}))["prompts"], json!([]));
    // what cannot be read as prompts
    let empty = d.dir().join("empty.jsonl");
    std::fs::write(&empty, "\n").unwrap();
    let table = d.dir().join("table.csv");
    std::fs::write(&table, "a,b\n").unwrap();
    for (file, why) in [(d.dir().join("nope.txt"), "nope.txt"), (empty, "no prompts"), (table, "unsupported")] {
        let file = file.to_str().unwrap().to_string();
        assert!(matches!(d.call("prompts", json!({"files": [file]})), Outcome::BadArgs(m) if m.contains(&file) && m.contains(why)), "{}: {file}", d.name());
    }
    assert!(matches!(d.call("prompts", json!({"file": "x"})), Outcome::BadArgs(_)));
}

run_tests! {
    a_run_streams_the_same_tokens => a_run_streams_the_same_tokens,
    pacing_follows_the_clock => pacing_follows_the_clock,
    retune_continues_from_what_was_shown => retune_continues_from_what_was_shown,
    the_plan_resolves_slots => the_plan_resolves_slots,
    comparison_figures => comparison_figures,
    a_stopped_run_keeps_what_was_shown => a_stopped_run_keeps_what_was_shown,
    runs_are_listed_closed_and_replaced => runs_are_listed_closed_and_replaced,
    prompts_list_the_presets => prompts_list_the_presets,
}

// ---- door against door -------------------------------------------------------------------------

/// The same calls through every door publish the same events in the same order and return
/// the same results: a run, its stop, its flag, its plan.
#[test]
fn a_run_is_the_same_through_every_door() {
    let mut all: Vec<Box<dyn Door>> = vec![Box::new(in_process("same")), Box::new(mcp("same"))];
    all.extend(common::door_web::open("same"));
    let mut seen: Vec<(String, Vec<Value>)> = Vec::new();
    for d in all.iter_mut() {
        let d = d.as_mut();
        let ledger = d.dir().join("ledger").to_str().unwrap().to_string();
        let mut out = Vec::new();
        let plan = ok(d, "run_plan", json!({"slots": [{"model": "tiny-moe"}, {"model": "tiny-moe"}, {"model": "tiny-dense", "quant": "fp32"}]}));
        // (what the guard would say is the machine's or the pinned policy's: not compared)
        out.push(json!([plan["slots"], plan["sides"], plan["run_sides"], plan["problems"]]));
        let (id, started) = start(d, json!({"sides": plan["run_sides"], "prompt": PROMPT, "max_tokens": 10, "seed": 3}));
        out.push(started);
        let events = stream(d, &id, &ended);
        out.push(json!(plain(d, &events)));
        for (op, args) in [
            ("run_state", json!({"run_id": id, "compare": {"a": 0, "b": 2}})),
            ("run_flag", json!({"run_id": id, "winner": 2, "ledger": ledger})),
            ("run_state", json!({})),
            ("run_stop", json!({"run_id": id})),
            ("run_retune", json!({"run_id": id, "pace": true})),
            ("run_close", json!({"run_id": id})),
            ("prompts", json!({})),
        ] {
            out.push(ok(d, op, args));
        }
        out.push(d.call("run_state", json!({"run_id": id})).to_json());
        let out: Vec<Value> = out.iter().map(|v| scrub(v, d.dir(), &d.client())).collect();
        seen.push((d.name().to_string(), out));
    }
    for (name, out) in &seen[1..] {
        for (i, (a, b)) in out.iter().zip(&seen[0].1).enumerate() {
            if let Some(diff) = doors::first_diff(a, b, "") {
                panic!("step {i}: {name} and {} differ: {diff}", seen[0].0);
            }
        }
    }
}

// ---- memory ------------------------------------------------------------------------------------

/// A run holds one session reservation per side while its worker runs, and gives them back
/// when it ends by itself, when it is stopped, when it is closed, when its client goes,
/// when every run of the context is closed (`RunTable::shutdown`) and when the context
/// itself goes: the governor's books return to where they were. So does a start that is
/// cancelled while it loads.
#[test]
fn a_run_gives_its_reservations_back() {
    let (_, governor) = roomy();
    let ctx = ctx_on(governor.clone(), None);
    let mut d = InProcess::on(ctx.clone(), Caller::tui("books"), doors::door_dir("in-process", "books"));
    // the models are loaded and stay in the context's cache: the books from here on
    for model in ["tiny-dense", "tiny-moe"] {
        ok(&mut d, "model_info", json!({"model": model}));
    }
    let base = governor.reserved_bytes();
    assert!(base > 0);
    let session = |model: &str| {
        let e = ctx.resolve(model).unwrap();
        resources::estimate_session(e.cfg.as_ref().unwrap(), e.cfg.as_ref().unwrap().seq_len).total_bytes
    };
    let both = session("tiny-dense") + session("tiny-moe");
    // the longest run the fixture models allow, so that the worker is still going when the
    // books are read right after the start (seen at least once in these rounds; what is
    // asserted every round is that everything comes back)
    let long = json!({"sides": [{"model": "tiny-dense"}, {"model": "tiny-moe"}], "prompt": PROMPT.repeat(8), "max_tokens": 100, "seed": 5, "stop": "none"});
    let mut held = 0;
    type End = (&'static str, fn(&mut InProcess, &Arc<Ctx>, &str));
    let ends: [End; 5] = [
        ("stopped", |d, _, id| {
            ok(d, "run_stop", json!({"run_id": id}));
        }),
        ("closed", |d, _, id| {
            ok(d, "run_close", json!({"run_id": id}));
        }),
        ("its client gone", |_, ctx, _| ctx.drop_client("books")),
        ("every run of the context closed", |_, ctx, _| {
            ctx.runs.shutdown();
        }),
        ("ended by itself", |d, _, id| {
            finished(d, id);
        }),
    ];
    for round in 0..40 {
        let (what, end) = ends[round % ends.len()];
        let (id, _) = start(&mut d, long.clone());
        let during = governor.reserved_bytes();
        assert!((base..=base + both).contains(&during), "{what}: the books hold the run's sessions and nothing else: {during} against {base}");
        held += (during == base + both) as usize;
        end(&mut d, &ctx, &id);
        assert_eq!(governor.reserved_bytes(), base, "round {round}, {what}: the books are where they were");
        assert_eq!(ok(&mut d, "models_loaded", json!({}))["models"].as_array().unwrap().iter().map(|m| m["users"].as_u64().unwrap()).sum::<u64>(), 0, "{what}: nobody holds a model");
        assert_eq!(ctx.runs.len(), if matches!(what, "stopped" | "ended by itself") { 1 } else { 0 }, "{what}");
        ctx.runs.shutdown();
    }
    assert!(held >= 1, "in none of 40 rounds was the worker still going when the books were read");
    // a start that is cancelled before its models are in: no run, nothing held (the call is
    // on the bus from the moment it is opened, so the cancel finds it before it runs)
    let call = ctx.open_call(&d.caller, "to-cancel", "run_start").unwrap();
    assert!(ctx.bus.cancel("to-cancel"));
    assert_eq!(Outcome::of(call.run(long.clone())), Outcome::Cancelled);
    assert_eq!((ctx.runs.len(), governor.reserved_bytes()), (0, base), "a cancelled start leaves no run and no reservation");
    let seen: Vec<Event> = ctx.bus.subscribe(Some(0), &[bus::call_topic("to-cancel")]).next_all();
    assert_eq!(seen.last().map(|e| (e.kind, e.data["error"]["kind"].as_str())), Some(("finished", Some("cancelled"))));
    // a paced run: the worker is done long before the run is, and holds nothing meanwhile
    let (id, _) = start(&mut d, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 100, "seed": 5, "stop": "none", "pace": true}));
    stream(&mut d, &id, &|e| e.kind == "token" && e.data["index"] == 1);
    settles("a run that only shows what it sampled holds no session", || governor.reserved_bytes() == base);
    let showing = ok(&mut d, "run_state", json!({"run_id": id, "tokens": false}));
    assert_eq!(showing["state"], "running", "three seconds of tokens are still to be shown: {showing}");
    // retuned there, it asks for its session again, and gives it back again
    let r = ok(&mut d, "run_retune", json!({"run_id": id, "variant": {"quant": "fp32"}, "pace": false}));
    assert_eq!(r["continued"], true, "{r}");
    assert_eq!(finished(&mut d, &id)["sides"][0]["generated"], 100);
    assert_eq!(governor.reserved_bytes(), base);
    // the context goes with a run still showing: nothing outlives it
    let (_, _) = start(&mut d, json!({"sides": [{"model": "tiny-dense"}, {"model": "tiny-moe"}], "prompt": PROMPT, "max_tokens": 40, "seed": 5, "stop": "none", "pace": true}));
    let (_, _) = start(&mut d, long.clone());
    let topic = bus::run_topic(&ctx.runs.of_client("books")[0].run_id);
    let mut sub = ctx.bus.subscribe(Some(0), &[topic]);
    drop(d);
    assert_eq!(Arc::strong_count(&ctx), 1, "no worker and no hook holds the context");
    drop(ctx);
    assert_eq!(governor.reserved_bytes(), 0, "the context is gone, with its model cache and every reservation of a run");
    let mut last = None;
    while let Some(e) = sub.next(Duration::ZERO) {
        last = Some(e.kind);
    }
    assert_eq!(last, Some("closed"), "a run that goes with its context says so");
}

/// When the memory guard refuses a run, the cached models nobody holds are released and it
/// is tried once more (what the terminal UI did with its own handles); a refusal that
/// remains is the call's error and leaves nothing behind.
#[test]
fn a_refused_start_releases_idle_models_and_tries_once_more() {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 32 * GIB, 8));
    let governor = Governor::new(probe.clone(), GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() }, None);
    let ctx = ctx_on(governor.clone(), None);
    let mut d = InProcess::on(ctx.clone(), Caller::tui("retry"), doors::door_dir("in-process", "retry"));
    for model in ["tiny-dense", "tiny-moe"] {
        ok(&mut d, "model_info", json!({"model": model}));
    }
    let loaded = |d: &mut InProcess| ok(d, "models_loaded", json!({}))["models"].as_array().unwrap().iter().map(|m| m["model_id"].as_str().unwrap().to_string()).collect::<Vec<_>>();
    assert_eq!(loaded(&mut d).len(), 2);
    // the machine now has one byte less free than a session of tiny-dense needs
    let e = ctx.resolve("tiny-dense").unwrap();
    let session = resources::estimate_session(e.cfg.as_ref().unwrap(), e.cfg.as_ref().unwrap().seq_len).total_bytes;
    probe.update(|i| i.available_bytes = Some(session - 1));
    // an op that does not release anything is refused
    let args = json!({"model": "tiny-dense", "prompt": PROMPT, "max_tokens": 3, "seed": 1});
    assert!(matches!(d.call("generate", args), Outcome::Refused(_)), "the session does not fit as things are");
    assert_eq!(loaded(&mut d).len(), 2);
    // a run releases the idle models (their memory is credited) and fits
    let (id, _) = start(&mut d, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 3, "seed": 1}));
    assert_eq!(finished(&mut d, &id)["state"], "finished");
    assert_eq!(loaded(&mut d), ["tiny-dense"], "the idle model was released, the run's own loaded again");
    // on a machine with nothing free the refusal stands: no run, no session reserved, and
    // nobody holds a model (one that an attempt loaded stays in the cache, idle, as after
    // any refused op, and goes when it is asked to)
    probe.update(|i| i.available_bytes = Some(1000));
    let runs = ctx.runs.len();
    let Outcome::Refused(a) = d.call("run_start", json!({"sides": [{"model": "tiny-dense"}, {"model": "tiny-moe"}], "prompt": PROMPT})) else { panic!("refused") };
    assert!(a["shortfall_bytes"].as_u64().unwrap() > 0, "{a}");
    assert_eq!(ctx.runs.len(), runs);
    assert_eq!(ok(&mut d, "models_loaded", json!({}))["models"].as_array().unwrap().iter().map(|m| m["users"].as_u64().unwrap()).sum::<u64>(), 0);
    ctx.runs.shutdown();
    ctx.unload(None);
    assert_eq!(governor.reserved_bytes(), 0, "what was left was the idle cache");
}

/// Stops that race the worker: whenever the stop lands, the state keeps exactly what the
/// stream carried, the run is `stopped` or had `finished`, and the books are back.
#[test]
fn a_stop_at_any_moment_keeps_what_the_stream_carried() {
    let (_, governor) = roomy();
    let ctx = ctx_on(governor.clone(), None);
    let mut d = InProcess::on(ctx.clone(), Caller::tui("race"), doors::door_dir("in-process", "race"));
    ok(&mut d, "model_info", json!({"model": "tiny-dense"}));
    let base = governor.reserved_bytes();
    let (mut cut, mut whole) = (0, 0);
    for round in 0..60u64 {
        let (id, _) = start(&mut d, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 100, "seed": round, "stop": "none"}));
        // (later and later, so that the stop lands before, in and after the generation)
        std::thread::sleep(Duration::from_micros(round * 400));
        let stopped = ok(&mut d, "run_stop", json!({"run_id": id}));
        assert_eq!(governor.reserved_bytes(), base, "round {round}");
        let events = ctx.bus.subscribe(Some(0), &[bus::run_topic(&id)]).next_all();
        let tokens: Vec<u64> = events.iter().filter(|e| e.kind == "token").map(|e| e.data["id"].as_u64().unwrap()).collect();
        assert_eq!(ids_of(&side_tokens(&stopped, 0)), tokens, "round {round}");
        let state = stopped["state"].as_str().unwrap();
        assert_eq!(events.last().map(|e| (e.kind, e.data["state"].as_str())), Some(("state", Some(state))), "round {round}: nothing is published after the stop");
        match state {
            "stopped" => {
                assert!(tokens.len() < 100 && stopped["sides"][0]["stop_reason"] == "stopped", "round {round}");
                cut += 1;
            }
            "finished" => {
                assert!(tokens.len() == 100 && stopped["sides"][0]["stop_reason"] == "max tokens", "round {round}");
                whole += 1;
            }
            other => panic!("round {round}: {other}"),
        }
        assert_eq!(events.iter().filter(|e| e.kind == "done").count(), 1, "round {round}: one done for the side");
        ok(&mut d, "run_close", json!({"run_id": id}));
    }
    println!("a_stop_at_any_moment_keeps_what_the_stream_carried: {cut} stopped in mid-run, {whole} had finished");
    assert!(cut >= 1, "no stop of 60 landed before the end of a run");
}

// ---- the stream --------------------------------------------------------------------------------

/// A subscriber that falls behind the ring is told so with one `gap` event, the run is
/// never held up by it, and the state is the truth it reads again.
#[test]
fn a_subscriber_that_falls_behind_is_told() {
    let (clock, mut d) = on_manual_clock("gap");
    let gap = Duration::from_secs_f64(1.0 / 30.0);
    let (id, _) = start(&mut d, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 8, "seed": 5, "stop": "none", "pace": true}));
    let t0 = Instant::now();
    while ok(&mut d, "run_state", json!({"run_id": id, "tokens": false}))["sides"][0]["pending"] != 8 {
        assert!(t0.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(2));
    }
    let mut sub = d.ctx.bus.subscribe(Some(0), &[bus::run_topic(&id)]);
    assert_eq!(clock.advance(gap * 2), 2);
    let mut mirror: Vec<u64> = Vec::new();
    while let Some(e) = sub.next(Duration::ZERO) {
        if e.kind == "token" {
            mirror.push(e.data["id"].as_u64().unwrap());
        }
    }
    assert_eq!(mirror.len(), 2);
    // the subscriber stops reading; two more tokens are shown, and the stream moves on by
    // more events than the ring keeps
    assert_eq!(clock.advance(gap * 2), 2);
    for i in 0..bus::RING {
        d.ctx.bus.publish("noise", "x", json!(i));
    }
    assert_eq!(clock.advance(gap * 4), 5, "the run goes on: nobody waits for a subscriber");
    let truth = finished(&mut d, &id);
    assert_eq!((truth["state"].as_str(), truth["sides"][0]["generated"].as_u64()), (Some("finished"), Some(8)));
    // it is told once, and then gets what the ring still holds
    let first = sub.next(Duration::ZERO).expect("the gap");
    assert!(first.is_gap(), "{first:?}");
    assert!(first.data["to"].as_u64().unwrap() - first.data["from"].as_u64().unwrap() + 1 >= 4, "{}", first.data);
    while let Some(e) = sub.next(Duration::ZERO) {
        assert!(!e.is_gap(), "one gap");
        if e.kind == "token" {
            mirror.push(e.data["id"].as_u64().unwrap());
        }
    }
    assert_eq!(mirror.len(), 6, "tokens 2 and 3 scrolled out before they were read");
    // after a gap the state op is read again, and that is the whole run
    let all = ids_of(&side_tokens(&truth, 0));
    assert_eq!((&all[..2], &all[4..]), (&mirror[..2], &mirror[2..]));
}

// ---- clients -----------------------------------------------------------------------------------

/// A run belongs to the client of the call that started it: each client lists its own,
/// a flag names the door of the call that wrote it, a client that goes away takes its runs
/// with it and nobody else's, and a run cannot be replaced by another client.
#[test]
fn a_run_belongs_to_its_client() {
    let ctx = ctx_on(roomy().1, None);
    let mut tui = InProcess::on(ctx.clone(), Caller::tui("the-tui").in_scope("arena"), doors::door_dir("in-process", "clients-tui"));
    let mut web = InProcess::on(ctx.clone(), Caller::web("window-1"), doors::door_dir("in-process", "clients-web"));
    let args = json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 4, "seed": 5});
    let (a, _) = start(&mut tui, args.clone());
    let (b, _) = start(&mut web, args.clone());
    let (c, _) = start(&mut web, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 100, "seed": 5, "stop": "none", "pace": true}));
    let list = |d: &mut InProcess| ok(d, "run_state", json!({}))["runs"].as_array().unwrap().iter().map(|r| r["run_id"].as_str().unwrap().to_string()).collect::<Vec<_>>();
    assert_eq!((list(&mut tui), list(&mut web)), (vec![a.clone()], vec![b.clone(), c.clone()]));
    // a direct ops::run_op has no caller: its runs are nobody's client's
    let direct = ops::run_op(&ctx, "run_start", args.clone(), &JobCtl::new("t")).unwrap();
    let listed = ops::run_op(&ctx, "run_state", json!({}), &JobCtl::new("t")).unwrap();
    assert_eq!(listed["runs"].as_array().unwrap().iter().map(|r| r["run_id"].clone()).collect::<Vec<_>>(), [direct["run_id"].clone()]);
    assert_eq!(ctx.runs.of_client("").len(), 1);
    // a run is read by its id through any door, and flagged with the caller's own origin
    finished(&mut web, &a);
    finished(&mut tui, &b);
    let source = |d: &mut InProcess, id: &str| {
        let ledger = d.dir().join("ledger").to_str().unwrap().to_string();
        ok(d, "run_flag", json!({"run_id": id, "label": "good", "ledger": ledger}))["report"]["flag"]["source"].clone()
    };
    assert_eq!((source(&mut tui, &a), source(&mut web, &b), source(&mut tui, &b)), (json!("tui"), json!("web"), json!("tui")));
    let direct_id = direct["run_id"].as_str().unwrap().to_string();
    finished(&mut tui, &direct_id);
    let ledger = tui.dir().join("ledger").to_str().unwrap().to_string();
    assert_eq!(ops::run_op(&ctx, "run_flag", json!({"run_id": direct_id, "label": "bad", "ledger": ledger}), &JobCtl::new("t")).unwrap()["report"]["flag"]["source"], "ops");
    // one client cannot replace another's run
    let mut steal = args.clone();
    steal["replace"] = json!(a);
    assert!(matches!(web.call("run_start", steal), Outcome::BadArgs(m) if m.contains("another client")));
    // the window goes: its runs are closed (the running one stopped), the others stay
    ctx.drop_client("window-1");
    assert_eq!((list(&mut tui), list(&mut web)), (vec![a.clone()], Vec::<String>::new()));
    for id in [&b, &c] {
        let events = ctx.bus.subscribe(Some(0), &[bus::run_topic(id)]).next_all();
        assert_eq!(events.last().map(|e| e.kind), Some("closed"), "{id}");
        assert!(matches!(tui.call("run_state", json!({"run_id": id})), Outcome::Failed(m) if m.contains("no run")));
    }
    assert_eq!(ctx.bus.subscribe(Some(0), &[bus::run_topic(&c)]).next_all().iter().filter(|e| e.kind == "state").last().map(|e| e.data["state"].clone()), Some(json!("stopped")));
    assert_eq!((ctx.runs.len(), ok(&mut tui, "run_state", json!({"run_id": a}))["state"].as_str()), (2, Some("finished")));
    // the scope of the caller is the scope of the run's reservations
    let (again, _) = start(&mut tui, json!({"sides": [{"model": "tiny-dense"}], "prompt": PROMPT, "max_tokens": 3, "seed": 5}));
    finished(&mut tui, &again);
}

// ---- adapters ----------------------------------------------------------------------------------

/// A side under a Cart-LoRA adapter samples what `generate` samples under it, says so in
/// its state, and a flag on it carries the adapter, so that it does not pass for the base
/// model's output.
fn a_side_runs_under_an_adapter(d: &mut dyn Door) {
    let adapter = format!("{}/tests/fixtures/lora/tiny__tiny-l1.fp32.lnlr", env!("CARGO_MANIFEST_DIR"));
    let ledger = d.dir().join("ledger").to_str().unwrap().to_string();
    let (id, _) = start(d, json!({"sides": [{"model": "tiny-dense", "adapter": adapter, "adapter_scale": 1.5}, {"model": "tiny-dense", "adapter": null}], "prompt": PROMPT, "max_tokens": 8, "seed": 5}));
    let state = finished(d, &id);
    assert_eq!(state["state"], "finished", "{}: {state}", d.name());
    let under = ok(d, "generate", json!({"model": "tiny-dense", "prompt": PROMPT, "max_tokens": 8, "seed": 5, "per_token": true, "adapter": adapter, "adapter_scale": 1.5}));
    let base = ok(d, "generate", json!({"model": "tiny-dense", "prompt": PROMPT, "max_tokens": 8, "seed": 5, "per_token": true}));
    assert_eq!(ids_of(&side_tokens(&state, 0)), ids_of(under["tokens"].as_array().unwrap()), "{}", d.name());
    assert_eq!(ids_of(&side_tokens(&state, 1)), ids_of(base["tokens"].as_array().unwrap()), "{}", d.name());
    assert_eq!(side_tokens(&state, 0)[0]["logprob"], under["tokens"][0]["logprob"]);
    assert_eq!((&state["sides"][0]["adapter"]["name"], &state["sides"][0]["adapter"]["scale"], state["sides"][1].get("adapter")), (&under["adapter"]["name"], &under["adapter"]["scale"], None), "{}", d.name());
    let flagged = ok(d, "run_flag", json!({"run_id": id, "side": 0, "label": "good", "ledger": ledger}));
    let record = ok(d, "flags_get", json!({"ledger": ledger, "id": flagged["flag_ids"][0]}))["report"].clone();
    assert_eq!(record["generation"]["adapter"]["name"], under["adapter"]["name"], "{}: {record}", d.name());
    // an adapter that does not fit the model starts nothing
    assert!(!d.call("run_start", json!({"sides": [{"model": "tiny-moe", "adapter": adapter}], "prompt": PROMPT})).is_ok(), "{}", d.name());
    assert_eq!(ok(d, "run_state", json!({}))["runs"].as_array().unwrap().len(), 1);
}

run_tests! {
    a_side_runs_under_an_adapter => a_side_runs_under_an_adapter,
}
