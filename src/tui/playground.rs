//! The playground view, and the pieces the other views borrow from it: the model list in
//! its column (`draw_sidebar`, also the arena's), the one-line text box (`draw_input`, also
//! the eval view's file box) and the prompt box (`draw_prompt`, also the arena's).
//!
//! The view is two columns, and three from 160: the model list and its detail
//! (`models_panel`), the work column (the output under its title row, a stats row, the
//! prompt under its header rule), and the inspector (`inspector`). Every rectangle handed
//! to a function of this file is a column of the page: its first cell is the caret column,
//! text starts two cells right of it, and its last cell is the gutter of the scrollbar.
//!
//! A run of the playground or of the arena is a run of the core (`run_start`): the view
//! calls the bus and its panes show what the bus sends. The first part of this file is
//! that: the panes, the calls, and the events of `run:<run_id>`.

use super::client::Reply;
use super::mouse::{Hit, InputBox, Scroll, Tip};
use super::theme::{self, fg, on, Role};
use super::ui::{fit, wrap_words};
use super::{glyph, inspector, models_panel, ui, widgets, App, Cols, Focus, JobKind, LineEdit, View};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use serde_json::{json, Value};
use tachibana::bus::{self, Event};
use tachibana::resources::OVERRIDE_FIELD;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

// ---- the run: what the panes of the playground and the arena hold, and how they get it ----

/// What the bus says of one generated token (`token`'s `id`, `logprob`, `entropy`, `rank`:
/// the model's own T=1 distribution), kept as it came: two tokens are the same when the
/// bus said the same of them.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TokenStat {
    pub id: u32,
    /// ln p(token), nats.
    pub logprob: f32,
    /// Entropy of the next-token distribution, nats.
    pub entropy: f32,
    /// Rank of the token in the distribution (0 = argmax).
    pub rank: u32,
}

/// Why a side stopped, as the view holds it. The bus says it in words (`done.reason`,
/// `run_state`'s `sides[].done`): `label` is those words, and `stop_reason` reads them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    StopToken,
    MaxTokens,
    ContextFull,
    Cancelled,
}

impl StopReason {
    pub fn label(&self) -> &'static str {
        match self {
            StopReason::StopToken => "stop token",
            StopReason::MaxTokens => "max tokens",
            StopReason::ContextFull => "context full",
            StopReason::Cancelled => "stopped",
        }
    }
}

/// A piece of streamed output.
pub struct Tok {
    pub text: String,
    pub stat: TokenStat,
    pub special: bool,
    /// Not a model token: a marker for a live setting change (`[N64-QAT]`, `[k=2]`).
    pub marker: bool,
}

/// One output pane: what the view was sent about one side of a run.
pub struct Pane {
    pub title: String,
    /// The variant the side runs as, as the title says it: `N64-QAT · k=4`.
    pub sub: String,
    /// The prompt as fed, split into (text, is_special).
    pub prefix: Vec<(String, bool)>,
    pub toks: Vec<Tok>,
    /// Tokens the core has sampled and not shown yet (`run_state`'s `pending`): what an
    /// N64-paced run is ahead of its pane by.
    pub queued: usize,
    pub n64_tps: Option<f64>,
    pub mac_tps: f64,
    pub prime: Option<(usize, f64, usize)>,
    pub done: Option<StopReason>,
    /// Lines scrolled up from the bottom.
    pub scroll_back: usize,
    pub active: bool,
    /// ID of the model this pane is running.
    pub model_id: String,
    /// What the side ran as, once the core has said so: the precision as a title says it
    /// and the MoE top-k.
    pub ran: Option<(String, Option<usize>)>,
    /// The seed of the run, once it is known (the core draws a random one).
    pub seed: Option<u64>,
    /// `good` / `bad` (playground) or `winner` (arena) once flagged.
    pub flagged: Option<&'static str>,
}

impl Pane {
    pub(super) fn empty() -> Self {
        Self {
            title: String::new(),
            sub: String::new(),
            prefix: Vec::new(),
            toks: Vec::new(),
            queued: 0,
            n64_tps: None,
            mac_tps: 0.0,
            prime: None,
            done: None,
            scroll_back: 0,
            active: false,
            model_id: String::new(),
            ran: None,
            seed: None,
            flagged: None,
        }
    }
    /// How many of `toks` are on screen: all of them. The core paces a run, so a pane is
    /// only ever sent a token when it is time to show it.
    pub fn shown(&self) -> usize {
        self.toks.len()
    }
    pub fn gen_count(&self) -> usize {
        self.toks.iter().filter(|t| !t.marker).count()
    }
    /// The tokens of the output so far: the ones on screen and the ones still waiting to
    /// be shown.
    pub fn sampled(&self) -> usize {
        self.gen_count() + self.queued
    }
    /// One more piece, on screen at once.
    fn push(&mut self, t: Tok) {
        self.toks.push(t);
    }

    /// The variant a side runs as (`{quant, top_k, label}` of the bus), into the pane.
    pub(super) fn set_variant(&mut self, variant: &Value) {
        let (quant, k) = variant_parts(variant);
        self.sub = match k {
            Some(k) => format!("{quant} · k={k}"),
            None => quant.clone(),
        };
        self.ran = Some((quant, k));
    }
}

/// A variant of the bus (`{quant, top_k, label}`, the label being `N64-QAT k=4`) as the
/// precision in words and the MoE top-k.
pub(super) fn variant_parts(variant: &Value) -> (String, Option<usize>) {
    let label = variant["label"].as_str().unwrap_or_default();
    (label.split(" k=").next().unwrap_or(label).to_string(), variant["top_k"].as_u64().map(|k| k as usize))
}

/// A stop reason from the words the bus says it in (`StopReason::label`).
fn stop_reason(words: &str) -> Option<StopReason> {
    [StopReason::StopToken, StopReason::MaxTokens, StopReason::ContextFull, StopReason::Cancelled].into_iter().find(|r| r.label() == words)
}

/// A token as the bus sends it (`{id, piece, special, logprob, entropy, rank}`), or the
/// mark of a retune (`{marker}`).
fn tok_of(v: &Value) -> Tok {
    if let Some(mark) = v["marker"].as_str() {
        return marker_tok(mark);
    }
    let stat = TokenStat { id: v["id"].as_u64().unwrap_or(0) as u32, logprob: v["logprob"].as_f64().unwrap_or(0.0) as f32, entropy: v["entropy"].as_f64().unwrap_or(0.0) as f32, rank: v["rank"].as_u64().unwrap_or(0) as u32 };
    Tok { text: v["piece"].as_str().unwrap_or_default().to_string(), stat, special: v["special"].as_bool().unwrap_or(false), marker: false }
}

fn marker_tok(text: &str) -> Tok {
    Tok { text: text.to_string(), stat: TokenStat::default(), special: true, marker: true }
}

/// The prompt as it was fed (`[{text, special}]`).
fn prefix_of(v: &Value) -> Vec<(String, bool)> {
    v.as_array().map(|a| a.iter().map(|p| (p["text"].as_str().unwrap_or_default().to_string(), p["special"].as_bool().unwrap_or(false))).collect()).unwrap_or_default()
}

impl App {
    /// SEAM (the shell calls it for every event of the bus, once per pass of the event
    /// loop). The view's own are the events of the run its panes show (`run:<run_id>`)
    /// and, while a start is still loading, the `loading` of that call. True when it
    /// changed what the view shows: the frame is then drawn again.
    pub(super) fn run_event(&mut self, ev: &Event) -> bool {
        if let Some(call) = self.arena_ui.call.as_deref() {
            if ev.kind == "loading" && ev.topic == bus::call_topic(call) {
                if let Some(id) = ev.data["model_id"].as_str() {
                    self.run_progress(format!("loading {id} …"));
                }
                return true;
            }
        }
        if !self.arena_ui.live {
            return false;
        }
        let Some(run) = self.arena_ui.run.clone() else { return false };
        if ev.is_gap() {
            // events were lost: the run itself says what the panes hold
            self.run_sync();
            return true;
        }
        // (an event at or before the floor is in what `run_sync` read)
        if ev.seq <= self.arena_ui.floor || ev.topic != bus::run_topic(&run) {
            return false;
        }
        let d = &ev.data;
        let side = d["side"].as_u64().unwrap_or(0) as usize;
        match ev.kind {
            "primed" => {
                let Some(p) = self.panes.get_mut(side) else { return false };
                p.prefix = prefix_of(&d["prefix"]);
                p.prime = Some((d["prompt_tokens"].as_u64().unwrap_or(0) as usize, d["seconds"].as_f64().unwrap_or(0.0), d["dropped"].as_u64().unwrap_or(0) as usize));
            }
            "token" => {
                let Some(p) = self.panes.get_mut(side) else { return false };
                // `index` counts the side's tokens from the start of the run
                match (d["index"].as_u64().unwrap_or(0) as usize).cmp(&p.gen_count()) {
                    std::cmp::Ordering::Less => return false,
                    std::cmp::Ordering::Greater => {
                        self.run_sync();
                        return true;
                    }
                    std::cmp::Ordering::Equal => {
                        p.push(tok_of(d));
                        p.mac_tps = d["mac_tps"].as_f64().unwrap_or(p.mac_tps);
                        // (how far a paced run is ahead of its pane now: `pace_tick`)
                        self.arena_ui.shown = true;
                    }
                }
            }
            "marker" => {
                let Some(p) = self.panes.get_mut(side) else { return false };
                let text = d["text"].as_str().unwrap_or_default();
                if p.toks.last().is_some_and(|t| t.marker && t.text == text) {
                    return false;
                }
                // the core has dropped what it had not shown: nothing of it was ever sent
                p.push(marker_tok(text));
                p.set_variant(&d["variant"]);
                p.flagged = None;
                p.done = None;
                p.queued = 0;
            }
            "done" => {
                let Some(p) = self.panes.get_mut(side) else { return false };
                p.done = d["reason"].as_str().and_then(stop_reason);
                p.queued = 0;
            }
            "state" => match d["state"].as_str() {
                Some("running") | None => return false,
                Some(state) => self.run_ended(state, d["error"].as_str()),
            },
            _ => return false,
        }
        true
    }

    /// SEAM (the shell calls it with the answer of a call this view made with
    /// `self.client.spawn`): the answer of `run_start`. The run is going: its id is the
    /// topic of its events. A refusal of the memory guard opens the dialog.
    pub(super) fn run_reply(&mut self, reply: Reply) {
        if self.arena_ui.call.as_deref() != Some(reply.call_id.as_str()) {
            // the answer of a start that was given up (stopped before it answered, or
            // superseded by the next one): a run it made all the same is closed
            if let Some(run) = reply.result.as_ref().ok().and_then(|v| v["run_id"].as_str()) {
                let _ = self.client.call(None, "run_close", json!({"run_id": run}));
            }
            return;
        }
        self.arena_ui.call = None;
        let mine = matches!(self.job.as_ref().map(|j| j.kind), Some(JobKind::Playground | JobKind::Arena));
        match reply.result {
            Ok(v) => {
                // (the run the panes showed before went with this start: `replace`)
                self.arena_ui.replaced = None;
                self.arena_ui.run = v["run_id"].as_str().map(String::from);
                self.arena_ui.live = true;
                // the seed the run has: the core drew it where the view asked for a random
                // one, so the run can be repeated by switching to fixed
                if let Some(seed) = v["seed"].as_u64() {
                    self.seed = seed;
                }
                self.run_progress("generating".into());
                // what the run said before its id was known
                self.run_sync();
            }
            Err(e) => {
                self.run_drop_replaced();
                let arena = self.job.as_ref().map(|j| j.kind) == Some(JobKind::Arena);
                if mine {
                    self.job = None;
                }
                for p in self.panes.iter_mut().filter(|p| p.active && p.done.is_none()) {
                    p.done = Some(StopReason::Cancelled);
                }
                match bus::error_kind(&e) {
                    // nothing was started: the dialog, with the governor's numbers
                    "resource_refused" => {
                        let a = bus::error_json(&e)["assessment"].clone();
                        self.mem_refused(arena, json!({"error": "resource_refused", "message": a["message"], "assessment": a}));
                    }
                    "cancelled" => {}
                    _ => self.status = format!("failed: {e:#}"),
                }
            }
        }
    }

    /// SEAM (the shell calls it when this view's job is taken off before it ended: stopped
    /// by the user, or superseded). A start that has not answered is cancelled; a run that
    /// is going is stopped, and the panes keep what `run_stop` says was shown.
    pub(super) fn run_halt(&mut self) {
        if let Some(call) = self.arena_ui.call.take() {
            self.client.cancel(&call);
            self.run_drop_replaced();
        }
        if !std::mem::take(&mut self.arena_ui.live) {
            return;
        }
        let Some(run) = self.arena_ui.run.clone() else { return };
        if let Ok(v) = self.client.call(None, "run_stop", json!({"run_id": run})) {
            self.run_fill(&v);
        }
    }

    /// SEAM (the shell calls it on every tick). The core paces a run. What is left here:
    /// a run that is going is told when the pace control was switched, and while it is
    /// paced the panes ask how far it is ahead of them (the `7/64 tokens` of a pane's
    /// foot), once per pass in which a token was shown.
    pub(super) fn pace_tick(&mut self) {
        let shown = std::mem::take(&mut self.arena_ui.shown);
        if !self.arena_ui.live {
            return;
        }
        let Some(run) = self.arena_ui.run.clone() else { return };
        if self.arena_ui.paced != self.n64_pace {
            self.arena_ui.paced = self.n64_pace;
            let _ = self.client.call(None, "run_retune", json!({"run_id": run, "pace": self.n64_pace}));
        }
        if shown && self.arena_ui.paced {
            if let Ok(v) = self.client.call(None, "run_state", json!({"run_id": run, "tokens": false})) {
                for (p, s) in self.panes.iter_mut().zip(v["sides"].as_array().into_iter().flatten()) {
                    p.queued = if p.done.is_some() { 0 } else { s["pending"].as_u64().unwrap_or(0) as usize };
                }
            }
        }
    }

    /// A progress line of the run (`loading …`, `generating`). A warning of the memory
    /// guard that was raised in this run outlasts it.
    pub(super) fn run_progress(&mut self, line: String) {
        let job = self.job.as_ref().map(|j| j.id);
        let warned = self.mem_notice.as_ref().map(|(shown, of)| *shown == self.status && *of == job).unwrap_or(false);
        if !warned {
            self.status = line;
        }
    }

    /// The run has ended (`finished`, `stopped` or `failed`): the run button says Run again.
    fn run_ended(&mut self, state: &str, error: Option<&str>) {
        self.arena_ui.live = false;
        let kind = self.job.as_ref().map(|j| j.kind);
        if matches!(kind, Some(JobKind::Playground | JobKind::Arena)) {
            self.job = None;
        }
        if state == "failed" {
            for p in self.panes.iter_mut().filter(|p| p.active && p.done.is_none()) {
                p.done = Some(StopReason::Cancelled);
            }
            self.status = format!("failed: {}", error.unwrap_or("the run failed"));
            return;
        }
        self.status = match kind {
            Some(JobKind::Arena) => "arena run finished".into(),
            _ => format!("finished: {}", self.panes.first().and_then(|p| p.done).unwrap_or(StopReason::Cancelled).label()),
        };
    }

    /// Reads the run the panes show (`run_state`) and makes them what it says: when its id
    /// has just become known, and after events were lost. An event published before this
    /// read is in it; `floor` is where the stream goes on.
    fn run_sync(&mut self) {
        let Some(run) = self.arena_ui.run.clone() else { return };
        let floor = self.ctx.bus.last_seq();
        match self.client.call(None, "run_state", json!({"run_id": run})) {
            Ok(v) => {
                self.arena_ui.floor = floor;
                self.run_fill(&v);
                match v["state"].as_str() {
                    Some("running") | None => {}
                    Some(state) => self.run_ended(state, v["error"].as_str()),
                }
            }
            // (the run is gone: somebody closed it)
            Err(e) => self.run_ended("failed", Some(&format!("{e:#}"))),
        }
    }

    /// The panes as a state of the run has them (`run_state`, `run_stop`).
    fn run_fill(&mut self, state: &Value) {
        let seed = state["seed"].as_u64();
        for (p, s) in self.panes.iter_mut().zip(state["sides"].as_array().into_iter().flatten()) {
            p.prefix = prefix_of(&s["prefix"]);
            p.toks = s["tokens"].as_array().map(|t| t.iter().map(tok_of).collect()).unwrap_or_default();
            p.queued = s["pending"].as_u64().unwrap_or(0) as usize;
            p.mac_tps = s["mac_tps"].as_f64().unwrap_or(0.0);
            p.n64_tps = s["n64_tps"].as_f64();
            p.prime = s["prime"].as_object().map(|pr| (pr["prompt_tokens"].as_u64().unwrap_or(0) as usize, pr["ms"].as_f64().unwrap_or(0.0) / 1e3, pr["dropped"].as_u64().unwrap_or(0) as usize));
            p.done = s["stop_reason"].as_str().and_then(stop_reason);
            p.set_variant(&s["variant"]);
            p.seed = seed;
            p.flagged = match s["flagged"].as_str() {
                Some("good") => Some("good"),
                Some("bad") => Some("bad"),
                Some("winner") => Some("winner"),
                _ => None,
            };
        }
    }

    /// The run the panes showed before a start that did not come to pass (given up, refused
    /// or failed): the start would have closed it (`replace`), so the view does. One that
    /// the start did close is nothing to close.
    fn run_drop_replaced(&mut self) {
        if let Some(old) = self.arena_ui.replaced.take() {
            let _ = self.client.call(None, "run_close", json!({"run_id": old}));
        }
    }

    /// The run the panes showed is over for the view (its panes were blanked): the core
    /// forgets it too.
    pub(super) fn run_forget(&mut self) {
        self.arena_ui.live = false;
        if let Some(run) = self.arena_ui.run.take() {
            let _ = self.client.call(None, "run_close", json!({"run_id": run}));
        }
    }

    /// What a slot left on auto resolves to in a plan: the precision and the top-k of the
    /// strip (`run_plan`'s `defaults`).
    pub(super) fn plan_defaults(&self) -> Value {
        let mut d = json!({"quant": if self.qat { "n64" } else { "fp32" }});
        if let Some(k) = self.k_override {
            d["top_k"] = json!(k);
        }
        d
    }

    /// Starts the run the panes were just set up for: `sides` as `run_plan` resolved them
    /// (`run_sides`), the prompt and the sampling values of the controls, under the
    /// memory-guard scope `scope`. `force` is one "run anyway" of the memory dialog. The
    /// call loads the models, so it runs on a thread of its own: `run_reply` has its answer.
    pub(super) fn run_begin(&mut self, kind: JobKind, scope: Option<&str>, sides: Value, force: bool) {
        self.new_job(kind);
        let mut args = json!({"sides": sides, "prompt": self.input.text, "temperature": self.temperature, "top_p": self.top_p, "max_tokens": self.max_tokens, "pace": self.n64_pace});
        // a random seed is the core's to draw: its answer says which
        if !self.seed_random[self.view_idx()] {
            args["seed"] = json!(self.seed);
        }
        // the run the panes showed before goes first: its models are free for this one
        self.arena_ui.live = false;
        self.arena_ui.replaced = self.arena_ui.run.take();
        if let Some(old) = &self.arena_ui.replaced {
            args["replace"] = json!(old);
        }
        if force {
            args[OVERRIDE_FIELD] = json!("off");
        }
        self.arena_ui.paced = self.n64_pace;
        let owner = if kind == JobKind::Arena { View::Arena } else { View::Playground };
        self.arena_ui.call = Some(self.client.spawn(Some(owner), scope, "run_start", args));
    }

    pub(super) fn start_playground(&mut self) {
        let Some(id) = self.selected().map(|e| e.id.clone()) else { return };
        self.cancel_job();
        // one slot, left on auto: the core resolves it as it resolves the arena's
        let plan = match self.client.call(None, "run_plan", json!({"slots": [{"model": id}], "defaults": self.plan_defaults()})) {
            Ok(plan) => plan,
            Err(e) => {
                self.status = format!("failed: {e:#}");
                return;
            }
        };
        if let Some(why) = plan["problems"][0]["message"].as_str() {
            self.status = why.to_string();
            return;
        }
        let side = &plan["sides"][0];
        let mut pane = Pane::empty();
        pane.title = side["display_name"].as_str().unwrap_or_default().to_string();
        pane.set_variant(&side["variant"]);
        pane.n64_tps = side["n64_tps"].as_f64();
        pane.active = true;
        pane.model_id = side["model_id"].as_str().unwrap_or(&id).to_string();
        pane.seed = (!self.seed_random[self.view_idx()]).then_some(self.seed);
        self.panes = vec![pane, Pane::empty()];
        self.arena_run = 0;
        // (as the loads of the view always were: past the check after "until exit")
        let force = std::mem::take(&mut self.mem_run_ok) || self.mem_exit_ok;
        self.run_begin(JobKind::Playground, None, plan["run_sides"].clone(), force);
    }

    /// `q` / `k` while the playground is streaming, or while an N64-paced run is still
    /// showing what it sampled: the run goes on from what is on screen under the new
    /// setting (`run_retune`). The core drops what it had not shown and says so with a
    /// `marker` event, which is where the pane gets the mark and its new variant.
    pub(super) fn live_retune(&mut self, marker: String) {
        if self.view != View::Playground || self.job.as_ref().map(|j| j.kind) != Some(JobKind::Playground) {
            return;
        }
        if self.arena_ui.call.is_some() {
            // the run has not started yet: it starts under the new setting
            self.start_playground();
            return;
        }
        let Some(run) = self.arena_ui.run.clone().filter(|_| self.arena_ui.live) else { return };
        // only what the key changed: the core makes the mark from the difference, and
        // what is left out stays as the run has it
        let variant = match marker.strip_prefix("k=").and_then(|k| k.parse::<u64>().ok()) {
            Some(k) => json!({"top_k": k}),
            None => json!({"quant": if self.qat { "n64" } else { "fp32" }}),
        };
        if let Err(e) = self.client.call(None, "run_retune", json!({"run_id": run, "variant": variant})) {
            self.status = format!("failed: {e:#}");
        }
    }
}

/// The action whose balloon the prompt opens.
const TIP_PROMPT: &str = "prompt.edit";
/// What the balloon of the output pane says.
const TIP_OUTPUT: &str = "playground.output";
/// The flag marks of a finished output.
const TIP_GOOD: &str = "flags.good";
const TIP_BAD: &str = "flags.bad";

/// SEAM (shell to view): the playground's one entry point. `body` is the whole body of the
/// frame; the view lays out its own columns in it (`Cols::of(body.width)`).
pub(super) fn draw(f: &mut Frame, app: &App, body: Rect) {
    let [pick, rest] = models_panel::draw_column(f, app, body);
    app.regions.borrow_mut().pane(pick, Focus::Normal);
    // from 160 columns the sampling values are labelled rows of a third column
    let third = Cols::of(body.width) == Cols::Three && rest.width >= inspector::WIDTH + 2 + 30;
    let work = if third {
        let rule = body.right() - inspector::WIDTH - 2;
        ui::column_rule(f, rule, body);
        inspector::draw(f, app, Rect { x: rule + 1, y: body.y, width: inspector::WIDTH, height: body.height });
        Rect { width: rule - rest.x, ..rest }
    } else {
        rest
    };
    draw_work(f, app, work);
}

/// The model list and its detail in the pick column `area`, which has the page's margin as
/// its first cell and the column rule on its last (`models_panel::draw_column` does the
/// same from the body). The arena draws its pick column with it.
pub(super) fn draw_sidebar(f: &mut Frame, app: &App, area: Rect) {
    if area.width < 3 {
        return;
    }
    ui::column_rule(f, area.right() - 1, area);
    models_panel::draw(f, app, Rect { x: area.x + 1, y: area.y, width: area.width - 2, height: area.height });
}

/// The work column: the output, and under it the prompt, which wraps to as many rows as it
/// needs, three at most. A body of fewer than 24 rows (a frame of fewer than 29) keeps the
/// prompt to one row, so the output has its fifteen rows at 80x24 whatever the prompt is.
fn draw_work(f: &mut Frame, app: &App, col: Rect) {
    if col.width < 6 || col.height < 2 {
        return;
    }
    let most = if col.height >= 24 { 3 } else { 1 };
    let rows = prompt_rows(app, col.width).clamp(1, most);
    let prompt_h = (rows + 1).min(col.height.saturating_sub(3)).max(1);
    let out = Rect { height: col.height - prompt_h, ..col };
    let prompt = Rect { y: out.bottom(), height: prompt_h, ..col };
    pane(f, app, 0, out, "Output", "Pick a model and press Run.", app.focus == Focus::Output);
    draw_prompt(f, app, prompt);
    let mut reg = app.regions.borrow_mut();
    reg.pane(out, Focus::Output);
    reg.pane(prompt, Focus::Prompt);
}

/// The stream of one pane as wrapped lines: the prompt as it was fed in the muted role, the
/// generated text plain or in its log-probability's heat step.
fn pane_lines(app: &App, pane: &Pane, width: usize) -> Vec<Line<'static>> {
    let mut segs: Vec<(String, Style)> = Vec::new();
    for (text, special) in &pane.prefix {
        segs.push((text.clone(), fg(if *special { Role::Faint } else { Role::Muted })));
    }
    let shown = pane.shown();
    for t in &pane.toks[..shown] {
        let style = if t.marker {
            fg(Role::Text).add_modifier(Modifier::BOLD)
        } else if t.special {
            fg(Role::Muted)
        } else if app.heat {
            fg(theme::heat(t.stat.logprob))
        } else {
            fg(Role::Text)
        };
        segs.push((t.text.clone(), style));
    }
    if pane.active && (pane.done.is_none() || shown < pane.toks.len()) {
        let lit = (app.started.elapsed().as_millis() / 400) % 2 == 0;
        segs.push((if lit { glyph::CURSOR.into() } else { " ".into() }, fg(Role::Busy)));
    }
    wrap_words(&segs, width)
}

/// The words of a pane's title after its name: the model, then the variant it ran in, the
/// precision in its own role.
fn title_meta(model: &str, sub: &str) -> Vec<Span<'static>> {
    let mut v = Vec::new();
    if !model.is_empty() {
        v.push(Span::styled(model.to_string(), fg(Role::Text)));
    }
    for part in sub.split(" · ").filter(|p| !p.is_empty()) {
        let role = if part.contains("N64") {
            Role::N64
        } else if part.contains("FP32") {
            Role::Fp32
        } else {
            Role::Text
        };
        v.push(Span::styled(part.to_string(), fg(role)));
    }
    v
}

fn meta_width(meta: &[Span<'static>]) -> usize {
    meta.iter().map(|s| 2 + s.content.width()).sum()
}

/// The two flag marks of a finished output, in full or as their signs: (text, good).
fn flag_marks(full: bool) -> [(&'static str, bool); 2] {
    if full {
        [("+ good", true), ("- bad", false)]
    } else {
        [("+", true), ("-", false)]
    }
}

/// The style of a flag mark: the one the output was flagged as is bold in its role, and
/// then the other is faint; before any flag both are muted.
fn flag_mark_style(flagged: Option<&'static str>, good: bool, bg: Role) -> Style {
    match (flagged, good) {
        (Some("good"), true) => on(Role::Good, bg).add_modifier(Modifier::BOLD),
        (Some("bad"), false) => on(Role::Error, bg).add_modifier(Modifier::BOLD),
        (Some("good"), false) | (Some("bad"), true) => on(Role::Faint, bg),
        _ => on(Role::Muted, bg),
    }
}

/// The width of the two flag marks with the blanks between them, in full or as signs.
fn flag_marks_width(full: bool) -> u16 {
    flag_marks(full).iter().map(|m| m.0.width() as u16).sum::<u16>() + if full { 3 } else { 2 }
}

/// The two flag marks of pane `idx` from column `x` of row `y` (`+ good   - bad`, or the
/// signs alone): each in the style of what the output was flagged as, each a click region
/// with its balloon. The one drawing of a pane's flag marks: the output's title row and
/// the inspector's "Flag this output" both call it. Before there is anything to flag the
/// marks are faint and take no click.
pub(super) fn draw_flag_marks(f: &mut Frame, app: &App, idx: usize, x: u16, y: u16, full: bool) {
    let can = flaggable(app, idx);
    let flagged = app.panes.get(idx).and_then(|p| p.flagged);
    let end = f.area().right();
    let gap = if full { 3 } else { 2 };
    let mut x = x;
    for (text, good) in flag_marks(full) {
        let w = (text.width() as u16).min(end.saturating_sub(x));
        if w == 0 {
            break;
        }
        let r = Rect { x, y, width: w, height: 1 };
        let style = if can { flag_mark_style(flagged, good, Role::Surface) } else { fg(Role::Faint) };
        f.render_widget(Paragraph::new(Span::styled(text, style)), r);
        if can {
            let mut reg = app.regions.borrow_mut();
            reg.hit(r, Hit::FlagPane { pane: idx, good });
            reg.tip(r, Tip::Action(if good { TIP_GOOD } else { TIP_BAD }));
        }
        x += w + gap;
    }
}

/// Whether pane `idx` holds a finished output that can be flagged.
pub(super) fn flaggable(app: &App, idx: usize) -> bool {
    app.panes.get(idx).map(|p| p.active && p.done.is_some()).unwrap_or(false)
}

/// The output pane in its column `area`: a title row (`name`, the model and the variant it
/// ran in, and the flag marks of a finished output at its right end), the text, and a stats
/// row on the last row. `caret` puts the caret before the title and draws it in the focus
/// role. Rows: 1 title, `area.height - 2` of text, 1 of stats; the text is two cells right
/// of `area.x` and ends one cell before the gutter (`area.right() - 1`), where the scrollbar
/// is. An idle pane shows `placeholder` in place of the text.
fn pane(f: &mut Frame, app: &App, idx: usize, area: Rect, name: &str, placeholder: &str, caret: bool) {
    let Some(pane) = app.panes.get(idx) else { return };
    let area = area.intersection(f.area());
    if area.width < 6 || area.height == 0 {
        return;
    }
    let tx = area.x + 2;
    let tw = (area.width - 3) as usize;
    let end = tx + tw as u16;

    // the title row, with the flag marks of a finished output at its end
    let (name, model) = (name.to_string(), pane.title.clone());
    let marks = flaggable(app, idx);
    let short = model.split(" (").next().unwrap_or(&model).to_string();
    let fixed = name.width() + meta_width(&title_meta("", &pane.sub));
    // the room for the model's name beside marks `mw` columns wide
    let room = |mw: usize| tw.saturating_sub(fixed + 2 + if mw > 0 { mw + 2 } else { 0 });
    let (full_w, short_w) = (flag_marks_width(true) as usize, flag_marks_width(false) as usize);
    let (shown_model, full_marks) = if !marks {
        (if model.width() <= room(0) { model.clone() } else { fit(&short, short.width().min(room(0))) }, false)
    } else if model.width() <= room(full_w) {
        (model.clone(), true)
    } else if short.width() <= room(full_w) {
        (short.clone(), true)
    } else {
        (fit(&short, short.width().min(room(short_w))), false)
    };
    let meta = title_meta(shown_model.trim_end(), &pane.sub);
    // a title with no model after its name (a pane another view named): the name gives way
    let name = if name.width() + meta_width(&meta) > tw { fit(&name, tw.saturating_sub(meta_width(&meta)).max(4)).trim_end().to_string() } else { name };
    let name_end = widgets::title_in(f, area.x, area.y, area.width - 1, &name, &meta, caret);
    // `?` with the output focused explains the pane
    app.regions.borrow_mut().tip(Rect { x: area.x, y: area.y, width: (tx + name.width() as u16).min(end) - area.x, height: 1 }, Tip::Action(TIP_OUTPUT));
    if marks {
        let x = end.saturating_sub(flag_marks_width(full_marks));
        if x >= name_end + 2 {
            draw_flag_marks(f, app, idx, x, area.y, full_marks);
        }
    }
    if area.height < 2 {
        return;
    }

    let stats_y = (area.height >= 3).then(|| area.bottom() - 1);
    let text_h = area.height - 1 - u16::from(stats_y.is_some());
    // text is kept to the longest line that reads well (the "Longest output line" setting)
    let measure = app.measure.map(|m| m as usize).unwrap_or(usize::MAX).max(20);
    let text = Rect { x: tx, y: area.y + 1, width: tw.min(measure) as u16, height: text_h };
    if !pane.active {
        f.render_widget(Paragraph::new(wrap_words(&[(placeholder.to_string(), fg(Role::Faint))], text.width as usize)), text);
        return;
    }
    let lines = pane_lines(app, pane, text.width as usize);
    let h = text.height as usize;
    let total = lines.len();
    let max_back = total.saturating_sub(h);
    let back = pane.scroll_back.min(max_back);
    app.regions.borrow_mut().scroll(text, Scroll::Pane(idx, max_back));
    let start = total.saturating_sub(h + back);
    let view: Vec<Line> = lines.into_iter().skip(start).take(h).collect();
    f.render_widget(Paragraph::new(view), text);
    widgets::scrollbar(f, app, area.right() - 1, text.y, text.height, total, h, start, Scroll::Pane(idx, max_back));
    let Some(y) = stats_y else { return };

    // the stats row keeps what matters most when the pane is narrow: speed, token count and
    // the N64 rate, then why it stopped, the scroll mark and last the prompt timing
    let muted = fg(Role::Muted);
    let value = fg(Role::Text);
    let s = |text: String, style: Style| Span::styled(text, style);
    let shown = pane.toks[..pane.shown()].iter().filter(|t| !t.marker).count();
    let count = pane.sampled();
    let mut groups: Vec<(u8, Vec<Span<'static>>)> = vec![(0, vec![s(format!("{:.0}", pane.mac_tps), value), s(" tok/s Mac".into(), muted)])];
    if let Some(tps) = pane.n64_tps {
        groups.push((2, vec![s(format!("{tps:.1}"), fg(Role::N64)), s(" tok/s N64".into(), muted)]));
    }
    let mut tokens = vec![s(shown.to_string(), value)];
    if shown < count {
        tokens.push(s(format!("/{count}"), muted));
    }
    tokens.push(s(" tokens".into(), muted));
    groups.push((1, tokens));
    if let Some(r) = pane.done {
        if shown >= count {
            groups.push((3, vec![s(r.label().to_string(), value)]));
        }
    }
    if back > 0 {
        groups.push((4, vec![s(format!("↑{back}"), muted)]));
    }
    if let Some((n, secs, dropped)) = pane.prime {
        let mut v = vec![s("prompt ".into(), muted), s(n.to_string(), value), s(" tok in ".into(), muted), s(format!("{:.0} ms", secs * 1e3), value)];
        if dropped > 0 {
            v.push(s(format!("  ! {dropped} dropped"), fg(Role::Warn)));
        }
        groups.push((5, v));
    }
    let mut room = (end - tx) as usize;
    let gap = if tw >= 36 { 3 } else { 2 };
    // what is kept whatever else wants the row: the speed and the token count
    let first: usize = groups.iter().filter(|(p, _)| *p < 2).map(|(_, g)| g.iter().map(|sp| sp.content.width()).sum::<usize>() + gap).sum();
    if app.heat {
        // the legend of the heat steps, at the right end; it comes before the stop reason
        // and the prompt timing
        let legend = heat_legend();
        let lw: usize = legend.iter().map(|sp| sp.content.width()).sum();
        if first + lw <= room {
            f.render_widget(Paragraph::new(Line::from(legend)), Rect { x: end - lw as u16, y, width: lw as u16, height: 1 });
            room -= lw + gap;
        }
    }
    let spans = widgets::fit_parts_gap(groups, room, gap, value);
    f.render_widget(Paragraph::new(Line::from(spans)), Rect { x: tx, y, width: room as u16, height: 1 });
}

/// `p 0.5+ 0.1+ 0.01+ less`: the four steps of the log-prob colouring, each in its own.
fn heat_legend() -> Vec<Span<'static>> {
    vec![
        Span::styled("p ", fg(Role::Muted)),
        Span::styled("0.5+ ", fg(Role::Text)),
        Span::styled("0.1+ ", fg(Role::Heat1)),
        Span::styled("0.01+ ", fg(Role::Heat2)),
        Span::styled("less", fg(Role::Heat3)),
    ]
}

/// A character as a text box shows it, and its width: a newline is `¶`, a tab a blank.
fn shown_char(c: char) -> (char, usize) {
    match c {
        '\n' => (glyph::NEWLINE.chars().next().unwrap_or(' '), 1),
        '\t' => (' ', 1),
        c => (c, c.width().unwrap_or(0)),
    }
}

/// One row of a wrapped text box: the display columns of the text before it, and its text.
struct EditRow {
    col: usize,
    text: String,
    width: usize,
}

/// The text of a box wrapped to `w` columns. A row ends after a blank where it can (the
/// blank stays on the row it ends), in the middle of a word that is longer than a row, and
/// after a newline. The widths of the rows add up to the width of the text, so a display
/// column is a row and a place in it.
fn edit_rows(text: &str, w: usize) -> Vec<EditRow> {
    let w = w.max(1);
    let mut rows: Vec<EditRow> = Vec::new();
    let mut cur = String::new();
    let (mut cur_w, mut col) = (0usize, 0usize);
    // where the current row could end: (bytes, columns) up to and with its last blank
    let mut brk: Option<(usize, usize)> = None;
    let emit = |rows: &mut Vec<EditRow>, text: String, width: usize, col: &mut usize| {
        rows.push(EditRow { col: *col, text, width });
        *col += width;
    };
    for c in text.chars() {
        let (d, cw) = shown_char(c);
        if cw == 0 {
            continue;
        }
        if cur_w + cw > w {
            match brk.take() {
                Some((bytes, bw)) if bytes < cur.len() => {
                    let rest = cur.split_off(bytes);
                    emit(&mut rows, std::mem::replace(&mut cur, rest), bw, &mut col);
                    cur_w -= bw;
                }
                _ => {
                    emit(&mut rows, std::mem::take(&mut cur), cur_w, &mut col);
                    cur_w = 0;
                }
            }
            if cur_w + cw > w {
                emit(&mut rows, std::mem::take(&mut cur), cur_w, &mut col);
                cur_w = 0;
            }
        }
        cur.push(d);
        cur_w += cw;
        if d == ' ' {
            brk = Some((cur.len(), cur_w));
        }
        if c == '\n' {
            emit(&mut rows, std::mem::take(&mut cur), cur_w, &mut col);
            cur_w = 0;
            brk = None;
        }
    }
    rows.push(EditRow { col, text: cur, width: cur_w });
    rows
}

/// The display column of an edit's cursor, as `LineEdit::set_cursor_col` counts it.
fn cursor_col(edit: &LineEdit) -> usize {
    edit.text[..edit.cursor].chars().map(|c| shown_char(c).1).sum()
}

/// The rows the prompt needs in a column `width` cells wide (the width `draw_prompt` is
/// given). A view that lays the prompt out gives it one row more for its header rule.
pub(super) fn prompt_rows(app: &App, width: u16) -> u16 {
    edit_rows(&app.input.text, width.saturating_sub(3) as usize).len().min(u16::MAX as usize) as u16
}

/// A one-line text box in its column `area`: a header rule on the first row (the first
/// span of `label` is its name, the others follow it; with the focus it has the caret) and
/// the text on the second row, two cells right of `area.x` and ending one cell before the
/// gutter. An area one row high gets the text alone. Returns the display columns scrolled
/// off the left edge of the text: a click needs it, with the first text column
/// (`area.x + 2`), to find the cursor position.
pub(super) fn draw_input(f: &mut Frame, label: Vec<Span<'static>>, edit: &LineEdit, focused: bool, area: Rect, hint: &str) -> usize {
    let area = area.intersection(f.area());
    if area.width < 4 || area.height == 0 {
        return 0;
    }
    let mut y = area.y;
    if area.height >= 2 {
        let mut words = label.into_iter().map(|s| Span::styled(s.content.trim().to_string(), s.style)).filter(|s| !s.content.is_empty());
        let name = words.next().map(|s| s.content.into_owned()).unwrap_or_default();
        let meta: Vec<Span<'static>> = words.collect();
        widgets::header(f, area.x, y, area.width, &name, &meta, &[], focused);
        y += 1;
    }
    // while it is edited the field is on the raised surface
    widgets::text_row(f, edit, focused, Rect { x: area.x + 2, y, width: area.width.saturating_sub(3), height: 1 }, hint, if focused { Role::Raised } else { Role::Surface })
}

/// The prompt box of the playground and the arena in its column `area`, with its click
/// regions: the header rule `─ Prompt  raw completion ── no preset ─` on the first row and
/// the prompt on the rows under it (`area.height - 1` of them; `prompt_rows` says how many
/// it needs), wrapped at blanks. When it has more rows than fit, the rows around the cursor
/// show.
pub(super) fn draw_prompt(f: &mut Frame, app: &App, area: Rect) {
    let area = area.intersection(f.area());
    if area.width < 6 || area.height == 0 {
        return;
    }
    let focused = app.focus == Focus::Prompt;
    let mut text = Rect { x: area.x + 2, y: area.y, width: area.width - 3, height: area.height };
    if area.height >= 2 {
        let preset = app.preset_idx.and_then(|i| app.presets.get(i));
        let right = match preset {
            Some(p) => vec![Span::styled(format!("preset {}", p.id), fg(Role::Muted))],
            None => vec![Span::styled("no preset", fg(Role::Faint))],
        };
        widgets::header(f, area.x, area.y, area.width, "Prompt", &[Span::styled("raw completion", fg(Role::Muted))], &right, focused);
        app.regions.borrow_mut().tip(Rect { height: 1, ..area }, Tip::Action(TIP_PROMPT));
        text.y += 1;
        text.height -= 1;
    }
    let w = text.width as usize;
    let edit = &app.input;
    let mut reg = app.regions.borrow_mut();
    reg.tip(text, Tip::Action(TIP_PROMPT));
    let bg = if focused { Role::Raised } else { Role::Surface };
    if focused {
        for y in text.y..text.bottom() {
            f.render_widget(Paragraph::new(Span::styled(" ".repeat(w), on(Role::Text, bg))), Rect { y, height: 1, ..text });
        }
    }
    if edit.text.is_empty() && !focused {
        f.render_widget(Paragraph::new(Span::styled(fit("type a prompt", 13.min(w)), fg(Role::Faint))), Rect { height: 1, ..text });
        reg.hit(Rect { height: 1, ..text }, Hit::Input { which: InputBox::Prompt, x0: text.x, skipped: 0 });
        return;
    }
    let rows = edit_rows(&edit.text, w);
    let at = cursor_col(edit);
    let total: usize = rows.iter().map(|r| r.width).sum();
    // the row the cursor is on: the last one that starts at or before it
    let cur = rows.iter().rposition(|r| r.col <= at).unwrap_or(0);
    let visible = text.height as usize;
    // while it is edited the rows around the cursor show; at rest the prompt's beginning,
    // with the mark that it goes on
    let first = if focused { (cur + 1).saturating_sub(visible).min(rows.len().saturating_sub(visible)) } else { 0 };
    for (i, row) in rows.iter().enumerate().skip(first).take(visible) {
        let y = text.y + (i - first) as u16;
        let more = !focused && i + 1 == first + visible && i + 1 < rows.len();
        let shown = if more {
            // room for a blank and the mark at the end of the row
            let mut kept = String::new();
            let mut used = 0;
            for c in row.text.trim_end().chars() {
                let cw = c.width().unwrap_or(0);
                if used + cw + 2 > w {
                    break;
                }
                kept.push(c);
                used += cw;
            }
            format!("{} {}", kept.trim_end(), glyph::ELLIPSIS)
        } else {
            row.text.clone()
        };
        f.render_widget(Paragraph::new(Span::styled(shown, on(Role::Text, bg))), Rect { y, height: 1, ..text });
        if i + 1 == rows.len() {
            // right of the last row: the end of the text
            reg.hit(Rect { y, height: 1, ..text }, Hit::Input { which: InputBox::Prompt, x0: text.x, skipped: total });
        }
        // on a row: the character under the pointer, or the row's end
        reg.hit(Rect { y, height: 1, width: (row.width as u16 + 1).min(text.width), ..text }, Hit::Input { which: InputBox::Prompt, x0: text.x, skipped: row.col });
    }
    if focused && cur >= first && cur < first + visible {
        let x = text.x + (at - rows[cur].col).min(w.saturating_sub(1)) as u16;
        f.set_cursor_position((x, text.y + (cur - first) as u16));
    }
}
