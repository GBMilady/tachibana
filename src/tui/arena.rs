//! The arena: any number of slots run side by side on one prompt and one seed. A slot is a
//! model plus its own quantization and MoE top-k (or "auto", which follows the global `q` /
//! `k` controls), so one model can appear several times with different settings.
//!
//! The slots are the view's draft. What each of them runs is the core's to say
//! (`run_plan`), the run is the core's (`run_start`, through `playground::run_begin`), and
//! so are the figures of the token table (`run_state`'s `compare`). The memory-guard
//! dialog is here too, for every view: its choices are the rows of `tachibana::ui`.

use super::mouse::{Hit, Overlay, Scroll, SlotPart, Tip};
use super::{inspector, playground};
use super::theme::{self, fg, on, Role};
use super::ui::{self, fit, piece, rfit, sp};
use super::widgets::{self, Choice};
use super::{glyph, App, Cols, Focus, JobKind, Pane, QuantMode, Tok};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use tachibana::ops;
use tachibana::resources::human;
use tachibana::ui::Effect;
use serde_json::{json, Value};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::Frame;
use std::cell::{Cell, RefCell};
use unicode_width::UnicodeWidthStr;

/// The memory-guard scope the arena's calls are made in (`bus::Caller::in_scope`): "this
/// session" of its dialog holds for it, until the arena is left.
const SCOPE: &str = "arena";

/// State of the arena that is its own (`App::arena_ui`; the slots and what the keys move
/// are fields of `App`). Below 100 columns the arena has no pick column and the model list
/// is a popup; whether it is up is decided where the frame is drawn, which is the one place
/// that knows the width and sees the focus arrive on the list from any pane (`Tab` from the
/// strip or the prompt never passes the arena's key handler). Hence the cells.
#[derive(Default)]
pub struct ArenaUi {
    /// The model list is up as a popup (only ever true after a frame below 100 columns).
    popup: Cell<bool>,
    /// The focus the last arena frame was drawn with: the popup opens when the focus comes
    /// to the model list, not while it merely rests there (the view opens on it).
    seen: Cell<Option<Focus>>,
    /// The last arena frame had no pick column.
    narrow: Cell<bool>,
    // ---- the run the panes show: the arena's, or the playground's (they share the panes) ----
    /// Its id on the bus, from the answer of `run_start` until the panes are given to the
    /// next run or blanked. Its events are on `bus::run_topic` of it.
    pub(super) run: Option<String>,
    /// The run is going and its events are taken. Off once it has ended or was stopped.
    pub(super) live: bool,
    /// The `run_start` that has not answered yet (its models are loading).
    pub(super) call: Option<String>,
    /// The run the panes showed before that start, which the start closes (`replace`).
    pub(super) replaced: Option<String>,
    /// Events up to this sequence number of the bus are in what `run_state` last said.
    pub(super) floor: u64,
    /// Whether the run was last told to pace itself.
    pub(super) paced: bool,
    /// A token of the run was shown since the last tick.
    pub(super) shown: bool,
    /// What `run_plan` last said of the slots: (what was asked, its sides or none).
    plan: RefCell<Option<(String, Option<Vec<Value>>)>>,
    /// What `run_state` last said of the comparison: (what it covers, the figures).
    compare: RefCell<Option<(String, Option<Value>)>>,
    /// Tests: the comparison of made-up output, which no run of the core stands behind
    /// (the pair's two sides are given): read in place of `run_state`'s `compare`.
    #[cfg(test)]
    pub test_compare: Option<fn(&App, usize, usize) -> Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Slot {
    /// Model ID.
    pub model: String,
    /// `None`: follow the global FP32 / N64-QAT control.
    pub quant: Option<QuantMode>,
    /// `None`: follow the global top-k control (the model's own k by default).
    pub k: Option<usize>,
}

impl Slot {
    pub fn auto(model: &str) -> Self {
        Self { model: model.to_string(), quant: None, k: None }
    }

    /// The slot as `run_plan` takes it: what is on auto is left out.
    fn to_json(&self) -> Value {
        let mut v = json!({"model": self.model});
        if let Some(q) = self.quant {
            v["quant"] = json!(if q == QuantMode::FP32 { "fp32" } else { "n64" });
        }
        if let Some(k) = self.k {
            v["top_k"] = json!(k);
        }
        v
    }
}

/// A, B, … Z, AA, AB, …
pub fn slot_label(i: usize) -> String {
    let mut n = i;
    let mut s = String::new();
    loop {
        s.insert(0, (b'A' + (n % 26) as u8) as char);
        if n < 26 {
            break;
        }
        n = n / 26 - 1;
    }
    s
}

// ---- the memory dialog -------------------------------------------------------------------

/// The numbers of a run that was not started: the ask-first budget's (`run_plan`'s
/// `ask_first`) or the governor's refusal.
#[derive(Debug, Clone, PartialEq)]
pub struct MemCheck {
    /// Estimated bytes the run would add.
    pub need: u64,
    pub limit: u64,
    /// Per distinct model not yet loaded: (ID, estimated bytes).
    pub items: Vec<(String, u64)>,
}

/// How long a "run anyway" answer holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemScope {
    Run,
    /// Until the arena view is left.
    Session,
    /// Until the process exits.
    Exit,
}

/// What the memory dialog starts when the answer is "run anyway".
pub enum MemPending {
    /// The arena run `MemWarn::plan` resolved.
    Arena,
    /// A lab op with its arguments.
    Lab { op: &'static str, args: Value },
    /// The current view's run (playground, chat, eval), started again.
    Rerun,
    /// The chat's context cap, raised to this many positions.
    ChatCap(usize),
}

/// The memory dialog: a run that was not started, the numbers, and what to do about it.
pub struct MemWarn {
    pub check: MemCheck,
    /// The answer of `run_plan` for the arena run that was not started (one element);
    /// empty for every other view.
    pub plan: Vec<Value>,
    pub sel: usize,
    pub pending: MemPending,
    /// The governor's refusal (`{error: "resource_refused", message, assessment}`); none
    /// when the ask-first budget (`App::mem_limit`) raised the dialog.
    pub assessment: Option<Value>,
}

fn gib(b: u64) -> String {
    format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64)
}

// ---- statistics --------------------------------------------------------------------------

pub struct SlotStat {
    pub label: String,
    pub name: String,
    pub sub: String,
    /// Tokens shown.
    pub n: usize,
    pub mean_logprob: f64,
    /// Perplexity of the slot's own sample.
    pub ppl: f64,
    pub mean_entropy: f64,
    pub mac_tps: f64,
    pub n64_tps: Option<f64>,
    /// First token index where the slot differs from the first slot.
    pub first_div: Option<usize>,
}

pub struct ArenaSummary {
    pub rows: Vec<SlotStat>,
    /// `agreement[i][j]`: share of positions, over the common length, where slots i and j
    /// emitted the same token. `None` while either has nothing.
    pub agreement: Vec<Vec<Option<f64>>>,
}

/// The sides of a plan (`run_plan`) when every slot can run: none when a slot's model is
/// missing or unsupported, or there is no slot.
fn plan_sides(plan: &Value) -> Option<Vec<Value>> {
    let sides = plan["sides"].as_array()?;
    let whole = plan["problems"].as_array().map(|p| p.is_empty()).unwrap_or(true);
    (whole && !sides.is_empty()).then(|| sides.clone())
}

impl App {
    /// The comparison of the run the panes show, as the core figures it (`run_state`'s
    /// `compare`: the pair table of sides `a` and `b`, the summary of every side, the
    /// agreement of every two). None when the panes show no run, or not these sides of
    /// one. Asked again only when the panes hold something else than the last time.
    fn compare(&self, a: usize, b: usize) -> Option<Value> {
        #[cfg(test)]
        if let Some(made_up) = self.arena_ui.test_compare {
            return Some(made_up(self, a, b));
        }
        // (the panes may have been blanked under a run the core still has)
        let run = self.arena_ui.run.as_ref().filter(|_| [a, b].iter().all(|i| self.panes.get(*i).is_some_and(|p| p.active)))?;
        let held: String = self.panes.iter().map(|p| format!(" {}{}", p.toks.len(), if p.done.is_some() { "." } else { "" })).collect();
        let key = format!("{run} {a} {b}{held}");
        if let Some((covers, figures)) = self.arena_ui.compare.borrow().as_ref() {
            if *covers == key {
                return figures.clone();
            }
        }
        let figures = self.client.call(None, "run_state", json!({"run_id": run, "tokens": false, "compare": {"a": a, "b": b}})).ok().map(|v| v["compare"].clone()).filter(|c| c.is_object());
        *self.arena_ui.compare.borrow_mut() = Some((key, figures.clone()));
        figures
    }

    /// The slots of the last arena run summed up, a row each, and how far every two agree:
    /// the core's figures, with what the panes hold of each slot (its letter, name and
    /// variant, and the two speeds its foot shows).
    pub fn arena_summary(&self) -> ArenaSummary {
        let n = self.arena_run.min(self.panes.len());
        let Some(c) = (n > 0).then(|| self.compare(0, 0)).flatten() else { return ArenaSummary { rows: Vec::new(), agreement: Vec::new() } };
        let rows = c["summary"]
            .as_array()
            .into_iter()
            .flatten()
            .take(n)
            .enumerate()
            .map(|(i, r)| SlotStat {
                label: slot_label(i),
                name: self.panes[i].title.clone(),
                sub: self.panes[i].sub.clone(),
                n: r["n"].as_u64().unwrap_or(0) as usize,
                mean_logprob: r["mean_logprob"].as_f64().unwrap_or(0.0),
                ppl: r["ppl"].as_f64().unwrap_or(0.0),
                mean_entropy: r["mean_entropy"].as_f64().unwrap_or(0.0),
                mac_tps: self.panes[i].mac_tps,
                n64_tps: self.panes[i].n64_tps,
                first_div: r["differs_at"].as_u64().map(|d| d as usize),
            })
            .collect();
        let agreement = c["agreement"].as_array().into_iter().flatten().take(n).map(|row| row.as_array().into_iter().flatten().take(n).map(|a| a.as_f64()).collect()).collect();
        ArenaSummary { rows, agreement }
    }

    /// At least two valid slots while there are runnable models; slots of models that are
    /// gone are dropped. (The shell calls this while it builds the app, before anything
    /// may be on the bus: it goes by the shell's own model list, as `run_plan` without
    /// slots does by the core's.)
    pub(super) fn default_arena_slots(&mut self) {
        let runnable: Vec<String> = self.entries.iter().filter(|e| e.runnable()).map(|e| e.id.clone()).collect();
        self.arena.retain(|s| runnable.contains(&s.model));
        while self.arena.len() < 2 && !runnable.is_empty() {
            let id = runnable[self.arena.len().min(runnable.len() - 1)].clone();
            self.arena.push(Slot::auto(&id));
        }
        self.arena_focus = self.arena_focus.min(self.arena.len().saturating_sub(1));
        self.arena_ref = self.arena_ref.min(self.arena.len().saturating_sub(1));
        // the view opens with both slots in sight: the model list comes up when asked for
        self.arena_ui.popup.set(false);
        self.arena_ui.seen.set(Some(Focus::Normal));
        // the models may have changed under the plan that was last asked for
        *self.arena_ui.plan.borrow_mut() = None;
    }

    /// What `run_plan` is asked: the slots as they are, and what one left on auto follows
    /// (the precision and the top-k of the strip).
    fn plan_args(&self) -> Value {
        json!({"slots": self.arena.iter().map(Slot::to_json).collect::<Vec<_>>(), "defaults": self.plan_defaults()})
    }

    /// What each slot runs, as the core resolves it (`run_plan`'s `sides`: the model, the
    /// variant with its label, whether the slot has a setting of its own). Slots left on
    /// auto that share a model are told apart there, so the comparison says something.
    /// `None` when a slot's model is missing or unsupported. Asked again only when the
    /// slots, the strip's defaults or the model list changed.
    pub fn arena_plan(&self) -> Option<Vec<Value>> {
        if self.arena.is_empty() {
            return None;
        }
        let args = self.plan_args();
        let key = format!("{args} {}", self.entries.iter().map(|e| e.id.as_str()).collect::<Vec<_>>().join(" "));
        if let Some((asked, sides)) = self.arena_ui.plan.borrow().as_ref() {
            if *asked == key {
                return sides.clone();
            }
        }
        let sides = self.client.call(Some(SCOPE), "run_plan", args).ok().and_then(|plan| plan_sides(&plan));
        *self.arena_ui.plan.borrow_mut() = Some((key, sides.clone()));
        sides
    }

    /// Slot edits invalidate what the panes show: stop an arena run, blank the panes and
    /// let the core forget the run.
    fn arena_changed(&mut self) {
        if self.job.as_ref().map(|j| j.kind == JobKind::Arena).unwrap_or(false) {
            self.cancel_job();
        }
        if self.arena_run > 0 {
            for p in self.panes.iter_mut() {
                *p = Pane::empty();
            }
            self.arena_run = 0;
            self.run_forget();
        }
        self.arena_focus = self.arena_focus.min(self.arena.len().saturating_sub(1));
        self.arena_ref = self.arena_ref.min(self.arena.len().saturating_sub(1));
        self.arena_table_back = 0;
    }

    /// Puts a model in slot `i` (appending when the slot does not exist yet).
    pub(super) fn arena_set_model(&mut self, i: usize, id: &str) {
        match self.arena.get_mut(i) {
            Some(s) => s.model = id.to_string(),
            None => self.arena.push(Slot::auto(id)),
        }
        self.arena_changed();
    }

    pub(super) fn arena_add(&mut self, id: &str) {
        self.arena.push(Slot::auto(id));
        self.arena_focus = self.arena.len() - 1;
        self.arena_changed();
        self.status = format!("arena slot {} = {id} ({} slots)", slot_label(self.arena.len() - 1), self.arena.len());
    }

    pub(super) fn arena_remove(&mut self, i: usize) {
        if self.arena.len() <= 1 || i >= self.arena.len() {
            self.status = "the arena keeps at least one slot".into();
            return;
        }
        let s = self.arena.remove(i);
        if self.arena_focus > i || self.arena_focus >= self.arena.len() {
            self.arena_focus = self.arena_focus.saturating_sub(1);
        }
        if self.arena_ref > i || self.arena_ref >= self.arena.len() {
            self.arena_ref = self.arena_ref.saturating_sub(1);
        }
        self.arena_changed();
        self.status = format!("removed slot {} ({}); {} left", slot_label(i), s.model, self.arena.len());
    }

    /// Moves slot `i` one place left (`d < 0`) or right; the focus follows it.
    pub(super) fn arena_move(&mut self, i: usize, d: isize) {
        let j = i as isize + d;
        if i >= self.arena.len() || j < 0 || j as usize >= self.arena.len() {
            return;
        }
        self.arena.swap(i, j as usize);
        self.arena_focus = j as usize;
        self.arena_changed();
        self.status = format!("slot moved to {}", slot_label(j as usize));
    }

    pub(super) fn arena_cycle_quant(&mut self, i: usize, d: i32) {
        let Some(s) = self.arena.get_mut(i) else { return };
        let opts = [None, Some(QuantMode::FP32), Some(QuantMode::N64)];
        let cur = opts.iter().position(|o| *o == s.quant).unwrap_or(0) as i32;
        s.quant = opts[(cur + d).rem_euclid(opts.len() as i32) as usize];
        let label = s.quant.map(|q| q.label()).unwrap_or("auto (follows q)");
        self.status = format!("slot {} quant: {label}", slot_label(i));
        self.arena_changed();
    }

    pub(super) fn arena_cycle_k(&mut self, i: usize, d: i32) {
        let Some(s) = self.arena.get(i) else { return };
        let Some(n_experts) = self.entry(&s.model).and_then(|e| e.cfg.as_ref()).filter(|c| c.is_moe()).map(|c| c.n_experts) else {
            self.status = format!("slot {}: not a MoE, no top-k", slot_label(i));
            return;
        };
        let mut opts: Vec<Option<usize>> = vec![None];
        opts.extend((1..=n_experts).map(Some));
        let cur = opts.iter().position(|o| *o == s.k).unwrap_or(0) as i32;
        let next = opts[(cur + d).rem_euclid(opts.len() as i32) as usize];
        self.arena[i].k = next;
        self.status = format!("slot {} top-k: {}", slot_label(i), next.map(|k| k.to_string()).unwrap_or_else(|| "auto (follows k)".into()));
        self.arena_changed();
    }

    pub(super) fn arena_focus_by(&mut self, d: isize) {
        let n = self.arena.len().max(1) as isize;
        self.arena_focus = (self.arena_focus as isize + d).rem_euclid(n) as usize;
    }

    /// Whether the table shows the summary of all slots rather than one pair.
    pub fn arena_nway_shown(&self) -> bool {
        self.arena_nway.unwrap_or(self.arena.len() > 2)
    }

    /// The pair the token table compares: the reference slot and the focused one (or its
    /// neighbour when the focus is on the reference).
    pub fn arena_pair(&self) -> (usize, usize) {
        let n = self.arena.len().max(1);
        let a = self.arena_ref.min(n - 1);
        let b = if self.arena_focus != a { self.arena_focus.min(n - 1) } else { (a + 1) % n };
        (a, b)
    }

    /// Arena keys in key mode. True when the key was consumed.
    pub(super) fn arena_key(&mut self, k: &KeyEvent) -> bool {
        let f = self.arena_focus;
        // the model list as a popup (below 100 columns): Esc closes it and Enter runs; the
        // keyboard goes back to the panes. `↑ ↓` pick a model, so they bring the list up.
        if self.arena_ui.popup.get() && matches!(k.code, KeyCode::Esc | KeyCode::Enter) {
            self.arena_ui.popup.set(false);
            self.focus = Focus::Output;
            if k.code == KeyCode::Esc {
                return true;
            }
        }
        if self.arena_ui.narrow.get() && matches!(k.code, KeyCode::Up | KeyCode::Down) && k.modifiers == KeyModifiers::NONE {
            self.arena_ui.popup.set(true);
            self.focus = Focus::Normal;
        }
        // without a pick column the view opens with the keyboard on the panes although the
        // focus is the model list's: Tab then goes on from the panes, to the token table
        if self.arena_ui.narrow.get() && !self.arena_ui.popup.get() && self.focus == Focus::Normal && k.code == KeyCode::Tab {
            self.focus = Focus::Output;
        }
        match k.code {
            KeyCode::Char('+') | KeyCode::Char('=') => {
                match self.selected().map(|e| (e.id.clone(), e.runnable())) {
                    Some((id, true)) => self.arena_add(&id),
                    Some((id, false)) => self.status = format!("{id} is unsupported"),
                    None => {}
                }
                true
            }
            KeyCode::Char('-') | KeyCode::Delete | KeyCode::Backspace => {
                self.arena_remove(f);
                true
            }
            KeyCode::Char(',') | KeyCode::Left => {
                self.arena_focus_by(-1);
                true
            }
            KeyCode::Char('.') | KeyCode::Right => {
                self.arena_focus_by(1);
                true
            }
            KeyCode::Char('<') => {
                self.arena_move(f, -1);
                true
            }
            KeyCode::Char('>') => {
                self.arena_move(f, 1);
                true
            }
            KeyCode::Char('Q') => {
                self.arena_cycle_quant(f, 1);
                true
            }
            KeyCode::Char('K') => {
                self.arena_cycle_k(f, 1);
                true
            }
            KeyCode::Char('Z') => {
                self.arena_zoom = !self.arena_zoom;
                true
            }
            KeyCode::Char('R') => {
                self.arena_ref = f;
                self.status = format!("token compare reference: slot {}", slot_label(f));
                true
            }
            KeyCode::Char('y') => {
                self.arena_nway = Some(!self.arena_nway_shown());
                self.arena_table_back = 0;
                true
            }
            KeyCode::Char('a') | KeyCode::Char('b') => {
                let slot = if k.code == KeyCode::Char('a') { 0 } else { 1 };
                if let Some((id, runnable)) = self.selected().map(|e| (e.id.clone(), e.runnable())) {
                    if runnable {
                        self.arena_set_model(slot, &id);
                        self.status = format!("arena {} = {id}", slot_label(slot.min(self.arena.len() - 1)));
                    } else {
                        self.status = format!("{id} is unsupported");
                    }
                }
                true
            }
            _ => false,
        }
    }

    pub(super) fn start_arena(&mut self) {
        self.cancel_job();
        // asked now, not read from the last frame's: what the memory guard and the
        // ask-first budget say changes with what is loaded
        let mut plan = match self.client.call(Some(SCOPE), "run_plan", self.plan_args()) {
            Ok(plan) => plan,
            Err(e) => {
                self.status = format!("failed: {e:#}");
                return;
            }
        };
        if self.arena.is_empty() || plan_sides(&plan).is_none() {
            self.status = "the arena needs runnable models in every slot (+ adds the highlighted one, - removes the focused slot)".into();
            return;
        }
        if !self.mem_exit_ok && !self.mem_session_ok {
            // the ask-first budget is a setting of the context, and `run_plan` goes by it.
            // The shell still holds the budget itself (`App::mem_limit`, in bytes): where
            // the context has another one it is told, so the plan asks by what the app
            // was given
            let mine = (self.mem_limit != u64::MAX).then(|| self.mem_limit.div_ceil(1 << 20).clamp(1, 1 << 20));
            if plan["ask_first"]["limit_bytes"].as_u64().map(|b| b >> 20) != mine {
                let told = self.client.call(None, "settings_set", json!({"values": {tachibana::settings::key::ARENA_LIMIT_MB: mine.map(|mb| json!(mb)).unwrap_or(json!("off"))}}));
                if let Some(again) = told.ok().and_then(|_| self.client.call(Some(SCOPE), "run_plan", self.plan_args()).ok()) {
                    plan = again;
                }
            }
            let ask = &plan["ask_first"];
            if ask["exceeded"] == true {
                let check = MemCheck {
                    need: ask["estimate_bytes"].as_u64().unwrap_or(0),
                    limit: ask["limit_bytes"].as_u64().unwrap_or(0),
                    items: ask["models"].as_array().into_iter().flatten().map(|m| (m["model_id"].as_str().unwrap_or_default().to_string(), m["bytes"].as_u64().unwrap_or(0))).collect(),
                };
                self.status = format!("not started: these slots would load about {} and the limit is {}", gib(check.need), gib(check.limit));
                self.mem_warn = Some(MemWarn { check, plan: vec![plan], sel: 0, pending: MemPending::Arena, assessment: None });
                return;
            }
            // the governor, asked before anything is loaded
            if plan["preflight"]["verdict"] == "refuse" {
                let a = plan["preflight"]["assessment"].clone();
                self.mem_refused(true, json!({"error": "resource_refused", "message": a["message"], "assessment": a}));
                return;
            }
        }
        self.launch_arena(&plan, false);
    }

    /// Starts the arena run a plan resolved (`run_plan`): a pane for each of its sides,
    /// then `run_start` with the sides as the plan gives them. `force` is one "run anyway"
    /// of the memory dialog.
    fn launch_arena(&mut self, plan: &Value, force: bool) {
        let sides = plan["sides"].as_array().cloned().unwrap_or_default();
        let n = sides.len();
        // one seed for every slot, random mode or not (a random one is the core's to draw)
        let seed = (!self.seed_random[self.view_idx()]).then_some(self.seed);
        self.panes = (0..n.max(2)).map(|_| Pane::empty()).collect();
        for (i, side) in sides.iter().enumerate() {
            let pane = &mut self.panes[i];
            pane.title = format!("{} · {}", slot_label(i), side["display_name"].as_str().unwrap_or_default());
            pane.set_variant(&side["variant"]);
            pane.n64_tps = side["n64_tps"].as_f64();
            pane.active = true;
            pane.model_id = side["model_id"].as_str().unwrap_or_default().to_string();
            pane.seed = seed;
        }
        self.arena_run = n;
        self.arena_table_back = 0;
        self.arena_sum_scroll = 0;
        // (as the loads of the view always were: past the check after "this session" and
        // "until exit")
        let force = force || self.mem_exit_ok || self.mem_session_ok;
        self.run_begin(JobKind::Arena, Some(SCOPE), plan["run_sides"].clone(), force);
    }

    /// The answer to the memory warning, by its place among the dialog's choices
    /// (`choices`): this run, this session, until exit, cancel. What a choice does is its
    /// row's `effect`: the first makes the refused call again past the guard, the next two
    /// are a call (`resources_policy`) made under the scope the row names, and after any
    /// of the three the refused call is made again.
    pub(super) fn mem_choose(&mut self, choice: usize) {
        let Some(w) = self.mem_warn.take() else { return };
        let cap_change = matches!(w.pending, MemPending::ChatCap(_));
        let row = choices(&w.pending).get(choice);
        let scope = match row.map(|r| r.effect) {
            Some(Effect::Local { name: "retry_without_guard" }) => MemScope::Run,
            Some(Effect::Op { op, arguments }) => {
                let args = arguments();
                let lasts = if args["scope"] == "process" { MemScope::Exit } else { MemScope::Session };
                if let Err(e) = self.client.call(row.and_then(|r| r.scope), op, args) {
                    self.status = format!("memory guard: {e:#}");
                }
                lasts
            }
            _ => {
                self.status = if cap_change { "context cap left as it was: nothing was reserved".into() } else { "run cancelled: nothing was loaded".into() };
                return;
            }
        };
        match scope {
            MemScope::Run => {}
            // the choice's call has set the scope of the bus it names: the readout follows
            MemScope::Session => self.mem_refresh(),
            MemScope::Exit => {
                self.mem_exit_ok = true;
                self.mem_refresh();
            }
        }
        let place = match w.pending {
            MemPending::Arena => {
                if scope == MemScope::Session {
                    self.mem_session_ok = true;
                }
                if let Some(plan) = w.plan.first() {
                    self.launch_arena(plan, scope == MemScope::Run);
                }
                "until you leave the arena"
            }
            MemPending::Lab { op, mut args } => {
                if scope == MemScope::Run {
                    if let Some(o) = args.as_object_mut() {
                        o.insert(tachibana::resources::OVERRIDE_FIELD.into(), json!("off"));
                    }
                }
                if let Some(op) = ops::find_op(op) {
                    self.lab_start(op, args);
                }
                "for the lab tab"
            }
            MemPending::Rerun => {
                if scope == MemScope::Run {
                    self.mem_run_ok = true;
                }
                self.run_current();
                "for the playground, chat and eval views"
            }
            MemPending::ChatCap(cap) => {
                // "this change" covers the raise itself: the session's reservation grows
                // past the check, and a turn at this cap asks for nothing more
                self.chat_set_cap(cap, scope == MemScope::Run);
                "for the playground, chat and eval views"
            }
        };
        // "this run" is that run's alone: a run that did not start cannot pass it on
        self.mem_run_ok = false;
        let (did, once) = if cap_change { ("context cap raised anyway", "this change only") } else { ("running anyway", "this run only") };
        self.status = match scope {
            MemScope::Run => format!("{did} ({once})"),
            MemScope::Session => format!("{did}; the memory check is off {place}"),
            MemScope::Exit => format!("{did}; the memory check is off until exit"),
        };
    }

    /// A load the governor refused: the dialog, with the run to start again.
    pub(super) fn mem_refused(&mut self, arena: bool, refusal: Value) {
        let a = &refusal["assessment"];
        let need = a["needed_bytes"].as_u64().unwrap_or(0);
        let check = MemCheck { need, limit: a["available_bytes"].as_u64().unwrap_or(0), items: vec![(a["plan"].as_str().unwrap_or("this run").to_string(), need)] };
        // the arena's run is started again from its plan, any other view's by its run button
        let plan = if arena { self.client.call(Some(SCOPE), "run_plan", self.plan_args()).ok().filter(|p| plan_sides(p).is_some()) } else { None };
        let (pending, plan) = match plan {
            Some(p) => (MemPending::Arena, vec![p]),
            None => (MemPending::Rerun, Vec::new()),
        };
        self.status = "not started: refused by the memory guard".into();
        self.mem_warn = Some(MemWarn { check, plan, sel: 0, pending, assessment: Some(refusal) });
    }

    /// A raise of the chat's context cap the governor refused: the dialog, with the cap to
    /// set when the answer is "anyway". The cap stays as it was until then.
    pub(super) fn mem_cap_refused(&mut self, cap: usize, refusal: Value) {
        let a = &refusal["assessment"];
        let need = a["needed_bytes"].as_u64().unwrap_or(0);
        let check = MemCheck { need, limit: a["available_bytes"].as_u64().unwrap_or(0), items: vec![(a["plan"].as_str().unwrap_or("chat").to_string(), need)] };
        self.status = format!("ctx cap not raised to {cap}: refused by the memory guard");
        self.mem_warn = Some(MemWarn { check, plan: Vec::new(), sel: 0, pending: MemPending::ChatCap(cap), assessment: Some(refusal) });
    }

    /// Keys while the memory warning is up. It blocks everything else.
    pub(super) fn mem_key(&mut self, k: &KeyEvent) -> bool {
        let Some(w) = self.mem_warn.as_mut() else { return false };
        match k.code {
            KeyCode::Up => w.sel = w.sel.saturating_sub(1),
            KeyCode::Down | KeyCode::Tab => w.sel = (w.sel + 1).min(choices(&w.pending).len().saturating_sub(1)),
            KeyCode::Enter => {
                let sel = w.sel;
                self.mem_choose(sel);
            }
            // the terminal's own second key for Cancel, the last choice
            KeyCode::Char('c') => {
                let last = choices(&w.pending).len().saturating_sub(1);
                self.mem_choose(last);
            }
            // a choice by the key its row has (`1`, `2`, `3`, `Esc`)
            code => {
                let named = choices(&w.pending).iter().position(|c| match code {
                    KeyCode::Char(ch) => c.key.len() == 1 && c.key.starts_with(ch),
                    KeyCode::Esc => c.key == "Esc",
                    _ => false,
                });
                if let Some(i) = named {
                    self.mem_choose(i);
                }
            }
        }
        true
    }
}

// ---- rendering ---------------------------------------------------------------------------
//
// The arena's columns: from 100 columns the pick column (the model list, 37 cells; 58 from
// 180) and the work column; from 160 the token table is a column of its own beside the
// panes, with the run settings under it (the strip holds only buttons there). Below 100
// there is no pick column, which is what keeps both slots in sight at 80: the model list is
// a popup.
//
// A column starts at its caret column; text starts two cells right of it and the column's
// last cell is the gutter of its scrollbar. Colours are roles of the theme.

/// The narrowest pane whose foot holds everything it says after a run: a speed of four
/// digits, the token count, `winner` and the three marks.
const PANE_FOOT: u16 = 39;
/// The token table as a column of its own: its caret column and gutter, the pair view's
/// seven columns, and a token cell of 13 cells on each side (what the table has under the
/// panes at 120 columns).
const TABLE_FULL: u16 = 79;
/// Past this the pair view has nothing more to show (a token cell is 24 cells at most).
const TABLE_MAX: u16 = 101;
/// Rows of the token table column that the table keeps before the run settings under it
/// take a row for the seed's toggle: its title, its header, 32 rows and its foot.
const TABLE_ROWS: u16 = 35;

/// Columns and rows of the pane grid for `n` panes in `area`. A pane is at least `min_w`
/// columns wide and 6 rows high (its slot row, four rows of text, its foot).
fn grid(n: usize, area: Rect, min_w: u16) -> (usize, usize) {
    let max_cols = (area.width / min_w.max(1)).max(1) as usize;
    let max_rows = (area.height as usize / 6).max(1);
    let mut cols = ((n as f64).sqrt().ceil() as usize).clamp(1, max_cols);
    if n == 2 && max_cols >= 2 {
        cols = 2;
    }
    let rows = n.div_ceil(cols).clamp(1, max_rows);
    (cols, rows)
}

/// Where the parts of the arena are in a body of a given size.
pub(super) struct Areas {
    /// From 100 columns: the pick column with the page's margin left of it and its column
    /// rule on its last cell. Below, the model list is a popup.
    pub models: Option<Rect>,
    /// The slot bar: one row above the panes, only while panes are hidden (zoom, or more
    /// slots than the grid holds).
    pub bar: Option<Rect>,
    /// The pane grid.
    pub panes: Rect,
    /// The token table with its title: under the panes, or a column beside them from 160.
    pub table: Rect,
    /// The token table is a column of its own.
    pub beside: bool,
    /// From 160 columns: the run settings under the token table.
    pub run: Option<Rect>,
    /// The prompt: its header rule and its rows of text.
    pub prompt: Rect,
    /// The slots on screen are `first..last`, `cols` to a row.
    pub first: usize,
    pub last: usize,
    pub cols: usize,
}

/// The rows of the work column: (token-table rows, prompt rows, rows of the pane grid).
/// The table wishes for a third of the body (or the "Token table height" setting) and gives
/// way down to 4 rows until a pane has 7 rows of text; then the prompt goes from its rows
/// to 1; in a body shorter still the table gives the rest.
fn budget(h: u16, table_wish: Option<u16>, prompt_rows: u16, bar: u16, beside: bool) -> (u16, u16, u16) {
    let mut t = if beside { 0 } else { table_wish.unwrap_or(h / 3).max(1) };
    let mut p = prompt_rows.clamp(1, 3);
    // rows of text of a pane in a grid of one row: what is left less its slot row and foot
    let text = |t: u16, p: u16| h as i32 - (p as i32 + 1) - if beside { 0 } else { t as i32 + 3 } - bar as i32 - 2;
    if !beside {
        let floor = 4.min(t);
        while t > floor && text(t, p) < 7 {
            t -= 1;
        }
    }
    while p > 1 && text(t, p) < 3 {
        p -= 1;
    }
    if !beside {
        while t > 1 && text(t, p) < 2 {
            t -= 1;
        }
    }
    (t, p, (text(t, p) + 2).max(0) as u16)
}

pub(super) fn areas(app: &App, body: Rect) -> Areas {
    let n = app.arena.len().max(1);
    let focus = app.arena_focus.min(n - 1);
    let layout = Cols::of(body.width);
    let beside = layout == Cols::Three;
    // two panes side by side, their rule, the table's rule and the table in full
    let two = 2 * PANE_FOOT + 1;
    let abreast = two + 1 + TABLE_FULL;
    // the frame's left margin, the pick column, its rule, the work column. The pick column
    // is the wide one (whole names) only where the work column still holds two panes
    // abreast and the table in full: the arena has three things to show, the playground two
    let pick: u16 = match layout {
        Cols::TwoNarrow => 0,
        _ if body.width >= 58 + 2 + abreast => 58,
        _ => 37,
    };
    let models = (pick > 0).then_some(Rect { x: body.x, y: body.y, width: pick + 2, height: body.height });
    let work_x = body.x + if pick > 0 { pick + 2 } else { 1 };
    let work = Rect { x: work_x, y: body.y, width: body.right().saturating_sub(work_x), height: body.height };
    // from 160 the table is a column beside the panes. For one or two slots, the pair the
    // table compares token by token, it is as wide as its seven columns need with whole
    // tokens: where the work column holds that and two panes whose feet say everything,
    // the panes stand abreast and the two halves share what is left over; where it does
    // not, the two panes stand one above the other (`grid` with `PANE_FOOT`). With more
    // slots the table sums them up in columns that give way, so it takes half of the work
    // column and the grid keeps two panes abreast at least
    let pair = n <= 2;
    let side_w = if !beside {
        0
    } else if !pair {
        (work.width / 2).clamp(62, 80).min(work.width.saturating_sub(61))
    } else if work.width >= abreast {
        let mut t = ((work.width - 1) / 2).clamp(TABLE_FULL, TABLE_MAX).min(work.width - 1 - two);
        // two panes of one width: the cell left over is the table's, or comes from it
        if (work.width - 1 - t) % 2 == 0 {
            t = if t > TABLE_FULL { t - 1 } else { t + 1 };
        }
        t
    } else {
        TABLE_FULL.min(work.width.saturating_sub(1 + PANE_FOOT))
    };
    let left = if beside { Rect { width: work.width - side_w - 1, ..work } } else { work };
    // one above the other: a pane as wide as the column
    let min_pane = match (beside && pair, work.width >= abreast) {
        (true, true) => PANE_FOOT,
        (true, false) => left.width.max(1),
        _ => 30,
    };
    // the rows `playground::draw_prompt` wraps the prompt to in this column
    let prompt_rows = playground::prompt_rows(app, left.width);
    let lay = |bar: u16| {
        let (t, p, panes_h) = budget(left.height, app.arena_table_rows, prompt_rows, bar, beside);
        let panes = Rect { x: left.x, y: left.y + bar, width: left.width, height: panes_h };
        let (cols, rows) = if app.arena_zoom { (1, 1) } else { grid(n, panes, min_pane) };
        let per = (cols * rows).max(1);
        // the page that holds the focused slot; the last page is a full one
        let first = if app.arena_zoom { focus } else { (focus / per * per).min(n.saturating_sub(per)) };
        (t, p, panes, cols, first, (first + per).min(n))
    };
    // the slot bar takes a row only while panes are hidden, and that row may cost a pane row
    let mut bar = 0;
    let mut l = lay(0);
    if l.5 - l.4 < n {
        bar = 1;
        l = lay(1);
    }
    let (t, p, panes, cols, first, last) = l;
    let prompt = Rect { x: left.x, y: left.bottom().saturating_sub(p + 1), width: left.width, height: (p + 1).min(left.height) };
    let (table, run) = if beside {
        let side = Rect { x: work.right() - side_w, y: work.y, width: side_w, height: work.height };
        // the run settings under the table, the seed's toggle on a row of its own where
        // the table keeps its 32 rows beside it
        let full = inspector::run_settings_rows(app);
        let run_h = if side.height >= full + TABLE_ROWS { full } else { full - 1 };
        if side.height >= run_h + 8 {
            (Rect { height: side.height - run_h, ..side }, Some(Rect { y: side.bottom() - run_h, height: run_h, ..side }))
        } else {
            (side, None)
        }
    } else {
        (Rect { x: left.x, y: panes.bottom(), width: left.width, height: prompt.y.saturating_sub(panes.bottom()).min(t + 3) }, None)
    };
    Areas { models, bar: (bar > 0).then_some(Rect { x: left.x, y: left.y, width: left.width, height: 1 }), panes, table, beside, run, prompt, first, last, cols }
}

/// Writes `s` at (x, y), cut at column `end` and at the frame. Returns the column after it.
fn put(f: &mut Frame, x: u16, y: u16, s: &str, style: Style, end: u16) -> u16 {
    let area = f.area();
    let end = end.min(area.right());
    if y < area.y || y >= area.bottom() || x < area.x || x >= end {
        return x;
    }
    f.buffer_mut().set_stringn(x, y, s, (end - x) as usize, style).0
}

fn put_spans(f: &mut Frame, mut x: u16, y: u16, spans: &[Span<'static>], end: u16) -> u16 {
    for s in spans {
        x = put(f, x, y, &s.content, s.style, end);
    }
    x
}

fn width(spans: &[Span<'static>]) -> u16 {
    spans.iter().map(|s| s.content.width()).sum::<usize>() as u16
}

fn bold(r: Role) -> Style {
    fg(r).add_modifier(Modifier::BOLD)
}

/// `s` in at most `w` columns, with `…` where it was cut.
fn cut(s: &str, w: usize) -> String {
    fit(s, w).trim_end().to_string()
}

/// What is drawn at a cell.
fn symbol_at(f: &mut Frame, x: u16, y: u16) -> String {
    f.buffer_mut().cell((x, y)).map(|c| c.symbol().to_string()).unwrap_or_default()
}

/// SEAM (arena to playground): the pick column, which is the playground's to draw: the model list and
/// the detail of the highlighted model. `area` is the column with the page's margin left of
/// it and the cell of its column rule right of it. The one place the arena asks for it.
fn draw_models(f: &mut Frame, app: &App, area: Rect, body: Rect) {
    // the rule first: a header rule of the column joins it
    ui::column_rule(f, area.right() - 1, body);
    playground::draw_sidebar(f, app, area);
}

/// SEAM (shell to view): the arena's one entry point. `body` is the whole body of the
/// frame.
pub fn draw(f: &mut Frame, app: &App, body: Rect) {
    let a = areas(app, body);
    let narrow = a.models.is_none();
    let state = &app.arena_ui;
    state.narrow.set(narrow);
    // the popup opens when the focus comes to the model list and closes when it leaves, and
    // when a run starts (a double click on a model, the run button): the panes are the news
    let was = state.seen.replace(Some(app.focus));
    let popup = narrow && app.focus == Focus::Normal && !app.busy() && (state.popup.get() || was.is_some_and(|f| f != Focus::Normal));
    state.popup.set(popup);

    if let Some(m) = a.models {
        draw_models(f, app, m, body);
    }
    if a.beside {
        ui::column_rule(f, a.table.x - 1, body);
    }
    // without a pick column the keys of the model list act on the panes: they show the focus
    let keyboard = app.focus == Focus::Output || (narrow && app.focus == Focus::Normal && !popup);
    {
        let mut reg = app.regions.borrow_mut();
        let top = a.bar.map(|b| b.y).unwrap_or(a.panes.y);
        let whole = Rect { x: a.panes.x, y: top, width: a.panes.width, height: a.panes.bottom().saturating_sub(top) };
        if let Some(m) = a.models {
            // the pick column, without the page's margin and its rule
            reg.pane(Rect { x: m.x + 1, y: m.y, width: m.width.saturating_sub(2), height: m.height }, Focus::Normal);
        } else if !popup {
            reg.pane(whole, Focus::Normal);
        }
        reg.pane(whole, Focus::Output);
        reg.pane(a.table, Focus::Table);
    }
    if let Some(bar) = a.bar {
        draw_bar(f, app, bar, &a);
    }
    let joins = draw_panes(f, app, &a, keyboard);
    {
        // `?` with the panes focused explains the focused slot: its pane is declared last
        let mut reg = app.regions.borrow_mut();
        if let Some(r) = reg.find(&Hit::Pane(app.arena_focus.min(app.arena.len().saturating_sub(1)))) {
            if narrow && !popup {
                reg.pane(r, Focus::Normal);
            }
            reg.pane(r, Focus::Output);
        }
    }
    draw_table(f, app, a.table, a.beside, &joins);
    if let Some(run) = a.run {
        inspector::run_settings(f, app, run, inspector::Head::Rule);
    }
    playground::draw_prompt(f, app, a.prompt);
    if popup {
        draw_models_popup(f, app, body);
    }
}

/// The model list as a popup, below 100 columns: a box over the left of the body with a
/// row per model (its name, the letters of the slots it is in, its architecture) and its
/// figures under it. It has the keyboard while it is up, so its cursor row is filled. A
/// click beside it closes it, as Esc does.
fn draw_models_popup(f: &mut Frame, app: &App, body: Rect) {
    let rect = Rect { x: body.x + 1, y: body.y, width: 44.min(body.width.saturating_sub(2)), height: body.height };
    {
        let mut reg = app.regions.borrow_mut();
        // what it covers has no balloon and does not scroll: the list is on top
        let covered = |r: &Rect| r.intersection(rect).area() > 0;
        reg.tips.retain(|(r, _)| !covered(r));
        reg.scrolls.retain(|(r, _)| !covered(r));
        // a click beside it is Esc (the hints row sends keys the same way); inside it, a
        // click that hits no row does nothing
        reg.hit(body, Hit::Hint(KeyCode::Esc, KeyModifiers::NONE));
        reg.hit(rect, Hit::OverlayBody(Overlay::Ctx));
        reg.pane(rect, Focus::Normal);
    }
    let n = app.entries.len();
    let inside = widgets::boxed(f, rect, &format!("Models  {n}"), Role::Muted);
    if inside.width < 8 || inside.height == 0 {
        return;
    }
    let raised = |r: Role| on(r, Role::Raised);
    let (x, end) = (inside.x, inside.right() - 1);
    if n == 0 {
        put(f, x + 2, inside.y, "no models found", raised(Role::Faint), end);
        return;
    }
    // two rows a model while they all fit, else one, and the cursor row keeps its figures
    let h = inside.height as usize;
    let sel = app.sel.min(n - 1);
    let roomy = 2 * n <= h;
    let rows_of = |i: usize| if roomy || i == sel { 2 } else { 1 };
    let mut first = 0;
    while first < sel && (first..=sel).map(rows_of).sum::<usize>() > h {
        first += 1;
    }
    let mut reg = app.regions.borrow_mut();
    reg.scroll(inside, Scroll::Models);
    let mut y = inside.y;
    let mut shown = 0;
    for (i, e) in app.entries.iter().enumerate().skip(first) {
        let rows = rows_of(i) as u16;
        if y + rows > inside.bottom() {
            break;
        }
        shown += 1;
        let on_cursor = i == sel;
        let bg = if on_cursor { Role::Sel } else { Role::Raised };
        let row = Rect { x, y, width: end - x, height: 1 };
        if on_cursor {
            for ry in y..y + rows {
                put(f, x, ry, &" ".repeat(row.width as usize), on(Role::Text, bg), end);
            }
            put(f, x, y, glyph::CARET, on(Role::Focus, bg).add_modifier(Modifier::BOLD), end);
        }
        // the letters of the slots the model is in, then its architecture
        let letters: Vec<String> = app.arena.iter().enumerate().filter(|(_, s)| s.model == e.id).map(|(j, _)| slot_label(j)).collect();
        // the badge is the word `models` has for the model (`tag`), with the terminal's mark
        let tag = ops::model_ops::tag(e);
        let (badge, role) = if e.runnable() { (tag.to_string(), if e.is_moe() { Role::Moe } else { Role::Dense }) } else { (format!("{} {tag}", glyph::REMOVE), Role::Error) };
        let mut tail = cut(&letters.join(" "), 9);
        if !tail.is_empty() {
            tail.push(' ');
        }
        let tw = (tail.width() + badge.width()) as u16;
        let name_w = (end.saturating_sub(x + 2 + tw + 1)) as usize;
        let name_style = on(if e.runnable() { Role::Text } else { Role::Faint }, bg);
        put(f, x + 2, y, &cut(&e.display_name, name_w), if on_cursor { name_style.add_modifier(Modifier::BOLD) } else { name_style }, end);
        let tx = end.saturating_sub(tw);
        let bx = put(f, tx, y, &tail, on(Role::Text, bg).add_modifier(Modifier::BOLD), end);
        put(f, bx, y, &badge, on(role, bg), end);
        if rows == 2 {
            // what belongs to the console in its role, the rest plain
            let mut cx = x + 4;
            for (value, unit, role) in [(ui::opt(e.n64_tps, 1), " tok/s", Role::N64), (ui::opt(e.rdram_mb, 2), " MB", Role::N64), (format!("CE {}", ui::opt(e.val_ce, 3)), "", Role::Muted)] {
                cx = put(f, cx, y + 1, &format!("{value}{unit}"), on(role, bg), end) + 2;
            }
        }
        let whole = Rect { height: rows, ..row };
        reg.hit(whole, Hit::Model(i));
        reg.tip(row, Tip::Action("model.actions"));
        y += rows;
    }
    drop(reg);
    widgets::scrollbar(f, app, end, inside.y, inside.height, n, shown.clamp(1, n), first, Scroll::Models);
    widgets::fill(f, Rect { x: end, y: inside.y, width: 1, height: inside.height }, Role::Raised);
}

/// The slot bar, `A  B  [C]  D  +`: every slot by its letter, the focused one in brackets,
/// the ones without a pane on screen muted, and `+` to add the highlighted model.
fn draw_bar(f: &mut Frame, app: &App, bar: Rect, a: &Areas) {
    let n = app.arena.len();
    let focus = app.arena_focus.min(n.saturating_sub(1));
    let end = bar.right().saturating_sub(1);
    let label = |i: usize| if i == focus { format!("[{}]", slot_label(i)) } else { slot_label(i) };
    // all of them when they fit, else the run around the focused one
    let room = (end.saturating_sub(bar.x + 2 + 5)) as usize;
    let span = |from: usize, to: usize| (from..to).map(|i| label(i).width() + 2).sum::<usize>();
    let (mut from, mut to) = (0, n);
    while span(from, to) > room && to - from > 1 {
        if to - 1 > focus && (to - 1 - focus >= focus - from || from == focus) {
            to -= 1;
        } else {
            from += 1;
        }
    }
    let mut reg = app.regions.borrow_mut();
    let mut x = bar.x + 2;
    if from > 0 {
        x = put(f, x, bar.y, glyph::ELLIPSIS, fg(Role::Muted), end) + 1;
    }
    for i in from..to {
        let text = label(i);
        let style = if i == focus { bold(Role::Text) } else if (a.first..a.last).contains(&i) { fg(Role::Text) } else { fg(Role::Muted) };
        let r = Rect { x, y: bar.y, width: text.width() as u16, height: 1 };
        x = put(f, x, bar.y, &text, style, end) + 2;
        reg.hit(r, Hit::Slot { slot: i, part: SlotPart::Focus });
    }
    if to < n {
        x = put(f, x, bar.y, glyph::ELLIPSIS, fg(Role::Muted), end) + 2;
    }
    if x < end {
        let r = Rect { x, y: bar.y, width: 1, height: 1 };
        x = put(f, x, bar.y, "+", fg(Role::Text), end) + 2;
        reg.hit(r, Hit::SlotAdd);
        reg.tip(r, Tip::Action("arena.slot.add"));
    }
    // what the bar is there for, at its right end when there is room
    let why = if app.arena_zoom {
        "zoomed".to_string()
    } else if a.last.saturating_sub(a.first) <= 1 {
        format!("slot {} of {n}", slot_label(a.first))
    } else {
        format!("slots {} to {} of {n}", slot_label(a.first), slot_label(a.last - 1))
    };
    let wx = end.saturating_sub(why.width() as u16);
    if wx > x {
        put(f, wx, bar.y, &why, fg(Role::Muted), end);
    }
}

/// What slot `i` runs as its title says it: the precision, the MoE top-k, and whether the
/// slot has a setting of its own. A pane that ran says what it ran.
fn variant(app: &App, i: usize, plan: &Option<Vec<Value>>) -> (String, Option<usize>, bool) {
    let slot = app.arena.get(i);
    let own = slot.map(|s| s.quant.is_some() || s.k.is_some()).unwrap_or(false);
    if let Some((quant, k)) = app.panes.get(i).filter(|p| p.active).and_then(|p| p.ran.as_ref()) {
        return (quant.clone(), *k, own);
    }
    match plan.as_ref().and_then(|p| p.get(i)) {
        Some(side) => {
            let (quant, k) = playground::variant_parts(&side["variant"]);
            (quant, k, own)
        }
        None => (slot.and_then(|s| s.quant).unwrap_or(app.quant()).label().to_string(), slot.and_then(|s| s.k), own),
    }
}

fn variant_text(v: &(String, Option<usize>, bool)) -> String {
    match v.1 {
        Some(k) => format!("{} k={k}", v.0),
        None => v.0.clone(),
    }
}

/// The pane grid: the slots `a.first..a.last`, `a.cols` to a row, a rule between two panes.
/// A pane of the first row has its slot on a title row, one of a lower row on a header
/// rule. Returns the columns of the last row's rules, which the section below joins.
fn draw_panes(f: &mut Frame, app: &App, a: &Areas, keyboard: bool) -> Vec<u16> {
    let shown = a.last.saturating_sub(a.first);
    if shown == 0 || a.panes.height == 0 || a.panes.width == 0 {
        return Vec::new();
    }
    let plan = app.arena_plan();
    let rows = shown.div_ceil(a.cols).max(1) as u16;
    let rule = fg(Role::Rule);
    let mut above: Vec<u16> = Vec::new();
    let mut y = a.panes.y;
    for r in 0..rows {
        let h = a.panes.height / rows + u16::from(r < a.panes.height % rows);
        let in_row = (shown - r as usize * a.cols).min(a.cols) as u16;
        let avail = a.panes.width.saturating_sub(in_row - 1);
        let mut x = a.panes.x;
        let mut rules: Vec<u16> = Vec::new();
        for c in 0..in_row {
            let w = avail / in_row + u16::from(c < avail % in_row);
            draw_slot(f, app, a.first + r as usize * a.cols + c as usize, Rect { x, y, width: w, height: h }, r > 0, &plan, keyboard);
            x += w;
            if c + 1 < in_row {
                for ry in y + u16::from(r > 0)..y + h {
                    put(f, x, ry, glyph::VRULE, rule, x + 1);
                }
                rules.push(x);
                x += 1;
            }
        }
        if r > 0 {
            // where the rules of the two rows of panes meet the header rules between them
            for &jx in &rules {
                put(f, jx, y, if above.contains(&jx) { "┼" } else { "┬" }, rule, jx + 1);
            }
            for &jx in above.iter().filter(|jx| !rules.contains(jx)) {
                if symbol_at(f, jx, y) == glyph::RULE {
                    put(f, jx, y, "┴", rule, jx + 1);
                }
            }
            // and the column rules either side of the panes
            if a.panes.x > 0 && symbol_at(f, a.panes.x - 1, y) == glyph::VRULE {
                put(f, a.panes.x - 1, y, "├", rule, a.panes.x);
            }
            if symbol_at(f, a.panes.right(), y) == glyph::VRULE {
                put(f, a.panes.right(), y, "┤", rule, a.panes.right() + 1);
            }
        }
        above = rules;
        y += h;
    }
    above
}

/// What a pane says before its slot has run.
pub(super) const IDLE: &str = "not run yet";

/// One pane: its slot on the first row (letter, model, variant), the output, and a foot
/// with the speed, the token count, the winner mark and the slot's move and remove marks.
fn draw_slot(f: &mut Frame, app: &App, i: usize, rect: Rect, on_rule: bool, plan: &Option<Vec<Value>>, keyboard: bool) {
    if rect.width < 4 || rect.height == 0 {
        return;
    }
    let focused = i == app.arena_focus.min(app.arena.len().saturating_sub(1));
    // the pane first, its parts over it: a click on the output focuses the slot
    app.regions.borrow_mut().hit(rect, Hit::Pane(i));
    draw_slot_title(f, app, i, rect, on_rule, plan, focused, keyboard);
    if rect.height < 2 {
        return;
    }
    let text = Rect { x: rect.x + 2, y: rect.y + 1, width: rect.width - 3, height: rect.height - 2 };
    let pane = app.panes.get(i).filter(|p| p.active);
    let mut back = 0;
    match pane {
        Some(p) if text.height > 0 => {
            let lines = pane_lines(app, p, text.width as usize);
            let (h, total) = (text.height as usize, lines.len());
            let max_back = total.saturating_sub(h);
            back = p.scroll_back.min(max_back);
            app.regions.borrow_mut().scroll(text, Scroll::Pane(i, max_back));
            let start = total.saturating_sub(h + back);
            for (row, line) in lines.iter().skip(start).take(h).enumerate() {
                put_spans(f, text.x, text.y + row as u16, &line.spans, text.right());
            }
            widgets::scrollbar(f, app, rect.right() - 1, text.y, text.height, total, h, start, Scroll::Pane(i, max_back));
        }
        Some(_) => {}
        // a slot that has not run says so in one line: its first row already says what it
        // would run, and that row's balloon has the name in full
        None => {
            let (words, role) = match plan.as_ref().and_then(|p| p.get(i)) {
                Some(_) => (IDLE.to_string(), Role::Faint),
                None => (format!("{} no runnable model in this slot ({})", glyph::REMOVE, app.arena.get(i).map(|s| s.model.as_str()).unwrap_or("?")), Role::Error),
            };
            for (row, line) in ui::wrap_words(&[(words, fg(role))], text.width as usize).iter().take(text.height as usize).enumerate() {
                put_spans(f, text.x, text.y + row as u16, &line.spans, text.right());
            }
        }
    }
    draw_slot_foot(f, app, i, Rect { x: text.x, y: rect.bottom() - 1, width: text.width, height: 1 }, pane, back, focused);
}

/// The slot of a pane on its first row: `▸ A  k4-MoE (Phase 1 A10)   N64-QAT k=4`. The
/// caret marks the focused slot (bold while the panes have the keyboard); the variant is
/// what the slot really runs, bold when the slot has a setting of its own. A click on the
/// name focuses the slot, on the precision or the top-k steps the slot's own.
#[allow(clippy::too_many_arguments)]
fn draw_slot_title(f: &mut Frame, app: &App, i: usize, rect: Rect, on_rule: bool, plan: &Option<Vec<Value>>, focused: bool, keyboard: bool) {
    let (x, y) = (rect.x, rect.y);
    // the last cell is the gutter; on a header rule one more cell of rule closes the row
    let end = rect.right() - 1 - u16::from(on_rule);
    let text = fg(Role::Text);
    if on_rule {
        for cx in x..rect.right() {
            put(f, cx, y, glyph::RULE, fg(Role::Rule), rect.right());
        }
        put(f, x + 1, y, " ", text, end);
    }
    if focused {
        put(f, x, y, glyph::CARET, if keyboard { bold(Role::Focus) } else { fg(Role::Muted) }, end);
    }
    let slot = app.arena.get(i);
    let entry = slot.and_then(|s| app.entry(&s.model));
    let name = entry.map(|e| e.display_name.clone()).or_else(|| slot.map(|s| s.model.clone())).unwrap_or_default();
    let v = variant(app, i, plan);
    let vtext = variant_text(&v);
    let label = slot_label(i);
    let tx = x + 2;
    let room = end.saturating_sub(tx) as usize;
    // the variant keeps its place at the right end; the name takes what is left
    let show_variant = room >= label.width() + 2 + vtext.width();
    let name_room = room.saturating_sub(label.width() + 2 + if show_variant { vtext.width() + 2 } else { 0 });
    let shown_name = if name_room >= 3 { cut(&name, name_room) } else { String::new() };
    let mut cx = put(f, tx, y, &label, if focused && keyboard { bold(Role::Focus) } else { bold(Role::Text) }, end);
    if !shown_name.is_empty() {
        cx = put(f, cx, y, "  ", text, end);
        cx = put(f, cx, y, &shown_name, bold(if entry.map(|e| e.runnable()).unwrap_or(false) { Role::Text } else { Role::Faint }), end);
    }
    if on_rule {
        put(f, cx, y, " ", text, end);
    }
    let mut reg = app.regions.borrow_mut();
    let head = Rect { x, y, width: cx.saturating_sub(x), height: 1 };
    reg.hit(head, Hit::Slot { slot: i, part: SlotPart::Focus });
    // computed text: the whole of what the row had to cut
    reg.tip(head, Tip::Text(format!("Slot {label}  {name}\n{}  {vtext}", slot.map(|s| s.model.as_str()).unwrap_or("?"))));
    if !show_variant {
        return;
    }
    let role = if v.0 == "FP32" { Role::Fp32 } else { Role::N64 };
    let style = if v.2 { bold(role) } else { fg(role) };
    let vx = end - vtext.width() as u16;
    if on_rule {
        // a blank each side of it; the row's last cell stays rule
        put(f, vx - 1, y, " ", text, end);
        put(f, end, y, " ", text, end + 1);
    }
    put(f, vx, y, &vtext, style, end);
    let qw = v.0.width() as u16;
    let quant = Rect { x: vx, y, width: qw, height: 1 };
    reg.hit(quant, Hit::Slot { slot: i, part: SlotPart::Quant });
    reg.tip(quant, Tip::Action("arena.slot.precision"));
    if v.1.is_some() {
        let k = Rect { x: vx + qw + 1, y, width: end.saturating_sub(vx + qw + 1), height: 1 };
        reg.hit(k, Hit::Slot { slot: i, part: SlotPart::K });
        reg.tip(k, Tip::Action("arena.slot.top_k"));
    }
}

/// The foot of a pane: `903 tok/s Mac  32 tok  winner  ◂ ▸  ×`. What does not fit goes in
/// this order: the prompt timing, the scroll mark, the N64 rate, why it stopped, the winner
/// mark (F5 and the Flags menu do the same), the token count, the speed. The marks that
/// move and remove the slot stay, closer together in a narrow pane.
fn draw_slot_foot(f: &mut Frame, app: &App, i: usize, row: Rect, pane: Option<&Pane>, back: usize, focused: bool) {
    // `◂ ▸  ×`, or `◂ ▸ ×` and one blank before it where the full foot does not fit: in a
    // narrow pane, and where a four-digit speed would otherwise cost the winner mark
    let needed = pane.map(|p| {
        let shown = p.toks[..p.shown()].iter().filter(|t| !t.marker).count();
        let total = p.sampled();
        let count = if shown < total { format!("{shown}/{total}") } else { shown.to_string() };
        let can_win = i < app.arena_run && app.arena_run >= 2 && p.done.is_some();
        let mark = if p.flagged == Some("winner") { 8 } else { 6 };
        format!("{:.0} tok/s Mac", p.mac_tps).width() + 2 + count.width() + 4 + if can_win { 2 + mark } else { 0 }
    });
    let wide = row.width >= 37 && needed.map(|n| n + 2 + 6 <= row.width as usize).unwrap_or(true);
    let (marks, gap): (u16, u16) = if wide { (6, 2) } else { (5, 1) };
    if row.width < marks {
        return;
    }
    let n = app.arena.len();
    let end = row.right();
    let mx = end - marks;
    {
        // the marks act on their own slot; the arrows of the focused one are the keys < >
        let can = |ok: bool| fg(if ok && n > 1 { if focused { Role::Muted } else { Role::Faint } } else { Role::Faint });
        put(f, mx, row.y, glyph::BACK, can(i > 0), end);
        put(f, mx + 2, row.y, glyph::CARET, can(i + 1 < n), end);
        put(f, end - 1, row.y, glyph::REMOVE, fg(if n > 1 { Role::Muted } else { Role::Faint }), end);
        let mut reg = app.regions.borrow_mut();
        for (at, w, part, id) in [(0, 2, SlotPart::Left, "arena.slot.left"), (2, 2, SlotPart::Right, "arena.slot.right"), (4, marks - 4, SlotPart::Remove, "arena.slot.remove")] {
            let r = Rect { x: mx + at, y: row.y, width: w, height: 1 };
            reg.hit(r, Hit::Slot { slot: i, part });
            reg.tip(r, Tip::Action(id));
        }
    }
    let Some(p) = pane else { return };
    let (text, muted) = (fg(Role::Text), fg(Role::Muted));
    let shown = p.toks[..p.shown()].iter().filter(|t| !t.marker).count();
    let total = p.sampled();
    let mut groups: Vec<(u8, Vec<Span<'static>>)> = vec![(0, vec![sp(format!("{:.0}", p.mac_tps), text), sp(" tok/s Mac", muted)])];
    groups.push((1, vec![sp(if shown < total { format!("{shown}/{total}") } else { shown.to_string() }, text), sp(" tok", muted)]));
    // a finished run of two slots or more can be given a winner
    let can_win = i < app.arena_run && app.arena_run >= 2 && p.done.is_some();
    let won = p.flagged == Some("winner");
    let mark = if won { format!("{} winner", glyph::BEST) } else { "winner".to_string() };
    if can_win {
        groups.push((2, vec![sp(mark.clone(), if won { bold(Role::Good) } else { muted })]));
    }
    if let Some(r) = p.done.filter(|_| shown >= total) {
        groups.push((3, vec![sp(r.label(), muted)]));
    }
    if let Some(tps) = p.n64_tps {
        groups.push((4, vec![sp(format!("{tps:.1} tok/s N64"), fg(Role::N64))]));
    }
    if back > 0 {
        groups.push((5, vec![sp(format!("↑{back}"), muted)]));
    }
    if let Some((tokens, secs, dropped)) = p.prime {
        let mut v = vec![sp(format!("prompt {tokens} tok in {:.0} ms", secs * 1e3), muted)];
        if dropped > 0 {
            v.push(sp(format!("  ! {dropped} dropped"), fg(Role::Warn)));
        }
        groups.push((6, v));
    }
    let spans = widgets::fit_parts_gap(groups, mx.saturating_sub(row.x + gap) as usize, 2, text);
    let mut x = row.x;
    for s in &spans {
        if can_win && s.content == mark.as_str() {
            let r = Rect { x, y: row.y, width: s.content.width() as u16, height: 1 };
            let mut reg = app.regions.borrow_mut();
            reg.hit(r, Hit::ArenaWin(i));
            reg.tip(r, Tip::Action("flags.good"));
        }
        x = put(f, x, row.y, &s.content, s.style, mx);
    }
}

/// The style of one piece of a pane's stream: the mark of a retune, a control token, a
/// token in its log-probability's heat step, or plain.
fn tok_style(app: &App, t: &Tok) -> Style {
    if t.marker {
        bold(Role::Muted)
    } else if t.special {
        fg(Role::Faint)
    } else if app.heat {
        fg(theme::heat(t.stat.logprob))
    } else {
        fg(Role::Text)
    }
}

/// The stream of one pane as wrapped lines: the prompt as fed (muted), then the output.
fn pane_lines(app: &App, pane: &Pane, width: usize) -> Vec<Line<'static>> {
    let mut segs: Vec<(String, Style)> = Vec::new();
    for (text, special) in &pane.prefix {
        segs.push((text.clone(), fg(if *special { Role::Faint } else { Role::Muted })));
    }
    let shown = pane.shown();
    for t in &pane.toks[..shown] {
        segs.push((t.text.clone(), tok_style(app, t)));
    }
    if pane.active && (pane.done.is_none() || shown < pane.toks.len()) {
        let lit = (app.started.elapsed().as_millis() / 400) % 2 == 0;
        segs.push((if lit { glyph::CURSOR.into() } else { " ".into() }, fg(Role::Busy)));
    }
    ui::wrap_words(&segs, width.max(1))
}

/// The token table: its title (a title row at the top of its own column, a header rule
/// under the panes) with the two modes at its right end, then one pair token by token or
/// every slot summed up.
fn draw_table(f: &mut Frame, app: &App, rect: Rect, top: bool, joins: &[u16]) {
    if rect.width < 8 || rect.height == 0 {
        return;
    }
    let focused = app.focus == Focus::Table;
    let nway = app.arena_nway_shown();
    let (pa, pb) = app.arena_pair();
    let pair = format!("pair {}/{}", slot_label(pa), slot_label(pb));
    const NAME: &str = "Token compare";
    const UNIT: &str = "in nats";
    const ALL: &str = "all slots";
    let meta = [sp(UNIT, fg(Role::Faint))];
    // the mode in force is bold, the other one muted
    let mode = |is_on: bool| if is_on { bold(Role::Text) } else { fg(Role::Muted) };
    let right = [sp(pair.clone(), mode(!nway)), sp("   ", fg(Role::Text)), sp(ALL, mode(nway))];
    let (x, y) = (rect.x, rect.y);
    let end = rect.right().min(f.area().right());
    let after_name = x + 2 + (NAME.width() + 2 + UNIT.width()) as u16 + 1;
    let rw = width(&right);
    // where the modes are, when they fit beside the name
    let modes = if top {
        widgets::title_in(f, x, y, rect.width, NAME, &meta, focused);
        let rx = end.saturating_sub(1 + rw);
        (rx > after_name).then(|| {
            put_spans(f, rx, y, &right, end);
            rx
        })
    } else {
        widgets::header(f, x, y, rect.width, NAME, &meta, &right, focused);
        for &jx in joins {
            if symbol_at(f, jx, y) == glyph::RULE {
                put(f, jx, y, "┴", fg(Role::Rule), jx + 1);
            }
        }
        // as `widgets::header` places them: a blank each side and one cell of rule after
        (end > rw + 3 && end - rw - 3 > after_name).then(|| end - rw - 2)
    };
    if let Some(rx) = modes {
        let mut reg = app.regions.borrow_mut();
        let pw = pair.width() as u16;
        for (r, to_all) in [(Rect { x: rx, y, width: pw, height: 1 }, false), (Rect { x: rx + pw + 3, y, width: ALL.width() as u16, height: 1 }, true)] {
            reg.hit(r, Hit::ArenaTab(to_all));
            reg.tip(r, Tip::Action("arena.table"));
        }
    }
    if rect.height < 2 || rect.width < 6 {
        return;
    }
    let inner = Rect { x: x + 2, y: y + 1, width: rect.width - 3, height: rect.height - 1 };
    let gutter = rect.right() - 1;
    if nway {
        draw_summary(f, app, inner, gutter);
    } else {
        draw_pair(f, app, inner, gutter, pa, pb);
    }
}

/// One line of words in an empty table.
fn empty_table(f: &mut Frame, inner: Rect, words: &str) {
    put(f, inner.x, inner.y, &cut(words, inner.width as usize), fg(Role::Faint), inner.right());
}

/// A cell of numbers right-aligned in `w` columns: the padding plain, the number styled (a
/// heat step is underlined or reversed without colour, and the blanks must not be).
fn num(s: String, w: usize, style: Style) -> [Span<'static>; 2] {
    [sp(" ".repeat(w.saturating_sub(s.width())), fg(Role::Text)), sp(s, style)]
}

/// Every slot of the last run on a row (the columns that fit, by what they are worth) and
/// the share of positions at which two slots chose the same token.
fn draw_summary(f: &mut Frame, app: &App, inner: Rect, gutter: u16) {
    let s = app.arena_summary();
    let w = inner.width as usize;
    let n = s.rows.len();
    if n == 0 {
        empty_table(f, inner, "Run the arena to compare every slot.");
        return;
    }
    let (text, muted) = (fg(Role::Text), fg(Role::Muted));
    // the heads are the shared table's (`describe`'s `columns.arena_summary`): the slot,
    // what it ran and its model, then the figures
    let heads = tachibana::ui::ARENA_SUMMARY_COLUMNS;
    let head_of = |i: usize| heads.get(i).map(|c| c.label).unwrap_or_default();
    // the columns between the name and the shares: (width, what it is worth)
    const COLS: [(usize, u8); 7] = [(4, 5), (7, 1), (7, 2), (6, 6), (9, 3), (9, 4), (10, 0)];
    // the slot, what it ran (`N64-QAT k=4`), its model
    const VARIANT: usize = 11;
    const NAME_MIN: usize = 8;
    let base = 4 + 2 + VARIANT + 2 + NAME_MIN;
    // as many share columns as fit beside the name and the first difference
    let shares = n.min(w.saturating_sub(base + 2 + 12) / 5);
    let mut left = w.saturating_sub(base + if shares > 0 { 2 + shares * 5 } else { 0 });
    let mut keep = [false; COLS.len()];
    let mut order: Vec<usize> = (0..COLS.len()).collect();
    order.sort_by_key(|&i| COLS[i].1);
    for i in order {
        if COLS[i].0 + 2 <= left {
            keep[i] = true;
            left -= COLS[i].0 + 2;
        }
    }
    let nw = NAME_MIN + left.min(22);
    let mut head = vec![sp(format!("{:<4}  {}  {}", head_of(0), fit(head_of(1), VARIANT), fit(head_of(2), nw)), muted)];
    for (i, (cw, _)) in COLS.iter().enumerate() {
        if keep[i] {
            head.push(sp(format!("  {:>cw$}", head_of(3 + i)), muted));
        }
    }
    if shares > 0 {
        head.push(sp(" ", text));
        head.push(sp(glyph::VRULE, fg(Role::Rule)));
        for j in 0..shares {
            head.push(sp(format!("{:>5}", slot_label(j)), muted));
        }
    }
    put_spans(f, inner.x, inner.y, &head, inner.right());
    let rows = (inner.height as usize).saturating_sub(2).max(1).min((inner.height as usize).saturating_sub(1));
    let max = n.saturating_sub(rows);
    let top = app.arena_sum_scroll.min(max);
    let body = Rect { x: inner.x, y: inner.y + 1, width: inner.width, height: rows as u16 };
    app.regions.borrow_mut().scroll(body, Scroll::ArenaSummary(max));
    for (at, (i, r)) in s.rows.iter().enumerate().skip(top).take(rows).enumerate() {
        let focus = i == app.arena_focus;
        let name = r.name.split_once(" · ").map(|(_, n)| n).unwrap_or(&r.name);
        let sub = r.sub.replace(" · ", " ");
        let mut spans = vec![
            sp(format!("{:<4}  ", r.label), if focus { bold(Role::Text) } else { muted }),
            sp(fit(&sub, VARIANT), fg(if sub.starts_with("FP32") { Role::Fp32 } else { Role::N64 })),
            sp("  ", text),
            sp(fit(name, nw), if focus { text } else { muted }),
        ];
        let cells: [(String, Style); 7] = [
            (r.n.to_string(), text),
            (format!("{:.3}", r.mean_logprob), fg(theme::heat(r.mean_logprob as f32))),
            (format!("{:.1}", r.ppl), text),
            (format!("{:.3}", r.mean_entropy), muted),
            (format!("{:.0}", r.mac_tps), text),
            (ui::opt(r.n64_tps, 1), fg(Role::N64)),
            (r.first_div.map(|d| format!("#{d}")).unwrap_or_else(|| "-".into()), if r.first_div.is_some() { text } else { muted }),
        ];
        for (c, (value, style)) in cells.into_iter().enumerate() {
            if keep[c] {
                spans.push(sp("  ", text));
                spans.extend(num(cut(&value, COLS[c].0), COLS[c].0, style));
            }
        }
        if shares > 0 {
            spans.push(sp(" ", text));
            spans.push(sp(glyph::VRULE, fg(Role::Rule)));
            for j in 0..shares {
                spans.push(match s.agreement[i][j] {
                    Some(a) => sp(format!("{:>4.0}%", a * 100.0), if i == j { muted } else { text }),
                    None => sp(format!("{:>5}", "-"), muted),
                });
            }
        }
        put_spans(f, inner.x, body.y + at as u16, &spans, inner.right());
    }
    if inner.height >= 3 {
        let mut notes: Vec<(u8, Vec<Span<'static>>)> = vec![(0, vec![sp("% same token as the slot of the column", muted)])];
        if keep[6] {
            notes.push((1, vec![sp(format!("{}: first difference from {}", head_of(9), slot_label(0)), muted)]));
        }
        if shares < n {
            notes.push((2, vec![sp(format!("{shares} of {n} columns fit"), muted)]));
        }
        put_spans(f, inner.x, inner.bottom() - 1, &widgets::fit_parts_gap(notes, w, if w >= 78 { 5 } else { 3 }, text), inner.right());
    }
    widgets::scrollbar(f, app, gutter, body.y, body.height, n, rows, top, Scroll::ArenaSummary(max));
}

/// One pair of slots token by token: the token, its log-probability and the entropy of its
/// distribution on each side, and the difference of the two log-probabilities. The rows
/// and the figures of the foot are the core's (`run_state`'s `compare.pair`).
fn draw_pair(f: &mut Frame, app: &App, inner: Rect, gutter: u16, pa: usize, pb: usize) {
    let figures = app.compare(pa, pb);
    let pair = figures.as_ref().map(|c| &c["pair"]);
    let none = Vec::new();
    let table = pair.and_then(|p| p["rows"].as_array()).unwrap_or(&none);
    let n = table.len();
    let Some(pair) = pair.filter(|_| n > 0) else {
        empty_table(f, inner, "Run the arena to compare the slots token by token.");
        return;
    };
    let (la, lb) = (slot_label(pa), slot_label(pb));
    let w = inner.width as usize;
    let (text, muted, rule) = (fg(Role::Text), fg(Role::Muted), fg(Role::Rule));
    // the heads are the shared table's (`describe`'s `columns.arena_pair`)
    let heads = tachibana::ui::ARENA_PAIR_COLUMNS;
    let head_of = |i: usize| heads.get(i).map(|c| c.label).unwrap_or_default();
    // #, then on each side the token, its log-p and H, then the difference: 7 columns.
    // Where that leaves a token fewer than 8 cells, the two H columns give way.
    let token_w = |with_h: usize| w.saturating_sub(4 + 2 + 2 * (1 + 7 + with_h) + 3 + 3 + 6) / 2;
    let with_h = token_w(2 + 6) >= 8;
    let pw = token_w(if with_h { 2 + 6 } else { 0 }).clamp(4, 24);
    let bar = || [sp(" ", text), sp(glyph::VRULE, rule), sp(" ", text)];
    let mut head = vec![sp(format!("{:>4}  ", head_of(0)), muted)];
    for l in [&la, &lb] {
        head.push(sp(format!("{} {:>7}", fit(&format!("{l} {}", head_of(1)), pw), head_of(2)), muted));
        if with_h {
            head.push(sp(format!("  {:>6}", head_of(3)), muted));
        }
        head.extend(bar());
    }
    head.push(sp(format!("{:>6}", format!("{lb} - {la}")), muted));
    put_spans(f, inner.x, inner.y, &head, inner.right());
    // the last row sums the pair up
    let rows = (inner.height as usize).saturating_sub(2);
    let max_back = n.saturating_sub(rows);
    let back = app.arena_table_back.min(max_back);
    let first = max_back - back;
    let last = n.min(first + rows);
    let body = Rect { x: inner.x, y: inner.y + 1, width: inner.width, height: rows as u16 };
    app.regions.borrow_mut().scroll(body, Scroll::ArenaTable(max_back));
    for (i, row) in table.iter().enumerate().take(last).skip(first) {
        let mut spans = vec![sp(format!("{i:>4}  "), muted)];
        for t in [row.get("a"), row.get("b")] {
            match t {
                Some(t) => {
                    let logprob = t["logprob"].as_f64().unwrap_or(0.0) as f32;
                    spans.push(sp(piece(t["piece"].as_str().unwrap_or_default(), pw), if t["special"] == true { fg(Role::Faint) } else { text }));
                    spans.push(sp(" ", text));
                    spans.extend(num(format!("{logprob:.3}"), 7, fg(theme::heat(logprob))));
                    if with_h {
                        spans.push(sp(format!("  {:>6.3}", t["entropy"].as_f64().unwrap_or(0.0) as f32), muted));
                    }
                }
                None => spans.push(sp(" ".repeat(pw + 8 + if with_h { 8 } else { 0 }), text)),
            }
            spans.extend(bar());
        }
        if let Some(delta) = row["delta"].as_f64() {
            spans.push(sp(format!("{:>+6.2}", delta as f32), text));
        }
        put_spans(f, inner.x, body.y + (i - first) as u16, &spans, inner.right());
    }
    if inner.height >= 2 {
        let common = pair["common"].as_u64().unwrap_or(0);
        let agree = pair["same_tokens"].as_u64().unwrap_or(0);
        let mut notes: Vec<(u8, Vec<Span<'static>>)> = vec![(0, vec![sp("same token ", muted), sp(format!("{agree} of {common}"), text)])];
        match pair["first_difference"].as_u64() {
            Some(i) => notes.push((1, vec![sp("first difference at ", muted), sp(format!("#{i}"), text)])),
            None if common > 0 => notes.push((1, vec![sp("identical so far", muted)])),
            None => {}
        }
        if last > first {
            notes.push((2, vec![sp("rows ", muted), sp(format!("{first} to {} of {n}", last - 1), text)]));
        }
        put_spans(f, inner.x, inner.bottom() - 1, &widgets::fit_parts_gap(notes, w, if w >= 70 { 5 } else { 3 }, text), inner.right());
    }
    widgets::scrollbar(f, app, gutter, body.y, body.height, n, rows, first, Scroll::ArenaTable(max_back));
}

/// The dialog's choices: the same four in the same order for every view; only what "this
/// session" covers differs. They are rows of the shared table (`describe`'s `dialogs`):
/// each has its key, its words, and what it does (`App::mem_choose`).
fn choices(p: &MemPending) -> &'static [tachibana::ui::Choice] {
    match p {
        MemPending::Arena => tachibana::ui::DIALOG_ARENA,
        MemPending::Lab { .. } => tachibana::ui::DIALOG_LAB,
        MemPending::Rerun => tachibana::ui::DIALOG_RERUN,
        MemPending::ChatCap(_) => tachibana::ui::DIALOG_CHAT_CAP,
    }
}

/// The memory-guard dialog: what did not happen, the words (the governor's own when it
/// refused), the numbers, a rule, the four choices. In a short frame the words give way
/// first, then the numbers; the choices always stay.
pub fn draw_mem_warn(f: &mut Frame, app: &App, area: Rect) {
    let Some(w) = &app.mem_warn else { return };
    let raised = |r: Role| on(r, Role::Raised);
    let tw = widgets::dialog_text_width(area) as usize;
    let cap = matches!(w.pending, MemPending::ChatCap(_));
    let what = if cap { "The context cap was not raised." } else { "This run was not started." };
    let words = match &w.assessment {
        // the governor's own words and numbers
        Some(r) => r["message"].as_str().unwrap_or(if cap { "The memory guard refused this context cap." } else { "The memory guard refused this run." }).to_string(),
        None => format!(
            "These slots would load about {} of weights: twice model.safetensors for each model not yet loaded, the FP32 copy plus the dequantized N64 copy. The limit is {}. Loading past what the machine has free pushes it into swap.",
            gib(w.check.need),
            gib(w.check.limit)
        ),
    };
    let indent = |l: Line<'static>| {
        let mut spans = vec![sp(" ", raised(Role::Text))];
        spans.extend(l.spans);
        Line::from(spans)
    };
    let mut para: Vec<Line<'static>> = ui::wrap_words(&[(words, raised(Role::Text))], tw.saturating_sub(1)).into_iter().map(indent).collect();
    let mut numbers: Vec<Line<'static>> = Vec::new();
    match &w.assessment {
        Some(r) => {
            let a = &r["assessment"];
            let b = |k: &str| a[k].as_u64().map(human).unwrap_or_else(|| "?".into());
            for (k, v) in [("needs", b("needed_bytes")), ("available", b("available_bytes")), ("headroom kept", b("headroom_bytes")), ("short by", b("shortfall_bytes")), ("reserved, pending", b("reserved_pending_bytes")), ("policy", format!("{} (from {})", a["policy"].as_str().unwrap_or("?"), a["policy_scope"].as_str().unwrap_or("?")))] {
                numbers.push(Line::from(vec![sp(format!("   {k:<19}"), raised(Role::Muted)), sp(cut(&v, tw.saturating_sub(22)), raised(Role::Text))]));
            }
        }
        None => {
            for (id, b) in &w.check.items {
                numbers.push(Line::from(vec![sp(format!("   {} ", fit(id, tw.saturating_sub(17))), raised(Role::Text)), sp(rfit(&gib(*b), 10), raised(Role::Text))]));
            }
        }
    }
    let labels = choices(&w.pending);
    // the rows `widgets::dialog` has for lines in this frame: its box, two blank rows, the
    // rule and the choices are fixed
    let room = (area.height as usize).saturating_sub(2 + 2 + 2 + 1 + labels.len());
    let mut lines: Vec<Line<'static>> = vec![Line::from(sp(what, raised(Role::Error).add_modifier(Modifier::BOLD)))];
    let left = room.saturating_sub(1 + numbers.len());
    let spaced = left >= 3;
    let take = para.len().min(if spaced { left - 2 } else { left });
    if take < para.len() {
        // cut: the last row that shows says so
        para.truncate(take);
        if let Some(last) = para.last_mut() {
            let s: String = last.spans.iter().map(|s| s.content.as_ref()).collect();
            *last = Line::from(sp(format!("{}{}", cut(&s, tw.saturating_sub(2)).trim_end_matches(glyph::ELLIPSIS), glyph::ELLIPSIS), raised(Role::Text)));
        }
    }
    if spaced {
        lines.push(Line::from(""));
    }
    lines.extend(para);
    if spaced && !numbers.is_empty() {
        lines.push(Line::from(""));
    }
    lines.extend(numbers);
    let list: Vec<Choice> = labels.iter().enumerate().map(|(i, c)| Choice { key: c.key.to_string(), label: c.label.to_string(), on: i == w.sel }).collect();
    let rect = widgets::dialog(f, area, "Memory guard", &lines, &list);
    let mut reg = app.regions.borrow_mut();
    // it blocks: everything behind it does nothing, only its choices act
    reg.hit(area, Hit::OverlayBody(Overlay::Mem));
    for i in 0..list.len() {
        reg.hit(widgets::dialog_choice(rect, list.len(), i), Hit::MemChoice(i));
    }
}

impl App {
    /// Leaving the arena ends a "this session" memory override: of the scope the arena's
    /// calls are made in.
    pub(super) fn arena_left(&mut self) {
        let held = std::mem::take(&mut self.mem_session_ok);
        self.mem_warn = None;
        self.arena_ui.popup.set(false);
        if held {
            let _ = self.client.call(Some(SCOPE), "resources_policy", json!({"scope": "session", "policy": "clear"}));
            self.mem_refresh();
        }
    }
}
