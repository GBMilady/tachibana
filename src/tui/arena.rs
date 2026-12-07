//! The arena: any number of slots run side by side on one prompt and one seed. A slot is a
//! model plus its own quantization and MoE top-k (or "auto", which follows the global `q` /
//! `k` controls), so one model can appear several times with different settings.

use super::mouse::{Hit, Overlay, Scroll, SlotPart};
use super::ui::{self, bold, fit, lp_color, panel, piece, rfit, sp, st, AMBER, BG, BLUE, BLUE_DIM, CRIMSON, CRIMSON_DIM, IVORY, IVORY_DIM, RULE};
use super::{cache_has, App, JobKind, Pane, Tok, View};
use crossterm::event::{KeyCode, KeyEvent};
use lain_eval::model::QuantMode;
use lain_eval::ops::{self, JobCtl};
use lain_eval::registry::Entry;
use lain_eval::resources::human;
use serde_json::{json, Value};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph};
use ratatui::Frame;
use std::collections::HashSet;
use std::path::PathBuf;
use unicode_width::UnicodeWidthStr;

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
}

/// What one side of a run is: the model, its quantization, its MoE top-k.
pub type Spec = (Entry, QuantMode, Option<usize>);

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

// ---- memory preflight --------------------------------------------------------------------

/// A model a run needs.
pub struct MemItem {
    pub id: String,
    pub dir: PathBuf,
    /// Already in the model cache: costs nothing more.
    pub loaded: bool,
}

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
    /// The arena run in `MemWarn::plan`.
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
    pub plan: Vec<Spec>,
    pub sel: usize,
    pub pending: MemPending,
    /// The governor's refusal (`{error: "resource_refused", message, assessment}`); none
    /// when the ask-first budget (`App::mem_limit`) raised the dialog.
    pub assessment: Option<Value>,
}

/// The ask-first budget of the arena, on top of the memory governor: returns the numbers
/// when the estimate exceeds `limit`, `None` when the run may start. The estimate is 2x the
/// size of `model.safetensors` (FP32 plus the dequantized QAT copy) for each distinct model
/// not yet loaded. It is off unless `LAIN_EVAL_MEM_LIMIT_MB` (or `App::mem_limit`) sets a
/// budget; whether a run fits the machine is the governor's call (`resources_preflight`
/// before the run, `Ctx::load_with` for every load), and the dialog's answers set the
/// governor's scopes (`App::mem_choose`).
pub fn mem_preflight(models: &[MemItem], limit: u64) -> Option<MemCheck> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut items = Vec::new();
    let mut need = 0u64;
    for m in models {
        if m.loaded || !seen.insert(m.id.as_str()) {
            continue;
        }
        let size = std::fs::metadata(m.dir.join("model.safetensors")).map(|x| x.len()).unwrap_or(0);
        let bytes = size.saturating_mul(2);
        items.push((m.id.clone(), bytes));
        need = need.saturating_add(bytes);
    }
    (need > limit).then_some(MemCheck { need, limit, items })
}

/// The ask-first budget: `LAIN_EVAL_MEM_LIMIT_MB`, else none (the governor decides).
pub fn default_mem_limit() -> u64 {
    match std::env::var("LAIN_EVAL_MEM_LIMIT_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
        Some(mb) => mb.saturating_mul(1 << 20),
        None => u64::MAX,
    }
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

fn shown_toks(p: &Pane) -> Vec<&Tok> {
    p.toks[..p.shown()].iter().filter(|t| !t.marker).collect()
}

impl App {
    pub fn arena_summary(&self) -> ArenaSummary {
        let n = self.arena_run.min(self.panes.len());
        let toks: Vec<Vec<&Tok>> = self.panes[..n].iter().map(shown_toks).collect();
        let rows = (0..n)
            .map(|i| {
                let t = &toks[i];
                let len = t.len().max(1) as f64;
                let lp = t.iter().map(|x| x.stat.logprob as f64).sum::<f64>() / len;
                let h = t.iter().map(|x| x.stat.entropy as f64).sum::<f64>() / len;
                let common = t.len().min(toks[0].len());
                SlotStat {
                    label: slot_label(i),
                    name: self.panes[i].title.clone(),
                    sub: self.panes[i].sub.clone(),
                    n: t.len(),
                    mean_logprob: lp,
                    ppl: (-lp).exp(),
                    mean_entropy: h,
                    mac_tps: self.panes[i].mac_tps,
                    n64_tps: self.panes[i].n64_tps,
                    first_div: (0..common).find(|&x| t[x].stat.id != toks[0][x].stat.id),
                }
            })
            .collect();
        let agreement = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        let common = toks[i].len().min(toks[j].len());
                        (common > 0).then(|| (0..common).filter(|&x| toks[i][x].stat.id == toks[j][x].stat.id).count() as f64 / common as f64)
                    })
                    .collect()
            })
            .collect();
        ArenaSummary { rows, agreement }
    }

    /// At least two valid slots while there are runnable models; slots of models that are
    /// gone are dropped.
    pub(super) fn default_arena_slots(&mut self) {
        let runnable: Vec<String> = self.entries.iter().filter(|e| e.runnable()).map(|e| e.id.clone()).collect();
        self.arena.retain(|s| runnable.contains(&s.model));
        while self.arena.len() < 2 && !runnable.is_empty() {
            let id = runnable[self.arena.len().min(runnable.len() - 1)].clone();
            self.arena.push(Slot::auto(&id));
        }
        self.arena_focus = self.arena_focus.min(self.arena.len().saturating_sub(1));
        self.arena_ref = self.arena_ref.min(self.arena.len().saturating_sub(1));
    }

    /// What each slot runs. Slots left on auto that share a model are told apart, so the
    /// comparison says something: a MoE runs k=2, k=4, …; a dense model runs FP32 then
    /// N64-QAT. `None` when a slot's model is missing or unsupported.
    pub fn arena_plan(&self) -> Option<Vec<Spec>> {
        if self.arena.is_empty() {
            return None;
        }
        let is_auto = |s: &Slot| s.quant.is_none() && s.k.is_none();
        let mut out = Vec::with_capacity(self.arena.len());
        for (i, s) in self.arena.iter().enumerate() {
            let e = self.entry(&s.model)?.clone();
            if !e.runnable() {
                return None;
            }
            let (moe, n_experts) = e.cfg.as_ref().map(|c| (c.is_moe(), c.n_experts)).unwrap_or((false, 0));
            let mut quant = s.quant.unwrap_or(self.quant());
            let mut k = if moe { s.k.filter(|k| (1..=n_experts).contains(k)).or_else(|| self.eff_k(&e)) } else { None };
            if is_auto(s) {
                let twins = self.arena.iter().filter(|o| is_auto(o) && o.model == s.model).count();
                let nth = self.arena[..i].iter().filter(|o| is_auto(o) && o.model == s.model).count();
                if twins >= 2 {
                    if moe && n_experts >= 4 {
                        let ks: Vec<usize> = [2usize, 4, 1, 3, 6, 8].into_iter().filter(|k| *k <= n_experts).collect();
                        k = Some(ks[nth % ks.len()]);
                    } else {
                        quant = if nth % 2 == 0 { QuantMode::FP32 } else { QuantMode::N64 };
                    }
                }
            }
            out.push((e, quant, k));
        }
        Some(out)
    }

    /// Slot edits invalidate what the panes show: stop an arena run and blank them.
    fn arena_changed(&mut self) {
        if self.job.as_ref().map(|j| j.kind == JobKind::Arena).unwrap_or(false) || (self.view == View::Arena && self.panes.iter().any(|p| p.pending())) {
            self.cancel_job();
        }
        if self.arena_run > 0 {
            for p in self.panes.iter_mut() {
                *p = Pane::empty();
            }
            self.arena_run = 0;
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

    /// Whether the table shows the N-way summary rather than one pair.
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
        let Some(plan) = self.arena_plan() else {
            self.status = "the arena needs runnable models in every slot (+ adds the highlighted one, - removes the focused slot)".into();
            return;
        };
        if !self.mem_exit_ok && !self.mem_session_ok {
            let items: Vec<MemItem> = plan.iter().map(|(e, _, _)| MemItem { id: e.id.clone(), dir: e.dir.clone(), loaded: cache_has(&self.cache, e) }).collect();
            if let Some(check) = mem_preflight(&items, self.mem_limit) {
                self.status = format!("not started: these slots would load about {} and the limit is {}", gib(check.need), gib(check.limit));
                self.mem_warn = Some(MemWarn { check, plan, sel: 0, pending: MemPending::Arena, assessment: None });
                return;
            }
            // the governor, asked through the ops layer before anything is loaded
            let models: Vec<Value> = plan.iter().map(|(e, _, _)| json!({"model": e.id})).collect();
            let ctl = JobCtl::new("tui-preflight").in_session(&self.arena_scope);
            if let Ok(v) = ops::run_op(&self.ctx, "resources_preflight", json!({"op": "generate", "arguments": {"models": models, "prompt": ""}}), &ctl) {
                if v["verdict"] == "refuse" {
                    self.mem_refused(true, json!({"error": "resource_refused", "message": v["assessment"]["message"], "assessment": v["assessment"]}));
                    return;
                }
            }
        }
        self.launch_arena(plan);
    }

    fn launch_arena(&mut self, plan: Vec<Spec>) {
        let ids = self.tok.encode(&self.input.text, true, false);
        let n = plan.len();
        self.panes = (0..n.max(2)).map(|_| Pane::empty()).collect();
        for (i, (e, quant, k)) in plan.iter().enumerate() {
            let mut pane = Pane::empty();
            pane.title = format!("{} · {}", slot_label(i), e.display_name);
            pane.sub = Self::side_label(e, *quant, *k);
            pane.prefix = self.prefix_of(&ids);
            pane.n64_tps = e.n64_tps;
            pane.prev = ids.last().copied();
            pane.active = true;
            pane.model_id = e.id.clone();
            pane.prompt = ids.clone();
            self.panes[i] = pane;
        }
        self.arena_run = n;
        self.arena_table_back = 0;
        self.arena_sum_scroll = 0;
        // one seed for every slot, random mode or not
        let seed = self.run_seed();
        for (i, (_, quant, k)) in plan.iter().enumerate() {
            self.panes[i].run = Some(super::flag_view::PaneRun { quant: quant.label().to_string(), top_k: *k, temperature: self.temperature, top_p: self.top_p, max_new: self.max_tokens, seed, retuned: false });
        }
        let params = self.params(self.max_tokens, seed);
        self.spawn_gen(JobKind::Arena, plan, ids, params);
    }

    /// The answer to the memory warning: 0 this run, 1 this session, 2 until exit, 3 cancel.
    pub(super) fn mem_choose(&mut self, choice: usize) {
        let Some(w) = self.mem_warn.take() else { return };
        let cap_change = matches!(w.pending, MemPending::ChatCap(_));
        let scope = match choice {
            0 => MemScope::Run,
            1 => MemScope::Session,
            2 => MemScope::Exit,
            _ => {
                self.status = if cap_change { "context cap left as it was: nothing was reserved".into() } else { "run cancelled: nothing was loaded".into() };
                return;
            }
        };
        // each answer sets exactly the governor scope it names: this run is an invocation
        // override on the run itself (the job override, for a job op); this session is the
        // view's own scope; until exit is the process policy
        let session = match &w.pending {
            MemPending::Arena => self.arena_scope.clone(),
            MemPending::Lab { .. } => self.lab.scope.clone(),
            MemPending::Rerun | MemPending::ChatCap(_) => self.ctx.session.clone(),
        };
        match scope {
            MemScope::Run => {}
            MemScope::Session => self.mem_set_policy("session", &session, Some("off")),
            MemScope::Exit => {
                self.mem_set_policy("process", &session, Some("off"));
                self.mem_exit_ok = true;
            }
        }
        let place = match w.pending {
            MemPending::Arena => {
                match scope {
                    MemScope::Run => self.mem_run_ok = true,
                    MemScope::Session => self.mem_session_ok = true,
                    MemScope::Exit => {}
                }
                self.launch_arena(w.plan);
                "until you leave the arena"
            }
            MemPending::Lab { op, mut args } => {
                if scope == MemScope::Run {
                    if let Some(o) = args.as_object_mut() {
                        o.insert(lain_eval::resources::OVERRIDE_FIELD.into(), json!("off"));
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
        let (pending, plan) = match self.arena_plan() {
            Some(p) if arena => (MemPending::Arena, p),
            _ => (MemPending::Rerun, Vec::new()),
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
            KeyCode::Down | KeyCode::Tab => w.sel = (w.sel + 1).min(3),
            KeyCode::Char('1') => self.mem_choose(0),
            KeyCode::Char('2') => self.mem_choose(1),
            KeyCode::Char('3') => self.mem_choose(2),
            KeyCode::Esc | KeyCode::Char('c') => self.mem_choose(3),
            KeyCode::Enter => {
                let sel = w.sel;
                self.mem_choose(sel);
            }
            _ => {}
        }
        true
    }
}

// ---- rendering ---------------------------------------------------------------------------

/// Columns and rows of the pane grid for `n` panes in `area`, and how many fit a page.
pub fn grid(n: usize, area: Rect) -> (usize, usize) {
    let max_cols = (area.width as usize / 30).max(1);
    let max_rows = (area.height as usize / 7).max(1);
    let mut cols = ((n as f64).sqrt().ceil() as usize).clamp(1, max_cols);
    if n == 2 && max_cols >= 2 {
        cols = 2;
    }
    let rows = n.div_ceil(cols).clamp(1, max_rows);
    (cols, rows)
}

const CHOICES: [&str; 4] = ["Run anyway (this run)", "Run anyway (this session: until you leave the arena)", "Run anyway (until exit)", "Cancel"];

/// The dialog's choices: the same four in the same order for every view; only what "this
/// session" covers differs.
fn choices(p: &MemPending) -> [&'static str; 4] {
    match p {
        MemPending::Arena => CHOICES,
        MemPending::Lab { .. } => ["Run anyway (this run)", "Run anyway (this session: the lab tab)", "Run anyway (until exit)", "Cancel"],
        MemPending::Rerun => ["Run anyway (this run)", "Run anyway (this session: playground, chat and eval)", "Run anyway (until exit)", "Cancel"],
        MemPending::ChatCap(_) => ["Raise anyway (this change)", "Raise anyway (this session: playground, chat and eval)", "Raise anyway (until exit)", "Cancel"],
    }
}

pub fn draw_mem_warn(f: &mut Frame, app: &App, area: Rect) {
    let Some(w) = &app.mem_warn else { return };
    let width = 72u16.min(area.width.saturating_sub(2));
    let mut lines: Vec<Line> = Vec::new();
    let inner_w = width.saturating_sub(2) as usize;
    let text = match &w.assessment {
        // the governor's own words and numbers
        Some(r) => r["message"].as_str().unwrap_or(if matches!(w.pending, MemPending::ChatCap(_)) { "The memory guard refused this context cap." } else { "The memory guard refused this run." }).to_string(),
        None => format!(
            "These slots would load about {} of weights (2x model.safetensors per model not yet loaded: FP32 plus the dequantized N64 copy). The limit is {}. Loading past what the machine has free pushes it into swap.",
            gib(w.check.need),
            gib(w.check.limit)
        ),
    };
    for l in ui::wrap_words(&[(text, st(IVORY))], inner_w) {
        lines.push(l);
    }
    match &w.assessment {
        Some(r) => {
            let a = &r["assessment"];
            let b = |k: &str| a[k].as_u64().map(human).unwrap_or_else(|| "?".into());
            for (k, v) in [("needs", b("needed_bytes")), ("available", b("available_bytes")), ("headroom kept", b("headroom_bytes")), ("short by", b("shortfall_bytes")), ("reserved, pending", b("reserved_pending_bytes")), ("policy", format!("{} (from {})", a["policy"].as_str().unwrap_or("?"), a["policy_scope"].as_str().unwrap_or("?")))] {
                lines.push(Line::from(vec![sp(format!("  {k:<18} "), st(BLUE)), sp(v, st(AMBER))]));
            }
        }
        None => {
            for (id, b) in &w.check.items {
                lines.push(Line::from(vec![sp(format!("  {} ", fit(id, inner_w.saturating_sub(14))), st(BLUE)), sp(rfit(&gib(*b), 10), st(AMBER))]));
            }
        }
    }
    lines.push(Line::from(""));
    // the choices keep their place when the text is long
    let room = (area.height.saturating_sub(4) as usize).saturating_sub(4).max(1);
    if lines.len() > room {
        lines.drain(room.saturating_sub(1)..lines.len() - 1);
    }
    let first_choice = lines.len();
    for (i, c) in choices(&w.pending).iter().enumerate() {
        let style = if i == w.sel { Style::default().fg(BG).bg(AMBER).add_modifier(Modifier::BOLD) } else { st(IVORY) };
        lines.push(Line::from(vec![sp(format!(" {} ", if i < 3 { (i + 1).to_string() } else { "Esc".into() }), bold(BLUE)), sp(fit(&format!(" {c}"), inner_w.saturating_sub(5)), style)]));
    }
    let height = (lines.len() as u16 + 2).min(area.height.saturating_sub(2));
    let rect = Rect { x: area.x + (area.width - width) / 2, y: area.y + (area.height - height) / 2, width, height };
    f.render_widget(Clear, rect);
    let what = if matches!(w.pending, MemPending::ChatCap(_)) { "the context cap was not raised " } else { "this run was not started " };
    let block = panel(vec![sp(" MEMORY ", bold(CRIMSON)), sp(what, st(IVORY_DIM))], true);
    let inner = block.inner(rect);
    f.render_widget(block, rect);
    {
        let mut reg = app.regions.borrow_mut();
        reg.hit(area, Hit::OverlayBody(Overlay::Mem));
        for i in 0..CHOICES.len() {
            let y = inner.y + (first_choice + i) as u16;
            if y < inner.y + inner.height {
                reg.hit(Rect { x: inner.x, y, width: inner.width, height: 1 }, Hit::MemChoice(i));
            }
        }
    }
    f.render_widget(Paragraph::new(lines), inner);
}

fn chip_text(app: &App, i: usize, s: &Slot, name_w: usize) -> (String, String, String) {
    let e = app.entry(&s.model);
    let name = e.map(|e| e.display_name.clone()).unwrap_or_else(|| s.model.clone());
    let short: String = name.chars().take(name_w).collect();
    let quant = match s.quant {
        Some(QuantMode::FP32) => "FP32".to_string(),
        Some(q) if q == QuantMode::N64 => "QAT".to_string(),
        Some(q) => q.label().to_string(),
        None => "auto".to_string(),
    };
    let moe = e.map(|e| e.is_moe()).unwrap_or(false);
    let k = if !moe { String::new() } else { s.k.map(|k| format!("k{k}")).unwrap_or_else(|| "k·".into()) };
    (format!("{} {}", slot_label(i), short.trim_end()), quant, k)
}

/// One chip's clickable parts at a given name width.
fn chip_parts(app: &App, i: usize, name_w: usize) -> Vec<(String, SlotPart, Style)> {
    let s = &app.arena[i];
    let n = app.arena.len();
    let focused = i == app.arena_focus;
    let (name, quant, k) = chip_text(app, i, s, name_w);
    vec![
        (format!(" {name} "), SlotPart::Focus, if focused { Style::default().fg(BG).bg(AMBER).add_modifier(Modifier::BOLD) } else { st(IVORY) }),
        (format!("{quant} "), SlotPart::Quant, st(if s.quant.is_some() { CRIMSON } else { BLUE_DIM })),
        (if k.is_empty() { String::new() } else { format!("{k} ") }, SlotPart::K, st(if s.k.is_some() { AMBER } else { BLUE_DIM })),
        (if focused && n > 1 { "◂".to_string() } else { String::new() }, SlotPart::Left, st(BLUE)),
        (if focused && n > 1 { "▸ ".to_string() } else { String::new() }, SlotPart::Right, st(BLUE)),
        ("✕".to_string(), SlotPart::Remove, st(CRIMSON_DIM)),
    ]
}

fn chip_width(app: &App, i: usize, name_w: usize) -> u16 {
    chip_parts(app, i, name_w).iter().map(|(t, _, _)| t.width() as u16).sum::<u16>() + 2
}

/// The slot chips: one per slot of the page shown, then the add button and the page count.
/// Names shrink until every chip of the page fits; when even the bare labels do not, the
/// bar shows the run of chips around the focused one.
fn draw_chips(f: &mut Frame, app: &App, area: Rect, page: (usize, usize)) {
    let mut spans: Vec<Span> = Vec::new();
    let mut x = area.x;
    let end = area.x + area.width;
    let n = app.arena.len();
    let room = area.width.saturating_sub(7); // the add button always stays
    let name_w = [20usize, 14, 10, 6, 3, 0].into_iter().find(|w| (page.0..page.1).map(|i| chip_width(app, i, *w)).sum::<u16>() <= room).unwrap_or(0);
    // which chips: all of the page when they fit, else a window that holds the focus
    let focus = app.arena_focus.clamp(page.0, page.1.saturating_sub(1).max(page.0));
    let mut first = page.0;
    while first < focus && (first..=focus).map(|i| chip_width(app, i, name_w)).sum::<u16>() + 2 > room {
        first += 1;
    }
    let mut reg = app.regions.borrow_mut();
    if first > page.0 {
        spans.push(sp("… ", st(IVORY_DIM)));
        x += 2;
    }
    for i in first..page.1 {
        if x + chip_width(app, i, name_w) + 7 > end && i > first {
            spans.push(sp("…", st(IVORY_DIM)));
            x += 1;
            break;
        }
        for (text, part, style) in chip_parts(app, i, name_w) {
            let w = text.width() as u16;
            if w > 0 && x + w <= end {
                reg.hit(Rect { x, y: area.y, width: w, height: 1 }, Hit::Slot { slot: i, part });
                x += w;
                spans.push(sp(text, style));
            }
        }
        spans.push(sp(" │", st(RULE)));
        x += 2;
    }
    let add = " + add ";
    if x + add.width() as u16 <= end {
        reg.hit(Rect { x, y: area.y, width: add.width() as u16, height: 1 }, Hit::SlotAdd);
        spans.push(sp(add, Style::default().fg(BG).bg(BLUE_DIM).add_modifier(Modifier::BOLD)));
        x += add.width() as u16;
    }
    drop(reg);
    let info = format!("  {} slot{}{}{}", n, if n == 1 { "" } else { "s" }, if page.1 - page.0 < n { format!(" · showing {}–{}", slot_label(page.0), slot_label(page.1 - 1)) } else { String::new() }, if app.arena_zoom { " · zoomed (Z)" } else { "" });
    if x + info.width() as u16 <= end {
        spans.push(sp(info, st(IVORY_DIM)));
    }
    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn placeholder(app: &App, i: usize, plan: &Option<Vec<Spec>>) -> String {
    match plan.as_ref().and_then(|p| p.get(i)) {
        Some((e, q, k)) => format!(
            "{}: {} · {}{}\nEnter runs every slot on the same prompt and seed.\n+ adds the highlighted model as a new slot, - removes the focused one, < > reorder, Q / K give this slot its own quant / top-k, Z zooms. The same model twice on auto runs k=2 vs k=4 (MoE) or FP32 vs N64-QAT.",
            slot_label(i),
            e.display_name,
            q.label(),
            k.map(|k| format!(" · k={k}")).unwrap_or_default()
        ),
        None => format!("{}: no runnable model in this slot ({})", slot_label(i), app.arena.get(i).map(|s| s.model.as_str()).unwrap_or("?")),
    }
}

pub fn draw(f: &mut Frame, app: &App, area: Rect) {
    let table_h = (area.height / 3).clamp(7, 16);
    let [chips, panes, table, input] = Layout::vertical([Constraint::Length(1), Constraint::Min(5), Constraint::Length(table_h), Constraint::Length(3)]).areas(area);
    let n = app.arena.len().max(1);
    let focus = app.arena_focus.min(n - 1);
    let plan = app.arena_plan();

    // which slots are on screen: one when zoomed, else the page holding the focus
    let (cols, rows) = if app.arena_zoom { (1, 1) } else { grid(n, panes) };
    let per_page = cols * rows;
    let first = if app.arena_zoom { focus } else { focus / per_page * per_page };
    let last = (first + per_page).min(n);
    draw_chips(f, app, chips, if app.arena_zoom { (0, n) } else { (first, last) });

    let shown = last - first;
    let rows_used = shown.div_ceil(cols).max(1);
    let row_areas = Layout::vertical(vec![Constraint::Ratio(1, rows_used as u32); rows_used]).split(panes);
    for r in 0..rows_used {
        let in_row = (shown - r * cols).min(cols);
        let col_areas = Layout::horizontal(vec![Constraint::Ratio(1, in_row as u32); in_row]).split(row_areas[r]);
        for c in 0..in_row {
            let i = first + r * cols + c;
            let rect = col_areas[c];
            app.regions.borrow_mut().hit(rect, Hit::Pane(i));
            let live = i < app.panes.len() && app.panes[i].active;
            if live {
                ui::draw_pane(f, app, i, rect, "", i == focus);
            } else {
                // a slot that has not run: its frame and what it would run
                let title = vec![sp(if i == focus { " ▸" } else { " " }, bold(CRIMSON)), sp(format!("{} ", slot_label(i)), bold(AMBER)), sp(app.entry(&app.arena[i.min(app.arena.len() - 1)].model).map(|e| format!("{} ", e.display_name)).unwrap_or_default(), st(BLUE))];
                let block = panel(title, false);
                let inner = block.inner(rect);
                f.render_widget(block, rect);
                f.render_widget(Paragraph::new(ui::wrap_words(&[(placeholder(app, i, &plan), st(IVORY_DIM))], inner.width as usize)), inner);
            }
        }
    }

    draw_table(f, app, table);
    ui::draw_prompt(f, app, input);
}

fn draw_table(f: &mut Frame, app: &App, table: Rect) {
    let nway = app.arena_nway_shown();
    let (pa, pb) = app.arena_pair();
    let pair_tab = format!(" PAIR {}↔{} ", slot_label(pa), slot_label(pb));
    let tab = |on: bool| if on { Style::default().fg(BG).bg(AMBER).add_modifier(Modifier::BOLD) } else { st(IVORY_DIM) };
    let title = vec![sp(" TOKEN COMPARE ", bold(AMBER)), sp(pair_tab.clone(), tab(!nway)), sp(" N-WAY ", tab(nway)), sp(" logprob (nats) · entropy H (nats) ", st(IVORY_DIM))];
    let block = panel(title, false);
    let inner = block.inner(table);
    f.render_widget(block, table);
    {
        // the two tabs sit on the top border
        let mut reg = app.regions.borrow_mut();
        let x0 = table.x + 1 + " TOKEN COMPARE ".width() as u16;
        let pw = pair_tab.width() as u16;
        if x0 + pw + 7 < table.x + table.width {
            reg.hit(Rect { x: x0, y: table.y, width: pw, height: 1 }, Hit::ArenaTab(false));
            reg.hit(Rect { x: x0 + pw, y: table.y, width: 7, height: 1 }, Hit::ArenaTab(true));
        }
    }
    if inner.height == 0 {
        return;
    }
    if nway {
        draw_summary(f, app, table, inner);
    } else {
        draw_pair(f, app, table, inner, pa, pb);
    }
}

fn draw_summary(f: &mut Frame, app: &App, outer: Rect, inner: Rect) {
    let s = app.arena_summary();
    let w = inner.width as usize;
    let n = s.rows.len();
    if n == 0 {
        f.render_widget(Paragraph::new(ui::wrap_words(&[("Run the arena to fill this: one row per slot (mean logprob, perplexity of its own sample, mean entropy, tok/s) and the agreement matrix: the share of positions where two slots emitted the same token.".to_string(), st(IVORY_DIM))], w)), inner);
        return;
    }
    // as many agreement columns as fit beside the per-slot figures
    let fixed = 4 + 5 + 8 + 8 + 7 + 8 + 8 + 6 + 3;
    let cols = n.min(w.saturating_sub(fixed + 10) / 5);
    let nw = w.saturating_sub(fixed + cols * 5).clamp(8, 30);
    let mut head = vec![sp(format!("{:<4}{} {:>4} {:>7} {:>7} {:>6} {:>7} {:>7} {:>5} │", "slot", fit("model · settings", nw), "n", "logp", "ppl", "H", "Mac t/s", "N64 t/s", "div@"), st(IVORY_DIM))];
    for j in 0..cols {
        head.push(sp(format!("{:>5}", slot_label(j)), bold(AMBER)));
    }
    let mut lines = vec![Line::from(head)];
    let rows = (inner.height as usize).saturating_sub(2).max(1);
    let max = n.saturating_sub(rows);
    let top = app.arena_sum_scroll.min(max);
    app.regions.borrow_mut().scroll(inner, Scroll::ArenaSummary(max));
    for (i, r) in s.rows.iter().enumerate().skip(top).take(rows) {
        let focus = i == app.arena_focus;
        let name = r.name.split_once(" · ").map(|(_, n)| n).unwrap_or(&r.name);
        let mut spans = vec![
            sp(format!("{:<4}", r.label), bold(if focus { CRIMSON } else { AMBER })),
            sp(fit(&format!("{name} · {}", r.sub), nw), st(if focus { IVORY } else { IVORY_DIM })),
            sp(format!(" {:>4}", r.n), st(IVORY)),
            sp(format!(" {:>7.3}", r.mean_logprob), st(lp_color(r.mean_logprob as f32))),
            sp(format!(" {}", rfit(&format!("{:.1}", r.ppl), 7)), st(IVORY)),
            sp(format!(" {:>6.3}", r.mean_entropy), st(IVORY_DIM)),
            sp(format!(" {:>7.0}", r.mac_tps), st(BLUE)),
            sp(format!(" {}", rfit(&ui::opt(r.n64_tps, 1), 7)), st(AMBER)),
            sp(format!(" {}", rfit(&r.first_div.map(|d| format!("#{d}")).unwrap_or_else(|| "—".into()), 5)), st(if r.first_div.is_some() { CRIMSON } else { IVORY_DIM })),
            sp(" │", st(RULE)),
        ];
        for j in 0..cols {
            let (text, color) = match s.agreement[i][j] {
                Some(a) => (format!("{:>4.0}%", a * 100.0), if i == j { IVORY_DIM } else if a >= 0.999 { BLUE } else if a >= 0.5 { IVORY } else { AMBER }),
                None => ("    —".to_string(), IVORY_DIM),
            };
            spans.push(sp(text, st(color)));
        }
        lines.push(Line::from(spans));
    }
    while lines.len() + 1 < inner.height as usize {
        lines.push(Line::from(""));
    }
    lines.push(Line::from(sp(
        format!("agreement = same token at the same position, over the common length · div@ = first difference from {}{}", slot_label(0), if cols < n { format!(" · {} of {n} columns fit", cols) } else { String::new() }),
        st(IVORY_DIM),
    )));
    f.render_widget(Paragraph::new(lines), inner);
    ui::scrollbar(f, app, outer.x + outer.width - 1, inner.y + 1, rows as u16, n, rows, top, Scroll::ArenaSummary(max));
}

fn draw_pair(f: &mut Frame, app: &App, outer: Rect, inner: Rect, pa: usize, pb: usize) {
    let empty = Pane::empty();
    let pane = |i: usize| app.panes.get(i).filter(|p| p.active).unwrap_or(&empty);
    let (a, b) = (pane(pa), pane(pb));
    let ta = shown_toks(a);
    let tb = shown_toks(b);
    let (la, lb) = (slot_label(pa), slot_label(pb));
    let w = inner.width as usize;
    let pw = ((w.saturating_sub(5 + 2 * 15 + 9)) / 2).clamp(6, 24);
    let mut lines = vec![Line::from(sp(
        format!("{:>4} {} {:>7} {:>6} │ {} {:>7} {:>6} │ {:>6}", "#", fit(&format!("{la} token"), pw), "logp", "H", fit(&format!("{lb} token"), pw), "logp", "H", "Δlogp"),
        st(IVORY_DIM),
    ))];
    let n = ta.len().max(tb.len());
    let rows = (inner.height as usize).saturating_sub(3);
    let max_back = n.saturating_sub(rows);
    let back = app.arena_table_back.min(max_back);
    let first = max_back - back;
    app.regions.borrow_mut().scroll(inner, Scroll::ArenaTable(max_back));
    for i in first..n.min(first + rows) {
        let mut spans = vec![sp(format!("{i:>4} "), st(IVORY_DIM))];
        let same = match (ta.get(i), tb.get(i)) {
            (Some(x), Some(y)) => x.stat.id == y.stat.id,
            _ => false,
        };
        for t in [ta.get(i), tb.get(i)] {
            match t {
                Some(t) => {
                    spans.push(sp(piece(&t.text, pw), st(if t.special { AMBER } else if same { IVORY } else { BLUE })));
                    spans.push(sp(format!(" {:>7.3}", t.stat.logprob), st(lp_color(t.stat.logprob))));
                    spans.push(sp(format!(" {:>6.3}", t.stat.entropy), st(IVORY_DIM)));
                }
                None => spans.push(sp(" ".repeat(pw + 15), st(IVORY))),
            }
            spans.push(sp(" │ ", st(RULE)));
        }
        if let (Some(x), Some(y)) = (ta.get(i), tb.get(i)) {
            let d = y.stat.logprob - x.stat.logprob;
            spans.push(sp(format!("{d:>+6.2}"), st(if same { IVORY_DIM } else { CRIMSON })));
        }
        lines.push(Line::from(spans));
    }
    let summ = |ts: &[&Tok]| {
        if ts.is_empty() {
            return "—".to_string();
        }
        let lp = ts.iter().map(|t| t.stat.logprob as f64).sum::<f64>() / ts.len() as f64;
        let h = ts.iter().map(|t| t.stat.entropy as f64).sum::<f64>() / ts.len() as f64;
        format!("mean logp {lp:.3} · ppl {:.1} · mean H {h:.3}", (-lp).exp())
    };
    let common = ta.len().min(tb.len());
    let agree = (0..common).filter(|&i| ta[i].stat.id == tb[i].stat.id).count();
    let diverge = (0..common).find(|&i| ta[i].stat.id != tb[i].stat.id);
    while lines.len() + 2 < inner.height as usize {
        lines.push(Line::from(""));
    }
    lines.push(Line::from(vec![sp(format!("{la} "), bold(CRIMSON)), sp(summ(&ta), st(IVORY)), sp(format!("   {lb} "), bold(CRIMSON)), sp(summ(&tb), st(IVORY))]));
    lines.push(Line::from(vec![
        sp(format!("same token {agree}/{common}"), st(BLUE)),
        sp(
            match diverge {
                Some(i) => format!(" · first divergence at #{i}"),
                None if common > 0 => " · identical so far".to_string(),
                None => String::new(),
            },
            st(IVORY_DIM),
        ),
    ]));
    f.render_widget(Paragraph::new(lines), inner);
    ui::scrollbar(f, app, outer.x + outer.width - 1, inner.y + 1, rows as u16, n, rows, first, Scroll::ArenaTable(max_back));
}

impl App {
    /// Leaving the arena ends a "this session" memory override.
    pub(super) fn arena_left(&mut self) {
        self.mem_session_ok = false;
        self.mem_warn = None;
        if self.arena_scope.policy().is_some() {
            let scope = self.arena_scope.clone();
            self.mem_set_policy("session", &scope, None);
        }
    }
}
