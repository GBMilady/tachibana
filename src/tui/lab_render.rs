//! Result renderers of the lab view. A result is turned into sections (tabs), each one
//! widget: the summary, heatmap, signed bars with intervals, sortable table, braille scatter,
//! token strip, side-by-side text, or the JSON tree. Every result opens on its summary (the
//! text first, then the scalar fields with numbers rounded for display, then what is nested,
//! folded) and ends with the tree, which shows everything at full precision. Which sections
//! come between is decided by the report's `schema` string through `ADAPTERS`; a schema
//! nobody claims gets a table for every array of objects in it. Adapters only read the
//! report: no tool logic.
//!
//! Colours are roles (`theme`). What an adapter prepares (header, footer and detail lines)
//! is kept as words with a role each (`Seg`) and styled when it is drawn, so a result on
//! screen follows a change of theme or colour depth. The ramps are built from roles too
//! (`heat_style`, `GROUP_ROLES`): a blend of two role colours in 24-bit, steps of role
//! colours in 256 colours, attributes without colour.

use super::mouse::{Hit, LabHit, Scroll};
use super::theme::{self, fg, on, Depth, Role};
use super::ui::{self, fit, rfit, sp};
use super::{glyph, widgets, App};
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::canvas::{Canvas, Points};
use ratatui::widgets::{Paragraph, Wrap};
use ratatui::Frame;
use serde_json::{json, Value};
use std::cell::Cell;
use std::collections::HashSet;
use unicode_width::UnicodeWidthStr;

pub struct Bar {
    pub label: String,
    pub v: f64,
    pub lo: Option<f64>,
    pub hi: Option<f64>,
}

pub struct Pt {
    pub x: f64,
    pub y: f64,
    /// What the point can be coloured by: class, document, layer (the site it was read at).
    pub groups: [String; 3],
    pub label: String,
}

#[derive(Clone)]
pub struct Tk {
    pub text: String,
    pub v: Option<f64>,
}

/// One run of text of a header, footer or detail line. It names a role, not a colour: the
/// line is styled when it is drawn.
#[derive(Debug, Clone, PartialEq)]
pub struct Seg {
    pub text: String,
    pub role: Role,
    pub bold: bool,
    /// A value in 0..1 shown by the sequential ramp (`heat_style`) in place of the role.
    pub level: Option<f64>,
}

/// One line of such text.
pub type Words = Vec<Seg>;

fn seg(text: impl Into<String>, role: Role) -> Seg {
    Seg { text: text.into(), role, bold: false, level: None }
}

fn strong(text: impl Into<String>, role: Role) -> Seg {
    Seg { text: text.into(), role, bold: true, level: None }
}

/// The line as it is drawn now, in the active theme.
fn line_of(words: &Words) -> Line<'static> {
    Line::from(
        words
            .iter()
            .map(|w| {
                let style = match w.level {
                    Some(t) => heat_style(t, Role::Bar),
                    None => fg(w.role),
                };
                sp(w.text.clone(), if w.bold { style.add_modifier(Modifier::BOLD) } else { style })
            })
            .collect::<Vec<_>>(),
    )
}

fn lines_of(lines: &[Words]) -> Vec<Line<'static>> {
    lines.iter().map(line_of).collect()
}

/// The lines wrapped at spaces to `w` columns, so that a long line of a header or a footer
/// is whole in a narrow pane.
fn wrapped(lines: &[Words], w: usize) -> Vec<Line<'static>> {
    lines
        .iter()
        .flat_map(|words| {
            let line = line_of(words);
            let segs: Vec<(String, Style)> = line.spans.iter().map(|s| (s.content.to_string(), s.style)).collect();
            ui::wrap_words(&segs, w)
        })
        .collect()
}

pub enum Widget {
    /// The result at a glance: built from the value when it is drawn (`summary_lines`).
    Summary,
    /// `vals[row][col]`; `text` is what a cell shows (empty: the number).
    Heat { rows: Vec<String>, cols: Vec<String>, vals: Vec<Vec<Option<f64>>>, text: Vec<Vec<String>>, diverging: bool, detail: Vec<Vec<Vec<String>>>, drill: bool, row_bars: bool },
    Bars { items: Vec<Bar> },
    Table { cols: Vec<String>, rows: Vec<Vec<Value>>, detail: Vec<Vec<Words>>, requery: Option<&'static str> },
    Scatter { pts: Vec<Pt> },
    Strip { rows: Vec<(String, Vec<Tk>)> },
    Side { left: (String, Vec<Tk>), right: (String, Vec<Tk>), common: usize },
    Tree,
    Text,
}

#[cfg(test)]
impl Widget {
    pub fn name(&self) -> &'static str {
        match self {
            Widget::Summary => "summary",
            Widget::Heat { .. } => "heatmap",
            Widget::Bars { .. } => "bars",
            Widget::Table { .. } => "table",
            Widget::Scatter { .. } => "scatter",
            Widget::Strip { .. } => "strip",
            Widget::Side { .. } => "side",
            Widget::Tree => "tree",
            Widget::Text => "text",
        }
    }
}

/// A selector line over a table: one chip per row (the scales of a sweep), and one per
/// section that holds the same rows another way (FP32 / N64). Moving between those
/// sections keeps the row.
pub struct Select {
    /// What a row is: "scale".
    pub label: String,
    /// The chip of each row, by row index.
    pub items: Vec<String>,
    /// What the sections differ by: "quant".
    pub group: String,
}

/// What the points of a scatter can be coloured by.
pub const COLOUR_BY: [&str; 3] = ["class", "document", "layer"];

pub struct Section {
    pub name: String,
    pub widget: Widget,
    pub header: Vec<Words>,
    pub footer: Vec<Words>,
    /// Cursor: (row, column). Text-like widgets use the row as the first line shown.
    pub cur: (usize, usize),
    /// Table: (column, descending).
    pub sort: Option<(usize, bool)>,
    /// Bars: 0 given order, 1 by size. Scatter: what the points are coloured by.
    pub mode: usize,
    /// A drilled-down section: left with Backspace.
    pub child: bool,
    /// Table: the selector line above it.
    pub select: Option<Select>,
}

impl Section {
    pub fn new(name: impl Into<String>, widget: Widget) -> Section {
        Section { name: name.into(), widget, header: Vec::new(), footer: Vec::new(), cur: (0, 0), sort: None, mode: 0, child: false, select: None }
    }
    fn head(mut self, lines: Vec<Words>) -> Section {
        self.header = lines;
        self
    }
    fn foot(mut self, lines: Vec<Words>) -> Section {
        self.footer = lines;
        self
    }
}

/// What an adapter may look things up with: token pieces and the arguments of the run.
pub struct Cx<'a> {
    pub piece: &'a dyn Fn(u32) -> String,
    pub ids: &'a dyn Fn(&str) -> Vec<u32>,
    pub args: Option<&'a Value>,
}

/// Something a key in the result asks the lab to do.
pub enum Ask {
    /// Run `op` again with these arguments (a re-query from a table row).
    Run { op: &'static str, arguments: Value },
}

/// The op whose report the scatter draws: more sites of the same store are added to the
/// plot by running it again (`ResultView::overlay`).
pub const PCA_OP: &str = "latent_project";
/// The op a neighbour row is added to as a term (`ResultView::term`).
pub const DIRECTION_OP: &str = "latent_direction";
const PCA_SCHEMA: &str = "lain-eval/latent-pca/v1";

pub struct ResultView {
    pub title: String,
    pub value: Value,
    pub args: Option<Value>,
    pub schema: String,
    pub sections: Vec<Section>,
    pub tab: usize,
    /// Tree nodes whose open / closed state was flipped from the default.
    pub flipped: HashSet<String>,
    /// What is unfolded in the summary, by path.
    pub unfolded: HashSet<String>,
    /// The text columns the summary was last drawn in (its paragraph is wrapped to them).
    sum_w: Cell<usize>,
    /// Token labels of the run's prompt (attention heads).
    labels: Vec<String>,
    /// The sites drawn in the scatter, in the order they were added.
    pub sites: Vec<String>,
    /// Rows and columns of the current section, as the last frame drew it.
    pub extent: Cell<(usize, usize)>,
}

type Adapter = fn(&Value, &Cx) -> Option<Vec<Section>>;

/// The report schemas with a renderer of their own: (schema, the widgets it gets, adapter).
/// Everything else, and any adapter that returns `None`, falls back to tables and the tree.
pub const ADAPTERS: &[(&str, &str, Adapter)] = &[
    ("lain-eval/trace-lens/v1", "heatmap", lens),
    ("lain-eval/trace-dla/v1", "bars", dla),
    ("lain-eval/trace-attn/v1", "heatmap", attn),
    ("lain-eval/trace-patch/v1", "heatmap table", patch),
    ("lain-eval/precision-matrix/v1", "bars table", pmatrix),
    ("lain-eval/precision-whatif/v1", "table", whatif),
    ("lain-eval/precision-kv/v1", "table", kv),
    ("lain-eval/precision/v1", "bars table", precision),
    ("lain-eval/steer-find/v1", "table bars", find),
    ("lain-eval/steer-edit/v1", "bars side", edit),
    ("lain-eval/steer-apply/v1", "side", apply),
    ("lain-eval/steer-sweep/v1", "table", sweep),
    ("lain-eval/latent-pca/v1", "scatter bars", pca),
    ("lain-eval/latent-stats/v1", "bars table", lstats),
    ("lain-eval/latent-neighbors/v1", "table", neighbors),
    ("lain-eval/latent-direction/v1", "table bars", direction),
    ("lain-eval/compare/v1", "side strip", compare),
    ("lain-eval/generate/v1", "strip", token_strips),
    ("lain-eval/score/v1", "strip", token_strips),
];

/// The report and its schema: a wrapped tool's library report under `report`, else the
/// result itself.
pub fn report_of(v: &Value) -> (&Value, String) {
    if let Some(r) = v.get("report") {
        if let Some(s) = r.get("schema").and_then(|s| s.as_str()) {
            return (r, s.to_string());
        }
        // trace reports keep the schema in their flattened header; others in `header`
        if let Some(s) = r.get("header").and_then(|h| h.get("schema")).and_then(|s| s.as_str()) {
            return (r, s.to_string());
        }
    }
    (v, v.get("schema").and_then(|s| s.as_str()).unwrap_or("").to_string())
}

// ---- small readers ---------------------------------------------------------------------------

fn num(v: &Value, k: &str) -> Option<f64> {
    v.get(k).and_then(|x| x.as_f64())
}
fn text(v: &Value, k: &str) -> String {
    match v.get(k) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(o) => o.to_string(),
    }
}
fn arr<'a>(v: &'a Value, k: &str) -> &'a [Value] {
    v.get(k).and_then(|x| x.as_array()).map(|a| a.as_slice()).unwrap_or(&[])
}
fn id_of(v: &Value) -> Option<u32> {
    ["id", "token"].iter().find_map(|k| v.get(*k).and_then(|x| x.as_u64())).or_else(|| v.as_u64()).map(|x| x as u32)
}
fn ci(v: &Value, k: &str) -> (Option<f64>, Option<f64>) {
    let a = arr(v, k);
    (a.first().and_then(|x| x.as_f64()), a.get(1).and_then(|x| x.as_f64()))
}
fn fnum(x: f64) -> String {
    if x == 0.0 {
        "0".into()
    } else if x.abs() >= 1000.0 || x.abs() < 0.001 {
        format!("{x:.3e}")
    } else {
        format!("{x:.4}")
    }
}
fn cell_text(v: &Value) -> String {
    match v {
        Value::Null => "-".into(),
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) if n.is_f64() => fnum(n.as_f64().unwrap_or(0.0)),
        other => other.to_string(),
    }
}
fn plain(s: impl Into<String>) -> Words {
    vec![seg(s, Role::Muted)]
}
fn kv_line(pairs: &[(&str, String)]) -> Words {
    let mut out = Vec::new();
    for (k, v) in pairs {
        if v.is_empty() {
            continue;
        }
        out.push(seg(format!("{k} "), Role::Muted));
        out.push(strong(format!("{v}   "), Role::Text));
    }
    out
}
/// A newline inside one line of text.
fn one_line(s: &str) -> String {
    s.replace('\n', glyph::NEWLINE)
}
fn show_piece(s: &str) -> String {
    let v: String = s.chars().map(|c| if c == '\n' { '¶' } else if c == ' ' { '·' } else if c == '\t' { '→' } else { c }).collect();
    if v.is_empty() {
        "∅".into()
    } else {
        v
    }
}
fn tokens_of(ids: &[Value], cx: &Cx) -> Vec<Tk> {
    ids.iter().filter_map(id_of).map(|i| Tk { text: (cx.piece)(i), v: None }).collect()
}

// ---- adapters --------------------------------------------------------------------------------

fn lens(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    let cells = r.get("cells")?.as_array()?;
    let toks = arr(r, "tokens");
    let positions = arr(r, "positions");
    let cols: Vec<String> = positions.iter().enumerate().map(|(i, p)| format!("{} {}", p.as_u64().unwrap_or(i as u64), toks.get(i).and_then(id_of).map(|t| show_piece(&(cx.piece)(t))).unwrap_or_default())).collect();
    let rows: Vec<String> = arr(r, "depth").iter().map(|d| d.as_str().unwrap_or("").to_string()).collect();
    let (mut vals, mut txt, mut detail) = (Vec::new(), Vec::new(), Vec::new());
    for row in cells {
        let row = row.as_array()?;
        vals.push(row.iter().map(|c| num(c, "target_logprob")).collect());
        txt.push(row.iter().map(|c| arr(c, "top").first().and_then(id_of).map(|t| show_piece(&(cx.piece)(t))).unwrap_or_default()).collect());
        detail.push(
            row.iter()
                .map(|c| {
                    let mut d = vec![format!("KL to the final layer {}   entropy {}   target logprob {}  rank {}", fnum(num(c, "kl_to_final").unwrap_or(0.0)), fnum(num(c, "entropy").unwrap_or(0.0)), fnum(num(c, "target_logprob").unwrap_or(0.0)), text(c, "target_rank"))];
                    d.push(arr(c, "top").iter().map(|t| format!("{} {:.2}", id_of(t).map(|i| show_piece(&(cx.piece)(i))).unwrap_or_default(), num(t, "logprob").unwrap_or(0.0))).collect::<Vec<_>>().join("   "));
                    d
                })
                .collect(),
        );
    }
    let head = vec![kv_line(&[("model", text(r, "model_id")), ("quant", text(r, "quant_label")), ("cell", "top-1 piece, coloured by the target's logprob".into())])];
    Some(vec![Section::new("lens", Widget::Heat { rows, cols, vals, text: txt, diverging: false, detail, drill: false, row_bars: false }).head(head)])
}

fn dla(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    let items: Vec<Bar> = r.get("components")?.as_array()?.iter().map(|c| Bar { label: text(c, "name"), v: num(c, "logit").unwrap_or(0.0), lo: None, hi: None }).collect();
    let target = r.get("target").and_then(|t| t.as_u64()).map(|t| show_piece(&(cx.piece)(t as u32))).unwrap_or_default();
    let foot = vec![kv_line(&[("sum", fnum(num(r, "sum").unwrap_or(0.0))), ("logit", fnum(num(r, "logit").unwrap_or(0.0))), ("residual error", fnum(num(r, "residual_error").unwrap_or(0.0))), ("target", target), ("position", text(r, "position"))])];
    Some(vec![Section::new("attribution", Widget::Bars { items }).foot(foot)])
}

fn attn(r: &Value, _cx: &Cx) -> Option<Vec<Section>> {
    let heads = r.get("heads")?.as_array()?;
    let layers: Vec<u64> = arr(r, "layers").iter().filter_map(|x| x.as_u64()).collect();
    let head_ids: Vec<u64> = arr(r, "head_ids").iter().filter_map(|x| x.as_u64()).collect();
    let mut vals = vec![vec![None; head_ids.len()]; layers.len()];
    let mut detail = vec![vec![Vec::new(); head_ids.len()]; layers.len()];
    for h in heads {
        let (li, hi) = (layers.iter().position(|l| Some(*l) == h.get("layer").and_then(|x| x.as_u64())), head_ids.iter().position(|x| Some(*x) == h.get("head").and_then(|x| x.as_u64())));
        if let (Some(li), Some(hi)) = (li, hi) {
            vals[li][hi] = num(h, "entropy_mean");
            detail[li][hi] = vec![format!("entropy {}   previous-token {}   self {}   bos {}   (Enter: the head's query x key pattern)", fnum(num(h, "entropy_mean").unwrap_or(0.0)), fnum(num(h, "prev_token_score").unwrap_or(0.0)), fnum(num(h, "self_score").unwrap_or(0.0)), fnum(num(h, "bos_score").unwrap_or(0.0)))];
        }
    }
    let w = Widget::Heat { rows: layers.iter().map(|l| format!("L{l}")).collect(), cols: head_ids.iter().map(|h| format!("H{h}")).collect(), vals, text: Vec::new(), diverging: false, detail, drill: true, row_bars: false };
    Some(vec![Section::new("heads", w).head(vec![kv_line(&[("model", text(r, "model_id")), ("cell", "mean attention entropy per layer x head".into())])])])
}

/// One head's query x key pattern, built when the head is opened.
fn attn_head(r: &Value, li: usize, hi: usize, labels: &[String]) -> Option<Section> {
    let pat = r.get("patterns")?.get(li)?.get(hi)?.as_array()?;
    let n = pat.len();
    let label = |i: usize| match labels.get(i) {
        Some(l) if labels.len() == n => format!("{i} {l}"),
        _ => i.to_string(),
    };
    let mut vals = vec![vec![None; n]; n];
    for (q, row) in pat.iter().enumerate() {
        let keys = row.as_array()?;
        // a windowed row holds the last `len` keys up to the query
        let first = (q + 1).saturating_sub(keys.len());
        for (j, x) in keys.iter().enumerate() {
            if first + j < n {
                vals[q][first + j] = x.as_f64();
            }
        }
    }
    let (layer, head) = (arr(r, "layers").get(li).cloned().unwrap_or(json!(li)), arr(r, "head_ids").get(hi).cloned().unwrap_or(json!(hi)));
    let mut s = Section::new(format!("L{layer} H{head}"), Widget::Heat { rows: (0..n).map(label).collect(), cols: (0..n).map(label).collect(), vals, text: Vec::new(), diverging: false, detail: Vec::new(), drill: false, row_bars: true });
    s.child = true;
    s.header = vec![plain("query rows x key columns; the selected query's keys are the bars below · Backspace returns")];
    Some(s)
}

fn patch(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    let effect = r.get("effect")?.as_array()?;
    let rows: Vec<String> = arr(r, "patched").iter().map(|s| s.as_str().unwrap_or("").to_string()).collect();
    let cols: Vec<String> = arr(r, "positions").iter().map(|p| p.to_string()).collect();
    let vals: Vec<Vec<Option<f64>>> = effect.iter().map(|row| row.as_array().map(|a| a.iter().map(|x| x.as_f64()).collect()).unwrap_or_default()).collect();
    let mut head = vec![kv_line(&[("metric", r.get("metric").map(cell_text).unwrap_or_default()), ("clean", fnum(num(r, "clean").unwrap_or(0.0))), ("corrupt", fnum(num(r, "corrupt").unwrap_or(0.0))), ("cell", "share of the clean behaviour restored, one hue above 0 and another below".into())])];
    // both prompts' tokens: given as text, or as token IDs in the spec
    for (name, key, spec_key) in [("clean  ", "clean_text", "clean"), ("corrupt", "corrupt_text", "corrupt")] {
        let ids: Vec<u32> = match cx.args.and_then(|a| a.get(key)).and_then(|t| t.as_str()) {
            Some(t) => (cx.ids)(t),
            None => cx.args.and_then(|a| a.get("spec")).map(|s| arr(s, spec_key).iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect()).unwrap_or_default(),
        };
        if !ids.is_empty() {
            let mut words = vec![seg(format!("{name} "), Role::Muted)];
            words.extend(ids.iter().enumerate().map(|(i, id)| seg(format!("{i}:{} ", show_piece(&(cx.piece)(*id))), Role::Text)));
            head.push(words);
        }
    }
    let mut out = vec![Section::new("patching", Widget::Heat { rows, cols, vals, text: Vec::new(), diverging: true, detail: Vec::new(), drill: false, row_bars: false }).head(head)];
    if let Some(t) = table_of("top", arr(r, "top"), cx) {
        out.push(t);
    }
    Some(out)
}

/// The verdict of the G-QAT gate: a word with its mark (`+ pass`, `× fail`, `! ...`), so it
/// reads without colour.
fn gate_line(g: &Value) -> Words {
    let verdict = text(g, "verdict");
    let (mark, role) = match verdict.as_str() {
        "pass" => ("+", Role::Good),
        "fail" => (glyph::REMOVE, Role::Error),
        _ => ("!", Role::Warn),
    };
    let (lo, hi) = ci(g, "ci95_pct");
    vec![
        strong("G-QAT  ", Role::Text),
        strong(format!("{mark} {verdict}"), role),
        seg(format!("   PPL delta {:+.2}%  CI [{:+.2}, {:+.2}]  threshold {:.1}%  {}", num(g, "ppl_delta_pct").unwrap_or(0.0), lo.unwrap_or(0.0), hi.unwrap_or(0.0), num(g, "threshold_pct").unwrap_or(0.0), text(g, "note")), Role::Muted),
    ]
}

fn pmatrix(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    let mut out = Vec::new();
    for c in r.get("cells")?.as_array()? {
        let id = format!("{} {}", text(c, "model_id"), text(c, "dataset"));
        let items: Vec<Bar> = arr(c, "components")
            .iter()
            .filter(|x| x.get("present").and_then(|p| p.as_bool()).unwrap_or(true))
            .map(|x| {
                let cost = x.get("cost_out").cloned().unwrap_or(Value::Null);
                let (lo, hi) = ci(&cost, "ci95");
                Bar { label: format!("{} {}", text(x, "role"), text(x, "quantizer")), v: num(&cost, "nats").unwrap_or(0.0), lo, hi }
            })
            .collect();
        let total = c.get("total").cloned().unwrap_or(Value::Null);
        let (lo, hi) = ci(&total, "ci95");
        let foot = vec![kv_line(&[("sum (all on - all off)", format!("{} nats [{}, {}]", fnum(num(&total, "nats").unwrap_or(0.0)), fnum(lo.unwrap_or(0.0)), fnum(hi.unwrap_or(0.0)))), ("interaction", fnum(num(c, "interaction").unwrap_or(0.0))), ("FP32 CE", fnum(num(c, "fp32_ce").unwrap_or(0.0))), ("N64 CE", fnum(num(c, "n64_ce").unwrap_or(0.0)))])];
        let mut head = vec![kv_line(&[("cost of each quantized component, leave-one-out, nats", id.clone())])];
        if let Some(g) = c.get("gate_qat").filter(|g| g.is_object()) {
            head.insert(0, gate_line(g));
        }
        out.push(Section::new(format!("waterfall {}", text(c, "model_id")), Widget::Bars { items }).head(head).foot(foot));
        if let Some(t) = table_of(&format!("plans {}", text(c, "model_id")), arr(c, "plans"), cx) {
            out.push(t);
        }
    }
    (!out.is_empty()).then_some(out)
}

fn whatif(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    let rows = r.get("rows")?.as_array()?;
    // nats per saved KiB against the trained quantizer of the same role
    let trained = |x: &Value| rows.iter().find(|t| t.get("trained").and_then(|b| b.as_bool()) == Some(true) && ["model_id", "dataset", "role"].iter().all(|k| t.get(*k) == x.get(*k))).and_then(|t| t.get("bytes").and_then(|b| b.as_f64()));
    let with: Vec<Value> = rows
        .iter()
        .map(|x| {
            let mut x = x.clone();
            let per = match (trained(&x), num(&x, "bytes"), num(&x, "delta_nats")) {
                (Some(t), Some(b), Some(d)) if t > b => json!(d / ((t - b) / 1024.0)),
                _ => Value::Null,
            };
            x["nats_per_saved_kib"] = per;
            x
        })
        .collect();
    let mut t = table_of("what-if", &with, cx)?;
    if let Widget::Table { cols, .. } = &t.widget {
        t.sort = cols.iter().position(|c| c == "nats_per_saved_kib").map(|c| (c, false));
    }
    t.header = vec![plain("each weight role under other quantizers; sorted by nats per saved KiB (o next column, O reverse)")];
    Some(vec![t])
}

fn kv(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    let mut out = Vec::new();
    for c in r.get("cells")?.as_array()? {
        let rows: Vec<Value> = arr(c, "corners")
            .iter()
            .map(|k| {
                let (lo, hi) = ci(k, "ci95");
                let mut row = json!({"0 corner": text(k, "label"), "1 weights": k.get("weights"), "2 kv_int8": k.get("kv_int8"), "3 ce": k.get("ce"), "4 ci lo": lo, "5 ci hi": hi});
                for (i, b) in arr(k, "by_position").iter().enumerate() {
                    row[format!("{} pos {}", 6 + i, text(b, "range"))] = b.get("ce").cloned().unwrap_or(Value::Null);
                }
                row
            })
            .collect();
        if let Some(mut t) = table_of(&format!("KV 2x2 {}", text(c, "model_id")), &rows, cx) {
            t.header = vec![kv_line(&[("model", text(c, "model_id")), ("dataset", text(c, "dataset")), ("KV bytes at seq_len", text(c, "kv_bytes_at_seq_len")), ("columns", "CE by position bucket".into())])];
            out.push(t);
        }
        if let Some(t) = table_of(&format!("KV cost {}", text(c, "model_id")), arr(c, "kv_cost"), cx) {
            out.push(t);
        }
    }
    (!out.is_empty()).then_some(out)
}

fn precision(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    let mut out = Vec::new();
    // one report per model, or one for all: look one level down for the three parts
    let mut parts: Vec<&Value> = vec![r];
    for k in ["models", "reports"] {
        parts.extend(arr(r, k).iter());
    }
    for p in parts {
        for (key, f) in [("matrix", pmatrix as Adapter), ("whatif", whatif), ("kv", kv)] {
            if let Some(s) = p.get(key).filter(|x| x.is_object()).and_then(|x| f(x, cx)) {
                out.extend(s);
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

fn find(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    let units = r.get("units")?.as_array()?;
    let mut t = table_of("units", units, cx)?;
    if let Widget::Table { detail, .. } = &mut t.widget {
        *detail = units
            .iter()
            .map(|u| {
                let ex = arr(u, "top_examples");
                let mut words = vec![seg("top examples  ", Role::Muted)];
                let max = ex.iter().filter_map(|e| num(e, "act")).fold(0.0f64, f64::max).max(1e-9);
                for e in ex {
                    let a = num(e, "act").unwrap_or(0.0);
                    // the token, marked by how strongly the unit fired on it (the number follows)
                    words.push(Seg { text: format!(" {} ", e.get("token").and_then(|t| t.as_u64()).map(|t| show_piece(&(cx.piece)(t as u32))).unwrap_or_default()), role: Role::Text, bold: false, level: Some((a / max).clamp(0.0, 1.0)) });
                    words.push(seg(format!(" {a:.2} d{} p{}   ", text(e, "doc"), text(e, "pos")), Role::Muted));
                }
                vec![words]
            })
            .collect();
    }
    t.header = vec![kv_line(&[("model", text(r, "model_id")), ("ranked by", text(r, "ranked_by")), ("activation", text(r, "activation"))])];
    let mut out = vec![t];
    let dead: Vec<Bar> = arr(r, "dead").iter().map(|d| Bar { label: format!("layer {}", text(d, "layer")), v: num(d, "count").unwrap_or(0.0) / num(d, "of").unwrap_or(1.0).max(1.0), lo: None, hi: None }).collect();
    if !dead.is_empty() {
        out.push(Section::new("dead units", Widget::Bars { items: dead }).head(vec![plain("share of hidden units that never fired, per layer")]));
    }
    let experts: Vec<Bar> = arr(r, "experts").iter().filter_map(|e| ["share_in", "share", "load", "freq"].iter().find_map(|k| num(e, k)).map(|v| Bar { label: format!("L{} E{}", text(e, "layer"), text(e, "expert")), v, lo: None, hi: None })).collect();
    if !experts.is_empty() {
        out.push(Section::new("expert share", Widget::Bars { items: experts }).head(vec![plain("share of the selected positions each expert took, per layer")]));
    }
    Some(out)
}

fn gen_pairs(mode: &Value, quant: &str, edited: &str, cx: &Cx, out: &mut Vec<Section>) {
    for g in arr(mode, "generations") {
        // the texts are marked from the first token that differs
        let common = g.get("first_divergence").and_then(|c| c.as_u64()).or_else(|| g.get("common").and_then(|c| c.as_u64())).unwrap_or(0) as usize;
        let name = format!("text {quant} p{}", text(g, "prompt"));
        let mut s = Section::new(name, Widget::Side { left: ("base".into(), tokens_of(arr(g, "base"), cx)), right: (edited.into(), tokens_of(arr(g, "edited"), cx)), common });
        s.header = vec![kv_line(&[("seed", text(g, "seed")), ("same tokens", text(g, "same_tokens")), ("first divergence", text(g, "first_divergence"))])];
        out.push(s);
    }
}

fn edit(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    let mut out = Vec::new();
    for m in r.get("modes")?.as_array()? {
        let quant = text(m, "quant");
        let mut head = Vec::new();
        if let Some(ce) = m.get("ce").filter(|c| c.is_object()) {
            let (lo, hi) = ci(ce, "ci95");
            head.push(kv_line(&[("CE base", fnum(num(ce, "base").unwrap_or(0.0))), ("edited", fnum(num(ce, "edited").unwrap_or(0.0))), ("delta", format!("{:+.4} [{:+.4}, {:+.4}]", num(ce, "delta").unwrap_or(0.0), lo.unwrap_or(0.0), hi.unwrap_or(0.0))), ("significant", text(ce, "significant")), ("docs", text(ce, "docs"))]));
        }
        let mut items = Vec::new();
        let mut foot = Vec::new();
        for l in arr(m, "logits") {
            for t in arr(l, "targets") {
                items.push(Bar { label: format!("p{} {}", text(l, "prompt"), id_of(t).map(|i| show_piece(&(cx.piece)(i))).unwrap_or_default()), v: num(t, "edited_logit").unwrap_or(0.0) - num(t, "base_logit").unwrap_or(0.0), lo: None, hi: None });
            }
            foot.push(kv_line(&[("prompt", text(l, "prompt")), ("KL(base || edited)", fnum(num(l, "kl").unwrap_or(0.0)))]));
        }
        foot.truncate(3);
        head.push(plain("target-logit shift, edited - base"));
        out.push(Section::new(format!("effect {quant}"), Widget::Bars { items }).head(head).foot(foot));
        gen_pairs(m, &quant, "edited", cx, &mut out);
    }
    (!out.is_empty()).then_some(out)
}

fn apply(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    let mut out = Vec::new();
    for m in r.get("modes")?.as_array()? {
        gen_pairs(m, &text(m, "quant"), "steered", cx, &mut out);
    }
    (!out.is_empty()).then_some(out)
}

/// A number as a chip: up to four decimals, no trailing zeros.
fn short(x: f64) -> String {
    let t = format!("{x:.4}");
    let t = t.trim_end_matches('0').trim_end_matches('.');
    if t.is_empty() || t == "-0" {
        "0".into()
    } else {
        t.to_string()
    }
}

/// A sweep row with its columns in reading order (the scale first, the measurements, then
/// the flags); a column the list does not name follows them.
fn ordered(x: &Value, quant: bool) -> Value {
    const COLS: [&str; 9] = ["quant", "scale", "effective_scale", "target_logprob_shift", "kl_to_base", "ce_pos", "ce_neg", "exact", "cross_mode"];
    let mut out = serde_json::Map::new();
    for (k, v) in x.as_object().into_iter().flatten() {
        if k == "sample" || (k == "quant" && !quant) {
            continue;
        }
        let at = COLS.iter().position(|c| c == k).unwrap_or(COLS.len());
        out.insert(format!("{at} {k}"), v.clone());
    }
    Value::Object(out)
}

/// The dose-response of a steering sweep: one table per quant mode (FP32, N64), a row per
/// scale, under a selector line (the scales, the modes). With both modes, every row in one
/// table as well.
fn sweep(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    let rows = r.get("rows")?.as_array()?;
    let sample = |x: &Value| vec![vec![seg("sample  ", Role::Muted), seg(one_line(&tokens_of(arr(x, "sample"), cx).iter().map(|t| t.text.as_str()).collect::<String>()), Role::Text)]];
    let head = |more: Words| vec![kv_line(&[("model", text(r, "model_id")), ("site", text(r, "site")), ("fit quant", text(r, "fit_quant")), ("norm matched", text(r, "norm_matched"))]), more];
    // what the report says of a mode's rows, when they all agree
    let flag = |mine: &[&Value], k: &str| match mine.first().map(|x| text(x, k)) {
        Some(v) if mine.iter().all(|x| text(x, k) == v) => v,
        _ => "mixed".into(),
    };
    let mut quants: Vec<String> = Vec::new();
    for x in rows {
        let q = text(x, "quant");
        if !quants.contains(&q) {
            quants.push(q);
        }
    }
    let mut out = Vec::new();
    for q in &quants {
        let mine: Vec<&Value> = rows.iter().filter(|x| text(x, "quant") == *q).collect();
        let bare: Vec<Value> = mine.iter().map(|x| ordered(x, false)).collect();
        let Some(mut t) = table_of(&q.to_uppercase(), &bare, cx) else { continue };
        if let Widget::Table { detail, .. } = &mut t.widget {
            *detail = mine.iter().map(|x| sample(x)).collect();
        }
        t.header = head(kv_line(&[("rows", format!("one per scale, in {}", q.to_uppercase())), ("exact", flag(&mine, "exact")), ("cross mode", flag(&mine, "cross_mode"))]));
        t.select = Some(Select { label: "scale".into(), items: mine.iter().map(|x| num(x, "scale").map(short).unwrap_or_else(|| text(x, "scale"))).collect(), group: "quant".into() });
        out.push(t);
    }
    if quants.len() != 1 {
        let all: Vec<Value> = rows.iter().map(|x| ordered(x, true)).collect();
        let mut t = table_of("all rows", &all, cx)?;
        if let Widget::Table { detail, .. } = &mut t.widget {
            *detail = rows.iter().map(sample).collect();
        }
        t.header = head(kv_line(&[("rows", "one per scale and quant".into())]));
        out.push(t);
    }
    (!out.is_empty()).then_some(out)
}

/// The layer a site is read at, as a colour group: `L3 resid_post.3`; a site without a
/// layer (`embed`, `final_norm`) is its own group.
fn layer_of(site: &str) -> String {
    match site.rsplit_once('.').filter(|(_, n)| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit())) {
        Some((_, n)) => format!("L{n} {site}"),
        None => site.to_string(),
    }
}

/// The points of a projection report, each tagged with its class, document and layer.
fn pca_points(r: &Value, cx: &Cx) -> Option<Vec<Pt>> {
    let layer = layer_of(&text(r, "site"));
    Some(r.get("points")?.as_array()?.iter().filter_map(|p| Some(Pt { x: num(p, "x")?, y: num(p, "y")?, groups: [text(p, "class"), format!("doc {}", text(p, "doc")), layer.clone()], label: format!("{}  row {} doc {} pos {}", p.get("token").and_then(|t| t.as_u64()).map(|t| show_piece(&(cx.piece)(t as u32))).unwrap_or_default(), text(p, "row"), text(p, "doc"), text(p, "pos")) })).collect())
}

const PCA_KEYS: &str = "a adds a site of the store (a layer) · o colours by class / document / layer";
/// What the colours of a token strip mean: the four steps of `theme::heat`, each in its role.
fn heat_legend() -> Words {
    vec![seg("tokens by log-probability:  ", Role::Muted), seg("p above 0.5", Role::Text), seg("   ", Role::Muted), seg("0.1 to 0.5", Role::Heat1), seg("   ", Role::Muted), seg("0.01 to 0.1", Role::Heat2), seg("   ", Role::Muted), seg("below 0.01", Role::Heat3)]
}
const PCA_BASIS: &str = "each site in its own PC1 x PC2 (one PCA per site): compare shapes, not positions";

fn pca(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    let pts = pca_points(r, cx)?;
    let head = vec![kv_line(&[("site", text(r, "site")), ("dim", text(r, "dim")), ("rows", text(r, "rows")), ("total variance", fnum(num(r, "total_variance").unwrap_or(0.0)))]), plain(PCA_KEYS)];
    let mut out = vec![Section::new("PC1 x PC2", Widget::Scatter { pts }).head(head)];
    let scree: Vec<Bar> = arr(r, "explained").iter().enumerate().filter_map(|(i, x)| x.as_f64().map(|v| Bar { label: format!("PC{}", i + 1), v, lo: None, hi: None })).collect();
    if !scree.is_empty() {
        out.push(Section::new("scree", Widget::Bars { items: scree }).head(vec![plain("share of the variance each principal component explains")]));
    }
    Some(out)
}

fn lstats(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    let sites = r.get("sites")?.as_array()?;
    let mut out = Vec::new();
    let norms: Vec<Bar> = arr(r, "norm_growth").iter().map(|n| Bar { label: text(n, "site"), v: num(n, "norm_mean").unwrap_or(0.0), lo: None, hi: None }).collect();
    if !norms.is_empty() {
        out.push(Section::new("norm by layer", Widget::Bars { items: norms }).head(vec![plain("mean activation norm at each site, in depth order")]));
    }
    out.extend(table_of("sites", sites, cx));
    (!out.is_empty()).then_some(out)
}

fn neighbor_rows(r: &Value, cx: &Cx) -> Vec<Value> {
    arr(r, "neighbors")
        .iter()
        .map(|n| {
            let mut n = n.clone();
            if let Some(t) = n.get("token").and_then(|t| t.as_u64()) {
                n["piece"] = json!(show_piece(&(cx.piece)(t as u32)));
            }
            n
        })
        .collect()
}

fn neighbors(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    r.get("neighbors")?.as_array()?;
    let mut t = table_of("neighbours", &neighbor_rows(r, cx), cx)?;
    if let Widget::Table { requery, .. } = &mut t.widget {
        *requery = Some("latent_neighbors");
    }
    t.header = vec![kv_line(&[("space", text(r, "space")), ("metric", r.get("metric").map(cell_text).unwrap_or_default()), ("candidates", text(r, "candidates")), ("Enter", "query again from the selected row".into())])];
    Some(vec![t])
}

fn direction(r: &Value, cx: &Cx) -> Option<Vec<Section>> {
    r.get("neighbors")?.as_array()?;
    let mut out = Vec::new();
    if let Some(mut t) = table_of("neighbours", &neighbor_rows(r, cx), cx) {
        if let Widget::Table { requery, .. } = &mut t.widget {
            *requery = Some("latent_neighbors");
        }
        t.header = vec![kv_line(&[("space", text(r, "space")), ("norm", fnum(num(r, "norm").unwrap_or(0.0))), ("Enter", "neighbours of the selected row".into())])];
        out.push(t);
    }
    let mut lensed = Vec::new();
    for k in ["unembed_top", "unembed_bottom"] {
        for t in arr(r, k) {
            if let Some(v) = ["logit", "score", "logprob", "value"].iter().find_map(|f| num(t, f)) {
                lensed.push(Bar { label: id_of(t).map(|i| show_piece(&(cx.piece)(i))).unwrap_or_default(), v, lo: None, hi: None });
            }
        }
    }
    if !lensed.is_empty() {
        out.push(Section::new("logit lens", Widget::Bars { items: lensed }).head(vec![plain("tokens the direction pushes up and down, read through the unembedding")]));
    }
    let hist = r.get("projection_hist").cloned().unwrap_or(Value::Null);
    let counts: Vec<Bar> = arr(&hist, "counts").iter().enumerate().filter_map(|(i, c)| c.as_f64().map(|v| Bar { label: arr(&hist, "edges").get(i).and_then(|e| e.as_f64()).map(fnum).unwrap_or_else(|| i.to_string()), v, lo: None, hi: None })).collect();
    if !counts.is_empty() {
        out.push(Section::new("projection", Widget::Bars { items: counts }).head(vec![kv_line(&[("mean", fnum(num(r, "projection_mean").unwrap_or(0.0))), ("std", fnum(num(r, "projection_std").unwrap_or(0.0)))])]));
    }
    (!out.is_empty()).then_some(out)
}

fn strip_of(v: &Value) -> Option<Vec<Tk>> {
    let a = v.as_array()?;
    if a.is_empty() || !a.iter().all(|t| t.get("piece").is_some()) {
        return None;
    }
    Some(a.iter().map(|t| Tk { text: text(t, "piece"), v: num(t, "logprob") }).collect())
}

/// `compare`: the sides' texts side by side with the divergence marked, and their token
/// strips. (The eval-suite comparison shares the schema string; it has no `a.text`.)
fn compare(r: &Value, _cx: &Cx) -> Option<Vec<Section>> {
    let sides: Vec<&Value> = match r.get("sides").and_then(|s| s.as_array()) {
        Some(s) => s.iter().collect(),
        None => vec![r.get("a")?, r.get("b")?],
    };
    if sides.len() < 2 || sides.iter().any(|s| s.get("text").and_then(|t| t.as_str()).is_none()) {
        return None;
    }
    let toks = |s: &Value| strip_of(s.get("tokens").unwrap_or(&Value::Null)).unwrap_or_else(|| text(s, "text").chars().map(|c| Tk { text: c.to_string(), v: None }).collect());
    let label = |s: &Value| format!("{} {}", text(s, "model_id"), s.get("variant").map(|v| text(v, "quant")).unwrap_or_default());
    let (a, b) = (toks(sides[0]), toks(sides[1]));
    let common = a.iter().zip(b.iter()).take_while(|(x, y)| x.text == y.text).count();
    let mut out = vec![Section::new("side by side", Widget::Side { left: (label(sides[0]), a), right: (label(sides[1]), b), common }).head(vec![kv_line(&[("seed", text(r, "seed")), ("first divergence", text(r, "first_divergence")), ("sides", sides.len().to_string())])])];
    let rows: Vec<(String, Vec<Tk>)> = sides.iter().filter_map(|s| strip_of(s.get("tokens")?).map(|t| (label(s), t))).collect();
    if !rows.is_empty() {
        out.push(Section::new("tokens", Widget::Strip { rows }).head(vec![heat_legend()]));
    }
    Some(out)
}

/// `generate` / `score` with `per_token`: the tokens coloured by logprob.
fn token_strips(r: &Value, _cx: &Cx) -> Option<Vec<Section>> {
    let mut rows = Vec::new();
    let mut one = |v: &Value| {
        if let Some(t) = v.get("tokens").and_then(strip_of) {
            rows.push((format!("{} {}", text(v, "model_id"), v.get("variant").map(|x| text(x, "quant")).unwrap_or_default()), t));
        }
    };
    one(r);
    for x in arr(r, "results") {
        one(x);
    }
    (!rows.is_empty()).then(|| vec![Section::new("tokens", Widget::Strip { rows }).head(vec![heat_legend()])])
}

// ---- generic: tables and the tree ------------------------------------------------------------

/// A table of an array of objects: one column per key that holds a scalar somewhere; what
/// is nested goes to the selected row's detail lines.
pub fn table_of(name: &str, rows: &[Value], _cx: &Cx) -> Option<Section> {
    if rows.is_empty() || !rows.iter().all(|r| r.is_object()) {
        return None;
    }
    let scalar = |v: &Value| !v.is_object() && !v.is_array();
    let mut cols: Vec<String> = Vec::new();
    let mut nested: Vec<String> = Vec::new();
    for r in rows {
        for (k, v) in r.as_object().into_iter().flatten() {
            let list = if scalar(v) { &mut cols } else { &mut nested };
            if !list.contains(k) {
                list.push(k.clone());
            }
        }
    }
    nested.retain(|k| !cols.contains(k));
    if cols.is_empty() {
        return None;
    }
    // names and labels first, then the numbers, each in the report's own order
    cols.sort_by_key(|c| !rows.iter().any(|r| r.get(c).map(|v| v.is_string()).unwrap_or(false)));
    let data: Vec<Vec<Value>> = rows.iter().map(|r| cols.iter().map(|c| r.get(c).filter(|v| scalar(v)).cloned().unwrap_or(Value::Null)).collect()).collect();
    let detail = rows.iter().map(|r| nested.iter().filter_map(|k| r.get(k).map(|v| vec![seg(format!("{k}  "), Role::Muted), seg(compact(v, 400), Role::Text)])).collect()).collect();
    // sort prefixes ("0 corner") are for column order only
    let cols = cols.iter().map(|c| c.trim_start_matches(|ch: char| ch.is_ascii_digit()).trim_start().to_string()).collect();
    Some(Section::new(name, Widget::Table { cols, rows: data, detail, requery: None }))
}

fn compact(v: &Value, max: usize) -> String {
    let s = v.to_string();
    if s.chars().count() > max {
        format!("{}…", s.chars().take(max).collect::<String>())
    } else {
        s
    }
}

fn find_tables(v: &Value, name: &str, depth: usize, cx: &Cx, out: &mut Vec<Section>) {
    let Some(o) = v.as_object() else { return };
    for (k, x) in o {
        if out.len() >= 12 {
            return;
        }
        let label = if name.is_empty() { k.clone() } else { format!("{name}.{k}") };
        match x {
            Value::Array(a) => {
                if let Some(t) = strip_of(x) {
                    out.push(Section::new(label, Widget::Strip { rows: vec![(k.clone(), t)] }));
                } else if let Some(t) = table_of(&label, a, cx) {
                    out.push(t);
                }
            }
            Value::Object(_) if depth < 3 && !matches!(k.as_str(), "provenance" | "tool") => find_tables(x, &label, depth + 1, cx, out),
            _ => {}
        }
    }
}

pub struct TreeLine {
    pub depth: usize,
    pub key: String,
    pub text: String,
    pub path: String,
    pub kids: bool,
    pub open: bool,
}

fn inline(v: &Value) -> bool {
    match v {
        Value::Array(a) => a.len() <= 12 && a.iter().all(|x| !x.is_object() && !x.is_array()),
        Value::Object(o) => o.is_empty(),
        _ => true,
    }
}

/// The JSON tree as lines; a node below depth 2 starts closed.
pub fn tree_lines(v: &Value, flipped: &HashSet<String>) -> Vec<TreeLine> {
    fn walk(v: &Value, key: String, path: String, depth: usize, flipped: &HashSet<String>, out: &mut Vec<TreeLine>) {
        if inline(v) {
            out.push(TreeLine { depth, key, text: compact(v, 200), path, kids: false, open: false });
            return;
        }
        let open = (depth < 2) ^ flipped.contains(&path);
        let n = match v {
            Value::Array(a) => format!("[{}]", a.len()),
            Value::Object(o) => format!("{{{}}}", o.len()),
            _ => String::new(),
        };
        out.push(TreeLine { depth, key, text: n, path: path.clone(), kids: true, open });
        if !open {
            return;
        }
        match v {
            Value::Array(a) => {
                for (i, x) in a.iter().enumerate().take(2000) {
                    walk(x, i.to_string(), format!("{path}/{i}"), depth + 1, flipped, out);
                }
            }
            Value::Object(o) => {
                for (k, x) in o {
                    walk(x, k.clone(), format!("{path}/{k}"), depth + 1, flipped, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk(v, "result".into(), String::new(), 0, flipped, &mut out);
    out
}

// ---- the view --------------------------------------------------------------------------------

impl ResultView {
    /// The sections of a result: the adapter of its schema, else tables; the tree last.
    pub fn new(title: impl Into<String>, value: Value, args: Option<Value>, cx: &Cx) -> ResultView {
        let (sections, schema) = {
            let (report, schema) = report_of(&value);
            let cx = Cx { piece: cx.piece, ids: cx.ids, args: args.as_ref() };
            let mut sections = ADAPTERS.iter().find(|(s, _, _)| *s == schema).and_then(|(_, _, f)| f(report, &cx)).unwrap_or_default();
            if sections.is_empty() {
                find_tables(&value, "", 0, &cx, &mut sections);
            }
            // the summary first, the tree last: every result has both
            sections.insert(0, Section::new("summary", Widget::Summary));
            sections.push(Section::new("json", Widget::Tree));
            (sections, schema)
        };
        let labels = args.as_ref().and_then(|a| a.get("text")).and_then(|t| t.as_str()).map(|t| (cx.ids)(t).iter().map(|i| show_piece(&(cx.piece)(*i))).collect()).unwrap_or_default();
        let sites = if schema == PCA_SCHEMA { report_of(&value).0.get("site").and_then(|s| s.as_str()).map(|s| vec![s.to_string()]).unwrap_or_default() } else { Vec::new() };
        ResultView { title: title.into(), value, args, schema, sections, tab: 0, flipped: HashSet::new(), unfolded: HashSet::new(), sum_w: Cell::new(60), labels, sites, extent: Cell::new((0, 0)) }
    }

    /// A message (an error, a note) as a result.
    pub fn message(title: impl Into<String>, lines: Vec<String>, value: Value) -> ResultView {
        let mut s = Section::new("message", Widget::Text);
        s.header = lines.into_iter().map(|l| vec![seg(l, Role::Text)]).collect();
        ResultView { title: title.into(), value, args: None, schema: String::new(), sections: vec![s, Section::new("json", Widget::Tree)], tab: 0, flipped: HashSet::new(), unfolded: HashSet::new(), sum_w: Cell::new(60), labels: Vec::new(), sites: Vec::new(), extent: Cell::new((0, 0)) }
    }

    pub fn section(&self) -> &Section {
        &self.sections[self.tab.min(self.sections.len() - 1)]
    }

    /// Display order of a table's rows under the current sort.
    fn order(s: &Section) -> Vec<usize> {
        let Widget::Table { rows, .. } = &s.widget else { return Vec::new() };
        let mut idx: Vec<usize> = (0..rows.len()).collect();
        if let Some((c, desc)) = s.sort {
            idx.sort_by(|&a, &b| {
                let (x, y) = (&rows[a][c], &rows[b][c]);
                let o = match (x.as_f64(), y.as_f64()) {
                    (Some(p), Some(q)) => p.partial_cmp(&q).unwrap_or(std::cmp::Ordering::Equal),
                    // empty cells go last whichever way the column is sorted
                    (Some(_), None) => return std::cmp::Ordering::Less,
                    (None, Some(_)) => return std::cmp::Ordering::Greater,
                    _ => cell_text(x).cmp(&cell_text(y)),
                };
                if desc {
                    o.reverse()
                } else {
                    o
                }
            });
        }
        idx
    }

    fn bar_order(s: &Section) -> Vec<usize> {
        let Widget::Bars { items } = &s.widget else { return Vec::new() };
        let mut idx: Vec<usize> = (0..items.len()).collect();
        if s.mode == 1 {
            idx.sort_by(|&a, &b| items[b].v.abs().partial_cmp(&items[a].v.abs()).unwrap_or(std::cmp::Ordering::Equal));
        }
        idx
    }

    pub fn set_tab(&mut self, i: usize) {
        if i < self.sections.len() {
            self.carry(self.tab, i);
            self.tab = i;
        }
    }

    /// Between two sections under a selector line (FP32 and N64 of a sweep): the row with
    /// the same chip (the same scale) is selected in the one moved to.
    fn carry(&mut self, from: usize, to: usize) {
        if from == to || from >= self.sections.len() {
            return;
        }
        let chip = {
            let s = &self.sections[from];
            let Some(sel) = &s.select else { return };
            match Self::order(s).get(s.cur.0).and_then(|&r| sel.items.get(r)) {
                Some(c) => c.clone(),
                None => return,
            }
        };
        let t = &self.sections[to];
        let Some(sel) = &t.select else { return };
        if let Some(i) = Self::order(t).iter().position(|&r| sel.items.get(r) == Some(&chip)) {
            self.sections[to].cur.0 = i;
        }
    }

    /// `q`: the next section under the same selector line (FP32 <-> N64), on the same row.
    /// False when this section has no selector, or no other section shares it.
    pub fn toggle_group(&mut self) -> bool {
        let n = self.sections.len();
        if self.sections[self.tab.min(n - 1)].select.is_none() {
            return false;
        }
        match (1..n).map(|d| (self.tab + d) % n).find(|&i| self.sections[i].select.is_some()) {
            Some(i) => {
                self.set_tab(i);
                true
            }
            None => false,
        }
    }

    /// The scatter of a projection can take more sites: the op to run again, the arguments
    /// of this run (the site is replaced), and the site offered next (the layer after the
    /// last one drawn). `None` when the current section is no such scatter.
    pub fn overlay(&self) -> Option<(&'static str, Value, String)> {
        if self.schema != PCA_SCHEMA || !matches!(self.section().widget, Widget::Scatter { .. }) {
            return None;
        }
        let args = self.args.clone().filter(|a| a.get("spec").map(|s| s.is_object()).unwrap_or(false))?;
        let next = self.sites.last().and_then(|s| s.rsplit_once('.')).and_then(|(stem, n)| n.parse::<u64>().ok().map(|n| format!("{stem}.{}", n + 1))).unwrap_or_default();
        Some((PCA_OP, args, next))
    }

    /// Adds the points of another projection (another site of the same store) to the
    /// scatter, as another layer, and colours by layer. Each site keeps its own PC1 x PC2:
    /// the op projects one site per run. Returns the site added.
    pub fn add_layer(&mut self, value: &Value, cx: &Cx) -> Result<String, String> {
        let (report, schema) = report_of(value);
        if schema != PCA_SCHEMA {
            return Err(format!("not a projection ({schema})"));
        }
        let site = text(report, "site");
        if self.sites.contains(&site) {
            return Err(format!("{site} is in the plot already"));
        }
        let more = pca_points(report, cx).ok_or("the projection has no points")?;
        let Some(s) = self.sections.iter_mut().find(|s| matches!(s.widget, Widget::Scatter { .. })) else { return Err("no scatter to add to".into()) };
        if let Widget::Scatter { pts } = &mut s.widget {
            pts.extend(more);
        }
        s.mode = 2;
        self.sites.push(site.clone());
        s.header = vec![kv_line(&[("sites", self.sites.join(", "))]), plain(PCA_BASIS), plain(PCA_KEYS)];
        Ok(site)
    }

    fn step_tab(&mut self, d: isize) {
        let n = self.sections.len() as isize;
        let mut t = self.tab as isize;
        for _ in 0..n {
            t = (t + d).rem_euclid(n);
            if !self.sections[t as usize].child {
                break;
            }
        }
        self.carry(self.tab, t as usize);
        self.tab = t as usize;
    }

    pub fn move_by(&mut self, dr: isize, dc: isize) {
        let (rows, cols) = self.extent.get();
        let s = &mut self.sections[self.tab];
        if let Widget::Scatter { pts } = &s.widget {
            // the cursor walks to the nearest point in that direction
            if let Some(cur) = pts.get(s.cur.0) {
                let best = pts.iter().enumerate().filter(|(i, p)| *i != s.cur.0 && ((p.x - cur.x) * dc as f64 - (p.y - cur.y) * dr as f64) > 0.0).min_by(|a, b| {
                    let d = |p: &Pt| (p.x - cur.x).powi(2) + (p.y - cur.y).powi(2);
                    d(a.1).partial_cmp(&d(b.1)).unwrap_or(std::cmp::Ordering::Equal)
                });
                if let Some((i, _)) = best {
                    s.cur.0 = i;
                }
            }
            return;
        }
        s.cur.0 = (s.cur.0 as isize + dr).clamp(0, rows.saturating_sub(1) as isize) as usize;
        s.cur.1 = (s.cur.1 as isize + dc).clamp(0, cols.saturating_sub(1) as isize) as usize;
    }

    pub fn sort_by(&mut self, col: usize) {
        let s = &mut self.sections[self.tab];
        if let Widget::Table { cols, .. } = &s.widget {
            if col < cols.len() {
                s.sort = match s.sort {
                    Some((c, desc)) if c == col => Some((c, !desc)),
                    _ => Some((col, false)),
                };
                s.cur.0 = 0;
            }
        }
    }

    /// `o`: the next sort column / bar order / colouring. `O`: reverse.
    pub fn sort_next(&mut self, reverse: bool) {
        let s = &mut self.sections[self.tab];
        match &s.widget {
            Widget::Table { cols, .. } if !cols.is_empty() => {
                s.sort = match (s.sort, reverse) {
                    (Some((c, d)), true) => Some((c, !d)),
                    (None, true) => Some((0, true)),
                    (Some((c, _)), false) => Some(((c + 1) % cols.len(), false)),
                    (None, false) => Some((0, false)),
                };
                s.cur.0 = 0;
            }
            Widget::Bars { .. } => s.mode = 1 - s.mode.min(1),
            Widget::Scatter { .. } => s.mode = (s.mode + 1) % COLOUR_BY.len(),
            _ => {}
        }
    }

    /// Enter: open a head, toggle a tree node, or re-query from a table row.
    pub fn enter(&mut self) -> Option<Ask> {
        let tab = self.tab;
        let cur = self.sections[tab].cur;
        match &self.sections[tab].widget {
            Widget::Heat { drill: true, .. } => {
                let (report, _) = report_of(&self.value);
                if let Some(s) = attn_head(report, cur.0, cur.1, &self.labels) {
                    self.sections.retain(|s| !s.child);
                    self.sections.insert(tab + 1, s);
                    self.tab = tab + 1;
                }
                None
            }
            Widget::Tree => {
                if let Some(l) = tree_lines(&self.value, &self.flipped).get(cur.0) {
                    if l.kids && !self.flipped.remove(&l.path) {
                        self.flipped.insert(l.path.clone());
                    }
                }
                None
            }
            Widget::Summary => {
                if let Some(SumLine { kind: SumKind::Fold { .. }, path, .. }) = summary_lines(&self.value, &self.unfolded, self.sum_w.get()).get(cur.0) {
                    if !self.unfolded.remove(path) {
                        self.unfolded.insert(path.clone());
                    }
                }
                None
            }
            Widget::Table { requery: Some(op), .. } => {
                let (kind, value) = self.row_ref()?;
                let key = kind;
                // the spec keeps its space, metric and k; only the query (flattened into
                // the spec, tagged by `query`) is replaced
                let mut arguments = self.args.clone().filter(|a| a.is_object()).unwrap_or_else(|| json!({}));
                let spec = arguments.as_object_mut()?.entry("spec").or_insert_with(|| json!({}));
                if !spec.is_object() {
                    *spec = json!({});
                }
                let o = spec.as_object_mut()?;
                for k in ["query", "token", "row", "tokens", "pos", "vector", "terms", "lens_top", "hist_bins", "write_vector", "label"] {
                    o.remove(k);
                }
                o.insert("query".into(), json!(kind));
                o.insert(key.into(), value);
                Some(Ask::Run { op, arguments })
            }
            _ => None,
        }
    }

    /// What the selected row of a neighbour table stands for: a token of the embedding
    /// space, or a stored row.
    fn row_ref(&self) -> Option<(&'static str, Value)> {
        let s = &self.sections[self.tab];
        let Widget::Table { cols, rows, requery: Some(_), .. } = &s.widget else { return None };
        let row = rows.get(*Self::order(s).get(s.cur.0)?)?;
        let get = |name: &str| cols.iter().position(|c| c == name).and_then(|i| row.get(i)).filter(|v| !v.is_null()).cloned();
        // an embedding-space row is a token; a store row is a stored activation
        let (report, _) = report_of(&self.value);
        match (text(report, "space").starts_with("emb"), get("token"), get("index")) {
            (true, Some(t), _) => Some(("token", t)),
            (_, _, Some(i)) => Some(("row", i)),
            (_, Some(t), None) => Some(("token", t)),
            _ => None,
        }
    }

    /// `+` / `-` on a neighbour row: the row as a term of a direction with that weight, and
    /// the arguments that keep a new direction in the space the row is from (`model`,
    /// `store`, and the spec's space, site, metric, k and quant). `None` off such a row, or
    /// when the arguments of the run are not known (a result opened from a file).
    pub fn term(&self, weight: f64) -> Option<(Value, Value)> {
        let (kind, value) = self.row_ref()?;
        let args = self.args.as_ref()?;
        let mut seed = serde_json::Map::new();
        for k in ["model", "store"] {
            if let Some(v) = args.get(k).filter(|v| !v.is_null()) {
                seed.insert(k.into(), v.clone());
            }
        }
        let mut spec = serde_json::Map::new();
        for k in ["space", "site", "projected", "metric", "k", "quant"] {
            if let Some(v) = args.get("spec").and_then(|s| s.get(k)).filter(|v| !v.is_null()) {
                spec.insert(k.into(), v.clone());
            }
        }
        seed.insert("spec".into(), Value::Object(spec));
        Some((Value::Object(seed), json!({"term": kind, kind: value, "weight": weight})))
    }

    /// Backspace: leave a drilled-down section.
    pub fn back(&mut self) {
        if self.sections[self.tab].child {
            self.sections.remove(self.tab);
            self.tab = self.tab.saturating_sub(1);
        }
    }

    pub fn key_tab(&mut self, d: isize) {
        self.step_tab(d);
    }

    /// A click on a plot: the nearest point becomes the cursor.
    pub fn pick_point(&mut self, fx: f64, fy: f64) {
        let s = &mut self.sections[self.tab];
        if let Widget::Scatter { pts } = &s.widget {
            if let Some((x0, x1, y0, y1)) = bounds(pts) {
                let (x, y) = (x0 + fx * (x1 - x0), y1 - fy * (y1 - y0));
                let d = |p: &Pt| ((p.x - x) / (x1 - x0).max(1e-12)).powi(2) + ((p.y - y) / (y1 - y0).max(1e-12)).powi(2);
                if let Some((i, _)) = pts.iter().enumerate().min_by(|a, b| d(a.1).partial_cmp(&d(b.1)).unwrap_or(std::cmp::Ordering::Equal)) {
                    s.cur.0 = i;
                }
            }
        }
    }
}

fn bounds(pts: &[Pt]) -> Option<(f64, f64, f64, f64)> {
    let first = pts.first()?;
    let (mut x0, mut x1, mut y0, mut y1) = (first.x, first.x, first.y, first.y);
    for p in pts {
        x0 = x0.min(p.x);
        x1 = x1.max(p.x);
        y0 = y0.min(p.y);
        y1 = y1.max(p.y);
    }
    let (px, py) = (((x1 - x0) * 0.05).max(1e-6), ((y1 - y0) * 0.05).max(1e-6));
    Some((x0 - px, x1 + px, y0 - py, y1 + py))
}

// ---- the summary -----------------------------------------------------------------------------

/// What a line of the summary is.
#[derive(Debug, Clone, PartialEq)]
pub enum SumKind {
    /// The name of the text that follows (`text`, `message`).
    Label,
    /// A line of that text.
    Para,
    /// A field and its value.
    Scalar,
    /// An object or an array, folded or unfolded.
    Fold { open: bool },
    Blank,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SumLine {
    pub indent: usize,
    pub kind: SumKind,
    pub key: String,
    pub text: String,
    /// Where the value is in the result (what `unfolded` holds for an open fold).
    pub path: String,
}

/// A number as the summary shows it, for a person: an integer whole, a float that is four
/// significant digits or fewer as it is, a longer one rounded to four with the zeros the
/// rounding left at its end dropped (`0.9739`, `7.73`, `978.8`, `22260`, `1.235e12`; a
/// 32-bit `0.7` that arrives as `0.699999988079071` reads `0.7`). Digits before the point
/// and the digits of an exponent form are never touched. Display only: the tree shows
/// every digit.
pub fn sig4(n: &serde_json::Number) -> String {
    if !n.is_f64() {
        return n.to_string();
    }
    let x = n.as_f64().unwrap_or(0.0);
    let given = n.to_string();
    let digits = given.split(['e', 'E']).next().unwrap_or("").chars().filter(|c| c.is_ascii_digit()).collect::<String>();
    if x == 0.0 || !x.is_finite() || digits.trim_start_matches('0').len() <= 4 {
        return given;
    }
    let e = x.abs().log10().floor() as i32;
    if (-4..4).contains(&e) {
        let s = format!("{x:.*}", (3 - e) as usize);
        // the zeros after the last digit that says something; one decimal stays, so that a
        // float still reads as one
        match s.find('.') {
            Some(dot) => {
                let kept = s.trim_end_matches('0').len().max(dot + 2);
                s[..kept].to_string()
            }
            None => s,
        }
    } else if (4..9).contains(&e) {
        // a large number stays a plain one, its last digits zero
        let unit = 10f64.powi(e - 3);
        format!("{:.0}", (x / unit).round() * unit)
    } else {
        format!("{x:.3e}")
    }
}

/// A value on one line of the summary; `None` for what is folded instead.
fn sum_text(v: &Value) -> Option<String> {
    Some(match v {
        Value::Null => "-".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => sig4(n),
        Value::String(s) => one_line(s),
        Value::Object(o) if o.is_empty() => "none".into(),
        Value::Array(a) if a.is_empty() => "none".into(),
        // a short list of plain values reads better on its line than behind a fold
        Value::Array(a) if a.len() <= 6 && a.iter().all(|x| !x.is_object() && !x.is_array()) => {
            let t = a.iter().filter_map(sum_text).collect::<Vec<_>>().join(", ");
            if t.width() > 40 {
                return None;
            }
            t
        }
        _ => return None,
    })
}

/// What was asked, at the head of a summary, in this order.
const SUM_HEAD: [&str; 2] = ["prompt", "variant"];
/// What came of it, in the order a person reads it: the counts, why it stopped and from
/// which seed, the speeds, how sure the model was, the sampling values.
const SUM_BODY: [&str; 13] = ["generated", "prompt_tokens", "dropped", "stop_reason", "seed", "mac_tps", "n64_tps", "n64_est_seconds", "prime_ms", "mean_logprob", "mean_entropy", "temperature", "top_p"];
/// What it is, at the end: the model and the time.
const SUM_TAIL: [&str; 3] = ["model_id", "model", "generated_utc"];

/// The place of a field in a summary: (0 for the head, 1 for the rest, its place there).
/// A field no list names keeps its place among its like, between the body and the tail.
fn sum_rank(key: &str) -> (u8, usize) {
    let at = |list: &[&str]| list.iter().position(|k| *k == key);
    match (at(&SUM_HEAD), at(&SUM_BODY), at(&SUM_TAIL)) {
        (Some(i), _, _) => (0, i),
        (_, Some(i), _) => (1, i),
        (_, _, Some(i)) => (1, 2000 + i),
        _ => (1, 1000),
    }
}

/// A variant on one line, as the views name it: its label, and the MoE top-k it ran with
/// (`N64-QAT  top_k 4`). `None` for a value that is no variant.
fn sum_variant(v: &Value) -> Option<String> {
    let label = v.get("label")?.as_str()?;
    Some(match v.get("top_k").and_then(|k| k.as_u64()) {
        Some(k) => format!("{label}  top_k {k}"),
        None => label.to_string(),
    })
}

/// What a fold says while it is closed: the words of a small object whose values are all
/// words, when they fit beside its name (`tachibana 0.1.0`), else how much it holds. (A
/// number without its name would say nothing.)
fn sum_count(v: &Value) -> String {
    if let Value::Object(o) = v {
        let values: Option<Vec<String>> = o.values().map(|x| x.as_str().map(one_line)).collect();
        if let Some(values) = values.filter(|x| (1..=3).contains(&x.len())) {
            let said = values.join(" ");
            if said.width() <= 24 {
                return said;
            }
        }
    }
    let (n, what) = match v {
        Value::Array(a) => (a.len(), "item"),
        Value::Object(o) => (o.len(), "field"),
        _ => (0, "field"),
    };
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

/// The summary of a result as lines: the `text` or `message` first, as a paragraph wrapped
/// to `width`; then every field that fits one line, numbers to four significant digits:
/// what was asked (the prompt, the variant), a blank line, what came of it in the order of
/// `SUM_BODY`, the fields no list names, and last the model and the time; then the objects
/// and arrays, folded (those in `open` show what they hold, the same way). Among fields no
/// list names, those of a wrapped tool's `report` come before the fields around it. The
/// schema is left to the panel's title.
pub fn summary_lines(v: &Value, open: &HashSet<String>, width: usize) -> Vec<SumLine> {
    fn fold(key: &str, v: &Value, path: &str, indent: usize, open: &HashSet<String>, out: &mut Vec<SumLine>) {
        let is_open = open.contains(path);
        out.push(SumLine { indent, kind: SumKind::Fold { open: is_open }, key: key.to_string(), text: sum_count(v), path: path.to_string() });
        if !is_open {
            return;
        }
        let kids: Vec<(String, &Value)> = match v {
            Value::Array(a) => a.iter().enumerate().take(2000).map(|(i, x)| (i.to_string(), x)).collect(),
            Value::Object(o) => o.iter().map(|(k, x)| (k.clone(), x)).collect(),
            _ => Vec::new(),
        };
        for (k, x) in kids {
            let at = format!("{path}/{k}");
            match sum_text(x) {
                Some(text) => out.push(SumLine { indent: indent + 1, kind: SumKind::Scalar, key: k, text, path: at }),
                None => fold(&k, x, &at, indent + 1, open, out),
            }
        }
    }
    let mut out = Vec::new();
    let Some(outer) = v.as_object() else {
        // a result that is no object: its value, or one fold
        match sum_text(v) {
            Some(text) => out.push(SumLine { indent: 0, kind: SumKind::Scalar, key: "result".into(), text, path: String::new() }),
            None => fold("result", v, "", 0, open, &mut out),
        }
        return out;
    };
    let (report, _) = report_of(v);
    let nested = !std::ptr::eq(report, v);
    let mut fields: Vec<(&str, &Value, String)> = Vec::new();
    if nested {
        fields.extend(report.as_object().into_iter().flatten().map(|(k, x)| (k.as_str(), x, format!("/report/{k}"))));
    }
    fields.extend(outer.iter().filter(|(k, _)| !(nested && k.as_str() == "report")).map(|(k, x)| (k.as_str(), x, format!("/{k}"))));
    // the schema is in the panel's title (and in the tree): not said again here
    fields.retain(|(k, x, _)| !(*k == "schema" && x.is_string()));
    // the order a person reads a result in, whatever order its keys are stored in
    fields.sort_by_key(|(k, _, _)| sum_rank(k));
    // a field on one line: a variant by its label, else what fits a line
    let line_of = |k: &str, x: &Value| if k == "variant" { sum_variant(x).or_else(|| sum_text(x)) } else { sum_text(x) };
    // 1. the text
    let para = fields.iter().position(|(k, x, _)| matches!(*k, "text" | "message") && x.as_str().map(|s| !s.trim().is_empty()).unwrap_or(false));
    if let Some(i) = para {
        let (k, x, path) = &fields[i];
        out.push(SumLine { indent: 0, kind: SumKind::Label, key: k.to_string(), text: String::new(), path: path.clone() });
        for l in wrap_text(x.as_str().unwrap_or(""), width.saturating_sub(2).max(8)) {
            out.push(SumLine { indent: 1, kind: SumKind::Para, key: String::new(), text: l, path: path.clone() });
        }
    }
    // 2. what fits a line: what was asked, a blank line, then the rest
    let mut group = None;
    for (n, (k, x, path)) in fields.iter().enumerate() {
        if Some(n) == para {
            continue;
        }
        if let Some(text) = line_of(k, x) {
            let g = sum_rank(k).0;
            if group != Some(g) && !out.is_empty() {
                out.push(SumLine { indent: 0, kind: SumKind::Blank, key: String::new(), text: String::new(), path: String::new() });
            }
            group = Some(g);
            out.push(SumLine { indent: 0, kind: SumKind::Scalar, key: k.to_string(), text, path: path.clone() });
        }
    }
    // 3. what is nested
    let mut first = true;
    for (n, (k, x, path)) in fields.iter().enumerate() {
        if Some(n) == para || line_of(k, x).is_some() {
            continue;
        }
        if first && !out.is_empty() {
            out.push(SumLine { indent: 0, kind: SumKind::Blank, key: String::new(), text: String::new(), path: String::new() });
        }
        first = false;
        fold(k, x, path, 0, open, &mut out);
    }
    out
}

/// Word-wraps text to `w` columns, keeping its own line breaks; a word longer than a line
/// is cut across lines.
fn wrap_text(text: &str, w: usize) -> Vec<String> {
    let w = w.max(1);
    let mut out = Vec::new();
    for para in text.split('\n') {
        let mut line = String::new();
        for word in para.split(' ') {
            if !line.is_empty() && line.width() + 1 + word.width() > w {
                out.push(std::mem::take(&mut line));
            } else if !line.is_empty() {
                line.push(' ');
            }
            for c in word.chars() {
                if line.width() + unicode_width::UnicodeWidthChar::width(c).unwrap_or(0) > w {
                    out.push(std::mem::take(&mut line));
                }
                if c != '\t' && !c.is_control() {
                    line.push(c);
                }
            }
        }
        out.push(line);
    }
    while out.last().map(|l| l.is_empty()).unwrap_or(false) {
        out.pop();
    }
    out
}

// ---- drawing ---------------------------------------------------------------------------------

/// The hue of what is above zero (bars, a diverging heatmap) and of a sequential heatmap.
const ABOVE: Role = Role::Bar;
/// The hue of what is below zero. The sign is also in the number and in the side of the
/// zero line a bar is on.
const BELOW: Role = Role::Warn;

/// What the groups of a scatter are told apart by (the legend names each group).
pub const GROUP_ROLES: [Role; 8] = [Role::Bar, Role::N64, Role::Good, Role::Text, Role::Warn, Role::Fp32, Role::Moe, Role::Muted];

/// The style of a cell that shows a value by how strongly it is marked: `t` in 0..1, in the
/// hue of a role. In 24-bit the background is a blend of the page and the hue; in 256
/// colours four steps made of role colours; without colour four steps of attributes. The
/// number or the text of the cell is drawn on it either way.
fn heat_style(t: f64, hue: Role) -> Style {
    let a = t.abs().clamp(0.0, 1.0);
    let (id, depth) = theme::active();
    let step = if a < 0.2 {
        0
    } else if a < 0.45 {
        1
    } else if a < 0.7 {
        2
    } else {
        3
    };
    match depth {
        Depth::True => {
            let th = id.theme();
            match (th.rgb(Role::Surface), th.rgb(hue)) {
                (Color::Rgb(r0, g0, b0), Color::Rgb(r1, g1, b1)) => {
                    let l = |x: u8, y: u8| (x as f64 + (y as f64 - x as f64) * a).round() as u8;
                    Style::default().fg(th.rgb(if a > 0.55 { Role::Surface } else { Role::Text })).bg(Color::Rgb(l(r0, r1), l(g0, g1), l(b0, b1)))
                }
                _ => fg(hue),
            }
        }
        Depth::Indexed => match step {
            0 => fg(Role::Muted),
            1 => fg(hue),
            2 => on(hue, Role::Raised).add_modifier(Modifier::BOLD),
            _ => on(Role::Surface, hue).add_modifier(Modifier::BOLD),
        },
        Depth::None => Style::default().add_modifier(match step {
            0 => Modifier::DIM,
            1 => Modifier::empty(),
            2 => Modifier::UNDERLINED,
            _ => Modifier::REVERSED,
        }),
    }
}

/// A cell of a heatmap: `t` in 0..1, or in -1..1 when the map diverges around zero.
fn heat_cell(t: f64, diverging: bool) -> Style {
    heat_style(t, if diverging && t < 0.0 { BELOW } else { ABOVE })
}

fn bold(role: Role) -> Style {
    fg(role).add_modifier(Modifier::BOLD)
}

fn tk_spans(toks: &[Tk], base: Role, from: usize, mark: Role) -> Vec<Span<'static>> {
    toks.iter()
        .enumerate()
        .map(|(i, t)| {
            let role = match t.v {
                Some(lp) => theme::heat(lp as f32),
                None if i >= from => mark,
                None => base,
            };
            sp(one_line(&t.text), fg(role))
        })
        .collect()
}

/// Marks row `y` of the column as the cursor row: the caret in the caret column and the
/// whole row filled, `Sel` when the pane has the focus and `Raised` when it has not.
pub(super) fn cursor_row(f: &mut Frame, col: Rect, y: u16, focused: bool) {
    if y < col.y || y >= col.bottom() || col.width == 0 {
        return;
    }
    f.buffer_mut().set_string(col.x, y, glyph::CARET, if focused { bold(Role::Focus) } else { fg(Role::Text) });
    widgets::fill(f, Rect { x: col.x, y, width: col.width, height: 1 }, if focused { Role::Sel } else { Role::Raised });
}

/// Draws the result below its title: the section tabs, the section's header, widget and
/// footer. `col` is the column from its caret column to its gutter; text starts two cells
/// in. Every clickable thing is recorded where it is drawn.
pub fn draw(f: &mut Frame, app: &App, col: Rect, view: &ResultView, focused: bool) {
    let area = Rect { x: col.x + 2, y: col.y, width: col.width.saturating_sub(3), height: col.height };
    if col.width < 11 || area.height < 3 {
        return;
    }
    let mut reg = app.regions.borrow_mut();
    // the tabs: names, the current one bold; it is always on screen, earlier ones scroll off
    const GAP: usize = 4;
    let mut spans = Vec::new();
    let mut x = area.x;
    let tab_w = |i: usize| view.sections[i].name.width() + GAP;
    let mut first = 0;
    while first < view.tab && (first..=view.tab).map(tab_w).sum::<usize>() + 2 > area.width as usize {
        first += 1;
    }
    if first > 0 {
        spans.push(sp(glyph::BACK, fg(Role::Faint)));
        x += 1;
    }
    for (i, s) in view.sections.iter().enumerate().skip(first) {
        let w = s.name.width() as u16;
        if x + w > area.x + area.width {
            spans.push(sp(glyph::ELLIPSIS, fg(Role::Faint)));
            break;
        }
        reg.hit(Rect { x: x.saturating_sub(1).max(area.x), y: area.y, width: (w + 2).min(area.x + area.width - x.saturating_sub(1).max(area.x)), height: 1 }, Hit::Lab(LabHit::Section(i)));
        spans.push(sp(s.name.clone(), if i == view.tab { bold(Role::Text) } else { fg(Role::Muted) }));
        spans.push(sp(" ".repeat(GAP), fg(Role::Text)));
        x += w + GAP as u16;
    }
    f.render_widget(Paragraph::new(Line::from(spans)), Rect { height: 1, ..area });
    let s = view.section();
    // one blank row under the tabs where the pane is tall enough to spare it
    let top = if area.height >= 12 { 2 } else { 1 };
    let mut body = Rect { y: area.y + top, height: area.height - top, ..area };
    let text_like = matches!(s.widget, Widget::Text);
    if !text_like {
        let head = wrapped(&s.header, body.width as usize);
        let hh = (head.len() as u16).min(body.height / 3);
        f.render_widget(Paragraph::new(head), Rect { height: hh, ..body });
        body = Rect { y: body.y + hh, height: body.height - hh, ..body };
        let foot = wrapped(&s.footer, body.width as usize);
        let fh = (foot.len() as u16).min(body.height / 3);
        f.render_widget(Paragraph::new(foot), Rect { y: body.y + body.height - fh, height: fh, ..body });
        body.height -= fh;
    }
    if body.height == 0 {
        return;
    }
    // the selector line of a table: its rows as chips, and the sections that share them.
    // A chip is text: the current one bold, the others muted
    if let (Some(sel), Widget::Table { .. }) = (&s.select, &s.widget) {
        if body.height > 3 {
            let order = ResultView::order(s);
            let cur = s.cur.0.min(order.len().saturating_sub(1));
            let groups: Vec<(usize, &str)> = view.sections.iter().enumerate().filter(|(_, x)| x.select.is_some()).map(|(i, x)| (i, x.name.as_str())).collect();
            let tail: usize = sel.group.width() + 3 + groups.iter().map(|(_, n)| n.width() + 3).sum::<usize>() + if groups.len() > 1 { 12 } else { 0 };
            let chip = |r: usize| sel.items.get(r).map(|c| c.width() + 3).unwrap_or(3);
            let room = (body.width as usize).saturating_sub(sel.label.width() + 2 + tail);
            // the selected chip stays on the line: earlier ones scroll off
            let mut first = 0;
            while first < cur && order[first..=cur].iter().map(|&r| chip(r)).sum::<usize>() > room {
                first += 1;
            }
            let right = body.x + body.width;
            let mut spans = vec![sp(format!("{} ", sel.label), fg(Role::Muted))];
            let mut x = body.x + sel.label.width() as u16 + 1;
            if first > 0 {
                spans.push(sp(glyph::BACK, fg(Role::Faint)));
                x += 1;
            }
            let mut used = 0;
            for (i, &r) in order.iter().enumerate().skip(first) {
                let label = format!(" {} ", sel.items.get(r).map(|c| c.as_str()).unwrap_or("?"));
                let cw = label.width();
                if used + cw + 1 > room && i != cur {
                    spans.push(sp(glyph::CARET, fg(Role::Faint)));
                    x += 1;
                    break;
                }
                if x < right {
                    reg.hit(Rect { x, y: body.y, width: (cw as u16).min(right - x), height: 1 }, Hit::Lab(LabHit::Row(i)));
                }
                spans.push(sp(label, if i == cur { bold(Role::Text) } else { fg(Role::Muted) }));
                spans.push(sp(" ", fg(Role::Text)));
                x += cw as u16 + 1;
                used += cw + 1;
            }
            spans.push(sp(format!("  {} ", sel.group), fg(Role::Muted)));
            x += sel.group.width() as u16 + 3;
            for (i, name) in &groups {
                let label = format!(" {name} ");
                let cw = label.width() as u16;
                if x + cw <= right {
                    reg.hit(Rect { x, y: body.y, width: cw, height: 1 }, Hit::Lab(LabHit::Section(*i)));
                }
                // the float side and the console side keep their own roles
                let role = if name.eq_ignore_ascii_case("fp32") {
                    Role::Fp32
                } else if name.to_ascii_lowercase().starts_with("n64") {
                    Role::N64
                } else {
                    Role::Text
                };
                spans.push(sp(label, if *i == view.tab { bold(role) } else { fg(Role::Muted) }));
                spans.push(sp(" ", fg(Role::Text)));
                x += cw + 1;
            }
            if groups.len() > 1 {
                spans.push(sp(" q toggles", fg(Role::Faint)));
            }
            f.render_widget(Paragraph::new(Line::from(spans)), Rect { height: 1, ..body });
            body = Rect { y: body.y + 1, height: body.height - 1, ..body };
        }
    }
    reg.scroll(Rect { x: col.x, width: col.width, ..body }, Scroll::Lab(super::lab::RESULT));
    let (w, h) = (body.width as usize, body.height as usize);
    let line_at = |i: usize| Rect { x: col.x, y: body.y + i as u16, width: col.width, height: 1 };
    let gutter = col.right() - 1;
    // the widget's cursor row on screen, and its scrollbar (top, rows, total, visible, first):
    // both are drawn once the regions are recorded
    let mut cursor: Option<u16> = None;
    let mut bar: Option<(u16, u16, usize, usize, usize)> = None;
    match &s.widget {
        Widget::Text => {
            let lines = lines_of(&s.header);
            view.extent.set((lines.len(), 1));
            f.render_widget(Paragraph::new(lines.clone()).wrap(Wrap { trim: false }).scroll((s.cur.0.min(lines.len().saturating_sub(1)) as u16, 0)), body);
        }
        Widget::Summary => {
            let lines = summary_lines(&view.value, &view.unfolded, w);
            view.sum_w.set(w);
            view.extent.set((lines.len(), 1));
            let cur = s.cur.0.min(lines.len().saturating_sub(1));
            let first = cur.saturating_sub(h.saturating_sub(1));
            // one key column for the fields of the result itself
            let kw = lines.iter().filter(|l| l.kind == SumKind::Scalar && l.indent == 0).map(|l| l.key.width()).max().unwrap_or(0).min(24.min(w / 2)) + 2;
            let mut out = Vec::new();
            for (i, l) in lines.iter().enumerate().skip(first).take(h) {
                let pad = " ".repeat(l.indent * 2);
                let room = w.saturating_sub(l.indent * 2);
                out.push(Line::from(match &l.kind {
                    SumKind::Blank => vec![sp("", fg(Role::Text))],
                    SumKind::Label => vec![sp(fit(&l.key, w), fg(Role::Muted))],
                    SumKind::Para => vec![sp(pad, fg(Role::Text)), sp(fit(&l.text, room), fg(Role::Text))],
                    SumKind::Scalar => {
                        let k = if l.indent == 0 { kw } else { (l.key.width() + 2).min(room / 2) };
                        vec![sp(pad, fg(Role::Text)), sp(fit(&l.key, k), fg(Role::Muted)), sp(fit(&l.text, room.saturating_sub(k)), fg(Role::Text))]
                    }
                    SumKind::Fold { open } => {
                        let key = fit(&l.key, l.key.width().min(room.saturating_sub(2)));
                        let rest = room.saturating_sub(2 + key.width());
                        vec![sp(pad, fg(Role::Text)), sp(format!("{} ", if *open { glyph::DOWN } else { glyph::CARET }), fg(Role::Muted)), sp(key, fg(Role::Text)), sp(fit(&format!("   {}", l.text), rest), fg(Role::Faint))]
                    }
                }));
                if l.kind != SumKind::Blank {
                    reg.hit(line_at(i - first), Hit::Lab(LabHit::Row(i)));
                }
            }
            f.render_widget(Paragraph::new(out), body);
            // a document more than a list: its cursor shows only while the pane has the focus
            if focused && !lines.is_empty() {
                cursor = Some(body.y + (cur - first) as u16);
            }
            bar = Some((body.y, body.height, lines.len(), h, first));
        }
        Widget::Tree => {
            let lines = tree_lines(&view.value, &view.flipped);
            view.extent.set((lines.len(), 1));
            let cur = s.cur.0.min(lines.len().saturating_sub(1));
            let first = cur.saturating_sub(h.saturating_sub(1));
            let mut out = Vec::new();
            for (i, l) in lines.iter().enumerate().skip(first).take(h) {
                let mark = if l.kids { if l.open { "▾ " } else { "▸ " } } else { "  " };
                out.push(Line::from(vec![sp(" ".repeat(l.depth * 2), fg(Role::Text)), sp(mark, fg(Role::Muted)), sp(l.key.clone(), if i == cur { bold(Role::Text) } else { fg(Role::Muted) }), sp("  ", fg(Role::Text)), sp(fit(&l.text, w.saturating_sub(l.depth * 2 + l.key.width() + 5)), fg(if l.kids { Role::Faint } else { Role::Text }))]));
                reg.hit(line_at(i - first), Hit::Lab(LabHit::Row(i)));
            }
            f.render_widget(Paragraph::new(out), body);
            if !lines.is_empty() {
                cursor = Some(body.y + (cur - first) as u16);
            }
            bar = Some((body.y, body.height, lines.len(), h, first));
        }
        Widget::Table { cols, rows, detail, .. } => {
            let order = ResultView::order(s);
            view.extent.set((rows.len(), cols.len()));
            let cur = s.cur.0.min(rows.len().saturating_sub(1));
            let det = order.get(cur).and_then(|&r| detail.get(r)).cloned().unwrap_or_default();
            let dh = if det.is_empty() { 0 } else { (det.len() + 1).min(h / 3).max(2).min(h.saturating_sub(2)) };
            let th = h - dh;
            let first = cur.saturating_sub(th.saturating_sub(2));
            let shown = &order[first.min(order.len())..(first + th.saturating_sub(1)).min(order.len())];
            // a column is as wide as its name (and its sort mark) or its widest cell on screen
            let widths: Vec<usize> = cols.iter().enumerate().map(|(c, name)| shown.iter().map(|&r| cell_text(&rows[r][c]).width()).max().unwrap_or(0).max(name.width() + if s.sort.map(|x| x.0) == Some(c) { 2 } else { 0 }).clamp(4, 24)).collect();
            // two blanks between columns; columns from the cursor column on, when they do not all fit
            const SEP: usize = 2;
            let total: usize = widths.iter().map(|w| w + SEP).sum::<usize>().saturating_sub(SEP);
            let c0 = if total <= w { 0 } else { s.cur.1.min(cols.len().saturating_sub(1)) };
            let mut head = Vec::new();
            let mut x = body.x;
            for c in c0..cols.len() {
                let cw = widths[c] as u16;
                if x + cw > body.x + body.width {
                    break;
                }
                let sorted = s.sort.map(|x| x.0) == Some(c);
                let mark = match s.sort {
                    Some((sc, desc)) if sc == c => if desc { glyph::DOWN } else { glyph::UP },
                    _ => "",
                };
                let numeric = rows.iter().any(|r| r[c].is_number());
                let label = if mark.is_empty() { cols[c].clone() } else { format!("{} {mark}", cols[c]) };
                head.push(sp(if numeric { rfit(&label, widths[c]) } else { format!("{:<w$}", fit(&label, widths[c]), w = widths[c]) }, if sorted { bold(Role::Text) } else { fg(Role::Muted) }));
                head.push(sp(" ".repeat(SEP), fg(Role::Text)));
                reg.hit(Rect { x, y: body.y, width: cw, height: 1 }, Hit::Lab(LabHit::Col(c)));
                x += cw + SEP as u16;
            }
            // columns left of the first one shown, or right of the last: a mark says so (← →
            // move the column cursor, and the table follows it)
            let last_shown = c0 + head.len() / 2;
            let more = (c0 > 0, last_shown < cols.len());
            let mut out = vec![Line::from(head)];
            for (i, &r) in shown.iter().enumerate() {
                let mut spans = Vec::new();
                let mut used = 0;
                for c in c0..cols.len() {
                    if used + widths[c] > w {
                        break;
                    }
                    let t = cell_text(&rows[r][c]);
                    let cell = if rows[r][c].is_number() { rfit(&t, widths[c]) } else { format!("{:<w$}", fit(&t, widths[c]), w = widths[c]) };
                    spans.push(sp(cell, if first + i == cur { bold(Role::Text) } else { fg(Role::Text) }));
                    spans.push(sp(" ".repeat(SEP.min(w.saturating_sub(used + widths[c]))), fg(Role::Text)));
                    used += widths[c] + SEP;
                }
                out.push(Line::from(spans));
                reg.hit(line_at(i + 1), Hit::Lab(LabHit::Row(first + i)));
            }
            f.render_widget(Paragraph::new(out), Rect { height: th as u16, ..body });
            if more.0 {
                f.buffer_mut().set_string(col.x, body.y, glyph::BACK, fg(Role::Faint));
            }
            if more.1 {
                f.buffer_mut().set_string(gutter, body.y, glyph::CARET, fg(Role::Faint));
            }
            if !shown.is_empty() && cur >= first && cur - first < shown.len() {
                cursor = Some(body.y + 1 + (cur - first) as u16);
            }
            if dh > 0 {
                let mut lines = vec![Line::from(sp("─".repeat(w), fg(Role::Rule)))];
                lines.extend(lines_of(&det));
                f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), Rect { y: body.y + th as u16, height: dh as u16, ..body });
            }
            if th > 1 {
                bar = Some((body.y + 1, th as u16 - 1, rows.len(), th - 1, first));
            }
        }
        Widget::Bars { items } => {
            let order = ResultView::bar_order(s);
            view.extent.set((items.len(), 1));
            let cur = s.cur.0.min(items.len().saturating_sub(1));
            let first = cur.saturating_sub(h.saturating_sub(1));
            let lw = items.iter().map(|b| b.label.width()).max().unwrap_or(0).clamp(4, (w / 3).max(4));
            let bw = w.saturating_sub(lw + 12).max(1);
            let (mut lo, mut hi) = (0.0f64, 0.0f64);
            for b in items {
                lo = lo.min(b.v).min(b.lo.unwrap_or(0.0));
                hi = hi.max(b.v).max(b.hi.unwrap_or(0.0));
            }
            let span = (hi - lo).max(1e-12);
            let pos = |v: f64| (((v - lo) / span) * (bw - 1) as f64).round().clamp(0.0, (bw - 1) as f64) as usize;
            let zero = pos(0.0);
            let mut out = Vec::new();
            for (i, &bi) in order.iter().enumerate().skip(first).take(h) {
                let b = &items[bi];
                let hue = if b.v < 0.0 { BELOW } else { ABOVE };
                let p = pos(b.v);
                let (a, z) = (p.min(zero), p.max(zero));
                let whisk = match (b.lo, b.hi) {
                    (Some(l), Some(u)) => Some((pos(l), pos(u))),
                    _ => None,
                };
                let mut spans = vec![sp(format!("{:<lw$} ", fit(&b.label, lw)), if i == cur { bold(Role::Text) } else { fg(Role::Text) }), sp(rfit(&fnum(b.v), 10), fg(Role::Muted)), sp(" ", fg(Role::Text))];
                for x in 0..bw {
                    let filled = x >= a && x <= z && b.v != 0.0;
                    // the interval is drawn over the bar: on the filled part in the page's
                    // colour on the bar's, beside it in plain text
                    let over = |filled: bool| if filled { on(Role::Surface, hue) } else { fg(Role::Text) };
                    let (ch, style) = match whisk {
                        Some((l, u)) if x == l && l != u => ("├", over(filled)),
                        Some((l, u)) if x == u && l != u => ("┤", over(filled)),
                        Some((l, u)) if x > l && x < u => ("─", over(filled)),
                        _ if filled => (glyph::FULL, fg(hue)),
                        _ if x == zero => (glyph::VRULE, fg(Role::Rule)),
                        _ => (" ", fg(Role::Text)),
                    };
                    spans.push(sp(ch, style));
                }
                out.push(Line::from(spans));
                reg.hit(line_at(i - first), Hit::Lab(LabHit::Row(i)));
            }
            f.render_widget(Paragraph::new(out), body);
            if !items.is_empty() {
                cursor = Some(body.y + (cur - first) as u16);
            }
            bar = Some((body.y, body.height, items.len(), h, first));
        }
        Widget::Heat { rows, cols, vals, text, diverging, detail, row_bars, .. } => {
            view.extent.set((rows.len(), cols.len()));
            let (cr, cc) = (s.cur.0.min(rows.len().saturating_sub(1)), s.cur.1.min(cols.len().saturating_sub(1)));
            let det: Vec<String> = detail.get(cr).and_then(|r| r.get(cc)).cloned().unwrap_or_default();
            let bars = if *row_bars { 6usize } else { 0 };
            let dh = (det.len() + bars + 1).min(h / 2);
            let gh = h - dh;
            let lw = rows.iter().map(|r| r.width()).max().unwrap_or(0).clamp(3, 14);
            // a cell that shows its number is never narrower than the number (`-0.25`); where
            // the columns do not all fit, the map follows the cursor
            let cw = if text.is_empty() { 6 } else { 8 }.min(((w.saturating_sub(lw + 1)) / cols.len().max(1)).max(if text.is_empty() { 6 } else { 4 }));
            let vis_c = (w.saturating_sub(lw + 1) / cw).max(1);
            let vis_r = gh.saturating_sub(1).max(1);
            let (c0, r0) = (cc.saturating_sub(vis_c - 1), cr.saturating_sub(vis_r - 1));
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for v in vals.iter().flatten().flatten() {
                lo = lo.min(*v);
                hi = hi.max(*v);
            }
            let norm = |v: f64| {
                if *diverging {
                    v / lo.abs().max(hi.abs()).max(1e-12)
                } else {
                    (v - lo) / (hi - lo).max(1e-12)
                }
            };
            let mut out = Vec::new();
            let mut head = vec![sp(" ".repeat(lw + 1), fg(Role::Text))];
            for c in c0..(c0 + vis_c).min(cols.len()) {
                head.push(sp(format!("{:<cw$}", fit(&cols[c], cw - 1)), if c == cc { bold(Role::Text) } else { fg(Role::Muted) }));
            }
            out.push(Line::from(head));
            for r in r0..(r0 + vis_r).min(rows.len()) {
                let mut spans = vec![sp(format!("{:<lw$} ", fit(&rows[r], lw)), if r == cr { bold(Role::Text) } else { fg(Role::Muted) })];
                for c in c0..(c0 + vis_c).min(cols.len()) {
                    let v = vals.get(r).and_then(|x| x.get(c)).copied().flatten();
                    let shown = match (text.get(r).and_then(|x| x.get(c)), v) {
                        (Some(t), _) => t.clone(),
                        (None, Some(v)) => format!("{v:.2}"),
                        (None, None) => String::new(),
                    };
                    let mut style = match v {
                        Some(v) => heat_cell(norm(v), *diverging),
                        None => fg(Role::Faint),
                    };
                    // the cursor cell: the selection's fill (reversed without colour), bold
                    if r == cr && c == cc {
                        style = on(Role::Text, if focused { Role::Sel } else { Role::Raised }).add_modifier(Modifier::BOLD | if focused { Modifier::empty() } else { Modifier::UNDERLINED });
                    }
                    spans.push(sp(format!("{:<cw$}", fit(&shown, cw - 1)), style));
                    reg.hit(Rect { x: body.x + (lw + 1 + (c - c0) * cw) as u16, y: body.y + 1 + (r - r0) as u16, width: cw as u16, height: 1 }.intersection(body), Hit::Lab(LabHit::Cell(r, c)));
                }
                out.push(Line::from(spans));
            }
            f.render_widget(Paragraph::new(out), Rect { height: gh as u16, ..body });
            if dh > 0 {
                let v = vals.get(cr).and_then(|x| x.get(cc)).copied().flatten();
                let mut lines = vec![Line::from(vec![sp(format!("{} × {}  ", rows.get(cr).cloned().unwrap_or_default(), cols.get(cc).cloned().unwrap_or_default()), bold(Role::Text)), sp(v.map(fnum).unwrap_or_default(), bold(Role::Text))])];
                lines.extend(det.iter().map(|d| Line::from(sp(d.clone(), fg(Role::Text)))));
                if *row_bars {
                    // the selected query's keys, largest first
                    let mut keys: Vec<(usize, f64)> = vals.get(cr).map(|r| r.iter().enumerate().filter_map(|(i, v)| v.map(|v| (i, v))).collect()).unwrap_or_default();
                    keys.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    for (i, v) in keys.into_iter().take(bars) {
                        let mut spans = vec![sp(format!("{:<14} ", fit(cols.get(i).map(|s| s.as_str()).unwrap_or(""), 14)), fg(Role::Muted))];
                        spans.extend(widgets::bar(v, w.saturating_sub(24).clamp(4, 40)));
                        spans.push(sp(format!(" {v:.3}"), fg(Role::Text)));
                        lines.push(Line::from(spans));
                    }
                }
                f.render_widget(Paragraph::new(lines), Rect { y: body.y + gh as u16, height: dh as u16, ..body });
            }
        }
        Widget::Scatter { pts } => {
            view.extent.set((pts.len(), 1));
            let side = if w >= 64 { 30u16 } else { 0 };
            let info_h = if side == 0 { 4u16.min(body.height / 2) } else { 0 };
            let plot = Rect { width: body.width - side, height: body.height - info_h, ..body };
            let cur = s.cur.0.min(pts.len().saturating_sub(1));
            let mut groups: Vec<&str> = Vec::new();
            for p in pts {
                let g = p.groups[s.mode.min(2)].as_str();
                if !groups.contains(&g) {
                    groups.push(g);
                }
            }
            if let Some((x0, x1, y0, y1)) = bounds(pts) {
                let layers: Vec<(Color, Vec<(f64, f64)>)> = groups.iter().enumerate().map(|(gi, g)| (theme::color(GROUP_ROLES[gi % GROUP_ROLES.len()]), pts.iter().filter(|p| p.groups[s.mode.min(2)] == *g).map(|p| (p.x, p.y)).collect())).collect();
                let mark = pts.get(cur).map(|p| (p.x, p.y));
                let mark_style = bold(Role::Text);
                let canvas = Canvas::default().background_color(theme::color(Role::Surface)).marker(Marker::Braille).x_bounds([x0, x1]).y_bounds([y0, y1]).paint(move |ctx| {
                    for (color, coords) in &layers {
                        ctx.draw(&Points { coords, color: *color });
                    }
                    if let Some((x, y)) = mark {
                        ctx.print(x, y, Line::from(sp(glyph::BEST, mark_style)));
                    }
                });
                f.render_widget(canvas, plot);
                reg.hit(plot, Hit::Lab(LabHit::Plot { x: plot.x, y: plot.y, w: plot.width, h: plot.height }));
            }
            let mut lines = Vec::new();
            if let Some(p) = pts.get(cur) {
                lines.push(Line::from(vec![sp(format!("{} ", glyph::BEST), bold(Role::Text)), sp(p.label.clone(), bold(Role::Text))]));
                lines.push(line_of(&plain(format!("{} · {}  ({:.3}, {:.3})", p.groups[0], p.groups[1], p.x, p.y))));
                lines.push(line_of(&plain(p.groups[2].clone())));
                let mut near: Vec<(f64, &Pt)> = pts.iter().enumerate().filter(|(i, _)| *i != cur).map(|(_, q)| ((q.x - p.x).powi(2) + (q.y - p.y).powi(2), q)).collect();
                near.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                lines.push(line_of(&plain("nearest:")));
                for (_, q) in near.into_iter().take(6) {
                    lines.push(Line::from(sp(format!("  {}", q.label), fg(Role::Text))));
                }
            }
            lines.push(line_of(&plain(format!("colour: {} (o changes)", COLOUR_BY[s.mode.min(2)]))));
            for (gi, g) in groups.iter().enumerate().take(8) {
                lines.push(Line::from(vec![sp(format!("{} ", glyph::ON), fg(GROUP_ROLES[gi % GROUP_ROLES.len()])), sp(g.to_string(), fg(Role::Muted))]));
            }
            let info = if side > 0 { Rect { x: body.x + plot.width, width: side, ..body } } else { Rect { y: body.y + plot.height, height: info_h, ..body } };
            f.render_widget(Paragraph::new(lines), info);
        }
        Widget::Strip { rows } => {
            let mut lines = Vec::new();
            for (label, toks) in rows {
                lines.push(Line::from(sp(label.clone(), bold(Role::Text))));
                lines.push(Line::from(tk_spans(toks, Role::Text, usize::MAX, Role::Text)));
            }
            view.extent.set((lines.len() + 40, 1));
            f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }).scroll((s.cur.0 as u16, 0)), body);
        }
        Widget::Side { left, right, common } => {
            view.extent.set((200, 1));
            let half = body.width / 2;
            for (i, side) in [left, right].into_iter().enumerate() {
                let r = Rect { x: body.x + i as u16 * half, width: half.saturating_sub(1), ..body };
                // what the two share is muted; from the first token that differs, plain text
                let mut spans = tk_spans(&side.1, Role::Muted, *common, Role::Text);
                spans.insert((*common).min(spans.len()), sp("┆", bold(Role::Focus)));
                let lines = vec![Line::from(sp(side.0.clone(), bold(Role::Text))), Line::from(spans)];
                f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }).scroll((s.cur.0 as u16, 0)), r);
            }
        }
    }
    drop(reg);
    if let Some(y) = cursor {
        cursor_row(f, col, y, focused);
    }
    if let Some((top, len, total, visible, first)) = bar {
        widgets::scrollbar(f, app, gutter, top, len, total, visible, first, Scroll::Lab(super::lab::RESULT));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The summary's numbers: an integer whole, a short float as it is, a longer one at
    /// four significant digits without the zeros rounding left at its end. The vectors are
    /// the ones of the design's frame (whose `7.730` reads `7.73` here) and a 32-bit `0.7`.
    #[test]
    fn summary_numbers_have_four_significant_digits() {
        let n = |v: Value| match v {
            Value::Number(n) => sig4(&n),
            other => panic!("{other} is no number"),
        };
        for (given, shown) in [
            (json!(32), "32"),
            (json!(838969247u64), "838969247"),
            (json!(-7), "-7"),
            (json!(0.7), "0.7"),
            (json!(42.1), "42.1"),
            (json!(0.9), "0.9"),
            (json!(0.97391234), "0.9739"),
            (json!(7.7299), "7.73"),
            (json!(0.699999988079071), "0.7"),
            (json!(0.8999999761581421), "0.9"),
            (json!(0.99996), "1.0"),
            (json!(100.04999), "100.0"),
            (json!(12.3041), "12.3"),
            (json!(-2.13149), "-2.131"),
            (json!(3.54871), "3.549"),
            (json!(978.8123), "978.8"),
            (json!(22031.7), "22030"),
            (json!(1234567.5), "1235000"),
            (json!(0.000123456), "0.0001235"),
            (json!(0.0000123456), "1.235e-5"),
            (json!(1.23456e12), "1.235e12"),
            (json!(0.0), "0.0"),
            (json!(30.0), "30.0"),
        ] {
            assert_eq!(n(given.clone()), shown, "{given}");
        }
    }

    /// The order of a summary: the text, what fits a line, what is nested; a wrapped tool's
    /// report before what is around it; a fold shows its own fields the same way.
    #[test]
    fn summary_lines_put_the_text_first_and_fold_what_is_nested() {
        let v = json!({"report": {"schema": "lain-eval/x/v1", "message": "one two three four five six seven", "n": 3, "rows": [{"a": 1.23456}], "none": []}, "tool": {"name": "tachibana", "version": "0.1.0"}, "generated_utc": "2026-01-01T00:00:00Z", "seeds": [1, 2, 3]});
        let kinds = |open: &HashSet<String>, w: usize| -> Vec<(String, SumKind, String)> { summary_lines(&v, open, w).into_iter().map(|l| (l.key, l.kind, l.text)).collect() };
        let s = |x: &str| x.to_string();
        let closed = HashSet::new();
        assert_eq!(
            kinds(&closed, 22),
            [
                (s("message"), SumKind::Label, s("")),
                (s(""), SumKind::Para, s("one two three four")),
                (s(""), SumKind::Para, s("five six seven")),
                (s(""), SumKind::Blank, s("")),
                (s("n"), SumKind::Scalar, s("3")),
                (s("none"), SumKind::Scalar, s("none")),
                (s("seeds"), SumKind::Scalar, s("1, 2, 3")),
                (s("generated_utc"), SumKind::Scalar, s("2026-01-01T00:00:00Z")),
                (s(""), SumKind::Blank, s("")),
                (s("rows"), SumKind::Fold { open: false }, s("1 item")),
                (s("tool"), SumKind::Fold { open: false }, s("tachibana 0.1.0")),
            ]
        );
        // the design's arrangement of a generation: what was asked, then the counts, the
        // speeds and the sampling values, the model and the time last; the schema is the
        // title's; a 32-bit number reads as it was set
        let g = json!({"dropped": 0, "generated": 32, "generated_utc": "2026-12-08T02:36:28Z", "mac_tps": 978.8123, "model_id": "m", "n64_tps": 42.1, "prompt": "p", "prompt_tokens": 9, "provenance": {"models": [], "tokenizer": {}}, "schema": "lain-eval/generate/v1", "seed": 7, "stop_reason": "max tokens", "temperature": 0.699999988079071, "text": "t", "tool": {"name": "tachibana", "version": "0.1.0"}, "top_p": 0.8999999761581421, "variant": {"label": "N64-QAT", "quant": "n64", "top_k": 4}, "zeta": 1});
        let got: Vec<(String, String)> = summary_lines(&g, &closed, 40).into_iter().filter(|l| l.kind != SumKind::Para).map(|l| (l.key, l.text)).collect();
        let want = [("text", ""), ("", ""), ("prompt", "p"), ("variant", "N64-QAT  top_k 4"), ("", ""), ("generated", "32"), ("prompt_tokens", "9"), ("dropped", "0"), ("stop_reason", "max tokens"), ("seed", "7"), ("mac_tps", "978.8"), ("n64_tps", "42.1"), ("temperature", "0.7"), ("top_p", "0.9"), ("zeta", "1"), ("model_id", "m"), ("generated_utc", "2026-12-08T02:36:28Z"), ("", ""), ("provenance", "2 fields"), ("tool", "tachibana 0.1.0")];
        assert_eq!(got, want.iter().map(|(k, t)| (s(k), s(t))).collect::<Vec<_>>());
        // unfolded: what a fold holds, numbers rounded the same way, nested folds closed
        let open: HashSet<String> = ["/report/rows".to_string(), "/report/rows/0".to_string()].into_iter().collect();
        let lines = summary_lines(&v, &open, 60);
        let at = lines.iter().position(|l| l.key == "rows").unwrap();
        assert_eq!(lines[at..at + 3].iter().map(|l| (l.indent, l.key.as_str(), l.text.as_str())).collect::<Vec<_>>(), [(0, "rows", "1 item"), (1, "0", "1 field"), (2, "a", "1.235")]);
        // what is no object is one line, or one fold
        assert_eq!(summary_lines(&json!(3), &closed, 40).len(), 1);
        assert_eq!(summary_lines(&json!([{"a": 1}]), &closed, 40)[0].kind, SumKind::Fold { open: false });
        // a ramp cell is drawn in every depth from roles: no colour of its own without colour
        // or in 256 colours
        let was = theme::active();
        for (depth, plain) in [(Depth::None, true), (Depth::Indexed, false), (Depth::True, false)] {
            theme::activate(was.0, depth);
            for t in [-1.0, -0.5, -0.1, 0.0, 0.3, 0.6, 1.0] {
                for st in [heat_cell(t, true), heat_cell(t.abs(), false)] {
                    match depth {
                        Depth::None => assert!(st.fg.is_none() && st.bg.is_none() && plain, "{t}: {st:?}"),
                        Depth::Indexed => assert!(!matches!(st.fg, Some(Color::Rgb(..))) && !matches!(st.bg, Some(Color::Rgb(..))), "{t}: {st:?}"),
                        Depth::True => assert!(matches!(st.bg, Some(Color::Rgb(..))), "{t}: {st:?}"),
                    }
                }
            }
            // four steps without colour, told apart by attribute
            if depth == Depth::None {
                let steps: Vec<Modifier> = [0.0, 0.3, 0.6, 1.0].iter().map(|t| heat_cell(*t, false).add_modifier).collect();
                assert!((0..4).all(|i| (0..i).all(|j| steps[i] != steps[j])), "{steps:?}");
            }
        }
        theme::activate(was.0, was.1);
    }
}
