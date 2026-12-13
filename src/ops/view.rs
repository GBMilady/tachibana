//! Result view-models: a result object shaped into a summary and sections that a front end
//! only has to draw. The selection (which adapter for which `schema` string) and the
//! shaping live here once; the terminal and the page each keep one draw function per
//! section kind.
//!
//! Every result has a summary: the text first, then the scalar fields with numbers rounded
//! for display, then what is nested, folded. Which sections come beside it is decided by
//! the report's `schema` string through `ADAPTERS`; a schema nobody claims gets a table for
//! every array of objects in it. Adapters only read the report: no tool logic. Colours are
//! theme roles by name; a front end styles a word when it draws it.
//!
//! What the op `result_view` returns (`view`):
//!
//! ```text
//! {schema, op?, title,
//!  summary: {text?, text_key?, fields: [{key, value, display, group, path}], folded: [{key, kind: "object" | "array", count, display, path}]},
//!  sections: [Section], actions: [Action], result}
//!
//! Section = {kind, title, header: [Line], footer: [Line], child?} and by kind:
//!   heatmap    rows: [label], cols: [label], cells: [[{v, text, num?, detail?: [string]}]],
//!              scale: {min, max, diverging}, labelled, drill?: true, row_bars?: true
//!   bars       items: [{label, value, display, tone, lo?, hi?}], min, max
//!   table      columns: [{key, label, num}], rows: [[value]], text: [[string]], sort?: {column, descending},
//!              detail?: [[Line]], select?: {label, items: [string], group}
//!   scatter    points: [{x, y, groups: [string], label}], by: [string], groups: [[string]], mode,
//!              bounds: {x0, x1, y0, y1}, roles: [role]
//!   text_pair  a: {label, text, tokens: [{piece, logprob?}]}, b: {..}, common, first_difference?
//!   tokens     rows: [{label, tokens: [{piece, logprob?}]}], tokens: (those of the first row)
//!   lines      lines: [string]
//! Line   = [{text, role, bold?, level?}]      level: 0..1, shown by strength in place of the role
//! Action = {id: "add_site", label, op, arguments, section, ask: "spec.site", sites: [string]}
//!        | {id: "requery", label, op, arguments, section, rows: [arguments | null]}
//!        | {id: "add_term", label, op, arguments, section, terms: [term | null]}
//! ```
//!
//! - A heatmap cell's `text` is what the cell shows; `num` its value in full, for the line
//!   about the cell under the cursor. `labelled` says which a map's cells show: words of
//!   their own (true) or their numbers to two places (false). A map with `drill` opens a cell as a section of its
//!   own: `result_view` again with `drill: {section, row, col}` returns the same view with
//!   that section (`child`) after its parent. `row_bars`: the selected row's largest values
//!   are also listed as bars.
//! - A table's `rows` hold the values, `text` what each cell shows, `detail` the lines
//!   about a row. `select` is a selector line over it: one chip per row, shared by the
//!   sections that hold the same rows another way (`group`): moving between them keeps the
//!   chip.
//! - A scatter's points can be coloured by each of `by`; `groups[i]` lists the groups of
//!   `by[i]` in the order they get the roles of `roles`; `mode` is the one to start with.
//! - `text_pair`: the two texts are the same for `common` tokens.
//! - Actions are the calls a front end offers from the result. `add_site`: run `op` with
//!   `arguments` after asking for `ask` (filled with the next site), then `result_view` of
//!   the first result with the new one under `overlay`. `requery`: `rows[i]` are the
//!   arguments for row `i` of the table `section`. `add_term`: `terms[i]` is row `i` as a
//!   term of weight 1 for the `spec.terms` of `op`'s form (`arguments` is what a form
//!   without terms starts from).

use crate::themes::Role;
use crate::tok::Tokenizer;
use serde_json::{json, Value};
use std::collections::HashSet;
use unicode_width::UnicodeWidthStr;

/// The kinds of section a front end must be able to draw.
pub const SECTION_KINDS: [&str; 7] = ["heatmap", "bars", "table", "scatter", "text_pair", "tokens", "lines"];

/// A newline inside one line of text.
const NEWLINE: &str = "¶";
/// The mark of a refusal or a failure.
const REMOVE: &str = "×";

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
/// line is styled by the front end that draws it.
#[derive(Debug, Clone, PartialEq)]
pub struct Seg {
    pub text: String,
    pub role: Role,
    pub bold: bool,
    /// A value in 0..1 shown by how strongly the run is marked, in place of the role.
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


/// One line of such text as data: `[{text, role, bold?, level?}]`.
pub fn line_json(words: &Words) -> Value {
    Value::Array(
        words
            .iter()
            .map(|w| {
                let mut v = json!({"text": w.text, "role": w.role.name()});
                if w.bold {
                    v["bold"] = json!(true);
                }
                if let Some(l) = w.level {
                    v["level"] = json!(l);
                }
                v
            })
            .collect(),
    )
}

fn lines_json(lines: &[Words]) -> Value {
    Value::Array(lines.iter().map(line_json).collect())
}

fn tokens_json(toks: &[Tk]) -> Value {
    Value::Array(
        toks.iter()
            .map(|t| match t.v {
                Some(lp) => json!({"piece": t.text, "logprob": lp}),
                None => json!({"piece": t.text}),
            })
            .collect(),
    )
}

pub enum Widget {
    /// `vals[row][col]`; `text` is what a cell shows (empty: the number).
    Heat { rows: Vec<String>, cols: Vec<String>, vals: Vec<Vec<Option<f64>>>, text: Vec<Vec<String>>, diverging: bool, detail: Vec<Vec<Vec<String>>>, drill: bool, row_bars: bool },
    Bars { items: Vec<Bar> },
    Table { cols: Vec<String>, rows: Vec<Vec<Value>>, detail: Vec<Vec<Words>>, requery: Option<&'static str> },
    Scatter { pts: Vec<Pt> },
    Strip { rows: Vec<(String, Vec<Tk>)> },
    Side { left: (String, Vec<Tk>), right: (String, Vec<Tk>), common: usize },
    /// Lines of text: the section's header is all it has.
    Text,
}

impl Widget {
    /// The kind of section it is drawn as (one of `SECTION_KINDS`).
    pub fn kind(&self) -> &'static str {
        match self {
            Widget::Heat { .. } => "heatmap",
            Widget::Bars { .. } => "bars",
            Widget::Table { .. } => "table",
            Widget::Scatter { .. } => "scatter",
            Widget::Strip { .. } => "tokens",
            Widget::Side { .. } => "text_pair",
            Widget::Text => "lines",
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


/// The roles the groups of a scatter are told apart by, in order (the legend names each
/// group); a ninth group starts again at the first.
pub const GROUP_ROLES: [Role; 8] = [Role::Bar, Role::N64, Role::Good, Role::Text, Role::Warn, Role::Fp32, Role::Moe, Role::Muted];
/// The role of what is above zero (bars, a diverging heatmap) and of a sequential heatmap.
pub const ABOVE: Role = Role::Bar;
/// The role of what is below zero. The sign is also in the number.
pub const BELOW: Role = Role::Warn;

pub struct Section {
    pub name: String,
    pub widget: Widget,
    pub header: Vec<Words>,
    pub footer: Vec<Words>,
    /// Table: the sort it starts with, (column, descending).
    pub sort: Option<(usize, bool)>,
    /// Scatter: what the points are coloured by at first (an index of `COLOUR_BY`).
    pub mode: usize,
    /// A drilled-down section: it follows the one it was opened from.
    pub child: bool,
    /// Table: the selector line above it.
    pub select: Option<Select>,
}

impl Section {
    pub fn new(name: impl Into<String>, widget: Widget) -> Section {
        Section { name: name.into(), widget, header: Vec::new(), footer: Vec::new(), sort: None, mode: 0, child: false, select: None }
    }
    fn head(mut self, lines: Vec<Words>) -> Section {
        self.header = lines;
        self
    }
    fn foot(mut self, lines: Vec<Words>) -> Section {
        self.footer = lines;
        self
    }

    /// The section as data (the `Section` shape of the module doc).
    pub fn to_json(&self) -> Value {
        let mut v = json!({"kind": self.widget.kind(), "title": self.name, "header": lines_json(&self.header), "footer": lines_json(&self.footer)});
        if self.child {
            v["child"] = json!(true);
        }
        match &self.widget {
            Widget::Heat { rows, cols, vals, text, diverging, detail, drill, row_bars } => {
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                for x in vals.iter().flatten().flatten() {
                    lo = lo.min(*x);
                    hi = hi.max(*x);
                }
                let cells: Vec<Value> = (0..rows.len())
                    .map(|r| {
                        Value::Array(
                            (0..cols.len())
                                .map(|c| {
                                    let x = vals.get(r).and_then(|row| row.get(c)).copied().flatten();
                                    // what the cell shows: its own text, else the number
                                    let shown = match (text.get(r).and_then(|row| row.get(c)), x) {
                                        (Some(t), _) => t.clone(),
                                        (None, Some(x)) => format!("{x:.2}"),
                                        (None, None) => String::new(),
                                    };
                                    let mut cell = json!({"v": x, "text": shown});
                                    if let Some(x) = x {
                                        cell["num"] = json!(fnum(x));
                                    }
                                    if let Some(d) = detail.get(r).and_then(|row| row.get(c)).filter(|d| !d.is_empty()) {
                                        cell["detail"] = json!(d);
                                    }
                                    cell
                                })
                                .collect(),
                        )
                    })
                    .collect();
                v["rows"] = json!(rows);
                v["cols"] = json!(cols);
                v["cells"] = Value::Array(cells);
                v["scale"] = if lo.is_finite() { json!({"min": lo, "max": hi, "diverging": diverging}) } else { json!({"min": null, "max": null, "diverging": diverging}) };
                // whether the cells show words of their own (a token, a label) or their
                // numbers to two places: a front end sizes its columns by it
                v["labelled"] = json!(text.iter().any(|row| !row.is_empty()));
                if *drill {
                    v["drill"] = json!(true);
                }
                if *row_bars {
                    v["row_bars"] = json!(true);
                }
            }
            Widget::Bars { items } => {
                let (mut lo, mut hi) = (0.0f64, 0.0f64);
                for b in items {
                    lo = lo.min(b.v).min(b.lo.unwrap_or(0.0));
                    hi = hi.max(b.v).max(b.hi.unwrap_or(0.0));
                }
                v["items"] = Value::Array(
                    items
                        .iter()
                        .map(|b| {
                            let mut it = json!({"label": b.label, "value": b.v, "display": fnum(b.v), "tone": if b.v < 0.0 { BELOW } else { ABOVE }.name()});
                            if let (Some(l), Some(u)) = (b.lo, b.hi) {
                                it["lo"] = json!(l);
                                it["hi"] = json!(u);
                            }
                            it
                        })
                        .collect(),
                );
                v["min"] = json!(lo);
                v["max"] = json!(hi);
            }
            Widget::Table { cols, rows, detail, .. } => {
                v["columns"] = Value::Array(cols.iter().enumerate().map(|(c, name)| json!({"key": name, "label": name, "num": rows.iter().any(|r| r[c].is_number())})).collect());
                v["rows"] = json!(rows);
                v["text"] = Value::Array(rows.iter().map(|r| Value::Array(r.iter().map(|x| json!(cell_text(x))).collect())).collect());
                if let Some((column, descending)) = self.sort {
                    v["sort"] = json!({"column": column, "descending": descending});
                }
                if detail.iter().any(|d| !d.is_empty()) {
                    v["detail"] = Value::Array(detail.iter().map(|d| lines_json(d)).collect());
                }
                if let Some(s) = &self.select {
                    v["select"] = json!({"label": s.label, "items": s.items, "group": s.group});
                }
            }
            Widget::Scatter { pts } => {
                let groups: Vec<Vec<&str>> = (0..COLOUR_BY.len())
                    .map(|by| {
                        let mut seen: Vec<&str> = Vec::new();
                        for p in pts {
                            if !seen.contains(&p.groups[by].as_str()) {
                                seen.push(p.groups[by].as_str());
                            }
                        }
                        seen
                    })
                    .collect();
                v["points"] = Value::Array(pts.iter().map(|p| json!({"x": p.x, "y": p.y, "groups": p.groups, "label": p.label})).collect());
                v["by"] = json!(COLOUR_BY);
                v["groups"] = json!(groups);
                v["mode"] = json!(self.mode.min(COLOUR_BY.len() - 1));
                v["roles"] = json!(GROUP_ROLES.iter().map(|r| r.name()).collect::<Vec<_>>());
                v["bounds"] = match bounds(pts) {
                    Some((x0, x1, y0, y1)) => json!({"x0": x0, "x1": x1, "y0": y0, "y1": y1}),
                    None => Value::Null,
                };
            }
            Widget::Strip { rows } => {
                v["rows"] = Value::Array(rows.iter().map(|(label, toks)| json!({"label": label, "tokens": tokens_json(toks)})).collect());
                v["tokens"] = rows.first().map(|(_, toks)| tokens_json(toks)).unwrap_or_else(|| json!([]));
            }
            Widget::Side { left, right, common } => {
                let side = |(label, toks): &(String, Vec<Tk>)| json!({"label": label, "text": toks.iter().map(|t| t.text.as_str()).collect::<String>(), "tokens": tokens_json(toks)});
                v["a"] = side(left);
                v["b"] = side(right);
                v["common"] = json!(common);
                if *common < left.1.len().max(right.1.len()) {
                    v["first_difference"] = json!(common);
                }
            }
            Widget::Text => {
                v["lines"] = Value::Array(self.header.iter().map(|w| json!(w.iter().map(|s| s.text.as_str()).collect::<String>())).collect());
            }
        }
        v
    }
}

/// What an adapter may look things up with: token pieces and the arguments of the run.
pub struct Cx<'a> {
    pub piece: &'a dyn Fn(u32) -> String,
    pub ids: &'a dyn Fn(&str) -> Vec<u32>,
    pub args: Option<&'a Value>,
}


/// The op whose report the scatter draws: more sites of the same store are added to the
/// plot by running it again (the action `add_site`).
pub const PCA_OP: &str = "latent_project";
/// The op a neighbour row is added to as a term (the action `add_term`).
pub const DIRECTION_OP: &str = "latent_direction";
const PCA_SCHEMA: &str = "lain-eval/latent-pca/v1";


type Adapter = fn(&Value, &Cx) -> Option<Vec<Section>>;

/// The report schemas with a renderer of their own: (schema, the kinds of section it gets, adapter).
/// Everything else, and any adapter that returns `None`, falls back to tables and the tree.
pub const ADAPTERS: &[(&str, &str, Adapter)] = &[
    ("lain-eval/trace-lens/v1", "heatmap", lens),
    ("lain-eval/trace-dla/v1", "bars", dla),
    ("lain-eval/trace-attn/v1", "heatmap", attn),
    ("lain-eval/trace-patch/v1", "heatmap table", patch),
    ("lain-eval/trace-flow/v1", "bars table", flow),
    ("lain-eval/precision-matrix/v1", "bars table", pmatrix),
    ("lain-eval/precision-whatif/v1", "table", whatif),
    ("lain-eval/precision-kv/v1", "table", kv),
    ("lain-eval/precision/v1", "bars table", precision),
    ("lain-eval/steer-find/v1", "table bars", find),
    ("lain-eval/steer-edit/v1", "bars text_pair", edit),
    ("lain-eval/steer-apply/v1", "text_pair", apply),
    ("lain-eval/steer-sweep/v1", "table", sweep),
    ("lain-eval/latent-pca/v1", "scatter bars", pca),
    ("lain-eval/latent-stats/v1", "bars table", lstats),
    ("lain-eval/latent-neighbors/v1", "table", neighbors),
    ("lain-eval/latent-direction/v1", "table bars", direction),
    ("lain-eval/compare/v1", "text_pair tokens", compare),
    ("lain-eval/generate/v1", "tokens", token_strips),
    ("lain-eval/score/v1", "tokens", token_strips),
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
    s.replace('\n', NEWLINE)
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

fn flow(r: &Value, _cx: &Cx) -> Option<Vec<Section>> {
    let depths = r.get("depths")?.as_array()?;
    let step = r.get("steps")?.as_array()?.last()?;
    let norms = step.get("depth_norms")?.as_array()?;
    let ents = step.get("depth_entropy").and_then(|v| v.as_array());
    let deltas = step.get("depth_deltas").and_then(|v| v.as_array());
    let lens = step.get("depth_lens").and_then(|v| v.as_array());
    let layers = step.get("layers").and_then(|v| v.as_array());
    let mut bars = Vec::new();
    let mut rows = Vec::new();
    for (i, d) in depths.iter().enumerate() {
        let name = d.as_str().unwrap_or("").to_string();
        let norm = norms.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let delta = deltas.and_then(|a| a.get(i)).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let ent = ents.and_then(|a| a.get(i)).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let top1 = lens
            .and_then(|a| a.get(i))
            .and_then(|t| t.as_array())
            .and_then(|a| a.first())
            .map(|t| format!("{} ({:.2})", show_piece(&text(t, "piece")), num(t, "prob").unwrap_or(0.0)))
            .unwrap_or_default();
        let neurons = name
            .strip_prefix("resid_post.")
            .and_then(|s| s.parse::<u64>().ok())
            .and_then(|li| {
                layers.and_then(|ls| {
                    ls.iter().find(|l| l.get("layer").and_then(|v| v.as_u64()) == Some(li))
                })
            })
            .and_then(|l| l.get("top_neurons"))
            .and_then(|n| n.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        bars.push(Bar { label: name.clone(), v: norm, lo: None, hi: None });
        rows.push(vec![
            json!(name),
            json!(norm),
            json!(delta),
            json!(ent),
            json!(top1),
            json!(neurons),
        ]);
    }
    let head = vec![kv_line(&[
        ("model", text(r, "model_id")),
        ("quant", text(r, "quant_label")),
        ("depths", depths.len().to_string()),
        ("view", "Open in Web 3D Observatory (7  3D) for interactive Holo Lattice & neuron surgery".into()),
    ])];
    Some(vec![
        Section::new("residual norm by depth", Widget::Bars { items: bars }).head(head),
        Section::new(
            "layer trajectory",
            Widget::Table {
                cols: vec!["depth".into(), "norm".into(), "delta".into(), "entropy".into(), "top-1".into(), "neurons".into()],
                rows,
                detail: Vec::new(),
                requery: None,
            },
        ),
    ])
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
        "fail" => (REMOVE, Role::Error),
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
/// What the colours of a token strip mean: the four steps of `themes::heat`, each in its role.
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

/// What `view` is asked to shape.
pub struct Request<'a> {
    /// The result object, as the op returned it.
    pub value: &'a Value,
    /// The op it came from, when the result does not say.
    pub op: Option<&'a str>,
    /// The arguments it was made with: without them a result offers no follow-up call.
    pub arguments: Option<&'a Value>,
    /// More results of the same projection, drawn into the scatter of the first as further
    /// sites, each in its own PC1 x PC2.
    pub overlay: &'a [Value],
    /// Open this cell of a heatmap marked `drill` as a section: (section, row, column).
    pub drill: Option<(usize, usize, usize)>,
    /// What the result is called (a job id, a file); left out: its schema.
    pub title: Option<&'a str>,
}

/// A result as a front end draws it: the summary, the sections of the adapter its schema
/// selects (else a table for every array of objects in it), and the calls it offers. An
/// error is a usage error: an overlay that is no projection, a cell that cannot be opened.
pub fn view(req: &Request, tok: &Tokenizer) -> Result<Value, String> {
    // (a result from a file may name a token this tokenizer does not have)
    let piece = |id: u32| if (id as usize) < tok.vocab_size() { tok.decode(&[id]) } else { format!("#{id}") };
    let ids = |s: &str| tok.encode(s, true, false);
    view_with(req, &piece, &ids)
}

/// As `view`, with the two things it asks of a tokenizer handed in: the piece of a token
/// id, and the ids of a text (with the beginning-of-sequence token).
pub fn view_with(req: &Request, piece: &dyn Fn(u32) -> String, ids: &dyn Fn(&str) -> Vec<u32>) -> Result<Value, String> {
    let cx = Cx { piece, ids, args: req.arguments };
    let (report, mut schema) = report_of(req.value);
    if schema.is_empty() {
        if let Some(op) = req.op {
            schema = format!("lain-eval/{op}/v1");
        }
    }
    let mut sections = ADAPTERS.iter().find(|(s, _, _)| *s == schema).and_then(|(_, _, f)| f(report, &cx)).unwrap_or_default();
    if sections.is_empty() {
        find_tables(req.value, "", 0, &cx, &mut sections);
    }
    // the sites drawn in the scatter, in the order they were added
    let mut sites: Vec<String> = if schema == PCA_SCHEMA { report.get("site").and_then(|s| s.as_str()).map(|s| vec![s.to_string()]).unwrap_or_default() } else { Vec::new() };
    for more in req.overlay {
        add_layer(&mut sections, &mut sites, more, &cx)?;
    }
    if let Some((at, row, col)) = req.drill {
        match sections.get(at).map(|s| &s.widget) {
            Some(Widget::Heat { drill: true, .. }) => {
                // token labels of the run's prompt, for the rows and columns of a head
                let labels: Vec<String> = req.arguments.and_then(|a| a.get("text")).and_then(|t| t.as_str()).map(|t| ids(t).iter().map(|i| show_piece(&piece(*i))).collect()).unwrap_or_default();
                let child = attn_head(report, row, col, &labels).ok_or_else(|| format!("the result holds no pattern for row {row}, column {col} of section {at}"))?;
                sections.insert(at + 1, child);
            }
            Some(_) => return Err(format!("section {at} cannot be opened: only a heatmap marked `drill` can")),
            None => return Err(format!("section {at}: the result has {} sections", sections.len())),
        }
    }
    let mut actions: Vec<Value> = Vec::new();
    for (at, s) in sections.iter().enumerate() {
        match &s.widget {
            Widget::Scatter { .. } if schema == PCA_SCHEMA => {
                // the scatter of a projection can take more sites: the op again, with the
                // arguments of this run and the site replaced (offered: the layer after
                // the last one drawn)
                if let Some(args) = req.arguments.filter(|a| a.get("spec").map(|s| s.is_object()).unwrap_or(false)) {
                    let next = sites.last().and_then(|s| s.rsplit_once('.')).and_then(|(stem, n)| n.parse::<u64>().ok().map(|n| format!("{stem}.{}", n + 1))).unwrap_or_default();
                    let mut arguments = args.clone();
                    arguments["spec"]["site"] = json!(next);
                    actions.push(json!({"id": "add_site", "label": "add a site of the store to the plot", "op": PCA_OP, "arguments": arguments, "section": at, "ask": "spec.site", "sites": sites}));
                }
            }
            Widget::Table { cols, rows, requery: Some(op), .. } => {
                let refs: Vec<Option<(&'static str, Value)>> = rows.iter().map(|row| row_ref(report, cols, row)).collect();
                // the spec keeps its space, metric and k; only the query (flattened into
                // the spec, tagged by `query`) is replaced
                let mut base = req.arguments.cloned().filter(|a| a.is_object()).unwrap_or_else(|| json!({}));
                if !base["spec"].is_object() {
                    base["spec"] = json!({});
                }
                if let Some(o) = base["spec"].as_object_mut() {
                    for k in ["query", "token", "row", "tokens", "pos", "vector", "terms", "lens_top", "hist_bins", "write_vector", "label"] {
                        o.remove(k);
                    }
                }
                let calls: Vec<Value> = refs
                    .iter()
                    .map(|r| match r {
                        Some((kind, value)) => {
                            let mut a = base.clone();
                            a["spec"]["query"] = json!(kind);
                            a["spec"][*kind] = value.clone();
                            a
                        }
                        None => Value::Null,
                    })
                    .collect();
                actions.push(json!({"id": "requery", "label": "query again from the selected row", "op": op, "arguments": base, "section": at, "rows": calls}));
                // a row as a term of a direction: the arguments that keep a new direction in
                // the space the row is from (`model`, `store`, and the spec's space, site,
                // metric, k and quant). Not offered when the arguments of the run are not
                // known (a result opened from a file)
                if let Some(args) = req.arguments {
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
                    let terms: Vec<Value> = refs
                        .iter()
                        .map(|r| match r {
                            Some((kind, value)) => json!({"term": kind, *kind: value, "weight": 1.0}),
                            None => Value::Null,
                        })
                        .collect();
                    actions.push(json!({"id": "add_term", "label": "add the selected row to a direction as a term", "op": DIRECTION_OP, "arguments": Value::Object(seed), "section": at, "terms": terms}));
                }
            }
            _ => {}
        }
    }
    let mut out = json!({
        "schema": schema,
        "title": req.title.map(str::to_string).unwrap_or_else(|| schema.clone()),
        "summary": summary_json(req.value),
        "sections": sections.iter().map(Section::to_json).collect::<Vec<_>>(),
        "actions": actions,
        "result": req.value,
    });
    // the op: the one given, else the one the result's own schema names
    let named = req.value.get("schema").and_then(|s| s.as_str()).and_then(|s| s.strip_prefix("lain-eval/")).and_then(|s| s.strip_suffix("/v1")).filter(|name| super::find_op(name).is_some());
    if let Some(op) = req.op.or(named) {
        out["op"] = json!(op);
    }
    Ok(out)
}

/// A message (an error, a note) as a view: its lines, and the value they are about.
pub fn message(title: &str, lines: Vec<String>, value: &Value) -> Value {
    let mut s = Section::new("message", Widget::Text);
    s.header = lines.into_iter().map(|l| vec![seg(l, Role::Text)]).collect();
    json!({"schema": "", "title": title, "summary": summary_json(value), "sections": [s.to_json()], "actions": [], "result": value})
}

/// Adds the points of another projection (another site of the same store) to the scatter,
/// as another layer, and colours by layer. Each site keeps its own PC1 x PC2: the op
/// projects one site per run.
fn add_layer(sections: &mut [Section], sites: &mut Vec<String>, value: &Value, cx: &Cx) -> Result<(), String> {
    let (report, schema) = report_of(value);
    if schema != PCA_SCHEMA {
        return Err(format!("overlay: not a projection ({schema})"));
    }
    let site = text(report, "site");
    if sites.contains(&site) {
        return Err(format!("overlay: {site} is in the plot already"));
    }
    let more = pca_points(report, cx).ok_or("overlay: the projection has no points")?;
    let Some(s) = sections.iter_mut().find(|s| matches!(s.widget, Widget::Scatter { .. })) else { return Err("overlay: the result has no scatter to add to".into()) };
    if let Widget::Scatter { pts } = &mut s.widget {
        pts.extend(more);
    }
    s.mode = 2;
    sites.push(site);
    s.header = vec![kv_line(&[("sites", sites.join(", "))]), plain(PCA_BASIS), plain(PCA_KEYS)];
    Ok(())
}

/// What a row of a neighbour table stands for: a token of the embedding space, or a
/// stored row.
fn row_ref(report: &Value, cols: &[String], row: &[Value]) -> Option<(&'static str, Value)> {
    let get = |name: &str| cols.iter().position(|c| c == name).and_then(|i| row.get(i)).filter(|v| !v.is_null()).cloned();
    // an embedding-space row is a token; a store row is a stored activation
    match (text(report, "space").starts_with("emb"), get("token"), get("index")) {
        (true, Some(t), _) => Some(("token", t)),
        (_, _, Some(i)) => Some(("row", i)),
        (_, Some(t), None) => Some(("token", t)),
        _ => None,
    }
}

/// The frame of a scatter: the points' extent, a twentieth wider on every side.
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

/// The summary of a result as data: `{text?, text_key?, fields: [{key, value, display,
/// group, path}], folded: [{key, kind, count, display, path}]}`. `text` is the result's
/// `text` or `message` (`text_key` says which); `fields` what fits one line, in reading
/// order (`group` 0: what was asked; 1: what came of it), with `display` rounded for a
/// person; `folded` the objects and arrays, with what a closed fold says. `path` is where
/// the value is in the result.
pub fn summary_json(v: &Value) -> Value {
    let (report, _) = report_of(v);
    let nested = !std::ptr::eq(report, v);
    let at = |path: &str| -> Option<&Value> {
        if path.is_empty() {
            return Some(v);
        }
        match path.strip_prefix("/report/").filter(|_| nested).and_then(|k| report.get(k)) {
            Some(x) => Some(x),
            None => v.get(path.strip_prefix('/')?),
        }
    };
    let mut out = json!({"fields": [], "folded": []});
    let (mut fields, mut folded) = (Vec::new(), Vec::new());
    for l in summary_lines(v, &HashSet::new(), usize::MAX / 4) {
        if l.indent > 0 && l.kind != SumKind::Para {
            continue;
        }
        match l.kind {
            SumKind::Label => {
                out["text_key"] = json!(l.key);
                out["text"] = at(&l.path).cloned().unwrap_or(Value::Null);
            }
            SumKind::Scalar => fields.push(json!({"key": l.key, "value": at(&l.path).cloned().unwrap_or(Value::Null), "display": l.text, "group": sum_rank(&l.key).0, "path": l.path})),
            SumKind::Fold { .. } => {
                let x = at(&l.path);
                let (kind, count) = match x {
                    Some(Value::Array(a)) => ("array", a.len()),
                    Some(Value::Object(o)) => ("object", o.len()),
                    _ => ("object", 0),
                };
                folded.push(json!({"key": l.key, "kind": kind, "count": count, "display": l.text, "path": l.path}));
            }
            SumKind::Para | SumKind::Blank => {}
        }
    }
    out["fields"] = Value::Array(fields);
    out["folded"] = Value::Array(folded);
    out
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

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(id: u32) -> String {
        format!("t{id}")
    }
    fn ids(text: &str) -> Vec<u32> {
        text.split(' ').enumerate().map(|(i, _)| i as u32).collect()
    }
    fn shaped(value: &Value, arguments: Option<&Value>, overlay: &[Value], drill: Option<(usize, usize, usize)>) -> Result<Value, String> {
        view_with(&Request { value, op: None, arguments, overlay, drill, title: None }, &piece, &ids)
    }
    fn kinds(v: &Value) -> Vec<String> {
        v["sections"].as_array().unwrap().iter().map(|s| s["kind"].as_str().unwrap().to_string()).collect()
    }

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
    }

    #[test]
    fn the_summary_as_data_has_the_text_the_fields_in_order_and_the_folds() {
        let g = json!({"dropped": 0, "generated": 32, "generated_utc": "2026-12-08T02:36:28Z", "mac_tps": 978.8123, "model_id": "m", "prompt": "p", "schema": "lain-eval/generate/v1", "seed": 838969247u64, "temperature": 0.699999988079071, "text": "one\ntwo", "tokens": [{"piece": "a", "logprob": -0.5}], "tool": {"name": "tachibana", "version": "0.1.0"}, "variant": {"label": "N64-QAT", "quant": "n64", "top_k": 4}});
        let s = summary_json(&g);
        assert_eq!((&s["text_key"], &s["text"]), (&json!("text"), &json!("one\ntwo")));
        let fields: Vec<(&str, &str, u64)> = s["fields"].as_array().unwrap().iter().map(|f| (f["key"].as_str().unwrap(), f["display"].as_str().unwrap(), f["group"].as_u64().unwrap())).collect();
        assert_eq!(fields, [("prompt", "p", 0), ("variant", "N64-QAT  top_k 4", 0), ("generated", "32", 1), ("dropped", "0", 1), ("seed", "838969247", 1), ("mac_tps", "978.8", 1), ("temperature", "0.7", 1), ("model_id", "m", 1), ("generated_utc", "2026-12-08T02:36:28Z", 1)]);
        // the value itself is there in full, with where it is
        let mac = s["fields"].as_array().unwrap().iter().find(|f| f["key"] == "mac_tps").unwrap();
        assert_eq!((&mac["value"], &mac["path"]), (&json!(978.8123), &json!("/mac_tps")));
        assert_eq!(s["folded"], json!([{"key": "tokens", "kind": "array", "count": 1, "display": "1 item", "path": "/tokens"}, {"key": "tool", "kind": "object", "count": 2, "display": "tachibana 0.1.0", "path": "/tool"}]));
        // a wrapped tool's report: its fields first, found under `report`
        let w = summary_json(&json!({"report": {"schema": "lain-eval/x/v1", "n": 3, "rows": [{"a": 1}]}, "out": "o"}));
        assert_eq!(w["fields"], json!([{"key": "n", "value": 3, "display": "3", "group": 1, "path": "/report/n"}, {"key": "out", "value": "o", "display": "o", "group": 1, "path": "/out"}]));
        assert_eq!(w["folded"][0]["path"], "/report/rows");
        assert!(w.get("text").is_none());
        // what is no object
        assert_eq!(summary_json(&json!(3))["fields"], json!([{"key": "result", "value": 3, "display": "3", "group": 1, "path": ""}]));
        assert_eq!(summary_json(&json!([1, {"a": 2}]))["folded"], json!([{"key": "result", "kind": "array", "count": 2, "display": "2 items", "path": ""}]));
    }

    #[test]
    fn a_schema_nobody_claims_gets_its_tables_and_a_message_its_lines() {
        let v = shaped(&json!({"schema": "lain-eval/unknown/v1", "rows": [{"name": "a", "x": 1.5, "nested": {"k": 1}}, {"name": "b", "x": null}], "tokens": [{"piece": "h", "logprob": -0.25}, {"piece": "i"}]}), None, &[], None).unwrap();
        assert_eq!(kinds(&v), ["table", "tokens"]);
        let t = &v["sections"][0];
        assert_eq!((&t["title"], &t["columns"]), (&json!("rows"), &json!([{"key": "name", "label": "name", "num": false}, {"key": "x", "label": "x", "num": true}])));
        assert_eq!((&t["rows"], &t["text"]), (&json!([["a", 1.5], ["b", null]]), &json!([["a", "1.5000"], ["b", "-"]])));
        assert_eq!(t["detail"][0][0], json!([{"text": "nested  ", "role": "muted"}, {"text": "{\"k\":1}", "role": "text"}]));
        assert_eq!(v["sections"][1]["tokens"], json!([{"piece": "h", "logprob": -0.25}, {"piece": "i"}]));
        assert_eq!((&v["schema"], &v["title"], v.get("op"), &v["actions"]), (&json!("lain-eval/unknown/v1"), &json!("lain-eval/unknown/v1"), None, &json!([])));
        assert_eq!(v["result"]["rows"][0]["name"], "a");
        for s in v["sections"].as_array().unwrap() {
            assert!(SECTION_KINDS.contains(&s["kind"].as_str().unwrap()) && s["header"].is_array() && s["footer"].is_array());
        }
        // the op a result names is said, when it is one of the registry
        assert_eq!(shaped(&json!({"schema": "lain-eval/tokenize/v1", "count": 2}), None, &[], None).unwrap()["op"], "tokenize");
        let m = message("job-1 · failed", vec!["it broke".into(), "twice".into()], &json!({"state": "failed"}));
        assert_eq!((kinds(&m), &m["sections"][0]["lines"], &m["title"]), (vec!["lines".to_string()], &json!(["it broke", "twice"]), &json!("job-1 · failed")));
        assert_eq!(m["summary"]["fields"][0]["key"], "state");
    }

    #[test]
    fn a_projection_takes_more_sites_and_offers_the_next() {
        let pca = |site: &str, x: f64| json!({"report": {"schema": PCA_SCHEMA, "site": site, "dim": 4, "rows": 2, "total_variance": 1.0, "explained": [0.75, 0.25], "points": [{"x": x, "y": 1.0, "class": "a", "doc": 0, "row": 0, "pos": 1, "token": 7}, {"x": -x, "y": -1.0, "class": "b", "doc": 1, "row": 1, "pos": 2, "token": 8}]}});
        let args = json!({"store": "s", "spec": {"site": "resid_post.0", "points": 2}});
        let v = shaped(&pca("resid_post.0", 2.0), Some(&args), &[], None).unwrap();
        assert_eq!(kinds(&v), ["scatter", "bars"]);
        let s = &v["sections"][0];
        assert_eq!((&s["by"], &s["groups"], &s["mode"]), (&json!(["class", "document", "layer"]), &json!([["a", "b"], ["doc 0", "doc 1"], ["L0 resid_post.0"]]), &json!(0)));
        assert_eq!(s["points"][0], json!({"x": 2.0, "y": 1.0, "groups": ["a", "doc 0", "L0 resid_post.0"], "label": "t7  row 0 doc 0 pos 1"}));
        assert_eq!((s["bounds"]["x0"].as_f64().unwrap(), s["roles"].as_array().unwrap().len()), (-2.2, 8));
        let bars = &v["sections"][1];
        assert_eq!((&bars["items"][0], &bars["min"], &bars["max"]), (&json!({"label": "PC1", "value": 0.75, "display": "0.7500", "tone": "bar"}), &json!(0.0), &json!(0.75)));
        // the next layer is offered, as a whole call
        assert_eq!(v["actions"], json!([{"id": "add_site", "label": "add a site of the store to the plot", "op": "latent_project", "arguments": {"store": "s", "spec": {"site": "resid_post.1", "points": 2}}, "section": 0, "ask": "spec.site", "sites": ["resid_post.0"]}]));
        // with the second site drawn in: more points, coloured by layer, the layer after it offered
        let both = shaped(&pca("resid_post.0", 2.0), Some(&args), &[pca("resid_post.1", 3.0)], None).unwrap();
        let s = &both["sections"][0];
        assert_eq!((s["points"].as_array().unwrap().len(), &s["mode"], &s["groups"][2]), (4, &json!(2), &json!(["L0 resid_post.0", "L1 resid_post.1"])));
        assert_eq!((&both["actions"][0]["arguments"]["spec"]["site"], &both["actions"][0]["sites"]), (&json!("resid_post.2"), &json!(["resid_post.0", "resid_post.1"])));
        assert!(s["header"][0][1]["text"].as_str().unwrap().contains("resid_post.0, resid_post.1"));
        // what cannot be drawn in is refused
        assert!(shaped(&pca("resid_post.0", 2.0), Some(&args), &[pca("resid_post.0", 3.0)], None).unwrap_err().contains("in the plot already"));
        assert!(shaped(&pca("resid_post.0", 2.0), Some(&args), &[json!({"schema": "lain-eval/score/v1"})], None).unwrap_err().contains("not a projection"));
        // without the arguments of the run no call can be offered
        assert_eq!(shaped(&pca("resid_post.0", 2.0), None, &[], None).unwrap()["actions"], json!([]));
    }

    #[test]
    fn a_neighbour_table_offers_a_call_and_a_term_for_every_row() {
        let r = json!({"report": {"schema": "lain-eval/latent-neighbors/v1", "space": "embedding", "metric": "cosine", "candidates": 9, "neighbors": [{"token": 5, "score": 0.9}, {"token": 7, "score": 0.8}]}});
        let args = json!({"model": "m", "spec": {"space": "embedding", "query": "token", "token": 3, "k": 2, "metric": "cosine"}});
        let v = shaped(&r, Some(&args), &[], None).unwrap();
        assert_eq!(kinds(&v), ["table"]);
        assert_eq!(v["sections"][0]["columns"].as_array().unwrap().iter().map(|c| c["key"].as_str().unwrap()).collect::<Vec<_>>(), ["piece", "score", "token"]);
        let (requery, term) = (&v["actions"][0], &v["actions"][1]);
        assert_eq!((&requery["id"], &requery["op"], &requery["section"]), (&json!("requery"), &json!("latent_neighbors"), &json!(0)));
        assert_eq!(requery["rows"], json!([{"model": "m", "spec": {"space": "embedding", "query": "token", "token": 5, "k": 2, "metric": "cosine"}}, {"model": "m", "spec": {"space": "embedding", "query": "token", "token": 7, "k": 2, "metric": "cosine"}}]));
        assert_eq!(requery["arguments"], json!({"model": "m", "spec": {"space": "embedding", "k": 2, "metric": "cosine"}}));
        assert_eq!((&term["id"], &term["op"], &term["arguments"]), (&json!("add_term"), &json!("latent_direction"), &json!({"model": "m", "spec": {"space": "embedding", "metric": "cosine", "k": 2}})));
        assert_eq!(term["terms"], json!([{"term": "token", "token": 5, "weight": 1.0}, {"term": "token", "token": 7, "weight": 1.0}]));
        // a row of a store is a stored row; from a file (no arguments) a row can still be queried, not added
        let store = json!({"report": {"schema": "lain-eval/latent-neighbors/v1", "space": "store resid_post.0", "neighbors": [{"index": 4, "token": 5, "score": 0.9}]}});
        let v = shaped(&store, None, &[], None).unwrap();
        assert_eq!(v["actions"].as_array().unwrap().len(), 1);
        assert_eq!(v["actions"][0]["rows"], json!([{"spec": {"query": "row", "row": 4}}]));
    }

    #[test]
    fn a_head_of_an_attention_map_opens_as_a_section_of_its_own() {
        let r = json!({"report": {"header": {"schema": "lain-eval/trace-attn/v1"}, "model_id": "m", "layers": [0], "head_ids": [0, 1], "heads": [{"layer": 0, "head": 0, "entropy_mean": 0.5, "prev_token_score": 0.1, "self_score": 0.2, "bos_score": 0.3}, {"layer": 0, "head": 1, "entropy_mean": 1.5}], "patterns": [[[[1.0], [0.25, 0.75]], [[1.0], [0.5, 0.5]]]]}});
        let args = json!({"model": "m", "text": "a b"});
        let v = shaped(&r, Some(&args), &[], None).unwrap();
        assert_eq!(kinds(&v), ["heatmap"]);
        let h = &v["sections"][0];
        assert_eq!((&h["rows"], &h["cols"], &h["drill"], &h["scale"]), (&json!(["L0"]), &json!(["H0", "H1"]), &json!(true), &json!({"min": 0.5, "max": 1.5, "diverging": false})));
        assert_eq!((&h["cells"][0][0]["v"], &h["cells"][0][0]["text"], &h["cells"][0][0]["num"]), (&json!(0.5), &json!("0.50"), &json!("0.5000")));
        assert!(h["cells"][0][0]["detail"][0].as_str().unwrap().starts_with("entropy 0.5000"));
        let opened = shaped(&r, Some(&args), &[], Some((0, 0, 1))).unwrap();
        assert_eq!(kinds(&opened), ["heatmap", "heatmap"]);
        let c = &opened["sections"][1];
        assert_eq!((&c["title"], &c["child"], &c["row_bars"], &c["rows"], c.get("drill")), (&json!("L0 H1"), &json!(true), &json!(true), &json!(["0 t0", "1 t1"]), None));
        assert_eq!(c["cells"], json!([[{"v": 1.0, "text": "1.00", "num": "1.0000"}, {"v": null, "text": ""}], [{"v": 0.5, "text": "0.50", "num": "0.5000"}, {"v": 0.5, "text": "0.50", "num": "0.5000"}]]));
        // what cannot be opened says so
        assert!(shaped(&r, Some(&args), &[], Some((0, 3, 0))).unwrap_err().contains("no pattern"));
        assert!(shaped(&r, Some(&args), &[], Some((4, 0, 0))).unwrap_err().contains("1 sections"));
        assert!(shaped(&json!({"schema": "lain-eval/x/v1", "rows": [{"a": 1}]}), None, &[], Some((0, 0, 0))).unwrap_err().contains("only a heatmap"));
    }

    #[test]
    fn two_texts_stand_side_by_side_from_where_they_part() {
        let side = |id: &str, text: &str, toks: &[(&str, f64)]| json!({"model_id": id, "variant": {"quant": "fp32"}, "text": text, "tokens": toks.iter().map(|(p, l)| json!({"piece": p, "logprob": l})).collect::<Vec<_>>()});
        let r = json!({"schema": "lain-eval/compare/v1", "seed": 5, "first_divergence": 1, "a": side("m1", "ab", &[("a", -0.1), ("b", -0.2)]), "b": side("m2", "ac", &[("a", -0.1), ("c", -3.0)])});
        let v = shaped(&r, None, &[], None).unwrap();
        assert_eq!(kinds(&v), ["text_pair", "tokens"]);
        let p = &v["sections"][0];
        assert_eq!((&p["a"]["label"], &p["a"]["text"], &p["b"]["text"], &p["common"], &p["first_difference"]), (&json!("m1 fp32"), &json!("ab"), &json!("ac"), &json!(1), &json!(1)));
        assert_eq!(p["b"]["tokens"][1], json!({"piece": "c", "logprob": -3.0}));
        assert_eq!(v["sections"][1]["rows"].as_array().unwrap().len(), 2);
        // the legend of the strip names the roles of the four steps
        let legend: Vec<&str> = v["sections"][1]["header"][0].as_array().unwrap().iter().map(|w| w["role"].as_str().unwrap()).collect();
        assert!(legend.contains(&"heat1") && legend.contains(&"heat2") && legend.contains(&"heat3"));
        // the same texts: nothing parts
        let same = json!({"schema": "lain-eval/compare/v1", "a": side("m1", "ab", &[("a", -0.1)]), "b": side("m2", "ab", &[("a", -0.1)])});
        assert!(shaped(&same, None, &[], None).unwrap()["sections"][0].get("first_difference").is_none());
        // every adapter names kinds a front end draws
        for (schema, claimed, _) in ADAPTERS {
            assert!(claimed.split(' ').all(|k| SECTION_KINDS.contains(&k)), "{schema}: {claimed}");
        }
    }
}
