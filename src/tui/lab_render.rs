//! Drawing of the lab's results. A result is shown as sections (tabs), each one widget: the
//! summary, heatmap, signed bars with intervals, sortable table, braille scatter, token
//! strip, side-by-side text, or the JSON tree. Every result opens on its summary and ends
//! with the tree, which shows everything at full precision.
//!
//! What the sections are is not decided here: the library shapes a result into its
//! view-model (`tachibana::ops::view`, the op `result_view`), choosing the sections by the
//! report's `schema` string, formatting every number a section shows, and naming the calls
//! a result offers (a re-query from a row, one more term, another site, a cell that opens).
//! This file takes that view-model as it comes, holds what a person does with it on screen
//! (the tab, the cursor, the sort, what is folded) and draws each kind of section. The
//! summary and the tree are drawn from the result itself with the library's
//! `summary_lines` and `tree_lines`, at the width of the pane.
//!
//! Colours are roles (`theme`): header, footer and detail lines come as words with a role
//! each (`Seg`) and are styled when they are drawn, so a result on screen follows a change
//! of theme or colour depth. The ramps are built from roles too (`heat_style`,
//! `GROUP_ROLES`): a blend of two role colours in 24-bit, steps of role colours in 256
//! colours, attributes without colour.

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
use tachibana::ops::view::{self, SumKind, SumLine, ABOVE, BELOW};
use unicode_width::UnicodeWidthStr;

pub use tachibana::ops::view::{summary_lines, tree_lines, Pt, Seg, Select, Tk, Words, COLOUR_BY, DIRECTION_OP, GROUP_ROLES};
#[cfg(test)]
pub use tachibana::ops::view::{report_of, ADAPTERS};

pub struct Bar {
    pub label: String,
    pub v: f64,
    pub lo: Option<f64>,
    pub hi: Option<f64>,
    /// The value as the view-model prints it.
    pub display: String,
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

/// A section of the view-model as it is drawn: one variant per kind of section, and the
/// two every result has beside them (its summary, its tree).
pub enum Widget {
    /// The result at a glance: built from the value when it is drawn (`summary_lines`).
    Summary,
    /// `vals[row][col]`; `text` is what a cell shows and `num` its value in full.
    /// `labelled`: the cells show words of their own, not their numbers.
    Heat { rows: Vec<String>, cols: Vec<String>, vals: Vec<Vec<Option<f64>>>, text: Vec<Vec<String>>, num: Vec<Vec<String>>, labelled: bool, diverging: bool, detail: Vec<Vec<Vec<String>>>, drill: bool, row_bars: bool },
    Bars { items: Vec<Bar> },
    /// `rows` hold the values, `text` what each cell shows.
    Table { cols: Vec<String>, rows: Vec<Vec<Value>>, text: Vec<Vec<String>>, detail: Vec<Vec<Words>>, requery: Option<&'static str> },
    /// `frame`: the extent the points are drawn in, (x0, x1, y0, y1).
    Scatter { pts: Vec<Pt>, frame: Option<(f64, f64, f64, f64)> },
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
    /// Table: the arguments of the call each row offers (the view's action `requery`).
    asks: Vec<Value>,
    /// Table: what a direction without terms starts from, and each row as a term of one
    /// (the view's action `add_term`).
    terms: Option<(Value, Vec<Value>)>,
}

impl Section {
    pub fn new(name: impl Into<String>, widget: Widget) -> Section {
        Section { name: name.into(), widget, header: Vec::new(), footer: Vec::new(), cur: (0, 0), sort: None, mode: 0, child: false, select: None, asks: Vec::new(), terms: None }
    }
}

/// Something a key in the result asks the lab to do.
pub enum Ask {
    /// Run `op` with these arguments (a re-query from a table row).
    Run { op: &'static str, arguments: Value },
    /// Open a cell of a map as a section of its own: `result_view` again, with `drill`.
    Open { section: usize, row: usize, col: usize },
}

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
    /// The sites drawn in the scatter, in the order they were added.
    pub sites: Vec<String>,
    /// Rows and columns of the current section, as the last frame drew it.
    pub extent: Cell<(usize, usize)>,
    /// The call that adds a site to the scatter (the view's action `add_site`): the op, and
    /// its arguments with the site offered next.
    site: Option<(&'static str, Value)>,
    /// The results of the projections added to the scatter so far.
    overlay: Vec<Value>,
}

// ---- the view-model, as it is drawn ----------------------------------------------------------

fn strs(v: &Value) -> Vec<String> {
    v.as_array().into_iter().flatten().map(|x| x.as_str().unwrap_or_default().to_string()).collect()
}

/// A line of the view-model: `[{text, role, bold?, level?}]`.
fn words_of(v: &Value) -> Words {
    v.as_array().into_iter().flatten().map(|w| Seg { text: w["text"].as_str().unwrap_or_default().to_string(), role: w["role"].as_str().and_then(Role::from_name).unwrap_or(Role::Text), bold: w["bold"] == true, level: w["level"].as_f64() }).collect()
}

fn lines_in(v: &Value) -> Vec<Words> {
    v.as_array().into_iter().flatten().map(words_of).collect()
}

fn toks_of(v: &Value) -> Vec<Tk> {
    v.as_array().into_iter().flatten().map(|t| Tk { text: t["piece"].as_str().unwrap_or_default().to_string(), v: t["logprob"].as_f64() }).collect()
}

/// One section of the view-model (the `Section` shape of `tachibana::ops::view`).
fn section_of(v: &Value) -> Section {
    let list = |k: &str| v[k].as_array().map(|a| a.as_slice()).unwrap_or(&[]);
    let widget = match v["kind"].as_str().unwrap_or_default() {
        "heatmap" => {
            let cell = |pick: &dyn Fn(&Value) -> Value| -> Vec<Vec<Value>> { list("cells").iter().map(|row| row.as_array().into_iter().flatten().map(pick).collect()).collect() };
            let vals: Vec<Vec<Option<f64>>> = cell(&|c| c["v"].clone()).iter().map(|r| r.iter().map(|x| x.as_f64()).collect()).collect();
            let text: Vec<Vec<String>> = cell(&|c| c["text"].clone()).iter().map(|r| r.iter().map(|x| x.as_str().unwrap_or_default().to_string()).collect()).collect();
            // a cell with no word of its own shows its number to two places: a map of such
            // cells is drawn in narrower columns
            let labelled = vals.iter().zip(&text).any(|(vs, ts)| vs.iter().zip(ts).any(|(x, t)| *t != x.map(|x| format!("{x:.2}")).unwrap_or_default()));
            Widget::Heat {
                rows: strs(&v["rows"]),
                cols: strs(&v["cols"]),
                vals,
                text,
                num: cell(&|c| c["num"].clone()).iter().map(|r| r.iter().map(|x| x.as_str().unwrap_or_default().to_string()).collect()).collect(),
                labelled,
                diverging: v["scale"]["diverging"] == true,
                detail: cell(&|c| c["detail"].clone()).iter().map(|r| r.iter().map(strs).collect()).collect(),
                drill: v["drill"] == true,
                row_bars: v["row_bars"] == true,
            }
        }
        "bars" => Widget::Bars { items: list("items").iter().map(|b| Bar { label: b["label"].as_str().unwrap_or_default().to_string(), v: b["value"].as_f64().unwrap_or(0.0), lo: b["lo"].as_f64(), hi: b["hi"].as_f64(), display: b["display"].as_str().unwrap_or_default().to_string() }).collect() },
        "table" => Widget::Table {
            cols: list("columns").iter().map(|c| c["label"].as_str().unwrap_or_default().to_string()).collect(),
            rows: list("rows").iter().map(|r| r.as_array().cloned().unwrap_or_default()).collect(),
            text: list("text").iter().map(strs).collect(),
            detail: { let d: Vec<Vec<Words>> = list("detail").iter().map(lines_in).collect(); if d.is_empty() { list("rows").iter().map(|_| Vec::new()).collect() } else { d } },
            requery: None,
        },
        "scatter" => Widget::Scatter {
            pts: list("points").iter().map(|p| Pt { x: p["x"].as_f64().unwrap_or(0.0), y: p["y"].as_f64().unwrap_or(0.0), groups: { let g = strs(&p["groups"]); [g.first().cloned().unwrap_or_default(), g.get(1).cloned().unwrap_or_default(), g.get(2).cloned().unwrap_or_default()] }, label: p["label"].as_str().unwrap_or_default().to_string() }).collect(),
            frame: { let b = &v["bounds"]; match (b["x0"].as_f64(), b["x1"].as_f64(), b["y0"].as_f64(), b["y1"].as_f64()) { (Some(x0), Some(x1), Some(y0), Some(y1)) => Some((x0, x1, y0, y1)), _ => None } },
        },
        "tokens" => Widget::Strip { rows: list("rows").iter().map(|r| (r["label"].as_str().unwrap_or_default().to_string(), toks_of(&r["tokens"]))).collect() },
        "text_pair" => {
            let side = |k: &str| (v[k]["label"].as_str().unwrap_or_default().to_string(), toks_of(&v[k]["tokens"]));
            Widget::Side { left: side("a"), right: side("b"), common: v["common"].as_u64().unwrap_or(0) as usize }
        }
        _ => Widget::Text,
    };
    let mut s = Section::new(v["title"].as_str().unwrap_or_default(), widget);
    s.header = lines_in(&v["header"]);
    s.footer = lines_in(&v["footer"]);
    s.sort = v["sort"]["column"].as_u64().map(|c| (c as usize, v["sort"]["descending"] == true));
    s.mode = v["mode"].as_u64().unwrap_or(0) as usize;
    s.child = v["child"] == true;
    s.select = v.get("select").filter(|x| x.is_object()).map(|x| Select { label: x["label"].as_str().unwrap_or_default().to_string(), items: strs(&x["items"]), group: x["group"].as_str().unwrap_or_default().to_string() });
    s
}

// ---- the view --------------------------------------------------------------------------------

impl ResultView {
    /// A result as `result_view` shaped it: its summary first, the sections of the
    /// view-model, the tree last. `title` is what the pane calls it; `args` the arguments
    /// of the run, when they are known.
    pub fn of(title: impl Into<String>, shaped: &Value, args: Option<Value>) -> ResultView {
        let mut v = ResultView::bare(title, shaped, args);
        v.sections.insert(0, Section::new("summary", Widget::Summary));
        v
    }

    /// A message (an error, a note) as a result: the library's view of one
    /// (`ops::view::message`), which has its lines and no summary.
    pub fn message(title: impl Into<String>, lines: Vec<String>, value: Value) -> ResultView {
        let title = title.into();
        ResultView::bare(title.clone(), &view::message(&title, lines, &value), None)
    }

    /// The sections of a view-model and the tree, with what its actions offer put on the
    /// sections they are about.
    fn bare(title: impl Into<String>, shaped: &Value, args: Option<Value>) -> ResultView {
        let mut sections: Vec<Section> = shaped["sections"].as_array().into_iter().flatten().map(section_of).collect();
        let (mut site, mut sites) = (None, Vec::new());
        for a in shaped["actions"].as_array().into_iter().flatten() {
            let Some(op) = a["op"].as_str().and_then(tachibana::ops::find_op).map(|o| o.name) else { continue };
            let rows = |k: &str| a[k].as_array().cloned().unwrap_or_default();
            let at = a["section"].as_u64().map(|i| i as usize);
            match (a["id"].as_str(), at.and_then(|i| sections.get_mut(i))) {
                (Some("add_site"), _) => {
                    site = Some((op, a["arguments"].clone()));
                    sites = strs(&a["sites"]);
                }
                (Some("requery"), Some(s)) => {
                    s.asks = rows("rows");
                    if let Widget::Table { requery, .. } = &mut s.widget {
                        *requery = Some(op);
                    }
                }
                (Some("add_term"), Some(s)) => s.terms = Some((a["arguments"].clone(), rows("terms"))),
                _ => {}
            }
        }
        sections.push(Section::new("json", Widget::Tree));
        let schema = shaped.get("result_schema").unwrap_or(&shaped["schema"]).as_str().unwrap_or_default().to_string();
        ResultView { title: title.into(), value: shaped["result"].clone(), args, schema, sections, tab: 0, flipped: HashSet::new(), unfolded: HashSet::new(), sum_w: Cell::new(60), sites, extent: Cell::new((0, 0)), site, overlay: Vec::new() }
    }

    pub fn section(&self) -> &Section {
        &self.sections[self.tab.min(self.sections.len() - 1)]
    }

    /// Display order of a table's rows under the current sort.
    fn order(s: &Section) -> Vec<usize> {
        let Widget::Table { rows, text, .. } = &s.widget else { return Vec::new() };
        let mut idx: Vec<usize> = (0..rows.len()).collect();
        if let Some((c, desc)) = s.sort {
            idx.sort_by(|&a, &b| {
                let (x, y) = (&rows[a][c], &rows[b][c]);
                let o = match (x.as_f64(), y.as_f64()) {
                    (Some(p), Some(q)) => p.partial_cmp(&q).unwrap_or(std::cmp::Ordering::Equal),
                    // empty cells go last whichever way the column is sorted
                    (Some(_), None) => return std::cmp::Ordering::Less,
                    (None, Some(_)) => return std::cmp::Ordering::Greater,
                    _ => text[a][c].cmp(&text[b][c]),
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

    /// The scatter of a projection can take more sites (the action `add_site` of the
    /// view): the op to run again, its arguments with the site offered next (the layer
    /// after the last one drawn), and that site. `None` when the current section is no
    /// such scatter.
    pub fn overlay(&self) -> Option<(&'static str, Value, String)> {
        if !matches!(self.section().widget, Widget::Scatter { .. }) {
            return None;
        }
        let (op, arguments) = self.site.clone()?;
        let next = arguments["spec"]["site"].as_str().unwrap_or_default().to_string();
        Some((op, arguments, next))
    }

    /// What `result_view` is asked to draw this result with one more projection in its
    /// scatter: the results added so far, and `more`.
    pub fn overlaid(&self, more: &Value) -> Vec<Value> {
        self.overlay.iter().chain(std::iter::once(more)).cloned().collect()
    }

    /// Takes the view of this result with one more projection in its scatter (another
    /// site of the same store, as another layer, coloured by layer): the scatter is drawn
    /// from it, its cursor where it was. Returns the site added.
    pub fn add_layer(&mut self, shaped: &Value, more: Value) -> String {
        let fresh = ResultView::of("", shaped, None);
        for (old, new) in self.sections.iter_mut().zip(fresh.sections) {
            if matches!(old.widget, Widget::Scatter { .. }) && matches!(new.widget, Widget::Scatter { .. }) {
                let cur = old.cur;
                *old = new;
                old.cur = cur;
            }
        }
        self.overlay.push(more);
        self.site = fresh.site;
        self.sites = fresh.sites;
        self.sites.last().cloned().unwrap_or_default()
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
        if let Widget::Scatter { pts, .. } = &s.widget {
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
            // a cell of a map that opens: the view is asked for again, with that cell
            Widget::Heat { drill: true, .. } => Some(Ask::Open { section: self.sections[..tab].iter().filter(|s| !s.child && !matches!(s.widget, Widget::Summary)).count(), row: cur.0, col: cur.1 }),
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
            // a row that is a query of its own: the call the view names for it
            Widget::Table { requery: Some(op), .. } => {
                let s = &self.sections[tab];
                let arguments = s.asks.get(*Self::order(s).get(cur.0)?).filter(|a| !a.is_null())?.clone();
                Some(Ask::Run { op, arguments })
            }
            _ => None,
        }
    }

    /// The section a cell of a map opened as (`result_view` with `drill`: it follows its
    /// parent, the section numbered `section` there): it is shown after the map it was
    /// opened from, in place of one opened before.
    pub fn open_child(&mut self, shaped: &Value, section: usize) {
        let Some(child) = shaped["sections"].get(section + 1).filter(|s| s["child"] == true).map(section_of) else { return };
        let tab = self.tab;
        self.sections.retain(|s| !s.child);
        self.sections.insert((tab + 1).min(self.sections.len()), child);
        self.tab = (tab + 1).min(self.sections.len() - 1);
    }

    /// `+` / `-` on a neighbour row: the row as a term of a direction with that weight, and
    /// the arguments a direction without terms starts from (the action `add_term` of the
    /// view). `None` off such a row, or when the arguments of the run are not known (a
    /// result opened from a file).
    pub fn term(&self, weight: f64) -> Option<(Value, Value)> {
        let s = &self.sections[self.tab];
        let (seed, terms) = s.terms.as_ref()?;
        let mut term = terms.get(*Self::order(s).get(s.cur.0)?).filter(|t| !t.is_null())?.clone();
        term["weight"] = json!(weight);
        Some((seed.clone(), term))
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
        if let Widget::Scatter { pts, frame } = &s.widget {
            if let Some((x0, x1, y0, y1)) = *frame {
                let (x, y) = (x0 + fx * (x1 - x0), y1 - fy * (y1 - y0));
                let d = |p: &Pt| ((p.x - x) / (x1 - x0).max(1e-12)).powi(2) + ((p.y - y) / (y1 - y0).max(1e-12)).powi(2);
                if let Some((i, _)) = pts.iter().enumerate().min_by(|a, b| d(a.1).partial_cmp(&d(b.1)).unwrap_or(std::cmp::Ordering::Equal)) {
                    s.cur.0 = i;
                }
            }
        }
    }
}

// ---- drawing ---------------------------------------------------------------------------------

/// A newline inside one line of text.
fn one_line(s: &str) -> String {
    s.replace('\n', glyph::NEWLINE)
}

/// A line of muted words.
fn plain(s: impl Into<String>) -> Words {
    vec![Seg { text: s.into(), role: Role::Muted, bold: false, level: None }]
}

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
        Widget::Table { cols, rows, text, detail, .. } => {
            let order = ResultView::order(s);
            view.extent.set((rows.len(), cols.len()));
            let cur = s.cur.0.min(rows.len().saturating_sub(1));
            let det = order.get(cur).and_then(|&r| detail.get(r)).cloned().unwrap_or_default();
            let dh = if det.is_empty() { 0 } else { (det.len() + 1).min(h / 3).max(2).min(h.saturating_sub(2)) };
            let th = h - dh;
            let first = cur.saturating_sub(th.saturating_sub(2));
            let shown = &order[first.min(order.len())..(first + th.saturating_sub(1)).min(order.len())];
            // a column is as wide as its name (and its sort mark) or its widest cell on screen
            let widths: Vec<usize> = cols.iter().enumerate().map(|(c, name)| shown.iter().map(|&r| text[r][c].width()).max().unwrap_or(0).max(name.width() + if s.sort.map(|x| x.0) == Some(c) { 2 } else { 0 }).clamp(4, 24)).collect();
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
                    let t = &text[r][c];
                    let cell = if rows[r][c].is_number() { rfit(t, widths[c]) } else { format!("{:<w$}", fit(t, widths[c]), w = widths[c]) };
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
                let mut spans = vec![sp(format!("{:<lw$} ", fit(&b.label, lw)), if i == cur { bold(Role::Text) } else { fg(Role::Text) }), sp(rfit(&b.display, 10), fg(Role::Muted)), sp(" ", fg(Role::Text))];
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
        Widget::Heat { rows, cols, vals, text, num, labelled, diverging, detail, row_bars, .. } => {
            view.extent.set((rows.len(), cols.len()));
            let (cr, cc) = (s.cur.0.min(rows.len().saturating_sub(1)), s.cur.1.min(cols.len().saturating_sub(1)));
            let det: Vec<String> = detail.get(cr).and_then(|r| r.get(cc)).cloned().unwrap_or_default();
            let bars = if *row_bars { 6usize } else { 0 };
            let dh = (det.len() + bars + 1).min(h / 2);
            let gh = h - dh;
            let lw = rows.iter().map(|r| r.width()).max().unwrap_or(0).clamp(3, 14);
            // a cell that shows its number is never narrower than the number (`-0.25`); where
            // the columns do not all fit, the map follows the cursor
            let cw = if *labelled { 8 } else { 6 }.min(((w.saturating_sub(lw + 1)) / cols.len().max(1)).max(if *labelled { 4 } else { 6 }));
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
                    let shown = text.get(r).and_then(|x| x.get(c)).cloned().unwrap_or_default();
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
                let value = num.get(cr).and_then(|x| x.get(cc)).cloned().unwrap_or_default();
                let mut lines = vec![Line::from(vec![sp(format!("{} × {}  ", rows.get(cr).cloned().unwrap_or_default(), cols.get(cc).cloned().unwrap_or_default()), bold(Role::Text)), sp(value, bold(Role::Text))])];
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
        Widget::Scatter { pts, frame } => {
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
            if let Some((x0, x1, y0, y1)) = *frame {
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

