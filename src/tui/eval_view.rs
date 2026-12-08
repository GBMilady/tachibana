//! The eval suite view: the results table with its sortable header, and the detail of the
//! cursor row.
//!
//! The table has the whole width: a title row that says what is scored and how far the run
//! is, the header, the rows, and a legend. Under it, below a header rule, is the detail of
//! the cursor row: its figures on the left and its bars on the right (one column below 100
//! columns). From 160 columns the detail stands beside the table instead. The files of the
//! suite and its report are on the strip; the box that adds a file opens over the last two
//! rows of the table's column.
//!
//! The table shows as many of its nine columns as fit with the model id whole, the last
//! ones going first: nine from 120 columns, seven at 80.

use super::mouse::{EvalCol, Hit, InputBox, Scroll, Tip};
use super::playground::draw_input;
use super::theme::{fg, on, Role};
use super::ui::{fit, rfit, wrap_words};
use super::{glyph, keymap, ui, widgets, App, Cols, Focus};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use tachibana::eval::VariantResult;
use unicode_width::UnicodeWidthStr;

/// The width of the detail column from 160 columns, its caret column and gutter included.
const DETAIL_W: u16 = 46;
/// The columns of the figures in the detail, and where its inner rule stands, counted from
/// the caret column.
const FIGURES_W: usize = 31;
const INNER_RULE: u16 = 36;

/// SEAM (shell to view): the eval view's one entry point. `body` is the whole body of the
/// frame.
pub(super) fn draw(f: &mut Frame, app: &App, body: Rect) {
    if body.width < 20 || body.height < 3 {
        return;
    }
    // one cell of margin on either side of the page
    let col = Rect { x: body.x + 1, y: body.y, width: body.width - 2, height: body.height };
    let adding = app.focus == Focus::Path && col.height >= 6;
    let (table, detail, beside) = if Cols::of(body.width) == Cols::Three {
        let rule = col.right() - DETAIL_W - 1;
        ui::column_rule(f, rule, body);
        (Rect { width: rule - col.x, ..col }, Rect { x: rule + 1, width: DETAIL_W, ..col }, true)
    } else {
        // the table takes the rows it needs, the detail the rest and never less than what
        // half the body or seventeen rows give it
        let h = col.height as usize;
        let need = 2 + app.eval.results.len().max(1) + 2;
        let detail_h = h.saturating_sub(need).max((h / 2).min(17)).min(h.saturating_sub(4)) as u16;
        (Rect { height: col.height - detail_h, ..col }, Rect { y: col.bottom() - detail_h, height: detail_h, ..col }, false)
    };
    // the box that adds a file: the last two rows under the table (beside the detail) or
    // under the detail
    let (table, detail, path) = match (adding, beside) {
        (false, _) => (table, detail, None),
        (true, true) => (Rect { height: table.height - 2, ..table }, detail, Some(Rect { y: table.bottom() - 2, height: 2, ..table })),
        (true, false) => (table, Rect { height: detail.height.saturating_sub(2), ..detail }, Some(Rect { y: col.bottom() - 2, height: 2, ..col })),
    };
    draw_table(f, app, table);
    // what the table has no column for in this width, the detail says
    let in_table = |c: EvalCol| table.width >= 12 && plan(&app.eval.results, (table.width - 3) as usize).figures.iter().any(|(col, _, _)| *col == c);
    draw_detail(f, app, detail, beside, in_table(EvalCol::Mac));
    {
        let mut reg = app.regions.borrow_mut();
        reg.pane(table, Focus::Table);
        reg.pane(detail, Focus::Detail);
    }
    if let Some(area) = path {
        let label = vec![Span::styled("Add eval file", fg(Role::Text)), Span::styled(".txt / .jsonl / .json", fg(Role::Muted))];
        let skipped = draw_input(f, label, &app.path_input, true, area, "");
        app.regions.borrow_mut().hit(area, Hit::Input { which: InputBox::Path, x0: area.x + 2, skipped });
    }
}

/// SEAM (`App::tip_text` calls it for `Tip::Column`). What the balloon of a column of
/// the eval table says: (the column's full name, what it measures and on which side, in
/// one or two sentences).
pub fn column_tip(col: EvalCol) -> (&'static str, &'static str) {
    match col {
        EvalCol::Model => ("Model", "The id of the model that was scored. The suite scores every runnable model of the models root."),
        EvalCol::Variant => ("Variant", "How the model ran: FP32 is the float reference, N64-QAT the console's quantised arithmetic. A MoE is also scored at other top-k."),
        EvalCol::Ce => ("Cross-entropy", "Mean cross-entropy over the tokens of the suite's prompts, in nats per token. Lower is better; the lowest N64-QAT row has the mark."),
        EvalCol::ValCe => ("Validation CE", "The training run's own validation cross-entropy, from the manifest: a different and far larger set, shown for scale. This suite does not measure it."),
        EvalCol::Ppl => ("Perplexity", "The exponential of the cross-entropy: as many equally likely next tokens as the model is unsure between."),
        EvalCol::Relu => ("ReLU² active", "Percent of hidden units above zero, averaged over the scored tokens and the layers. On a MoE, over the experts the router picked."),
        EvalCol::N64 => ("N64 tokens per second", "The model's speed on the console, from the manifest of the models root. The suite does not measure it."),
        EvalCol::Rdram => ("RDRAM", "The memory the model needs on the console, in megabytes, from the manifest of the models root."),
        EvalCol::Mac => ("Mac tokens per second", "How fast this run scored on this machine, in tokens per second."),
    }
}

impl App {
    /// The place in the model list of the model the table's cursor row scored: the model
    /// the model actions of this view are about.
    pub(super) fn eval_row_model(&self) -> Option<usize> {
        let r = self.eval.results.get(self.eval.sel)?;
        self.entries.iter().position(|e| e.id == r.model_id)
    }
}

/// The header of a column: (in full, short). The first is the column's name wherever the
/// app names it (`EvalCol::label` is the old header, in capitals).
pub(super) fn head_of(col: EvalCol) -> (&'static str, &'static str) {
    match col {
        EvalCol::Model => ("model", "model"),
        EvalCol::Variant => ("variant", "variant"),
        EvalCol::Ce => ("CE", "CE"),
        EvalCol::ValCe => ("val CE", "val CE"),
        EvalCol::Ppl => ("PPL", "PPL"),
        EvalCol::Relu => ("ReLU² %", "ReLU²%"),
        EvalCol::N64 => ("N64 tok/s", "N64 t/s"),
        EvalCol::Rdram => ("RDRAM MB", "RDRAM"),
        EvalCol::Mac => ("Mac tok/s", "Mac t/s"),
    }
}

/// The seven columns of figures, in table order, and the least width each has when the
/// table is not pressed for room.
const FIGURES: [(EvalCol, usize); 7] = [(EvalCol::Ce, 6), (EvalCol::ValCe, 7), (EvalCol::Ppl, 7), (EvalCol::Relu, 7), (EvalCol::N64, 9), (EvalCol::Rdram, 8), (EvalCol::Mac, 9)];

fn num(x: Option<f64>, d: usize) -> String {
    x.map(|v| format!("{v:.d$}")).unwrap_or_else(|| "-".into())
}

/// A row's figure in a column, as the table prints it.
fn figure(r: &VariantResult, col: EvalCol) -> String {
    match col {
        EvalCol::Ce => format!("{:.4}", r.ce),
        EvalCol::ValCe => num(r.val_ce, 4),
        EvalCol::Ppl => format!("{:.1}", r.ppl),
        EvalCol::Relu => num(r.relu2_active_pct, 2),
        EvalCol::N64 => num(r.n64_tps, 1),
        EvalCol::Rdram => num(r.rdram_mb, 2),
        EvalCol::Mac => format!("{:.0}", r.mac_tps),
        EvalCol::Model | EvalCol::Variant => String::new(),
    }
}

/// Which columns the table shows in `tw` columns of text, and how wide.
struct Plan {
    model_w: usize,
    variant_w: usize,
    /// Blank columns before each column of figures.
    gap: usize,
    /// The columns of figures that are shown: (column, width, header).
    figures: Vec<(EvalCol, usize, &'static str)>,
}

/// The roomiest table that shows the model id whole: as many columns as possible, then the
/// widest gap, then the headers in full. When not even two columns of figures leave the id
/// whole, the id is cut.
fn plan(results: &[VariantResult], tw: usize) -> Plan {
    let model_nat = results.iter().map(|r| r.model_id.width()).max().unwrap_or(0).max(5);
    let variant_nat = results.iter().map(|r| r.variant.width()).max().unwrap_or(0).max(7);
    let width_of = |col: EvalCol, least: usize, head: &str, long: bool| {
        let data = results.iter().map(|r| figure(r, col).width()).max().unwrap_or(0);
        data.max(head.width()).max(if long { least } else { 0 })
    };
    let build = |n: usize, gap: usize, long: bool| -> (usize, Vec<(EvalCol, usize, &'static str)>) {
        let figures: Vec<(EvalCol, usize, &'static str)> = FIGURES[..n]
            .iter()
            .map(|&(col, least)| {
                let head = if long { head_of(col).0 } else { head_of(col).1 };
                (col, width_of(col, least, head, long), head)
            })
            .collect();
        (figures.iter().map(|(_, w, _)| w + gap).sum(), figures)
    };
    // the model, two blanks, the variant, a blank and the mark of the best row
    let rest = |variant_w: usize, figures_w: usize| tw.saturating_sub(2 + variant_w + 2 + figures_w);
    for n in (2..=FIGURES.len()).rev() {
        for (gap, long) in [(3, true), (2, true), (2, false), (1, false)] {
            let (figures_w, figures) = build(n, gap, long);
            if rest(variant_nat, figures_w) >= model_nat {
                // room to spare goes to the variant first (twelve columns), then the model
                let variant_w = if rest(variant_nat.max(12), figures_w) >= model_nat { variant_nat.max(12) } else { variant_nat };
                let model_w = rest(variant_w, figures_w).min(model_nat.max(25));
                return Plan { model_w, variant_w, gap, figures };
            }
        }
    }
    let (figures_w, figures) = build(2, 1, false);
    Plan { model_w: rest(variant_nat, figures_w).max(4), variant_w: variant_nat, gap: 1, figures }
}

fn put(f: &mut Frame, x: u16, y: u16, end: u16, spans: Vec<Span<'static>>) {
    if end > x && y < f.area().bottom() {
        f.render_widget(Paragraph::new(Line::from(spans)), Rect { x, y, width: end - x, height: 1 });
    }
}

fn width(spans: &[Span<'static>]) -> usize {
    spans.iter().map(|s| s.content.width()).sum()
}

/// What the suite scores, for the title row: `4 models in FP32 and N64-QAT, a MoE also at
/// k=2`. From the results when there are some, else from the model list.
fn what_is_scored(app: &App) -> String {
    let results = &app.eval.results;
    let (models, extra) = if results.is_empty() {
        let runnable: Vec<_> = app.entries.iter().filter(|e| e.runnable()).collect();
        (runnable.len(), if runnable.iter().any(|e| e.is_moe()) { ", a MoE also at other top-k".to_string() } else { String::new() })
    } else {
        let mut ids: Vec<&str> = results.iter().map(|r| r.model_id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        let mut ks: Vec<usize> = results.iter().filter(|r| r.variant.contains("k=")).filter_map(|r| r.top_k).collect();
        ks.sort_unstable();
        ks.dedup();
        let ks: Vec<String> = ks.iter().map(|k| format!("k={k}")).collect();
        (ids.len(), if ks.is_empty() { String::new() } else { format!(", a MoE also at {}", ks.join(" and ")) })
    };
    format!("{models} {} in FP32 and N64-QAT{extra}", if models == 1 { "model" } else { "models" })
}

/// The table in its column `col`: title row, header, rows, legend.
fn draw_table(f: &mut Frame, app: &App, col: Rect) {
    let ev = &app.eval;
    if col.width < 12 || col.height == 0 {
        return;
    }
    let focused = app.focus == Focus::Table;
    let tx = col.x + 2;
    let tw = (col.width - 3) as usize;
    let end = tx + tw as u16;

    // the title row: what is scored, and at its right end how far the run is
    let pct = if ev.total > 0 { ev.done as f64 / ev.total as f64 } else { 0.0 };
    let right: Vec<Span<'static>> = if ev.running {
        let mut v = widgets::bar(pct, 10.min(tw / 6));
        v.push(Span::styled(format!(" {:.0} %  ", pct * 100.0), fg(Role::Text)));
        v.push(Span::styled(fit(&ev.label, ev.label.width().min(tw / 3)), fg(Role::Muted)));
        v
    } else if ev.total > 0 {
        vec![Span::styled(format!("{}  {:.0} %", ev.label, pct * 100.0), fg(Role::Muted))]
    } else {
        Vec::new()
    };
    let right_w = width(&right);
    let rows_word = match ev.results.len() {
        0 if ev.running => "running".to_string(),
        0 => "not run".to_string(),
        1 => "1 row".to_string(),
        n => format!("{n} rows"),
    };
    let title_w = (col.width as usize).saturating_sub(1 + if right_w > 0 { right_w + 2 } else { 0 });
    // what is scored, whole: without its second clause where that does not fit, else not at all
    let said = what_is_scored(app);
    let room = title_w.saturating_sub(2 + "Eval suite".width() + 2 + rows_word.width() + 2);
    let said = [said.as_str(), said.split(", ").next().unwrap_or("")].into_iter().find(|s| s.width() <= room).unwrap_or("").to_string();
    let mut meta = vec![Span::styled(rows_word, fg(Role::Muted))];
    if !said.is_empty() {
        meta.push(Span::styled(said, fg(Role::Faint)));
    }
    widgets::title_in(f, col.x, col.y, title_w as u16, "Eval suite", &meta, focused);
    if right_w > 0 && right_w + 14 <= tw {
        put(f, end - right_w as u16, col.y, end, right);
    }
    app.regions.borrow_mut().tip(Rect { x: col.x, y: col.y, width: 14.min(col.width), height: 1 }, Tip::Action(keymap::ID_RUN));
    let mut y = col.y + 1;

    // an error of the run, said once, under the title
    if let Some(e) = &ev.error {
        for l in wrap_words(&[(format!("{} {e}", glyph::REMOVE), fg(Role::Error).add_modifier(Modifier::BOLD))], tw).into_iter().take(2) {
            if y < col.bottom() {
                put(f, tx, y, end, l.spans);
                y += 1;
            }
        }
    }
    if y >= col.bottom() {
        return;
    }

    // the header: every column title is a sort button
    let p = plan(&ev.results, tw);
    let muted = fg(Role::Muted);
    let sorted = fg(Role::Text).add_modifier(Modifier::BOLD);
    let mark_of = |col: EvalCol| match app.eval_sort {
        Some((c, desc)) if c == col => Some(if desc { glyph::DOWN } else { glyph::UP }),
        _ => None,
    };
    {
        let mut reg = app.regions.borrow_mut();
        let mut x = tx;
        for (c, w) in [(EvalCol::Model, p.model_w), (EvalCol::Variant, p.variant_w)] {
            let text = match mark_of(c) {
                Some(m) => format!("{} {m}", head_of(c).0),
                None => head_of(c).0.to_string(),
            };
            put(f, x, y, x + w as u16, vec![Span::styled(fit(&text, text.width().min(w)), if mark_of(c).is_some() { sorted } else { muted })]);
            let r = Rect { x, y, width: w as u16, height: 1 };
            reg.hit(r, Hit::EvalHeader(c));
            reg.tip(r, Tip::Column(c));
            x += w as u16 + 2;
        }
        for &(c, w, head) in &p.figures {
            let slot = p.gap + w;
            // the mark after the name, a blank apart where the slot has the room
            let text = match mark_of(c) {
                Some(m) if head.width() + 2 < slot => format!("{head} {m}"),
                Some(m) => format!("{head}{m}"),
                None => head.to_string(),
            };
            put(f, x, y, x + slot as u16, vec![Span::styled(rfit(&text, slot), if mark_of(c).is_some() { sorted } else { muted })]);
            let r = Rect { x: x + 1, y, width: (slot - 1) as u16, height: 1 };
            reg.hit(r, Hit::EvalHeader(c));
            reg.tip(r, Tip::Column(c));
            x += slot as u16;
        }
    }
    y += 1;

    // the rows, and under them the legend when there is a row to spare
    let order = app.eval_order();
    let left = col.bottom().saturating_sub(y) as usize;
    let legend = !order.is_empty() && left > order.len().min(3);
    let rows = left - usize::from(legend);
    if order.is_empty() {
        if rows > 0 {
            let words = if ev.running { "The first row appears when its model has been scored." } else { "Press Run eval to score every model." };
            put(f, tx, y, end, vec![Span::styled(words, fg(Role::Faint))]);
        }
        return;
    }
    let shown = rows.min(order.len());
    let sel_pos = order.iter().position(|&i| i == ev.sel).unwrap_or(0);
    let first = if shown > 0 && sel_pos >= shown { sel_pos + 1 - shown } else { 0 };
    let best = ev.results.iter().filter(|r| r.quant != "FP32").map(|r| r.ce).fold(f64::INFINITY, f64::min);
    let area = Rect { x: col.x, y, width: col.width, height: shown as u16 };
    app.regions.borrow_mut().scroll(area, Scroll::EvalTable);
    let row_model = app.eval_row_model();
    for (line, &i) in order.iter().skip(first).take(shown).enumerate() {
        let r = &ev.results[i];
        let ry = y + line as u16;
        let sel = i == ev.sel;
        let bg = match (sel, focused) {
            (true, true) => Role::Sel,
            (true, false) => Role::Raised,
            _ => Role::Surface,
        };
        let plain = |role: Role| -> Style { on(role, bg) };
        let strong = |role: Role| -> Style { if sel { on(role, bg).add_modifier(Modifier::BOLD) } else { on(role, bg) } };
        let row = Rect { x: col.x, y: ry, width: col.width, height: 1 };
        if sel {
            put(f, col.x, ry, col.right(), vec![Span::styled(" ".repeat(col.width as usize), plain(Role::Text))]);
            put(f, col.x, ry, col.right(), vec![Span::styled(glyph::CARET, on(Role::Focus, bg).add_modifier(Modifier::BOLD))]);
        }
        let is_best = r.quant != "FP32" && r.ce == best;
        let mut spans = vec![
            Span::styled(fit(&r.model_id, p.model_w), strong(Role::Text)),
            Span::styled("  ", plain(Role::Text)),
            Span::styled(fit(&r.variant, p.variant_w), plain(if r.quant == "FP32" { Role::Fp32 } else { Role::N64 })),
            Span::styled(if is_best { format!(" {}", glyph::BEST) } else { "  ".to_string() }, plain(Role::Good)),
        ];
        for &(c, w, _) in &p.figures {
            let style = match c {
                EvalCol::Ce if is_best => plain(Role::Text).add_modifier(Modifier::BOLD),
                // the training run's own validation CE, for scale: a different, far larger set
                EvalCol::ValCe | EvalCol::Mac => plain(Role::Muted),
                EvalCol::N64 | EvalCol::Rdram => plain(Role::N64),
                _ => plain(Role::Text),
            };
            spans.push(Span::styled(rfit(&figure(r, c), p.gap + w), style));
        }
        put(f, tx, ry, end, spans);
        let mut reg = app.regions.borrow_mut();
        if sel && row_model == Some(app.sel) {
            // where the model actions of the row's model open (Space)
            reg.hit(row, Hit::Model(app.sel));
        }
        reg.hit(row, Hit::EvalRow(i));
        reg.tip(row, Tip::Text(format!("{}, {}\n{} tokens scored over {} prompts in {:.1} s", r.display_name, r.variant, r.tokens_scored, r.prompts.len(), r.seconds)));
    }
    widgets::scrollbar(f, app, col.right() - 1, y, shown as u16, order.len(), shown, first, Scroll::EvalTable);
    if legend {
        let ly = y + shown as u16;
        let mut spans = vec![Span::styled(glyph::BEST, fg(Role::Good)), Span::styled(" lowest CE on the N64", fg(Role::Faint))];
        let more = [Span::styled("    val CE", fg(Role::Muted)), Span::styled(" is the training run's own validation set, shown for scale", fg(Role::Faint))];
        if width(&spans) + width(&more) <= tw {
            spans.extend(more);
        }
        put(f, tx, ly, end, spans);
    }
}

/// A row of the detail's figures: a muted label and its value against the right edge.
fn figure_row(label: &str, value: String, role: Role, w: usize, tip: Option<EvalCol>) -> (Line<'static>, Option<EvalCol>) {
    let room = w.saturating_sub(value.width() + 1);
    let label = fit(label, room);
    (Line::from(vec![Span::styled(label, fg(Role::Muted)), Span::styled(rfit(&value, w.saturating_sub(room)), fg(role))]), tip)
}

/// The figures of a row, `w` columns wide: its CE prompt by prompt, then what the table
/// has in its last columns (which a narrow table drops). Each line with the column whose
/// balloon explains it.
fn figure_lines(r: &VariantResult, w: usize, mac_in_table: bool) -> Vec<(Line<'static>, Option<EvalCol>)> {
    let mut v = vec![(Line::from(Span::styled("CE by prompt", fg(Role::Muted))), Some(EvalCol::Ce))];
    for p in &r.prompts {
        let value = format!("{:.3}", p.ce);
        let room = w.saturating_sub(2 + value.width() + 1);
        v.push((Line::from(vec![Span::styled(format!("  {}", fit(&p.id, room)), fg(Role::Text)), Span::styled(rfit(&value, w.saturating_sub(2 + room)), fg(Role::Text))]), None));
    }
    if r.prompts.is_empty() {
        v.push((Line::from(Span::styled("  no prompt was scored", fg(Role::Faint))), None));
    }
    v.push((Line::default(), None));
    if let Some(x) = r.val_ce {
        v.push(figure_row("training val CE", format!("{x:.4}"), Role::Text, w, Some(EvalCol::ValCe)));
    }
    if let Some(x) = r.relu2_active_pct {
        v.push(figure_row("ReLU² active", format!("{x:.2} %"), Role::Text, w, Some(EvalCol::Relu)));
    }
    if let Some(x) = r.block_active_pct {
        v.push(figure_row("blocks active", format!("{x:.1} %"), Role::Text, w, None));
    }
    if let Some(x) = r.n64_tps {
        v.push(figure_row("speed on N64", format!("{x:.1} tok/s"), Role::N64, w, Some(EvalCol::N64)));
    }
    if let Some(x) = r.rdram_mb {
        v.push(figure_row("RDRAM", format!("{x:.2} MB"), Role::N64, w, Some(EvalCol::Rdram)));
    }
    // the speed on this machine has a column of the table from 120 columns; where the
    // table had to drop it, it is here
    if !mac_in_table {
        v.push(figure_row("speed here", format!("{:.0} tok/s Mac", r.mac_tps), Role::Text, w, Some(EvalCol::Mac)));
    }
    v
}

/// A heading of the bars: its name, and a note against the right edge when it fits (on the
/// next line when it does not).
fn bars_heading(name: String, note: String, w: usize) -> Vec<Line<'static>> {
    if name.width() + 3 + note.width() <= w {
        let pad = w - name.width() - note.width();
        vec![Line::from(vec![Span::styled(name, fg(Role::Muted)), Span::styled(" ".repeat(pad), fg(Role::Text)), Span::styled(note, fg(Role::Faint))])]
    } else {
        let mut v = vec![Line::from(Span::styled(name, fg(Role::Muted)))];
        v.extend(wrap_words(&[(note, fg(Role::Faint))], w.max(1)));
        v
    }
}

/// The bars of a row, `w` columns wide: the load of each expert of a MoE, then the active
/// ReLU² units of each layer.
fn bar_lines(r: &VariantResult, w: usize) -> Vec<Line<'static>> {
    let mut v: Vec<Line<'static>> = Vec::new();
    // two blanks, a name of four, the bar, three blanks and a figure of six
    let bw = w.saturating_sub(2 + 4 + 9).min(48);
    let bar_row = |name: String, frac: f64, pct: f64| {
        let mut spans = vec![Span::styled(format!("  {name:<4}"), fg(Role::Muted))];
        spans.extend(widgets::bar(frac, bw));
        spans.push(Span::styled(format!("   {pct:>4.1} %"), fg(Role::Text)));
        Line::from(spans)
    };
    if let Some(load) = &r.expert_load {
        let total: u64 = load.iter().sum::<u64>().max(1);
        let max = load.iter().copied().max().unwrap_or(1).max(1);
        let note = format!("per-layer share {} % to {} %, uniform {:.1} %", num(r.expert_share_min.map(|x| x * 100.0), 1), num(r.expert_share_max.map(|x| x * 100.0), 1), 100.0 / load.len().max(1) as f64);
        v.extend(bars_heading(format!("Expert load, top-{}", r.top_k.unwrap_or(0)), note, w));
        for (e, &c) in load.iter().enumerate() {
            v.push(bar_row(format!("E{e}"), c as f64 / max as f64, 100.0 * c as f64 / total as f64));
        }
    }
    // per-layer ReLU² for every architecture: on a MoE, over the experts the router picked
    if r.relu2_active_pct.is_some() {
        if !v.is_empty() {
            v.push(Line::default());
        }
        let note = if r.expert_load.is_some() { "units of the picked experts above zero" } else { "ternary and main hidden units above zero" };
        v.extend(bars_heading("ReLU² active neurons by layer".to_string(), note.to_string(), w));
        for (i, a) in r.relu2_active_pct_by_layer.iter().enumerate() {
            if let Some(a) = a {
                v.push(bar_row(format!("L{i}"), a / 100.0, *a));
            }
        }
    }
    v
}

/// The detail of the cursor row in its column `col`. Under the table it starts with a
/// header rule and has its figures left of an inner rule and its bars right of it (one
/// column below 100 columns); `beside` the table it starts with a title row and is one
/// column. It scrolls as a whole.
fn draw_detail(f: &mut Frame, app: &App, col: Rect, beside: bool, mac_in_table: bool) {
    let ev = &app.eval;
    if col.width < 12 || col.height == 0 {
        return;
    }
    let focused = app.focus == Focus::Detail;
    let sel: Option<&VariantResult> = ev.results.get(ev.sel);
    let tx = col.x + 2;
    let tw = (col.width - 3) as usize;
    let end = tx + tw as u16;
    let split = !beside && col.width >= 98 && sel.is_some();
    let meta: Vec<Span<'static>> = match sel {
        Some(r) => vec![Span::styled(r.model_id.clone(), fg(Role::Text)), Span::styled(r.variant.clone(), fg(if r.quant == "FP32" { Role::Fp32 } else { Role::N64 }))],
        None => Vec::new(),
    };
    if beside {
        widgets::title_in(f, col.x, col.y, col.width - 1, "Detail", &meta, focused);
    } else {
        let order = app.eval_order();
        let place = match order.iter().position(|&i| i == ev.sel) {
            Some(p) if sel.is_some() => vec![Span::styled(format!("row {} of {}", p + 1, order.len()), fg(Role::Muted))],
            _ => Vec::new(),
        };
        widgets::header(f, col.x, col.y, col.width, "Detail", &meta, &place, focused);
        if split {
            // the inner rule starts on the header rule
            let x = col.x + INNER_RULE;
            let on_rule = f.buffer_mut().cell((x, col.y)).map(|c| c.symbol() == glyph::RULE).unwrap_or(false);
            if on_rule {
                put(f, x, col.y, x + 1, vec![Span::styled("┬", fg(Role::Rule))]);
            }
        }
    }
    let rows = Rect { x: col.x, y: col.y + 1, width: col.width, height: col.height - 1 };
    if rows.height == 0 {
        return;
    }
    let Some(r) = sel else {
        put(f, tx, rows.y, end, vec![Span::styled("The figures of the cursor row appear here.", fg(Role::Faint))]);
        return;
    };
    let h = rows.height as usize;
    let (total, scroll, max_scroll);
    if split {
        let rule_x = col.x + INNER_RULE;
        let left = figure_lines(r, FIGURES_W, mac_in_table);
        // right of the inner rule: its caret column, a blank, the bars
        let rx = rule_x + 3;
        let right = bar_lines(r, (end.saturating_sub(rx)) as usize);
        total = left.len().max(right.len());
        max_scroll = total.saturating_sub(h);
        scroll = app.eval_detail_scroll.min(max_scroll);
        let mut reg = app.regions.borrow_mut();
        for line in 0..h {
            let y = rows.y + line as u16;
            put(f, rule_x, y, rule_x + 1, vec![Span::styled(glyph::VRULE, fg(Role::Rule))]);
            if let Some((l, tip)) = left.get(scroll + line) {
                put(f, tx, y, tx + FIGURES_W as u16, l.spans.clone());
                if let Some(c) = tip {
                    reg.tip(Rect { x: tx, y, width: FIGURES_W as u16, height: 1 }, Tip::Column(*c));
                }
            }
            if let Some(l) = right.get(scroll + line) {
                put(f, rx, y, end, l.spans.clone());
            }
        }
    } else {
        let mut lines = figure_lines(r, tw.min(40), mac_in_table);
        lines.push((Line::default(), None));
        lines.extend(bar_lines(r, tw).into_iter().map(|l| (l, None)));
        total = lines.len();
        max_scroll = total.saturating_sub(h);
        scroll = app.eval_detail_scroll.min(max_scroll);
        let mut reg = app.regions.borrow_mut();
        for (line, (l, tip)) in lines.iter().skip(scroll).take(h).enumerate() {
            let y = rows.y + line as u16;
            put(f, tx, y, end, l.spans.clone());
            if let Some(c) = tip {
                reg.tip(Rect { x: tx, y, width: tw.min(40) as u16, height: 1 }, Tip::Column(*c));
            }
        }
    }
    app.regions.borrow_mut().scroll(rows, Scroll::EvalDetail(max_scroll));
    widgets::scrollbar(f, app, col.right() - 1, rows.y, rows.height, total, h, scroll, Scroll::EvalDetail(max_scroll));
}
