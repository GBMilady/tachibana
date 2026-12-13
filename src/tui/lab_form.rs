//! The widgets of the lab's argument form: a row per field (its name, its value, its kind in
//! words), the foot that says what the selected field is and how it is edited, and the edit
//! box. The form itself is the library's (`tachibana::ops::form`): the tree of fields built
//! from an op's JSON Schema, what a field shows, how a one-line list is typed, the
//! arguments a form sends, the form file. The same tree is what `describe {what: ["form"]}`
//! returns to a front end elsewhere. `lab.rs` moves the cursor and passes the keys on.

use super::lab::{strong, window, Editing, FORM, OPS};
use super::lab_render::cursor_row;
use super::mouse::{Hit, InputBox, LabHit, Scroll, Tip};
use super::theme::{fg, Role};
use super::ui::{self, fit, sp};
use super::{glyph, widgets, App, Cols, Focus};
use ratatui::layout::Rect;
use ratatui::text::Line;
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use tachibana::ops::OpKind;
use unicode_width::UnicodeWidthStr;

pub use tachibana::ops::form::{Form, Kind, Node, Row};
#[cfg(test)]
pub use tachibana::ops::form::{parse_file, parse_numbers, type_names, union_of, validate, FORM_SCHEMA};

/// How a form row is edited, for the form's foot.
fn row_keys(n: &Node) -> String {
    if n.kind == Kind::Raw {
        "Enter types JSON. Del clears it.".into()
    } else if n.kind == Kind::Path {
        "Enter types a path, Tab completes it, b browses. Del clears it.".into()
    } else if n.number_items().is_some() {
        "Enter: one line, as -2, 0, 2 or -4..4 step 2. Space shows the items.".into()
    } else if n.choice_items().is_some() {
        "Enter steps through: all, then each alone. ← steps back.".into()
    } else if n.sum_items().is_some() {
        // the terms a sum is made of: the alternatives of its item, as the field tree names them
        let names: Vec<String> = n.to_json()["item"]["alternatives"].as_array().into_iter().flatten().filter_map(|a| a["value"].as_str().map(String::from)).collect();
        format!("Enter types a - b + c, as {0}:5 - {0}:9 + 2*{0}:12. Terms: {1}.", names.first().cloned().unwrap_or_default(), names.join(", "))
    } else if n.is_union() {
        "The first field chooses the shape. Space folds it.".into()
    } else {
        match n.kind {
            Kind::Str => "Enter types the text. Del clears it.",
            Kind::Int | Kind::Num => "Enter types a number. Del clears it.",
            Kind::Bool => "Enter switches it. Del puts the default back.",
            Kind::Enum => "Enter steps through the choices, ← back. Del puts the default back.",
            Kind::Model => "Enter picks a model. Del clears it.",
            Kind::Models => "Enter picks models. Del clears them.",
            Kind::Array => "+ adds an item, Del removes the selected one. Space folds it.",
            _ => "Space folds it.",
        }
        .into()
    }
}

/// What a form row shows as its value, and the role it is shown in.
fn row_value(n: &Node) -> (String, Role, bool) {
    let shown = n.shown();
    if n.is_group() {
        // a group that holds nothing has nothing to fold
        if n.children.is_empty() {
            return (shown, Role::Muted, false);
        }
        return (format!("{} {shown}", if n.open { glyph::DOWN } else { glyph::CARET }), if n.touched() { Role::Text } else { Role::Muted }, false);
    }
    // an optional field that is not set and has no default sends nothing
    let silent = !n.set && !n.required && n.to_json().get("default").is_none();
    if shown.is_empty() || (silent && matches!(n.kind, Kind::Enum | Kind::Bool)) {
        return if n.required { ("required".into(), Role::Text, false) } else { ("-".into(), Role::Faint, false) };
    }
    (shown.replace('\n', glyph::NEWLINE), if n.set { Role::Text } else { Role::Faint }, n.set)
}

/// The edit line of a text box: the text on the raised surface, scrolled so that the cursor
/// stays in view, with the terminal's cursor on it. Records the box for the mouse.
pub(super) fn draw_edit(f: &mut Frame, app: &App, row: Rect) {
    if row.width < 2 || row.height == 0 {
        return;
    }
    let skipped = widgets::text_row(f, &app.lab.edit, true, row, "", Role::Raised);
    app.regions.borrow_mut().hit(row, Hit::Input { which: InputBox::Lab, x0: row.x, skipped });
}

/// The form in its column: the title, a row per field, and the foot.
pub(super) fn draw(f: &mut Frame, app: &App, col: Rect) {
    let lab = &app.lab;
    let focused = matches!(app.focus, Focus::LabForm | Focus::LabEdit);
    let kind = lab.op().map(|o| if o.kind == OpKind::Job { "runs as a job" } else { "returns at once" }).unwrap_or("");
    widgets::title_in(f, col.x, col.y, col.width.saturating_sub(1), "Arguments", &[sp(lab.form.op.clone(), fg(Role::Text)), sp(kind, fg(Role::Muted))], focused);
    let (tx, w) = (col.x + 2, col.width.saturating_sub(3) as usize);
    let rows = lab.form.rows();
    let sel = lab.form_sel.min(rows.len().saturating_sub(1));
    let mut cursor = None;
    let bar;
    {
        let mut reg = app.regions.borrow_mut();
        reg.pane(col, Focus::LabForm);
        reg.hit(col, Hit::Lab(LabHit::Pane(FORM)));
        if let Some(op) = lab.op() {
            // below 100 columns the browser is a popup, and the op's name in the title is
            // the mouse's way to it; at every width the title says what the op is
            if app.layout.cols == Cols::TwoNarrow {
                let name = Rect { x: (col.x + 13).min(col.right()), y: col.y, width: (op.name.width() as u16).min(col.right().saturating_sub(col.x + 13)), height: 1 };
                reg.hit(name, Hit::Lab(LabHit::Pane(OPS)));
            }
            reg.tip(Rect { height: 1, ..col }, Tip::Op(op.name));
        }
        if col.height < 3 || w < 8 {
            return;
        }
        let inner = Rect { y: col.y + 1, height: col.height - 1, ..col };
        // the box holds a field, a path of a form or result file, or a site; a model typed
        // into the picker is edited inside the picker
        let editing = app.focus == Focus::LabEdit && lab.editing.is_some() && lab.editing != Some(Editing::PickText);
        // the foot: the edit box while typing; else what the op does while the form does
        // not have the keyboard (an op is being chosen), and with it what the selected
        // field is and how it is edited
        let node = rows.get(sel).and_then(|r| lab.form.node(&r.path));
        let name = rows.get(sel).map(|r| lab.form.name(&r.path)).unwrap_or_default();
        let whole = |r: &Row| r.path.is_empty();
        let of_op = !focused || rows.get(sel).map(whole).unwrap_or(true);
        let desc = if of_op { lab.op().map(|o| o.summary.to_string()).unwrap_or_default() } else { node.map(|n| n.description()).unwrap_or_default() };
        let how = if focused { node.map(row_keys).unwrap_or_default() } else { String::new() };
        let mut about = if desc.is_empty() { Vec::new() } else { ui::wrap_words(&[(desc, fg(Role::Text))], w) };
        let how = if how.is_empty() { Vec::new() } else { ui::wrap_words(&[(how, fg(Role::Muted))], w) };
        // how the row is edited always shows; what it is takes the lines that are left,
        // and what does not fit is in the balloon of the row
        let most: usize = if inner.height < 14 { 2 } else if inner.height < 24 { 3 } else { 5 };
        let room = most.saturating_sub(how.len()).max(1);
        if about.len() > room {
            about.truncate(room);
            if let Some(last) = about.last_mut() {
                let text: String = last.spans.iter().map(|s| s.content.as_ref()).collect();
                let mut kept = String::new();
                for c in text.chars() {
                    if kept.width() + unicode_width::UnicodeWidthChar::width(c).unwrap_or(0) + 1 > w {
                        break;
                    }
                    kept.push(c);
                }
                *last = Line::from(sp(format!("{}{}", kept.trim_end(), glyph::ELLIPSIS), fg(Role::Text)));
            }
        }
        about.extend(how);
        about.truncate(most.max(1));
        let bottom_h = (if editing { 3 } else { about.len().max(1) as u16 + 1 }).min(inner.height.saturating_sub(1));
        let list = Rect { height: inner.height - bottom_h, ..inner };
        let bottom = Rect { y: inner.y + list.height, height: bottom_h, ..inner };
        reg.scroll(list, Scroll::Lab(FORM));
        let h = list.height as usize;
        let first = window(sel, rows.len(), h);
        // one key column for the rows on screen: a child is indented under its group
        let key_of = |row: &Row, n: &Node| format!("{}{}{}", " ".repeat(row.depth.saturating_sub(1) * 2), n.key, if n.required && row.depth > 0 { "*" } else { "" });
        let on_screen: Vec<(usize, &Row, &Node)> = rows.iter().enumerate().skip(first).take(h).filter_map(|(i, r)| lab.form.node(&r.path).map(|n| (i, r, n))).collect();
        let kw = on_screen.iter().map(|(_, r, n)| key_of(r, n).width()).max().unwrap_or(0).min((w * 2 / 5).max(8));
        let mut lines = Vec::new();
        for (i, row, n) in &on_screen {
            let key = key_of(row, n);
            let tag = n.tag();
            // the kind of the field at the right edge, where the row has room for it
            let tag_w = if w >= kw + 2 + 6 + 1 + tag.width() { tag.width() } else { 0 };
            let vw = w.saturating_sub(kw + 2 + if tag_w > 0 { tag_w + 1 } else { 0 });
            let (value, role, bold) = row_value(n);
            let here = *i == sel;
            let value_style = if bold || here { strong(role) } else { fg(role) };
            let mut spans = vec![sp(format!("{:<kw$}  ", fit(&key, key.width().min(kw))), if here { strong(Role::Text) } else { fg(Role::Muted) }), sp(format!("{:<vw$}", fit(&value, value.width().min(vw))), value_style)];
            if tag_w > 0 {
                spans.push(sp(format!(" {tag}"), fg(Role::Faint)));
            }
            lines.push(Line::from(spans));
            let y = list.y + (*i - first) as u16;
            let r = Rect { y, height: 1, ..list };
            reg.hit(r, Hit::Lab(LabHit::Field(*i)));
            // the balloon: what the field is, whole, and its value, whole
            let mut tip = vec![format!("{}  ({tag})", lab.form.name(&row.path))];
            let d = if whole(row) { lab.op().map(|o| o.summary.to_string()).unwrap_or_default() } else { n.description() };
            if !d.is_empty() {
                tip.push(d);
            }
            let shown = n.shown();
            if !shown.is_empty() && !n.is_group() {
                tip.push(format!("now  {}", shown.replace('\n', glyph::NEWLINE)));
            }
            reg.tip(r, Tip::Text(tip.join("\n")));
            if here {
                cursor = Some(y);
            }
        }
        f.render_widget(Paragraph::new(lines), Rect { x: tx, width: w as u16, ..list });
        bar = (list, rows.len(), h, first);
        // the foot, under its rule
        if bottom.height > 0 {
            f.render_widget(Paragraph::new(sp("─".repeat(col.width as usize), fg(Role::Rule))), Rect { height: 1, ..bottom });
        }
        if editing && bottom.height >= 3 {
            let label = match lab.editing {
                Some(Editing::Save) => "save the form as".to_string(),
                Some(Editing::Load) => "load a form from".to_string(),
                Some(Editing::Open) => "open a result file or job directory".to_string(),
                Some(Editing::Site) => "add a site of the same store (its own PCA)".to_string(),
                _ => name,
            };
            f.render_widget(Paragraph::new(sp(fit(&label, w), fg(Role::Muted))), Rect { x: tx, y: bottom.y + 1, width: w as u16, height: 1 });
        } else if bottom.height > 1 {
            f.render_widget(Paragraph::new(about), Rect { x: tx, y: bottom.y + 1, width: w as u16, height: bottom.height - 1 });
        }
        drop(reg);
        if editing && bottom.height >= 3 {
            draw_edit(f, app, Rect { x: tx, y: bottom.y + 2, width: w as u16, height: 1 });
        }
    }
    let (list, total, visible, first) = bar;
    widgets::scrollbar(f, app, col.right() - 1, list.y, list.height, total, visible, first, Scroll::Lab(FORM));
    if let Some(y) = cursor {
        cursor_row(f, col, y, focused);
    }
}
