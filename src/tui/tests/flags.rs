//! Flags: the keys and markers, the flag dialog, pairs, the ledger.

use super::support::*;

#[test]
fn flag_keys_and_the_click_marker_write_records() {
    let mut a = chat_app();
    assert_ledger_is_temp(&a);
    // the ledger's count is a row of the Session section, which starts folded
    a.chat.collapsed[crate::tui::chat_view::SEC_SESSION] = false;
    // nothing to flag yet: no record, no directory
    fkey(&mut a, 5);
    assert!(!a.flag.dir.exists() && a.flag.count == 0, "{}", a.status);
    say(&mut a, "hello there");
    let seed = a.chat.conv.turns[0].stats.seed;

    // F5 in the message box: the last reply, good
    assert_eq!(a.focus, Focus::Prompt);
    fkey(&mut a, 5);
    let recs = flags(&a);
    assert_eq!(recs.len(), 1, "{}", a.status);
    let r = &recs[0];
    assert_eq!((r.kind.as_str(), r.scope, r.verdict.label, r.source.as_str()), ("chat", Some(Scope::Reply), Label::Good, "tui"));
    let t = &r.turns[0];
    assert_eq!((t.index, t.user.as_str(), t.stats.seed), (0, "hello there", seed));
    assert_eq!(t.raw, a.chat.conv.turns[0].raw);
    assert!(!t.tokens.is_empty() && t.tokens.len() == t.stats.generated);
    assert_eq!(a.tok.encode(&t.prompt, true, false), t.prompt_ids);
    let run = t.run.as_ref().expect("run settings");
    assert_eq!(run.model_id, a.selected().unwrap().id);
    assert_eq!((run.quant.as_str(), run.temperature, run.top_p), (a.quant().label(), a.temperature, a.top_p));
    assert_eq!(run.weights_sha256.as_ref().map(|h| h.len()), Some(64), "the weights hash is filled in when flagging");
    assert_eq!(run.tokenizer_sha256.as_ref().map(|h| h.len()), Some(64));
    assert!(t.memory_before.is_some() && t.memory_after.is_some() && t.reward.is_some());
    assert_eq!(a.flag.count, 1);
    let s = screen(&mut a, W, H);
    assert!(s.contains("+ good  - bad    flagged good"), "{s}");
    assert!(chat_view::side_rows(&mut a).iter().any(|r| r.label == "flags" && r.value == "1 in the ledger, here 1 good, 0 bad"));
    assert!(a.status.contains("flagged good (reply, 1 turn)") && a.status.contains("flags.jsonl"), "{}", a.status);

    // in the message box g and b are text; in key mode b flags the last reply bad
    type_text(&mut a, "gb");
    assert_eq!((a.chat.input.text.as_str(), flags(&a).len()), ("gb", 1));
    ctrl(&mut a, 'u');
    key(&mut a, KeyCode::Esc);
    assert_eq!(a.focus, Focus::Normal);
    key(&mut a, KeyCode::Char('b'));
    let recs = flags(&a);
    assert_eq!((recs.len(), recs[1].verdict.label), (2, Label::Bad));
    assert_eq!(a.flag_marks().get(&0), Some(&Mark::Bad));
    assert!(screen(&mut a, W, H).contains("flagged bad"));
    fkey(&mut a, 6);
    assert_eq!(flags(&a).len(), 3, "F6 works in key mode too");

    // a second turn; the marker on the first turn's stats line flags that turn
    key(&mut a, KeyCode::Char('i'));
    say(&mut a, "and again");
    assert_eq!(a.chat.conv.turns.len(), 2);
    click(&mut a, &Hit::FlagTurn { turn: 0, good: true });
    let recs = flags(&a);
    assert_eq!(recs.len(), 4, "{}", a.status);
    assert_eq!((recs[3].turns[0].index, recs[3].verdict.label, recs[3].turns.len()), (0, Label::Good, 1));
    click(&mut a, &Hit::FlagTurn { turn: 1, good: false });
    let recs = flags(&a);
    assert_eq!((recs.len(), recs[4].turns[0].index, recs[4].verdict.label), (5, 1, Label::Bad));
    assert_eq!(recs[4].turns[0].user, "and again");
    assert!(chat_view::side_rows(&mut a).iter().any(|r| r.label == "flags" && r.value == "5 in the ledger, here 1 good, 1 bad"));

    // a reply in flight cannot be flagged
    if open_turn(&mut a, false) {
        fkey(&mut a, 5);
        assert_eq!(flags(&a).len(), 5, "{}", a.status);
        a.chat_stop();
    }
    // the menu lists the actions, and they come from the key table
    let items = a.menu_items();
    for label in ["Flag good", "Flag bad", "Flag with a note…", "Export training files"] {
        assert!(items.iter().any(|i| i.label == label), "menu entry {label}");
    }
    assert!(a.help_rows().iter().any(|(k, h)| *k == "F7" && h.contains("flag dialog")));
    let _ = std::fs::remove_dir_all(&a.flag.dir);
}

#[test]
fn flag_dialog_scopes_tags_correction_and_ledger() {
    let mut a = long_chat_app();
    assert_ledger_is_temp(&a);
    // the last prompt as the model was fed it: `chat_state {include: ["last_prompt"]}`
    let session = a.chat_session_id().expect("the chat has a session");
    let fed = a.client.call(None, "chat_state", json!({"session_id": session, "include": ["last_prompt"]})).unwrap()["last_prompt"]["text"].as_str().unwrap().to_string();
    let in_prompt: Vec<usize> = (0..10).filter(|&i| fed.contains(&format!("uniq{i:02}q"))).collect();
    assert!(in_prompt.len() >= 2 && in_prompt.len() < 10, "{in_prompt:?}");

    // F7 opens the dialog on the last reply; keys do not reach the message box
    fkey(&mut a, 7);
    assert!(a.flag.dialog.is_some());
    let s = screen(&mut a, W, H);
    assert!(s.contains("┌─ Flag ─") && s.contains("▸ scope      ● reply  ○ window  ○ conversation") && s.contains("Ctrl-S  Save flag") && s.contains(&a.flag.dir.display().to_string()[..20]), "{s}");
    // window scope, good, saved with Ctrl-S
    key(&mut a, KeyCode::Right);
    assert_eq!(a.flag.dialog.as_ref().unwrap().scope, Scope::Window);
    key(&mut a, KeyCode::Char('g'));
    ctrl(&mut a, 's');
    assert!(a.flag.dialog.is_none(), "{}", a.status);
    let recs = flags(&a);
    assert_eq!((recs.len(), recs[0].scope, recs[0].verdict.label), (1, Some(Scope::Window), Label::Good));
    assert_eq!(recs[0].turns.iter().map(|t| t.index).collect::<Vec<_>>(), in_prompt, "the window is what the last prompt held");
    assert!(recs[0].system_turn.as_deref().unwrap_or("").contains("[U:"));
    assert!(a.chat.input.text.is_empty());

    // conversation scope with tags and a note, typed in the dialog, saved from the row
    key(&mut a, KeyCode::Esc);
    key(&mut a, KeyCode::Char('f'));
    assert!(a.flag.dialog.is_some(), "f opens the dialog in key mode");
    key(&mut a, KeyCode::Char('c'));
    for _ in 0..R_TAGS {
        key(&mut a, KeyCode::Down);
    }
    key(&mut a, KeyCode::Enter);
    type_text(&mut a, "off_voice, loop");
    key(&mut a, KeyCode::Down);
    key(&mut a, KeyCode::Enter);
    type_text(&mut a, "drifts after turn 4");
    key(&mut a, KeyCode::Enter);
    key(&mut a, KeyCode::Right); // the rating row is next: not selected, so nothing changes
    for _ in 0..4 {
        key(&mut a, KeyCode::Down);
    }
    assert!(screen(&mut a, W, H).contains("▸ Ctrl-S  Save flag"));
    key(&mut a, KeyCode::Enter);
    assert!(a.flag.dialog.is_none(), "{}", a.status);
    let recs = flags(&a);
    let r = &recs[1];
    assert_eq!((r.scope, r.verdict.label, r.turns.len()), (Some(Scope::Conversation), Label::Bad, 10));
    assert_eq!(r.verdict.tags, vec!["off_voice".to_string(), "loop".to_string()]);
    assert_eq!(r.verdict.note.as_deref(), Some("drifts after turn 4"));
    assert!(r.session.is_some());
    assert_eq!(r.turns.iter().filter(|t| t.in_context).map(|t| t.index).collect::<Vec<_>>(), in_prompt);
    assert!(screen(&mut a, W, H).contains("flagged bad"));

    // by mouse: the scope row cycles, the turn row steps back, a corrected reply is typed
    fkey(&mut a, 7);
    click(&mut a, &Hit::FlagRow(R_SCOPE));
    assert_eq!(a.flag.dialog.as_ref().unwrap().scope, Scope::Window);
    right_click(&mut a, &Hit::FlagRow(R_SCOPE));
    assert_eq!(a.flag.dialog.as_ref().unwrap().scope, Scope::Reply);
    click(&mut a, &Hit::FlagRow(R_LABEL));
    click(&mut a, &Hit::FlagRow(R_LABEL));
    assert_eq!(a.flag.dialog.as_ref().unwrap().label, Label::Bad);
    click(&mut a, &Hit::FlagRow(R_CORRECTED));
    type_text(&mut a, "<mood:idle>the wired, mostly.");
    ctrl(&mut a, 's');
    let recs = flags(&a);
    let r = &recs[2];
    assert_eq!((r.scope, r.turns.len(), r.turns[0].index), (Some(Scope::Reply), 1, 9));
    assert_eq!(r.verdict.corrected_reply.as_deref(), Some("<mood:idle>the wired, mostly."));
    let d = flag::export::derive(&recs[2..], None);
    assert_eq!(d.pairs.len(), 1);
    assert_eq!((d.pairs[0].chosen.as_str(), d.pairs[0].source.as_str()), ("<mood:idle>the wired, mostly.<|end|>", "correction"));
    assert_eq!(d.pairs[0].rejected, format!("{}<|end|>", a.chat.conv.turns[9].raw));

    // the ledger can be moved (to another temp dir); Cancel and a click outside close
    let first = a.flag.dir.clone();
    let other = scratch(std::env::temp_dir().join(format!("tachibana-flags-moved-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&other);
    fkey(&mut a, 7);
    click(&mut a, &Hit::FlagRow(R_LEDGER));
    ctrl(&mut a, 'u');
    type_text(&mut a, &other.display().to_string());
    key(&mut a, KeyCode::Enter);
    assert_eq!((a.flag.dir.clone(), a.flag.count), (other.clone(), 0));
    click(&mut a, &Hit::FlagRow(R_CANCEL));
    assert!(a.flag.dialog.is_none());
    fkey(&mut a, 5);
    assert_eq!((flags(&a).len(), Ledger::at(&first).count()), (1, 3), "the next flag goes to the new ledger");
    a.chat.collapsed[crate::tui::chat_view::SEC_SESSION] = false;
    assert!(chat_view::side_rows(&mut a).iter().any(|r| r.field == Some(Field::FlagLedger) && r.value == other.display().to_string()));
    fkey(&mut a, 7);
    click(&mut a, &Hit::Backdrop(crate::tui::mouse::Overlay::Flag));
    assert!(a.flag.dialog.is_none());

    // F8 exports next to the ledger
    fkey(&mut a, 8);
    assert!(a.status.starts_with("exported "), "{}", a.status);
    assert!(other.join("export").join("sft.jsonl").is_file() && other.join("export").join("export.json").is_file());
    let _ = std::fs::remove_dir_all(&first);
    let _ = std::fs::remove_dir_all(&other);
}

#[test]
fn ctrl_y_offers_the_replaced_reply_as_a_pair() {
    let mut a = chat_app();
    say(&mut a, "who are you?");
    let original = a.chat.conv.turns[0].raw.clone();
    assert!(!original.trim().is_empty());
    type_text(&mut a, "<mood:idle>lain. ...just lain.");
    ctrl(&mut a, 'y');
    // offered, not written
    assert!(a.flag_offer_live());
    assert!(!a.flag.dir.exists(), "nothing is written until F3");
    assert!(a.status.contains("F3 records the pair"), "{}", a.status);
    assert!(screen(&mut a, W, H).contains("record pair  the reply you replaced = rejected, yours = chosen"));
    // the offer is a button
    click(&mut a, &Hit::Hint(KeyCode::F(3), KeyModifiers::NONE));
    let recs = flags(&a);
    assert_eq!(recs.len(), 1, "{}", a.status);
    let r = &recs[0];
    assert_eq!((r.verdict.label, r.scope, r.turns.len()), (Label::Bad, Some(Scope::Reply), 1));
    assert_eq!(r.turns[0].raw, original, "the record holds the reply that was replaced");
    assert!(!r.turns[0].tokens.is_empty(), "with its tokens");
    assert_eq!(r.verdict.corrected_reply.as_deref(), Some("<mood:idle>lain. ...just lain."));
    let d = flag::export::derive(&recs, None);
    assert_eq!(d.pairs.len(), 1);
    assert_eq!(d.pairs[0].rejected, format!("{original}<|end|>"));
    assert_eq!(d.pairs[0].chosen, "<mood:idle>lain. ...just lain.<|end|>");
    assert!(!a.flag_offer_live());
    let s = screen(&mut a, W, H);
    assert!(s.contains("+ good  - bad    pair recorded") && !s.contains("record pair  the reply"), "{s}");
    assert!(!has(&mut a, &Hit::Hint(KeyCode::F(3), KeyModifiers::NONE)), "the offer is gone once it was taken");
    fkey(&mut a, 3);
    assert_eq!(flags(&a).len(), 1, "one offer, one record");

    // an offer that is not taken goes away with the turn it was about
    type_text(&mut a, "<mood:smile>lain.");
    ctrl(&mut a, 'y');
    assert!(a.flag_offer_live());
    say(&mut a, "ok");
    assert!(!a.flag_offer_live());
    fkey(&mut a, 3);
    assert_eq!(flags(&a).len(), 1, "{}", a.status);
    // replacing a reply with the same text offers nothing
    let same = a.chat.conv.turns[1].raw.clone();
    a.chat.input.set(&same);
    ctrl(&mut a, 'y');
    assert!(!a.flag_offer_live());
    let _ = std::fs::remove_dir_all(&a.flag.dir);
}

#[test]
fn playground_generation_flags_good_and_bad() {
    let mut a = app();
    assert_ledger_is_temp(&a);
    a.max_tokens = 12;
    key(&mut a, KeyCode::Char('g'));
    assert!(!a.flag.dir.exists(), "nothing generated, nothing flagged: {}", a.status);
    key(&mut a, KeyCode::Enter);
    wait(&mut a);
    key(&mut a, KeyCode::Char('g'));
    let recs = flags(&a);
    assert_eq!(recs.len(), 1, "{}", a.status);
    let g = recs[0].generation.as_ref().expect("a generation");
    assert_eq!((recs[0].kind.as_str(), recs[0].verdict.label, recs[0].source.as_str()), ("generation", Label::Good, "tui"));
    assert_eq!((g.seed, g.max_new, g.temperature, g.top_p), (a.seed, 12, a.temperature, a.top_p));
    assert_eq!(g.prompt, a.input.text);
    assert_eq!(g.prompt_ids, a.tok.encode(&a.input.text, true, false));
    assert_eq!(g.model.id, a.panes[0].model_id);
    assert_eq!(g.model.weights_sha256.as_ref().map(|h| h.len()), Some(64));
    assert!(!g.tokens.is_empty() && g.tokens.len() <= 12 && g.stop.is_some() && g.reward.is_some());
    assert_eq!(g.quant, a.quant().label());
    assert!(screen(&mut a, W, H).contains("flagged good"));
    // the marker under the output, and F6
    click(&mut a, &Hit::FlagPane { pane: 0, good: false });
    fkey(&mut a, 6);
    let recs = flags(&a);
    assert_eq!(recs.iter().map(|r| r.verdict.label).collect::<Vec<_>>(), vec![Label::Good, Label::Bad, Label::Bad]);
    assert_eq!(recs[1].generation.as_ref().unwrap().output, g.output);
    let _ = std::fs::remove_dir_all(&a.flag.dir);
}

/// The flag dialog at the minimum size, at 80x24 and at 120x36: the frame every dialog has
/// (title on the border, the fields, a rule, the actions with their keys), every field and
/// action on screen and a region inside the frame, the cursor shown without colour, and
/// no cell of it in a colour the theme did not give.
#[test]
fn the_flag_dialog_fits_80x24_and_the_minimum_size() {
    use crate::tui::flag_view::{R_EXPORT, R_NOTE, R_RATING, R_SAVE, R_TURN};
    use crate::tui::theme::Depth;
    use ratatui::style::{Color, Modifier};
    let rows = [R_SCOPE, R_TURN, R_LABEL, R_TAGS, R_NOTE, R_RATING, R_CORRECTED, R_LEDGER, R_SAVE, R_EXPORT, R_CANCEL];
    assert_eq!(rows, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    for (w, h) in [(70u16, 18u16), (80, 24), (120, 36)] {
        for depth in [Depth::True, Depth::None] {
            let what = format!("{w}x{h} {depth:?}");
            let (_probe, mut a) = lab_app(64 * GIB);
            a.switch_view(View::Chat);
            let tok = a.tok.clone();
            a.chat.conv.scripted_turn(&tok, "hello lain, are you there?", "<mood:blush>hello. I am here.").unwrap();
            a.depth = depth;
            fkey(&mut a, 7);
            assert!(a.flag.dialog.is_some(), "{what}: {}", a.status);
            let shot = |a: &mut App| {
                let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
                t.draw(|f| ui::draw(f, a)).unwrap();
                t.backend().buffer().clone()
            };
            let buf = shot(&mut a);
            let line = |y: u16| (0..w).map(|x| buf[(x, y)].symbol()).collect::<String>();
            let text: String = (0..h).map(|y| line(y) + "\n").collect();
            assert!(crate::tui::glyph::not_one_cell_in(&buf).is_empty(), "{what}");
            let reg = a.regions.borrow();
            let boxed = reg.find(&Hit::OverlayBody(crate::tui::mouse::Overlay::Flag)).expect("the dialog's box");
            assert!(boxed.x >= 1 && boxed.right() < w && boxed.bottom() <= h && boxed.width <= 76, "{what}: {boxed:?}");
            assert!(line(boxed.y).contains("┌─ Flag ─") && line(boxed.bottom() - 1).contains('└'), "{what}\n{text}");
            // every field and action: on screen with its label, a region inside the box, in order
            let labels = ["scope", "turns", "label", "tags", "note", "rating", "corrected", "ledger", "Ctrl-S  Save flag", "F8      Export training files", "Esc     Cancel"];
            let mut last = boxed.y;
            for (row, label) in rows.iter().zip(labels) {
                let r = reg.find(&Hit::FlagRow(*row)).unwrap_or_else(|| panic!("{what}: no region for row {row} ({label})\n{text}"));
                assert!(r.y > last && r.x == boxed.x + 1 && r.right() == boxed.right() - 1 && r.bottom() < boxed.bottom(), "{what}: {label} at {r:?} in {boxed:?}");
                assert!(line(r.y).contains(label), "{what}: {label} is not on its row: {}", line(r.y));
                last = r.y;
            }
            // the rule between the fields and the actions
            let rule = reg.find(&Hit::FlagRow(R_SAVE)).unwrap().y - 1;
            assert!(line(rule).contains("├──") && line(rule).contains("──┤"), "{what}: {}", line(rule));
            // a row of choices names the one in force without colour
            assert!(text.contains("● reply  ○ window  ○ conversation") && text.contains("○ good  ● bad") && text.contains("● none  ○ 1  ○ 2  ○ 3  ○ 4  ○ 5"), "{what}\n{text}");
            drop(reg);
            // nothing of the dialog's own words is cut, in any scope: only a long path of the
            // ledger may be, and the words of the tags' placeholder end in `…` themselves
            for scope in [Scope::Reply, Scope::Window, Scope::Conversation] {
                a.flag.dialog.as_mut().unwrap().scope = scope;
                let buf = shot(&mut a);
                let reg = a.regions.borrow();
                for row in rows {
                    let r = reg.find(&Hit::FlagRow(row)).unwrap();
                    let words: String = (r.x..r.right()).map(|x| buf[(x, r.y)].symbol()).collect();
                    assert!(row == R_LEDGER || !words.replace("loop, …", "").contains('…'), "{what}, scope {scope:?}: row {row} is cut: {words}");
                }
            }
            a.flag.dialog.as_mut().unwrap().scope = Scope::Reply;
            if depth == Depth::None {
                assert_eq!(buf.content.iter().filter(|c| c.fg != Color::Reset || c.bg != Color::Reset).count(), 0, "{what}: a cell is coloured although the depth is none");
            }
            // the cursor: a caret and a filled row (reversed without colour), on fields and actions
            let cursor_rows = |a: &mut App| -> Vec<u16> {
                let buf = shot(a);
                let b = a.regions.borrow().find(&Hit::OverlayBody(crate::tui::mouse::Overlay::Flag)).unwrap();
                (b.y..b.bottom()).filter(|&y| buf[(b.x + 2, y)].symbol() == "▸").collect()
            };
            let reversed = |a: &mut App, y: u16| -> bool {
                let buf = shot(a);
                let b = a.regions.borrow().find(&Hit::OverlayBody(crate::tui::mouse::Overlay::Flag)).unwrap();
                (b.x + 1..b.right() - 1).all(|x| buf[(x, y)].modifier.contains(Modifier::REVERSED))
            };
            let mut seen = Vec::new();
            for row in rows {
                assert_eq!(a.flag.dialog.as_ref().unwrap().sel, row, "{what}");
                let at = cursor_rows(&mut a);
                let want = a.regions.borrow().find(&Hit::FlagRow(row)).unwrap().y;
                assert_eq!(at, vec![want], "{what}: the caret is on row {row} and nowhere else");
                if depth == Depth::None {
                    assert!(reversed(&mut a, want), "{what}: the cursor row {row} is reversed from edge to edge");
                }
                seen.push(want);
                key(&mut a, KeyCode::Down);
            }
            seen.dedup();
            assert_eq!(seen.len(), rows.len(), "{what}: every row had the cursor");
            // a text row being typed into shows the text cursor, and the row is no longer filled
            key(&mut a, KeyCode::Home);
            for _ in 0..R_NOTE {
                key(&mut a, KeyCode::Down);
            }
            key(&mut a, KeyCode::Enter);
            type_text(&mut a, "drifts");
            let y = a.regions.borrow().find(&Hit::FlagRow(R_NOTE)).unwrap().y;
            let buf = shot(&mut a);
            let typed: String = (0..w).map(|x| buf[(x, y)].symbol()).collect();
            assert!(typed.contains("▸ note       drifts▌"), "{what}: {typed}");
            if depth == Depth::None {
                assert!(!reversed(&mut a, y), "{what}: the field is typed into, the row is not filled");
            }
            key(&mut a, KeyCode::Esc);
            key(&mut a, KeyCode::Esc);
            assert!(a.flag.dialog.is_none(), "{what}");
        }
    }
}
