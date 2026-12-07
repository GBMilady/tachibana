//! The repair pass of the training filter: `_sanitize_sys_brackets` and its helpers in
//! `teachers/filter_slop.py`. It runs before validation and rewrites what teachers get
//! wrong in recoverable ways: stray keys on messages, a memory card split across brackets,
//! a signed wired value, closing HTML-style tags, mood-tag typos and synonyms, `<rel:…>` /
//! `<mem:…>` / `<ep:…>` syntax and field lengths, action tags in the middle of a turn
//! (moved to the end), and mood tags left dangling at the end.
//!
//! Regexes are matched by hand; each function names the pattern it stands for.

use super::validate::py_isspace;
use serde_json::Value;

const VALID_MOODS: [&str; 26] = [
    "idle", "blink", "thinking", "speaking_a", "speaking_b", "look_left", "look_right", "look_down", "smile", "smile_closed", "surprised", "worried", "sad", "crying", "wired", "smirk", "sleepy", "blush", "love",
    "love_intense", "love_ecstatic", "angry", "furious", "glare", "pout", "mischievous",
];

const MOOD_SYNONYMS: [(&str, &str); 18] = [
    ("wary", "glare"),
    ("looking_down", "look_down"),
    ("embarrassed", "blush"),
    ("shy", "blush"),
    ("bashful", "blush"),
    ("curious", "thinking"),
    ("confused", "thinking"),
    ("interested", "thinking"),
    ("neutral", "idle"),
    ("calm", "idle"),
    ("listening", "idle"),
    ("deadpan", "idle"),
    ("blinking", "blink"),
    ("happy", "smile"),
    ("slight_smile", "smile"),
    ("surprise", "surprised"),
    ("scared", "worried"),
    ("frightened", "worried"),
];

fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

fn lower_eq(a: char, b: char) -> bool {
    a == b || a.to_lowercase().eq(b.to_lowercase())
}

/// Case-insensitive `starts_with` on a char slice; returns the length consumed.
fn starts_ci(c: &[char], at: usize, lit: &str) -> Option<usize> {
    let l: Vec<char> = lit.chars().collect();
    if at + l.len() > c.len() {
        return None;
    }
    c[at..at + l.len()].iter().zip(&l).all(|(a, b)| lower_eq(*a, *b)).then_some(l.len())
}

fn skip_ws(c: &[char], mut i: usize) -> usize {
    while i < c.len() && py_isspace(c[i]) {
        i += 1;
    }
    i
}

/// `_trim_word_boundary(text, max_len)`.
fn trim_word_boundary(text: &str, max_len: usize) -> String {
    let s: Vec<char> = py_strip(text).chars().collect();
    if s.len() <= max_len {
        return s.into_iter().collect();
    }
    let mut cut: Vec<char> = s[..max_len].to_vec();
    if let Some(sp) = cut.iter().rposition(|&ch| ch == ' ') {
        if sp >= max_len / 2 {
            cut.truncate(sp);
        }
    }
    while matches!(cut.last(), Some(' ' | ',' | ';' | ':' | '-')) {
        cut.pop();
    }
    cut.into_iter().collect()
}

/// `_norm_trim_key(raw_key, max_len)`.
fn norm_trim_key(raw: &str, max_len: usize) -> String {
    let mut out: Vec<char> = Vec::new();
    for ch in raw.chars() {
        for c in ch.to_lowercase() {
            if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-' {
                out.push(c);
            } else if c == ' ' && out.last().map(|l| *l != '_').unwrap_or(false) {
                out.push('_');
            }
        }
    }
    let s: String = out.into_iter().collect();
    let mut s: Vec<char> = s.trim_matches('_').chars().collect();
    if s.len() > max_len {
        s.truncate(max_len);
        while matches!(s.last(), Some('_' | '-')) {
            s.pop();
        }
    }
    s.into_iter().collect()
}

/// `re.sub` for a pattern `<prefix([^<>\n]+)>` (the prefix case-insensitive): `f` gets the
/// captured group and returns the replacement, or `None` to keep the match as it is.
fn sub_tag(text: &str, prefix: &str, f: impl Fn(&str) -> Option<String>) -> String {
    let c: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < c.len() {
        if c[i] == '<' {
            if let Some(n) = starts_ci(&c, i + 1, prefix) {
                let g0 = i + 1 + n;
                let mut j = g0;
                while j < c.len() && !matches!(c[j], '<' | '>' | '\n') {
                    j += 1;
                }
                if j > g0 && j < c.len() && c[j] == '>' {
                    let group: String = c[g0..j].iter().collect();
                    match f(&group) {
                        Some(rep) => out.push_str(&rep),
                        None => out.extend(c[i..=j].iter()),
                    }
                    i = j + 1;
                    continue;
                }
            }
        }
        out.push(c[i]);
        i += 1;
    }
    out
}

/// `_CLOSING_HTML_TAG_RE = </(?:mood|mem|ep|rel)\s*>` (case-insensitive), removed.
fn strip_closing_tags(text: &str) -> String {
    let c: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    'scan: while i < c.len() {
        if c[i] == '<' && c.get(i + 1) == Some(&'/') {
            for name in ["mood", "mem", "ep", "rel"] {
                if let Some(n) = starts_ci(&c, i + 2, name) {
                    let j = skip_ws(&c, i + 2 + n);
                    if j < c.len() && c[j] == '>' {
                        i = j + 1;
                        continue 'scan;
                    }
                }
            }
        }
        out.push(c[i]);
        i += 1;
    }
    out
}

fn resolve_mood(raw: &str) -> Option<&'static str> {
    let low = py_strip(raw).to_lowercase();
    VALID_MOODS.iter().find(|m| **m == low).copied().or_else(|| MOOD_SYNONYMS.iter().find(|(k, _)| *k == low).map(|(_, v)| *v))
}

/// `_MOOD_TYPO_TAG_RE` with `_repair_mood_tag`:
/// `<(?:mood|mord|mod|modod|mold|mody|modde|moddy|modmood|mode|modé|m)\s*:\s*([A-Za-z_]+)\s*>`.
fn repair_mood_typos(text: &str) -> String {
    const PREFIXES: [&str; 12] = ["mood", "mord", "mod", "modod", "mold", "mody", "modde", "moddy", "modmood", "mode", "mod\u{e9}", "m"];
    let c: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    'scan: while i < c.len() {
        if c[i] == '<' {
            for p in PREFIXES {
                let Some(n) = starts_ci(&c, i + 1, p) else { continue };
                let mut j = skip_ws(&c, i + 1 + n);
                if j >= c.len() || c[j] != ':' {
                    continue;
                }
                j = skip_ws(&c, j + 1);
                let g0 = j;
                while j < c.len() && (c[j].is_ascii_alphabetic() || c[j] == '_') {
                    j += 1;
                }
                if j == g0 {
                    continue;
                }
                let g1 = j;
                j = skip_ws(&c, j);
                if j >= c.len() || c[j] != '>' {
                    continue;
                }
                let name: String = c[g0..g1].iter().collect();
                match resolve_mood(&name) {
                    Some(m) => out.push_str(&format!("<mood:{m}>")),
                    None => out.extend(c[i..=j].iter()),
                }
                i = j + 1;
                continue 'scan;
            }
        }
        out.push(c[i]);
        i += 1;
    }
    out
}

/// `_MOOD_NOCOLON_RE`: `<(?:mod|mode|mord)(thinking|wired|…)\s*>` becomes `<mood:name>`.
fn repair_mood_nocolon(text: &str) -> String {
    const NAMES: [&str; 15] = ["thinking", "wired", "smile", "sad", "angry", "blush", "sleepy", "idle", "smirk", "glare", "pout", "worried", "surprised", "crying", "furious"];
    let c: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    'scan: while i < c.len() {
        if c[i] == '<' {
            for p in ["mod", "mode", "mord"] {
                let Some(n) = starts_ci(&c, i + 1, p) else { continue };
                for name in NAMES {
                    let Some(m) = starts_ci(&c, i + 1 + n, name) else { continue };
                    let j = skip_ws(&c, i + 1 + n + m);
                    if j < c.len() && c[j] == '>' {
                        out.push_str(&format!("<mood:{name}>"));
                        i = j + 1;
                        continue 'scan;
                    }
                }
            }
        }
        out.push(c[i]);
        i += 1;
    }
    out
}

/// Python's `int()` on a stripped string of an optional sign and ASCII digits.
fn py_int(s: &str) -> Option<i64> {
    let t = py_strip(s);
    let digits = t.strip_prefix(['+', '-']).unwrap_or(t);
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let v = digits.parse::<i64>().unwrap_or(i64::MAX);
    Some(if t.starts_with('-') { -v } else { v })
}

/// `_repair_rel_tag`: canonical axes, `axis=±N`, one of each, deltas clamped to ±10.
fn repair_rel(group: &str) -> Option<String> {
    let body = py_strip(group);
    if body.is_empty() {
        return None;
    }
    let mut seen: Vec<&str> = Vec::new();
    let mut segs = Vec::new();
    for raw in body.split(',') {
        let seg = py_strip(raw);
        if seg.is_empty() {
            continue;
        }
        let (ax, val): (String, String) = match seg.split_once('=') {
            Some((a, v)) => (a.to_string(), v.to_string()),
            None => {
                // ^([a-zA-Z]+)\s*([+-]?\d+)$
                let c: Vec<char> = seg.chars().collect();
                let mut i = 0;
                while i < c.len() && c[i].is_ascii_alphabetic() {
                    i += 1;
                }
                if i == 0 {
                    return None;
                }
                let j = skip_ws(&c, i);
                let mut k = j;
                if k < c.len() && (c[k] == '+' || c[k] == '-') {
                    k += 1;
                }
                let d0 = k;
                while k < c.len() && c[k].is_ascii_digit() {
                    k += 1;
                }
                if k == d0 || k != c.len() {
                    return None;
                }
                (c[..i].iter().collect(), c[j..].iter().collect())
            }
        };
        let canon = match py_strip(&ax).to_lowercase().as_str() {
            "a" | "aff" => "aff",
            "t" | "trust" => "trust",
            "p" | "play" => "play",
            "w" | "wired" => "wired",
            _ => return None,
        };
        let delta = py_int(&val)?;
        if seen.contains(&canon) {
            continue;
        }
        seen.push(canon);
        let delta = delta.clamp(-10, 10);
        segs.push(format!("{canon}={}{delta}", if delta >= 0 { "+" } else { "" }));
    }
    (!segs.is_empty()).then(|| format!("<rel:{}>", segs.join(",")))
}

/// `_repair_mem_tag`: `forget:key` / `episode:summary` forms, key normalisation, value caps.
fn repair_mem(group: &str) -> Option<String> {
    let body = py_strip(group);
    if body.is_empty() {
        return None;
    }
    let low = body.to_lowercase();
    if low.starts_with("forget:") && !body.contains('=') {
        let k = norm_trim_key(&body.chars().skip(7).collect::<String>(), 15);
        return (!k.is_empty()).then(|| format!("<mem:forget={k}>"));
    }
    if low.starts_with("episode:") && !body.contains('=') {
        let t = trim_word_boundary(&body.chars().skip(8).collect::<String>(), 41);
        return (!t.is_empty()).then(|| format!("<ep:{t}>"));
    }
    let (lhs, rhs) = body.split_once('=')?;
    let (lhs_clean, rhs_clean) = (py_strip(lhs), py_strip(rhs));
    let lhs_low = lhs_clean.to_lowercase();
    if lhs_low == "name" || lhs_low == "nick" {
        let val = trim_word_boundary(rhs_clean, 23);
        return (!val.is_empty()).then(|| format!("<mem:{lhs_low}={val}>"));
    }
    if lhs_low == "forget" {
        let k = norm_trim_key(rhs_clean, 15);
        return (!k.is_empty()).then(|| format!("<mem:forget={k}>"));
    }
    let (kind, key) = lhs_clean.split_once(':')?;
    let kind_low = py_strip(kind).to_lowercase();
    if !["fact", "like", "dislike", "episode", "bond", "note"].contains(&kind_low.as_str()) {
        return None;
    }
    let nkey = norm_trim_key(key, 15);
    if nkey.is_empty() {
        return None;
    }
    let prefix = format!("mem:{kind_low}:{nkey}=");
    // both CHAT_MEM_TEXT_MAX (67) and CHAT_TAG_INNER_MAX (94 bytes)
    let max_val = 67usize.min(94usize.saturating_sub(prefix.len()));
    let mut val = trim_word_boundary(rhs_clean, max_val);
    while prefix.len() + val.len() > 94 && val.chars().count() > 1 {
        let n = val.chars().count();
        let shorter: String = val.chars().take(n - 1).collect();
        val = trim_word_boundary(&shorter, n - 1);
    }
    (!val.is_empty()).then(|| format!("<{prefix}{val}>"))
}

/// `_ACTION_TAG_RE = <(?:mem|rel|ep):[^>]+>` (case-sensitive): the tags, and the text without them.
fn split_action_tags(text: &str) -> (Vec<String>, String) {
    let c: Vec<char> = text.chars().collect();
    let (mut tags, mut rest) = (Vec::new(), String::with_capacity(text.len()));
    let mut i = 0;
    'scan: while i < c.len() {
        if c[i] == '<' {
            for p in ["mem:", "rel:", "ep:"] {
                let l: Vec<char> = p.chars().collect();
                if c.len() >= i + 1 + l.len() && c[i + 1..i + 1 + l.len()] == l[..] {
                    let g0 = i + 1 + l.len();
                    if let Some(off) = c[g0..].iter().position(|&x| x == '>') {
                        if off >= 1 {
                            tags.push(c[i..=g0 + off].iter().collect());
                            i = g0 + off + 1;
                            continue 'scan;
                        }
                    }
                }
            }
        }
        rest.push(c[i]);
        i += 1;
    }
    (tags, rest)
}

/// `re.sub(r" {2,}", " ", s)`.
fn collapse_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.chars() {
        if ch == ' ' {
            if !prev_space {
                out.push(' ');
            }
            prev_space = true;
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

/// `_TRAILING_MOOD_RE = (?:\s*<mood:[a-z0-9_]+>)+\s*$`, removed.
fn strip_trailing_moods(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    let mut end = c.len();
    let mut removed = false;
    loop {
        let mut e = end;
        while e > 0 && py_isspace(c[e - 1]) {
            e -= 1;
        }
        if e == 0 || c[e - 1] != '>' {
            break;
        }
        let mut k = e - 1;
        while k > 0 && (c[k - 1].is_ascii_lowercase() || c[k - 1].is_ascii_digit() || c[k - 1] == '_') {
            k -= 1;
        }
        let name_len = e - 1 - k;
        if name_len == 0 || k < 6 || c[k - 6..k].iter().collect::<String>() != "<mood:" {
            break;
        }
        end = k - 6;
        removed = true;
    }
    if !removed {
        return s.to_string();
    }
    // the \s* in front of the first removed tag
    while end > 0 && py_isspace(c[end - 1]) {
        end -= 1;
    }
    c[..end].iter().collect()
}

/// The repairs applied to one Lain turn, in the filter's order.
pub fn repair_lain_content(content: &str) -> String {
    let mut c = py_strip(content).to_string();
    c = strip_closing_tags(&c);
    c = repair_mood_typos(&c);
    c = repair_mood_nocolon(&c);
    c = sub_tag(&c, "rel:", repair_rel);
    c = sub_tag(&c, "mem:", repair_mem);
    c = sub_tag(&c, "ep:", |g| {
        let t = trim_word_boundary(g, 41);
        (!t.is_empty()).then(|| format!("<ep:{t}>"))
    });
    // action tags leave the prose and line up at the end of the turn
    let (tags, prose) = split_action_tags(&c);
    if !tags.is_empty() {
        let prose = collapse_spaces(&prose);
        c = py_strip(&format!("{} {}", py_strip(&prose), tags.join(" "))).to_string();
    }
    // a mood tag left dangling at the end goes; the leading one stays
    if c.starts_with("<mood:") {
        let first_end = c.find('>').map(|i| i + 1).unwrap_or(0);
        let (head, tail) = c.split_at(first_end);
        let (tail_tags, tail_prose) = split_action_tags(tail);
        let tail_prose = strip_trailing_moods(&tail_prose);
        let mut out = format!("{head}{}", py_strip(&tail_prose));
        if !tail_tags.is_empty() {
            out.push(' ');
            out.push_str(&tail_tags.join(" "));
        }
        c = out;
    }
    c
}

/// The repairs applied to a leading system message.
pub fn repair_sys_content(content: &str) -> String {
    let mut s = py_strip(content).to_string();
    // ^(\[[^\]]+)\]\s*(\|(?:M|E):[^\]]+)$  ->  \1\2]
    if s.starts_with('[') {
        if let Some(close) = s.find(']') {
            if close > 1 {
                let after = py_strip_start(&s[close + 1..]);
                if (after.starts_with("|M:") || after.starts_with("|E:")) && after.len() > 3 && !after.contains(']') {
                    s = format!("{}{}]", &s[..close], after);
                }
            }
        }
    }
    // ,w\+(\d+)\)  ->  ,w\1)
    let c: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < c.len() {
        if c[i] == ',' && c.get(i + 1) == Some(&'w') && c.get(i + 2) == Some(&'+') {
            let mut j = i + 3;
            while j < c.len() && c[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 3 && j < c.len() && c[j] == ')' {
                out.push_str(",w");
                out.extend(c[i + 3..=j].iter());
                i = j + 1;
                continue;
            }
        }
        out.push(c[i]);
        i += 1;
    }
    out
}

fn py_strip_start(s: &str) -> &str {
    s.trim_start_matches(py_isspace)
}

/// Python's `str(x)` for the scalar values a JSON message field can hold.
fn py_str(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Null => Some("None".into()),
        Value::Bool(b) => Some(if *b { "True".into() } else { "False".into() }),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// `_sanitize_sys_brackets(obj)`: messages keep only `role` and `content` (a message missing
/// either is dropped), then the system card and every Lain turn are repaired. With
/// `repair` off only the first part runs and those contents are just stripped.
pub fn sanitize(obj: &mut Value, repair: bool) {
    let Some(msgs) = obj.get_mut("messages").and_then(|m| m.as_array_mut()) else { return };
    if msgs.is_empty() {
        return;
    }
    let mut cleaned = Vec::with_capacity(msgs.len());
    for m in msgs.iter() {
        if let Some(o) = m.as_object() {
            if let (Some(role), Some(content)) = (o.get("role"), o.get("content")) {
                let mut n = serde_json::Map::new();
                n.insert("role".into(), role.clone());
                n.insert("content".into(), content.clone());
                cleaned.push(Value::Object(n));
            }
        }
    }
    for (i, m) in cleaned.iter_mut().enumerate() {
        let role = match m.get("role") {
            Some(Value::String(s)) => s.to_lowercase(),
            _ => String::new(),
        };
        let is_sys = i == 0 && role == "system";
        let is_lain = role == "lain" || role == "assistant";
        if !is_sys && !is_lain {
            continue;
        }
        let Some(text) = m.get("content").and_then(py_str) else { continue };
        let fixed = match (repair, is_sys) {
            (true, true) => repair_sys_content(&text),
            (true, false) => repair_lain_content(&text),
            (false, _) => py_strip(&text).to_string(),
        };
        m["content"] = Value::String(fixed);
    }
    *msgs = cleaned;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lain_turn_repairs() {
        let r = repair_lain_content;
        assert_eq!(r(" <mood:smile>ok.</mood> "), "<mood:smile>ok.");
        assert_eq!(r("<mord: Happy >hi there"), "<mood:smile>hi there");
        assert_eq!(r("<m:shy>hi there"), "<mood:blush>hi there");
        assert_eq!(r("<mood:grumpy>hi there"), "<mood:grumpy>hi there", "an unknown mood is left for the validator");
        assert_eq!(r("<modesmile>hi there"), "<mood:smile>hi there");
        assert_eq!(r("<mood:smile>ok<rel:aff+3, t=-20,aff=5,w = 2>"), "<mood:smile>ok <rel:aff=+3,trust=-10,wired=+2>");
        assert_eq!(r("<mood:smile>ok<rel:love=3>"), "<mood:smile>ok <rel:love=3>");
        assert_eq!(r("<mood:smile>ok<mem:forget:Old Key>"), "<mood:smile>ok <mem:forget=old_key>");
        assert_eq!(r("<mood:smile>ok<mem:episode:met at the navi>"), "<mood:smile>ok <ep:met at the navi>");
        assert_eq!(r("<mood:smile>ok<mem:Fact:Favorite Console!=the N64>"), "<mood:smile>ok <mem:fact:favorite_consol=the N64>");
        assert_eq!(r("<mood:smile>ok<mem:name= Kirtaner the Magnificent of Setagaya >"), "<mood:smile>ok <mem:name=Kirtaner the>");
        assert_eq!(r("<mood:smile>I will <mem:like:tea=likes tea> remember.  Really."), "<mood:smile>I will remember. Really. <mem:like:tea=likes tea>");
        assert_eq!(r("<mood:smile>That is all. <mood:sad> <mood:idle>"), "<mood:smile>That is all.");
        assert_eq!(r("<mood:smile>ok<ep:  a very long summary that certainly will not fit in the slot  >"), "<mood:smile>ok <ep:a very long summary that certainly will>");
        assert_eq!(r("no mood <mem:note:a=b> here"), "no mood here <mem:note:a=b>");
    }

    #[test]
    fn system_card_repairs() {
        assert_eq!(repair_sys_content(" [U:K|B:friend(a+1,t+1,p+1,w+46)] "), "[U:K|B:friend(a+1,t+1,p+1,w46)]");
        assert_eq!(repair_sys_content("[U:K|B:friend(a+1,t+1,p+1,w5)] |M:likes N64"), "[U:K|B:friend(a+1,t+1,p+1,w5)|M:likes N64]");
        assert_eq!(repair_sys_content("[U:K|B:friend(a+1,t+1,p+1,w5)]|E:u:hi;l:yo"), "[U:K|B:friend(a+1,t+1,p+1,w5)|E:u:hi;l:yo]");
        assert_eq!(repair_sys_content("You are Lain. [U:K|B:friend(a+1,t+1,p+1,w5)]"), "You are Lain. [U:K|B:friend(a+1,t+1,p+1,w5)]");
    }
}
