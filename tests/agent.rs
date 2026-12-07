//! Differential test for `src/agent.rs` against the real `chat_memory.c`.
//!
//! `tests/fixtures/agent/script.txt` is a command script; `expected.txt` is what
//! `tools/agent_harness.c` (linked with the C) printed for it. This replays the script on
//! the Rust port in the harness's output format and compares line for line.
//! Regenerate with `tools/gen_agent_fixture.sh <SeriaLLM-Experiments-LaiN64/src/chat>`.

use tachibana::agent::{contains_slur, Kind, Memory, TagResult, TagStream};

const SCRIPT: &str = include_str!("fixtures/agent/script.txt");
const EXPECTED: &str = include_str!("fixtures/agent/expected.txt");

/// The harness's `unesc`: `\n`, `\t`, `\\`, `\xHH`, then a leading `rot13:` decodes the rest.
fn unesc(s: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        if s[i] == b'\\' && i + 1 < s.len() {
            match s[i + 1] {
                b'n' => {
                    out.push(b'\n');
                    i += 2;
                    continue;
                }
                b't' => {
                    out.push(b'\t');
                    i += 2;
                    continue;
                }
                b'\\' => {
                    out.push(b'\\');
                    i += 2;
                    continue;
                }
                b'x' if i + 3 < s.len() => {
                    let hex = std::str::from_utf8(&s[i + 2..i + 4]).unwrap_or("0");
                    out.push(u8::from_str_radix(hex, 16).unwrap_or(0));
                    i += 4;
                    continue;
                }
                _ => {}
            }
        }
        out.push(s[i]);
        i += 1;
    }
    if out.starts_with(b"rot13:") {
        out.drain(..6);
        for c in out.iter_mut() {
            if c.is_ascii_lowercase() {
                *c = b'a' + (*c - b'a' + 13) % 26;
            } else if c.is_ascii_uppercase() {
                *c = b'A' + (*c - b'A' + 13) % 26;
            }
        }
    }
    out
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// The harness's `put_esc`.
fn esc(s: &[u8]) -> String {
    let mut out = String::new();
    for &c in s {
        match c {
            b'\n' => out.push_str("\\n"),
            b'\t' => out.push_str("\\t"),
            b'\\' => out.push_str("\\\\"),
            c if !(0x20..=0x7E).contains(&c) => out.push_str(&format!("\\x{c:02x}")),
            c => out.push(c as char),
        }
    }
    out
}

/// `sscanf("%d ... %n")`: `n` integers, then all following whitespace; returns the rest.
fn scan_ints(arg: &[u8], n: usize) -> (Vec<i64>, &[u8]) {
    let mut i = 0;
    let mut vals = Vec::new();
    for _ in 0..n {
        while i < arg.len() && arg[i].is_ascii_whitespace() {
            i += 1;
        }
        let start = i;
        if i < arg.len() && (arg[i] == b'-' || arg[i] == b'+') {
            i += 1;
        }
        while i < arg.len() && arg[i].is_ascii_digit() {
            i += 1;
        }
        vals.push(std::str::from_utf8(&arg[start..i]).unwrap().parse().unwrap_or(0));
    }
    while i < arg.len() && arg[i].is_ascii_whitespace() {
        i += 1;
    }
    (vals, &arg[i..])
}

fn atoi(arg: &[u8]) -> i64 {
    scan_ints(arg, 1).0[0]
}

fn split_tab(s: &[u8]) -> (&[u8], &[u8]) {
    match s.iter().position(|&c| c == b'\t') {
        Some(i) => (&s[..i], &s[i + 1..]),
        None => (s, &s[s.len()..]),
    }
}

fn tagres(r: &TagResult) -> String {
    format!(" mod={} mood={} ep={} tags={}", r.modified as i32, r.mood.map(|m| m as i32).unwrap_or(-1), r.has_ep as i32, r.tags_parsed)
}

fn dump(m: &Memory) -> Vec<String> {
    let mut out = vec![format!(
        "state name={} nick={} a={} t={} p={} w={} tier={} n={} eps={}",
        esc(m.user_name.as_bytes()),
        esc(m.user_nick.as_bytes()),
        m.affinity,
        m.trust,
        m.playfulness,
        m.wired_sync,
        m.tier().name(),
        m.entries.len(),
        m.episodes.len()
    )];
    for (i, e) in m.entries.iter().enumerate() {
        out.push(format!(
            "  e{i} {} f={} i={} v={} cb={} rb={} rc={} key={} text={}",
            e.kind.name(),
            e.flags,
            e.importance,
            e.valence,
            e.created_boot,
            e.recalled_boot,
            e.recall_count,
            esc(e.key.as_bytes()),
            esc(e.text.as_bytes())
        ));
    }
    for r in 0..m.episodes.len() {
        let ep = m.episode(r).unwrap();
        out.push(format!("  ep{r} turn={} boot={} v={} f={} {}", ep.turn_id, ep.boot, ep.valence, ep.flags, esc(ep.summary.as_bytes())));
    }
    out
}

fn run(mem: &mut Memory, cmd: &str, arg: &[u8]) -> Vec<String> {
    match cmd {
        "INIT" => {
            *mem = Memory::new(atoi(arg) as u16);
            vec!["ok".into()]
        }
        "CLEAR" => {
            mem.clear(atoi(arg) as u16);
            vec!["ok".into()]
        }
        "BOOT" => {
            mem.current_boot = atoi(arg) as u16;
            vec!["ok".into()]
        }
        "NAME" => {
            mem.set_name(&text(&unesc(arg)));
            vec![format!("name={}", esc(mem.user_name.as_bytes()))]
        }
        "NICK" => {
            mem.set_nick(&text(&unesc(arg)));
            vec![format!("nick={}", esc(mem.user_nick.as_bytes()))]
        }
        "REL" => {
            let (v, _) = scan_ints(arg, 4);
            mem.adjust_rel(v[0] as i32, v[1] as i32, v[2] as i32, v[3] as i32);
            vec![format!("a={} t={} p={} w={} tier={}", mem.affinity, mem.trust, mem.playfulness, mem.wired_sync, mem.tier().name())]
        }
        "UPSERT" => {
            let (v, rest) = scan_ints(arg, 4);
            let (key, txt) = split_tab(rest);
            // the C takes (uint8_t)importance, (int8_t)valence, (uint8_t)flags
            let idx = match Kind::from_u8(v[0] as u8).filter(|_| (1..=6).contains(&v[0])) {
                Some(kind) => mem.upsert(kind, &text(&unesc(key)), &text(&unesc(txt)), v[1] as u8 as i32, v[2] as i8 as i32, v[3] as u8),
                None => -1,
            };
            vec![format!("idx={idx} n={}", mem.entries.len())]
        }
        "FILL" => {
            let (v, _) = scan_ints(arg, 2);
            for i in 0..v[0] {
                mem.upsert(Kind::Note, &format!("k{i}"), &format!("val {i}"), v[1] as u8 as i32, 0, 0);
            }
            vec![format!("n={}", mem.entries.len())]
        }
        "FORGET" => vec![format!("removed={}", mem.forget_key(&text(&unesc(arg))) as i32)],
        "DEL" => {
            let i = atoi(arg);
            vec![format!("ok={}", (i >= 0 && mem.delete_index(i as usize)) as i32)]
        }
        "PIN" => {
            let i = atoi(arg);
            vec![format!("ok={}", (i >= 0 && mem.toggle_pin(i as usize)) as i32)]
        }
        "USER" => vec![format!("changes={}", mem.extract_user(&text(&unesc(arg))).changes)],
        "MODEL" => {
            let (v, rest) = scan_ints(arg, 1);
            let (vis, r) = mem.process_model_output_raw(&unesc(rest), v[0] as usize);
            vec![format!("len={} vis={}{}", vis.len(), esc(&vis), tagres(&r))]
        }
        "STREAM" => {
            let (v, rest) = scan_ints(arg, 1);
            let input = unesc(rest);
            let mut ts = TagStream::new();
            let mut acc: Vec<u8> = Vec::new();
            let mut agg = TagResult::default();
            for chunk in input.chunks(v[0].max(1) as usize) {
                let (out, r) = ts.feed_raw(mem, chunk);
                acc.extend_from_slice(&out);
                agg.tags_parsed += r.tags_parsed;
                agg.modified |= r.modified;
                agg.has_ep |= r.has_ep;
                if r.mood.is_some() {
                    agg.mood = r.mood;
                }
            }
            acc.extend_from_slice(&ts.flush_raw());
            vec![format!("vis={}{}", esc(&acc), tagres(&agg))]
        }
        "EPISODE" => {
            let (v, rest) = scan_ints(arg, 1);
            let (u, l) = split_tab(rest);
            vec![format!("ok={}", mem.add_episode(&text(&unesc(u)), &text(&unesc(l)), v[0] as i8) as i32)]
        }
        "EPSUM" => vec![format!("ok={}", mem.add_episode_summary(&text(&unesc(arg)), 0) as i32)],
        "CARD" => {
            let (v, rest) = scan_ints(arg, 4);
            let card = mem.format_context(&text(&unesc(rest)), v[3] as usize, v[2] as i32, v[0] != 0, v[1] != 0);
            vec![format!("len={} card={}", card.len(), esc(card.as_bytes()))]
        }
        "RETRIEVE" => {
            let (v, rest) = scan_ints(arg, 2);
            let got = if v[0] > 0 { mem.retrieve(&text(&unesc(rest)), v[0] as usize, v[1] != 0) } else { Vec::new() };
            let mut s = format!("got={}", got.len());
            for i in got {
                s.push_str(&format!(" {i}"));
            }
            vec![s]
        }
        "SLUR" => vec![format!("slur={}", contains_slur(&text(&unesc(arg))) as i32)],
        "DUMP" => dump(mem),
        other => vec![format!("?{other}")],
    }
}

#[test]
fn port_matches_chat_memory_c() {
    let want: Vec<&str> = EXPECTED.lines().collect();
    let mut mem = Memory::new(1);
    let mut line_no = 0usize; // index into the expected output
    let mut failures: Vec<String> = Vec::new();
    let mut commands = 0;
    for raw in SCRIPT.split('\n') {
        let line = raw.trim_end_matches(['\n', '\r']);
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (cmd, arg) = match line.find(' ') {
            Some(i) => (&line[..i], &line.as_bytes()[i + 1..]),
            None => (line, &b""[..]),
        };
        commands += 1;
        for got in run(&mut mem, cmd, arg) {
            let w = want.get(line_no).copied().unwrap_or("<missing>");
            if got != w && failures.len() < 25 {
                failures.push(format!("line {}: {line}\n    want {w}\n    got  {got}", line_no + 1));
            }
            line_no += 1;
        }
    }
    println!("agent memory: {commands} commands, {line_no} output lines compared with chat_memory.c");
    assert!(failures.is_empty(), "{} mismatches against chat_memory.c:\n{}", failures.len(), failures.join("\n"));
    assert_eq!(line_no, want.len(), "output line count");
    assert!(line_no >= 271);
}
