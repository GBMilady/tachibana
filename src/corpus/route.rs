//! Cart-LoRA bank routing, as the cartridge does it.
//!
//! The training tools do not route records: a wave's raw files are already per bank
//! (`raw/lora_<bank>_raw.jsonl`, `teachers/merge_corpus.py`). What exists is the runtime's
//! turn-level AUTO router, `lain_lora_score` / `lain_lora_route_turn` in
//! `Lain-Language-Model/src/lain_lora.c`: +10 per routing keyword found in the prompt
//! (case-insensitive, at the start of a word), +6 when `aff_min <= affinity <= aff_max`,
//! +5 when `wired_sync >= wired_min`; the first bank with the highest score above zero
//! wins. This module ports that rule, so a staged corpus can be checked against the bank
//! the cartridge would actually switch to.
//!
//! Bank definitions come from the training repo's `lora_registry.json`, read at run time.

use serde::{Deserialize, Serialize};
use std::path::Path;

/// One bank of `lora_registry.json` (the fields routing and staging need).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bank {
    pub id: String,
    #[serde(default)]
    pub slot: u32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub domain_tag: String,
    #[serde(default)]
    pub keywords: String,
    #[serde(default = "d_aff_min")]
    pub aff_min: i32,
    #[serde(default = "d_aff_max")]
    pub aff_max: i32,
    #[serde(default = "d_wired_min")]
    pub wired_min: i32,
    /// Set on banks the registry reserves for a later phase (manual routing).
    #[serde(default)]
    pub reserved_phase: Option<u32>,
}

// `export-lnlr.py` defaults: a gate that never fires
fn d_aff_min() -> i32 {
    101
}
fn d_aff_max() -> i32 {
    -101
}
fn d_wired_min() -> i32 {
    101
}

#[derive(Debug, Clone, Deserialize)]
struct RegistryFile {
    banks: Vec<Bank>,
}

/// Reads `lora_registry.json`.
pub fn load_registry(path: &Path) -> Result<Vec<Bank>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    let reg: RegistryFile = serde_json::from_str(&raw).map_err(|e| format!("parsing {}: {e}", path.display()))?;
    if reg.banks.is_empty() {
        return Err(format!("{}: no banks", path.display()));
    }
    let mut seen = std::collections::HashSet::new();
    for b in &reg.banks {
        if b.id.is_empty() || !seen.insert(b.id.clone()) {
            return Err(format!("{}: empty or duplicate bank id {:?}", path.display(), b.id));
        }
    }
    Ok(reg.banks)
}

impl Bank {
    /// The keyword field as `export-lnlr.py::pack_header` stores it in the LNLR header:
    /// parts stripped and lower-cased, joined by commas, cut to 64 bytes.
    pub fn header_keywords(&self) -> Vec<u8> {
        let clean: Vec<String> = self.keywords.split(',').map(|p| p.trim().to_lowercase()).filter(|p| !p.is_empty()).collect();
        let mut b = clean.join(",").into_bytes();
        b.truncate(64);
        b
    }

    /// True when no prompt can ever select this bank in AUTO mode (no keywords and both
    /// bond gates disabled): it is reachable by manual selection only.
    pub fn manual_only(&self) -> bool {
        // affinity is clamped to -100..=100 and wired sync to 0..=100 on the cartridge
        let aff_gate_dead = self.aff_min > self.aff_max || self.aff_min > 100 || self.aff_max < -100;
        self.header_keywords().is_empty() && aff_gate_dead && self.wired_min > 100
    }
}

fn lower(c: u8) -> u8 {
    if c.is_ascii_uppercase() {
        c + 32
    } else {
        c
    }
}

fn word_char(c: u8) -> bool {
    let c = lower(c);
    c.is_ascii_lowercase() || c.is_ascii_digit()
}

/// `prompt_has`: "wire" hits "Wired" but "art" does not hit "heart".
fn prompt_has(prompt: &[u8], keyword: &[u8]) -> bool {
    for p in 0..prompt.len() {
        if p != 0 && word_char(prompt[p - 1]) && word_char(keyword[0]) {
            continue;
        }
        if prompt.len() - p >= keyword.len() && prompt[p..p + keyword.len()].iter().zip(keyword).all(|(a, b)| lower(*a) == lower(*b)) {
            return true;
        }
    }
    false
}

/// `lain_lora_score(bank, prompt, affinity, wired_sync)`.
pub fn score(bank: &Bank, prompt: &str, affinity: i32, wired_sync: i32) -> i32 {
    let mut s = 0;
    let kw = bank.header_keywords();
    for part in kw.split(|&b| b == b',') {
        let mut k = part;
        while k.first() == Some(&b' ') {
            k = &k[1..];
        }
        while k.last() == Some(&b' ') {
            k = &k[..k.len() - 1];
        }
        if !k.is_empty() && prompt_has(prompt.as_bytes(), k) {
            s += 10;
        }
    }
    if bank.aff_min <= affinity && affinity <= bank.aff_max {
        s += 6;
    }
    if wired_sync >= bank.wired_min {
        s += 5;
    }
    s
}

/// The AUTO router's decision for one prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Routed {
    /// Index of the winning bank: the first with the highest score above zero.
    pub best: Option<usize>,
    pub best_score: i32,
    /// Highest score among the other banks (0 when none scores).
    pub runner_up_score: i32,
    /// Banks sharing the winning score (the winner included).
    pub tied: usize,
}

/// `lain_lora_route_turn` in AUTO mode over `banks` (compatibility and CRC checks aside).
pub fn route(banks: &[Bank], prompt: &str, affinity: i32, wired_sync: i32) -> Routed {
    let scores: Vec<i32> = banks.iter().map(|b| score(b, prompt, affinity, wired_sync)).collect();
    let (mut best, mut best_score) = (None, 0);
    for (i, &s) in scores.iter().enumerate() {
        if s > best_score {
            best_score = s;
            best = Some(i);
        }
    }
    let runner_up_score = scores.iter().enumerate().filter(|(i, _)| Some(*i) != best).map(|(_, &s)| s).max().unwrap_or(0).max(0);
    let tied = if best.is_some() { scores.iter().filter(|&&s| s == best_score).count() } else { 0 };
    Routed { best, best_score, runner_up_score, tied }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bank(id: &str, kw: &str, aff: (i32, i32), wired: i32) -> Bank {
        Bank { id: id.into(), slot: 0, name: id.into(), domain_tag: id.into(), keywords: kw.into(), aff_min: aff.0, aff_max: aff.1, wired_min: wired, reserved_phase: None }
    }

    #[test]
    fn keyword_boundaries_and_gates() {
        let b = bank("w", "wire, Art ,heart", (-100, 100), 45);
        assert_eq!(score(&b, "tell me about the Wired", 0, 0), 10 + 6);
        assert_eq!(score(&b, "my heart", 0, 0), 10 + 6, "art does not hit heart, heart does");
        assert_eq!(score(&b, "an art heart", 200, 45), 20 + 5);
        assert_eq!(score(&b, "", 0, 50), 6 + 5);
        let off = bank("m", "", (101, -101), 101);
        assert_eq!(score(&off, "anything", 0, 100), 0);
        assert!(off.manual_only() && !b.manual_only());
        // keywords are cut to 64 bytes in the LNLR header
        let long = bank("l", &"abcdefghi,".repeat(10), (101, -101), 101);
        assert_eq!(long.header_keywords().len(), 64);
    }

    #[test]
    fn first_highest_wins() {
        let banks = [bank("a", "wired", (101, -101), 101), bank("b", "wired,navi", (101, -101), 101), bank("c", "wired,navi", (101, -101), 101)];
        let r = route(&banks, "the wired and my navi", 0, 0);
        assert_eq!((r.best, r.best_score, r.runner_up_score, r.tied), (Some(1), 20, 20, 2));
        let r = route(&banks, "hello", 0, 0);
        assert_eq!((r.best, r.best_score, r.tied), (None, 0, 0));
    }
}
