//! The spelling of a precision variant's `quant`, parsed in one place.
//!
//! The canonical names are `n64` (fake-quantized weights, BF8 activations where the model
//! has them, INT8 KV) and `fp32` (the float weights): what a schema's enum lists and what
//! a result reports. `n64-qat` and `qat` are the other names of `n64` (the label
//! `N64-QAT`, the CLI's `--qat`). Which of them an entry point takes is its `Accept`; the
//! mapping and the error text are the same for all.
//!
//! This only reads a spelling: a stored string (a session file, a saved spec, a side
//! label) keeps the spelling it was written with.

use crate::model::QuantMode;

/// Every spelling there is, canonical `n64` first.
pub const QUANT_SPELLINGS: [&str; 4] = ["n64", "n64-qat", "qat", "fp32"];

/// The spellings a stored `VariantSpec` takes (`Accept::Stored`): no `qat`.
pub const STORED_QUANT_SPELLINGS: [&str; 3] = ["n64", "n64-qat", "fp32"];

/// Which spellings an entry point takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Accept {
    /// Every spelling, in any letter case: op arguments (`variant.quant`, `--quant`), the
    /// eval suite's variants, the model diff's `quant`.
    AnyCase,
    /// `n64`, `n64-qat` or `fp32`, exactly as written: the chat `VariantSpec` (session
    /// files, scenarios, gates, budget, bulk and RL specs).
    Stored,
}

impl Accept {
    pub fn spellings(self) -> &'static [&'static str] {
        match self {
            Accept::AnyCase => &QUANT_SPELLINGS,
            Accept::Stored => &STORED_QUANT_SPELLINGS,
        }
    }

    fn any_case(self) -> bool {
        self == Accept::AnyCase
    }
}

/// The mode a spelling names, or an error naming every spelling `accept` takes.
pub fn parse_quant(s: &str, accept: Accept) -> Result<QuantMode, String> {
    let key = if accept.any_case() { s.to_ascii_lowercase() } else { s.to_string() };
    if !accept.spellings().contains(&key.as_str()) {
        return Err(expected(accept, &key));
    }
    Ok(if key == "fp32" { QuantMode::FP32 } else { QuantMode::N64 })
}

/// `quant must be "n64" (also spelled "n64-qat" or "qat") or "fp32", in any letter case;
/// got "q8"`.
fn expected(accept: Accept, got: &str) -> String {
    let also: Vec<String> = accept.spellings().iter().filter(|s| !matches!(**s, "n64" | "fp32")).map(|s| format!("{s:?}")).collect();
    let also = match also.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!(" (also spelled {} or {last})", rest.join(", ")),
        Some((last, _)) => format!(" (also spelled {last})"),
        None => String::new(),
    };
    let case = if accept.any_case() { "any letter case" } else { "exact case" };
    format!("quant must be \"n64\"{also} or \"fp32\", in {case}; got {got:?}")
}

/// The canonical name of a mode, as results report it.
pub fn quant_name(q: QuantMode) -> &'static str {
    if q == QuantMode::FP32 {
        "fp32"
    } else {
        "n64"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_error_text_is_built_from_the_accepted_spellings() {
        assert_eq!(parse_quant("Q8", Accept::AnyCase).unwrap_err(), "quant must be \"n64\" (also spelled \"n64-qat\" or \"qat\") or \"fp32\", in any letter case; got \"q8\"");
        assert_eq!(parse_quant("qat", Accept::Stored).unwrap_err(), "quant must be \"n64\" (also spelled \"n64-qat\") or \"fp32\", in exact case; got \"qat\"");
        for accept in [Accept::AnyCase, Accept::Stored] {
            for s in accept.spellings() {
                assert_eq!(quant_name(parse_quant(s, accept).unwrap()), if *s == "fp32" { "fp32" } else { "n64" });
            }
        }
    }
}
