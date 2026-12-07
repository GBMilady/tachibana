//! The one site surface of the interpretability tools (`trace`, `steer`, `latent`).
//!
//! The engine owns the grammar: `AnySite::parse` reads a name and `AnySite::label` prints
//! one (`model::probe`, `docs/engine-probes.md`). Nothing here parses a name itself. This
//! module adds what the tools share on top of that:
//!
//! * [`site_name`]: the name a tool prints. It is the engine's label, except that the
//!   tools have always printed an attention pattern as `attn.L.H`; the engine reads that
//!   spelling as well as its own `attn_pattern.L.H`, so every printed name parses.
//! * [`parse_site`] / [`resolve`]: the engine's parser, and the same with an error text
//!   that lists the grammar.
//! * [`GRAMMAR`]: every kind of site, first-pass and extended, for `probe_sites`.
//! * [`absent`]: whether a model visits a site, asked of the engine's own lists.
//! * [`capture_probe`]: a probe recording any mix of first-pass and extended sites.
//! * [`EditReference`]: which edits of a run sit at a site whose edits were never compared
//!   with the PyTorch reference.
//!
//! `steer` and `latent` re-export `site_name` and `parse_site` from here.

use crate::model::{AnySite, Edit, ExtSite, Model, Probe, QuantPlan, Site};
use serde::{Deserialize, Serialize};

/// The name of a site as the tools print it: `AnySite::label`, with the attention pattern
/// under its short name `attn.L.H`.
pub fn site_name(site: impl Into<AnySite>) -> String {
    match site.into() {
        AnySite::Base(Site::AttnPattern(l, h)) => format!("attn.{l}.{h}"),
        other => other.label(),
    }
}

/// `AnySite::parse`: any name the engine knows, first-pass or extended. `None` for an
/// unknown name, a missing or extra index, or an index that is not a plain number.
pub fn parse_site(name: &str) -> Option<AnySite> {
    AnySite::parse(name)
}

/// [`parse_site`] with the error a caller should see.
pub fn resolve(name: &str) -> Result<AnySite, String> {
    parse_site(name).ok_or_else(|| format!("unknown site {name:?} (site names: {})", grammar_string()))
}

/// A probe recording `sites`, first-pass and extended alike (`Trace::get_any` reads them).
pub fn capture_probe(sites: impl IntoIterator<Item = AnySite>) -> Probe {
    let mut probe = Probe::default();
    for site in sites {
        match site {
            AnySite::Base(s) => probe.capture.push(s),
            AnySite::Ext(s) => probe.capture_ext.push(s),
        }
    }
    probe
}

/// One kind of site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SiteKind {
    /// The name with its indices as letters: `L` layer, `H` query head, `E` expert, `T` a
    /// LoRA target (`q k v o w1 w2 w3`).
    pub pattern: &'static str,
    /// Another spelling the parser reads.
    pub alias: Option<&'static str>,
    /// The vector at the site.
    pub vector: &'static str,
    /// An `ExtSite` (second engine pass); false for a first-pass `Site`.
    pub extended: bool,
    /// A probe can record the site but not edit it.
    pub capture_only: bool,
    /// When the site is visited, where that is not "every position of every model".
    pub visited: &'static str,
}

const fn kind(pattern: &'static str, vector: &'static str, extended: bool, capture_only: bool, visited: &'static str) -> SiteKind {
    SiteKind { pattern, alias: None, vector, extended, capture_only, visited }
}

/// Every kind of site, in the order the forward pass visits them.
pub const GRAMMAR: [SiteKind; 20] = [
    kind("embed", "[dim]", false, false, ""),
    kind("resid_pre.L", "[dim]", false, false, ""),
    SiteKind { pattern: "attn.L.H", alias: Some("attn_pattern.L.H"), vector: "[attended positions]", extended: false, capture_only: false, visited: "" },
    kind("head_out.L.H", "[head_dim]", true, false, ""),
    kind("lora_delta.L.T", "[out_dim of the linear]", true, false, "only while a LoRA adapter with that target is attached"),
    kind("attn_out.L", "[dim]", false, false, ""),
    kind("resid_mid.L", "[dim]", false, false, "not in parallel attention + FFN blocks"),
    kind("router.L", "[n_experts]", false, false, "MoE only"),
    kind("router_topk.L", "[2 * k]", false, true, "MoE only"),
    kind("expert_gates.L", "[n_experts]", true, true, "MoE only"),
    kind("sparse_mask.L", "[hidden / block]", true, true, "block-sparse ReLU² FFNs only"),
    kind("ffn_hidden.L", "[hidden]", false, false, "the main FFN, or the shared expert of a MoE layer that has one"),
    kind("ffn_gained.L", "[hidden]", true, false, "where ffn_hidden.L is"),
    kind("expert_hidden.L.E", "[moe_hidden]", false, false, "MoE only, at the positions where the router picked the expert"),
    kind("expert_gained.L.E", "[moe_hidden]", true, false, "where expert_hidden.L.E is"),
    kind("anchor_hidden.L", "[shared_hidden]", false, false, "dense ReLU² models with an anchor spine"),
    kind("ffn_out.L", "[dim]", false, false, ""),
    kind("resid_post.L", "[dim]", false, false, ""),
    kind("final_norm", "[dim]", false, false, ""),
    kind("logits", "[vocab]", false, false, ""),
];

/// The grammar pattern of a site. The matches are exhaustive, so a site added to the
/// engine does not compile until it has a row in [`GRAMMAR`].
pub fn pattern_of(site: AnySite) -> &'static str {
    match site {
        AnySite::Base(s) => match s {
            Site::Embed => "embed",
            Site::ResidPre(_) => "resid_pre.L",
            Site::AttnOut(_) => "attn_out.L",
            Site::ResidMid(_) => "resid_mid.L",
            Site::FfnHidden(_) => "ffn_hidden.L",
            Site::ExpertHidden(..) => "expert_hidden.L.E",
            Site::AnchorHidden(_) => "anchor_hidden.L",
            Site::FfnOut(_) => "ffn_out.L",
            Site::ResidPost(_) => "resid_post.L",
            Site::FinalNorm => "final_norm",
            Site::Logits => "logits",
            Site::AttnPattern(..) => "attn.L.H",
            Site::Router(_) => "router.L",
            Site::RouterTopK(_) => "router_topk.L",
        },
        AnySite::Ext(s) => match s {
            ExtSite::HeadOut(..) => "head_out.L.H",
            ExtSite::LoraDelta(..) => "lora_delta.L.T",
            ExtSite::FfnGained(_) => "ffn_gained.L",
            ExtSite::ExpertGained(..) => "expert_gained.L.E",
            ExtSite::SparseMask(_) => "sparse_mask.L",
            ExtSite::ExpertGates(_) => "expert_gates.L",
        },
    }
}

/// The row of [`GRAMMAR`] a site belongs to.
pub fn kind_of(site: AnySite) -> &'static SiteKind {
    let p = pattern_of(site);
    GRAMMAR.iter().find(|k| k.pattern == p).expect("every pattern has a grammar row")
}

/// A site of this kind: the pattern with every index 0 (target `q`).
pub fn example(kind: &SiteKind) -> AnySite {
    let name: Vec<&str> = kind.pattern.split('.').map(|p| match p {
        "L" | "H" | "E" => "0",
        "T" => "q",
        other => other,
    }).collect();
    parse_site(&name.join(".")).expect("every grammar pattern parses")
}

/// `embed, resid_pre.L, attn.L.H, head_out.L.H, …`: every pattern, comma separated.
pub fn grammar_string() -> String {
    GRAMMAR.iter().map(|k| k.pattern).collect::<Vec<_>>().join(", ")
}

/// `None` when this model's forward pass visits the site (a routed expert's sites count
/// as visited: they are, wherever the router picks the expert); otherwise why not.
/// Membership is asked of the engine (`Site::all`, `ExtSite::all`), not derived here; only
/// the wording of the reason is.
pub fn absent(model: &Model, site: AnySite) -> Option<String> {
    let cfg = &model.cfg;
    let present = match site {
        AnySite::Base(s) => Site::all(cfg).contains(&s),
        AnySite::Ext(s) => ExtSite::all(cfg).contains(&s),
    };
    if present {
        return None;
    }
    let name = site_name(site);
    if let AnySite::Ext(ExtSite::LoraDelta(..)) = site {
        return Some(format!("{name} is visited only while a LoRA adapter with that target is attached, and this tool runs without an adapter"));
    }
    if let Some(l) = site.layer() {
        if l >= cfg.n_layers {
            return Some(format!("{name}: the model has {} layers", cfg.n_layers));
        }
    }
    Some(match site {
        AnySite::Base(Site::AttnPattern(_, h)) | AnySite::Ext(ExtSite::HeadOut(_, h)) if h >= cfg.n_heads => format!("{name}: the model has {} query heads", cfg.n_heads),
        AnySite::Base(Site::ExpertHidden(_, e)) | AnySite::Ext(ExtSite::ExpertGained(_, e)) if cfg.is_moe() && e >= cfg.n_experts => format!("{name}: the layer has {} experts", cfg.n_experts),
        _ => {
            let visited = kind_of(site).visited;
            if visited.is_empty() {
                format!("{name}: this model does not visit the site")
            } else {
                format!("{name}: this model does not visit the site ({visited})")
            }
        }
    })
}

// ---- edits and the reference ---------------------------------------------------------------

/// How edits at a site stand against the PyTorch reference. This is by site, as
/// `docs/engine-probes.md` ("What is verified, and against what") lists it from
/// `tests/probe.rs`: an edit at the site was compared with a reference hook at the same
/// place. The operation compared there (`Add`, `Zero`, `Scale`, `Set`, `Replace`) is not
/// always the one a tool uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditStanding {
    /// Compared in FP32 and under the full N64 plan.
    Fp32AndN64,
    /// Compared in FP32 only.
    Fp32Only,
    /// Never compared: the engine's own consistency tests only.
    Never,
    /// A probe cannot edit the site: the engine ignores the edit.
    CaptureOnly,
}

impl EditStanding {
    pub fn label(self) -> &'static str {
        match self {
            EditStanding::Fp32AndN64 => "fp32_and_n64",
            EditStanding::Fp32Only => "fp32_only",
            EditStanding::Never => "never",
            EditStanding::CaptureOnly => "capture_only",
        }
    }
}

/// The standing of an edit at `site` (see [`EditStanding`]).
pub fn edit_standing(site: AnySite) -> EditStanding {
    use EditStanding::*;
    match site {
        AnySite::Base(s) => match s {
            // `edits_under_qat_match_the_reference` and its FP32 twin in tests/probe.rs
            Site::ResidPre(_) | Site::ResidPost(_) | Site::AttnOut(_) | Site::FfnHidden(_) | Site::FinalNorm => Fp32AndN64,
            // `steering_edits_match_the_reference`: FP32 only
            Site::AnchorHidden(_) | Site::ExpertHidden(..) => Fp32Only,
            Site::Embed | Site::ResidMid(_) | Site::FfnOut(_) | Site::AttnPattern(..) | Site::Router(_) | Site::Logits => Never,
            Site::RouterTopK(_) => CaptureOnly,
        },
        AnySite::Ext(s) => match s {
            ExtSite::HeadOut(..) | ExtSite::FfnGained(_) => Fp32AndN64,
            ExtSite::ExpertGained(..) => Fp32Only,
            ExtSite::LoraDelta(..) => Never,
            ExtSite::SparseMask(_) | ExtSite::ExpertGates(_) => CaptureOnly,
        },
    }
}

/// Which tool makes an edit. The patch grid has reference fixtures of its own
/// (`tests/trace.rs`, FP32): the metric after a patch at `resid_pre.L`, `attn_out.L`,
/// `ffn_out.L` and `resid_post.L` is compared with a torch hook overwriting that site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditBy {
    /// `trace::patch`: `Add(clean - corrupt)` at one position.
    Patch,
    /// Anything else.
    Other,
}

const WHY_NEVER: &str = "no edit at this site was compared with the PyTorch reference: the engine's own consistency tests only (docs/engine-probes.md)";
const WHY_FP32_ONLY: &str = "edits at this site were compared with the PyTorch reference in FP32 only, not under quantization";
const WHY_PARTIAL: &str = "edits at this site were compared with the PyTorch reference in FP32 and under the full N64 plan, not under a partial quantization plan";
const WHY_CAPTURE_ONLY: &str = "the site is capture only: the engine ignores an edit here";
const WHY_ROUTING: &str = "forced and banned experts were compared with the PyTorch reference in FP32 only, not under quantization";

/// `None` when an edit at `site` under `plan` was compared with the PyTorch reference;
/// otherwise the reason it was not.
pub fn edit_unchecked(site: AnySite, plan: QuantPlan, by: EditBy) -> Option<&'static str> {
    let (fp32, n64) = (plan == QuantPlan::FP32, plan == QuantPlan::N64);
    match edit_standing(site) {
        EditStanding::Fp32AndN64 if fp32 || n64 => None,
        EditStanding::Fp32AndN64 => Some(WHY_PARTIAL),
        EditStanding::Fp32Only if fp32 => None,
        EditStanding::Fp32Only => Some(WHY_FP32_ONLY),
        // the patch fixtures cover `ffn_out.L` in FP32, which the engine's probe tests do not
        EditStanding::Never if by == EditBy::Patch && fp32 && matches!(site, AnySite::Base(Site::FfnOut(_))) => None,
        EditStanding::Never => Some(WHY_NEVER),
        EditStanding::CaptureOnly => Some(WHY_CAPTURE_ONLY),
    }
}

/// The site an edit changes; `None` for forced and banned experts, which are a routing
/// rule (compared with the reference in FP32), not an edit of the `router.L` logits.
pub fn edit_site(edit: &Edit) -> Option<AnySite> {
    match edit {
        Edit::Add { site, .. } | Edit::Scale { site, .. } | Edit::Set { site, .. } | Edit::Zero { site, .. } | Edit::Replace { site, .. } => Some(AnySite::Base(*site)),
        Edit::Ext { site, .. } => Some(AnySite::Ext(*site)),
        Edit::ForceExperts { .. } | Edit::BanExperts { .. } => None,
    }
}

/// An edit of a run at a site whose edits the reference never checked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UncheckedEdit {
    pub site: String,
    /// The quantization the edit ran under, as the report labels it.
    pub quant: String,
    pub reason: String,
}

/// What a report that edited the forward pass says about the reference.
///
/// It is about where the edits sit and nothing else: `edits_reference_checked: true` means
/// the engine's edit at each of those sites was compared with a PyTorch hook at the same
/// place, in that quantization. It does not make the report's derived numbers (CE deltas,
/// generations, normalized effects) reference-checked; each tool's doc lists those.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EditReference {
    /// True when `unchecked_edits` is empty.
    #[serde(default)]
    pub edits_reference_checked: bool,
    /// The edits at sites the reference never checked (one entry per site and
    /// quantization), with the reason.
    #[serde(default)]
    pub unchecked_edits: Vec<UncheckedEdit>,
}

impl EditReference {
    /// From the edits a run applies, in each quantization it runs them under
    /// (`(plan, label)`). Built from the `Edit` list, never from site names. Forced and
    /// banned experts are not an edit at a site: they were compared with the reference in
    /// FP32 only, so under any other plan they are listed once per layer under the name
    /// `router.L`, with that reason.
    pub fn of(edits: &[Edit], quants: &[(QuantPlan, String)], by: EditBy) -> Self {
        let mut sites: Vec<AnySite> = Vec::new();
        let mut routed: Vec<usize> = Vec::new();
        for edit in edits {
            match (edit_site(edit), edit) {
                (Some(site), _) if !sites.contains(&site) => sites.push(site),
                (None, Edit::ForceExperts { layer, .. } | Edit::BanExperts { layer, .. }) if !routed.contains(layer) => routed.push(*layer),
                _ => {}
            }
        }
        Self::build(&sites, &routed, quants, by)
    }

    /// The same for a run that edits each of `sites` (already distinct).
    pub fn of_sites(sites: &[AnySite], quants: &[(QuantPlan, String)], by: EditBy) -> Self {
        Self::build(sites, &[], quants, by)
    }

    fn build(sites: &[AnySite], routed: &[usize], quants: &[(QuantPlan, String)], by: EditBy) -> Self {
        let mut unchecked = Vec::new();
        for (plan, label) in quants {
            for &site in sites {
                if let Some(reason) = edit_unchecked(site, *plan, by) {
                    unchecked.push(UncheckedEdit { site: site_name(site), quant: label.clone(), reason: reason.to_string() });
                }
            }
            if *plan != QuantPlan::FP32 {
                for &layer in routed {
                    unchecked.push(UncheckedEdit { site: site_name(Site::Router(layer)), quant: label.clone(), reason: WHY_ROUTING.to_string() });
                }
            }
        }
        Self { edits_reference_checked: unchecked.is_empty(), unchecked_edits: unchecked }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pattern with its letters filled in.
    fn instance(pattern: &str) -> String {
        pattern.split('.').map(|p| match p {
            "L" => "3",
            "H" | "E" => "1",
            "T" => "w2",
            other => other,
        }).collect::<Vec<_>>().join(".")
    }

    #[test]
    fn every_grammar_row_parses_and_prints_back() {
        for k in &GRAMMAR {
            let name = instance(k.pattern);
            let site = parse_site(&name).unwrap_or_else(|| panic!("{name} does not parse"));
            assert_eq!(site_name(site), name);
            assert_eq!(pattern_of(site), k.pattern);
            assert_eq!(matches!(site, AnySite::Ext(_)), k.extended, "{name}");
            assert_eq!(site.capture_only(), k.capture_only, "{name}");
            assert_eq!(resolve(&name), Ok(site));
            if let Some(alias) = k.alias {
                assert_eq!(parse_site(&instance(alias)), Some(site), "{alias}");
            }
        }
        // patterns are distinct, and the string lists them all
        let mut patterns: Vec<&str> = GRAMMAR.iter().map(|k| k.pattern).collect();
        patterns.sort_unstable();
        patterns.dedup();
        assert_eq!(patterns.len(), GRAMMAR.len());
        assert_eq!(grammar_string().split(", ").count(), GRAMMAR.len());
        let err = resolve("nope.1").unwrap_err();
        assert!(err.contains("unknown site \"nope.1\"") && err.contains("head_out.L.H") && err.contains("router_topk.L"), "{err}");
    }

    #[test]
    fn the_attention_pattern_keeps_its_short_name() {
        assert_eq!(site_name(Site::AttnPattern(2, 3)), "attn.2.3");
        assert_eq!(Site::AttnPattern(2, 3).label(), "attn_pattern.2.3");
        for name in ["attn.2.3", "attn_pattern.2.3"] {
            assert_eq!(parse_site(name), Some(AnySite::Base(Site::AttnPattern(2, 3))));
        }
        // every other name is the engine's label
        for s in [AnySite::Base(Site::ResidPost(6)), AnySite::Base(Site::ExpertHidden(2, 7)), AnySite::Ext(ExtSite::HeadOut(1, 0)), AnySite::Ext(ExtSite::LoraDelta(0, 5))] {
            assert_eq!(site_name(s), s.label());
        }
    }

    #[test]
    fn unchecked_edits_follow_the_site_the_plan_and_the_tool() {
        let partial = QuantPlan { ffn: true, ..QuantPlan::FP32 };
        let un = |s: AnySite, p: QuantPlan, by: EditBy| edit_unchecked(s, p, by).is_some();
        // sites the engine's probe tests compare in both modes
        for s in [AnySite::Base(Site::ResidPre(0)), AnySite::Base(Site::ResidPost(1)), AnySite::Base(Site::AttnOut(0)), AnySite::Base(Site::FfnHidden(0)), AnySite::Base(Site::FinalNorm), AnySite::Ext(ExtSite::HeadOut(0, 1)), AnySite::Ext(ExtSite::FfnGained(0))] {
            assert!(!un(s, QuantPlan::FP32, EditBy::Other) && !un(s, QuantPlan::N64, EditBy::Other), "{}", s.label());
            assert_eq!(edit_unchecked(s, partial, EditBy::Other), Some(WHY_PARTIAL));
        }
        // FP32 only
        for s in [AnySite::Base(Site::AnchorHidden(0)), AnySite::Base(Site::ExpertHidden(0, 1)), AnySite::Ext(ExtSite::ExpertGained(0, 1))] {
            assert!(!un(s, QuantPlan::FP32, EditBy::Other), "{}", s.label());
            assert_eq!(edit_unchecked(s, QuantPlan::N64, EditBy::Other), Some(WHY_FP32_ONLY));
        }
        // never, in any plan: the list in docs/engine-probes.md
        for s in [AnySite::Base(Site::Embed), AnySite::Base(Site::ResidMid(0)), AnySite::Base(Site::FfnOut(0)), AnySite::Base(Site::AttnPattern(0, 0)), AnySite::Base(Site::Router(0)), AnySite::Base(Site::Logits), AnySite::Ext(ExtSite::LoraDelta(0, 3))] {
            for p in [QuantPlan::FP32, QuantPlan::N64, partial] {
                assert_eq!(edit_unchecked(s, p, EditBy::Other), Some(WHY_NEVER), "{}", s.label());
            }
        }
        // the patch fixtures add exactly one case: ffn_out in FP32
        assert!(!un(AnySite::Base(Site::FfnOut(2)), QuantPlan::FP32, EditBy::Patch));
        assert!(un(AnySite::Base(Site::FfnOut(2)), QuantPlan::N64, EditBy::Patch));
        assert!(un(AnySite::Base(Site::Embed), QuantPlan::FP32, EditBy::Patch) && un(AnySite::Base(Site::ResidMid(0)), QuantPlan::FP32, EditBy::Patch));
        for s in [AnySite::Base(Site::RouterTopK(0)), AnySite::Ext(ExtSite::SparseMask(0)), AnySite::Ext(ExtSite::ExpertGates(0))] {
            assert_eq!(edit_unchecked(s, QuantPlan::FP32, EditBy::Other), Some(WHY_CAPTURE_ONLY));
        }
    }

    #[test]
    fn the_reference_field_reads_the_edits_not_the_site_names() {
        let fp32 = [(QuantPlan::FP32, "fp32".to_string())];
        let both = [(QuantPlan::FP32, "fp32".to_string()), (QuantPlan::N64, "n64".to_string())];
        // forced and banned experts are a routing rule the reference checks in FP32, not a
        // router edit: nothing in FP32, their own reason under quantization
        let routing = [Edit::force_experts(0, vec![0, 1]), Edit::ban_experts(1, vec![2]), Edit::ban_experts(1, vec![3])];
        assert_eq!(routing.iter().filter_map(edit_site).count(), 0);
        let r = EditReference::of(&routing, &fp32, EditBy::Other);
        assert!(r.edits_reference_checked && r.unchecked_edits.is_empty());
        let r = EditReference::of(&routing, &both, EditBy::Other);
        assert!(!r.edits_reference_checked);
        assert_eq!(r.unchecked_edits, vec![UncheckedEdit { site: "router.0".into(), quant: "n64".into(), reason: WHY_ROUTING.into() }, UncheckedEdit { site: "router.1".into(), quant: "n64".into(), reason: WHY_ROUTING.into() }]);
        // an edit of the router logits themselves is not checked
        let r = EditReference::of(&[Edit::scale(Site::Router(0), 1, 2.0)], &fp32, EditBy::Other);
        assert!(!r.edits_reference_checked);
        assert_eq!(r.unchecked_edits, vec![UncheckedEdit { site: "router.0".into(), quant: "fp32".into(), reason: WHY_NEVER.into() }]);
        // one entry per site and quantization, repeated edits at a site counted once
        let edits = [Edit::zero(Site::ExpertHidden(1, 3), vec![0]), Edit::scale(Site::ExpertHidden(1, 3), 4, 2.0), Edit::zero(Site::FfnHidden(0), vec![1])];
        let r = EditReference::of(&edits, &both, EditBy::Other);
        assert_eq!(r.unchecked_edits, vec![UncheckedEdit { site: "expert_hidden.1.3".into(), quant: "n64".into(), reason: WHY_FP32_ONLY.into() }]);
        // a report written before the field existed reads as "not stated": false and empty
        let old: EditReference = serde_json::from_str("{}").unwrap();
        assert!(!old.edits_reference_checked && old.unchecked_edits.is_empty());
    }
}
