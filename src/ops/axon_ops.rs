//! Unified bus operations for Wave 2 Axon capabilities:
//! 1. `weight_merge` — O(single-tensor) streaming SafeTensors weight merging (Task Arithmetic, TIES, DARE, SLERP).
//! 2. `bookmark_manage` — Persistent multi-kind latent vector bookmarks, blob overflow, hit traces, and lossless bundles.
//! 3. `bookmark_search` — Strictly read-only bookmark listing, neighbor search, similarity matrices, 2D PCA, and trace queries.
//! 4. `eval_receipt` — RFC-6962 Merkle dataset roots, hardened Ed25519 signed eval receipts, directed key rotation, and policy gates.
//! 5. `neuron_carve` — 0-SGD structured MLP neuron carving with parent-anchored Ridge folding, additive Gram union, and SRHT subspace sketching.
//! 6. `quant_policy` — Read-only parent -> target quantization policy matrix and container compatibility engine.

use super::{args, bad, forbidden, parse_quant, Cancelled, Ctx, JobCtl};
use crate::eval::merge::{run_weight_merge, MergeDtype, MergeMethod, MergeRequest};
use crate::eval::provenance::{
    derive_identity_id, issue_rotation_cert, merkle_empty_root, sign_receipt,
    verify_json_item_inclusion, verify_merkle_proof_detailed, verify_receipt,
    verify_receipt_with_gates, EvalReceipt, MerkleProof, MerkleTree, PolicyGate, ProvenanceStore,
    ReceiptPayload, SigningKey, SCHEMA_EVAL_RECEIPT,
};
use crate::latent::bookmarks::{
    AddBookmarkRequest, BookmarkBundle, BookmarkDtype, BookmarkFilter, BookmarkKind,
    BookmarkStore, ImportMode, NeighborQuery, SimilarityMetric, TraceHitsRequest, VectorSpaceSpec,
};
use crate::model::QuantMode;
use crate::precision::policy::{
    evaluate_conversion, full_policy_matrix, render_decision_markdown, render_sweep_markdown,
    scheme_catalog, sweep_from_source, ContainerFormat,
};
use crate::steer::carve::{
    run_gram_union, run_plan_and_eval, run_sketch_subspace, CarveModelSpec, GramUnionRequest,
    SketchSubspaceRequest, DEFAULT_KEEP_RATIO, DEFAULT_RIDGE_LAMBDA,
};
use crate::steer::subspace_sketch::{DomainBasis, GramSummary, SubspaceChart, DEFAULT_SKETCH_SEED};
use crate::steer::Quant;
use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn resolve_checkpoint_path(ctx: &Ctx, raw: &str) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(bad("weight_merge: checkpoint path or model ID must be non-empty"));
    }
    if let Ok(entry) = ctx.resolve(trimmed) {
        return Ok(entry.dir);
    }
    let path = crate::registry::expand_home(trimmed);
    if let Some(p) = crate::auth::current_principal() {
        p.paths.check_read(&path, &ctx.root)?;
    }
    Ok(path)
}

fn default_bookmarks_dir(ctx: &Ctx, store: Option<&str>) -> PathBuf {
    match store.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => crate::registry::expand_home(s),
        None => ctx.root.join(".tachibana").join("bookmarks"),
    }
}

fn default_provenance_dir(ctx: &Ctx, store: Option<&str>) -> PathBuf {
    match store.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => crate::registry::expand_home(s),
        None => ctx.root.join(".tachibana").join("provenance"),
    }
}

fn require_operator_for_provenance(action: &str) -> Result<()> {
    if let Some(p) = crate::auth::current_principal() {
        if !p.role.can_satisfy(crate::auth::Role::Operator) {
            return Err(forbidden(format!(
                "eval_receipt ({action}) requires role operator or admin, but {} has role {}",
                p.name, p.role
            )));
        }
    }
    Ok(())
}

#[cfg(unix)]
fn open_temp_file_exclusive(path: &Path) -> std::io::Result<std::fs::File> {
    use std::ffi::c_int;
    use std::os::unix::fs::OpenOptionsExt;

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const O_NOFOLLOW: c_int = 0x0100;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const O_CLOEXEC: c_int = 0x1000000;

    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "m68k"
        )
    ))]
    const O_NOFOLLOW: c_int = 0x8000;
    #[cfg(all(
        target_os = "linux",
        not(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "m68k"
        ))
    ))]
    const O_NOFOLLOW: c_int = 0x20000;
    #[cfg(target_os = "linux")]
    const O_CLOEXEC: c_int = 0x80000;

    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "linux")))]
    const O_NOFOLLOW: c_int = 0;
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "linux")))]
    const O_CLOEXEC: c_int = 0;

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    let flags = O_NOFOLLOW | O_CLOEXEC;
    if flags != 0 {
        opts.custom_flags(flags);
    }
    opts.open(path)
}

#[cfg(not(unix))]
fn open_temp_file_exclusive(path: &Path) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
}

fn write_json_file_atomic(dest: &Path, value: &impl serde::Serialize) -> Result<()> {
    use rand::rngs::OsRng;
    use rand::RngCore;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let bytes = serde_json::to_vec_pretty(value)?;
    let fname = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("receipt.json");

    const MAX_ATTEMPTS: usize = 16;
    let mut last_err: Option<std::io::Error> = None;
    let mut created: Option<(PathBuf, std::fs::File)> = None;
    for _ in 0..MAX_ATTEMPTS {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut rand_bytes = [0u8; 8];
        OsRng.fill_bytes(&mut rand_bytes);
        let tmp = dest.with_file_name(format!(
            ".{fname}.{}.{seq}.{}.tmp",
            std::process::id(),
            hex::encode(rand_bytes)
        ));
        match open_temp_file_exclusive(&tmp) {
            Ok(file) => {
                created = Some((tmp, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                last_err = Some(e);
                continue;
            }
            Err(e) => return Err(e.into()),
        }
    }
    let (tmp, mut file) = match created {
        Some(pair) => pair,
        None => {
            return Err(anyhow::anyhow!(
                "failed to create unique temp file for {} after {MAX_ATTEMPTS} attempts: {:?}",
                dest.display(),
                last_err
            ));
        }
    };

    let write_res: Result<()> = (|| {
        file.write_all(&bytes)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, dest)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    write_res
}

// ============================================================================
// 1. weight_merge
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WeightMergeArgs {
    #[serde(default)]
    base: Option<String>,
    models: Vec<String>,
    method: String,
    #[serde(default)]
    weights: Option<Vec<f32>>,
    #[serde(default)]
    density: Option<f32>,
    #[serde(default)]
    lambda: Option<f32>,
    #[serde(default)]
    drop_rate: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    t: Option<f32>,
    #[serde(default)]
    output_dtype: Option<String>,
    #[serde(default)]
    out_path: Option<String>,
    #[serde(default)]
    dry_run: Option<bool>,
    #[serde(default)]
    allow_passthrough_first: Option<bool>,
}

pub fn weight_merge_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "base": {
                "type": "string",
                "description": "Optional base checkpoint (model ID, directory, .safetensors, or .safetensors.index.json). Required for `ties` and `dare`, optional for `task_arithmetic`, forbidden for `slerp`."
            },
            "models": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
                "description": "Branch checkpoints to merge (model IDs, directories, .safetensors, or .safetensors.index.json)."
            },
            "method": {
                "type": "string",
                "enum": ["task_arithmetic", "ties", "dare", "slerp"],
                "description": "Streaming merge algorithm: `task_arithmetic`, `ties`, `dare`, or 2-branch `slerp`."
            },
            "weights": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Per-branch mixing weights (length must match `models`; defaults to uniform for `task_arithmetic` without base, or 1.0 per branch otherwise)."
            },
            "density": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "default": 0.5,
                "description": "TIES top-magnitude delta keep fraction in (0.0, 1.0]."
            },
            "lambda": {
                "type": "number",
                "default": 1.0,
                "description": "TIES outer scaling factor applied to elected deltas."
            },
            "drop_rate": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "default": 0.5,
                "description": "DARE Bernoulli delta drop rate in [0.0, 1.0)."
            },
            "seed": {
                "type": "integer",
                "minimum": 0,
                "default": 42,
                "description": "DARE deterministic SplitMix64 PRNG seed."
            },
            "t": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "default": 0.5,
                "description": "SLERP interpolation factor in [0.0, 1.0] between branch 0 and branch 1."
            },
            "output_dtype": {
                "type": "string",
                "enum": ["f32", "f16", "bf16"],
                "description": "Optional output dtype override for merged floating-point tensors (preserves reference dtype when omitted)."
            },
            "out_path": {
                "type": "string",
                "description": "Destination .safetensors file path (required when `dry_run` is false)."
            },
            "dry_run": {
                "type": "boolean",
                "default": false,
                "description": "Validate headers and return the merge plan without reading payloads or writing any output file."
            },
            "allow_passthrough_first": {
                "type": "boolean",
                "default": false,
                "description": "Allow non-float tensors that differ across branches to pass through branch 0's raw bytes instead of failing."
            }
        },
        "required": ["models", "method"],
        "additionalProperties": false
    })
}

pub fn weight_merge(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: WeightMergeArgs = args(a)?;
    if a.models.is_empty() {
        return Err(bad("weight_merge: `models` must contain at least one checkpoint"));
    }

    let base = match a.base.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(b) => Some(resolve_checkpoint_path(ctx, b)?),
        None => None,
    };
    let branches: Vec<PathBuf> = a
        .models
        .iter()
        .map(|m| resolve_checkpoint_path(ctx, m))
        .collect::<Result<_>>()?;
    let n = branches.len();

    let method = match a.method.as_str() {
        "task_arithmetic" => {
            let weights = a.weights.unwrap_or_else(|| {
                if base.is_some() {
                    vec![1.0; n]
                } else {
                    vec![1.0 / (n as f32); n]
                }
            });
            MergeMethod::TaskArithmetic { weights }
        }
        "ties" => {
            let weights = a.weights.unwrap_or_else(|| vec![1.0; n]);
            MergeMethod::Ties {
                weights,
                density: a.density.unwrap_or(0.5),
                lambda: a.lambda.unwrap_or(1.0),
            }
        }
        "dare" => {
            let weights = a.weights.unwrap_or_else(|| vec![1.0; n]);
            MergeMethod::Dare {
                weights,
                drop_rate: a.drop_rate.unwrap_or(0.5),
                seed: a.seed.unwrap_or(42),
            }
        }
        "slerp" => {
            if a.weights.is_some() {
                return Err(bad("weight_merge (slerp): use `t` instead of `weights`"));
            }
            MergeMethod::Slerp {
                t: a.t.unwrap_or(0.5),
            }
        }
        other => {
            return Err(bad(format!(
                "weight_merge: unknown method {other:?} (expected task_arithmetic, ties, dare, or slerp)"
            )));
        }
    };

    let output_dtype = match a.output_dtype.as_deref() {
        None => None,
        Some("f32") | Some("F32") => Some(MergeDtype::F32),
        Some("f16") | Some("F16") => Some(MergeDtype::F16),
        Some("bf16") | Some("BF16") => Some(MergeDtype::BF16),
        Some(other) => {
            return Err(bad(format!(
                "weight_merge: unknown output_dtype {other:?} (expected f32, f16, or bf16)"
            )));
        }
    };

    let dry_run = a.dry_run.unwrap_or(false);
    let output = a
        .out_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(crate::registry::expand_home);
    if !dry_run && output.is_none() {
        return Err(bad(
            "weight_merge: `out_path` is required when `dry_run` is false",
        ));
    }

    let req = MergeRequest {
        base,
        branches,
        output,
        method,
        output_dtype,
        dry_run,
        allow_passthrough_first: a.allow_passthrough_first.unwrap_or(false),
    };

    ctl.check()?;
    let report = run_weight_merge(&req, Some(&ctl.cancel)).map_err(|e| {
        if ctl.cancelled() {
            anyhow::Error::new(Cancelled)
        } else {
            bad(format!("weight_merge: {e:#}"))
        }
    })?;
    ctl.check()?;

    Ok(ctx.finish(
        "weight_merge",
        json!({
            "dry_run": report.dry_run,
            "method": report.method,
            "report": report,
        }),
        &[],
    ))
}

// ============================================================================
// 2. bookmark_manage
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BookmarkManageArgs {
    action: String,
    #[serde(default)]
    store: Option<String>,
    #[serde(default)]
    out_path: Option<String>,
    #[serde(default)]
    file: Option<String>,
    // Space parameters
    #[serde(default)]
    space: Option<String>,
    #[serde(default)]
    dimension: Option<usize>,
    #[serde(default)]
    dtype: Option<BookmarkDtype>,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    site: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    cascade: Option<bool>,
    // Bookmark parameters
    #[serde(default)]
    bookmark_id: Option<u32>,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    kind: Option<BookmarkKind>,
    #[serde(default)]
    shape: Option<Vec<usize>>,
    #[serde(default)]
    values: Option<Vec<f32>>,
    #[serde(default)]
    tags: Option<Vec<String>>,
    #[serde(default)]
    metadata: Option<Value>,
    // Hit trace parameters
    #[serde(default)]
    event_id: Option<String>,
    #[serde(default)]
    prompt_sha256: Option<String>,
    #[serde(default)]
    pooling: Option<String>,
    #[serde(default)]
    activation: Option<Vec<f32>>,
    #[serde(default)]
    metric: Option<SimilarityMetric>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    bottom_k: Option<usize>,
    #[serde(default)]
    retain_raw_activation: Option<bool>,
    #[serde(default)]
    persist: Option<bool>,
    // Bundle import parameters
    #[serde(default)]
    bundle: Option<BookmarkBundle>,
    #[serde(default)]
    mode: Option<ImportMode>,
}

pub fn bookmark_manage_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "add_space",
                    "list_spaces",
                    "delete_space",
                    "add",
                    "delete",
                    "record_hits",
                    "export_bundle",
                    "import_bundle",
                    "verify_integrity",
                    "gc_blobs"
                ],
                "description": "Bookmark store management action."
            },
            "store": {
                "type": "string",
                "description": "Bookmark store directory path (defaults to `<models_root>/.tachibana/bookmarks`)."
            },
            "out_path": {
                "type": "string",
                "description": "Export destination JSON file path for `export_bundle`."
            },
            "file": {
                "type": "string",
                "description": "Bundle JSON file path to import for `import_bundle`."
            },
            "space": {"type": "string", "description": "Registered vector space name."},
            "dimension": {"type": "integer", "minimum": 1, "description": "Vector space width for `add_space`."},
            "dtype": {
                "type": "string",
                "enum": ["f32", "f16", "bf16", "i8", "i4"],
                "default": "f32",
                "description": "Norm-preserving storage dtype for `add_space`."
            },
            "model_id": {"type": "string", "description": "Optional associated model identifier for `add_space`."},
            "site": {"type": "string", "description": "Optional activation site label for `add_space`."},
            "description": {"type": "string", "description": "Optional space description for `add_space`."},
            "cascade": {"type": "boolean", "default": false, "description": "When true, `delete_space` also deletes bookmarks and traces in that space."},
            "bookmark_id": {"type": "integer", "minimum": 1, "description": "Numeric bookmark ID for `delete`."},
            "label": {"type": "string", "description": "Bookmark label for `add`."},
            "kind": {
                "type": "string",
                "enum": ["vector", "subspace", "gram_matrix", "sparse_feature", "prototype"],
                "default": "vector",
                "description": "Representation kind for `add`."
            },
            "shape": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1},
                "description": "Explicit tensor shape (`[dim]`, `[rank, dim]`, or `[dim, dim]`) for `add`."
            },
            "values": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Row-major f32 payload values for `add`."
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Unlimited tag strings attached to a bookmark."
            },
            "metadata": {"type": "object", "description": "Arbitrary JSON metadata attached to a bookmark."},
            "event_id": {"type": "string", "description": "Inference event identifier for `record_hits`."},
            "prompt_sha256": {"type": "string", "description": "Prompt SHA-256 digest for `record_hits`."},
            "pooling": {"type": "string", "default": "last", "description": "Pooling label for `record_hits`."},
            "activation": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Activation vector of length `space.dimension` for `record_hits`."
            },
            "metric": {
                "type": "string",
                "enum": ["cosine", "dot"],
                "default": "cosine",
                "description": "Similarity/energy metric for `record_hits`."
            },
            "top_k": {"type": "integer", "minimum": 0, "default": 8, "description": "Highest positive hits retained in `record_hits`."},
            "bottom_k": {"type": "integer", "minimum": 0, "default": 4, "description": "Most negative/suppressing hits retained in `record_hits`."},
            "retain_raw_activation": {"type": "boolean", "default": false, "description": "Retain raw f32 activation bytes in content-addressed blob storage during `record_hits`."},
            "persist": {"type": "boolean", "default": true, "description": "Persist the activation trace to `store.json` during `record_hits`."},
            "bundle": {"type": "object", "description": "Inline lossless BookmarkBundle JSON payload for `import_bundle`."},
            "mode": {
                "type": "string",
                "enum": ["merge", "replace"],
                "default": "merge",
                "description": "Conflict-handling strategy for `import_bundle`."
            }
        },
        "required": ["action"],
        "additionalProperties": false
    })
}

pub fn bookmark_manage(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: BookmarkManageArgs = args(a)?;
    let store_dir = default_bookmarks_dir(ctx, a.store.as_deref());

    match a.action.as_str() {
        "list_spaces" => {
            if !store_dir.join("store.json").exists() {
                return Ok(ctx.finish(
                    "bookmark_manage",
                    json!({
                        "action": "list_spaces",
                        "spaces": [],
                        "count": 0,
                    }),
                    &[],
                ));
            }
            let store =
                BookmarkStore::open_read_only(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let spaces = store.list_spaces().map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "bookmark_manage",
                json!({
                    "action": "list_spaces",
                    "count": spaces.len(),
                    "spaces": spaces,
                }),
                &[],
            ))
        }
        "add_space" => {
            let name = a
                .space
                .ok_or_else(|| bad("bookmark_manage (add_space): `space` is required"))?;
            let dimension = a
                .dimension
                .ok_or_else(|| bad("bookmark_manage (add_space): `dimension` is required"))?;
            let store = BookmarkStore::open_at(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let spec = VectorSpaceSpec {
                name,
                dimension,
                dtype: a.dtype.unwrap_or_default(),
                model_id: a.model_id,
                site: a.site,
                description: a.description,
            };
            let space = store
                .register_space(spec)
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "bookmark_manage",
                json!({
                    "action": "add_space",
                    "space": space,
                }),
                &[],
            ))
        }
        "delete_space" => {
            let name = a
                .space
                .ok_or_else(|| bad("bookmark_manage (delete_space): `space` is required"))?;
            let store = BookmarkStore::open_at(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let deleted = store
                .delete_space(&name, a.cascade.unwrap_or(false))
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "bookmark_manage",
                json!({
                    "action": "delete_space",
                    "space": name,
                    "deleted": deleted,
                }),
                &[],
            ))
        }
        "add" => {
            let space = a
                .space
                .ok_or_else(|| bad("bookmark_manage (add): `space` is required"))?;
            let label = a
                .label
                .ok_or_else(|| bad("bookmark_manage (add): `label` is required"))?;
            let values = a
                .values
                .ok_or_else(|| bad("bookmark_manage (add): `values` array is required"))?;
            let store = BookmarkStore::open_at(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let req = AddBookmarkRequest {
                space,
                label,
                kind: a.kind.unwrap_or_default(),
                shape: a.shape,
                values,
                tags: a.tags.unwrap_or_default(),
                metadata: a.metadata.unwrap_or(Value::Null),
            };
            let bookmark = store.add_bookmark(req).map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "bookmark_manage",
                json!({
                    "action": "add",
                    "bookmark": bookmark,
                }),
                &[],
            ))
        }
        "delete" => {
            let id = a
                .bookmark_id
                .ok_or_else(|| bad("bookmark_manage (delete): `bookmark_id` is required"))?;
            let store = BookmarkStore::open_at(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let deleted = store
                .delete_bookmark(id)
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "bookmark_manage",
                json!({
                    "action": "delete",
                    "bookmark_id": id,
                    "deleted": deleted,
                }),
                &[],
            ))
        }
        "record_hits" => {
            let space = a
                .space
                .ok_or_else(|| bad("bookmark_manage (record_hits): `space` is required"))?;
            let event_id = a
                .event_id
                .ok_or_else(|| bad("bookmark_manage (record_hits): `event_id` is required"))?;
            let activation = a
                .activation
                .ok_or_else(|| bad("bookmark_manage (record_hits): `activation` is required"))?;
            let store = BookmarkStore::open_at(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let req = TraceHitsRequest {
                space,
                event_id,
                prompt_sha256: a.prompt_sha256.unwrap_or_default(),
                pooling: a.pooling.unwrap_or_else(|| "last".to_string()),
                activation,
                metric: a.metric.unwrap_or_default(),
                top_k: a.top_k.unwrap_or(8),
                bottom_k: a.bottom_k.unwrap_or(4),
                filter: None,
                retain_raw_activation: a.retain_raw_activation.unwrap_or(false),
                persist: a.persist.unwrap_or(true),
            };
            let trace = store.trace_hits(req).map_err(|e| bad(format!("{e:#}")))?;
            let top_hits = trace.top_hits().map_err(|e| bad(format!("{e:#}")))?;
            let bottom_hits = trace.bottom_hits().map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "bookmark_manage",
                json!({
                    "action": "record_hits",
                    "trace": trace,
                    "top_hits": top_hits,
                    "bottom_hits": bottom_hits,
                }),
                &[],
            ))
        }
        "export_bundle" => {
            let store = BookmarkStore::open_at(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let space_filter = a.space.as_deref();
            if let Some(out) = a.out_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let path = crate::registry::expand_home(out);
                let bundle = store
                    .export_bundle_to_file(&path, space_filter)
                    .map_err(|e| bad(format!("{e:#}")))?;
                Ok(ctx.finish(
                    "bookmark_manage",
                    json!({
                        "action": "export_bundle",
                        "out_path": path.display().to_string(),
                        "spaces": bundle.spaces.len(),
                        "bookmarks": bundle.bookmarks.len(),
                        "traces": bundle.traces.len(),
                        "blobs": bundle.blobs.len(),
                        "bundle": bundle,
                    }),
                    &[],
                ))
            } else {
                let bundle = store
                    .export_bundle(space_filter)
                    .map_err(|e| bad(format!("{e:#}")))?;
                Ok(ctx.finish(
                    "bookmark_manage",
                    json!({
                        "action": "export_bundle",
                        "spaces": bundle.spaces.len(),
                        "bookmarks": bundle.bookmarks.len(),
                        "traces": bundle.traces.len(),
                        "blobs": bundle.blobs.len(),
                        "bundle": bundle,
                    }),
                    &[],
                ))
            }
        }
        "import_bundle" => {
            let store = BookmarkStore::open_at(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let mode = a.mode.unwrap_or_default();
            let report = match (a.file, a.bundle) {
                (Some(_), Some(_)) => {
                    return Err(bad(
                        "bookmark_manage (import_bundle): give `file` or `bundle`, not both",
                    ));
                }
                (None, None) => {
                    return Err(bad(
                        "bookmark_manage (import_bundle): give either `file` or `bundle`",
                    ));
                }
                (Some(f), None) => {
                    let path = crate::registry::expand_home(f.trim());
                    store
                        .import_bundle_from_file(&path, mode)
                        .map_err(|e| bad(format!("{e:#}")))?
                }
                (None, Some(bundle)) => store
                    .import_bundle(&bundle, mode)
                    .map_err(|e| bad(format!("{e:#}")))?,
            };
            Ok(ctx.finish(
                "bookmark_manage",
                json!({
                    "action": "import_bundle",
                    "report": report,
                }),
                &[],
            ))
        }
        "verify_integrity" => {
            if !store_dir.join("store.json").exists() {
                return Ok(ctx.finish(
                    "bookmark_manage",
                    json!({
                        "action": "verify_integrity",
                        "report": {
                            "spaces": 0,
                            "bookmarks": 0,
                            "traces": 0,
                            "blobs_verified": 0,
                        },
                    }),
                    &[],
                ));
            }
            let store =
                BookmarkStore::open_read_only(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let report = store
                .verify_integrity()
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "bookmark_manage",
                json!({
                    "action": "verify_integrity",
                    "report": report,
                }),
                &[],
            ))
        }
        "gc_blobs" => {
            if !store_dir.exists() {
                return Ok(ctx.finish(
                    "bookmark_manage",
                    json!({
                        "action": "gc_blobs",
                        "removed_blobs": 0,
                    }),
                    &[],
                ));
            }
            let store = BookmarkStore::open_at(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let removed = store.gc_blobs().map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "bookmark_manage",
                json!({
                    "action": "gc_blobs",
                    "removed_blobs": removed,
                }),
                &[],
            ))
        }
        other => Err(bad(format!(
            "bookmark_manage: unknown action {other:?}"
        ))),
    }
}

// ============================================================================
// 3. bookmark_search (read-only Viewer op)
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BookmarkSearchArgs {
    action: String,
    #[serde(default)]
    store: Option<String>,
    #[serde(default)]
    space: Option<String>,
    #[serde(default)]
    bookmark_id: Option<u32>,
    #[serde(default)]
    kind: Option<BookmarkKind>,
    #[serde(default)]
    tags: Option<Vec<String>>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    vector: Option<Vec<f32>>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    threshold: Option<f64>,
    #[serde(default)]
    metric: Option<SimilarityMetric>,
    #[serde(default)]
    event_id: Option<String>,
    #[serde(default)]
    prompt_sha256: Option<String>,
}

pub fn bookmark_search_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "get", "neighbors", "similarity_matrix", "project_2d", "trace_hits"],
                "description": "Read-only bookmark query or analytics action."
            },
            "store": {
                "type": "string",
                "description": "Bookmark store directory path (defaults to `<models_root>/.tachibana/bookmarks`)."
            },
            "space": {"type": "string", "description": "Vector space name to filter or analyze."},
            "bookmark_id": {"type": "integer", "minimum": 1, "description": "Target bookmark ID for `get` or `neighbors`."},
            "kind": {
                "type": "string",
                "enum": ["vector", "subspace", "gram_matrix", "sparse_feature", "prototype"],
                "description": "Optional representation kind filter."
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Required tags filter (all listed tags must be present)."
            },
            "query": {"type": "string", "description": "Case-insensitive substring filter against bookmark labels."},
            "vector": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Query vector of length `space.dimension` for `neighbors` or non-persistent `trace_hits`."
            },
            "top_k": {"type": "integer", "minimum": 0, "default": 10, "description": "Maximum neighbors or traces to return."},
            "threshold": {"type": "number", "description": "Optional minimum similarity score threshold for `neighbors`."},
            "metric": {
                "type": "string",
                "enum": ["cosine", "dot"],
                "default": "cosine",
                "description": "Similarity/energy metric (`cosine` or `dot`)."
            },
            "event_id": {"type": "string", "description": "Optional event_id filter or label for `trace_hits`."},
            "prompt_sha256": {"type": "string", "description": "Optional prompt_sha256 filter or label for `trace_hits`."}
        },
        "required": ["action"],
        "additionalProperties": false
    })
}

fn build_bookmark_filter(
    kind: Option<BookmarkKind>,
    tags: Option<Vec<String>>,
    query: Option<String>,
) -> Option<BookmarkFilter> {
    let required_tags = tags.unwrap_or_default();
    if kind.is_none() && required_tags.is_empty() && query.is_none() {
        None
    } else {
        Some(BookmarkFilter {
            kind,
            required_tags,
            any_tags: Vec::new(),
            label_contains: query,
        })
    }
}

pub fn bookmark_search(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: BookmarkSearchArgs = args(a)?;
    let store_dir = default_bookmarks_dir(ctx, a.store.as_deref());
    let store_exists = store_dir.join("store.json").exists();
    let filter = build_bookmark_filter(a.kind, a.tags, a.query);

    match a.action.as_str() {
        "list" => {
            if !store_exists {
                return Ok(ctx.finish(
                    "bookmark_search",
                    json!({
                        "action": "list",
                        "count": 0,
                        "bookmarks": [],
                    }),
                    &[],
                ));
            }
            let store =
                BookmarkStore::open_read_only(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let bookmarks = store
                .list_bookmarks(a.space.as_deref(), filter.as_ref())
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "bookmark_search",
                json!({
                    "action": "list",
                    "count": bookmarks.len(),
                    "bookmarks": bookmarks,
                }),
                &[],
            ))
        }
        "get" => {
            let id = a
                .bookmark_id
                .ok_or_else(|| bad("bookmark_search (get): `bookmark_id` is required"))?;
            if !store_exists {
                return Ok(ctx.finish(
                    "bookmark_search",
                    json!({
                        "action": "get",
                        "found": false,
                        "bookmark": null,
                    }),
                    &[],
                ));
            }
            let store =
                BookmarkStore::open_read_only(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            match store.get_bookmark(id).map_err(|e| bad(format!("{e:#}")))? {
                Some(bm) => {
                    let values = store
                        .decode_bookmark(&bm)
                        .map_err(|e| bad(format!("{e:#}")))?;
                    Ok(ctx.finish(
                        "bookmark_search",
                        json!({
                            "action": "get",
                            "found": true,
                            "bookmark": bm,
                            "values": values,
                        }),
                        &[],
                    ))
                }
                None => Ok(ctx.finish(
                    "bookmark_search",
                    json!({
                        "action": "get",
                        "found": false,
                        "bookmark": null,
                    }),
                    &[],
                )),
            }
        }
        "neighbors" => {
            let space = a
                .space
                .ok_or_else(|| bad("bookmark_search (neighbors): `space` is required"))?;
            let query = match (a.vector, a.bookmark_id) {
                (Some(_), Some(_)) => {
                    return Err(bad(
                        "bookmark_search (neighbors): give `vector` or `bookmark_id`, not both",
                    ));
                }
                (None, None) => {
                    return Err(bad(
                        "bookmark_search (neighbors): give either `vector` or `bookmark_id`",
                    ));
                }
                (Some(vector), None) => NeighborQuery::Vector { vector },
                (None, Some(id)) => NeighborQuery::BookmarkId { id },
            };
            if !store_exists {
                return Err(bad(format!(
                    "bookmark_search (neighbors): bookmark store not initialized at {}",
                    store_dir.display()
                )));
            }
            let store =
                BookmarkStore::open_read_only(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let metric = a.metric.unwrap_or_default();
            let top_k = a.top_k.unwrap_or(10);
            let neighbors = store
                .neighbors(&space, &query, metric, top_k, a.threshold, filter.as_ref())
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "bookmark_search",
                json!({
                    "action": "neighbors",
                    "space": space,
                    "metric": metric,
                    "count": neighbors.len(),
                    "neighbors": neighbors,
                }),
                &[],
            ))
        }
        "similarity_matrix" => {
            let space = a
                .space
                .ok_or_else(|| bad("bookmark_search (similarity_matrix): `space` is required"))?;
            if !store_exists {
                return Err(bad(format!(
                    "bookmark_search (similarity_matrix): bookmark store not initialized at {}",
                    store_dir.display()
                )));
            }
            let store =
                BookmarkStore::open_read_only(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let metric = a.metric.unwrap_or_default();
            let report = store
                .similarity_matrix(&space, metric, filter.as_ref())
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "bookmark_search",
                json!({
                    "action": "similarity_matrix",
                    "report": report,
                }),
                &[],
            ))
        }
        "project_2d" => {
            let space = a
                .space
                .ok_or_else(|| bad("bookmark_search (project_2d): `space` is required"))?;
            if !store_exists {
                return Err(bad(format!(
                    "bookmark_search (project_2d): bookmark store not initialized at {}",
                    store_dir.display()
                )));
            }
            let store =
                BookmarkStore::open_read_only(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let report = store
                .project_2d(&space, filter.as_ref())
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "bookmark_search",
                json!({
                    "action": "project_2d",
                    "report": report,
                }),
                &[],
            ))
        }
        "trace_hits" => {
            if let Some(vector) = a.vector {
                // Read-only ephemeral hit trace scoring (persist=false, retain_raw_activation=false).
                let space = a.space.ok_or_else(|| {
                    bad("bookmark_search (trace_hits): `space` is required when scoring `vector`")
                })?;
                if !store_exists {
                    return Err(bad(format!(
                        "bookmark_search (trace_hits): bookmark store not initialized at {}",
                        store_dir.display()
                    )));
                }
                let store =
                    BookmarkStore::open_read_only(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
                let top_k = a.top_k.unwrap_or(10);
                let req = TraceHitsRequest {
                    space,
                    event_id: a.event_id.unwrap_or_else(|| "query".to_string()),
                    prompt_sha256: a.prompt_sha256.unwrap_or_default(),
                    pooling: "query".to_string(),
                    activation: vector,
                    metric: a.metric.unwrap_or_default(),
                    top_k,
                    bottom_k: top_k.min(8),
                    filter,
                    retain_raw_activation: false,
                    persist: false,
                };
                let trace = store.trace_hits(req).map_err(|e| bad(format!("{e:#}")))?;
                let top_hits = trace.top_hits().map_err(|e| bad(format!("{e:#}")))?;
                let bottom_hits = trace.bottom_hits().map_err(|e| bad(format!("{e:#}")))?;
                return Ok(ctx.finish(
                    "bookmark_search",
                    json!({
                        "action": "trace_hits",
                        "trace": trace,
                        "top_hits": top_hits,
                        "bottom_hits": bottom_hits,
                    }),
                    &[],
                ));
            }

            if !store_exists {
                return Ok(ctx.finish(
                    "bookmark_search",
                    json!({
                        "action": "trace_hits",
                        "count": 0,
                        "traces": [],
                    }),
                    &[],
                ));
            }
            let store =
                BookmarkStore::open_read_only(&store_dir).map_err(|e| bad(format!("{e:#}")))?;
            let mut traces = store
                .list_traces(a.space.as_deref(), None)
                .map_err(|e| bad(format!("{e:#}")))?;
            if let Some(ev) = a.event_id.as_deref() {
                traces.retain(|t| t.event_id == ev);
            }
            if let Some(psha) = a.prompt_sha256.as_deref() {
                traces.retain(|t| t.prompt_sha256 == psha);
            }
            if let Some(lim) = a.top_k {
                if traces.len() > lim {
                    let start = traces.len() - lim;
                    traces = traces.split_off(start);
                }
            }
            Ok(ctx.finish(
                "bookmark_search",
                json!({
                    "action": "trace_hits",
                    "count": traces.len(),
                    "traces": traces,
                }),
                &[],
            ))
        }
        other => Err(bad(format!(
            "bookmark_search: unknown action {other:?}"
        ))),
    }
}

// ============================================================================
// 4. eval_receipt
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvalReceiptArgs {
    action: String,
    #[serde(default)]
    store: Option<String>,
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    out_path: Option<String>,
    #[serde(default)]
    items: Option<Vec<Value>>,
    #[serde(default)]
    item: Option<Value>,
    #[serde(default)]
    expected_total_leaves: Option<u64>,
    #[serde(default)]
    leaf_index: Option<usize>,
    #[serde(default)]
    proof: Option<MerkleProof>,
    #[serde(default)]
    receipt: Option<EvalReceipt>,
    #[serde(default)]
    receipt_id: Option<String>,
    #[serde(default)]
    expected_pubkey: Option<String>,
    #[serde(default)]
    gates: Option<Vec<PolicyGate>>,
    #[serde(default)]
    pubkey: Option<String>,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    overwrite: Option<bool>,
    #[serde(default)]
    op_name: Option<String>,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    model_sha256: Option<String>,
    #[serde(default)]
    tokenizer_sha256: Option<String>,
    #[serde(default)]
    dataset_merkle_root: Option<String>,
    #[serde(default)]
    metrics: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    metadata: Option<BTreeMap<String, String>>,
}

pub fn eval_receipt_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "keygen",
                    "rotate_key",
                    "revoke_key",
                    "trust_list",
                    "merkle_build",
                    "merkle_prove",
                    "merkle_verify",
                    "sign",
                    "verify"
                ],
                "description": "Provenance action. Privileged actions (`keygen`, `rotate_key`, `revoke_key`, `sign`) require role `operator` or `admin`."
            },
            "store": {
                "type": "string",
                "description": "Provenance store directory path (defaults to `<models_root>/.tachibana/provenance`)."
            },
            "file": {
                "type": "string",
                "description": "JSONL dataset file path for `merkle_build`, `merkle_prove`, or optional root computation during `sign`."
            },
            "out_path": {
                "type": "string",
                "description": "Optional receipt output JSON file path written by `sign`."
            },
            "items": {
                "type": "array",
                "items": {},
                "description": "JSON dataset items for `merkle_build`, `merkle_prove`, or optional root computation during `sign`."
            },
            "item": {
                "description": "Optional JSON dataset item verified against `proof.leaf_hash` (`SHA256(0x00 || canonical_json(item))`) during `merkle_verify`."
            },
            "expected_total_leaves": {
                "type": "integer",
                "minimum": 1,
                "description": "Optional expected total leaf count enforced during `merkle_verify` (required as `1` when verifying a single-leaf proof without `item`)."
            },
            "leaf_index": {
                "type": "integer",
                "minimum": 0,
                "description": "Sorted deduplicated leaf index for `merkle_prove`."
            },
            "proof": {
                "type": "object",
                "description": "RFC-6962 `MerkleProof` object for `merkle_verify`."
            },
            "receipt": {
                "type": "object",
                "description": "Inline signed `EvalReceipt` object for `verify`."
            },
            "receipt_id": {
                "type": "string",
                "description": "64-char lowercase hex receipt ID stored in `store` for `verify`."
            },
            "expected_pubkey": {
                "type": "string",
                "description": "Optional pinned Ed25519 public key (`ed25519:<hex>`) enforced without rotation graph traversal during `verify`."
            },
            "gates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "metric": {"type": "string"},
                        "op": {"type": "string", "enum": ["<=", "<", ">=", ">", "=="]},
                        "threshold": {"type": "number"}
                    },
                    "required": ["metric", "op", "threshold"],
                    "additionalProperties": false
                },
                "description": "Optional declarative metric policy gates evaluated fail-closed during `verify`."
            },
            "pubkey": {
                "type": "string",
                "description": "Canonical Ed25519 public key (`ed25519:<64-hex>`) for `revoke_key`."
            },
            "label": {
                "type": "string",
                "description": "Human-readable root key label recorded in `trust.json` by `keygen`."
            },
            "reason": {
                "type": "string",
                "description": "Audit reason recorded in the dual-signed rotation certificate by `rotate_key`."
            },
            "overwrite": {
                "type": "boolean",
                "default": false,
                "description": "Allow `keygen` to replace an existing `keys/signing.key`."
            },
            "op_name": {"type": "string", "description": "Evaluated operation name bound into a signed receipt."},
            "model_id": {"type": "string", "description": "Model identifier bound into a signed receipt."},
            "model_sha256": {"type": "string", "description": "Model weights SHA-256 bound into a signed receipt."},
            "tokenizer_sha256": {"type": "string", "description": "Tokenizer SHA-256 bound into a signed receipt (defaults to context tokenizer)."},
            "dataset_merkle_root": {"type": "string", "description": "64-char lowercase hex RFC-6962 dataset Merkle root (for `sign` and `merkle_verify`)."},
            "metrics": {
                "type": "object",
                "additionalProperties": {"type": "number"},
                "description": "Finite IEEE-754 metric map bound into a signed receipt."
            },
            "metadata": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "description": "String key-value metadata map bound into a signed receipt."
            }
        },
        "required": ["action"],
        "additionalProperties": false
    })
}

fn build_merkle_tree_from_args(file: Option<&str>, items: Option<&[Value]>) -> Result<MerkleTree> {
    match (file.map(str::trim).filter(|s| !s.is_empty()), items) {
        (Some(_), Some(_)) => Err(bad("eval_receipt: give `file` or `items`, not both")),
        (None, None) => Err(bad("eval_receipt: give either `file` or `items`")),
        (Some(f), None) => {
            let path = crate::registry::expand_home(f);
            MerkleTree::from_jsonl_file(&path).map_err(|e| bad(format!("{e:#}")))
        }
        (None, Some(arr)) => {
            MerkleTree::from_json_items(arr).map_err(|e| bad(format!("{e:#}")))
        }
    }
}

pub fn eval_receipt(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: EvalReceiptArgs = args(a)?;
    let store_dir = default_provenance_dir(ctx, a.store.as_deref());
    let ps = ProvenanceStore::new(&store_dir);

    match a.action.as_str() {
        "keygen" => {
            require_operator_for_provenance("keygen")?;
            let key = ps
                .generate_signing_key(a.overwrite.unwrap_or(false))
                .map_err(|e| bad(format!("{e:#}")))?;
            let label = a.label.unwrap_or_else(|| "default".to_string());
            let mut trust = ps.load_trust_store().map_err(|e| bad(format!("{e:#}")))?;
            let trusted_root = trust
                .add_trusted_root(key.pubkey(), label.clone())
                .map_err(|e| bad(format!("{e:#}")))?;
            ps.save_trust_store(&trust)
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "eval_receipt",
                json!({
                    "action": "keygen",
                    "pubkey": key.pubkey(),
                    "identity_id": key.identity_id(),
                    "label": label,
                    "trusted_root": trusted_root,
                    "trusted_roots_count": trust.trusted_roots.len(),
                }),
                &[],
            ))
        }
        "rotate_key" => {
            require_operator_for_provenance("rotate_key")?;
            let old_key = ps
                .load_signing_key()
                .map_err(|e| bad(format!("eval_receipt (rotate_key): {e:#}")))?;
            let mut trust = ps.load_trust_store().map_err(|e| bad(format!("{e:#}")))?;

            // Locate the root identity and next monotonic rotation seq for `old_key`.
            let (root_pubkey, next_seq) = if let Some(root) = trust
                .trusted_roots
                .iter()
                .find(|r| r.pubkey == old_key.pubkey())
            {
                let max_seq = trust
                    .rotations
                    .iter()
                    .filter(|c| c.root_identity_id == root.identity_id)
                    .map(|c| c.seq)
                    .max()
                    .unwrap_or(0);
                (root.pubkey.clone(), max_seq + 1)
            } else if let Some(prev_cert) = trust
                .rotations
                .iter()
                .rev()
                .find(|c| c.new_pubkey == old_key.pubkey())
            {
                let root = trust
                    .trusted_roots
                    .iter()
                    .find(|r| {
                        derive_identity_id(&r.pubkey)
                            .map(|id| id == prev_cert.root_identity_id)
                            .unwrap_or(false)
                    })
                    .ok_or_else(|| {
                        bad("eval_receipt (rotate_key): current signing key has no matching trusted root")
                    })?;
                let max_seq = trust
                    .rotations
                    .iter()
                    .filter(|c| c.root_identity_id == prev_cert.root_identity_id)
                    .map(|c| c.seq)
                    .max()
                    .unwrap_or(prev_cert.seq);
                (root.pubkey.clone(), max_seq + 1)
            } else {
                // Bootstrap trust anchor for an existing key if not yet registered.
                let label = a.label.unwrap_or_else(|| "rotated-root".to_string());
                trust
                    .add_trusted_root(old_key.pubkey(), label)
                    .map_err(|e| bad(format!("{e:#}")))?;
                (old_key.pubkey().to_string(), 1)
            };

            let new_key = SigningKey::generate().map_err(|e| bad(format!("{e:#}")))?;
            let reason = a
                .reason
                .unwrap_or_else(|| "operator key rotation".to_string());
            let cert = issue_rotation_cert(&old_key, &new_key, &root_pubkey, next_seq, reason)
                .map_err(|e| bad(format!("{e:#}")))?;
            trust
                .add_rotation(cert.clone())
                .map_err(|e| bad(format!("{e:#}")))?;
            ps.save_trust_store(&trust)
                .map_err(|e| bad(format!("{e:#}")))?;
            new_key
                .save_to_store(ps.root(), true)
                .map_err(|e| bad(format!("{e:#}")))?;

            Ok(ctx.finish(
                "eval_receipt",
                json!({
                    "action": "rotate_key",
                    "old_pubkey": old_key.pubkey(),
                    "new_pubkey": new_key.pubkey(),
                    "root_pubkey": root_pubkey,
                    "seq": next_seq,
                    "rotation_cert": cert,
                }),
                &[],
            ))
        }
        "revoke_key" => {
            require_operator_for_provenance("revoke_key")?;
            let pubkey = a
                .pubkey
                .ok_or_else(|| bad("eval_receipt (revoke_key): `pubkey` is required"))?;
            let mut trust = ps.load_trust_store().map_err(|e| bad(format!("{e:#}")))?;
            trust
                .revoke_pubkey(&pubkey)
                .map_err(|e| bad(format!("{e:#}")))?;
            ps.save_trust_store(&trust)
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "eval_receipt",
                json!({
                    "action": "revoke_key",
                    "pubkey": pubkey,
                    "revoked_count": trust.revoked_pubkeys.len(),
                }),
                &[],
            ))
        }
        "trust_list" => {
            let trust = ps.load_trust_store().map_err(|e| bad(format!("{e:#}")))?;
            let receipt_ids = ps.list_receipt_ids().map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "eval_receipt",
                json!({
                    "action": "trust_list",
                    "trust_store": trust,
                    "receipt_ids": receipt_ids,
                }),
                &[],
            ))
        }
        "merkle_build" => {
            let tree = build_merkle_tree_from_args(a.file.as_deref(), a.items.as_deref())?;
            let leaf_hashes: Vec<String> = tree.leaf_hashes().iter().map(hex::encode).collect();
            Ok(ctx.finish(
                "eval_receipt",
                json!({
                    "action": "merkle_build",
                    "root": tree.root_hex(),
                    "leaf_count": tree.len(),
                    "leaf_hashes": leaf_hashes,
                }),
                &[],
            ))
        }
        "merkle_prove" => {
            let leaf_index = a
                .leaf_index
                .ok_or_else(|| bad("eval_receipt (merkle_prove): `leaf_index` is required"))?;
            let tree = build_merkle_tree_from_args(a.file.as_deref(), a.items.as_deref())?;
            let proof = tree
                .proof_for_index(leaf_index)
                .map_err(|e| bad(format!("{e:#}")))?;
            Ok(ctx.finish(
                "eval_receipt",
                json!({
                    "action": "merkle_prove",
                    "root": tree.root_hex(),
                    "proof": proof,
                }),
                &[],
            ))
        }
        "merkle_verify" => {
            let proof = a
                .proof
                .ok_or_else(|| bad("eval_receipt (merkle_verify): `proof` is required"))?;
            let expected_root = a.dataset_merkle_root.ok_or_else(|| {
                bad("eval_receipt (merkle_verify): `dataset_merkle_root` is required")
            })?;
            let res: Result<()> = (|| {
                if let Some(expected_total) = a.expected_total_leaves {
                    if (proof.total_leaves as u64) != expected_total {
                        anyhow::bail!(
                            "merkle proof total_leaves mismatch: expected {expected_total}, got {}",
                            proof.total_leaves
                        );
                    }
                }
                if let Some(ref item) = a.item {
                    verify_json_item_inclusion(item, &proof, &expected_root)
                } else {
                    if proof.total_leaves == 1 && a.expected_total_leaves != Some(1) {
                        anyhow::bail!(
                            "single-leaf proof requires either item payload or explicit expected_total_leaves = 1"
                        );
                    }
                    verify_merkle_proof_detailed(&proof, &expected_root)
                }
            })();
            Ok(ctx.finish(
                "eval_receipt",
                json!({
                    "action": "merkle_verify",
                    "valid": res.is_ok(),
                    "expected_root": expected_root,
                    "error": res.err().map(|e| format!("{e:#}")),
                }),
                &[],
            ))
        }
        "sign" => {
            require_operator_for_provenance("sign")?;
            let key = ps
                .load_signing_key()
                .map_err(|e| bad(format!("eval_receipt (sign): {e:#}")))?;
            let model_id = a.model_id.unwrap_or_default();
            let model_sha256 = match a.model_sha256 {
                Some(s) => s,
                None if !model_id.is_empty() => ctx
                    .resolve(&model_id)
                    .ok()
                    .and_then(|e| ctx.weights_hash(&e).ok())
                    .map(|h| h.sha256)
                    .unwrap_or_default(),
                None => String::new(),
            };
            let tokenizer_sha256 = a
                .tokenizer_sha256
                .unwrap_or_else(|| ctx.tok_hash.sha256.clone());
            let dataset_merkle_root = match a.dataset_merkle_root {
                Some(r) => r,
                None if a.file.is_some() || a.items.is_some() => {
                    build_merkle_tree_from_args(a.file.as_deref(), a.items.as_deref())?.root_hex()
                }
                None => hex::encode(merkle_empty_root()),
            };
            let payload = ReceiptPayload {
                op_name: a.op_name.unwrap_or_else(|| "eval".to_string()),
                schema: SCHEMA_EVAL_RECEIPT.to_string(),
                model_id,
                model_sha256,
                tokenizer_sha256,
                dataset_merkle_root,
                metrics: a.metrics.unwrap_or_default(),
                metadata: a.metadata.unwrap_or_default(),
            };
            let receipt = sign_receipt(payload, &key).map_err(|e| bad(format!("{e:#}")))?;
            ps.save_receipt(&receipt)
                .map_err(|e| bad(format!("{e:#}")))?;

            let out_path_written = if let Some(out) = a
                .out_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let dest = crate::registry::expand_home(out);
                write_json_file_atomic(&dest, &receipt)
                    .map_err(|e| bad(format!("writing receipt to {}: {e:#}", dest.display())))?;
                Some(dest.display().to_string())
            } else {
                None
            };

            Ok(ctx.finish(
                "eval_receipt",
                json!({
                    "action": "sign",
                    "receipt_id": receipt.envelope.receipt_id,
                    "out_path": out_path_written,
                    "receipt": receipt,
                }),
                &[],
            ))
        }
        "verify" => {
            let receipt = match (a.receipt, a.receipt_id) {
                (Some(_), Some(_)) => {
                    return Err(bad(
                        "eval_receipt (verify): give `receipt` or `receipt_id`, not both",
                    ));
                }
                (None, None) => {
                    return Err(bad(
                        "eval_receipt (verify): give either `receipt` or `receipt_id`",
                    ));
                }
                (Some(r), None) => r,
                (None, Some(id)) => ps.load_receipt(&id).map_err(|e| bad(format!("{e:#}")))?,
            };
            let trust = ps.load_trust_store().map_err(|e| bad(format!("{e:#}")))?;
            let verification = match a.gates {
                Some(gates) => {
                    verify_receipt_with_gates(&receipt, &trust, a.expected_pubkey.as_deref(), &gates)
                }
                None => verify_receipt(&receipt, &trust, a.expected_pubkey.as_deref()),
            };
            Ok(ctx.finish(
                "eval_receipt",
                json!({
                    "action": "verify",
                    "receipt_id": receipt.envelope.receipt_id,
                    "valid": verification.valid,
                    "verification": verification,
                }),
                &[],
            ))
        }
        other => Err(bad(format!("eval_receipt: unknown action {other:?}"))),
    }
}

// ============================================================================
// 5. neuron_carve
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NeuronCarveArgs {
    action: String,
    // plan_and_eval fields
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompts: Option<Vec<String>>,
    #[serde(default)]
    calib_tokens: Option<Vec<Vec<u32>>>,
    #[serde(default)]
    eval_prompts: Option<Vec<String>>,
    #[serde(default)]
    eval_tokens: Option<Vec<Vec<u32>>>,
    #[serde(default)]
    keep_ratio: Option<f32>,
    #[serde(default)]
    keep_k: Option<usize>,
    #[serde(default)]
    keep_k_per_layer: Option<BTreeMap<usize, usize>>,
    #[serde(default)]
    ridge_lambda: Option<f64>,
    #[serde(default)]
    layers: Option<Vec<usize>>,
    #[serde(default)]
    quant: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
    // gram_union fields
    #[serde(default)]
    domains: Option<Vec<GramSummary>>,
    // sketch_subspace fields
    #[serde(default)]
    vectors: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    matrix: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    domain_bases: Option<Vec<DomainBasis>>,
    #[serde(default)]
    rank: Option<usize>,
    #[serde(default)]
    sketch_dim: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    center: Option<bool>,
    #[serde(default)]
    charts: Option<Vec<SubspaceChart>>,
    #[serde(default)]
    ood_threshold: Option<f64>,
}

pub fn neuron_carve_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["plan_and_eval", "gram_union", "sketch_subspace"],
                "description": "0-SGD neuron carving (`plan_and_eval`), additive Gram pooling + Cholesky union (`gram_union`), or FWHT/SRHT subspace sketching & energy routing (`sketch_subspace`)."
            },
            "model": {
                "type": "string",
                "description": "Library model ID or model directory for `plan_and_eval`."
            },
            "prompts": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Calibration prompt strings tokenized via the model tokenizer for `plan_and_eval`."
            },
            "calib_tokens": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "integer", "minimum": 0}},
                "description": "Optional pre-tokenized calibration sequences for `plan_and_eval`."
            },
            "eval_prompts": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional held-out prompt strings for out-of-sample CE/KL evaluation in `plan_and_eval`."
            },
            "eval_tokens": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "integer", "minimum": 0}},
                "description": "Optional pre-tokenized held-out evaluation sequences for `plan_and_eval`."
            },
            "keep_ratio": {
                "type": "number",
                "minimum": 0.01,
                "maximum": 1.0,
                "default": 0.75,
                "description": "Fraction of hidden MLP neurons retained per block in `(0.0, 1.0]`."
            },
            "keep_k": {
                "type": "integer",
                "minimum": 1,
                "description": "Uniform explicit surviving neuron count per selected layer (overrides `keep_ratio`)."
            },
            "keep_k_per_layer": {
                "type": "object",
                "additionalProperties": {"type": "integer", "minimum": 1},
                "description": "Optional per-layer explicit surviving neuron counts (`{layer_idx: keep_k}`)."
            },
            "ridge_lambda": {
                "type": "number",
                "minimum": 0.0,
                "default": 0.01,
                "description": "Parent-anchored Ridge penalty `lambda >= 0.0`."
            },
            "layers": {
                "type": "array",
                "items": {"type": "integer", "minimum": 0},
                "description": "Optional subset of transformer layer indices to carve."
            },
            "quant": {
                "type": "string",
                "enum": ["fp32", "n64"],
                "default": "fp32",
                "description": "Precision mode used during calibration and evaluation (`fp32` or `n64`)."
            },
            "top_k": {
                "type": "integer",
                "minimum": 1,
                "description": "Optional MoE active expert top-k override for `plan_and_eval`."
            },
            "domains": {
                "type": "array",
                "items": {"type": "object"},
                "description": "Per-domain `GramSummary` sufficient statistics `{domain, dim_in, dim_out, n_samples, gram_xtx, rhs_xty}` for `gram_union`."
            },
            "matrix": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}},
                "description": "Row-major `[n_samples, dim]` activation matrix to sketch in `sketch_subspace`."
            },
            "vectors": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}},
                "description": "Query vectors to route across subspace charts (or sample rows when `matrix`, `charts`, and `domain_bases` are omitted) in `sketch_subspace`."
            },
            "domain_bases": {
                "type": "array",
                "items": {"type": "object"},
                "description": "Per-domain `DomainBasis` objects for energy-balanced union SVD in `sketch_subspace`."
            },
            "rank": {
                "type": "integer",
                "minimum": 1,
                "default": 8,
                "description": "Target subspace basis rank for `sketch_subspace`."
            },
            "sketch_dim": {
                "type": "integer",
                "minimum": 1,
                "description": "Optional SRHT sketch row count `s` for `sketch_subspace`."
            },
            "seed": {
                "type": "integer",
                "minimum": 0,
                "description": "Deterministic SplitMix64 seed for SRHT sketching."
            },
            "center": {
                "type": "boolean",
                "default": true,
                "description": "Mean-center sample rows before SRHT covariance sketching."
            },
            "charts": {
                "type": "array",
                "items": {"type": "object"},
                "description": "Named orthonormal `SubspaceChart` objects for subspace energy routing in `sketch_subspace`."
            },
            "ood_threshold": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "default": 0.5,
                "description": "Minimum projected energy ratio required before OOD bailout in `sketch_subspace`."
            }
        },
        "required": ["action"],
        "additionalProperties": false
    })
}

pub fn neuron_carve(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: NeuronCarveArgs = args(a)?;

    match a.action.as_str() {
        "plan_and_eval" => {
            let model_ref = a
                .model
                .ok_or_else(|| bad("neuron_carve (plan_and_eval): `model` is required"))?;
            let (entry, m) = ctx.model(&model_ref)?;
            let _hold = ctx.hold_sessions(&m, 0, 1, &format!("neuron_carve on {}", entry.id))?;

            let mut calib_tokens = a.calib_tokens.unwrap_or_default();
            if let Some(prompts) = a.prompts {
                calib_tokens.extend(prompts.iter().map(|p| ctx.tok.encode(p, true, false)));
            }
            if calib_tokens.is_empty() {
                return Err(bad(
                    "neuron_carve (plan_and_eval): provide `prompts` and/or `calib_tokens`",
                ));
            }

            let mut eval_tokens = a.eval_tokens.unwrap_or_default();
            if let Some(ep) = a.eval_prompts {
                eval_tokens.extend(ep.iter().map(|p| ctx.tok.encode(p, true, false)));
            }

            let quant = match a.quant.as_deref() {
                None => Quant::Fp32,
                Some(s) => {
                    let q = parse_quant(Some(s))?;
                    if q == QuantMode::FP32 {
                        Quant::Fp32
                    } else {
                        Quant::N64
                    }
                }
            };

            let mut keep_k_per_layer = a.keep_k_per_layer.unwrap_or_default();
            if let Some(k) = a.keep_k {
                let target_layers: Vec<usize> = match &a.layers {
                    Some(ls) => ls.clone(),
                    None => (0..m.cfg.n_layers).collect(),
                };
                for l in target_layers {
                    keep_k_per_layer.entry(l).or_insert(k);
                }
            }

            let spec = CarveModelSpec {
                calib_tokens,
                eval_tokens,
                keep_ratio: a.keep_ratio.map(f64::from).unwrap_or(DEFAULT_KEEP_RATIO),
                keep_k_per_layer,
                layers: a.layers,
                ridge_lambda: a.ridge_lambda.unwrap_or(DEFAULT_RIDGE_LAMBDA),
                quant,
                top_k: a.top_k,
                carve_moe_shared: true,
                carve_moe_experts: true,
                min_expert_tokens: 4,
            };

            ctl.check()?;
            let report = run_plan_and_eval(&m, &spec, Some(&ctl.cancel))
                .map_err(|e| bad(format!("neuron_carve: {e:#}")))?
                .ok_or_else(|| anyhow::Error::new(Cancelled))?;
            ctl.check()?;

            Ok(ctx.finish(
                "neuron_carve",
                json!({
                    "action": "plan_and_eval",
                    "model": entry.id,
                    "report": report,
                }),
                &[&entry],
            ))
        }
        "gram_union" => {
            let summaries = a
                .domains
                .ok_or_else(|| bad("neuron_carve (gram_union): `domains` array is required"))?;
            let req = GramUnionRequest {
                summaries,
                ridge_lambda: a.ridge_lambda.unwrap_or(DEFAULT_RIDGE_LAMBDA),
            };
            let report = run_gram_union(&req).map_err(|e| bad(format!("neuron_carve: {e:#}")))?;
            Ok(ctx.finish(
                "neuron_carve",
                json!({
                    "action": "gram_union",
                    "report": report,
                }),
                &[],
            ))
        }
        "sketch_subspace" => {
            let matrix = a.matrix.unwrap_or_default();
            let domain_bases = a.domain_bases.unwrap_or_default();
            let charts = a.charts.unwrap_or_default();
            let vectors = a.vectors.unwrap_or_default();

            let (samples, query_vectors) =
                if matrix.is_empty() && domain_bases.is_empty() && charts.is_empty() {
                    (vectors, Vec::new())
                } else {
                    (matrix, vectors)
                };

            let req = SketchSubspaceRequest {
                samples,
                sketch_dim: a.sketch_dim,
                rank: a.rank.unwrap_or(8),
                seed: a.seed.unwrap_or(DEFAULT_SKETCH_SEED),
                center: a.center.unwrap_or(true),
                domain_bases,
                charts,
                query_vectors,
                ood_threshold: a.ood_threshold.unwrap_or(0.5),
            };
            let report =
                run_sketch_subspace(&req).map_err(|e| bad(format!("neuron_carve: {e:#}")))?;
            Ok(ctx.finish(
                "neuron_carve",
                json!({
                    "action": "sketch_subspace",
                    "report": report,
                }),
                &[],
            ))
        }
        other => Err(bad(format!(
            "neuron_carve: unknown action {other:?} (expected plan_and_eval, gram_union, or sketch_subspace)"
        ))),
    }
}

// ============================================================================
// 6. quant_policy (read-only Viewer op)
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct QuantPolicyArgs {
    action: String,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    target: Option<String>,
    #[serde(default)]
    container: Option<String>,
}

pub fn quant_policy_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["evaluate", "sweep", "matrix", "list_schemes"],
                "description": "Quantization policy query: single pair (`evaluate`), source-to-all (`sweep`), full N x N (`matrix`), or scheme catalog (`list_schemes`)."
            },
            "source": {
                "type": "string",
                "description": "Source/parent quantization scheme (e.g. `fp16`, `bf16`, `q4_k`, `ud-q4_k_m`, `n64-qat`). Required for `evaluate` and `sweep`."
            },
            "target": {
                "type": "string",
                "description": "Target quantization scheme for `evaluate`."
            },
            "container": {
                "type": "string",
                "enum": ["safetensors", "gguf", "lnm2", "onnx", "npz"],
                "default": "gguf",
                "description": "Target binary container format."
            }
        },
        "required": ["action"],
        "additionalProperties": false
    })
}

pub fn quant_policy(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: QuantPolicyArgs = args(a)?;
    let container = match a.container.as_deref() {
        None => ContainerFormat::Gguf,
        Some(raw) => ContainerFormat::parse(raw).ok_or_else(|| {
            bad(format!(
                "quant_policy: unknown container {raw:?} (expected safetensors, gguf, lnm2, onnx, or npz)"
            ))
        })?,
    };

    match a.action.as_str() {
        "evaluate" => {
            let source = a
                .source
                .ok_or_else(|| bad("quant_policy (evaluate): `source` is required"))?;
            let target = a
                .target
                .ok_or_else(|| bad("quant_policy (evaluate): `target` is required"))?;
            let decision = evaluate_conversion(&source, &target, container)
                .map_err(|e| bad(format!("quant_policy: {e:#}")))?;
            let markdown = render_decision_markdown(&decision);
            Ok(ctx.finish(
                "quant_policy",
                json!({
                    "action": "evaluate",
                    "decision": decision,
                    "markdown": markdown,
                }),
                &[],
            ))
        }
        "sweep" => {
            let source = a
                .source
                .ok_or_else(|| bad("quant_policy (sweep): `source` is required"))?;
            let report = sweep_from_source(&source, container)
                .map_err(|e| bad(format!("quant_policy: {e:#}")))?;
            let markdown = render_sweep_markdown(&report);
            Ok(ctx.finish(
                "quant_policy",
                json!({
                    "action": "sweep",
                    "report": report,
                    "markdown": markdown,
                }),
                &[],
            ))
        }
        "matrix" => {
            let report = full_policy_matrix(container);
            Ok(ctx.finish(
                "quant_policy",
                json!({
                    "action": "matrix",
                    "report": report,
                }),
                &[],
            ))
        }
        "list_schemes" => {
            let catalog = scheme_catalog();
            Ok(ctx.finish(
                "quant_policy",
                json!({
                    "action": "list_schemes",
                    "catalog": catalog,
                }),
                &[],
            ))
        }
        other => Err(bad(format!(
            "quant_policy: unknown action {other:?} (expected evaluate, sweep, matrix, or list_schemes)"
        ))),
    }
}

// ============================================================================
// 7. evidence_bundle (portable Merkle + Ed25519 multi-file archive)
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvidenceBundleArgs {
    /// `"export"` (requires Operator+) or `"verify"` (read-only).
    action: String,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    files: Vec<String>,
    #[serde(default)]
    receipts: Vec<String>,
    #[serde(default)]
    out_dir: Option<String>,
    #[serde(default)]
    dir: Option<String>,
    #[serde(default)]
    store: Option<String>,
    #[serde(default)]
    sign: Option<bool>,
    #[serde(default)]
    expected_pubkey: Option<String>,
}

pub fn evidence_bundle_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["export", "verify"],
                "description": "Bundle action: `export` (requires operator+, builds RFC-6962 Merkle archive) or `verify` (recomputes hashes, Merkle root, rejects extra/symlinked files, checks optional Ed25519 pubkey)."
            },
            "label": {"type": "string", "default": "evidence-bundle", "description": "Human label stored in BUNDLE_MANIFEST.json (`export`)."},
            "files": {"type": "array", "items": {"type": "string"}, "description": "File paths to include under `files/` (`export`)."},
            "receipts": {"type": "array", "items": {"type": "string"}, "description": "Receipt JSON paths to include under `receipts/` (`export`)."},
            "out_dir": {"type": "string", "description": "New or empty output directory for `export`."},
            "dir": {"type": "string", "description": "Existing evidence bundle directory for `verify`."},
            "store": {"type": "string", "description": "Optional provenance store directory holding Ed25519 signing key (`export` with `sign: true`)."},
            "sign": {"type": "boolean", "default": false, "description": "Sign the bundle Merkle root with the provenance store Ed25519 key (`export`)."},
            "expected_pubkey": {"type": "string", "description": "Optional 64-char hex Ed25519 public key required for `authenticity: verified` (`verify`)."}
        },
        "required": ["action"],
        "additionalProperties": false
    })
}

pub fn evidence_bundle(ctx: &Ctx, a: Value, ctl: &JobCtl) -> Result<Value> {
    ctl.check()?;
    let a: EvidenceBundleArgs = args(a)?;
    match a.action.as_str() {
        "export" => {
            require_operator_for_provenance("evidence_bundle:export")?;
            let out_str = a
                .out_dir
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| bad("evidence_bundle (export): `out_dir` is required"))?;
            let out_dir = crate::registry::expand_home(out_str);
            if let Some(p) = crate::auth::current_principal() {
                p.paths.check_write(&out_dir)?;
            }
            let mut files_in = Vec::with_capacity(a.files.len());
            for (idx, raw) in a.files.iter().enumerate() {
                let p = crate::registry::expand_home(raw.trim());
                if let Some(principal) = crate::auth::current_principal() {
                    principal.paths.check_read(&p, &ctx.root)?;
                }
                let fname = p
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| format!("file_{idx}"));
                files_in.push((fname, p));
            }
            let mut receipts_in = Vec::with_capacity(a.receipts.len());
            for (idx, raw) in a.receipts.iter().enumerate() {
                let p = crate::registry::expand_home(raw.trim());
                if let Some(principal) = crate::auth::current_principal() {
                    principal.paths.check_read(&p, &ctx.root)?;
                }
                let fname = p
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| format!("receipt_{idx}.json"));
                receipts_in.push((fname, p));
            }
            let signing_key = if a.sign.unwrap_or(false) {
                let store_dir = default_provenance_dir(ctx, a.store.as_deref());
                let key = SigningKey::load_from_store(&store_dir)
                    .or_else(|_| SigningKey::generate_in_store(&store_dir, false))
                    .map_err(|e| bad(format!("evidence_bundle signing key: {e:#}")))?;
                Some(key)
            } else {
                None
            };
            let label = a.label.as_deref().unwrap_or("evidence-bundle");
            let manifest = crate::eval::bundle::export_bundle(
                &out_dir,
                label,
                &files_in,
                &receipts_in,
                signing_key.as_ref(),
            )
            .map_err(|e| bad(format!("evidence_bundle (export): {e:#}")))?;
            Ok(ctx.finish(
                "evidence_bundle",
                json!({
                    "action": "export",
                    "out_dir": out_dir.display().to_string(),
                    "manifest": manifest,
                }),
                &[],
            ))
        }
        "verify" => {
            let dir_str = a
                .dir
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| bad("evidence_bundle (verify): `dir` is required"))?;
            let dir = crate::registry::expand_home(dir_str);
            if let Some(p) = crate::auth::current_principal() {
                p.paths.check_read(&dir, &ctx.root)?;
            }
            let res = crate::eval::bundle::verify_bundle(&dir, a.expected_pubkey.as_deref())
                .map_err(|e| bad(format!("evidence_bundle (verify): {e:#}")))?;
            Ok(ctx.finish(
                "evidence_bundle",
                json!({
                    "action": "verify",
                    "dir": dir.display().to_string(),
                    "verification": res,
                }),
                &[],
            ))
        }
        other => Err(bad(format!(
            "evidence_bundle: unknown action {other:?} (expected \"export\" or \"verify\")"
        ))),
    }
}
