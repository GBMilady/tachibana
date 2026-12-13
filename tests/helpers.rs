//! The shared helpers: one SHA-256 (`hash`), one variant-spelling parser (`variant`), one
//! golden check (`golden`), each against what it replaced.

//!
//! Hermetic: the models root is `tests/fixtures/root_tiny`, the machine a
//! `resources::FixedProbe`, and files are written only under the system temp dir.

use tachibana::golden::{self, EntryError, Failure, Tolerances};
use tachibana::hash;
use tachibana::model::{Model, QuantMode};
use tachibana::ops::{self, Ctx, JobCtl};
use tachibana::resources::{FixedProbe, Governor, GovernorConfig};
use tachibana::variant::{self, Accept};
use tachibana::watch::{self, StepStatus, WatchSpec};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

const BIN: &str = env!("CARGO_BIN_EXE_tachibana");
const GIB: u64 = 1024 * 1024 * 1024;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn root() -> PathBuf {
    fixtures().join("root_tiny")
}

fn temp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lain-eval-helpers-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A context on a fake machine with room for everything.
fn ctx() -> Arc<Ctx> {
    let probe = Arc::new(FixedProbe::machine(64 * GIB, 32 * GIB, 8));
    let cfg = GovernorConfig { headroom_bytes: Some(0), safety_factor: 1.0, worker_overhead_bytes: 0, probe_ttl_ms: 0, ..Default::default() };
    Ctx::open_with(root(), Governor::new(probe, cfg, None)).unwrap()
}

/// The binary on the fixture root, with the memory guard switched off by its documented
/// variable: these tests are about wording, not about what the machine has free.
fn cli(args: &[&str]) -> Output {
    Command::new(BIN).arg("--root").arg(root()).args(args).env("TACHIBANA_MEM_GUARD", "off").output().unwrap()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

// ---- SHA-256 ---------------------------------------------------------------------------------

/// The hand-written SHA-256 (FIPS 180-4) that `src/corpus/sha256.rs` held until the corpus
/// stager moved to `hash`, kept here word for word as the oracle: a stage manifest written
/// before the move and one written after it carry the same `sha256` / `registry_sha256`.
mod legacy {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    /// Lower-case hex SHA-256 of `data`.
    pub fn sha256_hex(data: &[u8]) -> String {
        let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
        let mut msg = data.to_vec();
        let bits = (data.len() as u64).wrapping_mul(8);
        msg.push(0x80);
        while msg.len() % 64 != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bits.to_be_bytes());
        for block in msg.chunks_exact(64) {
            let mut w = [0u32; 64];
            for (i, c) in block.chunks_exact(4).enumerate() {
                w[i] = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
            }
            let mut v = h;
            for i in 0..64 {
                let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
                let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
                let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
                let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
                let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
                let t2 = s0.wrapping_add(maj);
                v = [t1.wrapping_add(t2), v[0], v[1], v[2], v[3].wrapping_add(t1), v[4], v[5], v[6]];
            }
            for (a, b) in h.iter_mut().zip(v) {
                *a = a.wrapping_add(b);
            }
        }
        h.iter().map(|x| format!("{x:08x}")).collect()
    }
}

/// Bytes that are not all alike, of any length (a 64-bit LCG, high byte).
fn noise(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 56) as u8
        })
        .collect()
}

#[test]
fn sha256_on_the_sha2_crate_equals_the_hand_written_one() {
    // empty, inside one block, each side of the padding boundaries (55 / 56 / 63 / 64 / 65
    // and 119 / 120 / 128), every length up to three blocks, and large buffers
    let mut lens: Vec<usize> = (0..=200).collect();
    lens.extend([1000, 4095, 4096, 4097, 65_536, (1 << 20) - 1, 1 << 20, (1 << 20) + 1, 3 * (1 << 20) + 7]);
    for (i, &len) in lens.iter().enumerate() {
        let data = noise(len, i as u64 + 1);
        let want = legacy::sha256_hex(&data);
        assert_eq!(hash::sha256_hex(&data), want, "{len} bytes");
        assert_eq!(hash::hash_bytes(&data), hash::FileHash { sha256: want, bytes: len as u64 }, "{len} bytes");
    }
    // published vectors, so the two cannot be wrong together
    assert_eq!(hash::sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert_eq!(hash::sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert_eq!(legacy::sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert_eq!(hash::hex(&[0x00, 0x0f, 0xa0, 0xff]), "000fa0ff");
}

#[test]
fn every_file_form_gives_the_hash_of_the_bytes() {
    let dir = temp("sha");
    // sizes on each side of the 1 MiB read buffer, and an empty file
    for (i, len) in [0usize, 1, 64, (1 << 20) - 1, 1 << 20, (1 << 20) + 1, 2 * (1 << 20) + 513].into_iter().enumerate() {
        let data = noise(len, 100 + i as u64);
        let path = dir.join(format!("f{i}.bin"));
        std::fs::write(&path, &data).unwrap();
        let want = legacy::sha256_hex(&data);
        assert_eq!(hash::hash_file(&path).unwrap(), hash::FileHash { sha256: want.clone(), bytes: len as u64 }, "{len} bytes");
        assert_eq!(hash::sha256_file(&path).unwrap(), want);
        assert_eq!(hash::hash_reader(&mut data.as_slice()).unwrap(), hash::hash_bytes(&data));
        assert_eq!(hash::sha256_file_cached(&path), Some(want.clone()));
        assert_eq!(hash::sha256_file_cached(&path), Some(want.clone()), "the remembered value");
        // the names the callers keep
        assert_eq!(tachibana::flag::sha256_file(&path), Some(want.clone()));
        assert_eq!(tachibana::flag::sha256_cached(&path), Some(want.clone()));
        assert_eq!(tachibana::flag::sha256_hex(&data), want);
        assert_eq!(tachibana::latent::sha256_file(&path).unwrap(), want);
        assert_eq!(tachibana::bulk::sha256_file(&path).unwrap(), (want.clone(), len as u64));
        assert_eq!(tachibana::bulk::sha256_hex(&data), want);
        assert_eq!(tachibana::bulk::soft::tokenizer_sha256(&path).unwrap(), want);
        assert_eq!(tachibana::bulk::soft::SoftFile::sha256(&path).unwrap(), want);
    }
    // a file that changes is hashed again
    let path = dir.join("changing.bin");
    std::fs::write(&path, b"one").unwrap();
    assert_eq!(hash::sha256_file_cached(&path), Some(hash::sha256_hex(b"one")));
    std::fs::write(&path, b"three").unwrap();
    assert_eq!(hash::sha256_file_cached(&path), Some(hash::sha256_hex(b"three")));

    // a missing file: each caller's own words, as before
    let gone = dir.join("no-such-file.bin");
    let shown = gone.display().to_string();
    assert_eq!(hash::hash_file(&gone).unwrap_err().kind(), std::io::ErrorKind::NotFound);
    assert_eq!(hash::sha256_file_cached(&gone), None);
    assert_eq!(tachibana::flag::sha256_file(&gone), None);
    let io = std::fs::File::open(&gone).unwrap_err().to_string();
    assert_eq!(format!("{:#}", tachibana::latent::sha256_file(&gone).unwrap_err()), format!("opening {shown}: {io}"));
    assert_eq!(format!("{:#}", tachibana::bulk::sha256_file(&gone).unwrap_err()), format!("{shown}: {io}"));
    assert_eq!(format!("{:#}", tachibana::bulk::soft::tokenizer_sha256(&gone).unwrap_err()), format!("{shown}: {io}"));
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- variant spellings -----------------------------------------------------------------------

/// The error text for `got`, written out here: every spelling `accept` takes, and the case rule.
fn variant_error(accept: Accept, got: &str) -> String {
    match accept {
        Accept::AnyCase => format!("quant must be \"n64\" (also spelled \"n64-qat\" or \"qat\") or \"fp32\", in any letter case; got {got:?}"),
        Accept::Stored => format!("quant must be \"n64\" (also spelled \"n64-qat\") or \"fp32\", in exact case; got {got:?}"),
    }
}

#[test]
fn one_parser_maps_every_spelling_and_its_error_names_each_one_it_takes() {
    assert_eq!(variant::QUANT_SPELLINGS, ["n64", "n64-qat", "qat", "fp32"]);
    assert_eq!(Accept::AnyCase.spellings(), ["n64", "n64-qat", "qat", "fp32"]);
    assert_eq!(Accept::Stored.spellings(), ["n64", "n64-qat", "fp32"]);
    let mode = |s: &str| if s.eq_ignore_ascii_case("fp32") { QuantMode::FP32 } else { QuantMode::N64 };
    for s in variant::QUANT_SPELLINGS {
        let mixed: String = s.chars().enumerate().map(|(i, c)| if i % 2 == 0 { c.to_ascii_uppercase() } else { c }).collect();
        for written in [s.to_string(), s.to_uppercase(), mixed] {
            assert_eq!(variant::parse_quant(&written, Accept::AnyCase), Ok(mode(s)), "{written}");
            // a stored spec: only the three, only as written
            let stored = variant::parse_quant(&written, Accept::Stored);
            if written == s && s != "qat" {
                assert_eq!(stored, Ok(mode(s)), "{written}");
            } else {
                assert_eq!(stored, Err(variant_error(Accept::Stored, &written)), "{written}");
            }
        }
    }
    for bad in ["", "q8", "int8", "qat_sim", "n64qat", "n64_qat", " n64", "fp-32"] {
        assert_eq!(variant::parse_quant(bad, Accept::AnyCase), Err(variant_error(Accept::AnyCase, bad)));
        assert_eq!(variant::parse_quant(bad, Accept::Stored), Err(variant_error(Accept::Stored, bad)));
    }
    // the text names each spelling the entry point takes and no other
    for accept in [Accept::AnyCase, Accept::Stored] {
        let text = variant::parse_quant("zzz", accept).unwrap_err();
        for s in variant::QUANT_SPELLINGS {
            assert_eq!(text.contains(&format!("{s:?}")), accept.spellings().contains(&s), "{accept:?}: {text} / {s}");
        }
    }
    assert_eq!((variant::quant_name(QuantMode::N64), variant::quant_name(QuantMode::FP32)), ("n64", "fp32"));
}

#[test]
fn every_entry_point_goes_through_the_one_parser() {
    use tachibana::chat::session::VariantSpec as StoredSpec;
    use tachibana::eval::suite::VariantSpec as SuiteSpec;
    use tachibana::modeldiff::{self, BehaviourSpec, ProbeDoc};
    let model = Arc::new(Model::load(&root().join("models/tiny-dense")).unwrap());
    let diff = |quant: &str| {
        let mut spec = BehaviourSpec::new(vec![ProbeDoc { id: "d".into(), tokens: vec![40, 41, 42, 43] }]);
        spec.quant = quant.into();
        modeldiff::behaviour(&model, &model, &spec, &AtomicBool::new(false), &mut |_, _| {}).map(|b| b.is_some()).map_err(|e| format!("{e:#}"))
    };
    let suite = |quant: &str| SuiteSpec { quant: quant.into(), top_k: None }.to_variant().map(|v| v.quant).map_err(|e| format!("{e:#}"));
    let op = |quant: &str| ops::parse_quant(Some(quant)).map_err(|e| (ops::is_bad_args(&e), format!("{e:#}")));
    let stored = |quant: &str| StoredSpec { quant: quant.into(), top_k: None }.quant_mode();

    // op arguments, the suite and the model diff: four spellings, any letter case
    for s in ["n64", "N64-QAT", "Qat", "fp32", "FP32"] {
        let want = variant::parse_quant(s, Accept::AnyCase).unwrap();
        assert_eq!(op(s), Ok(want), "{s}");
        assert_eq!(suite(s), Ok(want), "{s}");
        assert_eq!(diff(s), Ok(true), "{s}");
    }
    assert_eq!(ops::parse_quant(None).unwrap(), QuantMode::N64, "left out: N64-QAT");
    assert_eq!(ops::QUANT_SPELLINGS, variant::QUANT_SPELLINGS);
    // and one error text, which is the op's as it was
    for bad in ["q8", "INT4", ""] {
        let text = variant_error(Accept::AnyCase, &bad.to_ascii_lowercase());
        assert_eq!(op(bad), Err((true, text.clone())), "a usage error");
        assert_eq!(suite(bad), Err(text.clone()));
        assert_eq!(diff(bad), Err(text));
    }

    // the chat `VariantSpec` (session files, scenarios, gates, bulk and RL specs): three
    // spellings in exact case. It does not take `qat`, and it keeps what was written.
    assert_eq!((stored("n64"), stored("n64-qat"), stored("fp32")), (Ok(QuantMode::N64), Ok(QuantMode::N64), Ok(QuantMode::FP32)));
    for bad in ["qat", "N64", "Fp32", "n64-QAT", "q8"] {
        assert_eq!(stored(bad), Err(variant_error(Accept::Stored, bad)));
    }
    let spec = StoredSpec { quant: "n64-qat".into(), top_k: Some(2) };
    assert_eq!(spec.label(), "n64-qat k=2", "a label is the stored spelling");
    assert_eq!(serde_json::to_value(&spec).unwrap(), json!({"quant": "n64-qat", "top_k": 2}));
    assert_eq!(serde_json::from_value::<StoredSpec>(json!({"quant": "n64-qat", "top_k": 2})).unwrap(), spec);
    assert_eq!(serde_json::from_value::<StoredSpec>(json!({})).unwrap().quant, "n64");
    // bulk's `VariantSpec` is the same type, so a bulk spec reads the same way
    let bulk: tachibana::bulk::VariantSpec = StoredSpec { quant: "qat".into(), top_k: None };
    assert!(bulk.quant_mode().is_err());
}

#[test]
fn the_cli_error_for_a_bad_variant_lists_every_spelling() {
    let label = |o: &Output| serde_json::from_str::<Value>(&stdout(o)).unwrap_or_else(|e| panic!("{e}: {}", stderr(o)))["variant"]["label"].as_str().unwrap().to_string();
    let generate = |extra: &[&str]| {
        let mut args = vec!["generate", "--model", "tiny-dense", "--prompt", "x", "--max-tokens", "2", "--seed", "1", "--json"];
        args.extend_from_slice(extra);
        cli(&args)
    };
    for bad in [vec!["--quant", "q8"], vec!["--variant", r#"{"quant": "q8"}"#]] {
        let o = generate(&bad);
        assert_eq!(o.status.code(), Some(2), "a usage error: {}", stderr(&o));
        assert_eq!(stderr(&o).trim_end(), format!("usage error: {}", variant_error(Accept::AnyCase, "q8")));
    }
    // the value of --quant: any spelling, any case
    for (value, want) in [("n64", "N64-QAT"), ("N64-QAT", "N64-QAT"), ("qat", "N64-QAT"), ("QAT", "N64-QAT"), ("fp32", "FP32"), ("FP32", "FP32")] {
        assert_eq!(label(&generate(&["--quant", value])), want, "--quant {value}");
    }
    // the flags that are a spelling of their own: --fp32, --qat, --n64, as before
    for (flag, want) in [("--fp32", "FP32"), ("--qat", "N64-QAT"), ("--n64", "N64-QAT")] {
        assert_eq!(label(&generate(&[flag])), want, "{flag}");
    }
    assert_eq!(label(&generate(&[])), "N64-QAT", "left out: N64-QAT");
    for not_a_flag in ["--n64-qat", "--QAT", "--FP32"] {
        let o = generate(&[not_a_flag]);
        assert!(o.status.code() == Some(2) && stderr(&o).contains("unknown flag"), "{not_a_flag}: {}", stderr(&o));
    }
}

// ---- golden check ----------------------------------------------------------------------------

/// Rewrites one F32 tensor of a safetensors file in place.
fn edit_tensor(path: &Path, name: &str, f: impl Fn(f32) -> f32) {
    let mut bytes = std::fs::read(path).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let off = header[name]["data_offsets"].as_array().unwrap_or_else(|| panic!("no tensor {name}"));
    let (start, end) = (8 + n + off[0].as_u64().unwrap() as usize, 8 + n + off[1].as_u64().unwrap() as usize);
    for c in bytes[start..end].chunks_exact_mut(4) {
        let v = f32::from_le_bytes((&*c).try_into().unwrap());
        c.copy_from_slice(&f(v).to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

/// The fixture's golden file.
fn golden_of(model: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join("models").join(model).join(golden::FILE)).unwrap()).unwrap()
}

/// An export `<dir>/<name>`: the fixture model (`flip`: with the sign of its final norm
/// turned, so its most likely tokens become its least likely) and the golden file given.
fn export(dir: &Path, name: &str, model: &str, flip: bool, golden_file: Option<String>) -> PathBuf {
    let d = dir.join(name);
    std::fs::create_dir_all(&d).unwrap();
    // written, not copied: `fs::copy` keeps the fixture's modification time on some systems
    for f in ["config.json", "model.safetensors"] {
        std::fs::write(d.join(f), std::fs::read(root().join("models").join(model).join(f)).unwrap()).unwrap();
    }
    if flip {
        edit_tensor(&d.join("model.safetensors"), "final_norm.weight", |v| -v);
    }
    if let Some(text) = golden_file {
        std::fs::write(d.join(golden::FILE), text).unwrap();
    }
    d
}

/// The dense fixture's golden file after `f`.
fn doctored(f: impl FnOnce(&mut Value)) -> Option<String> {
    let mut g = golden_of("tiny-dense");
    f(&mut g);
    Some(g.to_string())
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect()
}

#[test]
fn the_tolerances_and_the_plan_are_written_once() {
    assert_eq!((golden::MAE_TOL, golden::MAX_TOL), (1e-4, 1e-3));
    assert_eq!(Tolerances::default(), Tolerances { mae: 1e-4, max: 1e-3 });
    assert_eq!(golden::FILE, "golden_check.json");
    // the op's names for them, and the watcher step's defaults
    assert_eq!((ops::run_ops::VERIFY_MAE_TOL, ops::run_ops::VERIFY_MAX_TOL), (golden::MAE_TOL, golden::MAX_TOL));
    let step: watch::StepSpec = serde_json::from_value(json!({"kind": "verify"})).unwrap();
    assert!(matches!(step, watch::StepSpec::Verify { mae_tol, max_tol, required: false } if mae_tol == golden::MAE_TOL && max_tol == golden::MAX_TOL));

    // fp32 and qat_sim always; the top-k entries when the file has them
    let fp32_n64 = vec![("fp32", QuantMode::FP32, None), ("qat_sim", QuantMode::N64, None)];
    assert_eq!(golden::plan(&golden_of("tiny-dense")), fp32_n64);
    assert_eq!(golden::plan(&json!({})), fp32_n64, "a file without them is still asked for both");
    let mut moe = fp32_n64.clone();
    moe.push(("fp32_k4", QuantMode::FP32, Some(4)));
    assert_eq!(golden::plan(&golden_of("tiny-moe")), moe);
    assert_eq!(golden::plan(&json!({"fp32_k4": {}, "fp32_k2": {}})).iter().map(|p| (p.0, p.2)).collect::<Vec<_>>(), [("fp32", None), ("qat_sim", None), ("fp32_k2", Some(2)), ("fp32_k4", Some(4))]);
}

#[test]
fn one_check_with_each_callers_wording() {
    let model = Arc::new(Model::load(&root().join("models/tiny-dense")).unwrap());
    let g = golden_of("tiny-dense");
    let tol = Tolerances::default();

    // the fixture is within the tolerances in both modes
    for (name, quant, k) in golden::plan(&g) {
        let c = golden::check(&model, &g[name], quant, k, tol).unwrap();
        assert!(c.pass() && c.argmax_ok && c.top5_ok && c.failures.is_empty(), "{name}: {c:?}");
        assert!(c.top8_mae < golden::MAE_TOL && c.max_err < golden::MAX_TOL && c.mean_delta < golden::MAE_TOL && c.std_delta < golden::MAE_TOL);
        assert!(c.top8_mae <= c.max_err && c.max_err > 0.0);
        // the bounds are strict, and the step's own tolerances are the ones applied
        let at = golden::check(&model, &g[name], quant, k, Tolerances { mae: c.top8_mae, max: c.max_err }).unwrap();
        assert!(at.failures.contains(&Failure::Mae { mae: c.top8_mae, tol: c.top8_mae }) && at.failures.contains(&Failure::Max { max: c.max_err, tol: c.max_err }), "{at:?}");
        assert_eq!((at.top8_mae.to_bits(), at.max_err.to_bits()), (c.top8_mae.to_bits(), c.max_err.to_bits()), "the numbers do not depend on the tolerances");
    }

    // the first two reference tokens swapped: argmax and top-5 differ, the rest is fine
    let mut swapped = g["fp32"].clone();
    swapped["top8_ids"] = json!([496, 25, 39, 411, 76, 97, 159, 174]);
    let c = golden::check(&model, &swapped, QuantMode::FP32, None, tol).unwrap();
    assert!(!c.pass() && !c.argmax_ok && !c.top5_ok);
    assert_eq!(c.failures[2..], [Failure::Argmax { got: 25, want: 496 }, Failure::Top5 { got: vec![25, 496, 39, 411, 76], want: vec![496, 25, 39, 411, 76] }]);
    let shown: Vec<String> = c.failures.iter().map(|f| f.to_string()).collect();
    assert_eq!(shown, [format!("top-8 logit MAE {:.3e} >= 1e-4", c.top8_mae), format!("max logit error {:.3e} >= 1e-3", c.max_err), "argmax 25 != 496".to_string(), "top-5 [25, 496, 39, 411, 76] != [496, 25, 39, 411, 76]".to_string()]);
    let terse: Vec<String> = c.failures.iter().map(Failure::terse).collect();
    assert_eq!(terse[..3], shown[..3]);
    assert_eq!(terse[3], "top-5 differs");
    // a missing mean is a failure, not a pass (NaN)
    let mut no_mean = g["fp32"].clone();
    no_mean.as_object_mut().unwrap().remove("logit_mean");
    let c = golden::check(&model, &no_mean, QuantMode::FP32, None, tol).unwrap();
    assert!(matches!(&c.failures[..], [Failure::MeanStd { mean_delta, .. }] if mean_delta.is_nan()), "{c:?}");
    assert_eq!(c.failures[0].to_string(), format!("full-vocab mean/std off by NaN/{:.3e}", c.std_delta));

    // an entry that cannot be checked: what is wrong, in the op's words and in the watcher's
    let entry = |f: &dyn Fn(&mut Value)| {
        let mut e = g["fp32"].clone();
        f(&mut e);
        golden::check(&model, &e, QuantMode::FP32, None, tol).unwrap_err()
    };
    let cases: [(EntryError, &str, &str); 9] = [
        (entry(&|e| e["prompt_ids"] = json!("x")), "expected an array", "no prompt_ids"),
        (entry(&|e| e["top8_ids"] = json!({})), "expected an array", "no top8_ids"),
        (entry(&|e| e["prompt_ids"] = json!([345, "172"])), "bad token id", "no prompt_ids"),
        (entry(&|e| e["top8_ids"] = json!([25, -1, 39, 411, 76, 97, 159, 174])), "bad token id", "no top8_ids"),
        (entry(&|e| e["top8_logits"] = Value::Null), "no top8_logits", "no top8_logits"),
        (entry(&|e| e["prompt_ids"] = json!([])), "malformed golden entry", "malformed golden entry"),
        (entry(&|e| e["top8_ids"] = json!([25, 496, 39, 411])), "malformed golden entry", "malformed golden entry"),
        (entry(&|e| e["top8_ids"][7] = json!(99999)), "malformed golden entry", "malformed golden entry"),
        (entry(&|e| e["top8_logits"][0] = json!("2.4")), "malformed golden entry", "malformed golden entry"),
    ];
    for (i, (err, op_words, watcher_words)) in cases.iter().enumerate() {
        assert_eq!((err.what(), err.to_string().as_str()), (*op_words, *watcher_words), "case {i}");
    }
    assert_eq!(cases[0].0, EntryError::NotArray("prompt_ids"));
    assert_eq!(cases[3].0, EntryError::BadId("top8_ids"));
    assert_eq!(golden::check(&model, &json!(7), QuantMode::FP32, None, tol).unwrap_err(), EntryError::NotArray("prompt_ids"));
}

/// The `verify` op and the watcher's `verify` step on the same exports: the same numbers
/// from the one check, and each caller's result and wording as they were before the two
/// implementations were joined (the strings here are the old ones, written out).
#[test]
fn the_verify_op_and_the_watcher_step_agree_and_keep_their_wording() {
    let d = temp("golden");
    let exports = d.join("exports");
    let dense = golden_of("tiny-dense");
    let whole = |g: &Value| Some(g.to_string());
    export(&exports, "a-good", "tiny-dense", false, whole(&dense));
    export(&exports, "b-worse", "tiny-dense", true, whole(&dense));
    export(&exports, "c-moe", "tiny-moe", false, whole(&golden_of("tiny-moe")));
    export(&exports, "d-prompt-not-array", "tiny-dense", false, doctored(|g| g["fp32"]["prompt_ids"] = json!("x")));
    export(&exports, "e-bad-id", "tiny-dense", false, doctored(|g| g["fp32"]["top8_ids"] = json!([25, -1, 39, 411, 76, 97, 159, 174])));
    export(&exports, "f-no-logits", "tiny-dense", false, doctored(|g| {
        g["qat_sim"].as_object_mut().unwrap().remove("top8_logits");
    }));
    export(&exports, "g-empty-prompt", "tiny-dense", false, doctored(|g| g["fp32"]["prompt_ids"] = json!([])));
    export(&exports, "h-no-qat-sim", "tiny-dense", false, doctored(|g| {
        g.as_object_mut().unwrap().remove("qat_sim");
    }));
    export(&exports, "i-no-golden", "tiny-dense", false, None);
    export(&exports, "j-unparsable", "tiny-dense", false, Some("{".into()));
    export(&exports, "k-swapped-top5", "tiny-dense", false, doctored(|g| g["fp32"]["top8_ids"] = json!([496, 25, 39, 411, 76, 97, 159, 174])));
    export(&exports, "l-off-logits", "tiny-dense", false, doctored(|g| {
        let moved: Vec<f64> = g["qat_sim"]["top8_logits"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() + 0.002).collect();
        g["qat_sim"]["top8_logits"] = json!(moved);
    }));
    let mut names: Vec<String> = std::fs::read_dir(&exports).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    names.sort();

    // ---- the op
    let ctx = ctx();
    let dirs: Vec<String> = names.iter().map(|n| exports.join(n).display().to_string()).collect();
    let r = ops::run_op(&ctx, "verify", json!({"models": dirs}), &JobCtl::new("t")).unwrap();
    assert_eq!((r["mae_tolerance"].as_f64(), r["max_tolerance"].as_f64(), r["pass"].as_bool()), (Some(1e-4), Some(1e-3), Some(false)));
    let op: std::collections::BTreeMap<&str, &Value> = names.iter().map(String::as_str).zip(r["models"].as_array().unwrap()).collect();
    let op_error = |name: &str| {
        let m = op[name];
        assert_eq!((m["pass"].as_bool(), m["variants"].as_array().map(Vec::len)), (Some(false), Some(0)), "{name}: an entry that cannot be checked fails the model");
        m["error"].as_str().unwrap().to_string()
    };
    let op_variant = |name: &str, variant: &str| op[name]["variants"].as_array().unwrap().iter().find(|v| v["variant"] == variant).unwrap_or_else(|| panic!("{name}: no {variant}")).clone();
    let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<std::collections::BTreeSet<_>>();
    let want_keys: std::collections::BTreeSet<String> = ["variant", "quant", "top_k", "top8_mae", "max_err", "mean_delta", "std_delta", "argmax_ok", "top5_ok", "pass", "failures"].iter().map(|s| s.to_string()).collect();

    assert_eq!(op["a-good"]["pass"], true);
    assert_eq!(op["a-good"].get("error"), None);
    for (variant, quant) in [("fp32", "fp32"), ("qat_sim", "n64")] {
        let v = op_variant("a-good", variant);
        assert_eq!(keys(&v), want_keys);
        assert_eq!((v["quant"].as_str(), &v["top_k"], v["pass"].as_bool(), v["argmax_ok"].as_bool(), v["top5_ok"].as_bool()), (Some(quant), &Value::Null, Some(true), Some(true), Some(true)));
        assert_eq!(v["failures"], json!([]));
    }
    let moe: Vec<(String, String, Value)> = op["c-moe"]["variants"].as_array().unwrap().iter().map(|v| (v["variant"].as_str().unwrap().to_string(), v["quant"].as_str().unwrap().to_string(), v["top_k"].clone())).collect();
    assert_eq!(moe, [("fp32".to_string(), "fp32".to_string(), Value::Null), ("qat_sim".to_string(), "n64".to_string(), Value::Null), ("fp32_k4".to_string(), "fp32".to_string(), json!(4))]);
    assert_eq!(op["c-moe"]["pass"], true);

    assert_eq!(op_error("d-prompt-not-array"), "fp32: expected an array");
    assert_eq!(op_error("e-bad-id"), "fp32: bad token id");
    assert_eq!(op_error("f-no-logits"), "qat_sim: no top8_logits");
    assert_eq!(op_error("g-empty-prompt"), "fp32: malformed golden entry");
    assert_eq!(op_error("h-no-qat-sim"), "golden_check.json has no \"qat_sim\"");
    let missing = exports.join("i-no-golden").join(golden::FILE);
    assert_eq!(op_error("i-no-golden"), format!("reading {}: {}", missing.display(), std::fs::read(&missing).unwrap_err()));
    assert!(op_error("j-unparsable").starts_with(&format!("parsing {}: ", exports.join("j-unparsable").join(golden::FILE).display())));

    let v = op_variant("k-swapped-top5", "fp32");
    let num = |v: &Value, key: &str| v[key].as_f64().unwrap();
    assert_eq!(strings(&v["failures"]), [format!("top-8 logit MAE {:.3e} >= 1e-4", num(&v, "top8_mae")), format!("max logit error {:.3e} >= 1e-3", num(&v, "max_err")), "argmax 25 != 496".to_string(), "top-5 [25, 496, 39, 411, 76] != [496, 25, 39, 411, 76]".to_string()]);
    assert_eq!((v["pass"].as_bool(), v["argmax_ok"].as_bool(), v["top5_ok"].as_bool()), (Some(false), Some(false), Some(false)));
    assert_eq!(op_variant("k-swapped-top5", "qat_sim")["pass"], true);
    let v = op_variant("l-off-logits", "qat_sim");
    assert_eq!(strings(&v["failures"]), [format!("top-8 logit MAE {:.3e} >= 1e-4", num(&v, "top8_mae")), format!("max logit error {:.3e} >= 1e-3", num(&v, "max_err"))]);
    assert!((num(&v, "top8_mae") - 0.002).abs() < 1e-5 && v["argmax_ok"] == true && v["top5_ok"] == true);
    let v = op_variant("b-worse", "fp32");
    let f = strings(&v["failures"]);
    assert_eq!(f.len(), 5, "{f:?}");
    assert!(f[2].starts_with("full-vocab mean/std off by ") && f[3].starts_with("argmax ") && f[3].ends_with(" != 25") && f[4].starts_with("top-5 [") && f[4].ends_with(" != [25, 496, 39, 411, 76]"), "{f:?}");

    // ---- the watcher, on the same exports
    let ws: WatchSpec = serde_json::from_value(json!({"dirs": [exports], "ledger": d.join("work/ledger.jsonl"), "settle_ms": 0, "once": true, "steps": [{"kind": "verify"}]})).unwrap();
    let report = watch::run(&ws, &AtomicBool::new(false), &mut |_| {}).unwrap();
    // (the watcher takes exports in arrival order, so the ids are compared sorted)
    let mut seen: Vec<String> = report.processed.iter().map(|r| r.id.clone()).collect();
    seen.sort();
    assert_eq!(seen, names);
    let step = |name: &str| report.processed.iter().find(|r| r.id == name).unwrap().steps.iter().find(|s| s.step == "verify").unwrap().clone();
    let artifact = |name: &str| -> Value { serde_json::from_str(&std::fs::read_to_string(step(name).artifact.unwrap()).unwrap()).unwrap() };

    assert_eq!((step("a-good").status, step("a-good").message.as_str()), (StepStatus::Pass, "2 variants within tolerance"));
    assert_eq!((step("c-moe").status, step("c-moe").message.as_str()), (StepStatus::Pass, "3 variants within tolerance"));
    assert_eq!(step("a-good").numbers.keys().map(String::as_str).collect::<Vec<_>>(), ["verify/failures", "verify/fp32/max_err", "verify/fp32/top8_mae", "verify/qat_sim/max_err", "verify/qat_sim/top8_mae"]);
    assert_eq!(artifact("a-good")["mae_tol"].as_f64().zip(artifact("a-good")["max_tol"].as_f64()), Some((1e-4, 1e-3)));
    // an entry that cannot be checked is one failure line; the other entries are still checked
    for (name, line) in [("d-prompt-not-array", "fp32: no prompt_ids"), ("e-bad-id", "fp32: no top8_ids"), ("f-no-logits", "qat_sim: no top8_logits"), ("g-empty-prompt", "fp32: malformed golden entry"), ("h-no-qat-sim", "qat_sim: missing from golden_check.json")] {
        let s = step(name);
        assert_eq!((s.status, s.message.as_str(), s.numbers["verify/failures"]), (StepStatus::Fail, line, 1.0), "{name}");
        assert_eq!(artifact(name)["variants"].as_array().unwrap().len(), 1, "{name}: the entry that was checked");
    }
    for name in ["i-no-golden", "j-unparsable"] {
        let s = step(name);
        assert_eq!((s.status, s.message.as_str(), s.artifact.is_none(), s.numbers.is_empty()), (StepStatus::Skipped, "no readable golden_check.json in the export", true, true), "{name}");
    }
    let s = step("k-swapped-top5");
    let (mae, max) = (s.numbers["verify/fp32/top8_mae"], s.numbers["verify/fp32/max_err"]);
    let lines = [format!("top-8 logit MAE {mae:.3e} >= 1e-4"), format!("max logit error {max:.3e} >= 1e-3"), "argmax 25 != 496".to_string(), "top-5 differs".to_string()];
    assert_eq!(s.message, lines.iter().map(|l| format!("fp32: {l}")).collect::<Vec<_>>().join("; "));
    assert_eq!((s.status, s.numbers["verify/failures"]), (StepStatus::Fail, 4.0));
    let a = artifact("k-swapped-top5");
    // Round-trip through serde_json text so serde_json's non-float_roundtrip decimal parser matches verify.json.
    let want: Value = serde_json::from_str(&serde_json::to_string(&json!({"variant": "fp32", "top8_mae": mae, "max_err": max, "pass": false, "failures": lines})).unwrap()).unwrap();
    assert_eq!(a["variants"][0], want);
    assert_eq!(a["variants"][1]["pass"], true);
    assert_eq!(step("b-worse").status, StepStatus::Fail);
    assert!(step("b-worse").message.contains("fp32: top-5 differs; qat_sim: top-8 logit MAE "), "{}", step("b-worse").message);

    // ---- the same numbers, bit for bit, wherever both report them
    for name in ["a-good", "b-worse", "c-moe", "k-swapped-top5", "l-off-logits"] {
        let s = step(name);
        for v in op[name]["variants"].as_array().unwrap() {
            let variant = v["variant"].as_str().unwrap();
            for key in ["top8_mae", "max_err"] {
                assert_eq!(s.numbers[&format!("verify/{variant}/{key}")].to_bits(), num(v, key).to_bits(), "{name} {variant} {key}");
            }
        }
        assert_eq!(s.numbers.len(), 1 + 2 * op[name]["variants"].as_array().unwrap().len(), "{name}");
        assert_eq!(s.status == StepStatus::Pass, op[name]["pass"] == true, "{name}: the same verdict");
    }

    // the step's own tolerances are the ones applied (the op's are fixed)
    let mut strict = ws.clone();
    strict.ledger = d.join("strict/ledger.jsonl").display().to_string();
    strict.dirs = vec![exports.join("a-good").display().to_string()];
    strict.steps = serde_json::from_value(json!([{"kind": "verify", "mae_tol": 1e-9, "max_tol": 0.5, "required": true}])).unwrap();
    let r = watch::run(&strict, &AtomicBool::new(false), &mut |_| {}).unwrap();
    let s = &r.processed[0].steps[0];
    assert_eq!((s.status, s.numbers["verify/failures"]), (StepStatus::Fail, 4.0), "{}", s.message);
    assert!(s.message.starts_with(&format!("fp32: top-8 logit MAE {:.3e} >= 1e-9; fp32: full-vocab mean/std off by ", s.numbers["verify/fp32/top8_mae"])) && !s.message.contains("max logit error"), "{}", s.message);
    strict.ledger = d.join("required/ledger.jsonl").display().to_string();
    strict.dirs = vec![exports.join("i-no-golden").display().to_string()];
    let r = watch::run(&strict, &AtomicBool::new(false), &mut |_| {}).unwrap();
    assert_eq!((r.processed[0].steps[0].status, r.processed[0].steps[0].message.as_str()), (StepStatus::Fail, "no readable golden_check.json in the export"));
    let _ = std::fs::remove_dir_all(&d);
}

// ---- the human footer of generate and score -----------------------------------------------------

#[test]
fn the_human_footer_names_the_adapter_and_whether_the_reference_checked_it() {
    let adapter = |fmt: &str| fixtures().join(format!("lora/tiny__tiny-l1.{fmt}.lnlr")).display().to_string();
    let generate = |extra: &[&str]| {
        let mut args = vec!["generate", "--model", "tiny-dense", "--prompt", "hi", "--max-tokens", "4", "--seed", "1"];
        args.extend_from_slice(extra);
        let o = cli(&args);
        assert!(o.status.success(), "{args:?}: {}", stderr(&o));
        stderr(&o).lines().last().unwrap().to_string()
    };
    let score = |extra: &[&str]| {
        let mut args = vec!["score", "--model", "tiny-dense", "--text", "The Wired is a network."];
        args.extend_from_slice(extra);
        let o = cli(&args);
        assert!(o.status.success(), "{args:?}: {}", stderr(&o));
        stdout(&o).lines().last().unwrap().to_string()
    };

    // no adapter: the lines as they were
    let plain = generate(&[]);
    assert!(plain.starts_with("[tiny-dense · N64-QAT · 4 tokens (max tokens) · ") && plain.ends_with(" nats · seed 1]") && !plain.contains("adapter"), "{plain}");
    let plain = score(&[]);
    assert!(plain.starts_with("tiny-dense · N64-QAT · CE ") && plain.contains(" nats · PPL ") && plain.ends_with(" tok/s") && !plain.contains("adapter"), "{plain}");

    // under an adapter: its name, payload format and intensity, and `reference_checked`
    let (fp32, int8) = (adapter("fp32"), adapter("int8"));
    let line = generate(&["--adapter", &fp32]);
    assert!(line.starts_with("[tiny-dense · N64-QAT · adapter tiny__tiny-l1 (fp32, scale 1.0, reference_checked true) · 4 tokens (max tokens) · "), "{line}");
    let line = generate(&["--adapter", &int8, "--adapter-scale", "0.5", "--fp32"]);
    assert!(line.starts_with("[tiny-dense · FP32 · adapter tiny__tiny-l1 (int8, scale 0.5, reference_checked false) · 4 tokens (max tokens) · "), "{line}");
    let line = score(&["--adapter", &fp32]);
    assert!(line.starts_with("tiny-dense · N64-QAT · adapter tiny__tiny-l1 (fp32, scale 1.0, reference_checked true) · CE "), "{line}");
    let line = score(&["--adapter", &fp32, "--adapter-scale", "1.5"]);
    assert!(line.starts_with("tiny-dense · N64-QAT · adapter tiny__tiny-l1 (fp32, scale 1.5, reference_checked false) · CE "), "{line}");

    // what the footer says is what --json has
    let mut args = vec!["score", "--model", "tiny-dense", "--text", "The Wired is a network.", "--adapter", &int8, "--json"];
    let o = cli(&args);
    let r: Value = serde_json::from_str(&stdout(&o)).unwrap_or_else(|e| panic!("{e}: {}", stderr(&o)));
    let a = &r["adapter"];
    assert_eq!((a["name"].as_str(), a["weight_fmt"].as_str(), a["scale"].as_f64(), a["reference_checked"].as_bool()), (Some("tiny__tiny-l1"), Some("int8"), Some(1.0), Some(false)));
    args.pop();
    let human = stdout(&cli(&args));
    assert!(human.contains(&format!(" · adapter {} ({}, scale {}, reference_checked {}) · ", a["name"].as_str().unwrap(), a["weight_fmt"].as_str().unwrap(), a["scale"], a["reference_checked"])), "{human}");
}
