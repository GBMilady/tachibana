//! RFC-6962 Merkle Dataset Roots, Hardened Ed25519 Signed Evaluation Receipts,
//! Strictly Directed Key Rotation, and Declarative Policy Gates.
//!
//! # Cryptographic Guarantees
//!
//! 1. **True RFC-6962 Merkle Tree ([`MerkleTree`], [`MerkleProof`]):**
//!    - Canonical JSON serialization (recursively sorted object keys via `BTreeMap`,
//!      rejecting non-finite floats and normalizing `-0.0` to `0.0`).
//!    - Deduplicated, lexicographically sorted 32-byte leaf hashes.
//!    - Raw-byte domain separation:
//!      - Empty tree root: `SHA256(b"tachibana:merkle-empty:v1\0")`
//!      - Leaf hash: `SHA256(0x00 || raw_leaf_bytes)`
//!      - Internal node: `SHA256(0x01 || left_32bytes || right_32bytes)`
//!    - Standard RFC-6962 left-balanced split `k = largest power of 2 < n`, making the
//!      exact sequence of `Left`/`Right` sibling directions uniquely determined by
//!      `(leaf_index, total_leaves)`.
//!    - [`verify_merkle_proof`] strictly validates `leaf_index < total_leaves` and the
//!      exact RFC-6962 direction path so forged index or leaf-count claims fail closed.
//!
//! 2. **Canonical IEEE-754 Signed Evaluation Receipts ([`EvalReceipt`], [`ReceiptEnvelope`]):**
//!    - Every security-relevant field is bound inside domain-separated, length-prefixed
//!      canonical bytes (`b"tachibana:eval-receipt:v1\0"`).
//!    - Metrics are hashed by length-prefixed UTF-8 key plus raw IEEE-754 `to_bits().to_le_bytes()`,
//!      rejecting `NaN`/`Inf` and normalizing `-0.0` to `+0.0` so float formatting drift
//!      cannot invalidate or forge signatures.
//!
//! 3. **Hardened Ed25519 Key Management & Strictly Directed Key Rotation:**
//!    - Keys stored at `<store_dir>/keys/signing.key` with mode `0600` on Unix, verified
//!      via `fstat` (`File::metadata`) on the opened file descriptor (zero TOCTOU race),
//!      refusing overwrite unless `overwrite: true`, with zero machine-local paths in
//!      portable JSON files.
//!    - Trust resolution is strictly directed forward (`old -> new`) from `trusted_roots`,
//!      never backward (`new -> old`).
//!    - Any key in `revoked_pubkeys` blocks both direct trust and every forward rotation
//!      chain passing through it.
//!    - Fork detection flags equivocation when any key `K` has two distinct valid outgoing
//!      dual-signed rotation certificates (`K -> A` and `K -> B`) and refuses to trust any
//!      branch from `K`.
//!    - Pinned `expected_pubkey` enforces exact public-key equality without graph traversal.
//!    - Empty trust stores fail closed when `expected_pubkey` is `None`.
//!    - Receipt storage strictly validates 64-character lowercase hex `receipt_id` before
//!      joining paths, eliminating path traversal.
//!
//! 4. **Declarative Policy Gates ([`PolicyGate`], [`evaluate_policy_gates`]):**
//!    - Evaluates metric predicates (`<=`, `<`, `>=`, `>`, `==`) fail-closed, rejecting
//!      missing metrics and non-finite thresholds or values with per-gate diagnostics.

use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Utc};
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use subtle::ConstantTimeEq;

/// Schema identifier for signed Tachibana evaluation receipts.
pub const SCHEMA_EVAL_RECEIPT: &str = "tachibana/eval-receipt/v1";

/// Envelope version string bound into receipt signatures.
pub const RECEIPT_VERSION: &str = "tachibana-receipt-v1";

/// Signature algorithm identifier bound into receipt envelopes.
pub const RECEIPT_ALGORITHM: &str = "ed25519";

/// Version string for dual-signed key rotation certificates.
pub const KEY_ROTATION_VERSION: &str = "tachibana-key-rotation-v1";

/// Version string for persisted trust stores (`trust.json`).
pub const TRUST_STORE_VERSION: &str = "tachibana-trust-store-v1";

/// Version string for persisted signing key files (`keys/signing.key`).
const SIGNING_KEY_FILE_VERSION: &str = "tachibana-ed25519-key-v1";

/// Domain tag for the empty RFC-6962 Merkle tree root.
pub const MERKLE_EMPTY_DOMAIN_TAG: &[u8] = b"tachibana:merkle-empty:v1\0";

/// Domain tag for canonical receipt signature bytes.
pub const RECEIPT_DOMAIN_TAG: &[u8] = b"tachibana:eval-receipt:v1\0";

/// Domain tag for deterministic receipt ID derivation.
const RECEIPT_ID_DOMAIN_TAG: &[u8] = b"tachibana:receipt-id:v1\0";

/// Domain tag for dual-signed key rotation certificates.
pub const KEY_ROTATION_DOMAIN_TAG: &[u8] = b"tachibana:key-rotation:v1\0";

/// Domain tag for root identity ID derivation.
const IDENTITY_ID_DOMAIN_TAG: &[u8] = b"tachibana:identity-id:v1\0";

/// Prefix for canonical Ed25519 public key strings.
pub const PUBKEY_PREFIX: &str = "ed25519:";

/// Maximum permitted byte size when reading `keys/signing.key`.
const MAX_KEY_FILE_BYTES: u64 = 16 * 1024;

/// Maximum permitted byte size when reading `trust.json` (16 MiB).
const MAX_TRUST_STORE_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum permitted byte size when reading a receipt JSON file (16 MiB).
const MAX_RECEIPT_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum forward rotation hops traversed from a trusted root.
const MAX_ROTATION_HOPS: usize = 64;

// ============================================================================
// 0. Validation, Hex, Canonical Binary Encoding, and File Security Primitives
// ============================================================================

/// Returns `true` iff `s` is strictly 64 lowercase ASCII hex characters (`[0-9a-f]{64}`).
pub fn is_valid_hex_64(s: &str) -> bool {
    is_valid_lowercase_hex(s, 64)
}

/// Returns `true` iff `s` has exact length `expected_len` and only lowercase ASCII hex bytes.
fn is_valid_lowercase_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len
        && s.bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn decode_hex_32(s: &str, label: &str) -> Result<[u8; 32]> {
    if !is_valid_lowercase_hex(s, 64) {
        bail!("{label} must be 64 lowercase hex characters");
    }
    let bytes = hex::decode(s).with_context(|| format!("decoding {label} hex"))?;
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|_| anyhow!("{label} decoded to unexpected length"))?;
    Ok(arr)
}

fn decode_hex_64(s: &str, label: &str) -> Result<[u8; 64]> {
    if !is_valid_lowercase_hex(s, 128) {
        bail!("{label} must be 128 lowercase hex characters");
    }
    let bytes = hex::decode(s).with_context(|| format!("decoding {label} hex"))?;
    let arr: [u8; 64] = bytes
        .try_into()
        .map_err(|_| anyhow!("{label} decoded to unexpected length"))?;
    Ok(arr)
}

/// Strictly validates a `receipt_id` (64 lowercase hex characters, zero path separators).
pub fn validate_receipt_id(receipt_id: &str) -> Result<()> {
    if !is_valid_hex_64(receipt_id) {
        bail!("invalid receipt_id: must be strictly 64 lowercase hex characters");
    }
    Ok(())
}

/// Formats a raw 32-byte Ed25519 public key into canonical `"ed25519:<64-lowercase-hex>"` form.
pub fn format_pubkey(raw: &[u8; 32]) -> String {
    format!("{PUBKEY_PREFIX}{}", hex::encode(raw))
}

/// Parses and validates a canonical `"ed25519:<64-lowercase-hex>"` public key string.
pub fn parse_pubkey(pubkey: &str) -> Result<[u8; 32]> {
    let hex_part = pubkey
        .strip_prefix(PUBKEY_PREFIX)
        .ok_or_else(|| anyhow!("public key must start with '{PUBKEY_PREFIX}'"))?;
    decode_hex_32(hex_part, "ed25519 public key")
}

/// Derives the canonical 64-char lowercase hex identity ID from a root public key.
pub fn derive_identity_id(root_pubkey: &str) -> Result<String> {
    let raw = parse_pubkey(root_pubkey)?;
    let mut hasher = Sha256::new();
    hasher.update(IDENTITY_ID_DOMAIN_TAG);
    hasher.update(raw);
    Ok(hex::encode(hasher.finalize()))
}

/// Validates finiteness and normalizes `-0.0` to `+0.0`, returning exact IEEE-754 bits.
fn normalize_ieee754_f64_bits(val: f64, label: &str) -> Result<u64> {
    if !val.is_finite() {
        bail!("non-finite float in {label}: {val}");
    }
    let normalized = if val == 0.0 { 0.0_f64 } else { val };
    Ok(normalized.to_bits())
}

fn push_lp_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn push_lp_str(buf: &mut Vec<u8>, s: &str) {
    push_lp_bytes(buf, s.as_bytes());
}

fn zeroize_bytes(bytes: &mut [u8]) {
    for b in bytes.iter_mut() {
        // SAFETY: `b` is a valid, aligned, mutable pointer to a single byte within `bytes`.
        unsafe { std::ptr::write_volatile(b, 0) };
    }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
}

/// Serializes any [`serde_json::Value`] into deterministic canonical JSON bytes with
/// recursively sorted object keys (`BTreeMap`), rejecting non-finite numbers and
/// normalizing `-0.0` floats to `0.0`.
pub fn canonical_json_bytes(value: &serde_json::Value) -> Result<Vec<u8>> {
    let mut out = String::new();
    write_canonical_json_value(&mut out, value)?;
    Ok(out.into_bytes())
}

fn write_canonical_json_value(out: &mut String, value: &serde_json::Value) -> Result<()> {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    bail!("non-finite number in canonical JSON: {f}");
                }
                let norm = if f == 0.0 { 0.0_f64 } else { f };
                let s = serde_json::to_string(&norm).context("formatting canonical JSON float")?;
                out.push_str(&s);
            } else {
                bail!("unsupported non-finite JSON number: {n}");
            }
        }
        serde_json::Value::String(s) => {
            let enc = serde_json::to_string(s).context("formatting canonical JSON string")?;
            out.push_str(&enc);
        }
        serde_json::Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_json_value(out, item)?;
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            let sorted: BTreeMap<&str, &serde_json::Value> =
                map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            out.push('{');
            for (idx, (k, v)) in sorted.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let enc_k = serde_json::to_string(k).context("formatting canonical JSON key")?;
                out.push_str(&enc_k);
                out.push(':');
                write_canonical_json_value(out, v)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

#[cfg(unix)]
mod sys_fs {
    use std::ffi::c_int;
    use std::fs::{self, DirBuilder, File, OpenOptions, Permissions};
    use std::io;
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::os::unix::io::AsRawFd;
    use std::path::Path;

    pub const LOCK_EX: c_int = 2;
    pub const LOCK_UN: c_int = 8;

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub const O_NOFOLLOW: c_int = 0x0100;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub const O_CLOEXEC: c_int = 0x1000000;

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
    pub const O_NOFOLLOW: c_int = 0x8000;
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
    pub const O_NOFOLLOW: c_int = 0x20000;
    #[cfg(target_os = "linux")]
    pub const O_CLOEXEC: c_int = 0x80000;

    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "linux")))]
    pub const O_NOFOLLOW: c_int = 0;
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "linux")))]
    pub const O_CLOEXEC: c_int = 0;

    extern "C" {
        fn flock(fd: c_int, operation: c_int) -> c_int;
        fn geteuid() -> u32;
    }

    pub fn current_euid() -> u32 {
        // SAFETY: `geteuid()` is a standard POSIX syscall with no pointer arguments or failure modes.
        unsafe { geteuid() }
    }

    pub fn lock_exclusive(file: &File) -> io::Result<()> {
        loop {
            // SAFETY: `file.as_raw_fd()` is a valid open file descriptor for the duration of this call.
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }

    pub fn unlock(file: &File) -> io::Result<()> {
        loop {
            // SAFETY: `file.as_raw_fd()` is a valid open file descriptor for the duration of this call.
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_UN) };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }

    pub fn create_dir_mode(path: &Path, mode: u32) -> io::Result<()> {
        if !path.exists() {
            DirBuilder::new().recursive(true).mode(mode).create(path)?;
        }
        Ok(())
    }

    pub fn open_nofollow_read(path: &Path) -> io::Result<File> {
        let mut opts = OpenOptions::new();
        opts.read(true);
        let flags = O_NOFOLLOW | O_CLOEXEC;
        if flags != 0 {
            opts.custom_flags(flags);
        }
        opts.open(path)
    }

    pub fn open_nofollow_create_new(path: &Path, mode: u32) -> io::Result<File> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true).mode(mode);
        let flags = O_NOFOLLOW | O_CLOEXEC;
        if flags != 0 {
            opts.custom_flags(flags);
        }
        let file = opts.open(path)?;
        // Enforce exact mode on the opened FD regardless of process umask.
        file.set_permissions(Permissions::from_mode(mode))?;
        Ok(file)
    }

    pub fn open_lock_file(path: &Path) -> io::Result<File> {
        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create(true).truncate(false).mode(0o600);
        let flags = O_NOFOLLOW | O_CLOEXEC;
        if flags != 0 {
            opts.custom_flags(flags);
        }
        let file = opts.open(path)?;
        let meta = file.metadata()?;
        if !meta.file_type().is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "provenance lock path is not a regular file",
            ));
        }
        Ok(file)
    }

    /// Verifies via `fstat` on the already-opened `file` descriptor that it is a regular
    /// file owned by the current effective UID with zero group/other permission bits (`& 0o077 == 0`).
    pub fn verify_secret_file_fd(file: &File, label: &str) -> io::Result<u64> {
        let meta = file.metadata()?;
        if !meta.file_type().is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{label} is not a regular file"),
            ));
        }
        let euid = current_euid();
        if meta.uid() != euid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "{label} is owned by uid {} instead of current effective uid {euid}",
                    meta.uid()
                ),
            ));
        }
        let perm = meta.mode() & 0o777;
        if (perm & 0o077) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "{label} has insecure permissions {perm:04o}; expected 0600 (no group/other access)"
                ),
            ));
        }
        Ok(meta.len())
    }

    pub fn ensure_private_dir_mode(path: &Path) -> io::Result<()> {
        create_dir_mode(path, 0o700)?;
        let meta = fs::symlink_metadata(path)?;
        if !meta.file_type().is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "keys directory path is not a directory",
            ));
        }
        let _ = fs::set_permissions(path, Permissions::from_mode(0o700));
        Ok(())
    }
}

struct FlockGuard(File);

impl Drop for FlockGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            let _ = sys_fs::unlock(&self.0);
        }
        #[cfg(not(unix))]
        {
            let _ = &self.0;
        }
    }
}

fn store_path_mutex(store_dir: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
    let table = LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = fs::canonicalize(store_dir).unwrap_or_else(|_| store_dir.to_path_buf());
    let mut guard = table.lock().unwrap_or_else(|p| p.into_inner());
    guard
        .entry(key)
        .or_insert_with(|| Arc::new(Mutex::new(())))
        .clone()
}

fn with_store_lock<T>(store_dir: &Path, f: impl FnOnce() -> Result<T>) -> Result<T> {
    fs::create_dir_all(store_dir)
        .with_context(|| format!("creating provenance store dir {}", store_dir.display()))?;
    let path_lock = store_path_mutex(store_dir);
    let _local = path_lock.lock().unwrap_or_else(|p| p.into_inner());
    let lock_path = store_dir.join(".provenance.lock");
    #[cfg(unix)]
    let _flock = {
        let file = sys_fs::open_lock_file(&lock_path)
            .with_context(|| format!("opening provenance lock {}", lock_path.display()))?;
        sys_fs::lock_exclusive(&file)
            .with_context(|| format!("locking provenance store {}", store_dir.display()))?;
        FlockGuard(file)
    };
    #[cfg(not(unix))]
    let _flock = {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .with_context(|| format!("opening provenance lock {}", lock_path.display()))?;
        FlockGuard(file)
    };
    f()
}

fn next_temp_suffix() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    COUNTER.fetch_add(1, Ordering::Relaxed)
}

fn read_bounded_utf8_from_file(
    file: File,
    path: &Path,
    max_bytes: u64,
    label: &str,
) -> Result<String> {
    let mut raw_bytes = Vec::new();
    file.take(max_bytes + 1)
        .read_to_end(&mut raw_bytes)
        .with_context(|| format!("reading {label} {}", path.display()))?;
    if (raw_bytes.len() as u64) > max_bytes {
        bail!(
            "{label} {} exceeds maximum size ({max_bytes} bytes)",
            path.display()
        );
    }
    String::from_utf8(raw_bytes)
        .with_context(|| format!("decoding UTF-8 {label} {}", path.display()))
}

fn read_bounded_utf8_file(path: &Path, max_bytes: u64, label: &str) -> Result<String> {
    let file =
        File::open(path).with_context(|| format!("opening {label} {}", path.display()))?;
    read_bounded_utf8_from_file(file, path, max_bytes, label)
}

fn write_file_atomic(dest: &Path, bytes: &[u8], unix_mode: u32, verify_secret: bool) -> Result<()> {
    let parent = dest
        .parent()
        .ok_or_else(|| anyhow!("destination path has no parent: {}", dest.display()))?;
    fs::create_dir_all(parent)
        .with_context(|| format!("creating parent directory {}", parent.display()))?;

    let stem = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("provenance");
    let tmp_name = format!(".tmp.{stem}.{}.{}", std::process::id(), next_temp_suffix());
    let tmp_path = parent.join(tmp_name);

    let write_res: Result<()> = (|| {
        #[cfg(unix)]
        let mut file = sys_fs::open_nofollow_create_new(&tmp_path, unix_mode)
            .with_context(|| format!("creating temp file {}", tmp_path.display()))?;
        #[cfg(not(unix))]
        let mut file = {
            let _ = unix_mode;
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
                .with_context(|| format!("creating temp file {}", tmp_path.display()))?
        };

        #[cfg(unix)]
        if verify_secret {
            let _ = sys_fs::verify_secret_file_fd(&file, "temp signing key")?;
        }
        #[cfg(not(unix))]
        {
            let _ = verify_secret;
        }

        file.write_all(bytes)
            .with_context(|| format!("writing {}", tmp_path.display()))?;
        file.flush()
            .with_context(|| format!("flushing {}", tmp_path.display()))?;
        file.sync_all()
            .with_context(|| format!("fsyncing {}", tmp_path.display()))?;
        drop(file);

        fs::rename(&tmp_path, dest)
            .with_context(|| format!("renaming {} -> {}", tmp_path.display(), dest.display()))?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

// ============================================================================
// 1. True RFC-6962 Merkle Dataset Tree & Strict Proof Verifier
// ============================================================================

/// Domain-separated root hash of an empty RFC-6962 dataset Merkle tree:
/// `SHA256(b"tachibana:merkle-empty:v1\0")`.
pub fn merkle_empty_root() -> [u8; 32] {
    Sha256::digest(MERKLE_EMPTY_DOMAIN_TAG).into()
}

/// RFC-6962 leaf hash with `0x00` raw-byte domain separation:
/// `SHA256(0x00 || raw_leaf)`.
pub fn merkle_leaf_hash(raw_leaf: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([0x00u8]);
    hasher.update(raw_leaf);
    hasher.finalize().into()
}

/// RFC-6962 internal node hash with `0x01` raw-byte domain separation:
/// `SHA256(0x01 || left_32bytes || right_32bytes)`.
pub fn merkle_node_hash(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([0x01u8]);
    hasher.update(left);
    hasher.update(right);
    hasher.finalize().into()
}

/// Largest power of two strictly less than `n` (requires `n >= 2`).
#[inline]
fn largest_power_of_two_less_than(n: usize) -> usize {
    debug_assert!(n >= 2);
    1usize << (n - 1).ilog2()
}

/// Side on which a sibling node sits relative to the running hash in an RFC-6962 audit path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SiblingSide {
    Left,
    Right,
}

/// One step in a bottom-up RFC-6962 Merkle inclusion proof.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProofStep {
    pub side: SiblingSide,
    pub hash: String,
}

/// Bottom-up RFC-6962 inclusion proof for a single leaf in a dataset Merkle tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProof {
    pub leaf_index: usize,
    pub total_leaves: usize,
    pub leaf_hash: String,
    pub root: String,
    pub siblings: Vec<MerkleProofStep>,
}

#[derive(Debug, Clone)]
struct MerkleNode {
    hash: [u8; 32],
    left: usize,
    right: usize,
}

/// Deterministic, deduplicated, lexicographically sorted RFC-6962 Merkle tree.
#[derive(Debug, Clone)]
pub struct MerkleTree {
    leaves: Vec<[u8; 32]>,
    nodes: Vec<MerkleNode>,
    root_node: Option<usize>,
    root: [u8; 32],
}

impl MerkleTree {
    /// Builds a Merkle tree from raw leaf byte slices.
    ///
    /// Leaf hashes are computed with `0x00` domain separation, sorted lexicographically,
    /// and deduplicated before constructing the RFC-6962 tree.
    pub fn from_raw_leaves<I, B>(items: I) -> Self
    where
        I: IntoIterator<Item = B>,
        B: AsRef<[u8]>,
    {
        let hashes: Vec<[u8; 32]> = items
            .into_iter()
            .map(|b| merkle_leaf_hash(b.as_ref()))
            .collect();
        Self::from_leaf_hashes(hashes)
    }

    /// Builds a Merkle tree from JSON items serialized canonically (sorted keys, finite floats).
    pub fn from_json_items(items: &[serde_json::Value]) -> Result<Self> {
        let mut hashes = Vec::with_capacity(items.len());
        for (idx, item) in items.iter().enumerate() {
            let canonical = canonical_json_bytes(item)
                .with_context(|| format!("canonicalizing JSON dataset item #{idx}"))?;
            hashes.push(merkle_leaf_hash(&canonical));
        }
        Ok(Self::from_leaf_hashes(hashes))
    }

    /// Builds a Merkle tree from non-empty JSONL lines (each line canonicalized as JSON).
    pub fn from_jsonl(jsonl: &str) -> Result<Self> {
        let mut hashes = Vec::new();
        for (line_no, line) in jsonl.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(trimmed)
                .with_context(|| format!("parsing JSONL line {}", line_no + 1))?;
            let canonical = canonical_json_bytes(&val)
                .with_context(|| format!("canonicalizing JSONL line {}", line_no + 1))?;
            hashes.push(merkle_leaf_hash(&canonical));
        }
        Ok(Self::from_leaf_hashes(hashes))
    }

    /// Builds a Merkle tree from a JSONL file on disk.
    pub fn from_jsonl_file(path: &Path) -> Result<Self> {
        let content = fs::read_to_string(path)
            .with_context(|| format!("reading JSONL dataset {}", path.display()))?;
        Self::from_jsonl(&content)
    }

    /// Builds an RFC-6962 Merkle tree from precomputed 32-byte leaf hashes.
    ///
    /// Leaf hashes are sorted lexicographically and deduplicated.
    pub fn from_leaf_hashes(mut hashes: Vec<[u8; 32]>) -> Self {
        hashes.sort_unstable();
        hashes.dedup();
        if hashes.is_empty() {
            return Self {
                leaves: Vec::new(),
                nodes: Vec::new(),
                root_node: None,
                root: merkle_empty_root(),
            };
        }
        let mut nodes = Vec::with_capacity(hashes.len().saturating_mul(2).saturating_sub(1));
        let root_idx = build_rfc6962_subtree(&hashes, &mut nodes);
        let root = nodes[root_idx].hash;
        Self {
            leaves: hashes,
            nodes,
            root_node: Some(root_idx),
            root,
        }
    }

    /// Returns the raw 32-byte Merkle root.
    pub fn root(&self) -> [u8; 32] {
        self.root
    }

    /// Returns the lowercase 64-char hex Merkle root.
    pub fn root_hex(&self) -> String {
        hex::encode(self.root)
    }

    /// Returns the number of unique leaves in the tree.
    pub fn len(&self) -> usize {
        self.leaves.len()
    }

    /// Returns `true` if the tree has zero leaves.
    pub fn is_empty(&self) -> bool {
        self.leaves.is_empty()
    }

    /// Returns the deduplicated, lexicographically sorted 32-byte leaf hashes.
    pub fn leaf_hashes(&self) -> &[[u8; 32]] {
        &self.leaves
    }

    /// Generates an RFC-6962 inclusion proof for `leaf_index` in `0..self.len()`.
    pub fn proof_for_index(&self, leaf_index: usize) -> Result<MerkleProof> {
        let total_leaves = self.leaves.len();
        let Some(root_idx) = self.root_node else {
            bail!("cannot generate inclusion proof for empty Merkle tree");
        };
        if leaf_index >= total_leaves {
            bail!("leaf_index {leaf_index} out of bounds for tree with {total_leaves} leaves");
        }
        let mut siblings = Vec::new();
        collect_rfc6962_proof(&self.nodes, root_idx, leaf_index, total_leaves, &mut siblings);
        Ok(MerkleProof {
            leaf_index,
            total_leaves,
            leaf_hash: hex::encode(self.leaves[leaf_index]),
            root: hex::encode(self.root),
            siblings,
        })
    }

    /// Generates an RFC-6962 inclusion proof for a specific 32-byte leaf hash.
    pub fn proof_for_leaf_hash(&self, leaf_hash: &[u8; 32]) -> Result<MerkleProof> {
        let idx = self
            .leaves
            .binary_search(leaf_hash)
            .map_err(|_| anyhow!("leaf hash not found in Merkle tree"))?;
        self.proof_for_index(idx)
    }

    /// Generates an RFC-6962 inclusion proof for a raw leaf byte slice.
    pub fn proof_for_raw_leaf(&self, raw_leaf: &[u8]) -> Result<MerkleProof> {
        let h = merkle_leaf_hash(raw_leaf);
        self.proof_for_leaf_hash(&h)
    }

    /// Generates an RFC-6962 inclusion proof for a JSON item (canonicalized first).
    pub fn proof_for_json_item(&self, item: &serde_json::Value) -> Result<MerkleProof> {
        let canonical = canonical_json_bytes(item)?;
        self.proof_for_raw_leaf(&canonical)
    }
}

fn build_rfc6962_subtree(leaves: &[[u8; 32]], nodes: &mut Vec<MerkleNode>) -> usize {
    let n = leaves.len();
    debug_assert!(n >= 1);
    if n == 1 {
        let idx = nodes.len();
        nodes.push(MerkleNode {
            hash: leaves[0],
            left: usize::MAX,
            right: usize::MAX,
        });
        return idx;
    }
    let k = largest_power_of_two_less_than(n);
    let left_idx = build_rfc6962_subtree(&leaves[..k], nodes);
    let right_idx = build_rfc6962_subtree(&leaves[k..], nodes);
    let hash = merkle_node_hash(&nodes[left_idx].hash, &nodes[right_idx].hash);
    let idx = nodes.len();
    nodes.push(MerkleNode {
        hash,
        left: left_idx,
        right: right_idx,
    });
    idx
}

fn collect_rfc6962_proof(
    nodes: &[MerkleNode],
    node_idx: usize,
    m: usize,
    n: usize,
    out: &mut Vec<MerkleProofStep>,
) {
    if n <= 1 {
        return;
    }
    let k = largest_power_of_two_less_than(n);
    let node = &nodes[node_idx];
    if m < k {
        collect_rfc6962_proof(nodes, node.left, m, k, out);
        out.push(MerkleProofStep {
            side: SiblingSide::Right,
            hash: hex::encode(nodes[node.right].hash),
        });
    } else {
        collect_rfc6962_proof(nodes, node.right, m - k, n - k, out);
        out.push(MerkleProofStep {
            side: SiblingSide::Left,
            hash: hex::encode(nodes[node.left].hash),
        });
    }
}

/// Computes the exact bottom-up sequence of [`SiblingSide`] directions mandated by RFC-6962
/// for leaf `leaf_index` in a tree of size `total_leaves`.
fn expected_rfc6962_sides(leaf_index: usize, total_leaves: usize) -> Result<Vec<SiblingSide>> {
    if total_leaves == 0 {
        bail!("merkle proof cannot have total_leaves == 0");
    }
    if leaf_index >= total_leaves {
        bail!(
            "merkle proof leaf_index ({leaf_index}) must be strictly less than total_leaves ({total_leaves})"
        );
    }
    let mut sides = Vec::new();
    fill_expected_rfc6962_sides(leaf_index, total_leaves, &mut sides);
    Ok(sides)
}

fn fill_expected_rfc6962_sides(m: usize, n: usize, out: &mut Vec<SiblingSide>) {
    if n <= 1 {
        return;
    }
    let k = largest_power_of_two_less_than(n);
    if m < k {
        fill_expected_rfc6962_sides(m, k, out);
        out.push(SiblingSide::Right);
    } else {
        fill_expected_rfc6962_sides(m - k, n - k, out);
        out.push(SiblingSide::Left);
    }
}

/// Strictly verifies an RFC-6962 [`MerkleProof`] against `expected_root`, returning a
/// detailed error if `leaf_index`, `total_leaves`, sibling direction bit-pattern, or
/// computed root fails validation.
pub fn verify_merkle_proof_detailed(proof: &MerkleProof, expected_root: &str) -> Result<()> {
    let expected_sides = expected_rfc6962_sides(proof.leaf_index, proof.total_leaves)?;
    if proof.siblings.len() != expected_sides.len() {
        bail!(
            "merkle proof sibling count mismatch for (leaf_index={}, total_leaves={}): expected {}, got {}",
            proof.leaf_index,
            proof.total_leaves,
            expected_sides.len(),
            proof.siblings.len()
        );
    }

    let expected_root_bytes = decode_hex_32(expected_root, "expected_root")?;
    let claimed_root_bytes = decode_hex_32(&proof.root, "proof.root")?;
    if !bool::from(claimed_root_bytes.ct_eq(&expected_root_bytes)) {
        bail!("merkle proof claimed root does not match expected_root");
    }

    let mut acc = decode_hex_32(&proof.leaf_hash, "proof.leaf_hash")?;
    for (step_idx, (step, expected_side)) in
        proof.siblings.iter().zip(expected_sides.iter()).enumerate()
    {
        if step.side != *expected_side {
            bail!(
                "merkle proof direction mismatch at step {step_idx} for (leaf_index={}, total_leaves={}): expected {:?}, got {:?}",
                proof.leaf_index,
                proof.total_leaves,
                expected_side,
                step.side
            );
        }
        let sib = decode_hex_32(&step.hash, "proof sibling hash")?;
        acc = match step.side {
            SiblingSide::Left => merkle_node_hash(&sib, &acc),
            SiblingSide::Right => merkle_node_hash(&acc, &sib),
        };
    }

    if !bool::from(acc.ct_eq(&expected_root_bytes)) {
        bail!("merkle proof recomputed root does not match expected_root");
    }
    Ok(())
}

/// Strictly verifies an RFC-6962 [`MerkleProof`] against `expected_root` (fail-closed `bool`).
pub fn verify_merkle_proof(proof: &MerkleProof, expected_root: &str) -> bool {
    verify_merkle_proof_detailed(proof, expected_root).is_ok()
}

/// Outcome of verifying an RFC-6962 [`MerkleProof`] against an expected root and tree size.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProofVerification {
    pub valid: bool,
    pub leaf_index: usize,
    pub total_leaves: usize,
    pub expected_total_leaves: usize,
    pub reason: String,
}

/// Strictly verifies an RFC-6962 [`MerkleProof`] against both `expected_root` and an
/// expected tree leaf count `expected_total_leaves`.
///
/// Checking `proof.total_leaves == expected_total_leaves` rejects forged 1-leaf proofs
/// (where `leaf_hash == expected_root` with zero siblings) submitted against a multi-leaf tree.
pub fn verify_merkle_proof_for_size(
    proof: &MerkleProof,
    expected_root: &str,
    expected_total_leaves: usize,
) -> MerkleProofVerification {
    if proof.total_leaves != expected_total_leaves {
        return MerkleProofVerification {
            valid: false,
            leaf_index: proof.leaf_index,
            total_leaves: proof.total_leaves,
            expected_total_leaves,
            reason: format!(
                "merkle proof total_leaves ({}) does not match expected_total_leaves ({expected_total_leaves})",
                proof.total_leaves
            ),
        };
    }
    match verify_merkle_proof_detailed(proof, expected_root) {
        Ok(()) => MerkleProofVerification {
            valid: true,
            leaf_index: proof.leaf_index,
            total_leaves: proof.total_leaves,
            expected_total_leaves,
            reason: "verified".to_string(),
        },
        Err(e) => MerkleProofVerification {
            valid: false,
            leaf_index: proof.leaf_index,
            total_leaves: proof.total_leaves,
            expected_total_leaves,
            reason: e.to_string(),
        },
    }
}

/// Verifies that `raw_leaf` hashes to `proof.leaf_hash` and passes strict RFC-6962 inclusion.
pub fn verify_raw_leaf_inclusion(
    raw_leaf: &[u8],
    proof: &MerkleProof,
    expected_root: &str,
) -> Result<()> {
    let expected_leaf = merkle_leaf_hash(raw_leaf);
    let claimed_leaf = decode_hex_32(&proof.leaf_hash, "proof.leaf_hash")?;
    if !bool::from(expected_leaf.ct_eq(&claimed_leaf)) {
        bail!("raw leaf hash does not match proof.leaf_hash");
    }
    verify_merkle_proof_detailed(proof, expected_root)
}

/// Verifies that canonicalized JSON `item` is included in `expected_root` via `proof`.
pub fn verify_json_item_inclusion(
    item: &serde_json::Value,
    proof: &MerkleProof,
    expected_root: &str,
) -> Result<()> {
    let canonical = canonical_json_bytes(item)?;
    verify_raw_leaf_inclusion(&canonical, proof, expected_root)
}

// ============================================================================
// 2. Hardened Ed25519 Key Management (ring::signature, 0600 + fstat)
// ============================================================================

#[derive(Serialize, Deserialize)]
struct PersistedSigningKey {
    version: String,
    pubkey: String,
    pkcs8_hex: String,
}

/// Hardened Ed25519 signing key backed by `ring::signature::Ed25519KeyPair`.
///
/// Redacts secret key bytes in `Debug` output and zeroizes its PKCS#8 buffer on `Drop`.
pub struct SigningKey {
    key_pair: Ed25519KeyPair,
    pkcs8_bytes: Vec<u8>,
    pubkey_bytes: [u8; 32],
    pubkey: String,
}

impl fmt::Debug for SigningKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SigningKey")
            .field("pubkey", &self.pubkey)
            .finish_non_exhaustive()
    }
}

impl Drop for SigningKey {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.pkcs8_bytes);
    }
}

impl SigningKey {
    /// Generates a fresh Ed25519 signing key using OS CSPRNG (`ring::rand::SystemRandom`).
    pub fn generate() -> Result<Self> {
        let rng = SystemRandom::new();
        let doc = Ed25519KeyPair::generate_pkcs8(&rng)
            .map_err(|_| anyhow!("Ed25519 key generation failed"))?;
        Self::from_pkcs8(doc.as_ref())
    }

    /// Constructs a [`SigningKey`] from RFC 8410 PKCS#8 v2 bytes.
    pub fn from_pkcs8(pkcs8_bytes: &[u8]) -> Result<Self> {
        let key_pair = Ed25519KeyPair::from_pkcs8(pkcs8_bytes)
            .map_err(|e| anyhow!("invalid Ed25519 PKCS#8 key: {e}"))?;
        let pubkey_bytes: [u8; 32] = key_pair
            .public_key()
            .as_ref()
            .try_into()
            .map_err(|_| anyhow!("unexpected Ed25519 public key length"))?;
        let pubkey = format_pubkey(&pubkey_bytes);
        Ok(Self {
            key_pair,
            pkcs8_bytes: pkcs8_bytes.to_vec(),
            pubkey_bytes,
            pubkey,
        })
    }

    /// Canonical public key string (`"ed25519:<64-lowercase-hex>"`).
    pub fn pubkey(&self) -> &str {
        &self.pubkey
    }

    /// Raw 32-byte Ed25519 public key.
    pub fn pubkey_bytes(&self) -> [u8; 32] {
        self.pubkey_bytes
    }

    /// Derived 64-char lowercase hex root identity ID for this key.
    pub fn identity_id(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(IDENTITY_ID_DOMAIN_TAG);
        hasher.update(self.pubkey_bytes);
        hex::encode(hasher.finalize())
    }

    /// Produces a 64-byte RFC 8032 Ed25519 signature over `message`.
    pub fn sign_bytes(&self, message: &[u8]) -> [u8; 64] {
        let sig = self.key_pair.sign(message);
        let mut out = [0u8; 64];
        out.copy_from_slice(sig.as_ref());
        out
    }

    /// Saves this signing key to `<store_dir>/keys/signing.key` with mode `0600` on Unix.
    ///
    /// Refuses to overwrite an existing key unless `overwrite == true`.
    /// Never stores any machine-local filesystem path inside the key file.
    pub fn save_to_store(&self, store_dir: &Path, overwrite: bool) -> Result<PathBuf> {
        with_store_lock(store_dir, || {
            let keys_dir = store_dir.join("keys");
            #[cfg(unix)]
            sys_fs::ensure_private_dir_mode(&keys_dir)
                .with_context(|| format!("creating private keys dir {}", keys_dir.display()))?;
            #[cfg(not(unix))]
            fs::create_dir_all(&keys_dir)
                .with_context(|| format!("creating keys dir {}", keys_dir.display()))?;

            let key_path = keys_dir.join("signing.key");
            let payload = PersistedSigningKey {
                version: SIGNING_KEY_FILE_VERSION.to_string(),
                pubkey: self.pubkey.clone(),
                pkcs8_hex: hex::encode(&self.pkcs8_bytes),
            };
            let mut encoded = serde_json::to_vec_pretty(&payload)
                .context("serializing Ed25519 signing key payload")?;
            encoded.push(b'\n');
            zeroize_bytes(&mut payload.pkcs8_hex.into_bytes());

            let result: Result<()> = if !overwrite {
                #[cfg(unix)]
                let mut file = match sys_fs::open_nofollow_create_new(&key_path, 0o600) {
                    Ok(f) => f,
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                        bail!(
                            "signing key already exists at {}; pass overwrite=true to replace",
                            key_path.display()
                        );
                    }
                    Err(e) => {
                        return Err(e).with_context(|| {
                            format!("creating signing key {}", key_path.display())
                        });
                    }
                };
                #[cfg(not(unix))]
                let mut file = match std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&key_path)
                {
                    Ok(f) => f,
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                        bail!(
                            "signing key already exists at {}; pass overwrite=true to replace",
                            key_path.display()
                        );
                    }
                    Err(e) => {
                        return Err(e).with_context(|| {
                            format!("creating signing key {}", key_path.display())
                        });
                    }
                };

                #[cfg(unix)]
                let _ = sys_fs::verify_secret_file_fd(&file, "signing key")?;

                file.write_all(&encoded)
                    .with_context(|| format!("writing signing key {}", key_path.display()))?;
                file.flush()
                    .with_context(|| format!("flushing signing key {}", key_path.display()))?;
                file.sync_all()
                    .with_context(|| format!("fsyncing signing key {}", key_path.display()))?;
                Ok(())
            } else {
                write_file_atomic(&key_path, &encoded, 0o600, true)
            };

            zeroize_bytes(&mut encoded);
            result?;
            Ok(key_path)
        })
    }

    /// Generates a new Ed25519 signing key and persists it to `<store_dir>/keys/signing.key`.
    pub fn generate_in_store(store_dir: &Path, overwrite: bool) -> Result<Self> {
        let key = Self::generate()?;
        key.save_to_store(store_dir, overwrite)?;
        Ok(key)
    }

    /// Loads `<store_dir>/keys/signing.key`, verifying file type, owner UID, and `0600`
    /// permissions via `fstat` on the opened file descriptor before reading (zero TOCTOU).
    pub fn load_from_store(store_dir: &Path) -> Result<Self> {
        let key_path = store_dir.join("keys").join("signing.key");
        #[cfg(unix)]
        let mut file = sys_fs::open_nofollow_read(&key_path)
            .with_context(|| format!("opening signing key {}", key_path.display()))?;
        #[cfg(not(unix))]
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .open(&key_path)
            .with_context(|| format!("opening signing key {}", key_path.display()))?;

        #[cfg(unix)]
        let file_len = sys_fs::verify_secret_file_fd(&file, "signing key")
            .with_context(|| format!("verifying signing key FD {}", key_path.display()))?;
        #[cfg(not(unix))]
        let file_len = {
            let meta = file
                .metadata()
                .with_context(|| format!("inspecting signing key {}", key_path.display()))?;
            if !meta.file_type().is_file() {
                bail!("signing key {} is not a regular file", key_path.display());
            }
            meta.len()
        };

        if file_len > MAX_KEY_FILE_BYTES {
            bail!(
                "signing key file {} exceeds maximum size ({MAX_KEY_FILE_BYTES} bytes)",
                key_path.display()
            );
        }

        let mut raw = Vec::with_capacity(file_len as usize);
        std::io::Read::by_ref(&mut file)
            .take(MAX_KEY_FILE_BYTES + 1)
            .read_to_end(&mut raw)
            .with_context(|| format!("reading signing key {}", key_path.display()))?;
        if (raw.len() as u64) > MAX_KEY_FILE_BYTES {
            zeroize_bytes(&mut raw);
            bail!(
                "signing key file {} exceeded maximum size during read",
                key_path.display()
            );
        }

        let parse_res: Result<Self> = (|| {
            let persisted: PersistedSigningKey = serde_json::from_slice(&raw)
                .with_context(|| format!("parsing signing key {}", key_path.display()))?;
            let mut pkcs8_hex_bytes = persisted.pkcs8_hex.into_bytes();
            let decoded_res: Result<Self> = (|| {
                if persisted.version != SIGNING_KEY_FILE_VERSION {
                    bail!(
                        "unsupported signing key file version '{}' (expected '{}')",
                        persisted.version,
                        SIGNING_KEY_FILE_VERSION
                    );
                }
                let _ = parse_pubkey(&persisted.pubkey)?;
                let mut pkcs8_bytes = hex::decode(&pkcs8_hex_bytes)
                    .context("decoding signing key PKCS#8 hex")?;
                let key_res = Self::from_pkcs8(&pkcs8_bytes);
                zeroize_bytes(&mut pkcs8_bytes);
                let key = key_res?;
                if key.pubkey() != persisted.pubkey {
                    bail!("signing key file pubkey field does not match PKCS#8 public key");
                }
                Ok(key)
            })();
            zeroize_bytes(&mut pkcs8_hex_bytes);
            decoded_res
        })();

        zeroize_bytes(&mut raw);
        parse_res
    }
}

fn verify_ed25519_sig(pubkey_bytes: &[u8; 32], message: &[u8], sig_bytes: &[u8; 64]) -> bool {
    UnparsedPublicKey::new(&ED25519, pubkey_bytes)
        .verify(message, sig_bytes)
        .is_ok()
}

// ============================================================================
// 3. Trust Store & Strictly Directed Key Rotation (Fork & Revocation Hardened)
// ============================================================================

/// A trusted root public key anchor stored in `trust.json` (portable, zero local paths).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustedKey {
    pub pubkey: String,
    pub identity_id: String,
    pub label: String,
    pub added_utc: String,
}

/// Dual-signed key rotation certificate authorizing a strictly directed forward
/// delegation `old_pubkey -> new_pubkey` for a specific `root_identity_id`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyRotationCert {
    pub version: String,
    pub root_identity_id: String,
    pub seq: u64,
    pub old_pubkey: String,
    pub new_pubkey: String,
    pub issued_utc: String,
    pub reason: String,
    pub old_signature_hex: String,
    pub new_signature_hex: String,
}

/// Produces the canonical, domain-separated, length-prefixed bytes signed by both
/// `old_pubkey` and `new_pubkey` in a [`KeyRotationCert`].
pub fn canonical_rotation_bytes(cert: &KeyRotationCert) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(KEY_ROTATION_DOMAIN_TAG);
    push_lp_str(&mut buf, &cert.version);
    push_lp_str(&mut buf, &cert.root_identity_id);
    buf.extend_from_slice(&cert.seq.to_le_bytes());
    push_lp_str(&mut buf, &cert.old_pubkey);
    push_lp_str(&mut buf, &cert.new_pubkey);
    push_lp_str(&mut buf, &cert.issued_utc);
    push_lp_str(&mut buf, &cert.reason);
    Ok(buf)
}

/// Creates a dual-signed [`KeyRotationCert`] at `Utc::now()`.
pub fn issue_rotation_cert(
    old_key: &SigningKey,
    new_key: &SigningKey,
    root_pubkey: &str,
    seq: u64,
    reason: impl Into<String>,
) -> Result<KeyRotationCert> {
    issue_rotation_cert_at(old_key, new_key, root_pubkey, seq, reason, Utc::now())
}

/// Creates a dual-signed [`KeyRotationCert`] at an explicit timestamp `issued_utc`.
pub fn issue_rotation_cert_at(
    old_key: &SigningKey,
    new_key: &SigningKey,
    root_pubkey: &str,
    seq: u64,
    reason: impl Into<String>,
    issued_utc: DateTime<Utc>,
) -> Result<KeyRotationCert> {
    if seq == 0 {
        bail!("key rotation seq must be >= 1");
    }
    if old_key.pubkey() == new_key.pubkey() {
        bail!("key rotation old_pubkey and new_pubkey must be distinct");
    }
    let root_identity_id = derive_identity_id(root_pubkey)?;
    let mut cert = KeyRotationCert {
        version: KEY_ROTATION_VERSION.to_string(),
        root_identity_id,
        seq,
        old_pubkey: old_key.pubkey().to_string(),
        new_pubkey: new_key.pubkey().to_string(),
        issued_utc: issued_utc.to_rfc3339(),
        reason: reason.into(),
        old_signature_hex: String::new(),
        new_signature_hex: String::new(),
    };
    let payload = canonical_rotation_bytes(&cert)?;
    cert.old_signature_hex = hex::encode(old_key.sign_bytes(&payload));
    cert.new_signature_hex = hex::encode(new_key.sign_bytes(&payload));
    Ok(cert)
}

/// Cryptographically verifies a [`KeyRotationCert`]'s structure and BOTH Ed25519 signatures.
pub fn verify_rotation_cert(cert: &KeyRotationCert) -> Result<()> {
    if cert.version != KEY_ROTATION_VERSION {
        bail!(
            "unsupported key rotation version '{}' (expected '{}')",
            cert.version,
            KEY_ROTATION_VERSION
        );
    }
    if cert.seq == 0 {
        bail!("key rotation seq must be >= 1");
    }
    if !is_valid_hex_64(&cert.root_identity_id) {
        bail!("invalid root_identity_id in key rotation cert");
    }
    let old_pk = parse_pubkey(&cert.old_pubkey)?;
    let new_pk = parse_pubkey(&cert.new_pubkey)?;
    if bool::from(old_pk.ct_eq(&new_pk)) {
        bail!("self-rotation certificate is forbidden");
    }
    let old_sig = decode_hex_64(&cert.old_signature_hex, "old_signature_hex")?;
    let new_sig = decode_hex_64(&cert.new_signature_hex, "new_signature_hex")?;
    let payload = canonical_rotation_bytes(cert)?;
    if !verify_ed25519_sig(&old_pk, &payload, &old_sig) {
        bail!("key rotation old_pubkey signature verification failed");
    }
    if !verify_ed25519_sig(&new_pk, &payload, &new_sig) {
        bail!("key rotation new_pubkey signature verification failed");
    }
    Ok(())
}

/// Outcome of resolving whether a receipt's `author_pubkey` is trusted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustResolution {
    pub trusted: bool,
    pub pinned: bool,
    pub fork_conflict: bool,
    pub revoked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_pubkey: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_identity_id: Option<String>,
    #[serde(default)]
    pub rotation_chain: Vec<String>,
    pub reason: String,
}

/// Portable trust store persisted at `<store_dir>/trust.json`.
///
/// Contains zero machine-local paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustStore {
    pub version: String,
    #[serde(default)]
    pub trusted_roots: Vec<TrustedKey>,
    #[serde(default)]
    pub rotations: Vec<KeyRotationCert>,
    #[serde(default)]
    pub revoked_pubkeys: BTreeSet<String>,
}

impl Default for TrustStore {
    fn default() -> Self {
        Self::new()
    }
}

impl TrustStore {
    /// Creates a new empty trust store (fails closed until roots are configured).
    pub fn new() -> Self {
        Self {
            version: TRUST_STORE_VERSION.to_string(),
            trusted_roots: Vec::new(),
            rotations: Vec::new(),
            revoked_pubkeys: BTreeSet::new(),
        }
    }

    /// Loads `<store_dir>/trust.json`, returning an empty fail-closed [`TrustStore`] if absent.
    pub fn load(store_dir: &Path) -> Result<Self> {
        let path = store_dir.join("trust.json");
        let file = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::new()),
            Err(e) => {
                return Err(e).with_context(|| format!("opening trust store {}", path.display()));
            }
        };
        let raw =
            read_bounded_utf8_from_file(file, &path, MAX_TRUST_STORE_BYTES, "trust store")?;
        let store: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parsing trust store {}", path.display()))?;
        if store.version != TRUST_STORE_VERSION {
            bail!(
                "unsupported trust store version '{}' (expected '{}')",
                store.version,
                TRUST_STORE_VERSION
            );
        }
        Ok(store)
    }

    /// Atomically saves this trust store to `<store_dir>/trust.json` under the store lock.
    pub fn save(&self, store_dir: &Path) -> Result<PathBuf> {
        with_store_lock(store_dir, || {
            let path = store_dir.join("trust.json");
            let mut bytes =
                serde_json::to_vec_pretty(self).context("serializing provenance trust store")?;
            bytes.push(b'\n');
            write_file_atomic(&path, &bytes, 0o644, false)?;
            Ok(path)
        })
    }

    /// Adds a trusted root public key anchor (idempotent if already present).
    pub fn add_trusted_root(
        &mut self,
        pubkey: &str,
        label: impl Into<String>,
    ) -> Result<TrustedKey> {
        self.add_trusted_root_at(pubkey, label, Utc::now())
    }

    /// Adds a trusted root public key anchor with an explicit timestamp.
    pub fn add_trusted_root_at(
        &mut self,
        pubkey: &str,
        label: impl Into<String>,
        now: DateTime<Utc>,
    ) -> Result<TrustedKey> {
        let _ = parse_pubkey(pubkey)?;
        let identity_id = derive_identity_id(pubkey)?;
        if let Some(existing) = self.trusted_roots.iter().find(|r| r.pubkey == pubkey) {
            return Ok(existing.clone());
        }
        let tk = TrustedKey {
            pubkey: pubkey.to_string(),
            identity_id,
            label: label.into(),
            added_utc: now.to_rfc3339(),
        };
        self.trusted_roots.push(tk.clone());
        Ok(tk)
    }

    /// Validates and appends a dual-signed [`KeyRotationCert`].
    pub fn add_rotation(&mut self, cert: KeyRotationCert) -> Result<()> {
        verify_rotation_cert(&cert)?;
        let duplicate = self.rotations.iter().any(|existing| {
            existing.old_pubkey == cert.old_pubkey
                && existing.new_pubkey == cert.new_pubkey
                && existing.seq == cert.seq
                && existing.root_identity_id == cert.root_identity_id
        });
        if !duplicate {
            self.rotations.push(cert);
        }
        Ok(())
    }

    /// Revokes a public key, immediately blocking direct trust and any forward rotation
    /// chain passing through it.
    pub fn revoke_pubkey(&mut self, pubkey: &str) -> Result<()> {
        let _ = parse_pubkey(pubkey)?;
        self.revoked_pubkeys.insert(pubkey.to_string());
        Ok(())
    }

    /// Resolves whether `author_pubkey` is trusted under this trust store and optional
    /// pinned `expected_pubkey`.
    ///
    /// Security invariants:
    /// - When `expected_pubkey` is `Some(pin)`: ONLY exact equality with `pin` is accepted;
    ///   rotation graphs are NEVER traversed. Revoked keys are still rejected.
    /// - When `expected_pubkey` is `None` and `trusted_roots` is empty: fails closed with
    ///   `"no trusted roots configured"`.
    /// - Revoked keys immediately block direct trust and any forward rotation chain passing
    ///   through them.
    /// - Rotation traversal is strictly directed forward (`old_pubkey -> new_pubkey`),
    ///   never backward (`new_pubkey -> old_pubkey`).
    /// - Fork detection: if any key `K` has two distinct cryptographically valid outgoing
    ///   rotation certs, trust resolution flags `fork_conflict = true` and refuses to trust
    ///   any branch from `K`.
    pub fn resolve_trust(
        &self,
        author_pubkey: &str,
        expected_pubkey: Option<&str>,
    ) -> TrustResolution {
        let author_bytes = match parse_pubkey(author_pubkey) {
            Ok(b) => b,
            Err(e) => {
                return TrustResolution {
                    trusted: false,
                    pinned: expected_pubkey.is_some(),
                    fork_conflict: false,
                    revoked: false,
                    root_pubkey: None,
                    root_identity_id: None,
                    rotation_chain: Vec::new(),
                    reason: format!("invalid author_pubkey: {e}"),
                };
            }
        };

        // Case 1: Pinned expected_pubkey (exact match only; NEVER traverses rotations).
        if let Some(pin) = expected_pubkey {
            let pin_bytes = match parse_pubkey(pin) {
                Ok(b) => b,
                Err(e) => {
                    return TrustResolution {
                        trusted: false,
                        pinned: true,
                        fork_conflict: false,
                        revoked: false,
                        root_pubkey: None,
                        root_identity_id: None,
                        rotation_chain: Vec::new(),
                        reason: format!("invalid expected_pubkey: {e}"),
                    };
                }
            };
            if !bool::from(author_bytes.ct_eq(&pin_bytes)) {
                return TrustResolution {
                    trusted: false,
                    pinned: true,
                    fork_conflict: false,
                    revoked: false,
                    root_pubkey: None,
                    root_identity_id: None,
                    rotation_chain: Vec::new(),
                    reason: "author_pubkey does not match pinned expected_pubkey".to_string(),
                };
            }
            if self.revoked_pubkeys.contains(author_pubkey) {
                return TrustResolution {
                    trusted: false,
                    pinned: true,
                    fork_conflict: false,
                    revoked: true,
                    root_pubkey: None,
                    root_identity_id: None,
                    rotation_chain: Vec::new(),
                    reason: format!("pinned key {author_pubkey} is revoked"),
                };
            }
            let identity_id = derive_identity_id(author_pubkey).ok();
            return TrustResolution {
                trusted: true,
                pinned: true,
                fork_conflict: false,
                revoked: false,
                root_pubkey: Some(author_pubkey.to_string()),
                root_identity_id: identity_id,
                rotation_chain: vec![author_pubkey.to_string()],
                reason: "matched pinned expected_pubkey".to_string(),
            };
        }

        // Case 2: Fail-closed when no trusted roots are configured.
        if self.trusted_roots.is_empty() {
            return TrustResolution {
                trusted: false,
                pinned: false,
                fork_conflict: false,
                revoked: false,
                root_pubkey: None,
                root_identity_id: None,
                rotation_chain: Vec::new(),
                reason: "no trusted roots configured".to_string(),
            };
        }

        // Immediate revocation check on the leaf/author key.
        if self.revoked_pubkeys.contains(author_pubkey) {
            return TrustResolution {
                trusted: false,
                pinned: false,
                fork_conflict: false,
                revoked: true,
                root_pubkey: None,
                root_identity_id: None,
                rotation_chain: Vec::new(),
                reason: format!("author_pubkey {author_pubkey} is revoked"),
            };
        }

        // Build strictly directed outgoing map from cryptographically valid rotation certs only.
        // Any key `K` with two valid outgoing certs targeting distinct `new_pubkey` values
        // (`K -> A` and `K -> B`, `A != B`) is marked forked. Re-issuing a cert with the same
        // `new_pubkey` (`K -> A`) does not trigger a fork conflict.
        let mut outgoing: HashMap<&str, &KeyRotationCert> = HashMap::new();
        let mut forked_keys: BTreeSet<&str> = BTreeSet::new();

        for cert in &self.rotations {
            if verify_rotation_cert(cert).is_err() {
                // Invalid/forged certs cannot establish trust or DoS valid keys into a fork.
                continue;
            }
            let old = cert.old_pubkey.as_str();
            if forked_keys.contains(old) {
                continue;
            }
            if let Some(prev) = outgoing.get(old) {
                if prev.new_pubkey != cert.new_pubkey {
                    forked_keys.insert(old);
                    outgoing.remove(old);
                }
            } else {
                outgoing.insert(old, cert);
            }
        }

        let mut saw_fork_reason: Option<String> = None;
        let mut saw_revoked_reason: Option<String> = None;

        for root in &self.trusted_roots {
            let Ok(root_bytes) = parse_pubkey(&root.pubkey) else {
                continue;
            };
            let Ok(derived_id) = derive_identity_id(&root.pubkey) else {
                continue;
            };
            // Strictly enforce root_identity_id == derive_identity_id(root_pubkey).
            if root.identity_id != derived_id {
                continue;
            }
            // Revoked root blocks direct trust and every forward chain starting from it.
            if self.revoked_pubkeys.contains(&root.pubkey) {
                if bool::from(root_bytes.ct_eq(&author_bytes)) {
                    saw_revoked_reason =
                        Some(format!("trusted root {} is revoked", root.pubkey));
                } else {
                    saw_revoked_reason.get_or_insert_with(|| {
                        format!(
                            "forward rotation from revoked root {} is blocked",
                            root.pubkey
                        )
                    });
                }
                continue;
            }

            // Fork conflict check MUST run before direct root trust so an equivocating
            // trusted root is rejected consistently for both direct and rotated signatures.
            if forked_keys.contains(root.pubkey.as_str()) {
                saw_fork_reason = Some(format!(
                    "fork conflict detected: key {} signed multiple distinct outgoing rotation certs",
                    root.pubkey
                ));
                continue;
            }

            // Direct match against an unrevoked, non-forked trusted root.
            if bool::from(root_bytes.ct_eq(&author_bytes)) {
                return TrustResolution {
                    trusted: true,
                    pinned: false,
                    fork_conflict: false,
                    revoked: false,
                    root_pubkey: Some(root.pubkey.clone()),
                    root_identity_id: Some(derived_id),
                    rotation_chain: vec![root.pubkey.clone()],
                    reason: "trusted root key".to_string(),
                };
            }

            // Strictly directed forward walk: old_pubkey -> new_pubkey.
            let mut current = root.pubkey.as_str();
            let mut prev_seq: u64 = 0;
            let mut visited: BTreeSet<&str> = BTreeSet::new();
            visited.insert(current);
            let mut chain: Vec<String> = vec![root.pubkey.clone()];

            for _ in 0..MAX_ROTATION_HOPS {
                if forked_keys.contains(current) {
                    saw_fork_reason = Some(format!(
                        "fork conflict detected: key {current} signed multiple distinct outgoing rotation certs"
                    ));
                    break;
                }
                let Some(cert) = outgoing.get(current) else {
                    break;
                };
                // Strictly enforce root_identity_id binding and monotonic seq.
                if cert.root_identity_id != derived_id {
                    break;
                }
                if cert.seq <= prev_seq {
                    break;
                }

                let next = cert.new_pubkey.as_str();
                if !visited.insert(next) {
                    // Cycle guard.
                    break;
                }

                // Revocation anywhere along the chain immediately halts traversal.
                if self.revoked_pubkeys.contains(next) {
                    saw_revoked_reason = Some(format!(
                        "rotation chain from root {} blocked by revoked key {next}",
                        root.pubkey
                    ));
                    break;
                }

                // Fork conflict on `next` also rejects direct signatures from `next`.
                if forked_keys.contains(next) {
                    saw_fork_reason = Some(format!(
                        "fork conflict detected: key {next} signed multiple distinct outgoing rotation certs"
                    ));
                    break;
                }

                chain.push(next.to_string());
                if let Ok(next_bytes) = parse_pubkey(next) {
                    if bool::from(next_bytes.ct_eq(&author_bytes)) {
                        return TrustResolution {
                            trusted: true,
                            pinned: false,
                            fork_conflict: false,
                            revoked: false,
                            root_pubkey: Some(root.pubkey.clone()),
                            root_identity_id: Some(derived_id),
                            rotation_chain: chain,
                            reason: "verified via directed forward key rotation chain".to_string(),
                        };
                    }
                }

                prev_seq = cert.seq;
                current = next;
            }
        }

        if let Some(reason) = saw_fork_reason {
            return TrustResolution {
                trusted: false,
                pinned: false,
                fork_conflict: true,
                revoked: false,
                root_pubkey: None,
                root_identity_id: None,
                rotation_chain: Vec::new(),
                reason,
            };
        }

        if let Some(reason) = saw_revoked_reason {
            return TrustResolution {
                trusted: false,
                pinned: false,
                fork_conflict: false,
                revoked: true,
                root_pubkey: None,
                root_identity_id: None,
                rotation_chain: Vec::new(),
                reason,
            };
        }

        TrustResolution {
            trusted: false,
            pinned: false,
            fork_conflict: false,
            revoked: false,
            root_pubkey: None,
            root_identity_id: None,
            rotation_chain: Vec::new(),
            reason: "author_pubkey is not a trusted root or reachable via a valid forward rotation chain".to_string(),
        }
    }
}

// ============================================================================
// 4. Canonical IEEE-754 Signed Evaluation Receipts
// ============================================================================

/// Unsigned evaluation receipt inputs passed to [`sign_receipt`] / [`sign_receipt_at`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReceiptPayload {
    pub op_name: String,
    pub schema: String,
    pub model_id: String,
    pub model_sha256: String,
    pub tokenizer_sha256: String,
    pub dataset_merkle_root: String,
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// All security-relevant fields bound inside an Ed25519 evaluation receipt signature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReceiptEnvelope {
    pub version: String,
    pub algorithm: String,
    pub receipt_id: String,
    pub op_name: String,
    pub schema: String,
    pub model_id: String,
    pub model_sha256: String,
    pub tokenizer_sha256: String,
    pub dataset_merkle_root: String,
    pub metrics: BTreeMap<String, f64>,
    pub metadata: BTreeMap<String, String>,
    pub author_pubkey: String,
    pub signed_utc: String,
}

/// Complete Ed25519-signed evaluation receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReceipt {
    pub envelope: ReceiptEnvelope,
    pub canonical_digest_sha256: String,
    pub signature_hex: String,
}

impl EvalReceipt {
    /// Evaluates declarative [`PolicyGate`] predicates against this receipt's metrics.
    pub fn evaluate_gates(&self, gates: &[PolicyGate]) -> PolicyEvaluation {
        evaluate_policy_gates(&self.envelope.metrics, gates)
    }
}

/// Encodes a [`ReceiptEnvelope`] into deterministic, domain-separated, length-prefixed
/// canonical bytes (`b"tachibana:eval-receipt:v1\0"`).
///
/// Every metric key is length-prefixed UTF-8 followed by raw IEEE-754 little-endian
/// `to_bits().to_le_bytes()`, rejecting `NaN`/`Inf` and normalizing `-0.0` to `+0.0`.
pub fn canonical_envelope_bytes(envelope: &ReceiptEnvelope) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(512);
    buf.extend_from_slice(RECEIPT_DOMAIN_TAG);
    push_lp_str(&mut buf, &envelope.version);
    push_lp_str(&mut buf, &envelope.algorithm);
    push_lp_str(&mut buf, &envelope.receipt_id);
    push_lp_str(&mut buf, &envelope.op_name);
    push_lp_str(&mut buf, &envelope.schema);
    push_lp_str(&mut buf, &envelope.model_id);
    push_lp_str(&mut buf, &envelope.model_sha256);
    push_lp_str(&mut buf, &envelope.tokenizer_sha256);
    push_lp_str(&mut buf, &envelope.dataset_merkle_root);

    buf.extend_from_slice(&(envelope.metrics.len() as u64).to_le_bytes());
    for (k, &v) in &envelope.metrics {
        push_lp_str(&mut buf, k);
        let bits = normalize_ieee754_f64_bits(v, &format!("receipt metric '{k}'"))?;
        buf.extend_from_slice(&bits.to_le_bytes());
    }

    buf.extend_from_slice(&(envelope.metadata.len() as u64).to_le_bytes());
    for (k, v) in &envelope.metadata {
        push_lp_str(&mut buf, k);
        push_lp_str(&mut buf, v);
    }

    push_lp_str(&mut buf, &envelope.author_pubkey);
    push_lp_str(&mut buf, &envelope.signed_utc);
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
fn derive_receipt_id_fields(
    op_name: &str,
    schema: &str,
    model_id: &str,
    model_sha256: &str,
    tokenizer_sha256: &str,
    dataset_merkle_root: &str,
    metrics: &BTreeMap<String, f64>,
    metadata: &BTreeMap<String, String>,
    author_pubkey: &str,
    signed_utc: &str,
) -> Result<String> {
    let _ = parse_pubkey(author_pubkey)?;
    let mut buf = Vec::with_capacity(512);
    buf.extend_from_slice(RECEIPT_ID_DOMAIN_TAG);
    push_lp_str(&mut buf, RECEIPT_VERSION);
    push_lp_str(&mut buf, RECEIPT_ALGORITHM);
    push_lp_str(&mut buf, op_name);
    push_lp_str(&mut buf, schema);
    push_lp_str(&mut buf, model_id);
    push_lp_str(&mut buf, model_sha256);
    push_lp_str(&mut buf, tokenizer_sha256);
    push_lp_str(&mut buf, dataset_merkle_root);

    buf.extend_from_slice(&(metrics.len() as u64).to_le_bytes());
    for (k, &v) in metrics {
        push_lp_str(&mut buf, k);
        let bits = normalize_ieee754_f64_bits(v, &format!("receipt metric '{k}'"))?;
        buf.extend_from_slice(&bits.to_le_bytes());
    }

    buf.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (k, v) in metadata {
        push_lp_str(&mut buf, k);
        push_lp_str(&mut buf, v);
    }

    push_lp_str(&mut buf, author_pubkey);
    push_lp_str(&mut buf, signed_utc);
    Ok(hex::encode(Sha256::digest(&buf)))
}

/// Deterministically derives a 64-char lowercase hex `receipt_id` from unsigned payload
/// contents, author public key, and signing timestamp.
pub fn derive_receipt_id(
    payload: &ReceiptPayload,
    author_pubkey: &str,
    signed_utc: &str,
) -> Result<String> {
    derive_receipt_id_fields(
        &payload.op_name,
        &payload.schema,
        &payload.model_id,
        &payload.model_sha256,
        &payload.tokenizer_sha256,
        &payload.dataset_merkle_root,
        &payload.metrics,
        &payload.metadata,
        author_pubkey,
        signed_utc,
    )
}

/// Deterministically derives the canonical 64-char lowercase hex `receipt_id` from a
/// [`ReceiptEnvelope`]'s content fields (excluding `envelope.receipt_id`).
pub fn derive_receipt_id_from_envelope(envelope: &ReceiptEnvelope) -> Result<String> {
    if envelope.version != RECEIPT_VERSION {
        bail!(
            "receipt envelope version '{}' does not match '{}'",
            envelope.version,
            RECEIPT_VERSION
        );
    }
    if envelope.algorithm != RECEIPT_ALGORITHM {
        bail!(
            "receipt envelope algorithm '{}' does not match '{}'",
            envelope.algorithm,
            RECEIPT_ALGORITHM
        );
    }
    derive_receipt_id_fields(
        &envelope.op_name,
        &envelope.schema,
        &envelope.model_id,
        &envelope.model_sha256,
        &envelope.tokenizer_sha256,
        &envelope.dataset_merkle_root,
        &envelope.metrics,
        &envelope.metadata,
        &envelope.author_pubkey,
        &envelope.signed_utc,
    )
}

/// Signs a [`ReceiptPayload`] with `key` at `Utc::now()`.
pub fn sign_receipt(payload: ReceiptPayload, key: &SigningKey) -> Result<EvalReceipt> {
    sign_receipt_at(payload, key, Utc::now())
}

/// Signs a [`ReceiptPayload`] with `key` at an explicit timestamp `now`.
pub fn sign_receipt_at(
    payload: ReceiptPayload,
    key: &SigningKey,
    now: DateTime<Utc>,
) -> Result<EvalReceipt> {
    let signed_utc = now.to_rfc3339();
    let author_pubkey = key.pubkey().to_string();
    let receipt_id = derive_receipt_id(&payload, &author_pubkey, &signed_utc)?;
    let envelope = ReceiptEnvelope {
        version: RECEIPT_VERSION.to_string(),
        algorithm: RECEIPT_ALGORITHM.to_string(),
        receipt_id,
        op_name: payload.op_name,
        schema: payload.schema,
        model_id: payload.model_id,
        model_sha256: payload.model_sha256,
        tokenizer_sha256: payload.tokenizer_sha256,
        dataset_merkle_root: payload.dataset_merkle_root,
        metrics: payload.metrics,
        metadata: payload.metadata,
        author_pubkey,
        signed_utc,
    };
    sign_envelope(envelope, key)
}

/// Signs an already-constructed [`ReceiptEnvelope`] with `key`, validating all envelope
/// invariants and finite IEEE-754 metrics before signing.
pub fn sign_envelope(envelope: ReceiptEnvelope, key: &SigningKey) -> Result<EvalReceipt> {
    if envelope.version != RECEIPT_VERSION {
        bail!(
            "receipt envelope version '{}' does not match '{}'",
            envelope.version,
            RECEIPT_VERSION
        );
    }
    if envelope.algorithm != RECEIPT_ALGORITHM {
        bail!(
            "receipt envelope algorithm '{}' does not match '{}'",
            envelope.algorithm,
            RECEIPT_ALGORITHM
        );
    }
    validate_receipt_id(&envelope.receipt_id)?;
    if envelope.author_pubkey != key.pubkey() {
        bail!("receipt envelope author_pubkey does not match signing key");
    }
    let expected_receipt_id = derive_receipt_id_from_envelope(&envelope)?;
    let claimed_id_bytes = decode_hex_32(&envelope.receipt_id, "receipt_id")?;
    let expected_id_bytes = decode_hex_32(&expected_receipt_id, "derived receipt_id")?;
    if !bool::from(claimed_id_bytes.ct_eq(&expected_id_bytes)) {
        bail!("receipt_id does not match content-derived digest");
    }
    let canonical = canonical_envelope_bytes(&envelope)?;
    let digest = Sha256::digest(&canonical);
    let signature = key.sign_bytes(&canonical);
    Ok(EvalReceipt {
        envelope,
        canonical_digest_sha256: hex::encode(digest),
        signature_hex: hex::encode(signature),
    })
}

/// Full verification report returned by [`verify_receipt`] and [`verify_receipt_with_gates`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReceiptVerification {
    pub valid: bool,
    pub signature_valid: bool,
    pub digest_valid: bool,
    pub trust: TrustResolution,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<PolicyEvaluation>,
    pub reason: String,
}

/// Verifies an [`EvalReceipt`]'s canonical IEEE-754 digest, Ed25519 signature, and trust
/// resolution against `trust_store` and optional pinned `expected_pubkey`.
pub fn verify_receipt(
    receipt: &EvalReceipt,
    trust_store: &TrustStore,
    expected_pubkey: Option<&str>,
) -> ReceiptVerification {
    verify_receipt_inner(receipt, trust_store, expected_pubkey, None)
}

/// Verifies an [`EvalReceipt`] AND evaluates declarative [`PolicyGate`] predicates.
pub fn verify_receipt_with_gates(
    receipt: &EvalReceipt,
    trust_store: &TrustStore,
    expected_pubkey: Option<&str>,
    gates: &[PolicyGate],
) -> ReceiptVerification {
    verify_receipt_inner(receipt, trust_store, expected_pubkey, Some(gates))
}

fn verify_receipt_inner(
    receipt: &EvalReceipt,
    trust_store: &TrustStore,
    expected_pubkey: Option<&str>,
    gates: Option<&[PolicyGate]>,
) -> ReceiptVerification {
    let trust = trust_store.resolve_trust(&receipt.envelope.author_pubkey, expected_pubkey);
    let policy = gates.map(|g| evaluate_policy_gates(&receipt.envelope.metrics, g));

    if receipt.envelope.version != RECEIPT_VERSION {
        return ReceiptVerification {
            valid: false,
            signature_valid: false,
            digest_valid: false,
            trust,
            policy,
            reason: format!(
                "unsupported receipt version '{}' (expected '{}')",
                receipt.envelope.version, RECEIPT_VERSION
            ),
        };
    }

    if receipt.envelope.algorithm != RECEIPT_ALGORITHM {
        return ReceiptVerification {
            valid: false,
            signature_valid: false,
            digest_valid: false,
            trust,
            policy,
            reason: format!(
                "unsupported receipt algorithm '{}' (expected '{}')",
                receipt.envelope.algorithm, RECEIPT_ALGORITHM
            ),
        };
    }

    if let Err(e) = validate_receipt_id(&receipt.envelope.receipt_id) {
        return ReceiptVerification {
            valid: false,
            signature_valid: false,
            digest_valid: false,
            trust,
            policy,
            reason: e.to_string(),
        };
    }

    let author_pk_bytes = match parse_pubkey(&receipt.envelope.author_pubkey) {
        Ok(b) => b,
        Err(e) => {
            return ReceiptVerification {
                valid: false,
                signature_valid: false,
                digest_valid: false,
                trust,
                policy,
                reason: format!("invalid author_pubkey: {e}"),
            };
        }
    };

    let canonical = match canonical_envelope_bytes(&receipt.envelope) {
        Ok(b) => b,
        Err(e) => {
            return ReceiptVerification {
                valid: false,
                signature_valid: false,
                digest_valid: false,
                trust,
                policy,
                reason: format!("canonical envelope encoding failed: {e}"),
            };
        }
    };

    let computed_digest: [u8; 32] = Sha256::digest(&canonical).into();
    let digest_valid = decode_hex_32(&receipt.canonical_digest_sha256, "canonical_digest_sha256")
        .map(|claimed| bool::from(claimed.ct_eq(&computed_digest)))
        .unwrap_or(false);

    let signature_valid = decode_hex_64(&receipt.signature_hex, "signature_hex")
        .map(|sig| verify_ed25519_sig(&author_pk_bytes, &canonical, &sig))
        .unwrap_or(false);

    let receipt_id_valid = derive_receipt_id_from_envelope(&receipt.envelope)
        .and_then(|expected| {
            let expected_bytes = decode_hex_32(&expected, "derived receipt_id")?;
            let claimed_bytes = decode_hex_32(&receipt.envelope.receipt_id, "receipt_id")?;
            Ok(bool::from(claimed_bytes.ct_eq(&expected_bytes)))
        })
        .unwrap_or(false);

    let policy_ok = policy.as_ref().is_none_or(|p| p.passed);
    let valid = digest_valid && signature_valid && receipt_id_valid && trust.trusted && policy_ok;

    let reason = if !digest_valid {
        "canonical digest mismatch".to_string()
    } else if !signature_valid {
        "Ed25519 signature verification failed".to_string()
    } else if !receipt_id_valid {
        "receipt_id does not match content-derived digest".to_string()
    } else if !trust.trusted {
        trust.reason.clone()
    } else if !policy_ok {
        let failed = policy
            .as_ref()
            .map(|p| p.failed_gates)
            .unwrap_or(0);
        format!("policy gates failed ({failed} gate(s) failed)")
    } else {
        "verified".to_string()
    };

    ReceiptVerification {
        valid,
        signature_valid,
        digest_valid,
        trust,
        policy,
        reason,
    }
}

// ============================================================================
// 5. Provenance Store (Zero Path Traversal, Atomic Persistence)
// ============================================================================

/// Filesystem store rooted at `<store_dir>` managing signing keys (`keys/signing.key`),
/// portable trust anchors (`trust.json`), and signed receipts (`receipts/<receipt_id>.json`).
#[derive(Debug, Clone)]
pub struct ProvenanceStore {
    root: PathBuf,
}

impl ProvenanceStore {
    /// Creates a store handle rooted at `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Root directory of this provenance store.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolves `<store_dir>/receipts/<receipt_id>.json` after strictly validating that
    /// `receipt_id` is 64 lowercase hex characters (zero path traversal).
    pub fn receipt_path(&self, receipt_id: &str) -> Result<PathBuf> {
        validate_receipt_id(receipt_id)?;
        Ok(self
            .root
            .join("receipts")
            .join(format!("{receipt_id}.json")))
    }

    /// Saves a signed [`EvalReceipt`] atomically under `<store_dir>/receipts/<receipt_id>.json`.
    pub fn save_receipt(&self, receipt: &EvalReceipt) -> Result<PathBuf> {
        let dest = self.receipt_path(&receipt.envelope.receipt_id)?;
        with_store_lock(&self.root, || {
            let mut bytes =
                serde_json::to_vec_pretty(receipt).context("serializing eval receipt")?;
            bytes.push(b'\n');
            write_file_atomic(&dest, &bytes, 0o644, false)?;
            Ok(dest)
        })
    }

    /// Loads an [`EvalReceipt`] by strictly validated 64-char lowercase hex `receipt_id`.
    pub fn load_receipt(&self, receipt_id: &str) -> Result<EvalReceipt> {
        let path = self.receipt_path(receipt_id)?;
        let raw = read_bounded_utf8_file(&path, MAX_RECEIPT_FILE_BYTES, "eval receipt")?;
        let receipt: EvalReceipt = serde_json::from_str(&raw)
            .with_context(|| format!("parsing eval receipt {}", path.display()))?;
        if receipt.envelope.receipt_id != receipt_id {
            bail!(
                "receipt file id mismatch: filename '{}' != envelope '{}'",
                receipt_id,
                receipt.envelope.receipt_id
            );
        }
        Ok(receipt)
    }

    /// Lists all valid 64-char lowercase hex receipt IDs stored under `<store_dir>/receipts/`.
    pub fn list_receipt_ids(&self) -> Result<Vec<String>> {
        let dir = self.root.join("receipts");
        if !dir.exists() {
            return Ok(Vec::new());
        }
        let mut ids = Vec::new();
        for entry in fs::read_dir(&dir)
            .with_context(|| format!("listing receipts dir {}", dir.display()))?
        {
            let entry = entry?;
            let name = entry.file_name();
            if let Some(stem) = name.to_str().and_then(|s| s.strip_suffix(".json")) {
                if is_valid_hex_64(stem) {
                    ids.push(stem.to_string());
                }
            }
        }
        ids.sort();
        Ok(ids)
    }

    /// Generates and persists a `0600` Ed25519 signing key at `<store_dir>/keys/signing.key`.
    pub fn generate_signing_key(&self, overwrite: bool) -> Result<SigningKey> {
        SigningKey::generate_in_store(&self.root, overwrite)
    }

    /// Loads `<store_dir>/keys/signing.key` with `fstat`-verified `0600` permissions.
    pub fn load_signing_key(&self) -> Result<SigningKey> {
        SigningKey::load_from_store(&self.root)
    }

    /// Loads `<store_dir>/trust.json` (or an empty fail-closed [`TrustStore`] if absent).
    pub fn load_trust_store(&self) -> Result<TrustStore> {
        TrustStore::load(&self.root)
    }

    /// Atomically saves `<store_dir>/trust.json`.
    pub fn save_trust_store(&self, store: &TrustStore) -> Result<PathBuf> {
        store.save(&self.root)
    }
}

// ============================================================================
// 6. Declarative Policy Gates
// ============================================================================

/// Supported metric comparison operators for declarative [`PolicyGate`] predicates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PolicyOp {
    #[serde(rename = "<=")]
    Le,
    #[serde(rename = "<")]
    Lt,
    #[serde(rename = ">=")]
    Ge,
    #[serde(rename = ">")]
    Gt,
    #[serde(rename = "==")]
    Eq,
}

impl PolicyOp {
    /// Parses a comparison operator string (`"<="`, `"<"`, `">="`, `">"`, `"=="`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim() {
            "<=" => Ok(Self::Le),
            "<" => Ok(Self::Lt),
            ">=" => Ok(Self::Ge),
            ">" => Ok(Self::Gt),
            "==" => Ok(Self::Eq),
            other => bail!("unsupported policy gate operator '{other}' (expected <=, <, >=, >, ==)"),
        }
    }

    /// Returns the canonical string form of the operator.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Le => "<=",
            Self::Lt => "<",
            Self::Ge => ">=",
            Self::Gt => ">",
            Self::Eq => "==",
        }
    }

    fn eval(self, actual: f64, threshold: f64) -> bool {
        match self {
            Self::Le => actual <= threshold,
            Self::Lt => actual < threshold,
            Self::Ge => actual >= threshold,
            Self::Gt => actual > threshold,
            Self::Eq => actual == threshold,
        }
    }
}

impl fmt::Display for PolicyOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Declarative numeric metric gate predicate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyGate {
    pub metric: String,
    pub op: PolicyOp,
    pub threshold: f64,
}

impl PolicyGate {
    /// Constructs a new [`PolicyGate`].
    pub fn new(metric: impl Into<String>, op: PolicyOp, threshold: f64) -> Self {
        Self {
            metric: metric.into(),
            op,
            threshold,
        }
    }
}

/// Per-gate evaluation diagnostic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyGateResult {
    pub metric: String,
    pub op: PolicyOp,
    pub threshold: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual: Option<f64>,
    pub passed: bool,
    pub reason: String,
}

/// Aggregate result across all evaluated [`PolicyGate`] predicates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyEvaluation {
    pub passed: bool,
    pub total_gates: usize,
    pub passed_gates: usize,
    pub failed_gates: usize,
    pub results: Vec<PolicyGateResult>,
}

/// Evaluates declarative [`PolicyGate`] predicates fail-closed against `metrics`.
///
/// Missing metrics, non-finite metric values, empty metric names, and non-finite
/// thresholds all cleanly produce `passed: false` per-gate diagnostics.
pub fn evaluate_policy_gates(
    metrics: &BTreeMap<String, f64>,
    gates: &[PolicyGate],
) -> PolicyEvaluation {
    let mut results = Vec::with_capacity(gates.len());
    let mut passed_gates = 0usize;

    for gate in gates {
        if gate.metric.trim().is_empty() {
            results.push(PolicyGateResult {
                metric: gate.metric.clone(),
                op: gate.op,
                threshold: gate.threshold,
                actual: None,
                passed: false,
                reason: "policy gate metric name must be non-empty".to_string(),
            });
            continue;
        }
        if !gate.threshold.is_finite() {
            let actual = metrics.get(&gate.metric).copied().filter(|v| v.is_finite());
            results.push(PolicyGateResult {
                metric: gate.metric.clone(),
                op: gate.op,
                threshold: gate.threshold,
                actual,
                passed: false,
                reason: format!(
                    "policy gate '{}' has non-finite threshold ({})",
                    gate.metric, gate.threshold
                ),
            });
            continue;
        }
        let Some(&actual) = metrics.get(&gate.metric) else {
            results.push(PolicyGateResult {
                metric: gate.metric.clone(),
                op: gate.op,
                threshold: gate.threshold,
                actual: None,
                passed: false,
                reason: format!("metric '{}' missing from receipt", gate.metric),
            });
            continue;
        };
        if !actual.is_finite() {
            results.push(PolicyGateResult {
                metric: gate.metric.clone(),
                op: gate.op,
                threshold: gate.threshold,
                actual: None,
                passed: false,
                reason: format!("metric '{}' has non-finite value ({actual})", gate.metric),
            });
            continue;
        }

        let ok = gate.op.eval(actual, gate.threshold);
        if ok {
            passed_gates += 1;
        }
        let reason = if ok {
            format!("pass: {} ({actual}) {} {}", gate.metric, gate.op, gate.threshold)
        } else {
            format!("fail: {} ({actual}) {} {}", gate.metric, gate.op, gate.threshold)
        };
        results.push(PolicyGateResult {
            metric: gate.metric.clone(),
            op: gate.op,
            threshold: gate.threshold,
            actual: Some(actual),
            passed: ok,
            reason,
        });
    }

    let total_gates = gates.len();
    let failed_gates = total_gates.saturating_sub(passed_gates);
    PolicyEvaluation {
        passed: failed_gates == 0,
        total_gates,
        passed_gates,
        failed_gates,
        results,
    }
}

// ============================================================================
// 7. Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(1);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tachibana-provenance-test-{tag}-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn sample_payload() -> ReceiptPayload {
        let mut metrics = BTreeMap::new();
        metrics.insert("ce".to_string(), 2.1875);
        metrics.insert("ppl".to_string(), 8.9128945);
        metrics.insert("tokens_scored".to_string(), 4096.0);
        let mut metadata = BTreeMap::new();
        metadata.insert("suite".to_string(), "lain64-v2".to_string());
        metadata.insert("quant".to_string(), "n64-qat".to_string());
        ReceiptPayload {
            op_name: "eval".to_string(),
            schema: SCHEMA_EVAL_RECEIPT.to_string(),
            model_id: "lain-s2-ternary-24m".to_string(),
            model_sha256: "a".repeat(64),
            tokenizer_sha256: "b".repeat(64),
            dataset_merkle_root: "c".repeat(64),
            metrics,
            metadata,
        }
    }

    // ---- 1. RFC-6962 Merkle Tree & Strict Proof Tests ----

    #[test]
    fn merkle_empty_and_domain_separation() {
        let empty = MerkleTree::from_raw_leaves::<Vec<&[u8]>, _>(Vec::new());
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.root(), merkle_empty_root());
        assert!(empty.proof_for_index(0).is_err());

        // Leaf vs internal node raw-byte domain separation (0x00 vs 0x01).
        let a = merkle_leaf_hash(b"alpha");
        let b = merkle_leaf_hash(b"beta");
        let mut combined = Vec::with_capacity(64);
        combined.extend_from_slice(&a);
        combined.extend_from_slice(&b);
        let leaf_of_concat = merkle_leaf_hash(&combined);
        let internal = merkle_node_hash(&a, &b);
        assert_ne!(leaf_of_concat, internal, "0x00 leaf and 0x01 node must domain-separate");
    }

    #[test]
    fn merkle_canonical_json_key_order_and_dedup() {
        let item_a1 = json!({ "b": 2, "a": { "y": true, "x": [1, 2, -0.0] } });
        let item_a2 = json!({ "a": { "x": [1, 2, 0.0], "y": true }, "b": 2 });
        let item_b = json!({ "prompt": "present day, present time" });

        assert_eq!(
            canonical_json_bytes(&item_a1).unwrap(),
            canonical_json_bytes(&item_a2).unwrap()
        );

        let t1 = MerkleTree::from_json_items(&[item_a1.clone(), item_b.clone()]).unwrap();
        let t2 = MerkleTree::from_json_items(&[item_b.clone(), item_a2.clone(), item_a1.clone()])
            .unwrap();
        assert_eq!(t1.len(), 2);
        assert_eq!(t2.len(), 2);
        assert_eq!(t1.root_hex(), t2.root_hex());

        let proof = t1.proof_for_json_item(&item_a2).unwrap();
        assert!(verify_json_item_inclusion(&item_a1, &proof, &t1.root_hex()).is_ok());
    }

    #[test]
    fn merkle_rfc6962_proofs_across_sizes() {
        for n in [1usize, 2, 3, 5, 7, 8, 13] {
            let items: Vec<String> = (0..n).map(|i| format!("sample-record-{i:03}")).collect();
            let tree = MerkleTree::from_raw_leaves(items.iter().map(String::as_bytes));
            assert_eq!(tree.len(), n);
            let root_hex = tree.root_hex();

            for idx in 0..n {
                let proof = tree.proof_for_index(idx).expect("proof for index");
                assert_eq!(proof.leaf_index, idx);
                assert_eq!(proof.total_leaves, n);
                assert!(
                    verify_merkle_proof(&proof, &root_hex),
                    "valid proof failed for n={n}, idx={idx}"
                );
            }

            for item in &items {
                let proof = tree.proof_for_raw_leaf(item.as_bytes()).unwrap();
                assert!(verify_raw_leaf_inclusion(item.as_bytes(), &proof, &root_hex).is_ok());
            }
        }
    }

    #[test]
    fn merkle_forged_index_count_and_direction_rejected() {
        let items: Vec<String> = (0..7).map(|i| format!("leaf-{i}")).collect();
        let tree = MerkleTree::from_raw_leaves(items.iter().map(String::as_bytes));
        let root_hex = tree.root_hex();

        let valid_proof = tree.proof_for_index(2).unwrap();
        assert!(verify_merkle_proof(&valid_proof, &root_hex));

        // 1. Forged leaf_index (different valid index in same tree).
        let mut forged_idx = valid_proof.clone();
        forged_idx.leaf_index = 3;
        assert!(!verify_merkle_proof(&forged_idx, &root_hex));

        // 2. Out-of-bounds leaf_index >= total_leaves.
        let mut oob = valid_proof.clone();
        oob.leaf_index = oob.total_leaves;
        assert!(!verify_merkle_proof(&oob, &root_hex));

        // 3. Zero total_leaves.
        let mut zero_total = valid_proof.clone();
        zero_total.total_leaves = 0;
        assert!(!verify_merkle_proof(&zero_total, &root_hex));

        // 4. Forged total_leaves count (e.g., claiming n=5 or n=8 for an n=7 proof).
        let proof_leaf_6 = tree.proof_for_index(6).unwrap();
        let mut forged_count = proof_leaf_6.clone();
        forged_count.total_leaves = 8;
        assert!(!verify_merkle_proof(&forged_count, &root_hex));

        // 5. Flipped sibling side.
        let mut flipped = valid_proof.clone();
        flipped.siblings[0].side = match flipped.siblings[0].side {
            SiblingSide::Left => SiblingSide::Right,
            SiblingSide::Right => SiblingSide::Left,
        };
        assert!(!verify_merkle_proof(&flipped, &root_hex));

        // 6. Truncated sibling list.
        let mut truncated = valid_proof.clone();
        truncated.siblings.pop();
        assert!(!verify_merkle_proof(&truncated, &root_hex));

        // 7. 1-bit tamper in leaf hash.
        let mut tampered_leaf = valid_proof.clone();
        let mut leaf_bytes = hex::decode(&tampered_leaf.leaf_hash).unwrap();
        leaf_bytes[0] ^= 0x01;
        tampered_leaf.leaf_hash = hex::encode(leaf_bytes);
        assert!(!verify_merkle_proof(&tampered_leaf, &root_hex));

        // 8. Wrong expected root.
        let mut wrong_root = hex::decode(&root_hex).unwrap();
        wrong_root[31] ^= 0x80;
        assert!(!verify_merkle_proof(&valid_proof, &hex::encode(wrong_root)));
    }

    // ---- 2. Ed25519 Receipts & 1-Bit Tamper Rejection ----

    #[test]
    fn ed25519_sign_verify_and_one_bit_tamper_rejection() {
        let key = SigningKey::generate().unwrap();
        let mut trust = TrustStore::new();
        trust.add_trusted_root(key.pubkey(), "primary-root").unwrap();

        let receipt = sign_receipt(sample_payload(), &key).unwrap();
        let ok = verify_receipt(&receipt, &trust, None);
        assert!(ok.valid, "expected valid receipt: {:?}", ok);
        assert!(ok.signature_valid);
        assert!(ok.digest_valid);
        assert!(ok.trust.trusted);

        // Tamper 1 bit in signature.
        let mut bad_sig = receipt.clone();
        let mut sig_bytes = hex::decode(&bad_sig.signature_hex).unwrap();
        sig_bytes[17] ^= 0x01;
        bad_sig.signature_hex = hex::encode(sig_bytes);
        let res = verify_receipt(&bad_sig, &trust, None);
        assert!(!res.valid);
        assert!(!res.signature_valid);

        // Tamper metric value by 1 ULP.
        let mut bad_metric = receipt.clone();
        let ce = bad_metric.envelope.metrics["ce"];
        bad_metric
            .envelope
            .metrics
            .insert("ce".to_string(), f64::from_bits(ce.to_bits() ^ 1));
        let res = verify_receipt(&bad_metric, &trust, None);
        assert!(!res.valid);
        assert!(!res.digest_valid);
        assert!(!res.signature_valid);

        // Tamper dataset_merkle_root.
        let mut bad_merkle = receipt.clone();
        bad_merkle.envelope.dataset_merkle_root = "d".repeat(64);
        assert!(!verify_receipt(&bad_merkle, &trust, None).valid);

        // Tamper metadata.
        let mut bad_meta = receipt.clone();
        bad_meta
            .envelope
            .metadata
            .insert("quant".to_string(), "fp32".to_string());
        assert!(!verify_receipt(&bad_meta, &trust, None).valid);

        // Tamper canonical_digest_sha256 even when signature is untouched.
        let mut bad_digest = receipt.clone();
        let mut dbytes = hex::decode(&bad_digest.canonical_digest_sha256).unwrap();
        dbytes[0] ^= 0x01;
        bad_digest.canonical_digest_sha256 = hex::encode(dbytes);
        let res = verify_receipt(&bad_digest, &trust, None);
        assert!(!res.valid);
        assert!(!res.digest_valid);
    }

    // ---- 3. IEEE-754 -0.0 Normalization & NaN/Inf Rejection ----

    #[test]
    fn ieee754_neg_zero_normalized_and_non_finite_rejected() {
        let key = SigningKey::generate().unwrap();
        let mut trust = TrustStore::new();
        trust.add_trusted_root(key.pubkey(), "root").unwrap();

        let mut payload = sample_payload();
        payload.metrics.insert("zero_delta".to_string(), -0.0_f64);
        let mut receipt = sign_receipt(payload, &key).unwrap();
        assert!(verify_receipt(&receipt, &trust, None).valid);

        // Switching -0.0 to +0.0 MUST produce identical canonical IEEE-754 bits and verify!
        receipt
            .envelope
            .metrics
            .insert("zero_delta".to_string(), 0.0_f64);
        assert!(verify_receipt(&receipt, &trust, None).valid);

        // NaN, +Inf, -Inf MUST be rejected during signing and canonicalization.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut p = sample_payload();
            p.metrics.insert("bad".to_string(), bad);
            assert!(sign_receipt(p, &key).is_err(), "expected {bad} to fail signing");

            let mut tampered = receipt.clone();
            tampered.envelope.metrics.insert("bad".to_string(), bad);
            assert!(canonical_envelope_bytes(&tampered.envelope).is_err());
            assert!(!verify_receipt(&tampered, &trust, None).valid);
        }
    }

    // ---- 4. Strictly Directed Rotation & Revocation Bypass Immunity ----

    #[test]
    fn directed_rotation_and_revoked_key_backward_traversal_rejected() {
        let k0 = SigningKey::generate().unwrap();
        let k1 = SigningKey::generate().unwrap();
        let k2 = SigningKey::generate().unwrap();

        let r01 = issue_rotation_cert(&k0, &k1, k0.pubkey(), 1, "routine rotation 1").unwrap();
        let r12 = issue_rotation_cert(&k1, &k2, k0.pubkey(), 2, "routine rotation 2").unwrap();

        // Forward chain K0 -> K1 -> K2 succeeds when K0 is trusted root.
        let mut trust = TrustStore::new();
        trust.add_trusted_root(k0.pubkey(), "root-k0").unwrap();
        trust.add_rotation(r01.clone()).unwrap();
        trust.add_rotation(r12.clone()).unwrap();

        let receipt_k2 = sign_receipt(sample_payload(), &k2).unwrap();
        let res = verify_receipt(&receipt_k2, &trust, None);
        assert!(res.valid, "forward rotation K0->K1->K2 must succeed: {:?}", res);
        assert_eq!(res.trust.rotation_chain.len(), 3);

        // AXON BUG REGRESSION 1 (Backward traversal forbidden!):
        // Even when K1 is trusted as a root and cert K0 -> K1 exists, a receipt signed by K0
        // MUST NEVER be accepted by traversing backward K1 <- K0!
        let mut backward_trust = TrustStore::new();
        backward_trust
            .add_trusted_root(k1.pubkey(), "root-k1")
            .unwrap();
        backward_trust.add_rotation(r01.clone()).unwrap();
        let receipt_k0 = sign_receipt(sample_payload(), &k0).unwrap();
        let res_back = verify_receipt(&receipt_k0, &backward_trust, None);
        assert!(
            !res_back.valid,
            "backward traversal K1 <- K0 must NEVER be trusted"
        );

        // AXON BUG REGRESSION 2 (Revoked intermediate key blocks downstream K2!):
        let mut revoked_mid = trust.clone();
        revoked_mid.revoke_pubkey(k1.pubkey()).unwrap();
        let receipt_k1 = sign_receipt(sample_payload(), &k1).unwrap();
        let res_k1 = verify_receipt(&receipt_k1, &revoked_mid, None);
        assert!(!res_k1.valid && res_k1.trust.revoked);
        let res_k2_blocked = verify_receipt(&receipt_k2, &revoked_mid, None);
        assert!(
            !res_k2_blocked.valid && res_k2_blocked.trust.revoked,
            "revoking intermediate K1 must block downstream K2"
        );

        // AXON BUG REGRESSION 3 (Revoked root blocks both root and rotated descendants!):
        let mut revoked_root = trust.clone();
        revoked_root.revoke_pubkey(k0.pubkey()).unwrap();
        assert!(!verify_receipt(&receipt_k0, &revoked_root, None).valid);
        assert!(!verify_receipt(&receipt_k1, &revoked_root, None).valid);
        assert!(!verify_receipt(&receipt_k2, &revoked_root, None).valid);
    }

    #[test]
    fn rotation_rejects_mismatched_root_identity_and_non_monotonic_seq() {
        let k0 = SigningKey::generate().unwrap();
        let k1 = SigningKey::generate().unwrap();
        let k2 = SigningKey::generate().unwrap();
        let other = SigningKey::generate().unwrap();

        // Wrong root_identity_id (bound to `other` instead of `k0`).
        let bad_root_cert =
            issue_rotation_cert(&k0, &k1, other.pubkey(), 1, "spoofed root id").unwrap();
        let mut trust_bad_id = TrustStore::new();
        trust_bad_id.add_trusted_root(k0.pubkey(), "root-k0").unwrap();
        trust_bad_id.add_rotation(bad_root_cert).unwrap();
        let receipt_k1 = sign_receipt(sample_payload(), &k1).unwrap();
        assert!(!verify_receipt(&receipt_k1, &trust_bad_id, None).valid);

        // Non-monotonic seq: K0 -> K1 (seq=2), K1 -> K2 (seq=2).
        let r1 = issue_rotation_cert(&k0, &k1, k0.pubkey(), 2, "step 1").unwrap();
        let r2 = issue_rotation_cert(&k1, &k2, k0.pubkey(), 2, "replayed seq").unwrap();
        let mut trust_non_mono = TrustStore::new();
        trust_non_mono
            .add_trusted_root(k0.pubkey(), "root-k0")
            .unwrap();
        trust_non_mono.add_rotation(r1).unwrap();
        trust_non_mono.add_rotation(r2).unwrap();
        let receipt_k2 = sign_receipt(sample_payload(), &k2).unwrap();
        assert!(verify_receipt(&receipt_k1, &trust_non_mono, None).valid);
        assert!(!verify_receipt(&receipt_k2, &trust_non_mono, None).valid);
    }

    // ---- 5. Fork-Cert Attack Rejection ----

    #[test]
    fn fork_cert_attack_rejected_on_all_branches_without_invalid_cert_dos() {
        let k0 = SigningKey::generate().unwrap();
        let branch_a = SigningKey::generate().unwrap();
        let branch_a_child = SigningKey::generate().unwrap();
        let branch_b = SigningKey::generate().unwrap();

        let cert_a = issue_rotation_cert(&k0, &branch_a, k0.pubkey(), 1, "legit A").unwrap();
        let cert_a_child =
            issue_rotation_cert(&branch_a, &branch_a_child, k0.pubkey(), 2, "child of A").unwrap();
        let cert_b = issue_rotation_cert(&k0, &branch_b, k0.pubkey(), 1, "fork B").unwrap();

        // First: an INVALID forged cert for K0 -> B MUST NOT DoS valid branch A.
        let mut forged_b = cert_b.clone();
        let mut sig = hex::decode(&forged_b.old_signature_hex).unwrap();
        sig[0] ^= 0x01;
        forged_b.old_signature_hex = hex::encode(sig);
        let mut trust_forged = TrustStore::new();
        trust_forged.add_trusted_root(k0.pubkey(), "root").unwrap();
        trust_forged.rotations.push(cert_a.clone());
        trust_forged.rotations.push(forged_b);
        let receipt_a = sign_receipt(sample_payload(), &branch_a).unwrap();
        assert!(
            verify_receipt(&receipt_a, &trust_forged, None).valid,
            "unverified fake cert must not DoS legitimate rotation"
        );

        // Now add a VALID dual-signed fork cert K0 -> B: BOTH A, A->child, and B MUST fail!
        let mut trust_forked = TrustStore::new();
        trust_forked.add_trusted_root(k0.pubkey(), "root").unwrap();
        trust_forked.add_rotation(cert_a).unwrap();
        trust_forked.add_rotation(cert_a_child).unwrap();
        trust_forked.add_rotation(cert_b).unwrap();

        let receipt_a_child = sign_receipt(sample_payload(), &branch_a_child).unwrap();
        let receipt_b = sign_receipt(sample_payload(), &branch_b).unwrap();

        let res_a = verify_receipt(&receipt_a, &trust_forked, None);
        let res_a_child = verify_receipt(&receipt_a_child, &trust_forked, None);
        let res_b = verify_receipt(&receipt_b, &trust_forked, None);

        assert!(!res_a.valid && res_a.trust.fork_conflict);
        assert!(!res_a_child.valid && res_a_child.trust.fork_conflict);
        assert!(!res_b.valid && res_b.trust.fork_conflict);
    }

    // ---- 6. Exact expected_pubkey Pinning & Empty Trust Store Fail-Closed ----

    #[test]
    fn exact_expected_pubkey_pinning_and_empty_trust_store_fail_closed() {
        let k0 = SigningKey::generate().unwrap();
        let k1 = SigningKey::generate().unwrap();

        let receipt_k1 = sign_receipt(sample_payload(), &k1).unwrap();

        // Empty trust store with expected_pubkey=None MUST fail closed.
        let empty = TrustStore::new();
        let res_empty = verify_receipt(&receipt_k1, &empty, None);
        assert!(!res_empty.valid);
        assert_eq!(res_empty.trust.reason, "no trusted roots configured");

        // Configure valid rotation K0 -> K1.
        let mut trust = TrustStore::new();
        trust.add_trusted_root(k0.pubkey(), "root").unwrap();
        trust
            .add_rotation(issue_rotation_cert(&k0, &k1, k0.pubkey(), 1, "rotate").unwrap())
            .unwrap();

        // Without pinning, K1 is trusted via K0 -> K1.
        assert!(verify_receipt(&receipt_k1, &trust, None).valid);

        // With expected_pubkey pinned to K0, K1 MUST be rejected (never traverses graph!).
        let res_pinned_k0 = verify_receipt(&receipt_k1, &trust, Some(k0.pubkey()));
        assert!(!res_pinned_k0.valid);
        assert!(res_pinned_k0.trust.pinned);

        // With expected_pubkey pinned to K1, K1 is accepted (even with empty trusted_roots).
        let res_pinned_k1 = verify_receipt(&receipt_k1, &empty, Some(k1.pubkey()));
        assert!(res_pinned_k1.valid);
        assert!(res_pinned_k1.trust.pinned);

        // Even when pinned to K1, explicit revocation of K1 still blocks trust.
        let mut revoked = TrustStore::new();
        revoked.revoke_pubkey(k1.pubkey()).unwrap();
        let res_pinned_revoked = verify_receipt(&receipt_k1, &revoked, Some(k1.pubkey()));
        assert!(!res_pinned_revoked.valid);
        assert!(res_pinned_revoked.trust.revoked);
    }

    // ---- 7. Path Traversal Rejection, Key Store 0600 + fstat, & Portable JSON ----

    #[test]
    fn receipt_store_rejects_path_traversal_and_roundtrips_cleanly() {
        let tmp = TempDir::new("store");
        let store = ProvenanceStore::new(tmp.path());

        let bad_ids = [
            "../evil",
            "../../etc/passwd",
            "sub/dir",
            "a\\b",
            "",
            "deadbeef",
            &"A".repeat(64), // uppercase rejected
            &format!("{}\0", "a".repeat(63)),
            &format!("{}g", "a".repeat(63)),
        ];
        for bad in bad_ids {
            assert!(
                store.receipt_path(bad).is_err(),
                "path traversal / invalid receipt_id '{bad}' must be rejected"
            );
            assert!(store.load_receipt(bad).is_err());
        }

        let key = store.generate_signing_key(false).unwrap();
        // Refuses overwrite unless overwrite == true.
        assert!(store.generate_signing_key(false).is_err());
        let loaded = store.load_signing_key().unwrap();
        assert_eq!(loaded.pubkey(), key.pubkey());

        // Overwrite succeeds when explicitly requested.
        let key2 = store.generate_signing_key(true).unwrap();
        assert_ne!(key2.pubkey(), key.pubkey());

        let mut trust = TrustStore::new();
        trust.add_trusted_root(key2.pubkey(), "local-test").unwrap();
        let trust_path = store.save_trust_store(&trust).unwrap();
        let trust_raw = fs::read_to_string(&trust_path).unwrap();
        // Portable trust.json must not contain the store directory path.
        assert!(!trust_raw.contains(&tmp.path().to_string_lossy().to_string()));

        let receipt = sign_receipt(sample_payload(), &key2).unwrap();
        store.save_receipt(&receipt).unwrap();
        let loaded_receipt = store.load_receipt(&receipt.envelope.receipt_id).unwrap();
        assert_eq!(loaded_receipt, receipt);
        assert_eq!(
            store.list_receipt_ids().unwrap(),
            vec![receipt.envelope.receipt_id.clone()]
        );
        let reloaded_trust = store.load_trust_store().unwrap();
        assert!(verify_receipt(&loaded_receipt, &reloaded_trust, None).valid);
    }

    #[cfg(unix)]
    #[test]
    fn signing_key_fstat_rejects_insecure_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = TempDir::new("perms");
        let store = ProvenanceStore::new(tmp.path());
        let _key = store.generate_signing_key(false).unwrap();
        let key_path = tmp.path().join("keys").join("signing.key");

        let mode = fs::metadata(&key_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "signing key must be created with 0600 mode");

        // Widen permissions to 0644 -> load_signing_key MUST refuse via fstat.
        fs::set_permissions(&key_path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(
            store.load_signing_key().is_err(),
            "loading 0644 signing key must fail closed"
        );
    }

    // ---- 8. Declarative Policy Gates ----

    #[test]
    fn declarative_policy_gates_pass_fail_and_edge_cases() {
        let key = SigningKey::generate().unwrap();
        let mut trust = TrustStore::new();
        trust.add_trusted_root(key.pubkey(), "root").unwrap();
        let receipt = sign_receipt(sample_payload(), &key).unwrap();

        let passing_gates = vec![
            PolicyGate::new("ce", PolicyOp::Le, 2.20),
            PolicyGate::new("ce", PolicyOp::Lt, 2.20),
            PolicyGate::new("ppl", PolicyOp::Ge, 8.0),
            PolicyGate::new("ppl", PolicyOp::Gt, 8.5),
            PolicyGate::new("tokens_scored", PolicyOp::Eq, 4096.0),
        ];
        let v_pass = verify_receipt_with_gates(&receipt, &trust, None, &passing_gates);
        assert!(v_pass.valid);
        let p = v_pass.policy.unwrap();
        assert!(p.passed);
        assert_eq!(p.passed_gates, 5);
        assert_eq!(p.failed_gates, 0);

        let failing_gates = vec![
            PolicyGate::new("ce", PolicyOp::Le, 2.0),          // fail: 2.1875 > 2.0
            PolicyGate::new("missing_metric", PolicyOp::Ge, 0.0), // fail: missing
            PolicyGate::new("ppl", PolicyOp::Le, f64::NAN),    // fail: non-finite threshold
            PolicyGate::new("tokens_scored", PolicyOp::Eq, 4096.0), // pass
        ];
        let v_fail = verify_receipt_with_gates(&receipt, &trust, None, &failing_gates);
        assert!(!v_fail.valid);
        assert!(v_fail.signature_valid);
        assert!(v_fail.trust.trusted);
        let p = v_fail.policy.unwrap();
        assert!(!p.passed);
        assert_eq!(p.total_gates, 4);
        assert_eq!(p.passed_gates, 1);
        assert_eq!(p.failed_gates, 3);
        assert!(!p.results[0].passed);
        assert!(!p.results[1].passed && p.results[1].actual.is_none());
        assert!(!p.results[2].passed);
        assert!(p.results[3].passed);

        // Operator parsing check.
        assert_eq!(PolicyOp::parse("<=").unwrap(), PolicyOp::Le);
        assert_eq!(PolicyOp::parse("<").unwrap(), PolicyOp::Lt);
        assert_eq!(PolicyOp::parse(">=").unwrap(), PolicyOp::Ge);
        assert_eq!(PolicyOp::parse(">").unwrap(), PolicyOp::Gt);
        assert_eq!(PolicyOp::parse("==").unwrap(), PolicyOp::Eq);
        assert!(PolicyOp::parse("!=").is_err());
    }

    // ---- 9. Hardening Regressions (P2-3, P2-5, P2-6, P3-12') ----

    #[test]
    fn receipt_id_must_match_content_derived_digest_on_sign_and_verify() {
        let key = SigningKey::generate().unwrap();
        let mut trust = TrustStore::new();
        trust.add_trusted_root(key.pubkey(), "root").unwrap();

        let valid_receipt = sign_receipt(sample_payload(), &key).unwrap();
        let mut forged_env = valid_receipt.envelope.clone();
        forged_env.receipt_id = "0".repeat(64);

        // sign_envelope MUST reject a non-content-derived receipt_id.
        let sign_err = sign_envelope(forged_env.clone(), &key).unwrap_err();
        assert!(
            sign_err
                .to_string()
                .contains("receipt_id does not match content-derived digest"),
            "unexpected sign_envelope error: {sign_err}"
        );

        // Even if a signer bypasses sign_envelope and signs the forged envelope directly with
        // a valid canonical digest and valid Ed25519 signature, verify_receipt MUST reject it.
        let canonical = canonical_envelope_bytes(&forged_env).unwrap();
        let digest = hex::encode(Sha256::digest(&canonical));
        let signature_hex = hex::encode(key.sign_bytes(&canonical));
        let manually_signed = EvalReceipt {
            envelope: forged_env,
            canonical_digest_sha256: digest,
            signature_hex,
        };
        let res = verify_receipt(&manually_signed, &trust, None);
        assert!(!res.valid, "forged receipt_id must fail verify_receipt");
        assert!(res.digest_valid);
        assert!(res.signature_valid);
        assert_eq!(res.reason, "receipt_id does not match content-derived digest");
    }

    #[test]
    fn equivocating_root_rejected_on_direct_trust_and_reissued_same_target_allowed() {
        let root = SigningKey::generate().unwrap();
        let branch_a = SigningKey::generate().unwrap();
        let branch_b = SigningKey::generate().unwrap();

        let cert_a1 = issue_rotation_cert(&root, &branch_a, root.pubkey(), 1, "rotate A").unwrap();
        let cert_a2 =
            issue_rotation_cert(&root, &branch_a, root.pubkey(), 2, "re-issue A").unwrap();
        let cert_b = issue_rotation_cert(&root, &branch_b, root.pubkey(), 1, "fork B").unwrap();

        // P3-12': Re-issuing a cert with the SAME new_pubkey (root -> A) MUST NOT trigger a fork.
        let mut reissued_trust = TrustStore::new();
        reissued_trust
            .add_trusted_root(root.pubkey(), "root")
            .unwrap();
        reissued_trust.add_rotation(cert_a1.clone()).unwrap();
        reissued_trust.add_rotation(cert_a2).unwrap();

        let receipt_root = sign_receipt(sample_payload(), &root).unwrap();
        let receipt_a = sign_receipt(sample_payload(), &branch_a).unwrap();
        assert!(verify_receipt(&receipt_root, &reissued_trust, None).valid);
        assert!(verify_receipt(&receipt_a, &reissued_trust, None).valid);

        // P2-6: Equivocating root (root -> A and root -> B, A != B) MUST reject direct root trust!
        let mut forked_trust = TrustStore::new();
        forked_trust.add_trusted_root(root.pubkey(), "root").unwrap();
        forked_trust.add_rotation(cert_a1).unwrap();
        forked_trust.add_rotation(cert_b).unwrap();

        let res_root = verify_receipt(&receipt_root, &forked_trust, None);
        assert!(
            !res_root.valid && res_root.trust.fork_conflict,
            "equivocating trusted root must be rejected on direct trust: {:?}",
            res_root
        );
        let res_a = verify_receipt(&receipt_a, &forked_trust, None);
        assert!(!res_a.valid && res_a.trust.fork_conflict);
    }

    #[test]
    fn merkle_proof_for_size_rejects_forged_single_leaf_proof_against_multi_leaf_tree() {
        let items: Vec<String> = (0..5).map(|i| format!("dataset-item-{i}")).collect();
        let tree = MerkleTree::from_raw_leaves(items.iter().map(String::as_bytes));
        assert_eq!(tree.len(), 5);
        let root_hex = tree.root_hex();

        // Genuine proof against expected_total_leaves == 5 passes.
        let genuine = tree.proof_for_index(2).unwrap();
        let ok = verify_merkle_proof_for_size(&genuine, &root_hex, 5);
        assert!(ok.valid, "valid proof should pass: {:?}", ok);
        assert_eq!(ok.reason, "verified");

        // Forged 1-leaf proof claiming leaf_hash == root with 0 siblings MUST fail when
        // verified against expected_total_leaves == 5!
        let forged_single = MerkleProof {
            leaf_index: 0,
            total_leaves: 1,
            leaf_hash: root_hex.clone(),
            root: root_hex.clone(),
            siblings: Vec::new(),
        };
        let rejected = verify_merkle_proof_for_size(&forged_single, &root_hex, 5);
        assert!(!rejected.valid, "forged total_leaves=1 proof must be rejected");
        assert_eq!(rejected.total_leaves, 1);
        assert_eq!(rejected.expected_total_leaves, 5);
    }
}
