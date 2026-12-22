//! Portable multi-file cryptographic evidence bundles (`evidence_bundle`,
//! `tachibana/evidence-bundle/v1`) backed by RFC-6962 Merkle roots and optional Ed25519
//! signatures, cross-checkable offline by the independent stdlib script `tools/verify_bundle.py`.

use crate::eval::provenance::{MerkleTree, SigningKey};
use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use ring::signature::{UnparsedPublicKey, ED25519};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

pub const SCHEMA_EVIDENCE_BUNDLE: &str = "tachibana/evidence-bundle/v1";
pub const BUNDLE_MANIFEST_FILE: &str = "BUNDLE_MANIFEST.json";
pub const BUNDLE_SIGN_DOMAIN_TAG: &[u8] = b"tachibana:evidence-bundle:v1\0";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleFileEntry {
    /// Relative forward-slash path inside `out_dir` (e.g. `files/receipt.json`).
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub kind: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BundleManifest {
    pub schema: String,
    pub created_utc: String,
    pub label: String,
    pub merkle_root: String,
    pub files: Vec<BundleFileEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pubkey_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature_hex: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BundleVerifyResult {
    pub schema: String,
    pub merkle_root: String,
    pub files: usize,
    pub integrity: String,
    pub authenticity: String,
    pub valid: bool,
    pub errors: Vec<String>,
}

fn sha256_bytes(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

fn validate_safe_rel_path(rel: &str) -> Result<PathBuf> {
    if rel.is_empty() || rel.starts_with('/') || rel.contains('\\') {
        bail!("unsafe relative bundle path {rel:?}");
    }
    let p = Path::new(rel);
    for comp in p.components() {
        match comp {
            Component::Normal(_) => {}
            _ => bail!("path traversal or non-normal component in bundle path {rel:?}"),
        }
    }
    Ok(p.to_path_buf())
}

fn build_entries_merkle_root(entries: &[BundleFileEntry]) -> Result<String> {
    let leaves: Vec<serde_json::Value> = entries
        .iter()
        .map(|e| {
            serde_json::json!({
                "bytes": e.bytes,
                "kind": e.kind,
                "path": e.path,
                "sha256": e.sha256,
            })
        })
        .collect();
    let tree = MerkleTree::from_json_items(&leaves)?;
    Ok(tree.root_hex())
}

fn signing_payload(manifest_schema: &str, created_utc: &str, label: &str, merkle_root: &str) -> Vec<u8> {
    let mut msg = Vec::new();
    msg.extend_from_slice(BUNDLE_SIGN_DOMAIN_TAG);
    for field in [manifest_schema, created_utc, label, merkle_root] {
        msg.extend_from_slice(&(field.len() as u64).to_le_bytes());
        msg.extend_from_slice(field.as_bytes());
    }
    msg
}

/// Exports a self-contained evidence bundle directory with `BUNDLE_MANIFEST.json`, rejecting
/// symlinks and path traversal, computing an RFC-6962 Merkle root, and optionally signing
/// with an Ed25519 [`SigningKey`].
pub fn export_bundle(
    out_dir: &Path,
    label: &str,
    files: &[(String, PathBuf)],
    receipts: &[(String, PathBuf)],
    signing_key: Option<&SigningKey>,
) -> Result<BundleManifest> {
    if files.is_empty() && receipts.is_empty() {
        bail!("evidence_bundle (export): provide at least one file or receipt");
    }
    if out_dir.exists() {
        let mut iter = fs::read_dir(out_dir)?;
        if iter.next().is_some() {
            bail!(
                "evidence_bundle (export): output directory {} must be empty or new",
                out_dir.display()
            );
        }
    }
    fs::create_dir_all(out_dir)?;

    let mut entries: Vec<BundleFileEntry> = Vec::new();
    let mut seen_rel: BTreeSet<String> = BTreeSet::new();

    let mut add_one = |kind: &str, rel_name: &str, src: &Path| -> Result<()> {
        let meta = fs::symlink_metadata(src)
            .with_context(|| format!("stating source {}", src.display()))?;
        if meta.file_type().is_symlink() {
            bail!("evidence_bundle refuses symlink source {}", src.display());
        }
        if !meta.is_file() {
            bail!("evidence_bundle source is not a regular file: {}", src.display());
        }
        let rel = format!("{kind}/{rel_name}");
        let rel_path = validate_safe_rel_path(&rel)?;
        if !seen_rel.insert(rel.clone()) {
            bail!("duplicate bundle entry {rel:?}");
        }
        let data = fs::read(src).with_context(|| format!("reading {}", src.display()))?;
        let dst = out_dir.join(&rel_path);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&dst, &data)?;
        entries.push(BundleFileEntry {
            path: rel,
            bytes: data.len() as u64,
            sha256: sha256_bytes(&data),
            kind: kind.to_string(),
        });
        Ok(())
    };

    for (name, p) in files {
        add_one("files", name, p)?;
    }
    for (name, p) in receipts {
        add_one("receipts", name, p)?;
    }
    entries.sort_by(|a, b| a.path.cmp(&b.path));

    let merkle_root = build_entries_merkle_root(&entries)?;
    let created_utc = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let (pubkey_hex, signature_hex) = if let Some(key) = signing_key {
        let msg = signing_payload(SCHEMA_EVIDENCE_BUNDLE, &created_utc, label, &merkle_root);
        let sig = key.sign_bytes(&msg);
        (Some(hex::encode(key.pubkey_bytes())), Some(hex::encode(sig)))
    } else {
        (None, None)
    };

    let manifest = BundleManifest {
        schema: SCHEMA_EVIDENCE_BUNDLE.to_string(),
        created_utc,
        label: label.to_string(),
        merkle_root,
        files: entries,
        pubkey_hex,
        signature_hex,
    };
    let json = serde_json::to_string_pretty(&manifest)?;
    fs::write(out_dir.join(BUNDLE_MANIFEST_FILE), format!("{json}\n"))?;
    Ok(manifest)
}

fn collect_actual_files(root: &Path, cur: &Path, out: &mut BTreeMap<String, PathBuf>, errors: &mut Vec<String>) -> Result<()> {
    for entry in fs::read_dir(cur)? {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            errors.push(format!("symlink forbidden in bundle: {}", path.display()));
            continue;
        }
        if meta.is_dir() {
            collect_actual_files(root, &path, out, errors)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| anyhow!("{e}"))?
                .to_string_lossy()
                .replace('\\', "/");
            if rel != BUNDLE_MANIFEST_FILE {
                out.insert(rel, path);
            }
        }
    }
    Ok(())
}

/// Verifies every file byte-length, SHA-256, absence of extra/symlinked files, RFC-6962
/// Merkle root, and optional Ed25519 signature against `expected_pubkey`.
pub fn verify_bundle(dir: &Path, expected_pubkey: Option<&str>) -> Result<BundleVerifyResult> {
    if !dir.is_dir() {
        bail!("evidence_bundle (verify): {} is not a directory", dir.display());
    }
    let mpath = dir.join(BUNDLE_MANIFEST_FILE);
    let mmeta = fs::symlink_metadata(&mpath)
        .with_context(|| format!("missing {}", mpath.display()))?;
    if mmeta.file_type().is_symlink() {
        bail!("bundle manifest must not be a symlink");
    }
    let raw = fs::read_to_string(&mpath)?;
    let manifest: BundleManifest = serde_json::from_str(&raw)?;
    let mut errors: Vec<String> = Vec::new();
    if manifest.schema != SCHEMA_EVIDENCE_BUNDLE {
        errors.push(format!("unexpected bundle schema {:?}", manifest.schema));
    }

    let mut actual_files = BTreeMap::new();
    collect_actual_files(dir, dir, &mut actual_files, &mut errors)?;

    let mut manifested = BTreeSet::new();
    for entry in &manifest.files {
        if let Err(e) = validate_safe_rel_path(&entry.path) {
            errors.push(format!("invalid path {:?}: {e}", entry.path));
            continue;
        }
        if !manifested.insert(entry.path.clone()) {
            errors.push(format!("duplicate manifest entry {:?}", entry.path));
        }
        match actual_files.get(&entry.path) {
            None => errors.push(format!("missing manifested file {:?}", entry.path)),
            Some(p) => {
                let data = fs::read(p)?;
                if data.len() as u64 != entry.bytes {
                    errors.push(format!(
                        "size mismatch for {:?}: manifest {} != actual {}",
                        entry.path,
                        entry.bytes,
                        data.len()
                    ));
                }
                let got_sha = sha256_bytes(&data);
                if got_sha != entry.sha256 {
                    errors.push(format!(
                        "sha256 mismatch for {:?}: manifest {} != actual {}",
                        entry.path, entry.sha256, got_sha
                    ));
                }
            }
        }
    }

    for extra in actual_files.keys() {
        if !manifested.contains(extra) {
            errors.push(format!("unmanifested extra file in bundle: {extra:?}"));
        }
    }

    let recomputed_root = build_entries_merkle_root(&manifest.files)?;
    if recomputed_root != manifest.merkle_root {
        errors.push(format!(
            "merkle root mismatch: manifest {} != recomputed {}",
            manifest.merkle_root, recomputed_root
        ));
    }

    let integrity_ok = errors.is_empty();
    let authenticity = match expected_pubkey.map(str::trim).filter(|s| !s.is_empty()) {
        None => "unverified".to_string(),
        Some(exp_pk) => {
            let exp_pk_lc = exp_pk.to_ascii_lowercase();
            match (&manifest.pubkey_hex, &manifest.signature_hex) {
                (Some(pk), Some(sig_hex)) => {
                    if pk.to_ascii_lowercase() != exp_pk_lc {
                        errors.push("bundle pubkey does not match expected_pubkey".to_string());
                        "failed".to_string()
                    } else {
                        let pk_bytes = hex::decode(pk).context("decoding pubkey_hex")?;
                        let sig_bytes = hex::decode(sig_hex).context("decoding signature_hex")?;
                        let msg = signing_payload(
                            &manifest.schema,
                            &manifest.created_utc,
                            &manifest.label,
                            &manifest.merkle_root,
                        );
                        let verifier = UnparsedPublicKey::new(&ED25519, &pk_bytes);
                        if verifier.verify(&msg, &sig_bytes).is_ok() {
                            "verified".to_string()
                        } else {
                            errors.push("Ed25519 bundle signature verification failed".to_string());
                            "failed".to_string()
                        }
                    }
                }
                _ => {
                    errors.push("expected_pubkey provided but bundle is unsigned".to_string());
                    "failed".to_string()
                }
            }
        }
    };

    let valid = errors.is_empty();
    Ok(BundleVerifyResult {
        schema: SCHEMA_EVIDENCE_BUNDLE.to_string(),
        merkle_root: manifest.merkle_root,
        files: manifest.files.len(),
        integrity: if integrity_ok { "valid".into() } else { "tampered".into() },
        authenticity,
        valid,
        errors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_export_verify_catches_one_byte_tamper_and_extra_file() {
        let base = std::env::temp_dir().join(format!("tachibana_bundle_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let src_a = base.join("metrics.json");
        fs::write(&src_a, b"{\"ce\":1.23}\n").unwrap();
        let out = base.join("bundle");

        let key = SigningKey::generate().unwrap();
        let pk = hex::encode(key.pubkey_bytes());
        let m = export_bundle(
            &out,
            "test-bundle",
            &[("metrics.json".into(), src_a)],
            &[],
            Some(&key),
        )
        .unwrap();
        assert_eq!(m.files.len(), 1);

        // Verified with trusted pubkey -> valid & verified.
        let v_ok = verify_bundle(&out, Some(&pk)).unwrap();
        assert!(v_ok.valid && v_ok.integrity == "valid" && v_ok.authenticity == "verified");

        // Without expected_pubkey -> integrity valid, authenticity explicitly unverified.
        let v_unv = verify_bundle(&out, None).unwrap();
        assert!(v_unv.valid && v_unv.authenticity == "unverified");

        // Adding an unmanifested extra file must fail verification.
        let rogue = out.join("extra.txt");
        fs::write(&rogue, b"sneaky").unwrap();
        let v_extra = verify_bundle(&out, Some(&pk)).unwrap();
        assert!(!v_extra.valid);
        fs::remove_file(&rogue).unwrap();

        // Flipping 1 byte inside a manifested file must fail verification.
        let target = out.join("files/metrics.json");
        let mut bytes = fs::read(&target).unwrap();
        bytes[0] ^= 0x01;
        fs::write(&target, &bytes).unwrap();
        let v_tamper = verify_bundle(&out, Some(&pk)).unwrap();
        assert!(!v_tamper.valid && v_tamper.integrity == "tampered");

        let _ = fs::remove_dir_all(&base);
    }
}
