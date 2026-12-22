#!/usr/bin/env python3
"""Independent zero-dependency stdlib verifier for Tachibana evidence bundles.

Cross-checks `BUNDLE_MANIFEST.json`, every file's byte length and SHA-256 digest,
absence of symlinks or unmanifested extra files, and the RFC-6962 Merkle root
completely independently of the Rust `tachibana` binary.

Usage:
    python3 tools/verify_bundle.py <bundle_dir>
"""

import hashlib
import json
import os
import sys

MERKLE_EMPTY_TAG = b"tachibana:merkle-empty:v1\x00"


def canonical_json_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def rfc6962_merkle_root(leaf_hashes: list[bytes]) -> bytes:
    if not leaf_hashes:
        return hashlib.sha256(MERKLE_EMPTY_TAG).digest()
    n = len(leaf_hashes)
    if n == 1:
        return leaf_hashes[0]
    k = 1
    while (k << 1) < n:
        k <<= 1
    left = rfc6962_merkle_root(leaf_hashes[:k])
    right = rfc6962_merkle_root(leaf_hashes[k:])
    return hashlib.sha256(b"\x01" + left + right).digest()


def verify_bundle(bundle_dir: str) -> list[str]:
    errors: list[str] = []
    manifest_path = os.path.join(bundle_dir, "BUNDLE_MANIFEST.json")
    if not os.path.isfile(manifest_path) or os.path.islink(manifest_path):
        return [f"missing or symlinked manifest: {manifest_path}"]

    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    if manifest.get("schema") != "tachibana/evidence-bundle/v1":
        errors.append(f"unexpected schema: {manifest.get('schema')!r}")

    actual_files: dict[str, str] = {}
    for root, dirs, files in os.walk(bundle_dir, followlinks=False):
        for d in dirs:
            dp = os.path.join(root, d)
            if os.path.islink(dp):
                errors.append(f"symlink directory forbidden: {dp}")
        for fn in files:
            fp = os.path.join(root, fn)
            if os.path.islink(fp):
                errors.append(f"symlink file forbidden: {fp}")
                continue
            rel = os.path.relpath(fp, bundle_dir).replace(os.sep, "/")
            if rel != "BUNDLE_MANIFEST.json":
                actual_files[rel] = fp

    manifested = set()
    leaf_set = set()
    for entry in manifest.get("files", []):
        rel = entry["path"]
        if rel.startswith("/") or ".." in rel.split("/") or "\\" in rel:
            errors.append(f"unsafe manifest path: {rel!r}")
            continue
        manifested.add(rel)
        if rel not in actual_files:
            errors.append(f"missing file: {rel!r}")
        else:
            with open(actual_files[rel], "rb") as fh:
                data = fh.read()
            if len(data) != entry["bytes"]:
                errors.append(f"size mismatch for {rel!r}: {len(data)} != {entry['bytes']}")
            got_sha = hashlib.sha256(data).hexdigest()
            if got_sha != entry["sha256"]:
                errors.append(f"sha256 mismatch for {rel!r}: {got_sha} != {entry['sha256']}")
        leaf_payload = canonical_json_bytes(
            {
                "bytes": entry["bytes"],
                "kind": entry["kind"],
                "path": entry["path"],
                "sha256": entry["sha256"],
            }
        )
        leaf_set.add(hashlib.sha256(b"\x00" + leaf_payload).digest())

    for extra in sorted(actual_files):
        if extra not in manifested:
            errors.append(f"unmanifested extra file: {extra!r}")

    recomputed = rfc6962_merkle_root(sorted(leaf_set)).hex()
    if recomputed != manifest.get("merkle_root"):
        errors.append(f"merkle_root mismatch: {recomputed} != {manifest.get('merkle_root')}")

    return errors


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: verify_bundle.py <bundle_dir>", file=sys.stderr)
        return 2
    errs = verify_bundle(sys.argv[1])
    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print("OK: bundle integrity and RFC-6962 Merkle root verified (authenticity requires Ed25519 pubkey check in tachibana)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
