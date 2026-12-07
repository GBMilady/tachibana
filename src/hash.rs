//! SHA-256, in one place: of bytes in memory and of a file, as lowercase hex, with or
//! without the length. Every hash the tool records (weights, tokenizer, adapter, corpus
//! inputs, prompt sets, run and flag IDs) comes from here, on the `sha2` crate.
//!
//! The file forms return `std::io::Error` as it is: each caller says in its own words what
//! it was reading (`.with_context(..)`), or drops the error where a missing hash is fine.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

/// A SHA-256 as lowercase hex, and how many bytes went into it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct FileHash {
    pub sha256: String,
    pub bytes: u64,
}

/// Lowercase hex of `bytes` (a digest, usually).
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 of `data`, lowercase hex.
pub fn sha256_hex(data: &[u8]) -> String {
    hex(&Sha256::digest(data))
}

/// SHA-256 and size of bytes already in memory (a file read once).
pub fn hash_bytes(data: &[u8]) -> FileHash {
    FileHash { sha256: sha256_hex(data), bytes: data.len() as u64 }
}

/// SHA-256 and size of everything `r` yields, read through a 1 MiB buffer.
pub fn hash_reader(r: &mut impl Read) -> std::io::Result<FileHash> {
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut bytes = 0u64;
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        bytes += n as u64;
    }
    Ok(FileHash { sha256: hex(&h.finalize()), bytes })
}

/// SHA-256 and size of a file, streamed: the file is never held in memory.
pub fn hash_file(path: &Path) -> std::io::Result<FileHash> {
    hash_reader(&mut std::fs::File::open(path)?)
}

/// SHA-256 of a file, lowercase hex, streamed.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    Ok(hash_file(path)?.sha256)
}

/// SHA-256 of a file, remembered for the life of the process (keyed by path, size and
/// modification time), so a caller that asks often does not re-hash the weights every
/// time. `None` when the file cannot be read.
pub fn sha256_file_cached(path: &Path) -> Option<String> {
    use std::sync::{Mutex, OnceLock};
    type Key = (PathBuf, u64, Option<std::time::SystemTime>);
    static CACHE: OnceLock<Mutex<BTreeMap<Key, String>>> = OnceLock::new();
    let meta = std::fs::metadata(path).ok()?;
    let key: Key = (path.to_path_buf(), meta.len(), meta.modified().ok());
    let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Some(h) = cache.lock().ok()?.get(&key) {
        return Some(h.clone());
    }
    let h = sha256_file(path).ok()?;
    cache.lock().ok()?.insert(key, h.clone());
    Some(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_vectors() {
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        assert_eq!(sha256_hex(&vec![b'a'; 1000]), "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
    }
}
