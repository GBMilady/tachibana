//! Embeds the built page in the binary, when there is one.
//!
//! `make web` writes the page to `web/dist` (`index.html` and `assets/<file>`). If
//! `web/dist/index.html` is there, `index.html` is embedded uncompressed (since the server
//! injects per-session meta tags and theme attributes) and every file in `web/dist/assets/`
//! is gzip-compressed at build time (`Compression::best()`) into `$OUT_DIR/web_assets_gz/`
//! and embedded in `FILES_GZ`; if not, both tables are empty and the server answers with a
//! notice page that says how to build the page. So `cargo build` and `cargo test` never need
//! Node, and the server and its tests are whole without a page.

use flate2::write::GzEncoder;
use flate2::Compression;
use std::io::Write;
use std::path::{Path, PathBuf};

/// One path segment of letters, digits, `.`, `_`, `-`, not starting with a dot: the names
/// the server serves (`web::assets::is_name`).
fn is_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 128 && !name.starts_with('.') && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn files_of(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut out: Vec<(String, PathBuf)> = std::fs::read_dir(dir)
        .map(|entries| entries.flatten().filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false)).filter_map(|e| Some((e.file_name().to_str()?.to_string(), e.path()))).collect())
        .unwrap_or_default();
    out.sort();
    out
}

fn gzip_best(raw: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
    encoder.write_all(raw).expect("compress web asset with gzip");
    encoder.finish().expect("finish gzip stream for web asset")
}

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    let out = out_dir.join("web_assets.rs");
    let gz_dir = out_dir.join("web_assets_gz");
    let dist = manifest.join("web").join("dist");
    let built = dist.join("index.html").is_file();
    println!("cargo:rerun-if-changed=build.rs");
    // (a directory is watched with everything in it; while there is no page the directory
    // that will hold it is watched, so the first `make web` is noticed)
    if built {
        println!("cargo:rerun-if-changed=web/dist");
        println!("cargo:rerun-if-changed=web/dist/index.html");
        println!("cargo:rerun-if-changed=web/dist/assets");
    } else if manifest.join("web").is_dir() {
        println!("cargo:rerun-if-changed=web");
    }
    let mut table = String::new();
    let mut table_gz = String::new();
    if built {
        table.push_str(&format!("    (\"index.html\", include_bytes!({:?})),\n", dist.join("index.html").display().to_string()));
        let assets = files_of(&dist.join("assets"));
        if !assets.is_empty() {
            std::fs::create_dir_all(&gz_dir).expect("create web_assets_gz output directory");
        }
        for (name, path) in assets {
            if !is_name(&name) {
                println!("cargo:warning=web/dist/assets/{name}: not a name the server serves; left out of the binary");
                continue;
            }
            println!("cargo:rerun-if-changed=web/dist/assets/{name}");
            let raw = std::fs::read(&path).expect("read web asset");
            let compressed = gzip_best(&raw);
            if compressed.len() < raw.len() {
                let gz_path = gz_dir.join(format!("{name}.gz"));
                if std::fs::read(&gz_path).map(|old| old != compressed).unwrap_or(true) {
                    std::fs::write(&gz_path, &compressed).expect("write gzipped web asset");
                }
                table_gz.push_str(&format!("    ({:?}, include_bytes!({:?})),\n", format!("assets/{name}"), gz_path.display().to_string()));
            } else {
                table.push_str(&format!("    ({:?}, include_bytes!({:?})),\n", format!("assets/{name}"), path.display().to_string()));
            }
        }
    }
    let code = format!(
        "/// Whether a built page is embedded.\npub const BUILT: bool = {built};\n/// Uncompressed files of the built page (`index.html`): name, bytes.\npub static FILES: &[(&str, &[u8])] = &[\n{table}];\n/// Gzip-compressed asset files of the built page (`assets/*`): name, gzip bytes.\npub static FILES_GZ: &[(&str, &[u8])] = &[\n{table_gz}];\n"
    );
    // (written only when it changed, so an unchanged page does not rebuild the crate)
    if std::fs::read_to_string(&out).map(|old| old != code).unwrap_or(true) {
        std::fs::write(&out, code).expect("write the asset table");
    }
}
