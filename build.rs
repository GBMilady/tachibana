//! Embeds the built page in the binary, when there is one.
//!
//! `make web` writes the page to `web/dist` (`index.html` and `assets/<file>`). If
//! `web/dist/index.html` is there, every file of it becomes an entry of a table of
//! `include_bytes!`; if not, the table is empty and the server answers with a notice page
//! that says how to build the page. So `cargo build` and `cargo test` never need Node, and
//! the server and its tests are whole without a page.
//!
//! No dependency, and nothing is downloaded or run: this script only lists a directory.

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

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR")).join("web_assets.rs");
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
    if built {
        table.push_str(&format!("    (\"index.html\", include_bytes!({:?})),\n", dist.join("index.html").display().to_string()));
        for (name, path) in files_of(&dist.join("assets")) {
            if !is_name(&name) {
                println!("cargo:warning=web/dist/assets/{name}: not a name the server serves; left out of the binary");
                continue;
            }
            table.push_str(&format!("    ({:?}, include_bytes!({:?})),\n", format!("assets/{name}"), path.display().to_string()));
        }
    }
    let code = format!("/// Whether a built page is embedded.\npub const BUILT: bool = {built};\n/// The files of the built page: name, bytes.\npub static FILES: &[(&str, &[u8])] = &[\n{table}];\n");
    // (written only when it changed, so an unchanged page does not rebuild the crate)
    if std::fs::read_to_string(&out).map(|old| old != code).unwrap_or(true) {
        std::fs::write(&out, code).expect("write the asset table");
    }
}
