//! The files of the page: a fixed table, never a path joined to a directory.
//!
//! The built page (`web/dist`, made by `make web`) is embedded in the binary by `build.rs`.
//! A binary built without it embeds a notice page instead, which says how to build the
//! page: the server, its API and its tests are whole either way, and `cargo build` never
//! needs Node. `--assets DIR` serves a built page from a directory instead (development);
//! a request then picks a file out of that directory's own listing by its exact name.
//!
//! `index.html` is the one file that is not served as it is: the session's request token
//! goes into a `<meta>` and the theme in force onto `<html>`. `themes.css` is not a file
//! at all: it is written from `themes::THEMES`, the table every front end shares.

use crate::themes::{Role, THEMES};
use flate2::read::GzDecoder;
use rand::rngs::OsRng;
use rand::RngCore;
use std::io::Read;
use std::path::{Path, PathBuf};

mod embedded {
    include!(concat!(env!("OUT_DIR"), "/web_assets.rs"));
}

/// Whether this binary embeds a built page (`web/dist` existed when it was compiled).
pub const BUILT: bool = embedded::BUILT;

/// The name of the `<meta>` that carries the session's request token.
pub const TOKEN_META: &str = "tachibana-token";

/// The name of the `<meta>` that carries the per-request CSP style nonce (hex).
pub const CSP_NONCE_META: &str = "tachibana-csp-nonce";

/// Generate a 128-bit cryptographic per-request CSP nonce (32 lowercase hex chars).
pub fn new_csp_nonce() -> String {
    let mut bytes = [0u8; 16];
    OsRng.fill_bytes(&mut bytes);
    let mut out = String::with_capacity(32);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// File names whose prefix marks the page's self-test chunk: served only with `--selftest`.
pub const SELFTEST_PREFIX: &str = "selftest";

const NOTICE: &str = "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<title>tachibana</title>\n<link rel=\"stylesheet\" href=\"/themes.css\">\n</head>\n<body>\n<h1>tachibana web</h1>\n<p>The server is running, and this binary was built without the page.</p>\n<p>Build the page with <code>make web</code> and build the binary again, or start the server with <code>--assets DIR</code> on a built page.</p>\n</body>\n</html>\n";

/// A file of the page (uncompressed).
#[allow(dead_code)]
pub struct Asset {
    pub content_type: &'static str,
    pub bytes: Vec<u8>,
}

/// A file of the page, optionally pre-compressed with gzip.
pub struct EncodedAsset {
    pub content_type: &'static str,
    pub bytes: Vec<u8>,
    pub gzip: bool,
}

/// Whether an `Accept-Encoding` header value accepts `gzip` (case-insensitive token match,
/// rejecting explicit `q=0` opt-outs).
pub fn accepts_gzip(header: Option<&str>) -> bool {
    let Some(raw) = header else { return false };
    raw.split(',').any(|part| {
        let mut segs = part.split(';');
        let encoding = segs.next().unwrap_or_default().trim();
        if !encoding.eq_ignore_ascii_case("gzip") {
            return false;
        }
        for param in segs {
            let Some((k, v)) = param.split_once('=') else { continue };
            if k.trim().eq_ignore_ascii_case("q") {
                if let Ok(q) = v.trim().parse::<f32>() {
                    if q <= 0.0 {
                        return false;
                    }
                }
            }
        }
        true
    })
}

/// Where the page comes from.
pub struct Assets {
    dir: Option<PathBuf>,
    selftest: bool,
}

/// A name a file of the page may have: one path segment of letters, digits, `.`, `_`, `-`,
/// not starting with a dot. Anything else is no asset, whatever is on disk.
pub fn is_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 128 && !name.starts_with('.') && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// The content type of a file of the page by its extension; none for a kind the page has
/// no use for (such a file is not served).
pub fn content_type(name: &str) -> Option<&'static str> {
    Some(match name.rsplit_once('.')?.1 {
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "html" => "text/html; charset=utf-8",
        "json" | "map" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "ttf" => "font/ttf",
        "txt" => "text/plain; charset=utf-8",
        _ => return None,
    })
}

impl Assets {
    /// The embedded page, or the built page in `dir` (which must hold an `index.html`).
    pub fn open(dir: Option<&Path>, selftest: bool) -> anyhow::Result<Self> {
        if let Some(d) = dir {
            if !d.join("index.html").is_file() {
                anyhow::bail!("--assets: {} holds no index.html (it is the directory a build of the page writes, web/dist)", d.display());
            }
        }
        Ok(Self { dir: dir.map(Path::to_path_buf), selftest })
    }

    fn raw(&self, name: &str) -> Option<Vec<u8>> {
        match &self.dir {
            // the directory's own listing is searched for the name: the name is never joined
            Some(dir) => {
                let (sub, file) = match name.split_once('/') {
                    Some((sub, file)) => (dir.join(sub), file),
                    None => (dir.clone(), name),
                };
                let entry = std::fs::read_dir(sub).ok()?.flatten().find(|e| e.file_name().to_str() == Some(file))?;
                entry.file_type().ok().filter(|t| t.is_file())?;
                std::fs::read(entry.path()).ok()
            }
            None => embedded::FILES.iter().find(|(n, _)| *n == name).map(|(_, bytes)| bytes.to_vec()),
        }
    }

    /// `/assets/<name>`: a file of the built page's `assets` directory.
    ///
    /// Embedded assets are stored pre-compressed with gzip at build time. When `accept_gzip`
    /// is true, those bytes are returned directly (`gzip: true`) with zero runtime compression;
    /// otherwise they are decompressed on the fly (`gzip: false`). Files served from `--assets DIR`
    /// are always returned raw (`gzip: false`).
    pub fn file_encoded(&self, name: &str, accept_gzip: bool) -> Option<EncodedAsset> {
        if !is_name(name) || (name.starts_with(SELFTEST_PREFIX) && !self.selftest) {
            return None;
        }
        let content_type = content_type(name)?;
        let key = format!("assets/{name}");
        match &self.dir {
            Some(_) => Some(EncodedAsset { content_type, bytes: self.raw(&key)?, gzip: false }),
            None => {
                if let Some((_, gz)) = embedded::FILES_GZ.iter().find(|(n, _)| *n == key) {
                    if accept_gzip {
                        return Some(EncodedAsset { content_type, bytes: gz.to_vec(), gzip: true });
                    }
                    let mut dec = GzDecoder::new(*gz);
                    let mut raw = Vec::new();
                    dec.read_to_end(&mut raw).ok()?;
                    return Some(EncodedAsset { content_type, bytes: raw, gzip: false });
                }
                let bytes = embedded::FILES.iter().find(|(n, _)| *n == key).map(|(_, b)| b.to_vec())?;
                Some(EncodedAsset { content_type, bytes, gzip: false })
            }
        }
    }

    /// `/assets/<name>`: a file of the built page's `assets` directory (uncompressed).
    #[allow(dead_code)]
    pub fn file(&self, name: &str) -> Option<Asset> {
        self.file_encoded(name, false).map(|a| Asset { content_type: a.content_type, bytes: a.bytes })
    }

    /// `index.html` for one session: its request token in a `<meta>`, the theme in force
    /// on `<html>`. Both values are checked before they are written into markup: a token
    /// is hex, a theme is one of the table's names.
    #[allow(dead_code)]
    pub fn index(&self, token: &str, theme: &str) -> Vec<u8> {
        self.index_with_nonce(token, theme, None)
    }

    /// `index.html` with an optional per-request CSP style nonce in `<meta name="tachibana-csp-nonce">`.
    /// Non-hex values are silently dropped so untrusted input can never enter markup.
    pub fn index_with_nonce(&self, token: &str, theme: &str, csp_nonce: Option<&str>) -> Vec<u8> {
        let page = self.raw("index.html").and_then(|b| String::from_utf8(b).ok()).unwrap_or_else(|| NOTICE.to_string());
        let token = if token.bytes().all(|b| b.is_ascii_hexdigit()) { token } else { "" };
        let theme = crate::themes::theme(theme).map(|t| t.name).unwrap_or(crate::themes::DEFAULT);
        let page = page.replacen("<html", &format!("<html data-theme=\"{theme}\""), 1);
        let mut meta = format!("<meta name=\"{TOKEN_META}\" content=\"{token}\">\n");
        if let Some(nonce) = csp_nonce.filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_hexdigit())) {
            meta.push_str(&format!("<meta name=\"{CSP_NONCE_META}\" content=\"{nonce}\">\n"));
        }
        match page.find("</head>") {
            Some(at) => format!("{}{meta}{}", &page[..at], &page[at..]),
            None => format!("{meta}{page}"),
        }
        .into_bytes()
    }
}

/// The page that follows a spent code: its only content moves the browser on to `/`.
pub const MOVE_ON: &str = "<!doctype html>\n<meta charset=\"utf-8\">\n<meta http-equiv=\"refresh\" content=\"0;url=/\">\n<title>tachibana</title>\n";

/// `themes.css`: one block per theme, one custom property per role, written from the
/// table the terminal's colours come from.
pub fn themes_css() -> String {
    let mut out = String::from("/* Written by the server from the theme table: one block per theme, one custom property per role. */\n");
    for t in THEMES {
        out.push_str(&format!("[data-theme=\"{}\"]{{color-scheme:{};", t.name, t.kind));
        for r in Role::ALL {
            out.push_str(&format!("--{}:{};", r.name(), t.hex(r)));
        }
        out.push_str("}\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_one_plain_segment() {
        for good in ["index-B3xk9.js", "app.css", "a_b-c.9.woff2", "selftest-1.js"] {
            assert!(is_name(good), "{good}");
        }
        for bad in ["", ".env", "..", "a/b.js", "a\\b.js", "a%2Fb.js", "a b.js", "a\u{e9}.js", "x?.js", &"a".repeat(129)] {
            assert!(!is_name(bad), "{bad}");
        }
        assert!(content_type("x.js").is_some() && content_type("x.exe").is_none() && content_type("js").is_none());
    }

    #[test]
    fn the_index_carries_the_token_and_the_theme() {
        let a = Assets::open(None, false).unwrap();
        let page = String::from_utf8(a.index("0123abcd", "night")).unwrap();
        assert!(page.contains("<meta name=\"tachibana-token\" content=\"0123abcd\">"));
        assert!(page.contains("<html data-theme=\"night\""));
        assert!(page.find("tachibana-token").unwrap() < page.find("</head>").unwrap());
        // nothing that is not hex, and no theme the table does not have, reaches the markup
        let page = String::from_utf8(a.index("\"><script>", "\"><script>")).unwrap();
        assert!(!page.contains("<script>") && page.contains("content=\"\"") && page.contains(&format!("data-theme=\"{}\"", crate::themes::DEFAULT)));
        // no inline script, style or handler: the policy would refuse them anyway
        let page = String::from_utf8(a.index("ab", "copland")).unwrap();
        if !BUILT {
            let handler = page.split(" on").skip(1).any(|rest| rest.trim_start_matches(|c: char| c.is_ascii_alphabetic()).starts_with('='));
            assert!(!page.contains("<script") && !page.contains("<style") && !page.contains("style=") && !handler);
        }
        assert!(!MOVE_ON.contains("<script") && MOVE_ON.contains("url=/\""));
        // CSP nonce is emitted only when valid hex
        let nonce = new_csp_nonce();
        assert_eq!(nonce.len(), 32);
        assert!(nonce.bytes().all(|b| b.is_ascii_hexdigit()));
        let nonced = String::from_utf8(a.index_with_nonce("0123", "night", Some(&nonce))).unwrap();
        assert!(nonced.contains(&format!("<meta name=\"{CSP_NONCE_META}\" content=\"{nonce}\">")));
        let bad_nonce = String::from_utf8(a.index_with_nonce("0123", "night", Some("\"><script>"))).unwrap();
        assert!(!bad_nonce.contains(CSP_NONCE_META) && !bad_nonce.contains("<script>"));
    }

    #[test]
    fn the_theme_sheet_is_the_table() {
        let css = themes_css();
        assert_eq!(css.matches("[data-theme=").count(), THEMES.len());
        for t in THEMES {
            let block = css.lines().find(|l| l.starts_with(&format!("[data-theme=\"{}\"]", t.name))).unwrap_or_else(|| panic!("{}", t.name));
            assert!(block.contains(&format!("color-scheme:{};", t.kind)));
            for r in Role::ALL {
                assert!(block.contains(&format!("--{}:{};", r.name(), t.hex(r))), "{} {}", t.name, r.name());
            }
        }
        assert!(!css.contains('<') && !css.contains("url("));
    }

    #[test]
    fn a_directory_serves_its_own_listing_and_nothing_else() {
        let dir = std::env::temp_dir().join(format!("tachibana-assets-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("assets/sub")).unwrap();
        assert!(Assets::open(Some(&dir), false).is_err(), "no index.html");
        std::fs::write(dir.join("index.html"), "<html><head></head><body>built</body></html>").unwrap();
        std::fs::write(dir.join("secret.txt"), "outside assets").unwrap();
        std::fs::write(dir.join("assets/app.js"), "1").unwrap();
        std::fs::write(dir.join("assets/selftest-x.js"), "2").unwrap();
        std::fs::write(dir.join("assets/tool.exe"), "3").unwrap();
        std::fs::write(dir.join("assets/sub/deep.js"), "4").unwrap();
        let a = Assets::open(Some(&dir), false).unwrap();
        assert_eq!(a.file("app.js").map(|f| f.bytes), Some(b"1".to_vec()));
        for no in ["selftest-x.js", "tool.exe", "sub", "sub/deep.js", "../secret.txt", "..", "missing.js", "APP.JS.", ""] {
            assert!(a.file(no).is_none(), "{no}");
        }
        assert!(String::from_utf8(a.index("ab", "copland")).unwrap().contains("built"));
        assert!(Assets::open(Some(&dir), true).unwrap().file("selftest-x.js").is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn font_content_types_are_mapped() {
        assert_eq!(content_type("katex.woff2"), Some("font/woff2"));
        assert_eq!(content_type("katex.woff"), Some("font/woff"));
        assert_eq!(content_type("katex.ttf"), Some("font/ttf"));
    }

    #[test]
    fn accepts_gzip_parses_tokens() {
        assert!(accepts_gzip(Some("gzip")));
        assert!(accepts_gzip(Some("deflate, gzip, br")));
        assert!(accepts_gzip(Some("br, GZIP;q=0.8")));
        assert!(!accepts_gzip(None));
        assert!(!accepts_gzip(Some("")));
        assert!(!accepts_gzip(Some("br, deflate")));
        assert!(!accepts_gzip(Some("gzip;q=0")));
        assert!(!accepts_gzip(Some("br, gzip; q=0.0")));
        assert!(!accepts_gzip(Some("x-gzip")));
    }

    #[test]
    fn file_encoded_gzip_and_decompressed_round_trip() {
        // Directory mode always returns raw bytes with gzip=false, even when accept_gzip=true.
        let dir = std::env::temp_dir().join(format!("tachibana-assets-gz-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("assets")).unwrap();
        std::fs::write(dir.join("index.html"), "<html><head></head><body>ok</body></html>").unwrap();
        std::fs::write(dir.join("assets/katex.woff2"), b"font-bytes").unwrap();
        let disk = Assets::open(Some(&dir), false).unwrap();
        let disk_asset = disk.file_encoded("katex.woff2", true).expect("disk font asset");
        assert!(!disk_asset.gzip);
        assert_eq!(disk_asset.content_type, "font/woff2");
        assert_eq!(disk_asset.bytes, b"font-bytes");
        let _ = std::fs::remove_dir_all(&dir);

        // Embedded mode serves pre-compressed gzip bytes when accept_gzip=true and exact decompressed bytes when false.
        if BUILT {
            let embedded_assets = Assets::open(None, true).unwrap();
            assert!(!embedded::FILES_GZ.is_empty(), "built page should embed gzipped assets");
            for (key, _) in embedded::FILES_GZ {
                let name = key.strip_prefix("assets/").expect("assets/ prefix");
                if content_type(name).is_none() {
                    continue;
                }
                let gz = embedded_assets.file_encoded(name, true).expect("gzip asset");
                assert!(gz.gzip, "{name} should be served gzipped");
                assert!(gz.bytes.starts_with(&[0x1f, 0x8b]), "{name} should have gzip magic header");
                let plain = embedded_assets.file_encoded(name, false).expect("plain asset");
                assert!(!plain.gzip, "{name} should be served uncompressed when accept_gzip=false");
                assert_eq!(gz.content_type, plain.content_type);
                let mut dec = GzDecoder::new(gz.bytes.as_slice());
                let mut roundtrip = Vec::new();
                dec.read_to_end(&mut roundtrip).expect("valid gzip stream");
                assert_eq!(roundtrip, plain.bytes, "{name} gzip round-trip mismatch");
                let compat = embedded_assets.file(name).expect("compat file()");
                assert_eq!(compat.content_type, plain.content_type);
                assert_eq!(compat.bytes, plain.bytes);
            }
        }
    }
}
