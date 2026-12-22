//! Strict HTTP `206 Partial Content` remote [`ByteSource`] for zero-download HuggingFace
//! checkpoint probing (`xray_probe`, `xray_diff`).
//!
//! Security invariants enforced fail-closed:
//! 1. **Explicit policy gate:** disabled under multi-user `serve` unless
//!    `TACHIBANA_XRAY_REMOTE=allowlist` is explicitly set (allowed in CLI/local sessions).
//! 2. **HTTPS-only & explicit host allowlist** (no LAN/private IPs; never reuses
//!    `validate_provider_url`).
//! 3. **Zero-or-one manual redirect hop:** automatic redirects are disabled; at most one
//!    301/302/307/308 hop to an allowlisted HTTPS host is followed, and `Authorization` is
//!    **never** forwarded across hosts.
//! 4. **Pinned commit resolution:** captures `X-Repo-Commit` on initial probe so mutable
//!    refs like `main` are pinned to an immutable SHA.
//! 5. **Mandatory HTTP `206 Partial Content`:** if a server ignores `Range` and replies
//!    `200 OK`, aborts immediately before reading the body.
//! 6. **Hard cumulative `max_bytes` cap** enforced per source.

use anyhow::{anyhow, bail, Context, Result};
use reqwest::blocking::Client;
use reqwest::header::{AUTHORIZATION, CONTENT_RANGE, LOCATION, RANGE, USER_AGENT};
use reqwest::StatusCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tachibana_core::bytesource::ByteSource;

pub const ENV_XRAY_REMOTE: &str = "TACHIBANA_XRAY_REMOTE";
pub const DEFAULT_REMOTE_MAX_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_REMOTE_MAX_BYTES: u64 = 512 * 1024 * 1024;

pub const DEFAULT_HOST_ALLOWLIST: &[&str] = &[
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "cdn-lfs-eu-1.huggingface.co",
    "cas-bridge.xethub.hf.co",
];

#[derive(Debug, Clone)]
pub struct RemotePolicy {
    pub enabled: bool,
    pub allowed_hosts: Vec<String>,
    pub allow_http_loopback_for_tests: bool,
}

impl RemotePolicy {
    /// Resolves effective remote policy. Interactive/CLI callers default to allowlisted HF
    /// access unless `TACHIBANA_XRAY_REMOTE=off`; authenticated multi-user `serve` sessions
    /// default to **off** unless `TACHIBANA_XRAY_REMOTE=allowlist` is explicitly set.
    pub fn from_env(is_authenticated_serve: bool) -> Self {
        let env_val = std::env::var(ENV_XRAY_REMOTE)
            .ok()
            .map(|s| s.trim().to_ascii_lowercase());
        let enabled = match env_val.as_deref() {
            Some("allowlist") | Some("on") | Some("1") => true,
            Some("off") | Some("0") => false,
            _ => !is_authenticated_serve,
        };
        Self {
            enabled,
            allowed_hosts: DEFAULT_HOST_ALLOWLIST.iter().map(|s| s.to_string()).collect(),
            allow_http_loopback_for_tests: false,
        }
    }

    pub fn validate_url(&self, raw: &str) -> Result<reqwest::Url> {
        if !self.enabled {
            bail!(
                "remote X-Ray probing is disabled under this policy (set {ENV_XRAY_REMOTE}=allowlist to enable)"
            );
        }
        let parsed = reqwest::Url::parse(raw).with_context(|| format!("parsing URL {raw:?}"))?;
        let host = parsed
            .host_str()
            .ok_or_else(|| anyhow!("remote URL missing host: {raw:?}"))?
            .to_ascii_lowercase();

        if self.allow_http_loopback_for_tests
            && parsed.scheme() == "http"
            && (host == "127.0.0.1" || host == "localhost")
        {
            return Ok(parsed);
        }
        if parsed.scheme() != "https" {
            bail!("remote X-Ray requires HTTPS, got scheme {:?}", parsed.scheme());
        }
        if !self.allowed_hosts.iter().any(|h| h == &host) {
            bail!(
                "remote X-Ray host {host:?} is not in the allowlist ({:?})",
                self.allowed_hosts
            );
        }
        Ok(parsed)
    }
}

/// Strict HTTP `206 Partial Content` remote byte source.
pub struct RemoteByteSource {
    client: Client,
    data_url: reqwest::Url,
    pinned_commit: Option<String>,
    total_len: u64,
    max_bytes: u64,
    fetched: AtomicU64,
    identity: String,
    policy: RemotePolicy,
    send_auth_to_data_url: bool,
    hf_token: Option<String>,
}

fn parse_content_range_total(header: &str, expected_start: u64, expected_end: u64) -> Result<u64> {
    // Format: `bytes <start>-<end>/<total>`
    let rest = header
        .trim()
        .strip_prefix("bytes ")
        .ok_or_else(|| anyhow!("invalid Content-Range header {header:?}"))?;
    let (span, total_str) = rest
        .split_once('/')
        .ok_or_else(|| anyhow!("Content-Range missing '/': {header:?}"))?;
    let (s_str, e_str) = span
        .split_once('-')
        .ok_or_else(|| anyhow!("Content-Range missing '-': {header:?}"))?;
    let got_start: u64 = s_str.parse().context("Content-Range start")?;
    let got_end: u64 = e_str.parse().context("Content-Range end")?;
    let total: u64 = total_str.parse().context("Content-Range total")?;
    if got_start != expected_start || got_end != expected_end {
        bail!(
            "Content-Range mismatch: requested {expected_start}-{expected_end}, server returned {got_start}-{got_end}"
        );
    }
    Ok(total)
}

impl RemoteByteSource {
    /// Opens a HuggingFace `repo` / `revision` / `file` via strict 0-or-1-hop Range probing.
    pub fn open_hf(
        repo: &str,
        revision: &str,
        file: &str,
        max_bytes: u64,
        policy: RemotePolicy,
    ) -> Result<Self> {
        let repo = repo.trim().trim_matches('/');
        let rev = revision.trim();
        let file = file.trim().trim_start_matches('/');
        if repo.is_empty() || !repo.contains('/') || repo.contains("..") || file.is_empty() || file.contains("..") {
            bail!("invalid HF repo/file coordinates: repo={repo:?}, file={file:?}");
        }
        let rev = if rev.is_empty() { "main" } else { rev };
        let url = format!("https://huggingface.co/{repo}/resolve/{rev}/{file}");
        Self::open_url(&url, max_bytes, policy)
    }

    /// Opens an explicit allowlisted URL via a 1-byte `Range: bytes=0-0` probe, manually
    /// following at most one redirect hop and requiring HTTP `206 Partial Content`.
    pub fn open_url(raw_url: &str, max_bytes: u64, policy: RemotePolicy) -> Result<Self> {
        if max_bytes == 0 || max_bytes > MAX_REMOTE_MAX_BYTES {
            bail!("max_bytes ({max_bytes}) must be in 1..={MAX_REMOTE_MAX_BYTES}");
        }
        let initial_url = policy.validate_url(raw_url)?;
        let client = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(30))
            .build()
            .context("building remote X-Ray HTTP client")?;
        let hf_token = std::env::var("HF_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty());

        let probe_req = |url: &reqwest::Url, attach_auth: bool| -> Result<reqwest::blocking::Response> {
            let mut req = client
                .get(url.clone())
                .header(USER_AGENT, "tachibana-xray/1")
                .header(RANGE, "bytes=0-0");
            if attach_auth {
                if let Some(ref tok) = hf_token {
                    req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
                }
            }
            req.send().with_context(|| format!("probing {url}"))
        };

        let first_host = initial_url.host_str().unwrap_or_default().to_ascii_lowercase();
        let resp = probe_req(&initial_url, first_host == "huggingface.co")?;
        let pinned_commit = resp
            .headers()
            .get("x-repo-commit")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);

        let (data_url, final_resp, send_auth_to_data_url) = if matches!(
            resp.status(),
            StatusCode::MOVED_PERMANENTLY
                | StatusCode::FOUND
                | StatusCode::TEMPORARY_REDIRECT
                | StatusCode::PERMANENT_REDIRECT
        ) {
            let loc = resp
                .headers()
                .get(LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| anyhow!("redirect without Location header"))?;
            let next_raw = initial_url
                .join(loc)
                .with_context(|| format!("resolving redirect location {loc:?}"))?
                .to_string();
            let next_url = policy.validate_url(&next_raw)?;
            // Never forward Authorization across redirect hosts!
            let same_host = next_url.host_str().map(|s| s.to_ascii_lowercase())
                == Some(first_host.clone());
            let r2 = probe_req(&next_url, same_host && first_host == "huggingface.co")?;
            (next_url, r2, same_host && first_host == "huggingface.co")
        } else {
            (initial_url.clone(), resp, first_host == "huggingface.co")
        };

        if final_resp.status() != StatusCode::PARTIAL_CONTENT {
            bail!(
                "remote server refused HTTP Range (expected 206 Partial Content, got {}); aborting without downloading body",
                final_resp.status()
            );
        }
        let cr = final_resp
            .headers()
            .get(CONTENT_RANGE)
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| anyhow!("206 response missing Content-Range header"))?;
        let total_len = parse_content_range_total(cr, 0, 0)?;

        let fetched = AtomicU64::new(1);
        let identity = match &pinned_commit {
            Some(sha) => format!("{}@{sha}", initial_url.path()),
            None => initial_url.to_string(),
        };

        Ok(Self {
            client,
            data_url,
            pinned_commit,
            total_len,
            max_bytes,
            fetched,
            identity,
            policy,
            send_auth_to_data_url,
            hf_token,
        })
    }

    pub fn pinned_commit(&self) -> Option<&str> {
        self.pinned_commit.as_deref()
    }
}

impl ByteSource for RemoteByteSource {
    fn len(&self) -> u64 {
        self.total_len
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let req_len = buf.len() as u64;
        let end_exclusive = offset
            .checked_add(req_len)
            .ok_or_else(|| anyhow!("remote read range overflow at offset {offset}"))?;
        if end_exclusive > self.total_len {
            bail!(
                "remote read out of bounds: {offset}..{end_exclusive} > {}",
                self.total_len
            );
        }
        let prev = self.fetched.fetch_add(req_len, Ordering::SeqCst);
        if prev.saturating_add(req_len) > self.max_bytes {
            self.fetched.fetch_sub(req_len, Ordering::SeqCst);
            bail!(
                "remote X-Ray max_bytes budget ({}) exceeded (requested {req_len} more after {prev})",
                self.max_bytes
            );
        }
        let end_inclusive = end_exclusive - 1;
        let _ = &self.policy;
        let mut req = self
            .client
            .get(self.data_url.clone())
            .header(USER_AGENT, "tachibana-xray/1")
            .header(RANGE, format!("bytes={offset}-{end_inclusive}"));
        if self.send_auth_to_data_url {
            if let Some(ref tok) = self.hf_token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
        }
        let mut resp = req
            .send()
            .with_context(|| format!("range fetch bytes={offset}-{end_inclusive}"))?;
        if resp.status() != StatusCode::PARTIAL_CONTENT {
            bail!(
                "remote server returned {} instead of 206 Partial Content; aborting without reading body",
                resp.status()
            );
        }
        let cr = resp
            .headers()
            .get(CONTENT_RANGE)
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| anyhow!("206 response missing Content-Range header"))?;
        let _ = parse_content_range_total(cr, offset, end_inclusive)?;
        use std::io::Read;
        resp.read_exact(buf)
            .with_context(|| format!("reading {req_len} bytes at offset {offset}"))?;
        Ok(())
    }

    fn identity(&self) -> String {
        self.identity.clone()
    }

    fn bytes_fetched(&self) -> u64 {
        self.fetched.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;
    use tachibana_core::bytesource::parse_safetensors_header;

    #[test]
    fn rejects_server_that_ignores_range_with_200_ok() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req = [0u8; 1024];
                let _ = stream.read(&mut req);
                let resp = "HTTP/1.1 200 OK\r\nContent-Length: 1000000\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(resp.as_bytes());
            }
        });
        let mut policy = RemotePolicy::from_env(false);
        policy.enabled = true;
        policy.allow_http_loopback_for_tests = true;
        let err = RemoteByteSource::open_url(&format!("http://{addr}/model.safetensors"), 4096, policy)
            .err()
            .expect("200 OK must be refused");
        assert!(err.to_string().contains("206 Partial Content"), "got: {err}");
        let _ = handle.join();
    }

    #[test]
    fn parses_remote_safetensors_header_strictly_over_206() {
        let header_json = br#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        let mut body = Vec::new();
        body.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        body.extend_from_slice(header_json);
        body.extend_from_slice(&[0u8; 16]);
        let body = std::sync::Arc::new(body);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let body_srv = body.clone();
        let handle = thread::spawn(move || {
            for _ in 0..3 {
                let Ok((mut stream, _)) = listener.accept() else { break };
                let mut buf = [0u8; 2048];
                let n = stream.read(&mut buf).unwrap_or(0);
                let text = String::from_utf8_lossy(&buf[..n]);
                let range_line = text
                    .lines()
                    .find(|l| l.to_ascii_lowercase().starts_with("range:"))
                    .unwrap_or("");
                let span = range_line.split("bytes=").nth(1).unwrap_or("0-0").trim();
                let (s, e) = span.split_once('-').unwrap_or(("0", "0"));
                let start: usize = s.parse().unwrap_or(0);
                let end: usize = e.parse().unwrap_or(0).min(body_srv.len() - 1);
                let slice = &body_srv[start..=end];
                let hdr = format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nX-Repo-Commit: deadbeef1234\r\nConnection: close\r\n\r\n",
                    body_srv.len(),
                    slice.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(slice);
            }
        });

        let mut policy = RemotePolicy::from_env(false);
        policy.enabled = true;
        policy.allow_http_loopback_for_tests = true;
        let src = RemoteByteSource::open_url(&format!("http://{addr}/model.safetensors"), 4096, policy).unwrap();
        assert_eq!(src.pinned_commit(), Some("deadbeef1234"));
        let hdr = parse_safetensors_header(&src).unwrap();
        assert_eq!(hdr.tensors["w"].n_elems(), 4);
        assert!(src.bytes_fetched() < body.len() as u64);
        let _ = handle.join();
    }
}
