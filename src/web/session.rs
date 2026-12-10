//! The secrets of the web server: single-use codes, sessions, and the comparison that
//! leaks nothing through its timing.
//!
//! A **code** is what the printed address carries: it opens one session and is then spent.
//! A **session** is one spent code: a cookie secret (sent by the browser on every request,
//! never readable by a page) and a request token (in the `<meta>` of `index.html`, which
//! only a same-origin page can read, and sent back as a header that a form cannot send).
//! All three are 256 bits from the operating system. When the system gives none, nothing
//! is made and the server does not start: there is no fallback to a time or a process id.

use anyhow::{bail, Result};
use std::time::Instant;

/// How many sessions live at once; one more evicts the one idle longest.
pub const MAX_SESSIONS: usize = 8;
/// How many unspent codes are kept; one more forgets the oldest.
pub const MAX_CODES: usize = 16;
/// The length of a secret as text: 32 bytes in hex.
pub const SECRET_LEN: usize = 64;

/// Fills `buf` from the system's generator.
#[cfg(unix)]
pub fn random_bytes(buf: &mut [u8]) -> Result<()> {
    use std::io::Read;
    let mut f = std::fs::File::open("/dev/urandom").map_err(|e| anyhow::anyhow!("the system gives no randomness (/dev/urandom: {e}): the web server does not start without it"))?;
    f.read_exact(buf).map_err(|e| anyhow::anyhow!("the system gives no randomness (/dev/urandom: {e}): the web server does not start without it"))?;
    Ok(())
}

/// Fills `buf` from the system's generator (declared by hand: no crate is added).
#[cfg(windows)]
pub fn random_bytes(buf: &mut [u8]) -> Result<()> {
    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenRandom(algorithm: *mut core::ffi::c_void, buffer: *mut u8, length: u32, flags: u32) -> i32;
    }
    const USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    // SAFETY: the buffer is valid for `length` bytes and the call writes nothing else.
    let status = unsafe { BCryptGenRandom(core::ptr::null_mut(), buf.as_mut_ptr(), buf.len() as u32, USE_SYSTEM_PREFERRED_RNG) };
    if status != 0 {
        bail!("the system gives no randomness (BCryptGenRandom: {status:#x}): the web server does not start without it");
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
pub fn random_bytes(_buf: &mut [u8]) -> Result<()> {
    bail!("the system gives no randomness this program knows how to ask for: the web server does not start without it")
}

/// A fresh 256-bit secret as 64 hex digits.
pub fn secret() -> Result<String> {
    let mut raw = [0u8; SECRET_LEN / 2];
    random_bytes(&mut raw)?;
    // (a generator that hands back what it was given is no generator)
    if raw.iter().all(|b| *b == 0) {
        bail!("the system's generator returned nothing but zeros: the web server does not start without randomness");
    }
    Ok(raw.iter().map(|b| format!("{b:02x}")).collect())
}

/// Whether `given` is `secret`, in a time that depends on the secret's length only: every
/// byte of the secret is looked at whatever `given` holds, and nothing exits early.
pub fn same(given: &str, secret: &str) -> bool {
    let (g, s) = (given.as_bytes(), secret.as_bytes());
    let mut diff = (g.len() ^ s.len()) as u64;
    for (i, b) in s.iter().enumerate() {
        diff |= (b ^ g.get(i).copied().unwrap_or(0xff)) as u64;
    }
    std::hint::black_box(diff) == 0
}

/// One browser's leave to talk to the server.
pub struct Session {
    pub cookie: String,
    pub token: String,
    pub last_seen: Instant,
}

/// The codes not yet spent and the sessions they opened. Dies with the process.
#[derive(Default)]
pub struct Sessions {
    codes: Vec<String>,
    sessions: Vec<Session>,
}

impl Sessions {
    /// A new single-use code.
    pub fn new_code(&mut self) -> Result<String> {
        let code = secret()?;
        if self.codes.len() >= MAX_CODES {
            self.codes.remove(0);
        }
        self.codes.push(code.clone());
        Ok(code)
    }

    /// Spends a code: the cookie secret of the session it opens, or none when it is not
    /// an unspent code. Every unspent code is compared in full, whatever was given.
    pub fn spend(&mut self, given: &str) -> Result<Option<String>> {
        let mut at = None;
        for (i, code) in self.codes.iter().enumerate() {
            if same(given, code) {
                at = Some(i);
            }
        }
        let Some(at) = at else { return Ok(None) };
        self.codes.remove(at);
        let (cookie, token) = (secret()?, secret()?);
        if self.sessions.len() >= MAX_SESSIONS {
            let idle = self.sessions.iter().enumerate().min_by_key(|(_, s)| s.last_seen).map(|(i, _)| i).unwrap_or(0);
            self.sessions.remove(idle);
        }
        self.sessions.push(Session { cookie: cookie.clone(), token, last_seen: Instant::now() });
        Ok(Some(cookie))
    }

    /// The request token of the session with this cookie secret, and that it was seen now.
    pub fn token_of(&mut self, cookie: &str) -> Option<String> {
        let mut found = None;
        for (i, s) in self.sessions.iter().enumerate() {
            if same(cookie, &s.cookie) {
                found = Some(i);
            }
        }
        let s = &mut self.sessions[found?];
        s.last_seen = Instant::now();
        Some(s.token.clone())
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.sessions.len()
    }

    #[cfg(test)]
    fn unspent(&self) -> usize {
        self.codes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secrets_are_long_and_never_repeat() {
        let all: Vec<String> = (0..64).map(|_| secret().unwrap()).collect();
        for s in &all {
            assert_eq!(s.len(), SECRET_LEN);
            assert!(s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
        }
        let mut sorted = all.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), all.len());
    }

    #[test]
    fn the_comparison_is_exact() {
        let s = secret().unwrap();
        assert!(same(&s, &s));
        assert!(!same("", &s) && !same(&s[..SECRET_LEN - 1], &s) && !same(&format!("{s}0"), &s));
        let mut other = s.clone().into_bytes();
        other[SECRET_LEN - 1] = if other[SECRET_LEN - 1] == b'0' { b'1' } else { b'0' };
        assert!(!same(std::str::from_utf8(&other).unwrap(), &s));
        assert!(!same("\u{ff}", "\u{ff}\u{ff}"));
    }

    #[test]
    fn a_code_opens_one_session_once() {
        let mut all = Sessions::default();
        let code = all.new_code().unwrap();
        assert!(all.spend("nope").unwrap().is_none() && all.spend("").unwrap().is_none());
        let cookie = all.spend(&code).unwrap().expect("the code opens a session");
        assert!(all.spend(&code).unwrap().is_none(), "a spent code opens nothing");
        let token = all.token_of(&cookie).expect("the cookie names its session");
        assert!(cookie != code && token != code && token != cookie);
        assert!(all.token_of(&code).is_none() && all.token_of(&token).is_none());
        assert_eq!((all.len(), all.unspent()), (1, 0));
    }

    #[test]
    fn the_ninth_session_evicts_the_one_idle_longest() {
        let mut all = Sessions::default();
        let mut cookies = Vec::new();
        for _ in 0..MAX_SESSIONS {
            let code = all.new_code().unwrap();
            cookies.push(all.spend(&code).unwrap().unwrap());
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        // the first is used again, so the second is now the one idle longest
        assert!(all.token_of(&cookies[0]).is_some());
        let code = all.new_code().unwrap();
        let ninth = all.spend(&code).unwrap().unwrap();
        assert_eq!(all.len(), MAX_SESSIONS);
        assert!(all.token_of(&cookies[1]).is_none(), "the idle one is gone");
        assert!(all.token_of(&cookies[0]).is_some() && all.token_of(&ninth).is_some());
    }

    #[test]
    fn old_codes_are_forgotten() {
        let mut all = Sessions::default();
        let first = all.new_code().unwrap();
        for _ in 0..MAX_CODES {
            all.new_code().unwrap();
        }
        assert_eq!(all.unspent(), MAX_CODES);
        assert!(all.spend(&first).unwrap().is_none());
    }
}
