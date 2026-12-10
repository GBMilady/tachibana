//! Tools, "Open in a browser": the web server of `tachibana web`, started on the app's own
//! context, so that the terminal and the page are two windows of one app. A run started in
//! the page is in this app's books, and a setting saved in one is in force in the other.
//!
//! Nothing listens until the entry is chosen. The address the server gives carries a
//! single-use code: it goes to the status line and to the system's opener, and nowhere
//! else (no file, no log, no setting, no event of the bus). Choosing the entry again while
//! the server runs gives a fresh address of the same server, for one more browser; it
//! never starts a second server.
//!
//! The server is the bridge's own, and the bridge is the app's: however the app is left,
//! the bridge goes with it and the server stops (`Drop`), so no listener outlives the app.
//! `tui::run` also stops it by name on its way out.

use super::App;
use std::sync::Arc;
use tachibana::ops::Ctx;
use tachibana::web;

/// The row of the action table this is the terminal's side of.
const ID_BROWSER: &str = "tools.browser";

/// What an address is handed to, to be opened.
type Opener = Box<dyn FnMut(&str) + Send>;

/// The web server the app hosts, while it hosts one.
pub struct Bridge {
    server: Option<web::Server>,
    opener: Opener,
}

impl Default for Bridge {
    /// Nothing started. The opener is the system's; a test build has none, so that no test
    /// can ever open a browser (a test that wants the address hands in its own opener).
    fn default() -> Self {
        #[cfg(not(test))]
        let opener: Opener = Box::new(system_open);
        #[cfg(test)]
        let opener: Opener = Box::new(|_| {});
        Self { server: None, opener }
    }
}

impl Bridge {
    /// An address for one more browser, handed to the opener and returned for the status
    /// line: a fresh single-use address of the server that runs. A server is started
    /// first, on `ctx` and on a free port of the loopback address, when none runs: none
    /// was started yet, or the page stopped the one there was (its Help, "Stop the
    /// server").
    pub fn open(&mut self, ctx: &Arc<Ctx>) -> anyhow::Result<String> {
        // (a server the page asked to stop is not handed out again: it is about to end)
        let server = match self.server.take().filter(|s| !s.ended() && !s.quit_asked()) {
            Some(running) => running,
            None => web::start(ctx.clone(), web::Options { port: 0, ..Default::default() })?,
        };
        let address = server.address();
        // (kept whether or not it gave an address: it listens, and it is the bridge's to stop)
        self.server = Some(server);
        let address = address?;
        (self.opener)(&address);
        Ok(address)
    }

    /// Stops the server: nothing listens afterwards, and the windows it served are gone
    /// from the context (their runs closed, their memory-guard scopes dropped). The
    /// context itself goes on. Nothing to do when no server runs.
    pub fn stop(&mut self) {
        if let Some(server) = self.server.take() {
            server.stop();
        }
    }

    /// The port the server listens on; none when nothing listens.
    #[cfg(test)]
    pub fn port(&self) -> Option<u16> {
        self.server.as_ref().filter(|s| !s.ended()).map(|s| s.addr().port())
    }

    /// Tests: what an address is handed to, in place of nothing.
    #[cfg(test)]
    pub fn set_opener(&mut self, opener: impl FnMut(&str) + Send + 'static) {
        self.opener = Box::new(opener);
    }
}

impl Drop for Bridge {
    /// The app is going, by whatever way (its quit, an error of the event loop, a panic
    /// that unwinds through it): the server goes first.
    fn drop(&mut self) {
        self.stop();
    }
}

/// Hands an address to the system's opener (`open`, `xdg-open`, `cmd /c start`) and does
/// not wait for it; it gets none of the terminal, which is the app's. A system without an
/// opener opens nothing: the address is on the status line. (What `tachibana web --open`
/// does.)
#[cfg(not(test))]
fn system_open(address: &str) {
    use std::process::{Command, Stdio};
    let mut command = if cfg!(target_os = "macos") {
        Command::new("open")
    } else if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.args(["/c", "start", ""]);
        c
    } else {
        Command::new("xdg-open")
    };
    let _ = command.arg(address).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
}

impl App {
    /// SEAM (the shell's `App::act` calls it for `Act::Browser`): Tools, "Open in a
    /// browser". Starts the web server on the app's context when none runs, hands a fresh
    /// address to the system's opener and shows it on the status line, where it comes
    /// first because the line is cut at the width of the terminal. A server that cannot
    /// start says why.
    pub(super) fn browser_open(&mut self) {
        let label = self.action(ID_BROWSER).map(|a| a.label).unwrap_or_default();
        self.status = match self.web.open(&self.ctx) {
            Ok(address) => format!("{address}   opened in a browser; it opens once ({label} again gives another address)"),
            Err(e) => format!("failed: {label}: {e:#}"),
        };
    }
}
