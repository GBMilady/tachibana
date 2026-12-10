//! Flagging a run from the TUI: the playground's generation good or bad, and the arena's
//! winner. The core makes the record from the run itself and appends it to the ledger
//! (`run_flag`), the same ledger as the chat's flags (`flag_view`); the view says which
//! run, which side, and where the ledger is.

use super::App;
use serde_json::{json, Value};
use tachibana::flag::Label;

impl App {
    /// The run pane `i` shows, when the pane holds an output; else why it cannot be flagged.
    /// (Whether the output has ended is the core's to say: it refuses a run that is going.)
    fn pane_run(&self, i: usize) -> Result<String, String> {
        if !self.panes.get(i).map(|p| p.active).unwrap_or(false) {
            return Err("nothing has been generated yet".into());
        }
        self.arena_ui.run.clone().ok_or_else(|| "this output has no run settings".to_string())
    }

    /// One call of `run_flag` with the ledger in force. The answer's receipt, or what the
    /// status line says instead.
    fn run_flag(&self, run: &str, what: Value) -> Result<Value, String> {
        let mut args = json!({"run_id": run, "ledger": self.flag.dir.display().to_string()});
        if let (Some(a), Some(more)) = (args.as_object_mut(), what.as_object()) {
            a.extend(more.clone());
        }
        self.client.call(None, "run_flag", args).map(|v| v["report"].clone()).map_err(|e| format!("{e:#}"))
    }

    /// A flag was written: the ledger's count, and where it went on the status line.
    fn run_flagged(&mut self, what: &str, receipt: &Value) {
        let records = receipt["records"].as_u64().unwrap_or(0) as usize;
        self.flag.count = records;
        self.status = format!("{what} → {} ({records} flag{})", receipt["ledger"].as_str().unwrap_or_default(), if records == 1 { "" } else { "s" });
    }

    /// Flags the playground's generation.
    pub(super) fn flag_pane(&mut self, label: Label) {
        let flagged = self.pane_run(0).and_then(|run| self.run_flag(&run, json!({"side": 0, "label": label.label()})));
        match flagged {
            Ok(receipt) => {
                self.panes[0].flagged = Some(label.label());
                self.run_flagged(&format!("generation flagged {}", label.label()), &receipt);
            }
            Err(e) => self.status = e,
        }
    }

    /// The arena: slot `winner` is preferred over every other slot of the last run.
    pub(super) fn arena_pick(&mut self, winner: usize) {
        let n = self.arena_run;
        if n < 2 {
            self.status = "run the arena first: a winner needs at least two outputs".into();
            return;
        }
        if winner >= n {
            self.status = "that slot was not part of the last run".into();
            return;
        }
        let picked = (0..n).try_fold(String::new(), |_, i| self.pane_run(i)).and_then(|run| self.run_flag(&run, json!({"winner": winner})));
        match picked {
            Ok(receipt) => {
                for (i, p) in self.panes.iter_mut().enumerate().take(n) {
                    p.flagged = (i == winner).then_some("winner");
                }
                self.arena_focus = winner.min(self.arena.len().saturating_sub(1));
                self.run_flagged(&format!("slot {} wins: {} preference{}", super::arena::slot_label(winner), n - 1, if n == 2 { "" } else { "s" }), &receipt);
            }
            Err(e) => self.status = e,
        }
    }
}
