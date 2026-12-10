//! The tests of the TUI, one file per area (each area has one owner). They drive the app
//! headless through ratatui's `TestBackend`; `support` holds what they share.

mod arena;
mod chat;
mod chrome;
mod client;
mod eval;
mod flags;
mod keymap;
mod lab;
mod memory;
mod mouse;
mod playground;
mod rules;
mod settings_tab;
pub(in crate::tui) mod support;
mod web_bridge;
mod widgets;
