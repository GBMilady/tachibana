//! The tests of the TUI, one file per area (each area has one owner). They drive the app
//! headless through ratatui's `TestBackend`; `support` holds what they share.

mod arena;
mod chat;
mod chrome;
mod eval;
mod flags;
mod keymap;
mod lab;
mod memory;
mod mouse;
mod playground;
mod rules;
mod settings_tab;
mod support;
mod widgets;
