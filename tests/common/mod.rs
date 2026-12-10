//! Shared by the integration tests (`mod common;`): the one way a test says it did not run.
//!
//! A test that cannot run prints one line on stdout and returns:
//!
//! ```text
//! SKIP(models-root): <file>::<test>: <what is missing>      root, tokenizer or model not there
//! SKIP(tool): <file>::<test>: <what is missing>             an optional tool of the machine
//! SKIP(fixture): <file>::<test>: <what is missing>          a fixture that a script generates
//! SKIP(optional-input): <file>::<test>: <what is missing>   an input named by an environment variable
//! SKIP(pending): <file>::<test>: <which operation>           an op whose body is not written yet
//! ```
//!
//! so `cargo test -- --nocapture | grep 'SKIP('` counts them. With `TACHIBANA_REQUIRE_ROOT=1`
//! the first class fails the test instead, naming the same thing; the others never fail.
//! The models root is `$LAIN_MODELS_ROOT`, else the crate's `library/`.
//!
//! Each test file uses a part of this module, so unused items are not warnings here.
#![allow(dead_code)]

// The bus: the doors every behaviour test runs through, and the known-good argument rows
// (one file per package for the operations that came with the bus).
pub mod door_web;
pub mod doors;
pub mod rows;
pub mod rows_b1;
pub mod rows_b2;
pub mod rows_b3;
pub mod rows_b4;

use tachibana::registry::resolve_root;
use std::fmt::Display;

/// Set to `1` (anything but empty or `0`) to make a missing models root a failure.
pub const REQUIRE_ROOT: &str = "TACHIBANA_REQUIRE_ROOT";

/// Whether a test that needs the models root must fail without it instead of skipping.
pub fn root_required() -> bool {
    std::env::var(REQUIRE_ROOT).map(|v| !v.is_empty() && v != "0").unwrap_or(false)
}

/// The running test as `<test file>::<test>`. The harness names each test's thread after
/// the test (when a test runs on the main thread instead, only the file is known), and the
/// test binary is `<test file>-<hash>`.
fn test_name() -> String {
    let exe = std::env::current_exe().ok();
    let stem = exe.as_deref().and_then(|p| p.file_stem()).map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let file = stem.rsplit_once('-').map(|(file, _)| file).unwrap_or(&stem);
    match std::thread::current().name() {
        Some(test) if test != "main" => format!("{file}::{test}"),
        _ => format!("{file}::(main thread)"),
    }
}

/// The models root as the tests resolve it, for a skip message: its path, or why there is none.
pub fn root_text() -> String {
    match resolve_root(None) {
        Ok(r) => r.display().to_string(),
        Err(e) => format!("(unresolved: {e:#})"),
    }
}

fn line(class: &str, what: impl Display) -> String {
    format!("SKIP({class}): {}: {what}", test_name())
}

/// The models root, its tokenizer or a model under it is missing: `what` names which.
/// Prints the skip line; the caller then returns (or goes on to the next case). Under
/// `TACHIBANA_REQUIRE_ROOT=1` it fails the test with `what` instead.
pub fn skip_root(what: impl Display) {
    if root_required() {
        panic!("{REQUIRE_ROOT} is set and this test needs the models root: {what}");
    }
    println!("{}", line("models-root", what));
}

/// `Some` of what a helper found, or `skip_root` with what it names as missing.
pub fn or_skip_root<T>(found: Result<T, String>) -> Option<T> {
    match found {
        Ok(v) => Some(v),
        Err(missing) => {
            skip_root(missing);
            None
        }
    }
}

/// An optional tool of the machine (`/usr/bin/time`, ...) is missing. Never a failure.
pub fn skip_tool(what: impl Display) {
    println!("{}", line("tool", what));
}

/// A fixture that only a script generates is missing. Never a failure.
pub fn skip_fixture(what: impl Display) {
    println!("{}", line("fixture", what));
}

/// An operation is registered and its body is not written yet (`ops::pending`): the part
/// of a table-driven test that would call it is skipped, by name. Never a failure here:
/// `no_op_is_pending` in `tests/bus.rs` is the test that fails while any op is pending.
pub fn skip_pending(what: impl Display) {
    println!("{}", line("pending", what));
}

/// An optional input that an environment variable names was not given. Never a failure.
pub fn skip_input(what: impl Display) {
    println!("{}", line("optional-input", what));
}
