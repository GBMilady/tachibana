//! Known-good argument rows of package B4: `settings_profile`.
//!
//! One row per operation, as soon as its body is written: `good("op", json!({..}))`, with
//! `.either(&[..])` for arguments of which one must be given. State a row needs (a run, a
//! saved form, a result file) is made through `s`, never on a context directly, because
//! the same rows are replayed behind every door; files go under `dir`. A row may not
//! depend on time, on a random seed, or on what another package's rows did.
//!
//! `settings_profile` is in `rows::BY_PERMISSION`: on the hermetic contexts of the two
//! table-driven tests it may refuse (they have no settings file, and only some callers may
//! save), so its row is checked against the schema and compared between doors of equal
//! permission only. That it saves for those who may is `tests/settings_bus.rs`.
//!
//! While an op is pending it has no row and both tests that read this table skip it by
//! name. An op that works and has no row fails
//! `known_good_arguments_validate_and_required_matches_what_each_op_refuses`.

use super::rows::{good, Good, Setup};
use serde_json::json;
use std::path::Path;

pub fn rows(_s: &mut dyn Setup, _dir: &Path) -> Vec<Good> {
    // (a profile made from what is in force: on built-in settings, an empty one. The user's
    // own front end has it for the run and is told `not_saved`; a headless run is refused)
    vec![good("settings_profile", json!({"op": "create", "name": "b4-row", "extends": "shared", "from": "effective"}))]
}
