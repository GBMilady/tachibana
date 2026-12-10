//! Known-good argument rows of package B2: none of the operations that came with the bus
//! (B2 changes `chat_send`, `chat_state`, `chat_edit` and `chat_flag`, whose rows are in
//! `rows.rs`); a row here is for an op B2 itself adds.
//!
//! One row per operation, as soon as its body is written: `good("op", json!({..}))`, with
//! `.either(&[..])` for arguments of which one must be given. State a row needs (a run, a
//! saved form, a result file) is made through `s`, never on a context directly, because
//! the same rows are replayed behind every door; files go under `dir`. A row may not
//! depend on time, on a random seed, or on what another package's rows did.
//!
//! While an op is pending it has no row and both tests that read this table skip it by
//! name. An op that works and has no row fails
//! `known_good_arguments_validate_and_required_matches_what_each_op_refuses`.

use super::rows::{Good, Setup};
use std::path::Path;

pub fn rows(_s: &mut dyn Setup, _dir: &Path) -> Vec<Good> {
    Vec::new()
}
