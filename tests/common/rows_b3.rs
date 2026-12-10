//! Known-good argument rows of the ops a front end is built from: `describe`, `result_view`, `form_save`, `form_load`, `fs_list`.
//!
//! One row per operation: `good("op", json!({..}))`, with `.either(&[..])` for arguments of
//! which one must be given. State a row needs (a saved form, a directory to list) is made
//! through `s` or under `dir`, never on a context directly, because the same rows are
//! replayed behind every door. A row may not depend on time, on a random seed, or on what
//! another package's rows did.

use super::rows::{good, Good, Setup};
use serde_json::json;
use std::path::Path;

pub fn rows(s: &mut dyn Setup, dir: &Path) -> Vec<Good> {
    let d = |name: &str| dir.join(name).to_str().unwrap().to_string();
    // a form on disk, written by the op that writes them
    let saved = d("forms/generate.json");
    s.run("form_save", json!({"op": "generate", "arguments": {"model": "tiny-dense", "prompt": "The Wired is"}, "path": saved}));
    // a directory of the row's own: two directories, two files, a dotfile
    let tree = dir.join("browse");
    std::fs::create_dir_all(tree.join("alpha")).unwrap();
    std::fs::create_dir_all(tree.join("alto")).unwrap();
    std::fs::write(tree.join("album.txt"), "four").unwrap();
    std::fs::write(tree.join("beta.json"), "{}").unwrap();
    std::fs::write(tree.join(".alibi"), "").unwrap();
    // a result nothing in which is measured: a projection, as `latent_project` reports one
    let projection = json!({
        "schema": "lain-eval/latent_project/v1",
        "report": {"schema": "lain-eval/latent-pca/v1", "site": "resid_post.0", "dim": 8, "rows": 3, "total_variance": 2.5, "explained": [0.6, 0.3],
                   "points": [{"x": 1.0, "y": 0.5, "class": "a", "doc": 0, "row": 0, "pos": 1, "token": 5}, {"x": -1.0, "y": 0.25, "class": "b", "doc": 1, "row": 1, "pos": 2, "token": 6}, {"x": 0.0, "y": -0.75, "class": "a", "doc": 1, "row": 2, "pos": 3, "token": 7}]}
    });
    vec![
        // (every table at once; `form` is the one that needs `op`)
        good("describe", json!({"what": ["actions", "views", "ops", "groups", "form", "themes", "tokens", "columns", "dialogs", "about"], "op": "eval"})).either(&["op"]),
        good("result_view", json!({"result": projection, "op": "latent_project", "arguments": {"store": d("store"), "spec": {"site": "resid_post.0", "components": 2}}})).either(&["job_id", "result", "path"]),
        good("form_save", json!({"op": "score", "arguments": {"model": "tiny-dense", "per_token": true}, "path": d("forms/score.json")})),
        good("form_load", json!({"path": saved})),
        good("fs_list", json!({"dir": tree.to_str().unwrap(), "prefix": "al", "hidden": true})),
    ]
}
