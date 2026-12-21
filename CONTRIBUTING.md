# Contributing to Tachibana

Tachibana is an open-source (`MPL-2.0`) Rust + TypeScript model interpretability workbench, networked cluster daemon, 3D observatory, and autonomous agent harness spanning native `tachibana-core` models (including the Lain64 N64 family) and live glass-box external inference engines.

See [docs/developer-guide.md](docs/developer-guide.md) for the full architecture walkthrough and testing conventions.

## First Hour in the Codebase

1. **Prerequisites**: Stable Rust toolchain (`rustc` + `cargo`), Node.js 20+ (for the web UI), and Python 3 (for theme/doc generators and verification).
2. **Workspace Boundary**:
   - `crates/tachibana-core/` holds the portable inference engine (`config`, `tok`, `quant`, `model`, `model/probe`, `gen`, `sample`, `blas`, `lora`, `state`, `gguf`, `quant_kernels`, `arch`, `backend`). Keep HTTP, auth, TUI, and lab orchestration out of it.
   - Root `src/` holds the lab, unified bus, operation registry (`src/ops/`), interpretability analyses (`src/trace/`, `src/steer/`), external providers (`src/providers/`), production daemon (`src/server.rs`, `src/auth.rs`, `src/cluster.rs`), and front ends (`src/tui/`, `src/web/`, `src/mcp/`).
3. **Build & Test Gates**:
   - `make test` — runs the Rust unit and integration suites against the hermetic fixture root (`tests/fixtures/root_tiny`).
   - `make test-web` — runs TypeScript type-checking, ESLint security/style rules, Vitest component/store suites, Vite production build, and prints advisory uncompressed asset sizes.
   - `make check-docs` — verifies every generated block, op count, setting key, CLI flag, TUI label/key, and cross-link across `README.md` and `docs/*.md`.
   - `make docs` — regenerates all `<!-- generated:* -->` blocks from the compiled binary and `tools/themes.json`. Never hand-edit generated blocks.
   - `make build` — builds `web/dist` and embeds gzip-compressed assets (`build.rs`) into `target/release/tachibana`.

## Adding or Modifying Operations

Every capability is defined once in `src/ops/mod.rs` (`OPS`) and automatically exposed to the CLI, TUI Lab, Web Lab, Visual DAG Compositor, TachibanaScript (`@op(...)`), and MCP (`tools/list`).

When adding or editing an operation:
1. Add the schema and handler under `src/ops/` with `#[serde(deny_unknown_fields)]`.
2. Assign its fail-closed RBAC tier and MCP annotations in `src/auth.rs`, ensure any path arguments satisfy `every_schema_path_argument_is_covered_by_sandbox`, and register its output ports in `op_output_ports` (`src/workflow.rs`) and its Lab group in `src/ui.rs`.
3. If the op returns a new structured report schema, optionally add a dedicated renderer adapter in `src/ops/view.rs` (`ADAPTERS`).
4. Add a known-good row in `tests/common/rows.rs`.
5. Regenerate the TypeScript web contract and fixtures: `sh tools/gen_web.sh`.
6. Update the op count and tables in `web/src/lab/draft.test.ts`, `README.md`, `docs/mcp.md`, `docs/tui-lab.md`, and the relevant topic guide ([docs/mechinterp.md](docs/mechinterp.md), [docs/glassbox-providers.md](docs/glassbox-providers.md), etc.), then run `make docs && make check-docs`.

## Public Repository Hygiene

- Never commit hardcoded local filesystem paths, credentials, API tokens, private media, or training checkpoints (`library/checkpoints/` is gitignored).
- Never loosen golden parity tolerances (`tests/parity.rs`) or break binary headers (`LNM2`, `LNLR`, `LNKT`, `N6ST`) without a versioned migration.
- Keep static security and contract gates green (`cargo test --test web_page`, `cargo test --test web`, `cargo test --test production_platform`, `cargo test --test mcp`, `cargo test --test front`).
- In `web/src/styles/*.css`, use theme role CSS variables (`var(--*)` / `color-mix`) only — raw color literals fail `tests/web_page.rs`.
