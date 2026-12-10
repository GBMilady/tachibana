# Contributing to Tachibana

Tachibana is a public Rust + TypeScript model lab, networked cluster daemon, 3D interpretability observatory, and autonomous agent harness for the Lain64 N64 language model architectures.

## First Hour in the Codebase

1. **Prerequisites**: Stable Rust toolchain (`rustc` + `cargo`), Node.js 20+ (for the web UI), and Python 3 (for machine-checked doc verification).
2. **Build & Test**:
   - `make test` — runs all Rust unit and integration suites against the hermetic fixture root (`tests/fixtures/root_tiny`).
   - `make test-web` — runs TypeScript type-checking, ESLint rules, Vitest component/store tests, Vite production build, and bundle-size checks.
   - `make check-docs` — verifies every generated block, op count, setting key, CLI flag, and cross-link across `README.md` and `docs/*.md`.
   - `make build` — builds `web/dist` and embeds it into `target/release/tachibana`.

## Adding or Modifying Operations

Every capability is defined once in `src/ops/mod.rs` (`OPS`) and automatically exposed to the CLI, TUI Lab, Web Lab, Visual DAG Compositor, TachibanaScript (`@op(...)`), and MCP (`tools/list`).

When adding or editing an operation:
1. Add the schema and handler under `src/ops/` with `#[serde(deny_unknown_fields)]`.
2. Assign its RBAC tier and MCP annotations in `src/auth.rs` and its Lab group in `src/ui.rs`.
3. Add a known-good row in `tests/common/rows.rs`.
4. Regenerate the TypeScript web contract and fixtures: `sh tools/gen_web.sh`.
5. Update the op count in `web/src/lab/draft.test.ts`, `README.md`, `docs/mcp.md`, and `docs/tui-lab.md`, then verify with `make check-docs`.

## Public Repository Hygiene

- Never commit hardcoded local filesystem paths, credentials, API tokens, private media, or training checkpoints (`library/checkpoints/` is gitignored).
- Never loosen golden parity tolerances (`tests/parity.rs`) or break binary headers (`LNM2`, `LNLR`, `LNKT`, `N6ST`).
- Keep security static checks green (`cargo test --test web_page` and `cargo test --test web` and `cargo test --test production_platform`).
