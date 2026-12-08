# tachibana: single entry points for people and agents.
.PHONY: build test test-strict verify bench docs check-docs

build:
	cargo build --release

# The whole suite; passes when nothing fails outside tests/known-failures.txt.
test:
	@tools/run-tests.sh

# The same, and a test that would skip for a missing models root fails instead.
test-strict:
	@TACHIBANA_REQUIRE_ROOT=1 tools/run-tests.sh

verify: build
	target/release/tachibana verify

bench: build
	target/release/tachibana bench

# Rewrite the generated blocks of README.md and docs/ (the settings tables, the themes)
# from the code: `settings_get --json` of the built binary and tools/themes.json.
docs:
	cargo build
	python3 tools/gen_docs.py --bin target/debug/tachibana

# Check README.md and docs/ against the code: the generated blocks, setting keys, flags,
# labels, counts, links. Exit 1 on any finding.
check-docs:
	cargo build
	python3 tools/check_docs.py --bin target/debug/tachibana
