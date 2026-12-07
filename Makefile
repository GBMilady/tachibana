# tachibana: single entry points for people and agents.
.PHONY: build test test-strict verify bench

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
