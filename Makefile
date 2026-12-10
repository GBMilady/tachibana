# tachibana: single entry points for people and agents.
.PHONY: build release web test test-web test-strict verify bench docs check-docs

# The release binary with the page of `tachibana web` built and embedded. The page needs
# Node (the `web` target); `cargo build` alone needs none and yields a binary whose `web`
# command serves a notice that says how to build the page.
build: web release

# The release binary as the tree is: with the page when `web/dist` has been built, with
# the notice otherwise. Needs cargo and nothing else.
release:
	cargo build --release

# The page (web/dist), which build.rs embeds in the binary. Packages come from the lock
# file, from the public registry, and no package's install script is run.
web:
	cd web && npm ci --ignore-scripts && npm run build

# The page's own checks: the type check (which holds every fixture against the types the
# page reads), the lint rules, the store and component tests, then the build and its size
# budgets: core app script under 512 KiB (React itself is about 215 KiB of it; the lazy
# Three.js 3D Observatory chunks stay separate under 1.2 MiB), stylesheet under 56 KiB,
# uncompressed. Needs Node. The Rust side of the page's rules is
# `cargo test --test web_page`, part of `make test`.
test-web:
	test -d web/node_modules || (cd web && npm ci --ignore-scripts)
	cd web && npm run typecheck && npm run lint && npm test && npm run build
	@core=`cat web/dist/assets/app-*.js | wc -c`; \
	total=`cat web/dist/assets/*.js | wc -c`; \
	css=`cat web/dist/assets/*.css | wc -c`; \
	echo "page: core $$core bytes of 786432, total $$total bytes of 1835008, stylesheet $$css bytes of 98304"; \
	test $$core -lt 786432 && test $$total -lt 1835008 && test $$css -lt 98304

# The whole suite; passes when nothing fails outside tests/known-failures.txt.
test:
	@tools/run-tests.sh

# The same, and a test that would skip for a missing models root fails instead.
test-strict:
	@TACHIBANA_REQUIRE_ROOT=1 tools/run-tests.sh

verify: release
	target/release/tachibana verify

bench: release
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
