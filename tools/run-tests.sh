#!/bin/sh
# Run the whole suite and compare what failed with tests/known-failures.txt.
#   exit 0: every failure is a known one (they are listed, and so is a known one that passed)
#   exit 1: a test failed that is not on the list, or the build did not finish
# Extra arguments go to `cargo test` (for example `-- --nocapture`).
set -u
cd "$(dirname "$0")/.." || exit 1
tmp=$(mktemp -d) || exit 1
trap 'rm -rf "$tmp"' EXIT

cargo test --no-fail-fast "$@" >"$tmp/log" 2>&1
if grep -qE '^error(\[E[0-9]+\])?: (could not compile|aborting)|^error\[E[0-9]+\]' "$tmp/log" || ! grep -q '^test result' "$tmp/log"; then
    tail -40 "$tmp/log"
    echo "tachibana: the test build did not finish"
    exit 1
fi

sed -nE 's/^test (.*) \.\.\. FAILED$/\1/p' "$tmp/log" | sort -u >"$tmp/failed"
grep -vE '^[[:space:]]*(#|$)' tests/known-failures.txt | awk '{print $1}' | sort -u >"$tmp/known"
comm -23 "$tmp/failed" "$tmp/known" >"$tmp/new"
comm -12 "$tmp/failed" "$tmp/known" >"$tmp/expected"
comm -13 "$tmp/failed" "$tmp/known" >"$tmp/fixed"

awk '/^test result/ { p += $4; f += $6; i += $8; n++ } END { printf "tachibana: %d test binaries, %d passed, %d failed, %d ignored\n", n, p, f, i }' "$tmp/log"
skips=$(grep -c 'SKIP(' "$tmp/log")
[ "$skips" -gt 0 ] && echo "tachibana: $skips SKIP lines (run with -- --nocapture to see every one)"
[ -s "$tmp/expected" ] && sed 's/^/  known failure: /' "$tmp/expected"
[ -s "$tmp/fixed" ] && sed 's/^/  listed as known but did not fail (not run, or fixed): /' "$tmp/fixed"
if [ -s "$tmp/new" ]; then
    sed 's/^/  FAILED: /' "$tmp/new"
    echo "tachibana: failures that are not in tests/known-failures.txt"
    exit 1
fi
echo "tachibana: no failure outside tests/known-failures.txt"
