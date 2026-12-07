#!/bin/sh
# Regenerates tests/fixtures/lora/*.lnlr.delta.txt from the real lain_lora.c.
#   tools/gen_lora_c_fixture.sh <path to Lain-Language-Model/src>
set -eu
[ $# -eq 1 ] || { echo "usage: $0 <Lain-Language-Model/src>" >&2; exit 2; }
here=$(cd "$(dirname "$0")/.." && pwd)
# the harness binary is built inside the crate (target/ is ignored), nowhere else
mkdir -p "$here/target"
tmp=$(mktemp -d "$here/target/lora-harness.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
cc -std=c99 -O1 -Wall -I"$1" "$here/tools/lora_harness.c" "$1/lain_lora.c" -lm -o "$tmp/harness"
for f in "$here"/tests/fixtures/lora/*.lnlr; do
    "$tmp/harness" "$f" > "$f.delta.txt"
    echo "$(basename "$f"): $(wc -l < "$f.delta.txt") lines"
done
