#!/bin/sh
# Regenerates tests/fixtures/agent/expected.txt from the real chat_memory.c.
#   tools/gen_agent_fixture.sh <path to SeriaLLM-Experiments-LaiN64/src/chat>
set -eu
[ $# -eq 1 ] || { echo "usage: $0 <SeriaLLM-Experiments-LaiN64/src/chat>" >&2; exit 2; }
here=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -std=c99 -O1 -Wall -I"$1" "$here/tools/agent_harness.c" "$1/chat_memory.c" -o "$tmp/harness"
"$tmp/harness" "$here/tests/fixtures/agent/script.txt" > "$here/tests/fixtures/agent/expected.txt"
wc -l "$here/tests/fixtures/agent/expected.txt"
