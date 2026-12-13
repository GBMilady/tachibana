#!/usr/bin/env bash
# Prune stale Rust debug build artifacts while keeping `target/release` intact.
# Usage:
#   tools/clean-debug.sh            # prune stale incremental sessions, old hash dirs, and orphaned *.rcgu.o
#   tools/clean-debug.sh --all      # remove target/debug and target/tmp completely (preserves target/release)
#   tools/clean-debug.sh --dry-run  # report reclaimable space without deleting anything
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DBG="$ROOT/target/debug"
TMP="$ROOT/target/tmp"

MODE="prune"
DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --all) MODE="all" ;;
    --dry-run|-n) DRY_RUN=1 ;;
    -h|--help)
      sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

size_human() {
  if [ -d "$1" ]; then
    du -sh "$1" 2>/dev/null | awk '{print $1}'
  else
    echo "0B"
  fi
}

echo "Before: target/debug=$(size_human "$DBG")  target/release=$(size_human "$ROOT/target/release")"

if [ ! -d "$DBG" ]; then
  echo "Nothing to clean (target/debug does not exist)."
  exit 0
fi

if [ "$MODE" = "all" ]; then
  if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] would remove $DBG ($(size_human "$DBG")) and $TMP ($(size_human "$TMP"))"
    exit 0
  fi
  rm -rf "$DBG" "$TMP"
  echo "After:  target/debug=0B  target/release=$(size_human "$ROOT/target/release")"
  exit 0
fi

python3 - "$DBG" "$DRY_RUN" <<'PY'
import os, shutil, sys, time
from pathlib import Path

dbg = Path(sys.argv[1])
dry = sys.argv[2] == "1"
now = time.time()
removed_dirs = 0
removed_files = 0
reclaimed_approx = 0

def dir_bytes(p: Path) -> int:
    total = 0
    for dp, _, fns in os.walk(p):
        for fn in fns:
            fp = os.path.join(dp, fn)
            try:
                if not os.path.islink(fp):
                    total += os.lstat(fp).st_blocks * 512
            except OSError:
                pass
    return total

# 1. Prune superseded incremental sessions (keep only the single newest session per crate)
inc = dbg / "incremental"
if inc.is_dir():
    by_crate = {}
    for d in inc.iterdir():
        if d.is_dir():
            crate = d.name.rsplit("-", 1)[0]
            by_crate.setdefault(crate, []).append((d.stat().st_mtime, d))
    for crate, items in by_crate.items():
        items.sort(reverse=True)
        for _, stale in items[1:]:
            reclaimed_approx += dir_bytes(stale)
            removed_dirs += 1
            if not dry:
                shutil.rmtree(stale, ignore_errors=True)

# 2. Prune superseded build/<crate>/<hash> directories (keep newest hash per artifact stem)
bld = dbg / "build"
if bld.is_dir():
    for crate_dir in bld.iterdir():
        if not crate_dir.is_dir():
            continue
        by_stem = {}
        for h in crate_dir.iterdir():
            if not h.is_dir():
                continue
            out = h / "out"
            names = [x.name for x in out.iterdir()] if out.is_dir() else []
            stems = tuple(sorted(set(
                n.rsplit("-", 1)[0] for n in names
                if not n.endswith((".d", ".dSYM", ".rcgu.o"))
            )))
            if not stems:
                continue
            by_stem.setdefault(stems, []).append((h.stat().st_mtime, h))
        for stems, items in by_stem.items():
            items.sort(reverse=True)
            for _, stale in items[1:]:
                reclaimed_approx += dir_bytes(stale)
                removed_dirs += 1
                if not dry:
                    shutil.rmtree(stale, ignore_errors=True)

# 3. Remove orphaned *.rcgu.o codegen objects older than 1 hour in build/*/out
if bld.is_dir():
    for dp, _, fns in os.walk(bld):
        for fn in fns:
            if not fn.endswith(".rcgu.o"):
                continue
            fp = os.path.join(dp, fn)
            try:
                st = os.lstat(fp)
            except OSError:
                continue
            if now - st.st_mtime > 3600:
                reclaimed_approx += st.st_blocks * 512
                removed_files += 1
                if not dry:
                    try:
                        os.unlink(fp)
                    except OSError:
                        pass

prefix = "[dry-run] would prune" if dry else "Pruned"
gib = reclaimed_approx / (1024 ** 3)
print(f"{prefix} {removed_dirs} stale dirs and {removed_files} orphaned .rcgu.o files (~{gib:.2f} GiB apparent)")
PY

echo "After:  target/debug=$(size_human "$DBG")  target/release=$(size_human "$ROOT/target/release")"
