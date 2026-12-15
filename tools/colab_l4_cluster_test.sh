#!/usr/bin/env bash
# Alt-platform (x86_64 Linux + AVX2+FMA + NVIDIA L4 CUDA cuBLAS) verification,
# benchmark/stress gauntlet, and optional live Tachibana cluster peer launcher.
#
# Usage on a Google Colab L4 (or any Linux NVIDIA GPU host):
#   bash tools/colab_l4_cluster_test.sh                  # Run full verify + bench + stress
#   bash tools/colab_l4_cluster_test.sh --serve-cluster  # Also start `tachibana serve` + HTTPS tunnel
set -euo pipefail

SERVE_CLUSTER=0
for arg in "$@"; do
  case "$arg" in
    --serve-cluster) SERVE_CLUSTER=1 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

echo "========================================================================="
echo "  TACHIBANA ALT-PLATFORM (LINUX x86_64 + NVIDIA CUDA) & CLUSTER SUITE"
echo "========================================================================="
uname -a
echo "CPU flags: $(grep -m1 -oE 'avx512f|avx2|fma|neon' /proc/cpuinfo 2>/dev/null | sort -u | tr '\n' ' ' || echo 'unknown')"
HAS_GPU=0
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
  HAS_GPU=1
else
  echo "WARNING: nvidia-smi not found (running CPU-only x86_64 verification)"
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo ">>> Installing Rust toolchain via rustup..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi
export PATH="$HOME/.cargo/bin:$PATH"
rustup target add wasm32-unknown-unknown >/dev/null 2>&1 || true

# Ensure Colab's CUDA shared libs are visible to dlopen
if [ -d /usr/local/cuda/lib64 ]; then
  export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
fi

echo ""
echo ">>> [1/5] wasm32-unknown-unknown portability gate"
cargo check -p tachibana-core --target wasm32-unknown-unknown --no-default-features

echo ""
echo ">>> [2/5] tachibana-core unit tests (--no-default-features)"
cargo test -p tachibana-core --no-default-features

echo ""
echo ">>> [3/5] Phase 1-5 integration tests WITH live zero-SDK dlopen CUDA cuBLAS"
if [ "$HAS_GPU" -eq 1 ]; then
  export TACHIBANA_REQUIRE_CUDA=1
fi
cargo test --features gpu-cuda \
  --test core_phase1 --test core_phase2 --test core_phase3 --test core_phase4 --test core_phase5 \
  -- --nocapture

echo ""
echo ">>> [4/5] External PyTorch + HF transformers + HF tokenizers oracle"
cargo test --test external_oracle -- --nocapture

echo ""
echo ">>> [5/5] Release AVX2+FMA vs NVIDIA CUDA cuBLAS benchmark & stress gauntlet"
cargo run -p tachibana-core --release --features gpu-cuda --example bench_stress

echo ""
echo "ALL LINUX x86_64 + CUDA VERIFICATION & STRESS SUITES PASSED!"

if [ "$SERVE_CLUSTER" -eq 1 ]; then
  GPU_TAG="gpu"
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_RAW=$({ nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true; } | head -n1)
    GPU_NAME_LC=$(printf '%s' "$GPU_RAW" | tr '[:upper:]' '[:lower:]')
    case "$GPU_NAME_LC" in
      *h100*) GPU_TAG="h100" ;;
      *a100*) GPU_TAG="a100" ;;
      *l4*)   GPU_TAG="l4" ;;
      *t4*)   GPU_TAG="t4" ;;
      *g4*)   GPU_TAG="g4" ;;
      *)      GPU_TAG="gpu" ;;
    esac
  fi

  echo ""
  echo "========================================================================="
  echo "  LAUNCHING TACHIBANA CLUSTER PEER (colab-$GPU_TAG) + CLOUDFLARE HTTPS TUNNEL"
  echo "========================================================================="
  cargo build --release --features gpu-cuda --bin tachibana
  if ! command -v openssl >/dev/null 2>&1; then
    echo "ERROR: openssl is required to generate a strong random admin password before opening a public tunnel." >&2
    exit 1
  fi
  WORK_DIR="${TMPDIR:-/tmp}/tachibana-colab-$GPU_TAG"
  DATA_DIR="$WORK_DIR/data"
  AUTH_FILE="$WORK_DIR/auth.json"
  rm -rf "$WORK_DIR" && mkdir -p "$DATA_DIR"
  chmod 700 "$WORK_DIR"

  ADMIN_PASS="colab-$GPU_TAG-$(openssl rand -hex 16)"
  ./target/release/tachibana auth init \
    --auth-file "$AUTH_FILE" \
    --admin-user admin \
    --admin-password "$ADMIN_PASS"

  PEER_KEY_JSON=$(./target/release/tachibana auth key create \
    --auth-file "$AUTH_FILE" \
    --label "colab-$GPU_TAG-peer" \
    --role operator --json 2>/dev/null || ./target/release/tachibana auth key create --auth-file "$AUTH_FILE" --label "colab-$GPU_TAG-peer" --role operator)
  echo "Minted peer key output:"
  echo "$PEER_KEY_JSON"

  ./target/release/tachibana serve \
    --bind 127.0.0.1:7164 \
    --trust-proxy \
    --node-name "colab-$GPU_TAG" \
    --node-tag x86_64 \
    --node-tag cuda \
    --node-tag "$GPU_TAG" \
    --data-dir "$DATA_DIR" \
    --auth-file "$AUTH_FILE" \
    >"$WORK_DIR/serve.log" 2>&1 &
  SERVE_PID=$!
  trap 'kill $SERVE_PID 2>/dev/null || true' EXIT

  sleep 2
  curl -fsS http://127.0.0.1:7164/healthz && echo ""
  curl -fsS http://127.0.0.1:7164/api/v1/info && echo ""

  if ! command -v cloudflared >/dev/null 2>&1; then
    echo ">>> Downloading cloudflared for zero-signup HTTPS quick tunnel..."
    curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /tmp/cloudflared
    chmod +x /tmp/cloudflared
    CF=/tmp/cloudflared
  else
    CF=cloudflared
  fi

  echo ">>> Starting HTTPS tunnel to http://127.0.0.1:7164 (Ctrl+C to stop)..."
  echo "    Connect from your Mac with:"
  echo "      export TACHIBANA_URL=<printed https://*.trycloudflare.com URL>"
  echo "      export TACHIBANA_TOKEN=<printed tch_... token>"
  echo "      tachibana --connect \"\$TACHIBANA_URL\" --token \"\$TACHIBANA_TOKEN\" models"
  "$CF" tunnel --url http://127.0.0.1:7164
fi
