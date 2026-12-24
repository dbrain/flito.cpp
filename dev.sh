#!/usr/bin/env bash
# Build and run inside flito-dev:builder (the host has no cuBLAS). Always on the RTX 3060.
#   ./dev.sh image            build the image
#   ./dev.sh build            configure + build into ./build
#   ./dev.sh run CMD ...      run a command in the image with the GPU, e.g. ./dev.sh run build/flito-mesh --help
set -euo pipefail
cd "$(dirname "$0")"
IMG=flito-dev:builder
HANDOFF="${FLITO_HANDOFF:-/home/dbrain/handoffs/docker/flito}"
run() {
  local gpu
  gpu="$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '$1 ~ /RTX 3060$/ && !n++ {print $2}')"
  [ -n "$gpu" ] || { echo "no RTX 3060 found" >&2; exit 1; }
  docker run --rm --pid=host --gpus "device=$gpu" -e CUDA_VISIBLE_DEVICES="$gpu" --user "$(id -u):$(id -g)" \
    -v "$PWD:$PWD" -v "$HANDOFF:/handoff:ro" -v "$PWD/build/.ccache:/ccache" -w "$PWD" "$IMG" "$@"
}
case "${1:-}" in
  image) docker build -t "$IMG" -f docker/Dockerfile.dev docker ;;
  build) mkdir -p build/.ccache
         run bash -c 'cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache >build/configure.log 2>&1 || { tail -40 build/configure.log; exit 1; }
                      ninja -C build flito-cli flito-server flito-mesh flito-check flito-rig-check flito-motion-check flito-matte-check flito-draw flito-parts flito-quantize npy-compare' ;;
  run)   shift; mkdir -p build/.ccache; run "$@" ;;
  *)     sed -n '2,6p' "$0"; exit 2 ;;
esac
