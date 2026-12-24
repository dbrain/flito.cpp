#!/usr/bin/env bash
# Build and run inside flito-dev:builder, so that the host needs only Docker and the NVIDIA Container Toolkit.
# FLITO_GPU picks the card, by number or UUID from nvidia-smi -L; FLITO_HANDOFF a folder to see as /handoff.
#   ./dev.sh image            build the image
#   ./dev.sh build            configure + build into ./build
#   ./dev.sh run CMD ...      run a command in the image with the GPU, e.g. ./dev.sh run build/flito-mesh --help
set -euo pipefail
cd "$(dirname "$0")"
IMG=flito-dev:builder
run() {
  docker run --rm --pid=host --gpus "device=${FLITO_GPU:-0}" --user "$(id -u):$(id -g)" \
    -v "$PWD:$PWD" ${FLITO_HANDOFF:+-v "$FLITO_HANDOFF:/handoff:ro"} -v "$PWD/build/.ccache:/ccache" -w "$PWD" "$IMG" "$@"
}
case "${1:-}" in
  image) docker build -t "$IMG" -f docker/Dockerfile.dev docker ;;
  build) mkdir -p build/.ccache
         run bash -c 'cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache >build/configure.log 2>&1 || { tail -40 build/configure.log; exit 1; }
                      ninja -C build flito-cli flito-server flito-mesh flito-check flito-rig-check flito-motion-check flito-matte-check flito-draw flito-parts flito-quantize npy-compare' ;;
  run)   shift; mkdir -p build/.ccache; run "$@" ;;
  *)     sed -n '2,6p' "$0"; exit 2 ;;
esac
