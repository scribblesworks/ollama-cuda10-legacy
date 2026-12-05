#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if (( $# > 1 )); then echo "Usage: ./build.sh [bridge|native]" >&2; exit 2; fi
if (( $# )); then
    case "$1" in
        bridge) export OLLAMA_CUDA_BACKEND=bridge ;;
        native) export OLLAMA_CUDA_BACKEND=native OLLAMA_CUDA_IMAGE="${OLLAMA_CUDA_IMAGE:-ollama-cuda:native}" ;;
        *) echo "Usage: ./build.sh [bridge|native]" >&2; exit 2 ;;
    esac
fi
sha256sum --quiet -c inputs.sha256
docker compose build ollama
