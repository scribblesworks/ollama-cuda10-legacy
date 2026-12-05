#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if (( $# > 1 )); then echo "Usage: ./build.sh [bridge|native]" >&2; exit 2; fi
if (( $# )); then
    case "$1" in
        bridge|native) export OLLAMA_CUDA_BACKEND="$1" ;;
        *) echo "Usage: ./build.sh [bridge|native]" >&2; exit 2 ;;
    esac
fi
case "${OLLAMA_CUDA_BACKEND:-native}" in
    bridge) export OLLAMA_CUDA_DEFAULT_TAG=bridge ;;
    native) export OLLAMA_CUDA_DEFAULT_TAG=latest ;;
esac
sha256sum --quiet -c inputs.sha256
docker compose build ollama
