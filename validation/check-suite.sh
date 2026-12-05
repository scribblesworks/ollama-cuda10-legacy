#!/usr/bin/env bash
# Run only the device and model-cache tests. This needs no model server or worker.
set -euo pipefail
image=${1:?pass an immutable candidate image ID}
model=$(realpath "${2:?path to the Q4_0 cache fixture}")
out=${3:?new evidence directory}
[[ $image =~ ^sha256:[a-f0-9]{64}$ ]] && [[ -f "$model" ]] || exit 2
[[ $(sha256sum "$model" | cut -d' ' -f1) == 66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739 ]]
mkdir "$out"
out=$(realpath "$out")
printf '%s\n' "$image" > "$out/image"
common=(--rm --pull never --memory=768m --memory-swap=768m --cpus=1 --user "$(id -u):$(id -g)"
        -w /usr/lib/ollama -e LD_LIBRARY_PATH=/usr/lib/ollama:/opt/cuda10-vision
        -v "$model:/input.gguf:ro" -v "$out:/evidence" --entrypoint /usr/bin/timeout)
sudo -n docker run "${common[@]}" "$image" 120 /opt/tests/make-cache-reference /input.gguf /evidence/reference-f32.gguf > "$out/reference.log" 2>&1
sha256sum "$out/reference-f32.gguf" > "$out/reference.sha256"
gpu=(--device nvidia.com/gpu=0 -e KEPLER_DEVICE_METRICS=1)
sudo -n docker run "${common[@]}" "${gpu[@]}" "$image" -k 3 120 /opt/tests/check-recurrent > "$out/recurrent.log" 2>&1
sudo -n docker run "${common[@]}" "${gpu[@]}" -e KEPLER_TEST_WORKSPACE_RETRY=1 -e KEPLER_DEVICE_BLAS=1 \
    "$image" -k 3 120 /opt/tests/check-native > "$out/workspace-retry.log" 2>&1
grep -q 'matmul=1 attention=0 direct-kernel selections=1' "$out/workspace-retry.log"
if grep -q 'device buffer refused' "$out/workspace-retry.log"; then exit 1; fi
for mode in 0 1; do
    sudo -n docker run "${common[@]}" "${gpu[@]}" -e KEPLER_DEVICE_BLAS="$mode" \
        "$image" -k 3 120 /opt/tests/check-native > "$out/graph-$mode.log" 2>&1
done
sudo -n docker run "${common[@]}" "${gpu[@]}" -e KEPLER_DEVICE_BLAS=1 -e KEPLER_Q8_ACTIVATIONS=1 \
    "$image" -k 3 120 /opt/tests/check-native > "$out/graph-q8-activations.log" 2>&1
sudo -n docker run "${common[@]}" "${gpu[@]}" -e KEPLER_DEVICE_BLAS=1 -e KEPLER_Q8_ACTIVATIONS=1 \
    -e KEPLER_CPU_KV_ROUNDING=1 "$image" -k 3 120 /opt/tests/check-native > "$out/graph-packed-reference.log" 2>&1
sudo -n docker run "${common[@]}" "${gpu[@]}" -e KEPLER_DEVICE_BLAS=1 "$image" -k 3 180 \
    /opt/tests/check-cache /input.gguf /evidence/reference-f32.gguf > "$out/cache-oracle.log" 2>&1
sudo -n docker run "${common[@]}" "${gpu[@]}" -e KEPLER_DEVICE_BLAS=1 "$image" -k 3 300 \
    /opt/tests/check-stability /input.gguf > "$out/stability.log" 2>&1
sudo -n docker run "${common[@]}" "${gpu[@]}" -e KEPLER_TEST_ALLOCATOR=1 -e LD_PRELOAD=/opt/tests/alloc-race.so \
    "$image" -k 3 120 /opt/tests/check-native > "$out/alloc-race.log" 2>&1
grep -q 'actual cudaMalloc refusal followed by successful graph and exact KV' "$out/alloc-race.log"
grep -q 'cycles=256 ' "$out/stability.log"
grep -q 'stability-released: buffers=0 ' "$out/stability.log"
