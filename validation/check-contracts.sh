#!/usr/bin/env bash
# Compare one pinned model on independently selected reference paths.
set -euo pipefail
image=${1:?pass the immutable native candidate image ID}
packed=$(realpath "${2:?pass the packed lifecycle fixture}")
expanded=$(realpath "${3:?pass its expanded CPU reference}")
out=${4:?pass a new evidence directory}
[[ $image =~ ^sha256:[0-9a-f]{64}$ ]]
[[ $(sha256sum "$packed" | cut -d' ' -f1) == 66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739 ]]
[[ $(sha256sum "$expanded" | cut -d' ' -f1) == dfd3b18eb661ad816d13dc88652b2fb3d5945745fe6e3669cdee51ee80ecb63f ]]
mkdir "$out"
out=$(realpath "$out")
sha256sum "$packed" "$expanded" > "$out/input-hashes"
echo "$image" > "$out/image"
failed=0
for contract in expanded packed packed-cpu; do
    gpu=(--device nvidia.com/gpu=0 -e KEPLER_DEVICE_BLAS=1)
    reference=()
    case "$contract" in
        expanded) reference=(/expanded.gguf);;
        packed) gpu+=(-e KEPLER_Q8_ACTIVATIONS=1 -e KEPLER_CPU_KV_ROUNDING=1);;
        packed-cpu) gpu=(); reference=(--cpu-control);;
    esac
    rc=0
    sudo -n docker run --rm --pull never --network none --cpus=1 --memory=768m --memory-swap=768m \
        -w /usr/lib/ollama -e LD_LIBRARY_PATH=/usr/lib/ollama:/opt/cuda10-vision \
        -e KEPLER_REPORT_ALL_LOGITS=1 -e KEPLER_TOKEN_AUDIT=1 "${gpu[@]}" \
        -v "$packed:/packed.gguf:ro" -v "$expanded:/expanded.gguf:ro" \
        --entrypoint /usr/bin/timeout "$image" -k 4 180 /opt/tests/check-cache \
        /packed.gguf "${reference[@]}" > "$out/token-$contract.log" 2>&1 || rc=$?
    grade=0
    grading=()
    if [[ "$contract" != expanded ]]; then grading=(--grade-packed); elif ((rc)); then grade=$rc; fi
    if ((rc>1)); then grade=$rc; fi
    python3 "$(dirname "$0")/report-token-contract.py" "${grading[@]}" "$out/token-$contract.log" \
        > "$out/metrics-$contract.json" || grade=1
    printf '%s raw=%d contract=%d\n' "$contract" "$rc" "$grade" | tee -a "$out/status"
    if ((grade)); then failed=1; fi
done
exit "$failed"
