#!/usr/bin/env bash
# Qualify each backend separately and keep diagnostic failures in the log.
set -euo pipefail
candidate=${1:?pass an immutable candidate image ID}
fixture=$(realpath "${2:?pass the Q4_0 cache fixture}")
parent=$(realpath "${3:?pass an existing evidence directory}")
group=${4:-shift-grid}
[[ $candidate =~ ^sha256:[0-9a-f]{64}$ && -d "$parent" ]]
[[ "$group" == shift-grid || "$group" == decode-cost ]]
[[ $(sha256sum "$fixture" | cut -d' ' -f1) == 66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739 ]]
failed=0
for backend in cpu native; do
    for policy in 0 1; do
        device=(-e GGML_SCHED_DEBUG=2)
        if [[ "$backend" == native ]]; then
            device=(--device nvidia.com/gpu=0 -e KEPLER_DEVICE_BLAS=1 -e KEPLER_Q8_ACTIVATIONS=1 -e KEPLER_CPU_KV_ROUNDING=1)
        fi
        probe=shift-grid
        label="shift-$backend-$policy"
        if [[ "$group" == decode-cost ]]; then
            probe=decode-cost
            label="cost-$backend-$policy"
            if [[ "$backend" == cpu ]]; then device=(); fi
        fi
        [[ ! -e "$parent/$label.log" ]] || { echo "Evidence already exists: $label" >&2; exit 2; }
        rc=0
        sudo -n docker run --rm --pull never --network none --cpus=1 --memory=768m --memory-swap=768m \
            -w /usr/lib/ollama -e LD_LIBRARY_PATH=/usr/lib/ollama:/opt/cuda10-vision -e KEPLER_REPORT_ALL_LOGITS=1 \
            -e LLAMA_KEPLER_TEXT_LIBRARY= -e LLAMA_KEPLER_VISION_LIBRARY= \
            -e LLAMA_KEPLER_EXPERIMENTAL_DECODE="$policy" "${device[@]}" -v "$fixture:/packed.gguf:ro" \
            --entrypoint /usr/bin/stdbuf "$candidate" -oL /usr/bin/timeout -k 4 240 /opt/tests/check-cache \
            /packed.gguf "--$probe-$backend" 2>&1 | awk '
                /^node #/ {if ($0 ~ /MUL_MAT\): +Qcur-0 +\( *1K\)/ && !seen[$0]++) print; next}
                /shift-case |^grid |decode-cost |numerical gate failed|Kepler completed FP32 decode projections|terminate called|what\(\):/ {print}
            ' > "$parent/$label.log" || rc=$?
        echo "$label raw=$rc" >> "$parent/status"
        if [[ "$group" == decode-cost ]]; then
            if ((rc)) || [[ $(grep -c 'warmup=0 tokens=32' "$parent/$label.log") != 7 ]]; then failed=1; fi
            continue
        fi
        if [[ $(grep -c '^shift-case ' "$parent/$label.log") != 24 ||
              $(grep -c 'warmup=0 tokens=32' "$parent/$label.log") != 3 ]]; then failed=1; fi
        if [[ "$policy" == 1 ]]; then
            if ((rc)); then failed=1; fi
            if [[ "$backend" == native ]]; then grep -q 'completed FP32 decode projections=[1-9]' "$parent/$label.log" || failed=1; fi
            if [[ "$backend" == cpu ]]; then grep -Eq 'MUL_MAT\): +Qcur-0 +\( *1K\) \[ *BLAS +\]' "$parent/$label.log" || failed=1; fi
        elif ((rc>1)); then failed=1; fi
    done
done
exit "$failed"
