#!/usr/bin/env bash
set -euo pipefail
id=${1:?pass an immutable image ID}
out=${2:?new log path}
[[ $id =~ ^sha256:[a-f0-9]{64}$ && ! -e $out ]] || exit 2
# No ports, models or mounts. The daemon probes the device during startup.
c=$(sudo -n docker run --pull never -d --network none --device nvidia.com/gpu=0 --cpus=1 \
    --memory=512m --memory-swap=512m -e OLLAMA_DEBUG=1 --entrypoint /usr/bin/timeout \
    "$id" -k 3 35 /usr/bin/ollama serve)
trap 'sudo -n docker stop -t 2 "$c" >/dev/null; sudo -n docker rm "$c" >/dev/null' EXIT
for ((i=0; i<25; i++)); do
    sudo -n docker logs "$c" > "$out" 2>&1
    if grep 'msg="inference compute"' "$out" | grep 'library=CUDA' | grep -Eq 'compute="?3\.0'; then
        grep 'msg="inference compute"' "$out" | grep 'library=CUDA'
        exit 0
    fi
    sleep 1
done
echo "Ollama did not register CUDA compute capability 3.0. See the discovery log." >&2
exit 1
