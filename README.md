# Ollama for CUDA 10.2

Build Ollama v0.40.16 and the b12177 llama.cpp runner from this directory. Both image targets support text and image requests through the Ollama API. The default `native` target uses the Kepler ggml backend, which can keep supported graph regions and KV buffers on the GPU. The `bridge` target uses the CUDA matrix bridge for eligible vision and text matrix products. Hardware qualification covers Linux x86-64, compute capability 3.0 and NVIDIA driver 470.256.02.

```text
Ollama client -> Ollama HTTP API -> llama.cpp text runner + vision projector
                                        |
                                bridge or native ggml backend
                                        |
                                CUDA 10.2 -> NVIDIA GPU
```

## Build and run

Install Docker with Compose and configure the host GPU for CDI. Run these commands from the repository root with Docker access. The build downloads pinned dependencies. The standalone Compose service binds to loopback and mounts its model volume at /root/.ollama.

```sh
./build.sh                 # ollama-cuda:latest and ollama-cuda:native
./build.sh bridge          # ollama-cuda:bridge
docker compose up -d ollama
```

Set OLLAMA_PORT to a free host port before starting a separate instance. The default is 11434. Set NVIDIA_CDI_DEVICE to the CDI selector for your card. The default build and `./build.sh native` both tag the same image as `ollama-cuda:latest` and `ollama-cuda:native`. Compose uses `ollama-cuda:latest` by default. To serve the bridge build, use `OLLAMA_CUDA_BACKEND=bridge OLLAMA_CUDA_DEFAULT_TAG=bridge docker compose up -d ollama`. Set `OLLAMA_CUDA_IMAGE` to override it. Compose also accepts `OLLAMA_LEGACY_IMAGE` as a fallback override. The previous text adapter's LEGACY_CUDA_GPU_LAYERS setting applies only to the older runner. The native backend uses the new runner's memory-aware placement. The bridge uses a staged matrix budget and persistent weight cache. Both targets compile for sm_30.

Plain `docker build` also selects the native target. To assign both tags directly, run `docker build -t ollama-cuda:latest -t ollama-cuda:native .`

## Source layout

- `backends/kepler/common/` contains kernels and llama.cpp patches used by both image targets.
- `backends/kepler/ggml/` contains the Kepler ggml backend source and its llama.cpp and Ollama patches.
- `tests/` contains the container API and GPU offload regression checks. `validation/` contains the hardware qualification workflow, including the device probes and reference generator in `validation/native/device/`.

## Native validation

```sh
id=$(sudo -n docker image inspect --format '{{.Id}}' ollama-cuda:native)
```

The standalone service defaults to context 4096, as used for the GLM-OCR qualification. Keep an explicit OLLAMA_CONTEXT_LENGTH setting to select another context. The hardware results in validation/QUALIFICATION.md apply to the earlier frozen image. Rebuild and test the selected root target before deploying it. Historical text-only measurements are in [the earlier validation report](docs/legacy-text-validation.md).

Use a new directory for each test run. The device suite checks model-cache operations against a separate CPU reference, runs connected GPU graphs, injects allocation failures, and checks cleanup. It does not test subtitle fidelity.

```sh
out=$(mktemp -d)
curl -fL --retry 2 -o "$out/stories.gguf" \
  https://huggingface.co/ggml-org/models-moved/resolve/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories15M-q4_0.gguf
printf '%s  %s\n' 66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739 "$out/stories.gguf" | sha256sum -c -
bash validation/check-discovery.sh "$id" "$out/discovery.log"
bash validation/check-suite.sh "$id" "$out/stories.gguf" "$out/device"
```

See [qualification results](validation/QUALIFICATION.md) for the full-runner and production-prompt results. The deployment-specific tests require local model manifests, subtitle captures and prompts. The source export excludes these inputs. Upstream notices accompany the components they cover. The project owner has left the license for the project's own source undecided.

Run the numerical contracts separately after the device suite generates its expanded reference file.

```sh
bash validation/check-contracts.sh "$id" "$out/stories.gguf" "$out/device/reference-f32.gguf" "$out/contracts"
```

Inspect the three entries in `contracts/status` and their per-contract reports. A packed CPU invariant can fail even when the CUDA-to-CPU comparisons pass. The status file records the raw test exit and the independent contract grade. The script returns failure if a required contract fails. The export includes no trained weights.

The native image normally consumes FP32 activations. For the packed-CPU comparison on the reference host, set both `KEPLER_Q8_ACTIVATIONS=1` and `KEPLER_CPU_KV_ROUNDING=1` in the candidate container. This selects the pinned AVX small-row projection order, FP32 activation handling for eligible large BLAS matrices, and the tested KV rounding behavior. The policy was tested with the pinned CPU library and processor capabilities. A different CPU backend can make different dispatch decisions. These variables apply to the ggml plugin. They do not select the bridge.

Set `KEPLER_STRICT_PREFIX` to the name prefix of an actual compute node to reject host placement in that region before a split modifies KV. Confirm the named nodes appear in the request trace and that the native backend reports successful completions. Matching no nodes proves nothing. Full-device allocation can be refused by the shared VRAM policy.

### Shift invariance and decode cost

The original packed CPU path remains the reference for the 2.5% compatibility gate. The independent 0.5% shift gate applies only to explicit FP32 decode. The harness records raw failures from the original mode alongside the qualification outcomes. Use the same settings before and after shifting each sequence.

```sh
mkdir "$out/shifts"
bash validation/check-shifts.sh "$id" "$out/stories.gguf" "$out/shifts" shift-grid
python3 validation/report-shift-grid.py "$out/shifts"
bash validation/check-shifts.sh "$id" "$out/stories.gguf" "$out/shifts" decode-cost
python3 validation/report-shift-grid.py "$out/shifts" --cost
```

For the strict CPU shift profile, the pinned BLAS backend uses `LLAMA_KEPLER_EXPERIMENTAL_DECODE=1` to expand eligible packed weights for one-row FP32 matrix products. For the strict native CUDA profile, set that same flag together with `KEPLER_DEVICE_BLAS=1`, `KEPLER_Q8_ACTIVATIONS=1` and `KEPLER_CPU_KV_ROUNDING=1`. CUDA keeps the packed reference projection policy for small batches and uses FP32 activations for eligible decode projections. Both profiles keep the same packed GGUF and default KV storage. The diagnostics verify CPU single-row BLAS placement and completed native FP32 decode projections. The cost runs disable scheduler tracing and use seven warmed samples of 32 serial decode steps after one warmup. Each timed step includes consumption of the output logits. These measurements describe this fixture and exclude model loading.

## Acknowledgments

Thanks to theIvanR for documenting llama.cpp compatibility work on older NVIDIA GPUs. That README was the starting point for this project's CUDA 10.2 adaptation. [theIvanR/llama-on-legacy-gpu](https://github.com/theIvanR/llama-on-legacy-gpu)
