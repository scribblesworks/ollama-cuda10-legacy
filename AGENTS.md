# Repository instructions

If `AGENTS.local.md` exists at the repository root, read it before starting work. It records local overrides and environment details, such as GPU selectors and validation hosts. Git and Docker both exclude it. Keep credentials out of both instruction files.

## Build and compatibility

- This repository builds Ollama and its pinned llama.cpp runner for CUDA 10.2 and compute capability 3.0 (`sm_30`). Keep both image targets compatible with that toolchain.
- Start with `README.md`, `build.sh`, `compose.yaml`, and `Dockerfile`. The root Compose file defines the standalone service.
- The Dockerfile applies patches to pinned upstream source. Check the patch order and the build stage that consumes a file before changing it. Both targets use the kernels and llama.cpp patches under `backends/kepler/common/`. The `native` target adds the Kepler ggml source and patches under `backends/kepler/ggml/`.
- Keep dependency pins and checksums in sync. If you change a file listed in `inputs.sha256`, update its entry and run `sha256sum --quiet -c inputs.sha256`.
- Preserve both backend paths. Use `./build.sh bridge` for the bridge and `./build.sh native` for the native image.

## Validation

- Run syntax checks for changed scripts, verify the input checksums, and use `docker compose config --quiet` for Compose changes when Docker Compose is available.
- Run `bash tests/test-container.sh` for native text offload changes on a host with Docker, NVIDIA CDI, and a supported GPU. The test starts a temporary container, downloads models, and checks the API and GPU offload.
- For native placement, cache, or numerical changes, use the relevant `validation/` scripts with the candidate image ID and a fresh output directory. The device probes and reference generator are under `validation/native/device/`. Follow the fixture and command instructions in `README.md`.
- Treat `validation/QUALIFICATION.md` as evidence for the image it describes. Report which checks ran against the candidate and which were unavailable.
- Use an isolated test container and a free loopback port. Get approval before changing a live deployment.
