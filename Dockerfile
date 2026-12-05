FROM golang:1.23.12-bookworm@sha256:167053a2bb901972bf2c1611f8f52c44d5fe7e762e5cab213708d82c421614db AS trust_roots
FROM ubuntu:18.04@sha256:152dc042452c496007f07ca9127571cb9c29697f42acbfad72324b2bb2e43c98 AS cuda10
COPY --from=trust_roots /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
RUN printf '%s\n' 'deb [check-valid-until=no] https://snapshot.ubuntu.com/ubuntu/20261201T000000Z/ bionic main universe' 'deb [check-valid-until=no] https://snapshot.ubuntu.com/ubuntu/20261201T000000Z/ bionic-updates main universe' 'deb [check-valid-until=no] https://snapshot.ubuntu.com/ubuntu/20261201T000000Z/ bionic-security main universe' > /etc/apt/sources.list
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl g++
WORKDIR /build
ARG CUDA_ARCH=30
RUN test "$CUDA_ARCH" = 30 || { echo "This build supports only CUDA_ARCH=30" >&2; exit 1; }
COPY cuda102.sha256 fetch-cuda102.sh ./
RUN ./fetch-cuda102.sh / && ln -s cuda-10.2 /usr/local/cuda
COPY backends/kepler/common/kernels/kepler-sgemm.cpp backends/kepler/common/kernels/kepler-attention.inc backends/kepler/common/kernels/kepler-attention-tiled.inc backends/kepler/common/kernels/kepler-kv-storage.inc backends/kepler/common/kernels/kepler-kv-mirror.inc ./
ARG KEPLER_EXPERIMENTAL_TILED=1
RUN mkdir /runtime \
    && /usr/local/cuda/bin/nvcc -x cu -arch=sm_30 -std=c++11 $([ "$KEPLER_EXPERIMENTAL_TILED" = 1 ] && echo -DLLAMA_KEPLER_EXPERIMENTAL_TILED || true) -O2 -Xcompiler=-fPIC -shared --cudart shared \
        kepler-sgemm.cpp -L/usr/local/cuda/lib64 -lcublas -lcudart -o /runtime/libkepler-vision.so \
    && cp -a /usr/local/cuda/lib64/libcudart.so.10.2* /usr/local/cuda/lib64/libcublas.so.10* \
        /usr/local/cuda/lib64/libcublasLt.so.10* /runtime/

FROM debian:13-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0 AS runner
COPY --from=trust_roots /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
RUN echo 'Acquire::https::CaInfo "/etc/ssl/certs/ca-certificates.crt";' > /etc/apt/apt.conf.d/99snapshot-ca
RUN rm -f /etc/apt/sources.list.d/debian.sources && printf '%s\n' 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/20261201T000000Z/ trixie main' 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/20261201T000000Z/ trixie-updates main' 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian-security/20261201T000000Z/ trixie-security main' > /etc/apt/sources.list
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates cmake g++ git libopenblas-dev make pkg-config python3
WORKDIR /build
ARG KEPLER_EXPERIMENTAL_TILED=1
ARG KEPLER_EXPERIMENTAL_QUERY_POLICY=0
COPY backends/kepler/common/patches/llama.cpp/b12177-vision-sgemm.patch backends/kepler/common/patches/llama.cpp/b12177-text-sgemm.patch backends/kepler/common/patches/llama.cpp/b12177-persistent-weights.patch backends/kepler/common/patches/llama.cpp/b12177-connected-attention.patch backends/kepler/common/patches/llama.cpp/b12177-tiled-attention.patch backends/kepler/common/patches/llama.cpp/b12177-runner-kv.patch backends/kepler/common/patches/llama.cpp/b12177-attention-query-policy.patch ./
RUN git clone --depth 1 --branch v0.40.16 https://github.com/ollama/ollama.git ollama \
    && test "$(git -C ollama rev-parse HEAD)" = d63b702609c4300a2ca07be2bdb0adb9834725e5 \
    && git clone --depth 1 --branch b12177 https://github.com/ggml-org/llama.cpp.git llama.cpp \
    && test "$(git -C llama.cpp rev-parse HEAD)" = 6c01da6278ab6c69ed67d9124806b50d2b299ba7 \
    && git -C llama.cpp apply /build/b12177-vision-sgemm.patch \
    && git -C llama.cpp apply /build/b12177-text-sgemm.patch \
    && git -C llama.cpp apply /build/b12177-persistent-weights.patch \
    && git -C llama.cpp apply /build/b12177-connected-attention.patch \
    && if [ "$KEPLER_EXPERIMENTAL_TILED" = 1 ]; then git -C llama.cpp apply /build/b12177-tiled-attention.patch /build/b12177-runner-kv.patch; fi \
    && if [ "$KEPLER_EXPERIMENTAL_TILED" = 1 ] && [ "$KEPLER_EXPERIMENTAL_QUERY_POLICY" = 1 ]; then git -C llama.cpp apply /build/b12177-attention-query-policy.patch; fi
ARG BUILD_JOBS=2
RUN cmake -S ollama/llama/server --preset cpu -B /build/output \
      -DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=/build/llama.cpp \
      -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS \
      -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_BMI2=OFF \
      -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
    && cmake --build /build/output --target llama-server -j "$BUILD_JOBS" \
    && cmake --install /build/output --prefix /runtime --component llama-server
COPY fetch-ollama.py ./
RUN python3 fetch-ollama.py /ollama

FROM debian:13-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0 AS runtime-base
COPY --from=trust_roots /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
RUN echo 'Acquire::https::CaInfo "/etc/ssl/certs/ca-certificates.crt";' > /etc/apt/apt.conf.d/99snapshot-ca
RUN rm -f /etc/apt/sources.list.d/debian.sources && printf '%s\n' 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/20261201T000000Z/ trixie main' 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/20261201T000000Z/ trixie-updates main' 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian-security/20261201T000000Z/ trixie-security main' > /etc/apt/sources.list
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates libgomp1 libopenblas0 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=cuda10 /runtime/ /opt/cuda10-vision/
COPY --from=runner /runtime/ /usr/
COPY --from=runner /ollama /usr/bin/ollama
COPY --from=runner /build/llama.cpp/LICENSE /usr/share/doc/ollama-cuda10/LICENSE.llama.cpp
COPY --from=runner /build/ollama/LICENSE /usr/share/doc/ollama-cuda10/LICENSE.ollama
COPY backends/kepler/THIRD-PARTY.md /usr/share/doc/ollama-cuda10/THIRD-PARTY.md
ENV OLLAMA_HOST=0.0.0.0:11434 OLLAMA_NO_CLOUD=1 OLLAMA_VULKAN=0 \
    OLLAMA_NUM_PARALLEL=1 LD_LIBRARY_PATH=/opt/cuda10-vision
ARG KEPLER_WEIGHT_CACHE_MIB=
ARG KEPLER_TEXT_LIBRARY=
ENV LLAMA_KEPLER_WEIGHT_CACHE_MIB=${KEPLER_WEIGHT_CACHE_MIB} \
    LLAMA_KEPLER_TEXT_LIBRARY=${KEPLER_TEXT_LIBRARY}
EXPOSE 11434
ENTRYPOINT ["/usr/bin/ollama"]
CMD ["serve"]

FROM cuda10 AS kepler-device-build
COPY backends/kepler/ggml/src/kepler-device.* /work/
RUN /usr/local/cuda/bin/nvcc -arch=sm_30 -O2 -std=c++11 -Xcompiler=-fPIC --cudart shared -shared /work/kepler-device.cu -lcublas -o /runtime/libkepler-device.so

FROM runner AS kepler-ggml-build
COPY backends/kepler/ggml/patches/llama.cpp/projector-placement.patch backends/kepler/ggml/patches/llama.cpp/strict-placement.patch backends/kepler/ggml/patches/llama.cpp/stage-metrics.patch backends/kepler/ggml/patches/llama.cpp/coverage.patch backends/kepler/ggml/patches/llama.cpp/discovery.patch backends/kepler/ggml/patches/llama.cpp/projector-fit.patch backends/kepler/ggml/patches/llama.cpp/projector-accounting.patch backends/kepler/ggml/patches/llama.cpp/rgb-normalize.patch /work/
RUN git -C llama.cpp apply /work/projector-placement.patch /work/strict-placement.patch /work/stage-metrics.patch && git -C llama.cpp apply /work/coverage.patch /work/discovery.patch /work/projector-fit.patch && git -C llama.cpp apply /work/projector-accounting.patch /work/rgb-normalize.patch \
    && cmake --build /build/output --target llama-server -j 2 && cp -L /build/output/bin/libllama-common.so /work/libllama-common-patched.so && cp -L /build/output/bin/libmtmd.so /work/libmtmd-patched.so && cp -L /build/output/bin/libggml-base.so /work/libggml-base-patched.so && cp -L /build/output/bin/libllama-server-impl.so /work/libllama-server-patched.so
COPY backends/kepler/ggml/src/kepler-backend.cpp backends/kepler/ggml/src/kepler-device.h /work/
COPY --from=kepler-device-build /runtime/libkepler-device.so /work/
RUN g++ -std=c++17 -O2 -fPIC -shared /work/kepler-backend.cpp -I/build/llama.cpp/ggml/src -I/build/llama.cpp/ggml/include -L/build/output/bin -L/runtime/lib/ollama -L/work -lggml-base -lkepler-device -o /work/libggml-kepler.so

COPY validation/native/device/check-native.cpp validation/native/device/check-cache.cpp /work/
RUN g++ -std=c++17 -O2 -I/build/llama.cpp/ggml/include /work/check-native.cpp -L/build/output/bin -Wl,-rpath-link,/build/output/bin -lggml -lggml-base -o /work/check-native \
    && g++ -std=c++17 -O2 -I/build/llama.cpp/include -I/build/llama.cpp/ggml/include /work/check-cache.cpp -L/build/output/bin -Wl,-rpath-link,/build/output/bin -lllama -lggml -lggml-base -o /work/check-cache

COPY validation/native/device/make-cache-reference.cpp validation/native/device/check-stability.cpp validation/native/device/check-recurrent.cpp validation/native/device/check-recurrent-cache.cpp /work/
RUN for tool in make-cache-reference check-stability check-recurrent check-recurrent-cache; do g++ -std=c++17 -O2 -I/build/llama.cpp/include -I/build/llama.cpp/ggml/include "/work/$tool.cpp" -L/build/output/bin -Wl,-rpath-link,/build/output/bin -lllama -lggml -lggml-base -o "/work/$tool" || exit 1; done
RUN cd /build/llama.cpp && mkdir -p /runtime-notices && find licenses vendor -type f \
    \( -iname '*license*' -o -iname 'notice*' -o -iname 'copying*' \) -exec cp --parents '{}' /runtime-notices/ \; \
    && cp --parents vendor/stb/stb_image.h /runtime-notices/

COPY validation/native/device/alloc-race.cpp /work/
RUN g++ -std=c++17 -O2 -fPIC -shared /work/alloc-race.cpp -ldl -o /work/alloc-race.so

FROM runner AS kepler-ollama-build
COPY backends/kepler/ggml/patches/ollama/ollama-projector.patch backends/kepler/ggml/patches/ollama/ollama-accounting.patch /build/
RUN git -C ollama apply /build/ollama-projector.patch && git -C ollama apply /build/ollama-accounting.patch
ADD --checksum=sha256:ccfe7ae822d2c2f41f4fe7c956199967a4dac22d0ee0d2b2bfdb440aab3b20c5 https://go.dev/dl/go1.26.10.linux-amd64.tar.gz /build/go.tar.gz
RUN tar -C /usr/local -xzf /build/go.tar.gz
WORKDIR /build/ollama
ENV PATH=/usr/local/go/bin:$PATH GOTOOLCHAIN=local GOFLAGS=-p=2
RUN --mount=type=cache,target=/root/go/pkg/mod --mount=type=cache,target=/root/.cache/go-build \
    go test ./llm -run 'Test(BoundedKeplerProjector|ShouldRetryMMProjCPUOffload|KeplerProjectorBufferAccounting|MemoryParsingWriterMemorySize)' \
    && go build -trimpath -buildmode=pie -ldflags='-X github.com/ollama/ollama/version.Version=0.40.16' -o /build/ollama-server-bin . \
    && cmake -DGO_EXECUTABLE=/usr/local/go/bin/go -DSOURCE_DIR=/build/ollama -DBINARY_DIR=/build/go-notices -DOUTPUT_DIR=/build/go-notices -DTARGETS=linux/amd64 -P cmake/generate_go_license.cmake

FROM runtime-base AS bridge
ENV LLAMA_KEPLER_VISION_LIBRARY=/opt/cuda10-vision/libkepler-vision.so \
    LLAMA_KEPLER_TEXT_LIBRARY=/opt/cuda10-vision/libkepler-vision.so \
    LLAMA_KEPLER_VISION_STAGING_MIB=96 LLAMA_KEPLER_WEIGHT_CACHE_MIB=512

FROM runtime-base AS native
COPY --from=kepler-ollama-build /build/ollama-server-bin /usr/bin/ollama
COPY --from=kepler-ollama-build /build/go-notices/GO_LICENSE /usr/share/doc/ollama-cuda10/GO_LICENSE
COPY --from=kepler-device-build /runtime/libkepler-device.so /opt/cuda10-vision/
COPY --from=kepler-ggml-build /work/libggml-kepler.so /usr/lib/ollama/cuda_v10/libggml-cuda.so
RUN ln -s /opt/cuda10-vision/libcudart.so.10.2 /usr/lib/ollama/cuda_v10/libcudart.so.10.2
ENV GGML_BACKEND_PATH=/usr/lib/ollama/cuda_v10/libggml-cuda.so

COPY --from=kepler-ggml-build /work/libllama-common-patched.so /usr/lib/ollama/libllama-common.so.0.9.0
COPY --from=kepler-ggml-build /work/libmtmd-patched.so /usr/lib/ollama/libmtmd.so.0.9.0
COPY --from=kepler-ggml-build /work/libggml-base-patched.so /usr/lib/ollama/libggml-base.so.0.29.0
COPY --from=kepler-ggml-build /work/check-native /opt/tests/check-native
COPY --from=kepler-ggml-build /work/libllama-server-patched.so /usr/lib/ollama/libllama-server-impl.so
COPY --from=kepler-ggml-build /work/check-cache /opt/tests/check-cache

COPY --from=kepler-ggml-build /work/alloc-race.so /opt/tests/alloc-race.so
COPY --from=kepler-ggml-build /work/make-cache-reference /work/check-stability /work/check-recurrent /work/check-recurrent-cache /opt/tests/
COPY --from=kepler-ggml-build /runtime-notices/ /usr/share/doc/ollama-cuda10/llama.cpp/
COPY --from=kepler-device-build /usr/share/doc/libcublas10/copyright /usr/share/doc/ollama-cuda10/NVIDIA-cuBLAS.txt
COPY --from=kepler-device-build /usr/share/doc/cuda-cudart-10-2/copyright /usr/share/doc/ollama-cuda10/NVIDIA-CUDA-runtime.txt
