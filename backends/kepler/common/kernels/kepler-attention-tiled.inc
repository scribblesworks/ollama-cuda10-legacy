// Variant for comparison with the scalar score/value kernels. Process all
// Q heads in one KV group before replacing its device K and V.
namespace {
__global__ void attention_unpack(const __half * source, float * destination, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) destination[index] = __half2float(source[index]);
}

__global__ void attention_add_mask(float * scores, const __half * mask, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) scores[index] += __half2float(mask[index]);
}

struct attention_event {
    cudaEvent_t data = nullptr;
    ~attention_event() { if (data) cudaEventDestroy(data); }
};
}

static const char * kepler_attention_tiled_impl(int width, int nq, int nk, int heads, int kv_heads,
        float scale, const attention_view * views, float * out, size_t * bytes, uint64_t * ns, bool resident_kv) {
    *bytes = 0;
    std::fill_n(ns, metrics, 0);
    if (width < 1 || width > 256 || nq < 1 || nq > 16384 || nk < 1 || nk > 16384 ||
        heads < 1 || heads > 128 || kv_heads < 1 || heads % kv_heads) {
        return "unsupported tiled attention shape";
    }
    const size_t qb = size_t(width)*nq*sizeof(float);
    const size_t kvb = size_t(width)*nk*sizeof(float);
    const size_t packed = kvb/2;
    const size_t mb = views[3].data ? size_t(nq)*nk*sizeof(__half) : 0;
    // The additive mask is uploaded by query tile, rather than holding
    // an nq-by-nk mask and score array in VRAM.
    const size_t base = 2*qb + 2*kvb + packed;
    int tile = std::min(nq, 256);
    const auto required = [&](int rows) {
        return base + size_t(rows)*nk*(sizeof(float)+(mb ? sizeof(__half) : 0));
    };
    while (tile > 1 && check_budget(required(tile))) tile /= 2;
    if (const char * reason = check_budget(required(tile))) return reason;

    device_buffer q, packed_kv, k, v, mask, scores, result;
    if (q.allocate(qb) != cudaSuccess || result.allocate(qb) != cudaSuccess ||
        packed_kv.allocate(packed) != cudaSuccess ||
        k.allocate(kvb) != cudaSuccess || v.allocate(kvb) != cudaSuccess ||
        (mb && mask.allocate(size_t(tile)*nk*sizeof(__half)) != cudaSuccess) ||
        scores.allocate(size_t(tile)*nk*sizeof(float)) != cudaSuccess) {
        return "tiled attention allocation failed";
    }
    *bytes = required(tile);
    blas_handle handle;
    if (cublasCreate(&handle.data) != CUBLAS_STATUS_SUCCESS) return "tiled attention cuBLAS init failed";

    const bool profile = profiling();
    attention_event start_event, stop_event;
    if (profile && (cudaEventCreate(&start_event.data) != cudaSuccess ||
                    cudaEventCreate(&stop_event.data) != cudaSuccess)) {
        return "tiled attention event setup failed";
    }
    double event_ms = 0, enqueue_ms = 0, sync_ms = 0;
    const auto elapsed = [](clock_type::time_point start) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now()-start).count();
    };
    const auto upload = [&](device_buffer & destination, int input, int head, int first,
                            int rows, size_t row_bytes) {
        const auto start = clock_type::now();
        const auto & view = views[input];
        const auto error = cudaMemcpy2D(destination.data, row_bytes,
            static_cast<const char *>(view.data) + head*view.head_stride + first*view.row_stride,
            view.row_stride, row_bytes, rows, resident_kv && (input == 1 || input == 2)
                ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice);
        if (error != cudaSuccess) return false;
        if (!(resident_kv && (input == 1 || input == 2))) {
            ++ns[3];
            ns[4] += rows*row_bytes;
            if (profile) ns[0] += elapsed(start);
        }
        return true;
    };
    const float zero = 0.0f, one = 1.0f;
    const int group = heads/kv_heads;
    for (int kv_head = 0; kv_head < kv_heads; ++kv_head) {
        for (int input = 1; input <= 2; ++input) {
            if (!upload(packed_kv, input, kv_head, 0, nk, width*sizeof(__half))) {
                return "tiled KV upload failed";
            }
            const int count = width*nk;
            auto & buffer = input == 1 ? k : v;
            attention_unpack<<<(count+127)/128,128>>>(reinterpret_cast<__half *>(packed_kv.data),
                buffer.data, count);
            if (cudaGetLastError() != cudaSuccess) return "tiled KV conversion failed";
        }
        for (int head = kv_head*group; head < (kv_head+1)*group; ++head) {
            if (!upload(q, 0, head, 0, nq, width*sizeof(float))) return "tiled Q upload failed";
            for (int first = 0; first < nq; first += tile) {
                const int rows = std::min(tile, nq-first);
                if (mb && !upload(mask, 3, 0, first, rows, nk*sizeof(__half))) {
                    return "tiled mask upload failed";
                }
                const auto start = clock_type::now();
                if (profile && cudaEventRecord(start_event.data) != cudaSuccess) {
                    return "tiled attention start event failed";
                }
                if (cublasSgemm(handle.data, CUBLAS_OP_T, CUBLAS_OP_N, nk, rows, width,
                        &scale, k.data, width, q.data+first*width, width, &zero, scores.data, nk)
                        != CUBLAS_STATUS_SUCCESS) return "tiled QK SGEMM failed";
                if (mb) {
                    const int count = rows*nk;
                    attention_add_mask<<<(count+127)/128,128>>>(scores.data,
                        reinterpret_cast<__half *>(mask.data), count);
                    if (cudaGetLastError() != cudaSuccess) return "tiled mask launch failed";
                }
                attention_softmax<<<rows,128>>>(scores.data, nk);
                if (cudaGetLastError() != cudaSuccess) return "tiled softmax launch failed";
                if (cublasSgemm(handle.data, CUBLAS_OP_N, CUBLAS_OP_N, width, rows, nk,
                        &one, v.data, width, scores.data, nk, &zero, result.data+first*width, width)
                        != CUBLAS_STATUS_SUCCESS) return "tiled AV SGEMM failed";
                if (profile) {
                    if (cudaEventRecord(stop_event.data) != cudaSuccess) return "tiled attention stop event failed";
                    enqueue_ms += elapsed(start)/1e6;
                    const auto wait = clock_type::now();
                    if (cudaEventSynchronize(stop_event.data) != cudaSuccess) return "tiled attention event wait failed";
                    sync_ms += elapsed(wait)/1e6;
                    float milliseconds;
                    if (cudaEventElapsedTime(&milliseconds, start_event.data, stop_event.data) != cudaSuccess) {
                        return "tiled attention event timing failed";
                    }
                    event_ms += milliseconds;
                }
            }
            const auto download = clock_type::now();
            if (cudaMemcpy2D(out+head*width, heads*width*sizeof(float), result.data,
                    width*sizeof(float), width*sizeof(float), nq, cudaMemcpyDeviceToHost) != cudaSuccess) {
                return "tiled output download failed";
            }
            ++ns[5];
            ns[6] += qb;
            if (profile) ns[2] += elapsed(download);
        }
    }
    if (profile) {
        ns[1] = static_cast<uint64_t>((enqueue_ms+sync_ms)*1e6);
        std::fprintf(stderr, "tiled attention profile: tile=%d event_ms=%.3f enqueue_ms=%.3f wait_ms=%.3f\n",
            tile, event_ms, enqueue_ms, sync_ms);
    }
    return nullptr;
}

extern "C" const char * kepler_attention_tiled_v1(int width, int nq, int nk, int heads, int kv_heads,
        float scale, const attention_view * views, float * out, size_t * bytes, uint64_t * ns) {
    return kepler_attention_tiled_impl(width, nq, nk, heads, kv_heads, scale, views, out, bytes, ns, false);
}
