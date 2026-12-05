#include <memory>
#include <vector>
#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <mutex>
#include <new>
#include <unordered_map>

namespace {

constexpr size_t MiB = 1024 * 1024;
constexpr long default_auto_max_mib = 256;
constexpr long max_budget_mib = 512;
constexpr size_t reserve = 256 * MiB;
constexpr size_t metrics = 7;

using clock_type = std::chrono::steady_clock;

bool profiling() {
    const char * setting = std::getenv("LLAMA_KEPLER_VISION_PROFILE");
    return setting && std::strcmp(setting, "1") == 0;
}

long mib_setting(const char * setting, long default_value) {
    if (!setting) {
        return default_value;
    }
    char * end = nullptr;
    const long value = std::strtol(setting, &end, 10);
    return *end || value < 1 || value > max_budget_mib ? 0 : value;
}

struct device_buffer {
    float * data = nullptr;
    ~device_buffer() {
        if (data) {
            cudaFree(data);
        }
    }
    cudaError_t allocate(size_t bytes) {
        return cudaMalloc(reinterpret_cast<void **>(&data), bytes);
    }
};

struct blas_handle {
    cublasHandle_t data = nullptr;
    ~blas_handle() {
        if (data) {
            cublasDestroy(data);
        }
    }
};

const char * cuda_failure(const char * operation, cudaError_t error) {
    static thread_local char reason[192];
    std::snprintf(reason, sizeof(reason), "%s: %s", operation, cudaGetErrorString(error));
    return reason;
}

const char * check_budget(size_t bytes) {
    const char * setting = std::getenv("LLAMA_KEPLER_VISION_STAGING_MIB");
    const bool automatic = !setting || std::strcmp(setting, "auto") == 0;
    const long cap_mib = automatic
        ? mib_setting(std::getenv("LLAMA_KEPLER_VISION_MAX_MIB"), default_auto_max_mib)
        : mib_setting(setting, 0);
    if (!cap_mib) {
        return "invalid staging limit: expected auto or 1–512 MiB";
    }
    if (bytes > size_t(cap_mib) * MiB) {
        return "matrix exceeds configured staging limit";
    }

    int ordinal = 0;
    cudaError_t error = cudaGetDevice(&ordinal);
    if (error != cudaSuccess) {
        return cuda_failure("cudaGetDevice", error);
    }
    cudaDeviceProp device{};
    error = cudaGetDeviceProperties(&device, ordinal);
    if (error != cudaSuccess) {
        return cuda_failure("cudaGetDeviceProperties", error);
    }
    if (device.major != 3 || device.minor != 0) {
        return "expected compute capability 3.0";
    }
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    error = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (error != cudaSuccess) {
        return cuda_failure("cudaMemGetInfo", error);
    }
    // Never allocate against the reserve, in either fixed or automatic mode.
    const size_t live_budget = free_bytes > reserve ? free_bytes - reserve : 0;
    const size_t budget = std::min(live_budget, size_t(cap_mib) * MiB);
    return bytes <= budget ? nullptr : "insufficient free VRAM after 256 MiB reserve";
}

cudaError_t copy(void * out, const void * src, size_t bytes, cudaMemcpyKind direction,
                 bool profile, uint64_t * data) {
    const bool upload = direction == cudaMemcpyHostToDevice;
    const auto start = profile ? clock_type::now() : clock_type::time_point{};
    const cudaError_t error = cudaMemcpy(out, src, bytes, direction);
    if (profile) {
        data[upload ? 0 : 2] += std::chrono::duration_cast<std::chrono::nanoseconds>(
            clock_type::now() - start).count();
    }
    if (error == cudaSuccess) {
        ++data[upload ? 3 : 5];
        data[upload ? 4 : 6] += bytes;
    }
    return error;
}

const char * sgemm(blas_handle & handle, int m, int n, int k, const float * y,
                   const float * x, float * out, bool profile, uint64_t * data) {
    const auto start = profile ? clock_type::now() : clock_type::time_point{};
    const float alpha = 1.f, beta = 0.f;
    if (cublasSgemm(handle.data, CUBLAS_OP_T, CUBLAS_OP_N,
                   n, m, k, &alpha, x, k, y, k, &beta, out, n) != CUBLAS_STATUS_SUCCESS) {
        return "cublasSgemm failed";
    }
    if (profile) {
        const cudaError_t error = cudaDeviceSynchronize();
        if (error != cudaSuccess) {
            return cuda_failure("SGEMM synchronization", error);
        }
        data[1] += std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now() - start).count();
    }
    return nullptr;
}

__global__ void swiglu(float * up, const float * gate, const float * up_bias,
                       const float * gate_bias, int width, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float g = gate[i] + (gate_bias ? gate_bias[i % width] : 0.f);
        const float u = up[i] + (up_bias ? up_bias[i % width] : 0.f);
        up[i] = (g / (1.f + expf(-g))) * u;
    }
}

} // namespace

namespace {
std::mutex weight_budget_mutex;
size_t shared_weight_bytes = 0;
size_t shared_kv_bytes = 0;

struct weight_cache {
    struct entry { float * device; size_t bytes; };
    std::unordered_map<const void *, entry> weights;
    size_t bytes = 0;

    ~weight_cache() {
        std::lock_guard<std::mutex> lock(weight_budget_mutex);
        for (const auto & item : weights) {
            cudaFree(item.second.device);
        }
        shared_weight_bytes -= bytes;
    }

    const float * get(const void * key, const float * source, size_t bytes_needed,
                       size_t scratch, bool profile, uint64_t * counters, size_t * hit) {
        const auto found = weights.find(key);
        if (found != weights.end()) {
            if (found->second.bytes != bytes_needed) {
                return nullptr;
            }
            *hit = 1;
            return found->second.device;
        }

        const long maximum = mib_setting(std::getenv("LLAMA_KEPLER_WEIGHT_CACHE_MIB"), 0);
        if (maximum == 0) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(weight_budget_mutex);
        const size_t cap = size_t(maximum) * MiB;
        const size_t kv_reserve = size_t(mib_setting(std::getenv("LLAMA_KEPLER_KV_MIB"), 0)) * MiB;
        const size_t weight_share = cap > kv_reserve ? (cap-kv_reserve)/2 : 0;
        size_t free_bytes, total_bytes;
        // Reserve room for the largest supported staging request in either
        // graph, in addition to the normal device-wide free-memory reserve.
        const size_t headroom = reserve + max_budget_mib * MiB;
        if (shared_weight_bytes + shared_kv_bytes + bytes_needed > cap || bytes + bytes_needed > weight_share ||
            cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess ||
            free_bytes <= headroom || bytes_needed + scratch > free_bytes - headroom) {
            return nullptr;
        }
        auto inserted = weights.emplace(key, entry{nullptr, bytes_needed});
        auto & item = inserted.first->second;
        if (cudaMalloc(reinterpret_cast<void **>(&item.device), bytes_needed) != cudaSuccess ||
            copy(item.device, source, bytes_needed, cudaMemcpyHostToDevice, profile, counters) != cudaSuccess) {
            if (item.device) {
                cudaFree(item.device);
            }
            weights.erase(inserted.first);
            return nullptr;
        }
        shared_weight_bytes += bytes_needed;
        bytes += bytes_needed;
        return item.device;
    }
};
}

extern "C" void * kepler_weight_cache_create_v1() {
    return new (std::nothrow) weight_cache;
}

extern "C" void kepler_weight_cache_destroy_v1(void * cache) {
    delete static_cast<weight_cache *>(cache);
}

extern "C" const char * kepler_cached_sgemm_v1(int m, int n, int k,
        const float * y, const float * x, float * out, size_t * staged_bytes, uint64_t * ns,
        void * cache, const void * key, size_t * cache_bytes, size_t * hit) {
    *cache_bytes = 0;
    *hit = 0;
    *staged_bytes = 0;
    std::fill_n(ns, metrics, 0);
    if (m <= 0 || n <= 0 || k <= 0 || m > 16384 || n > 16384 || k > 16384) {
        return "matrix shape outside supported range";
    }
    const size_t y_bytes = size_t(m) * k * sizeof(float);
    const size_t x_bytes = size_t(n) * k * sizeof(float);
    const size_t out_bytes = size_t(m) * n * sizeof(float);
    const size_t scratch = y_bytes + out_bytes;
    const bool profile = profiling();
    const float * weight = nullptr;
    if (cache && key && !check_budget(scratch)) {
        auto * weights = static_cast<weight_cache *>(cache);
        try {
            weight = weights->get(key, x, x_bytes, scratch, profile, ns, hit);
        } catch (const std::bad_alloc &) {
            // Leave this weight uncached and continue through ordinary staging.
        }
        *cache_bytes = weights->bytes;
    }
    const size_t required = scratch + (weight ? 0 : x_bytes);
    if (const char * reason = check_budget(required)) {
        return reason;
    }
    blas_handle handle;
    if (cublasCreate(&handle.data) != CUBLAS_STATUS_SUCCESS) {
        return "cublasCreate failed";
    }
    device_buffer dy, dx, dout;
    cudaError_t error;
    if ((error = dy.allocate(y_bytes)) != cudaSuccess ||
        (!weight && (error = dx.allocate(x_bytes)) != cudaSuccess) ||
        (error = dout.allocate(out_bytes)) != cudaSuccess) {
        return cuda_failure("cudaMalloc", error);
    }
    *staged_bytes = required;
    if ((error = copy(dy.data, y, y_bytes, cudaMemcpyHostToDevice, profile, ns)) != cudaSuccess ||
        (!weight && (error = copy(dx.data, x, x_bytes, cudaMemcpyHostToDevice, profile, ns)) != cudaSuccess)) {
        return cuda_failure("upload", error);
    }
    if (const char * reason = sgemm(handle, m, n, k, dy.data, weight ? weight : dx.data, dout.data, profile, ns)) {
        return reason;
    }
    error = copy(out, dout.data, out_bytes, cudaMemcpyDeviceToHost, profile, ns);
    return error == cudaSuccess ? nullptr : cuda_failure("download", error);
}

extern "C" const char * kepler_vision_sgemm_v3(int m, int n, int k,
        const float * y, const float * x, float * out, size_t * staged_bytes, uint64_t * ns) {
    size_t bytes, hit;
    return kepler_cached_sgemm_v1(m, n, k, y, x, out, staged_bytes, ns, nullptr, nullptr, &bytes, &hit);
}

// Isolated GLM4V feed-forward region. Every pointer is row-major FP32;
// hidden rows and the activated SwiGLU product remain on the GPU.
extern "C" const char * kepler_vision_swiglu_v1(int rows, int input, int hidden, int output,
        const float * x, const float * up, const float * gate, const float * down,
        const float * up_bias, const float * gate_bias, float * out, size_t * staged_bytes, uint64_t * ns) {
    *staged_bytes = 0;
    std::fill_n(ns, metrics, 0);
    if (rows <= 0 || input <= 0 || hidden <= 0 || output <= 0 ||
        rows > 16384 || input > 16384 || hidden > 16384 || output > 16384) {
        return "resident region dimensions outside supported range";
    }
    const size_t weights_in = size_t(hidden) * input * sizeof(float);
    const size_t weights_out = size_t(output) * hidden * sizeof(float);
    const size_t weights = std::max(weights_in, weights_out);
    const size_t input_bytes = size_t(rows) * input * sizeof(float);
    const size_t hidden_bytes = size_t(rows) * hidden * sizeof(float);
    const size_t output_bytes = size_t(rows) * output * sizeof(float);
    const size_t bias_bytes = size_t(hidden) * sizeof(float);
    const size_t required = weights + input_bytes + 2 * hidden_bytes + output_bytes +
        (up_bias ? bias_bytes : 0) + (gate_bias ? bias_bytes : 0);
    if (const char * reason = check_budget(required)) {
        return reason;
    }
    blas_handle handle;
    if (cublasCreate(&handle.data) != CUBLAS_STATUS_SUCCESS) {
        return "resident cublasCreate failed";
    }
    device_buffer dx, w, u, g, result, ub, gb;
    cudaError_t error;
    if ((error = dx.allocate(input_bytes)) != cudaSuccess ||
        (error = w.allocate(weights)) != cudaSuccess ||
        (error = u.allocate(hidden_bytes)) != cudaSuccess ||
        (error = g.allocate(hidden_bytes)) != cudaSuccess ||
        (error = result.allocate(output_bytes)) != cudaSuccess ||
        (up_bias && (error = ub.allocate(bias_bytes)) != cudaSuccess) ||
        (gate_bias && (error = gb.allocate(bias_bytes)) != cudaSuccess)) {
        return cuda_failure("resident cudaMalloc", error);
    }
    *staged_bytes = required;
    const bool profile = profiling();
    const auto upload = [&](float * dst, const float * src, size_t bytes) {
        return copy(dst, src, bytes, cudaMemcpyHostToDevice, profile, ns);
    };
    if ((error = upload(dx.data, x, input_bytes)) != cudaSuccess ||
        (error = upload(w.data, up, weights_in)) != cudaSuccess) {
        return cuda_failure("resident input upload", error);
    }
    if (const char * reason = sgemm(handle, rows, hidden, input, dx.data, w.data, u.data, profile, ns)) {
        return reason;
    }
    if ((error = upload(w.data, gate, weights_in)) != cudaSuccess ||
        (up_bias && (error = upload(ub.data, up_bias, bias_bytes)) != cudaSuccess) ||
        (gate_bias && (error = upload(gb.data, gate_bias, bias_bytes)) != cudaSuccess)) {
        return cuda_failure("resident gate upload", error);
    }
    if (const char * reason = sgemm(handle, rows, hidden, input, dx.data, w.data, g.data, profile, ns)) {
        return reason;
    }
    // All operations use the same default stream. The synchronous final copy
    // is the ownership boundary, before releasing any of the buffers above.
    const int elements = rows * hidden;
    swiglu<<<(elements + 255) / 256, 256>>>(u.data, g.data, ub.data, gb.data, hidden, elements);
    if ((error = cudaGetLastError()) != cudaSuccess) {
        return cuda_failure("resident SwiGLU launch", error);
    }
    if ((error = upload(w.data, down, weights_out)) != cudaSuccess) {
        return cuda_failure("resident down-projection upload", error);
    }
    if (const char * reason = sgemm(handle, rows, output, hidden, u.data, w.data, result.data, profile, ns)) {
        return reason;
    }
    error = copy(out, result.data, output_bytes, cudaMemcpyDeviceToHost, profile, ns);
    return error == cudaSuccess ? nullptr : cuda_failure("resident output download", error);
}

#include "kepler-attention.inc"

#if defined(LLAMA_KEPLER_EXPERIMENTAL_TILED)
#include "kepler-attention-tiled.inc"
#include "kepler-kv-storage.inc"
#include "kepler-kv-mirror.inc"
#endif
