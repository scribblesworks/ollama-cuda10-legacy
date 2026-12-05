#include <cuda_fp16.h>
#include <math_constants.h>

namespace {
struct attention_view {
    const void * data;
    size_t row_stride;
    size_t head_stride;
};

__global__ void attention_scores(const float * q, const __half * k, const __half * mask,
        float * scores, int width, int nq, int nk, int heads, int repeat, int first, float scale) {
    const int key = blockIdx.x * blockDim.x + threadIdx.x;
    const int query = first + blockIdx.y;
    const int head = blockIdx.z;
    if (key >= nk) return;
    const float bias = mask ? __half2float(mask[query*nk + key]) : 0.0f;
    float dot = 0;
    if (isfinite(bias)) {
        for (int dim = 0; dim < width; ++dim) {
            dot += q[(head*nq+query)*width+dim] *
                __half2float(k[((head/repeat)*nk+key)*width+dim]);
        }
    }
    scores[(blockIdx.y*heads+head)*nk+key] = dot * scale + bias;
}

__global__ void attention_softmax(float * scores, int nk) {
    __shared__ float reduce[128];
    float * row = scores + blockIdx.x*nk;
    float maximum = -CUDART_INF_F;
    for (int key = threadIdx.x; key < nk; key += blockDim.x) maximum = fmaxf(maximum, row[key]);
    reduce[threadIdx.x] = maximum;
    __syncthreads();
    for (int offset = 64; offset; offset /= 2) {
        if (threadIdx.x < offset) reduce[threadIdx.x] = fmaxf(reduce[threadIdx.x], reduce[threadIdx.x+offset]);
        __syncthreads();
    }
    maximum = reduce[0];
    __syncthreads();
    float sum = 0;
    for (int key = threadIdx.x; key < nk; key += blockDim.x) {
        row[key] = isfinite(maximum) ? expf(row[key] - maximum) : 0.0f;
        sum += row[key];
    }
    reduce[threadIdx.x] = sum;
    __syncthreads();
    for (int offset = 64; offset; offset /= 2) {
        if (threadIdx.x < offset) reduce[threadIdx.x] += reduce[threadIdx.x+offset];
        __syncthreads();
    }
    const float inverse = reduce[0] > 0 ? 1.0f/reduce[0] : 0.0f;
    for (int key = threadIdx.x; key < nk; key += blockDim.x) row[key] *= inverse;
}

__global__ void attention_values(const float * scores, const __half * values, float * out,
        int width, int nk, int heads, int repeat, int first) {
    const int dim = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (dim >= width) return;
    const int head = row % heads;
    const __half * value = values + (head/repeat)*nk*width + dim;
    float sum = 0;
    for (int key = 0; key < nk; ++key) {
        sum += scores[row*nk+key] * __half2float(value[key*width]);
    }
    out[(first*heads+row)*width+dim] = sum;
}
}

// F32 Q/output, F16 K/V and additive mask, a single sequence, grouped heads.
// Scratch is reused per 16-query tile. The only host readback is the final result.
extern "C" const char * kepler_attention_v1(int width, int nq, int nk, int heads, int kv_heads,
        float scale, const attention_view * views, float * out, size_t * bytes, uint64_t * ns) {
    *bytes = 0;
    std::fill_n(ns, metrics, 0);
    if (width < 1 || width > 256 || nq < 1 || nq > 4096 || nk < 1 || nk > 16384 ||
        heads < 1 || heads > 128 || kv_heads < 1 || heads % kv_heads) return "unsupported attention shape";
    const int tile = std::min(nq, 16);
    const size_t qb = size_t(width)*nq*heads*sizeof(float);
    const size_t kvb = size_t(width)*nk*kv_heads*sizeof(__half);
    const size_t mb = views[3].data ? size_t(nq)*nk*sizeof(__half) : 0;
    const size_t sb = size_t(tile)*heads*nk*sizeof(float);
    const size_t needed = 2*qb + 2*kvb + mb + sb;
    if (const char * reason = check_budget(needed)) return reason;
    device_buffer q, k, v, mask, scores, result;
    if (q.allocate(qb) != cudaSuccess || k.allocate(kvb) != cudaSuccess ||
        v.allocate(kvb) != cudaSuccess || (mb && mask.allocate(mb) != cudaSuccess) ||
        scores.allocate(sb) != cudaSuccess || result.allocate(qb) != cudaSuccess) {
        return "attention staging allocation failed";
    }
    *bytes = needed;
    const bool profile = profiling();
    const auto upload = [&](device_buffer & dest, int index, size_t row_bytes, int rows, int planes) {
        const auto start = clock_type::now();
        const auto & view = views[index];
        for (int head = 0; head < planes; ++head) {
            const auto error = cudaMemcpy2D(reinterpret_cast<char *>(dest.data) + head*rows*row_bytes,
                row_bytes, static_cast<const char *>(view.data) + head*view.head_stride,
                view.row_stride, row_bytes, rows, cudaMemcpyHostToDevice);
            if (error != cudaSuccess) return error;
            ++ns[3];
            ns[4] += rows*row_bytes;
        }
        if (profile) ns[0] += std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now()-start).count();
        return cudaSuccess;
    };
    if (upload(q, 0, width*sizeof(float), nq, heads) != cudaSuccess ||
        upload(k, 1, width*sizeof(__half), nk, kv_heads) != cudaSuccess ||
        upload(v, 2, width*sizeof(__half), nk, kv_heads) != cudaSuccess ||
        (mb && upload(mask, 3, nk*sizeof(__half), nq, 1) != cudaSuccess)) return "attention upload failed";

    const int repeat = heads/kv_heads;
    const auto start = clock_type::now();
    for (int first = 0; first < nq; first += tile) {
        const int rows = std::min(tile, nq-first);
        attention_scores<<<dim3((nk+127)/128, rows, heads),128>>>(q.data,
            reinterpret_cast<__half *>(k.data), reinterpret_cast<__half *>(mask.data),
            scores.data, width, nq, nk, heads, repeat, first, scale);
        if (cudaGetLastError() != cudaSuccess) return "attention score launch failed";
        attention_softmax<<<rows*heads,128>>>(scores.data, nk);
        if (cudaGetLastError() != cudaSuccess) return "attention softmax launch failed";
        attention_values<<<dim3((width+63)/64, rows*heads),64>>>(scores.data,
            reinterpret_cast<__half *>(v.data), result.data, width, nk, heads, repeat, first);
        if (cudaGetLastError() != cudaSuccess) return "attention value launch failed";
    }
    const auto status = cudaDeviceSynchronize();
    if (status != cudaSuccess) return cuda_failure("attention synchronization", status);
    if (profile) ns[1] = std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now()-start).count();
    return copy(out, result.data, qb, cudaMemcpyDeviceToHost, profile, ns) == cudaSuccess
        ? nullptr : "attention download failed";
}
