#include "kepler-device.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

#include <algorithm>
#include <climits>
#include <cstdio>

extern "C" int device_identity(char * name, size_t name_size, char * pci, size_t pci_size, int * major, int * minor) {
    cudaDeviceProp props{};
    int            current = 0;
    cudaError_t    err     = cudaGetDevice(&current);
    if (err != cudaSuccess) {
        return err;
    }
    err = cudaGetDeviceProperties(&props, current);
    if (err != cudaSuccess) {
        return err;
    }
    std::snprintf(name, name_size, "%s", props.name);
    *major = props.major;
    *minor = props.minor;
    return cudaDeviceGetPCIBusId(pci, pci_size, current);
}

extern "C" int device_free_memory(size_t * f, size_t * t) {
    return cudaMemGetInfo(f, t);
}

extern "C" int device_alloc(void ** p, size_t n) {
    cudaError_t status = cudaMalloc(p, n);
    // The caller handles a refused allocation. Clear its per-thread runtime
    // error so a successful kernel launch is not reported as the old OOM.
    // Fatal launch errors still propagate to the scheduler.
    if (status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
    }
    return status;
}

extern "C" void device_release(void * p) {
    cudaFree(p);
}

extern "C" int device_fill(void * p, int v, size_t n) {
    return cudaMemset(p, v, n);
}

extern "C" int device_copy(void * p, const void * q, size_t n, int dir) {
    return cudaMemcpy(p, q, n,
                      dir == 0 ? cudaMemcpyHostToDevice :
                      dir == 1 ? cudaMemcpyDeviceToHost :
                                 cudaMemcpyDeviceToDevice);
}

extern "C" const char * device_error(int e) {
    return cudaGetErrorString((cudaError_t) e);
}

__device__ char * at(device_tensor t, int64_t x, int64_t y, int64_t z, int64_t w) {
    return t.data + x * t.nb[0] + y * t.nb[1] + z * t.nb[2] + w * t.nb[3];
}

__device__ float load(const char * p, int t) {
    if (t==i32) return float(*(const int32_t *)p);
    if (t==bf16_storage) return __uint_as_float(unsigned(*(const uint16_t *)p)<<16);
    return t == fp32 ? *(const float *) p : __half2float(*(const __half *) p);
}

__device__ void store(char * p, int t, float f) {
    if (t==bf16_storage) {
        unsigned bits=__float_as_uint(f);
        *(uint16_t *)p = isnan(f) ? uint16_t((bits>>16)|0x40) :
            uint16_t((bits+0x7fff+((bits>>16)&1))>>16);
    } else if (t == fp32) {
        *(float *) p = f;
    } else {
        *(__half *) p = __float2half_rn(f);
    }
}

__global__ void elementwise(operation     op,
                            device_tensor dst,
                            device_tensor a,
                            device_tensor b,
                            float         param,
                            float         bias,
                            int64_t       count) {
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x) {
        int64_t x = i % dst.ne[0], row = i / dst.ne[0], y = row % dst.ne[1], plane = row / dst.ne[1];
        int64_t z = plane % dst.ne[2], w = plane / dst.ne[2];
        int64_t ax = x, ay = y, az = z, aw = w;
        if (op == copy_values) {
            ax = i % a.ne[0];
            ay = i / a.ne[0] % a.ne[1];
            az = i / (a.ne[0] * a.ne[1]) % a.ne[2];
            aw = i / (a.ne[0] * a.ne[1] * a.ne[2]);
            if (dst.type==i32) {
                const char *source=at(a,ax,ay,az,aw);
                *(int32_t *)at(dst,x,y,z,w)=a.type==i32 ? *(const int32_t *)source :
                                                        __float2int_rz(load(source,a.type));
                continue;
            }

        }
        if (op==constant_fill) {
            store(at(dst,x,y,z,w),dst.type,param);
            continue;
        }
        float f = load(at(a, ax, ay, az, aw), a.type);
        if (op == add || op == multiply || op==subtract) {
            float v = load(at(b, x % b.ne[0], y % b.ne[1], z % b.ne[2], w % b.ne[3]), b.type);
            f = op==add ? f+v : op==subtract ? f-v : f*v;
        } else if (op==logarithm) {
            f=logf(f);
        } else if (op==clamp_value) {
            f=fmaxf(param,fminf(bias,f));
        } else if (op == affine_scale) {
            f = __fadd_rn(__fmul_rn(f, param), bias);
        } else if (op == silu) {
            f = f / (1.0f + expf(-f));
        } else if (op == swiglu) {
            float gate  = f,
                  value = b.data ? load(at(b, x, y, z, w), b.type) : load(at(a, x + dst.ne[0], y, z, w), a.type);
            if (param != 0) {
                float tmp = gate;
                gate      = value;
                value     = tmp;
            }
            f = value * gate / (1.0f + expf(-gate));
        } else if (op == gelu_erf) {
            f = 0.5f * f * (1.0f + erff(0.7071067811865475f * f));
        } else if (op == gelu_tanh) {
            f = 0.5f * f * (1.0f + tanhf(0.7978845608028654f * f * (1.0f + 0.044715f * f * f)));
        }
        store(at(dst, x, y, z, w), dst.type, f);
    }
}

__device__ float sum_block(float value, float * scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s; s /= 2) {
        if (threadIdx.x < s) {
            scratch[threadIdx.x] += scratch[threadIdx.x + s];
        }
        __syncthreads();
    }
    value = scratch[0];
    __syncthreads();
    return value;
}

__global__ void normalize(operation op, device_tensor dst, device_tensor a, float eps, int64_t rows) {
    __shared__ float scratch[128];
    for (int64_t i = blockIdx.x; i < rows; i += gridDim.x) {
        int64_t y = i % a.ne[1], z = (i / a.ne[1]) % a.ne[2], w = i / (a.ne[1] * a.ne[2]);
        float   mean = 0, squares = 0;
        if (op == layer_norm) {
            float sum = 0;
            for (int64_t x = threadIdx.x; x < a.ne[0]; x += blockDim.x) {
                sum += load(at(a, x, y, z, w), a.type);
            }
            mean = sum_block(sum, scratch) / a.ne[0];
        }
        for (int64_t x = threadIdx.x; x < a.ne[0]; x += blockDim.x) {
            float v = load(at(a, x, y, z, w), a.type) - mean;
            squares += v * v;
        }
        float scale = rsqrtf(sum_block(squares, scratch) / a.ne[0] + eps);
        for (int64_t x = threadIdx.x; x < a.ne[0]; x += blockDim.x) {
            store(at(dst, x, y, z, w), dst.type, (load(at(a, x, y, z, w), a.type) - mean) * scale);
        }
    }
}

// Validate indices before changing aliased cache storage. ggml SET_ROWS
// deliberately leaves the order of duplicate indices unspecified.
__global__ void indices(device_tensor dst, device_tensor ids, int * invalid, int64_t n, bool allow_negative) {
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        char *  p  = at(ids, i % ids.ne[0], i / ids.ne[0] % ids.ne[1], i / (ids.ne[0] * ids.ne[1]), 0);
        int64_t id = ids.type == i64 ? *(int64_t *) p : *(int32_t *) p;
        if ((id < 0 && !allow_negative) || id >= dst.ne[1]) {
            atomicExch(invalid, 1);
        }
    }
}

static int validate_indices(device_tensor table, device_tensor ids, bool allow_negative, int * flag) {
    int result = 0;
    if (!flag) {
        return cudaErrorInvalidValue;
    }
    cudaError_t e = cudaMemset(flag, 0, sizeof(int));
    int64_t     n = ids.ne[0] * ids.ne[1] * ids.ne[2];
    if (e == cudaSuccess) {
        indices<<<int((n + 127) / 128 > 65535 ? 65535 : (n + 127) / 128), 128>>>(table, ids, flag, n, allow_negative);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) {
        e = cudaMemcpy(&result, flag, sizeof(int), cudaMemcpyDeviceToHost);
    }

    if (e != cudaSuccess || result) {
        return e != cudaSuccess ? e : cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

__global__ void scatter_rows(device_tensor dst, device_tensor src, device_tensor ids, int64_t rows) {
    for (int64_t i = blockIdx.x; i < rows; i += gridDim.x) {
        int64_t y = i % src.ne[1], z = i / src.ne[1] % src.ne[2], w = i / (src.ne[1] * src.ne[2]);
        char *  p  = at(ids, y, z % ids.ne[1], w % ids.ne[2], 0);
        int64_t id = ids.type == i64 ? *(int64_t *) p : *(int32_t *) p;
        for (int64_t x = threadIdx.x; x < src.ne[0]; x += blockDim.x) {
            store(at(dst, x, id, z, w), dst.type, load(at(src, x, y, z, w), src.type));
        }
    }
}

// Packed block layouts follow ggml-common.h in the pinned llama.cpp.
__device__ float weight_value(device_tensor weight, int64_t k, int64_t col, int64_t z, int64_t w) {
    if (weight.type == fp16 || weight.type == fp32 || weight.type == bf16_storage) {
        return load(at(weight, k, col, z, w), weight.type);
    }
    if (weight.type == q4_0) {
        const unsigned char * block  = (const unsigned char *) at(weight, k / 32, col, z, w);
        const int             nibble = (block[2 + k % 16] >> (4 * ((k % 32) / 16))) & 15;
        return __half2float(*(const __half *) block) * (nibble - 8);
    }
    if (weight.type == q8_0) {
        const char * block = at(weight, k / 32, col, z, w);
        return __half2float(*(const __half *) block) * ((const signed char *) block)[2 + k % 32];
    }
    const unsigned char * block = (const unsigned char *) at(weight, k / 256, col, z, w);
    int                   index = k % 256;
    if (weight.type == q4_k) {
        int                   group  = index / 32;
        const unsigned char * s      = block + 4;
        int                   scale  = group < 4 ? s[group] & 63 : (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
        int                   minq   = group < 4 ? s[group + 4] & 63 : (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
        int                   nibble = (block[16 + (index / 64) * 32 + index % 32] >> (4 * (group % 2))) & 15;
        return __half2float(*(const __half *) block) * scale * nibble -
               __half2float(*(const __half *) (block + 2)) * minq;
    }
    int half = index / 128, lane = index % 32, quadrant = (index % 128) / 32;
    int lo = (block[half * 64 + (quadrant % 2) * 32 + lane] >> (4 * (quadrant / 2))) & 15;
    int hi = (block[128 + half * 32 + lane] >> (2 * quadrant)) & 3;
    return __half2float(*(const __half *) (block + 208)) * ((const signed char *) block)[192 + index / 16] *
           ((hi * 16 + lo) - 32);
}

__global__ void gather_rows(device_tensor d, device_tensor table, device_tensor ids, int64_t count) {
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x) {
        int64_t x = i % d.ne[0], row = i / d.ne[0], y = row % d.ne[1], z = row / d.ne[1] % d.ne[2],
                w                    = row / (d.ne[1] * d.ne[2]);
        int id                       = *(const int *) at(ids, y, z, w, 0);
        if (d.type == i32) {
            *(int *)at(d,x,y,z,w) = *(const int *)at(table,x,id,z,w);
        } else {
            *(float *)at(d,x,y,z,w) = weight_value(table,x,id,z,w);
        }
    }
}

// Scalar packed Q8_0 blocks contain an FP16 scale and 32 signed bytes.
// Use FP32 products and accumulation on Kepler.
__global__ void projection(device_tensor dst, device_tensor weight, device_tensor input, int64_t n) {
    __shared__ float scratch[128];
    for (int64_t i = blockIdx.x; i < n; i += gridDim.x) {
        int64_t col = i % dst.ne[0], y = i / dst.ne[0] % dst.ne[1];
        int64_t z = i / (dst.ne[0] * dst.ne[1]) % dst.ne[2], w = i / (dst.ne[0] * dst.ne[1] * dst.ne[2]);
        int64_t az = z / (input.ne[2] / weight.ne[2]), aw = w / (input.ne[3] / weight.ne[3]);
        float   part = 0;
        for (int64_t k = threadIdx.x; k < input.ne[0]; k += blockDim.x) {
            float f = weight_value(weight, k, col, az, aw);
            part += f * load(at(input, k, y, z, w), input.type);
        }
        float value = sum_block(part, scratch);
        if (threadIdx.x == 0) {
            *(float *) at(dst, col, y, z, w) = value;
        }
    }
}

// Optional CPU-compatible Q8_0 activation arithmetic. Each warp reads
// one 32-element block. No integer-dot or native FP16 ALU is required.
__global__ void packed_q8_projection(device_tensor out, device_tensor a, device_tensor b, int64_t count) {
    __shared__ float scratch[128];
    const int        lane = threadIdx.x % 32;
    const int        warp = threadIdx.x / 32;
    for (int64_t index = blockIdx.x; index < count; index += gridDim.x) {
        const int64_t col = index % out.ne[0], row = index / out.ne[0] % out.ne[1];
        const int64_t z = index / (out.ne[0] * out.ne[1]) % out.ne[2], w = index / (out.ne[0] * out.ne[1] * out.ne[2]);
        float         acc = 0;
        for (int64_t g = warp; g < b.ne[0] / 32; g += blockDim.x / 32) {
            float x    = load(at(b, g * 32 + lane, row, z, w), b.type);
            float peak = fabsf(x);
            for (int step = 16; step; step /= 2) {
                peak = fmaxf(peak, __shfl_xor(peak, step));
            }
            int          q     = __float2int_rn(x * (peak > 0 ? 127.f / peak : 0.f));
            const char * block = at(a, g, col, z / (b.ne[2] / a.ne[2]), w / (b.ne[3] / a.ne[3]));
            int          value = a.type == q4_0 ?
                                     ((((const unsigned char *) block)[2 + lane % 16] >> (4 * (lane / 16))) & 15) - 8 :
                                     ((const signed char *) block)[2 + lane];
            int          sum   = q * value;
            for (int step = 16; step; step /= 2) {
                sum += __shfl_down(sum, step);
            }
            if (lane == 0) {
                acc += sum * (__half2float(*(const __half *) block) * __half2float(__float2half_rn(peak / 127.f)));
            }
        }
        float result = sum_block(acc, scratch);
        if (threadIdx.x == 0) {
            *(float *) at(out, col, row, z, w) = result;
        }
    }
}

// One block owns a 16x16 output tile. Threads cooperatively load and
// reuse each input tile. Tail rows, columns and K dimensions are masked.
__global__ void tiled_projection(device_tensor d, device_tensor a, device_tensor b, int64_t tiles) {
    __shared__ float weights[16][17], inputs[16][17];
    int              x = threadIdx.x, y = threadIdx.y;
    int64_t          nx = (d.ne[0] + 15) / 16, ny = (d.ne[1] + 15) / 16;
    for (int64_t idx = blockIdx.x; idx < tiles; idx += gridDim.x) {
        int64_t c0 = 16 * (idx % nx), r0 = 16 * (idx / nx % ny), z = idx / (nx * ny) % d.ne[2],
                w = idx / (nx * ny * d.ne[2]);
        float acc = 0;
        for (int64_t kc = 0; kc < b.ne[0]; kc += 16) {
            weights[y][x] = kc + x < a.ne[0] && c0 + y < d.ne[0] ?
                                weight_value(a, kc + x, c0 + y, z / (b.ne[2] / a.ne[2]), w / (b.ne[3] / a.ne[3])) :
                                0;
            inputs[y][x]  = kc + x < b.ne[0] && r0 + y < d.ne[1] ? load(at(b, kc + x, r0 + y, z, w), b.type) : 0;
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 16; j++) {
                acc += weights[x][j] * inputs[y][j];
            }
            __syncthreads();
        }
        if (c0 + x < d.ne[0] && r0 + y < d.ne[1]) {
            *(float *) at(d, c0 + x, r0 + y, z, w) = acc;
        }
    }
}

static int blocks(int64_t n) {
    return n > 65535 ? 65535 : (int) n;
}

// Copy storage bits so FP16/FP32 NaNs and signed zero survive a layout operation.
template<typename Bits>
__global__ void concat_rows(device_tensor dst, device_tensor a, device_tensor b, int axis, int64_t count) {
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x) {
        int64_t coords[4];
        int64_t rest = i;
        for (int dim = 0; dim < 4; ++dim) {
            coords[dim] = rest % dst.ne[dim];
            rest /= dst.ne[dim];
        }
        char * out = at(dst, coords[0], coords[1], coords[2], coords[3]);
        const bool right = coords[axis] >= a.ne[axis];
        if (right) coords[axis] -= a.ne[axis];
        const char * in = at(right ? b : a, coords[0], coords[1], coords[2], coords[3]);
        *reinterpret_cast<Bits *>(out) = *reinterpret_cast<const Bits *>(in);
    }
}

extern "C" int device_concat(device_tensor dst, device_tensor a, device_tensor b, int axis) {
    const int64_t count = dst.ne[0] * dst.ne[1] * dst.ne[2] * dst.ne[3];
    if (!count) return 0;
    const int grid = blocks((count + 127) / 128);
    if (dst.type == fp16) concat_rows<uint16_t><<<grid, 128>>>(dst, a, b, axis, count);
    else concat_rows<uint32_t><<<grid, 128>>>(dst, a, b, axis, count);
    return cudaGetLastError();
}

extern "C" int device_scale(device_tensor dst, device_tensor src, float scale, float bias) {
    const int64_t count = dst.ne[0] * dst.ne[1] * dst.ne[2] * dst.ne[3];
    if (!count) return 0;
    elementwise<<<blocks((count + 127) / 128), 128>>>(affine_scale, dst, src, device_tensor{}, scale, bias, count);
    return cudaGetLastError();
}

// Match the pinned AVX (without AVX2/FMA) packed CPU reduction for oracle
// comparisons. Each warp computes one output. Its lanes read one Q8 activation
// block, form the four CPU partial sums, and keep odd and even scales separate.
__global__ void reference_projection(device_tensor out,device_tensor a,device_tensor b,int64_t n) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    for (int64_t i=int64_t(blockIdx.x)*4+warp;i<n;i+=int64_t(gridDim.x)*4) {
        int64_t x=i%out.ne[0], row=i/out.ne[0], y=row%out.ne[1];
        int64_t z=row/out.ne[1]%out.ne[2],w=row/(out.ne[1]*out.ne[2]);
        float accum[2]={}, tail=0;
        int64_t groups=b.ne[0]/32;
        for (int64_t g=0;g<groups;++g) {
            float v=load(at(b,g*32+lane,y,z,w),b.type);
            float peak=fabsf(v);
            for (int s=16;s;s/=2) peak=fmaxf(peak,__shfl_xor(peak,s));
            int q=__float2int_rn(__fmul_rn(v,peak ? __fdiv_rn(127.f,peak) : 0.f));
            const char *p=at(a,g,x,z/(b.ne[2]/a.ne[2]),w/(b.ne[3]/a.ne[3]));
            int weight=a.type==q4_0 ? int((reinterpret_cast<const uint8_t *>(p)[2+lane%16]>>(4*(lane/16)))&15)-8 :
                                      reinterpret_cast<const int8_t *>(p)[2+lane];
            int sum=q*weight;
            sum+=__shfl_xor(sum,16); sum+=__shfl_xor(sum,1); sum+=__shfl_xor(sum,2);
            float dx=__half2float(*reinterpret_cast<const __half *>(p));
            float dy=__half2float(__float2half_rn(__fdiv_rn(peak,127.f)));
            if (g+1==groups && groups%2) {
                sum+=__shfl_xor(sum,8); sum+=__shfl_xor(sum,4);
                tail=a.type==q4_0 ? __fmul_rn(__fmul_rn(float(sum),dx),dy) : __fmul_rn(float(sum),dx*dy);
            } else {
                accum[g%2]=__fadd_rn(accum[g%2],__fmul_rn(float(sum),dx*dy));
            }
        }
        float value=__fadd_rn(accum[0],accum[1]);
        value=__fadd_rn(value,__shfl_xor(value,8));
        value=__fadd_rn(value,__shfl_xor(value,4));
        if (lane==0) store(at(out,x,y,z,w),out.type,value+tail);
    }
}

// The CPU uses one signed Q8_K activation scale for 256 elements.
// Keep the first maximum on ties, including opposite signs. Warp shuffles
// require no integer-dot ISA and every lane participates in each reduction.
__global__ void k_block_projection(device_tensor out, device_tensor a, device_tensor b, int64_t count) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    for (int64_t i = int64_t(blockIdx.x) * 4 + warp; i < count; i += int64_t(gridDim.x) * 4) {
        const int64_t col = i % out.ne[0], row = i / out.ne[0] % out.ne[1];
        const int64_t z = i / (out.ne[0] * out.ne[1]) % out.ne[2];
        const int64_t w = i / (out.ne[0] * out.ne[1] * out.ne[2]);
        float sum = 0;
        for (int64_t start = 0; start < b.ne[0]; start += 256) {
            float values[8], extreme = 0;
            int first = lane;
            for (int j = 0; j < 8; ++j) {
                const int offset = lane + 32*j;
                values[j] = load(at(b, start + offset, row, z, w), b.type);
                if (fabsf(values[j]) > fabsf(extreme)) { extreme = values[j]; first = offset; }
            }
            for (int delta = 16; delta; delta /= 2) {
                const float other = __shfl_xor(extreme, delta);
                const int idx = __shfl_xor(first, delta);
                if (fabsf(other) > fabsf(extreme) || (fabsf(other) == fabsf(extreme) && idx < first)) {
                    extreme = other;
                    first = idx;
                }
            }
            if (!extreme) continue;
            const float gain = __fdiv_rn(-127.f, extreme), scale = __fdiv_rn(1.f, gain);
            float part = 0;
            for (int j = 0; j < 8; ++j) {
                int q = min(127, __float2int_rn(__fmul_rn(values[j], gain)));
                float weight = weight_value(a, start + lane + 32*j, col, z / (b.ne[2]/a.ne[2]), w / (b.ne[3]/a.ne[3]));
                part += weight * q;
            }
            for (int delta = 16; delta; delta /= 2) part += __shfl_down(part, delta);
            if (lane == 0) sum += part * scale;
        }
        if (lane == 0) store(at(out, col, row, z, w), out.type, sum);
    }
}

extern "C" int device_execute(operation     op,
                              device_tensor d,
                              device_tensor a,
                              device_tensor b,
                              float         eps,
                              int *         validity) {
    int64_t rows = d.ne[1] * d.ne[2] * d.ne[3], count = rows * d.ne[0];
    if (op == project_q8_k_input && count) {
        k_block_projection<<<blocks((count+3)/4),128>>>(d,a,b,count);
        return cudaGetLastError();
    }
    if (op==project_q8_cpu_order && count) {
        reference_projection<<<blocks((count+3)/4),128>>>(d,a,b,count);
        return cudaGetLastError();
    }
    if (op == project_q8_input && count) {
        packed_q8_projection<<<blocks(count), 128>>>(d, a, b, count);
        return cudaGetLastError();
    }
    if (!count) {
        return cudaSuccess;
    }
    if (op == rms || op == layer_norm) {
        normalize<<<blocks(rows), 128>>>(op, d, a, eps, rows);
    } else if (op == gather) {
        int error = validate_indices(a, b, false, validity);
        if (error) {
            return error;
        }
        gather_rows<<<blocks((count + 127) / 128), 128>>>(d, a, b, count);
    } else if (op == scatter) {
        int error = validate_indices(d, b, false, validity);
        if (error) {
            return error;
        }
        rows = a.ne[1] * a.ne[2] * a.ne[3];
        scatter_rows<<<blocks(rows), 128>>>(d, a, b, rows);
    } else if (op == project && b.ne[1] >= 8) {
        int64_t tiles = ((d.ne[0] + 15) / 16) * ((d.ne[1] + 15) / 16) * d.ne[2] * d.ne[3];
        tiled_projection<<<blocks(tiles), dim3(16, 16)>>>(d, a, b, tiles);
    } else if (op == project) {
        projection<<<blocks(count), 128>>>(d, a, b, count);
    } else {
        elementwise<<<blocks((count + 127) / 128), 128>>>(op, d, a, b, eps, 0.f, count);
    }
    return cudaGetLastError();
}

extern "C" int device_finish() {
    return cudaDeviceSynchronize();
}

// Positions use four contiguous streams for multimodal RoPE. One thread
// writes both members of a rotation pair, including for in-place views.
__global__ void rotate(device_tensor   dst,
                       device_tensor   a,
                       device_tensor   ids,
                       device_tensor   factors,
                       rotation_params p,
                       int64_t         n) {
    int64_t pairs = a.ne[0] / 2;
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        int     pair = i % pairs;
        int64_t row = i / pairs, y = row % a.ne[1], z = row / a.ne[1] % a.ne[2], w = row / (a.ne[1] * a.ne[2]);
        int     j      = pair - p.offset / 2;
        int     active = p.mode == 24 ? p.dims : p.dims / 2;
        int     left = 2 * pair, right = left + 1;
        if (j < 0 || j >= active) {
            store(at(dst, left, y, z, w), dst.type, load(at(a, left, y, z, w), a.type));
            store(at(dst, right, y, z, w), dst.type, load(at(a, right, y, z, w), a.type));
            continue;
        }
        if (p.mode != 0) {
            left  = p.offset + j;
            right = left + active;
        }
        int axis = 0, exponent = j;
        if (p.mode & 8) {
            int sum    = p.sections[0] + p.sections[1] + p.sections[2] + p.sections[3];
            int sector = j % sum;
            if (p.mode == 40) {
                int alt = sector % 3;
                axis    = sector < 3 * p.sections[alt] ? alt : 3;
            } else {
                int boundary = 0;
                while (axis < 3 && sector >= boundary + p.sections[axis]) {
                    boundary += p.sections[axis++];
                }
                if (p.mode == 24) {
                    exponent = sector - boundary;
                }
            }
        }
        int   pos   = *(int *) at(ids, z + axis * a.ne[2], 0, 0, 0);
        float theta;
        if (p.cpu_theta_step!=0.f) {
            theta=float(pos);
            for (int j=0;j<exponent;++j) theta=__fmul_rn(theta,p.cpu_theta_step);
        } else {
            theta=pos*powf(p.base,-2.f*exponent/p.dims);
        }
        if (factors.data) {
            theta /= load(at(factors, j, 0, 0, 0), factors.type);
        }
        float angle = theta * p.freq_scale;
        if (p.extrapolation != 0.f) {
            const float fraction = (j - p.correction[0]) / fmaxf(0.001f, p.correction[1] - p.correction[0]);
            const float mix = p.extrapolation * (1.f - fminf(1.f, fmaxf(0.f, fraction)));
            angle = angle * (1.f - mix) + theta * mix;
        }
        float s, c;
        sincosf(angle, &s, &c);
        float l = load(at(a, left, y, z, w), a.type), r = load(at(a, right, y, z, w), a.type);
        if (p.cpu_theta_step!=0.f) {
            s*=p.magnitude;
            c*=p.magnitude;
            store(at(dst,left,y,z,w),dst.type,__fsub_rn(__fmul_rn(l,c),__fmul_rn(r,s)));
            store(at(dst,right,y,z,w),dst.type,__fadd_rn(__fmul_rn(l,s),__fmul_rn(r,c)));
            continue;
        }
        store(at(dst, left, y, z, w), dst.type, (l * c - r * s) * p.magnitude);
        store(at(dst, right, y, z, w), dst.type, (l * s + r * c) * p.magnitude);
    }
}

extern "C" int device_rotate(device_tensor   d,
                             device_tensor   a,
                             device_tensor   ids,
                             device_tensor   factors,
                             rotation_params p) {
    int64_t n = a.ne[0] / 2 * a.ne[1] * a.ne[2] * a.ne[3];
    rotate<<<blocks((n + 127) / 128), 128>>>(d, a, ids, factors, p, n);
    return cudaGetLastError();
}

// Warp per query/head. No score matrix or host copy. The additive mask
// determines which cache rows a query can observe. Online softmax keeps
// the value sum scaled by the same running maximum as its denominator.
__device__ float attention_slope(unsigned head, unsigned heads, float bias) {
    if (bias <= 0.f) return 1.f;
    unsigned base = 1u << (31 - __clz(heads));
    if (head < base) return exp2f(-bias * (head + 1) / base);
    return exp2f(-0.5f * bias * (2.f * (head - base) + 1.f) / base);
}

__device__ float round_half(float x) { return __half2float(__float2half_rn(x)); }

template<bool extended, bool cpu_rounding=false>
__global__ void attention_rows(device_tensor dst,
                               device_tensor q,
                               device_tensor k,
                               device_tensor v,
                               device_tensor mask,
                               device_tensor ids,
                               device_tensor sinks,
                               float         scale,
                               float         max_bias,
                               float         softcap,
                               int64_t       rows) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int64_t row = blockIdx.x * 4 + warp; row < rows; row += (int64_t) gridDim.x * 4) {
        int64_t query = row % q.ne[1], head = row / q.ne[1] % q.ne[2], seq = row / (q.ne[1] * q.ne[2]);
        int64_t kh = head / (q.ne[2] / k.ne[2]), vh = head / (q.ne[2] / v.ne[2]);
        float   maximum = -INFINITY, denominator = 0, acc[8] = {}, query_data[8] = {};
        const float slope = extended ? attention_slope(head, q.ne[2], max_bias) : 1.f;
        if (extended && !cpu_rounding && sinks.data) {
            maximum = load(at(sinks, head, 0, 0, 0), sinks.type);
            denominator = maximum == -INFINITY ? 0.f : 1.f;
        }
        for (int d = lane; d < q.ne[0]; d += 32) {
            float value=load(at(q,d,query,head,seq),q.type);
            query_data[d/32]=(cpu_rounding && k.type==fp16) ? round_half(value) : value;
        }
        int64_t keys   = ids.data ? ids.ne[0] : k.ne[1];
        int64_t kv_seq = ids.data ? 0 : seq;
        for (int64_t column = 0; column < keys; column++) {
            int64_t key = ids.data ? *(int *) at(ids, column, seq, 0, 0) : column;
            if (key < 0) {
                continue;
            }
            float bias = mask.data ? load(at(mask, column, query, head % mask.ne[2], seq % mask.ne[3]), mask.type) : 0;
            if (bias == -INFINITY) {
                continue;
            }
            float dot = 0;
            for (int d = lane; d < q.ne[0]; d += 32) {
                dot += query_data[d / 32] * load(at(k, d, key, kh, kv_seq), k.type);
            }
            for (int s = 16; s; s /= 2) {
                dot += __shfl_down(dot, s);
            }
            float score = __shfl(dot, 0) * scale;
            if (extended && softcap != 0.f) score = softcap * tanhf(score / softcap);
            score += slope * bias;
            float next = fmaxf(maximum, score);
            float old = expf(maximum - next), fresh = expf(score - next);
            denominator = old * denominator + fresh;
            for (int d = lane; d < v.ne[0]; d += 32) {
                float carried=acc[d/32]*old;
                float value=load(at(v,d,key,vh,kv_seq),v.type);
                if (cpu_rounding && v.type==fp16) {
                    carried=round_half(carried);
                    acc[d/32]=round_half(__fadd_rn(carried,__fmul_rn(fresh,value)));
                } else acc[d/32]=carried+fresh*value;
            }
            maximum = next;
        }
        if (extended && cpu_rounding && sinks.data) {
            float sink=load(at(sinks,head,0,0,0),sinks.type);
            if (sink!=-INFINITY) {
                float peak=fmaxf(maximum,sink), old=expf(maximum-peak);
                denominator=denominator*old+expf(sink-peak);
                for (int d=lane;d<v.ne[0];d+=32) acc[d/32]*=old;
            }
        }
        for (int d = lane; d < v.ne[0]; d += 32) {
            *(float *) at(dst, d, head, query, seq) = denominator ? acc[d / 32] / denominator : 0;
        }
    }
}

extern "C" int device_attention(device_tensor d,
                                device_tensor q,
                                device_tensor k,
                                device_tensor v,
                                device_tensor m,
                                device_tensor ids,
                                device_tensor sinks,
                                float         s,
                                float         max_bias,
                                float         softcap,
                                bool          cpu_rounding,
                                int *         validity) {
    if (ids.data) {
        int e = validate_indices(k, ids, true, validity);
        if (e) {
            return e;
        }
    }
    int64_t rows = q.ne[1] * q.ne[2] * q.ne[3];
    const int grid = blocks((rows + 3) / 4);
    if (cpu_rounding) {
        attention_rows<true,true><<<grid,128>>>(d,q,k,v,m,ids,sinks,s,max_bias,softcap,rows);
    } else if (sinks.data || max_bias != 0.f || softcap != 0.f) {
        attention_rows<true><<<grid, 128>>>(d, q, k, v, m, ids, sinks, s, max_bias, softcap, rows);
    } else {
        attention_rows<false><<<grid, 128>>>(d, q, k, v, m, ids, sinks, s, 0.f, 0.f, rows);
    }
    return cudaGetLastError();
}

__global__ void pack_image(device_tensor d, device_tensor filter, device_tensor image, image_params p, int64_t count) {
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x) {
        int64_t f = i % d.ne[0], row = i / d.ne[0], x = row % d.ne[1], y = row / d.ne[1] % d.ne[2],
                batch = row / (d.ne[1] * d.ne[2]);
        int64_t kx = f % filter.ne[0], ky = f / filter.ne[0] % filter.ne[1],
                channel = f / (filter.ne[0] * filter.ne[1]);
        int64_t ix      = x * p.stride[0] + kx * p.dilation[0] - p.pad[0],
                iy      = y * p.stride[1] + ky * p.dilation[1] - p.pad[1];
        float value     = (ix < 0 || ix >= image.ne[0] || iy < 0 || iy >= image.ne[1]) ?
                              0 :
                              load(at(image, ix, iy, channel, batch), image.type);
        store(at(d, f, x, y, batch), d.type, value);
    }
}

extern "C" int device_im2col(device_tensor d, device_tensor filter, device_tensor image, image_params p) {
    int64_t count = d.ne[0] * d.ne[1] * d.ne[2] * d.ne[3];
    pack_image<<<blocks((count + 127) / 128), 128>>>(d, filter, image, p, count);
    return cudaGetLastError();
}

#include <cublas_v2.h>

extern "C" void * device_blas_create() {
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        return nullptr;
    }
    if (cublasSetMathMode(h, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(h);
        return nullptr;
    }
    return h;
}

extern "C" void device_blas_destroy(void * h) {
    if (h) {
        cublasDestroy((cublasHandle_t) h);
    }
}

__global__ void unpack_panel(device_tensor src, float * dst, int width, int row0, int rows, int z, int w) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width * rows; i += gridDim.x * blockDim.x) {
        dst[i] = weight_value(src, i % width, row0 + i / width, z, w);
    }
}

static int unpack(device_tensor src, float * dst, int width, int row0, int rows, int z, int w) {
    unpack_panel<<<blocks((int64_t(width) * rows + 127) / 128), 128>>>(src, dst, width, row0, rows, z, w);
    return cudaGetLastError();
}

// -1 means unsupported before any output was written. A runtime failure
// is propagated instead of retrying a partially completed graph.
extern "C" int device_blas_projection(void *        handle,
                                      float *       scratch,
                                      size_t        bytes,
                                      device_tensor d,
                                      device_tensor a,
                                      device_tensor b) {
    if (!handle || !scratch || b.ne[1] < 8 || d.nb[0] != 4 || d.nb[1] % 4 || d.nb[1] / 4 > INT_MAX ||
        int64_t(d.nb[1] / 4) < d.ne[0] || a.ne[0] > 65536 || d.ne[0] > 65536 || d.ne[1] > 65536) {
        return -1;
    }
    int width = a.ne[0], maxrows = bytes / (sizeof(float) * width);
    if (maxrows < 2) {
        return -1;
    }
    int    nt   = std::min<int>(b.ne[1], std::min(maxrows / 2, 512));
    int    mt   = std::min<int>(a.ne[1], maxrows - nt);
    float *acts = scratch, *weights = scratch + size_t(nt) * width;
    float  one = 1, zero = 0;
    for (int w = 0; w < b.ne[3]; w++) {
        for (int z = 0; z < b.ne[2]; z++) {
            for (int row = 0; row < b.ne[1]; row += nt) {
                int n = std::min<int>(nt, b.ne[1] - row);
                int e = unpack(b, acts, width, row, n, z, w);
                if (e) {
                    return e;
                }
                for (int col = 0; col < a.ne[1]; col += mt) {
                    int m = std::min<int>(mt, a.ne[1] - col);
                    e     = unpack(a, weights, width, col, m, z / (b.ne[2] / a.ne[2]), w / (b.ne[3] / a.ne[3]));
                    if (e) {
                        return e;
                    }
                    float * dst = (float *) (d.data + w * d.nb[3] + z * d.nb[2] + row * d.nb[1] + col * d.nb[0]);
                    if (cublasSgemm((cublasHandle_t) handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, width, &one, weights,
                                    width, acts, width, &zero, dst, d.nb[1] / 4) != CUBLAS_STATUS_SUCCESS) {
                        return cudaErrorLaunchFailure;
                    }
                }
            }
        }
    }
    return 0;
}

// One block normalizes one row. Scores may use the destination itself
// as scratch, including when the ggml node is explicitly in place.
__device__ void normalize_logits(float * score, int keys, float peak, float sink, float * tmp) {
    tmp[threadIdx.x] = peak;
    __syncthreads();
    for (int s = 64; s; s /= 2) {
        if (threadIdx.x < s) {
            tmp[threadIdx.x] = fmaxf(tmp[threadIdx.x], tmp[threadIdx.x + s]);
        }
        __syncthreads();
    }
    peak = tmp[0];
    __syncthreads();
    float local = 0;
    for (int j = threadIdx.x; j < keys; j += blockDim.x) {
        float x  = peak == -INFINITY ? 0 : expf(score[j] - peak);
        score[j] = x;
        local += x;
    }
    float denom = sum_block(local, tmp);
    if (sink != -INFINITY) {
        denom += expf(sink - peak);
    }
    if (denom) {
        for (int j = threadIdx.x; j < keys; j += blockDim.x) {
            score[j] /= denom;
        }
    }
    __syncthreads();
}

__global__ void
softmax_columns(float * scores, int keys, int first_query, int num_queries, device_tensor mask, int h, int seq) {
    __shared__ float tmp[128];
    int              row = blockIdx.x;
    if (row >= num_queries) {
        return;
    }
    float * score = scores + row * keys;
    float   peak  = -INFINITY;
    for (int j = threadIdx.x; j < keys; j += blockDim.x) {
        float x = score[j];
        if (mask.data) {
            x += load(at(mask, j, first_query + row, h % mask.ne[2], seq % mask.ne[3]), mask.type);
        }
        score[j] = x;
        peak     = fmaxf(peak, x);
    }
    normalize_logits(score, keys, peak, -INFINITY, tmp);
}

__global__ void graph_softmax(device_tensor dst,
                              device_tensor src,
                              device_tensor mask,
                              device_tensor sinks,
                              float         scale,
                              float         bias,
                              int64_t       rows) {
    __shared__ float tmp[128];
    for (int64_t i = blockIdx.x; i < rows; i += gridDim.x) {
        int64_t  row = i % src.ne[1], head = (i / src.ne[1]) % src.ne[2], seq = i / (src.ne[1] * src.ne[2]);
        float slope = attention_slope(head, src.ne[2], bias);
        float   sink  = sinks.data ? *(float *) at(sinks, head, 0, 0, 0) : -INFINITY;
        float   peak  = sink;
        float * score = (float *) at(dst, 0, row, head, seq);
        for (int j = threadIdx.x; j < src.ne[0]; j += blockDim.x) {
            float x = *(float *) at(src, j, row, head, seq) * scale;
            if (mask.data) {
                x += slope * load(at(mask, j, row, head % mask.ne[2], seq % mask.ne[3]), mask.type);
            }
            score[j] = x;
            peak     = fmaxf(peak, x);
        }
        normalize_logits(score, src.ne[0], peak, sink, tmp);
    }
}

extern "C" int device_softmax(device_tensor dst,
                              device_tensor src,
                              device_tensor mask,
                              device_tensor sinks,
                              float         scale,
                              float         bias) {
    int64_t rows = src.ne[1] * src.ne[2] * src.ne[3];
    graph_softmax<<<blocks(rows), 128>>>(dst, src, mask, sinks, scale, bias, rows);
    return cudaGetLastError();
}

__global__ void store_panel(float * packed, device_tensor dst, int width, int first, int rows, int head, int seq) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width * rows; i += gridDim.x * blockDim.x) {
        *(float *) at(dst, i % width, head, first + i / width, seq) = packed[i];
    }
}

extern "C" int device_blas_attention(void *        handle,
                                     float *       scratch,
                                     size_t        bytes,
                                     device_tensor d,
                                     device_tensor q,
                                     device_tensor k,
                                     device_tensor v,
                                     device_tensor mask,
                                     float         scale) {
    if (!handle || !scratch || q.ne[1] < 8 || k.ne[1] > 65536 || q.ne[1] > 65536 || k.ne[2] != v.ne[2]) {
        return -1;
    }
    int    width = q.ne[0], dv = v.ne[0], keys = k.ne[1], queries = q.ne[1];
    size_t base = size_t(keys) * (width + dv), capacity = bytes / sizeof(float), per = width + dv + keys;
    if (capacity < base + per) {
        return -1;
    }
    int    tile = std::min<size_t>(256, (capacity - base) / per);
    float *key = scratch, *val = key + size_t(keys) * width, *query = val + size_t(keys) * dv;
    float *scores = query + size_t(tile) * width, *out = scores + size_t(tile) * keys;
    float  zero = 0, one = 1;
    for (int seq = 0; seq < q.ne[3]; seq++) {
        for (int kh = 0; kh < k.ne[2]; kh++) {
            int e = unpack(k, key, width, 0, keys, kh, seq);
            if (e) {
                return e;
            }
            e = unpack(v, val, dv, 0, keys, kh, seq);
            if (e) {
                return e;
            }
            int group = q.ne[2] / k.ne[2];
            for (int h = kh * group; h < (kh + 1) * group; h++) {
                for (int first = 0; first < queries; first += tile) {
                    int n = std::min(tile, queries - first);
                    e     = unpack(q, query, width, first, n, h, seq);
                    if (e) {
                        return e;
                    }
                    if (cublasSgemm((cublasHandle_t) handle, CUBLAS_OP_T, CUBLAS_OP_N, keys, n, width, &scale, key,
                                    width, query, width, &zero, scores, keys) != CUBLAS_STATUS_SUCCESS) {
                        return cudaErrorLaunchFailure;
                    }
                    softmax_columns<<<n, 128>>>(scores, keys, first, n, mask, h, seq);
                    e = cudaGetLastError();
                    if (e) {
                        return e;
                    }
                    if (cublasSgemm((cublasHandle_t) handle, CUBLAS_OP_N, CUBLAS_OP_N, dv, n, keys, &one, val, dv,
                                    scores, keys, &zero, out, dv) != CUBLAS_STATUS_SUCCESS) {
                        return cudaErrorLaunchFailure;
                    }
                    store_panel<<<blocks((n * dv + 127) / 128), 128>>>(out, d, dv, first, n, h, seq);
                    e = cudaGetLastError();
                    if (e) {
                        return e;
                    }
                }
            }
        }
    }
    return 0;
}

__device__ float unary_value(float x, unary_kind kind, unary_parameters p) {
    switch (kind) {
        case unary_kind::abs: return fabsf(x);
        case unary_kind::sgn: return (x > 0.f) - (x < 0.f);
        case unary_kind::neg: return -x;
        case unary_kind::step: return x > 0.f;
        case unary_kind::tanh: return tanhf(x);
        case unary_kind::elu: return x > 0.f ? x : expm1f(x);
        case unary_kind::relu: return x > 0.f ? x : 0.f;
        case unary_kind::sigmoid: return 1.f / (1.f + expf(-x));
        case unary_kind::gelu: return 0.5f * x * (1.f + tanhf(0.7978845608028654f*x*(1.f+0.044715f*x*x)));
        case unary_kind::gelu_quick: return x / (1.f + expf(-1.702f*x));
        case unary_kind::silu: return x / (1.f + expf(-x));
        case unary_kind::hardswish: return x * fminf(1.f,fmaxf(0.f,(x+3.f)/6.f));
        case unary_kind::hardsigmoid: return fminf(1.f,fmaxf(0.f,(x+3.f)/6.f));
        case unary_kind::exp: return expf(x);
        case unary_kind::expm1: return expf(x)-1.f;
        case unary_kind::softplus: return x > 20.f ? x : log1pf(expf(x));
        case unary_kind::gelu_erf: return 0.5f*x*(1.f+erff(0.7071067811865475f*x));
        case unary_kind::xielu: return x > 0.f ? p.alpha_p*x*x+p.beta*x :
            (expm1f(fminf(x,p.eps))-x)*p.alpha_n+p.beta*x;
        case unary_kind::floor: return floorf(x);
        case unary_kind::ceil: return ceilf(x);
        case unary_kind::round: return roundf(x);
        case unary_kind::trunc: return truncf(x);
    }
    return NAN;
}

__global__ void arange_kernel(float *out,int64_t count,float start,float step) {
    for (int64_t i=blockIdx.x*blockDim.x+threadIdx.x; i<count; i+=(int64_t)gridDim.x*blockDim.x)
        out[i]=__fadd_rn(start,__fmul_rn(step,float(i)));
}

extern "C" int device_arange(device_tensor out,float start,float step) {
    if (!out.ne[0]) return 0;
    arange_kernel<<<blocks((out.ne[0]+127)/128),128>>>((float *)out.data,out.ne[0],start,step);
    return cudaGetLastError();
}

__global__ void pad_kernel(device_tensor out, device_tensor in, padding_offsets padding, bool circular,int64_t n) {
    for (int64_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=(int64_t)gridDim.x*blockDim.x) {
        int64_t rest=i,coords[4];
        bool valid=true;
        for (int dim=0;dim<4;++dim) {
            int64_t pos=rest%out.ne[dim]-padding.left[dim];
            rest/=out.ne[dim];
            if (circular) { pos%=in.ne[dim]; if (pos<0) pos+=in.ne[dim]; }
            else if (pos<0 || pos>=in.ne[dim]) valid=false;
            coords[dim]=pos;
        }
        reinterpret_cast<uint32_t *>(out.data)[i]=valid ?
            *reinterpret_cast<const uint32_t *>(at(in,coords[0],coords[1],coords[2],coords[3])) : 0;
    }
}

extern "C" int device_pad(device_tensor out,device_tensor in,padding_offsets padding,bool circular) {
    int64_t n=out.ne[0]*out.ne[1]*out.ne[2]*out.ne[3];
    if (n) pad_kernel<<<blocks((n+127)/128),128>>>(out,in,padding,circular,n);
    return cudaGetLastError();
}

__global__ void gated_activation(device_tensor out, device_tensor first, device_tensor second,
                                 glu_kind kind, bool swapped, float alpha, float limit, int64_t n) {
    for (int64_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=(int64_t)gridDim.x*blockDim.x) {
        int64_t row=i/out.ne[0], x=i%out.ne[0], y=row%out.ne[1], plane=row/out.ne[1];
        int64_t z=plane%out.ne[2], w=plane/out.ne[2];
        const int64_t half=out.ne[0];
        float gate=load(at(first,x+(swapped?half:0),y,z,w),first.type);
        float up=second.data ? load(at(second,x,y,z,w),second.type) :
                               load(at(first,x+(swapped?0:half),y,z,w),first.type);
        switch (kind) {
            case glu_kind::reglu: gate=unary_value(gate,unary_kind::relu,{}); break;
            case glu_kind::geglu: gate=unary_value(gate,unary_kind::gelu,{}); break;
            case glu_kind::geglu_erf: gate=unary_value(gate,unary_kind::gelu_erf,{}); break;
            case glu_kind::geglu_quick: gate=unary_value(gate,unary_kind::gelu_quick,{}); break;
            case glu_kind::swiglu: gate=unary_value(gate,unary_kind::silu,{}); break;
            case glu_kind::swiglu_oai:
            case glu_kind::swiglu_clamp:
                gate=gate>limit ? limit : gate;
                up=up>limit ? limit : (up< -limit ? -limit : up);
                if (kind==glu_kind::swiglu_oai) {
                    gate=gate/(1.f+expf(-alpha*gate));
                    up+=1.f;
                } else {
                    gate=unary_value(gate,unary_kind::silu,{});
                }
                break;
        }
        store(at(out,x,y,z,w),out.type,gate*up);
    }
}

extern "C" int device_glu(device_tensor out, device_tensor gate, device_tensor up, glu_kind kind,
                          bool swapped, float alpha, float limit) {
    int64_t count=out.ne[0]*out.ne[1]*out.ne[2]*out.ne[3];
    gated_activation<<<blocks((count+127)/128),128>>>(out,gate,up,kind,swapped && !up.data,alpha,limit,count);
    return cudaGetLastError();
}

__global__ void unary_kernel(device_tensor out, device_tensor src, unary_kind kind, unary_parameters p, int64_t n) {
    for (int64_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=(int64_t)gridDim.x*blockDim.x) {
        int64_t row=i/out.ne[0], x=i%out.ne[0], y=row%out.ne[1], plane=row/out.ne[1];
        int64_t z=plane%out.ne[2], w=plane/out.ne[2];
        store(at(out,x,y,z,w),out.type,unary_value(load(at(src,x,y,z,w),src.type),kind,p));
    }
}

extern "C" int device_unary(device_tensor dst, device_tensor src, unary_kind kind, unary_parameters params) {
    int64_t n=dst.ne[0]*dst.ne[1]*dst.ne[2]*dst.ne[3];
    unary_kernel<<<blocks((n+127)/128),128>>>(dst,src,kind,params,n);
    return cudaGetLastError();
}

__global__ void conv_kernel(device_tensor dst, device_tensor src, device_tensor weights, int64_t n) {
    for (int64_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=(int64_t)gridDim.x*blockDim.x) {
        int64_t channel=i%dst.ne[0], row=i/dst.ne[0], token=row%dst.ne[1], seq=row/dst.ne[1];
        float sum=0.f;
        for (int64_t j=0; j<weights.ne[0]; ++j) {
            sum+=load(at(src,token+j,channel,seq,0),fp32)*load(at(weights,j,channel,0,0),fp32);
        }
        store(at(dst,channel,token,seq,0),fp32,sum);
    }
}

extern "C" int device_ssm_conv(device_tensor dst, device_tensor src, device_tensor weights) {
    int64_t n=dst.ne[0]*dst.ne[1]*dst.ne[2];
    conv_kernel<<<blocks((n+127)/128),128>>>(dst,src,weights,n);
    return cudaGetLastError();
}

__global__ void delta_kernel(device_tensor dst, device_tensor q, device_tensor k, device_tensor v,
                             device_tensor gate, device_tensor beta, device_tensor initial, int snapshots) {
    __shared__ float scratch[128];
    const int64_t width=v.ne[0], heads=v.ne[1], tokens=v.ne[2], sequences=v.ne[3];
    const int64_t rows=width*heads*sequences, snapshot_size=rows*width;
    float *scores=(float *)dst.data, *states=scores+rows*tokens;
    for (int64_t row=blockIdx.x; row<rows; row+=gridDim.x) {
        int64_t j=row%width, h=row/width%heads, b=row/(width*heads);
        float *work=states+row*width;
        for (int64_t i=threadIdx.x; i<width; i+=blockDim.x)
            work[i]=load(at(initial,i,j,h,b),fp32);
        for (int64_t t=0; t<tokens; ++t) {
            const float *keys=(const float *)at(k,0,h%k.ne[1],t,b/(sequences/k.ne[3]));
            const float *queries=(const float *)at(q,0,h%q.ne[1],t,b/(sequences/q.ne[3]));
            const float *decay=(const float *)at(gate,0,h,t,b);
            float product=0.f;
            for (int64_t i=threadIdx.x; i<width; i+=blockDim.x) {
                work[i]*=expf(decay[gate.ne[0]==1 ? 0 : i]);
                product+=work[i]*keys[i];
            }
            float delta=(load(at(v,j,h,t,b),fp32)-sum_block(product,scratch))*load(at(beta,0,h,t,b),fp32);
            float score=0.f;
            int64_t slot=tokens-1-t;
            for (int64_t i=threadIdx.x; i<width; i+=blockDim.x) {
                work[i]+=keys[i]*delta;
                score+=work[i]*queries[i];
                if (slot>0 && slot<snapshots) work[slot*snapshot_size+i]=work[i];
            }
            score=sum_block(score,scratch);
            if (threadIdx.x==0) scores[((b*tokens+t)*heads+h)*width+j]=score/sqrtf((float)width);
        }
    }
}

extern "C" int device_delta_net(device_tensor dst, device_tensor q, device_tensor k, device_tensor v,
                                device_tensor gate, device_tensor beta, device_tensor state, int snapshots) {
    delta_kernel<<<blocks(v.ne[0]*v.ne[1]*v.ne[3]),128>>>(dst,q,k,v,gate,beta,state,snapshots);
    return cudaGetLastError();
}

// Match ggml_vec_argmax_f32, including its last-index tie rule. On a row
// containing NaN use the sequential CPU comparison order.
__global__ void argmax_rows(device_tensor dst, device_tensor src) {
    __shared__ float values[128];
    __shared__ int indices[128], nonfinite;
    const int lane=threadIdx.x;
    for (int64_t row=blockIdx.x; row<src.ne[1]; row+=gridDim.x) {
        if (lane==0) nonfinite=0;
        __syncthreads();
        float best=-INFINITY;
        int index=-1;
        for (int64_t x=lane; x<src.ne[0]; x+=blockDim.x) {
            float value=load(at(src,x,row,0,0),fp32);
            if (isnan(value)) atomicExch(&nonfinite,1);
            if (value>=best) { best=value; index=int(x); }
        }
        values[lane]=best;
        indices[lane]=index;
        __syncthreads();
        for (int stride=64; stride; stride/=2) {
            if (lane<stride && (values[lane+stride]>values[lane] ||
                (values[lane+stride]==values[lane] && indices[lane+stride]>indices[lane]))) {
                values[lane]=values[lane+stride];
                indices[lane]=indices[lane+stride];
            }
            __syncthreads();
        }
        if (lane==0) {
            if (nonfinite) {
                best=-INFINITY;
                index=0;
                for (int64_t x=0; x<src.ne[0]; ++x) {
                    float value=load(at(src,x,row,0,0),fp32);
                    best=best>value ? best : value;
                    if (best==value) index=int(x);
                }
            } else index=indices[0];
            *(int *)at(dst,row,0,0,0)=index;
        }
        __syncthreads();
    }
}

extern "C" int device_argmax(device_tensor dst, device_tensor src) {
    argmax_rows<<<blocks(src.ne[1]),128>>>(dst,src);
    return cudaGetLastError();
}

__global__ void rgb_kernel(const uint8_t *input, float *output, size_t elements, rgb_parameters p) {
    for (size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<elements; i+=(size_t)gridDim.x*blockDim.x) {
        float unit=__fdiv_rn((float)input[i],255.f);
        output[i]=__fdiv_rn(__fsub_rn(unit,p.mean[i%3]),p.deviation[i%3]);
    }
}

extern "C" int device_rgb_normalize(const uint8_t *input, float *output, size_t elements, rgb_parameters p) {
    rgb_kernel<<<blocks((elements+127)/128),128>>>(input,output,elements,p);
    return cudaGetLastError();
}

__global__ void resample_axis(const uint8_t *src,uint8_t *dst,int src_width,int width,int height,
                              bool vertical,int taps,const int *bounds,const int32_t *weights) {
    int64_t n=int64_t(width)*height*3;
    for (int64_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=int64_t(gridDim.x)*blockDim.x) {
        int x=int(i/3%width), y=int(i/(3LL*width)), channel=int(i%3), coord=vertical ? y : x;
        int start=bounds[2*coord], count=bounds[2*coord+1];
        int64_t index=vertical ? (int64_t(start)*src_width+x)*3+channel :
                                 (int64_t(y)*src_width+start)*3+channel;
        int64_t step=vertical ? 3LL*src_width : 3;
        int sum=1<<21;
        for (int j=0;j<count;++j) sum+=src[index+step*j]*weights[int64_t(coord)*taps+j];
        dst[i]=static_cast<uint8_t>(min(255,max(0,sum>>22)));
    }
}

extern "C" int device_resample_axis(const uint8_t *src,uint8_t *dst,int src_width,int width,int height,
                                    bool vertical,int taps,const int *bounds,const int32_t *weights) {
    resample_axis<<<blocks((int64_t(width)*height*3+127)/128),128>>>(src,dst,src_width,width,height,vertical,taps,bounds,weights);
    return cudaGetLastError();
}

__device__ int64_t clamp_coordinate(int64_t x,int64_t size) {
    return x<0 ? 0 : x>=size ? size-1 : x;
}

__device__ float cubic_weight(float x) {
    x=fabsf(x);
    return x<=1 ? (1.25f*x-2.25f)*x*x+1.f : ((-0.75f*x+3.75f)*x-6.f)*x+3.f;
}

__global__ void interpolate_kernel(device_tensor dst,device_tensor src,int mode,bool align,bool aa,int64_t n) {
    float sx=float(dst.ne[0])/src.ne[0], sy=float(dst.ne[1])/src.ne[1];
    if (align && src.ne[0]>1 && dst.ne[0]>1) sx=float(dst.ne[0]-1)/(src.ne[0]-1);
    if (align && src.ne[1]>1 && dst.ne[1]>1) sy=float(dst.ne[1]-1)/(src.ne[1]-1);
    float offset=align ? 0.f : 0.5f;
    for (int64_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=int64_t(gridDim.x)*blockDim.x) {
        int64_t x=i%dst.ne[0], row=i/dst.ne[0], y=row%dst.ne[1], plane=row/dst.ne[1];
        int64_t z=plane%dst.ne[2], w=plane/dst.ne[2];
        int64_t iz=clamp_coordinate(int64_t(z/(float(dst.ne[2])/src.ne[2])),src.ne[2]);
        int64_t iw=clamp_coordinate(int64_t(w/(float(dst.ne[3])/src.ne[3])),src.ne[3]);
        float value=0.f;
        if (mode==0) {
            value=load(at(src,clamp_coordinate(int64_t(x/sx),src.ne[0]),clamp_coordinate(int64_t(y/sy),src.ne[1]),iz,iw),fp32);
        } else if (mode==1 && aa) {
            float cx=(x+offset)/sx, cy=(y+offset)/sy;
            float rx=fmaxf(1.f,1.f/sx), ry=fmaxf(1.f,1.f/sy), sum=0.f;
            int64_t x0=clamp_coordinate(int64_t(cx-rx+offset),src.ne[0]), y0=clamp_coordinate(int64_t(cy-ry+offset),src.ne[1]);
            for (int64_t j=y0;j<src.ne[1] && j<int64_t(cy+ry+offset);++j) {
                float wy=fmaxf(1.f-fabsf((j-cy+offset)*(1.f/ry)),0.f);
                for (int64_t k=x0;k<src.ne[0] && k<int64_t(cx+rx+offset);++k) {
                    float weight=wy*fmaxf(1.f-fabsf((k-cx+offset)*(1.f/rx)),0.f);
                    if (weight>0.f) { value+=weight*load(at(src,k,j,iz,iw),fp32); sum+=weight; }
                }
            }
            if (sum>0.f) value/=sum;
        } else {
            float fx=(x+offset)/sx-offset, fy=(y+offset)/sy-offset;
            int64_t x0=int64_t(floorf(fx)), y0=int64_t(floorf(fy));
            float dx=fx-x0, dy=fy-y0;
            int first=mode==2 ? -1 : 0, last=mode==2 ? 2 : 1;
            for (int j=first;j<=last;++j) {
                float line=0.f;
                for (int k=first;k<=last;++k) {
                    float wx=mode==2 ? cubic_weight(k-dx) : (k ? dx : 1.f-dx);
                    line+=wx*load(at(src,clamp_coordinate(x0+k,src.ne[0]),clamp_coordinate(y0+j,src.ne[1]),iz,iw),fp32);
                }
                value+=line*(mode==2 ? cubic_weight(j-dy) : (j ? dy : 1.f-dy));
            }
        }
        store(at(dst,x,y,z,w),fp32,value);
    }
}

extern "C" int device_interpolate(device_tensor dst,device_tensor src,int mode,bool align,bool antialias) {
    int64_t n=dst.ne[0]*dst.ne[1]*dst.ne[2]*dst.ne[3];
    interpolate_kernel<<<blocks((n+127)/128),128>>>(dst,src,mode,align,antialias,n);
    return cudaGetLastError();
}

// Sort indirect indices. Equal keys use input order. NaNs follow all numbers.
__device__ bool comes_first(device_tensor in,int64_t row,int a,int b,bool desc) {
    int64_t y=row%in.ne[1], z=row/in.ne[1]%in.ne[2], w=row/(in.ne[1]*in.ne[2]);
    float x=load(at(in,a,y,z,w),in.type), v=load(at(in,b,y,z,w),in.type);
    if (isnan(x) || isnan(v)) return isnan(x)==isnan(v) ? a<b : !isnan(x);
    return x==v ? a<b : (desc ? x>v : x<v);
}

// All comparator pairs in each odd-even merge stage are independent. A
// sentinel after the last element always sorts last and needs no storage.
__device__ void sort_indices(device_tensor in,int64_t row,int *out,int64_t n,bool desc) {
    for (int64_t size=1;size<n;size*=2) for (int64_t gap=size;gap;gap/=2) {
        for (int64_t pair=threadIdx.x; pair<(n+1)/2; pair+=blockDim.x) {
            int64_t a=(gap%size)+2*gap*(pair/gap)+pair%gap, b=a+gap;
            if (b<n && a/(2*size)==b/(2*size) && comes_first(in,row,out[b],out[a],desc)) {
                int t=out[a]; out[a]=out[b]; out[b]=t;
            }
        }
        __syncthreads();
    }
}

__global__ void rank_kernel(device_tensor out,device_tensor in,bool desc,int64_t rows) {
    int64_t n=in.ne[0], k=out.ne[0];
    for (int64_t row=blockIdx.x;row<rows;row+=gridDim.x) {
        int *ids=reinterpret_cast<int *>(out.data)+row*k;
        for (int64_t i=threadIdx.x;i<k;i+=blockDim.x) ids[i]=int(i);
        __syncthreads();
        if (k<n && !threadIdx.x) {
            // A worst-first heap bounds top-k storage to the output itself.
            // The sift loop also handles k=1 and odd tails.
            for (int64_t pass=k/2-1;pass>=-(n-k);--pass) {
                int64_t root=pass;
                if (pass<0) {
                    int incoming=int(k-1-pass);
                    if (!comes_first(in,row,incoming,ids[0],desc)) continue;
                    ids[0]=incoming; root=0;
                }
                int value=ids[root];
                for (int64_t child=2*root+1;child<k;child=2*root+1) {
                    if (child+1<k && comes_first(in,row,ids[child],ids[child+1],desc)) ++child;
                    if (!comes_first(in,row,value,ids[child],desc)) break;
                    ids[root]=ids[child]; root=child;
                }
                ids[root]=value;
            }
        }
        __syncthreads();
        sort_indices(in,row,ids,k,desc);
        __syncthreads();
    }
}

extern "C" int device_rank(device_tensor out,device_tensor in,bool desc) {
    int64_t rows=out.ne[1]*out.ne[2]*out.ne[3];
    rank_kernel<<<blocks(rows),128>>>(out,in,desc,rows);
    return cudaGetLastError();
}

__global__ void cumulative_rows(device_tensor out,device_tensor in,int64_t rows) {
    for (int64_t row=blockIdx.x*blockDim.x+threadIdx.x;row<rows;row+=(int64_t)gridDim.x*blockDim.x) {
        int64_t y=row%in.ne[1], z=row/in.ne[1]%in.ne[2], w=row/(in.ne[1]*in.ne[2]);
        float sum=0;
        for (int64_t x=0;x<in.ne[0];++x) {
            sum+=load(at(in,x,y,z,w),in.type);
            store(at(out,x,y,z,w),out.type,sum);
        }
    }
}

__global__ void reduce_all(device_tensor out,device_tensor in,int64_t n) {
    __shared__ double partials[128];
    double sum=0;
    for (int64_t i=threadIdx.x;i<n;i+=blockDim.x) {
        int64_t row=i/in.ne[0];
        sum+=load(at(in,i%in.ne[0],row%in.ne[1],row/in.ne[1]%in.ne[2],row/(in.ne[1]*in.ne[2])),in.type);
    }
    partials[threadIdx.x]=sum;
    __syncthreads();
    for (unsigned width=blockDim.x/2;width;width/=2) {
        if (threadIdx.x<width) partials[threadIdx.x]+=partials[threadIdx.x+width];
        __syncthreads();
    }
    if (!threadIdx.x) store(out.data,out.type,float(partials[0]));
}

extern "C" int device_reduce(device_tensor out,device_tensor in,bool prefix) {
    int64_t rows=in.ne[1]*in.ne[2]*in.ne[3];
    if (prefix) cumulative_rows<<<blocks((rows+127)/128),128>>>(out,in,rows);
    else reduce_all<<<1,128>>>(out,in,rows*in.ne[0]);
    return cudaGetLastError();
}

extern "C" int device_clamp(device_tensor out,device_tensor in,float lo,float hi) {
    int64_t n=out.ne[0]*out.ne[1]*out.ne[2]*out.ne[3];
    elementwise<<<blocks((n+127)/128),128>>>(clamp_value,out,in,{},lo,hi,n);
    return cudaGetLastError();
}
