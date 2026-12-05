// Exercise ggml's actual buffer interface and graph dispatcher on both
// backends. Two independent sequences have different rows and masks.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

static std::vector<float> run(ggml_backend_t backend, bool device, int tokens, bool indexed = false, bool yarn = false, bool extended = false) {
    auto ctx       = ggml_init({ 4 << 20, nullptr, true });
    auto input     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 2, tokens, 2);
    auto pos       = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tokens * 4);
    auto residual  = ggml_rms_norm(ctx, input, 1e-5f);
    auto sum       = ggml_add(ctx, residual, input);
    auto activated = ggml_silu(ctx, sum);
    int  sect[4]   = { 4, 6, 4, 2 };
    auto rotated =
        ggml_rope_multi(ctx, activated, pos, nullptr, 32, sect, GGML_ROPE_TYPE_MROPE, 2048, 10000, yarn ? 0.25f : 1.f, yarn ? 0.8f : 0.f, 1, 32, 1);
    // [D,H,T,S] -> [D,T,H,S], retain real non-contiguous strides
    auto q       = ggml_permute(ctx, rotated, 0, 2, 1, 3);
    auto src     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, tokens, 1, 2);
    auto ids     = ggml_new_tensor_3d(ctx, GGML_TYPE_I64, tokens, 1, 2);
    int  cap     = tokens + 5;
    auto cache   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, cap, 1, 2);
    auto row_map = indexed ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cap, 2) : nullptr;
    auto writes  = ggml_set_rows(ctx, cache, src, ids);
    auto mask    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cap, tokens, 1, 2);
    auto flat    = indexed ? ggml_reshape_2d(ctx, writes, 32, cap * 2) : writes;
    const float bias = extended ? 3.f : 0.f, softcap = extended ? 0.75f : 0.f;
    auto out = indexed ? ggml_flash_attn_ext_rows(ctx, q, flat, flat, mask, row_map, 0.176776695f, bias, softcap) :
                         ggml_flash_attn_ext(ctx, q, writes, writes, mask, 0.176776695f, bias, softcap);
    auto sinks = extended ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, q->ne[2]) : nullptr;
    if (sinks) ggml_flash_attn_ext_add_sinks(out, sinks);
    auto graph   = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        throw std::runtime_error("buffer allocation failed");
    }
    ggml_backend_buffer_clear(buf, 0);
    std::vector<float> in(ggml_nelements(input)), vals(ggml_nelements(src));
    for (size_t i = 0; i < in.size(); i++) {
        in[i] = std::sin(i * 0.031f);
    }
    for (size_t i = 0; i < vals.size(); i++) {
        vals[i] = std::cos(i * 0.077f);
    }
    std::vector<int> positions(tokens * 4);
    for (int i = 0; i < tokens * 4; i++) {
        positions[i] = i % 127;
    }
    std::vector<int64_t>     indexes(tokens * 2);
    std::vector<ggml_fp16_t> masking(ggml_nelements(mask), ggml_fp32_to_fp16(-INFINITY));
    for (int sequence = 0; sequence < 2; sequence++) {
        for (int i = 0; i < tokens; i++) {
            indexes[sequence * tokens + i] = (sequence ? tokens - i : i) + 1;
            for (int j = 0; j <= i; j++) {
                masking[(sequence * tokens + i) * cap + indexes[sequence * tokens + j]] = ggml_fp32_to_fp16(0);
            }
        }
    }
    if (sinks) {
        const float logit[] = {-0.5f, 1.25f};
        ggml_backend_tensor_set(sinks, logit, 0, sizeof(logit));
        for (size_t i=0; i<masking.size(); ++i) {
            if (std::isfinite(ggml_fp16_to_fp32(masking[i]))) masking[i] = ggml_fp32_to_fp16(-0.125f*(i%9));
        }
        std::fill_n(masking.begin(), cap, ggml_fp32_to_fp16(-INFINITY));
    }
    if (row_map) {
        std::vector<int32_t> map(cap * 2);
        for (int seq = 0; seq < 2; seq++) {
            for (int row = 0; row < cap; row++) {
                map[seq * cap + row] = row >= tokens + 2 ? -1 : seq * cap + row;
            }
        }
        ggml_backend_tensor_set(row_map, map.data(), 0, ggml_nbytes(row_map));
    }
    ggml_backend_tensor_set(src, vals.data(), 0, ggml_nbytes(src));
    ggml_backend_tensor_set(input, in.data(), 0, ggml_nbytes(input));
    ggml_backend_tensor_set(ids, indexes.data(), 0, ggml_nbytes(ids));
    ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
    ggml_backend_tensor_set(mask, masking.data(), 0, ggml_nbytes(mask));
    for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
        if (!ggml_backend_supports_op(backend, ggml_graph_node(graph, i))) {
            throw std::runtime_error("unexpected fallback in graph");
        }
    }
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("graph failed");
    }
    std::vector<float> result(ggml_nelements(out));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    if (device && ggml_backend_buffer_is_host(buf)) {
        throw std::runtime_error("expected device allocation");
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return result;
}

static std::vector<float> vision(ggml_backend_t backend) {
    auto ctx       = ggml_init({ 2 << 20, nullptr, true });
    auto image     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 15, 11, 2, 1);
    auto filter    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 2, 2, 16);
    auto conv      = ggml_conv_2d(ctx, filter, image, 2, 1, 1, 0, 2, 1);
    auto embedding = ggml_cont(ctx, ggml_permute(ctx, conv, 1, 2, 0, 3));
    auto flattened = ggml_reshape_3d(ctx, embedding, 16, 1, conv->ne[0] * conv->ne[1]);
    auto ids       = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, flattened->ne[2] * 4);
    int  sizes[4]  = { 4, 4, 4, 4 };
    auto rotated =
        ggml_rope_multi(ctx, flattened, ids, nullptr, 8, sizes, GGML_ROPE_TYPE_VISION, 2048, 10000, 1, 0, 1, 32, 1);
    auto nonlinear = ggml_gelu_erf(ctx, ggml_norm(ctx, rotated, 1e-5f));
    auto result    = ggml_swiglu_split(ctx, nonlinear, rotated);
    auto graph     = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        throw std::runtime_error("vision allocation failed");
    }
    std::vector<float>       pixels(ggml_nelements(image));
    std::vector<ggml_fp16_t> weights(ggml_nelements(filter));
    std::vector<int>         positions(ggml_nelements(ids));
    for (size_t i = 0; i < pixels.size(); i++) {
        pixels[i] = std::sin(.03 * i);
    }
    for (size_t i = 0; i < weights.size(); i++) {
        weights[i] = ggml_fp32_to_fp16(std::sin(.12 * i) * .25);
    }
    for (size_t i = 0; i < positions.size(); i++) {
        positions[i] = int(i % 17);
    }
    ggml_backend_tensor_set(image, pixels.data(), 0, ggml_nbytes(image));
    ggml_backend_tensor_set(filter, weights.data(), 0, ggml_nbytes(filter));
    ggml_backend_tensor_set(ids, positions.data(), 0, ggml_nbytes(ids));
    for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
        if (!ggml_backend_supports_op(backend, ggml_graph_node(graph, i))) {
            throw std::runtime_error("unsupported vision operation");
        }
    }
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("vision graph failed");
    }
    std::vector<float> out(ggml_nelements(result));
    ggml_backend_tensor_get(result, out.data(), 0, ggml_nbytes(result));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static void strict_placement(ggml_backend_t gpu, ggml_backend_t cpu) {
    auto ctx = ggml_init({ 1 << 20, nullptr, true });
    auto x   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    auto src = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    auto y   = ggml_silu(ctx, x);
    ggml_set_name(y, "placement-test");
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_backend_t backends[] = { gpu, cpu };
    auto           sched      = ggml_backend_sched_new(backends, nullptr, 2, 512, false, true);
    ggml_backend_sched_set_tensor_backend(sched, y, cpu);
    if (!ggml_backend_sched_alloc_graph(sched, graph)) {
        throw std::runtime_error("strict graph allocation failed");
    }
    setenv("KEPLER_STRICT_PREFIX", "placement-test", 1);
    if (ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS) {
        throw std::runtime_error("strict allowed CPU node");
    }
    unsetenv("KEPLER_STRICT_PREFIX");
    float input[] = { 1, 2, 3, 4 };
    ggml_backend_tensor_set(x, input, 0, sizeof input);
    if (ggml_backend_sched_graph_compute(sched, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("permissive retry failed");
    }
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(src);
    ggml_free(ctx);
    std::puts("scheduler strict placement refused CPU node before execution; permissive retry passed");
}

static void packed(ggml_backend_t gpu, ggml_type type, int rows) {
    auto          ctx   = ggml_init({ 2 << 20, nullptr, true });
    constexpr int width = 512, channels = 19;
    auto          w        = ggml_new_tensor_2d(ctx, type, width, channels);
    auto          x        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    auto          out      = ggml_mul_mat(ctx, w, x);
    auto          ids      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
    auto          selected = ggml_get_rows(ctx, w, ids);
    auto          graph    = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, selected);
    ggml_build_forward_expand(graph, out);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buf) {
        throw std::runtime_error("packed allocation failed");
    }
    std::vector<float> original(width * channels), weights(original.size()), input(width * rows);
    for (size_t i = 0; i < original.size(); i++) {
        original[i] = std::sin(i * .019) * .75 + std::cos(i * .024) * .125;
    }
    for (size_t i = 0; i < input.size(); i++) {
        input[i] = std::sin(i * .071) * .4;
    }
    const char *rounding = std::getenv("KEPLER_CPU_KV_ROUNDING");
    const char *activation = std::getenv("KEPLER_Q8_ACTIVATIONS");
    bool k_reference = (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) &&
                       rounding && !std::strcmp(rounding, "1") && activation && !std::strcmp(activation, "1");
    if (k_reference) {
        std::fill(input.begin(), input.begin()+256, 0.f);
        input[256 + 7] = -.5f;
        input[256 + 12] = .5f;
    }
    std::vector<unsigned char> encoded(ggml_nbytes(w));
    auto n = ggml_quantize_chunk(type, original.data(), encoded.data(), 0, channels, width, nullptr);
    if (n != encoded.size()) {
        throw std::runtime_error("quantized block size");
    }
    ggml_get_type_traits(type)->to_float(encoded.data(), weights.data(), weights.size());
    int32_t index[] = { 18, 1, 13 };
    ggml_backend_tensor_set(w, encoded.data(), 0, encoded.size());
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(ids, index, 0, sizeof index);
    if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("packed graph failure");
    }
    std::vector<float> vals(width * 3), prod(channels * rows);
    ggml_backend_tensor_get(selected, vals.data(), 0, ggml_nbytes(selected));
    ggml_backend_tensor_get(out, prod.data(), 0, ggml_nbytes(out));
    for (int j = 0; j < 3; j++) {
        for (int k = 0; k < width; k++) {
            if (vals[j * width + k] != weights[index[j] * width + k]) {
                throw std::runtime_error("gather/dequant mismatch");
            }
        }
    }
    // The optional Q8 activation policy follows the pinned x86 AVX path.
    // Derive the oracle scale with ggml's FP16 conversion and nearest-even rounding.
    const char * parity = std::getenv("KEPLER_Q8_ACTIVATIONS");
    if (parity && std::strcmp(parity, "1") == 0 && (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0)) {
        for (size_t i = 0; i < input.size(); i += 32) {
            float peak = 0;
            for (int j = 0; j < 32; j++) {
                peak = std::max(peak, std::abs(input[i + j]));
            }
            const float gain  = peak ? 127.f / peak : 0;
            const float scale = ggml_fp16_to_fp32(ggml_fp32_to_fp16(peak / 127.f));
            for (int j = 0; j < 32; j++) {
                input[i + j] = std::nearbyint(input[i + j] * gain) * scale;
            }
        }
    }
    if (k_reference) {
        for (size_t i=0; i<input.size(); i+=256) {
            float extreme=0;
            for (size_t j=0; j<256; ++j) {
                if (std::abs(input[i+j])>std::abs(extreme)) extreme=input[i+j];
            }
            if (!extreme) continue;
            float gain=-127.f/extreme, scale=1.f/gain;
            for (size_t j=0; j<256; ++j) {
                input[i+j]=std::min(127.f,std::nearbyint(input[i+j]*gain))*scale;
            }
        }
    }
    double worst = 0;
    for (int row = 0; row < rows; row++) {
        for (int col = 0; col < channels; col++) {
            double ref = 0;
            for (int k = 0; k < width; k++) {
                ref += double(weights[col * width + k]) * input[row * width + k];
            }
            double err = std::abs(prod[row * channels + col] - ref);
            if (!std::isfinite(err) || err > 0.0001) {
                throw std::runtime_error("packed projection mismatch");
            }
            worst = std::max(worst, err);
        }
    }
    std::printf("%s rows=%d exact gather, GEMM max abs=%g\n", ggml_type_name(type), rows, worst);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// Masked ordinary attention also occurs when the frontend disables flash
// attention. Test its softmax independently, including an in-place alias.
static std::vector<float> softmax_test(ggml_backend_t backend, bool inplace, bool with_sink) {
    auto ctx   = ggml_init({ 2 << 20, nullptr, true });
    auto src   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 257, 7, 3, 2);
    auto mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 257, 9, 1, 2);
    auto sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
    auto out   = inplace ? ggml_soft_max_ext_inplace(ctx, src, mask, 0.37f, 2.5f) :
                           ggml_soft_max_ext(ctx, src, mask, 0.37f, 2.5f);
    if (with_sink) {
        ggml_soft_max_add_sinks(out, sinks);
    }
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        throw std::runtime_error("softmax test allocation");
    }
    std::vector<float> values(ggml_nelements(src));
    for (size_t i = 0; i < values.size(); i++) {
        values[i] = 12.f * std::sin(i * .037);
    }
    std::vector<ggml_fp16_t> bias(ggml_nelements(mask));
    for (size_t i = 0; i < bias.size(); i++) {
        bias[i] = ggml_fp32_to_fp16(i % 11 == 0 ? -INFINITY : (i % 31) * 0.1f);
    }
    float sk[] = { -.73f, .4f, 2.3f };
    ggml_backend_tensor_set(src, values.data(), 0, ggml_nbytes(src));
    ggml_backend_tensor_set(mask, bias.data(), 0, ggml_nbytes(mask));
    ggml_backend_tensor_set(sinks, sk, 0, sizeof sk);
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("softmax graph");
    }
    ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return values;
}

static void check_failure(ggml_backend_t gpu) {
    auto ctx    = ggml_init({ 1 << 20, nullptr, true });
    auto target = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
    auto update = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
    auto ids    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    auto out    = ggml_set_rows(ctx, target, update, ids);
    auto graph  = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buf) {
        throw std::runtime_error("initial allocation");
    }
    ggml_backend_buffer_clear(buf, 0);
    int32_t ix[]     = { 1, 4 };
    float   values[] = { 1, 2, 3, 4, 5, 6, 7, 8 }, readback[16];
    ggml_backend_tensor_set(update, values, 0, sizeof values);
    ggml_backend_tensor_set(ids, ix, 0, sizeof ix);
    if (ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS) {
        throw std::runtime_error("accepted invalid KV index");
    }
    ggml_backend_tensor_get(target, readback, 0, sizeof readback);
    for (float v : readback) {
        if (v != 0) {
            throw std::runtime_error("partial KV write");
        }
    }
    ix[1] = 3;
    ggml_backend_tensor_set(ids, ix, 0, sizeof ix);
    if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("recovery failed");
    }
    ggml_backend_tensor_get(target, readback, 0, sizeof readback);
    if (std::memcmp(readback + 4, values, 16) || std::memcmp(readback + 12, values + 4, 16)) {
        throw std::runtime_error("recovered KV mismatch");
    }
    if (setenv("KEPLER_DEVICE_MIB", "0", 1) != 0) {
        throw std::runtime_error("setenv");
    }
    auto buft = ggml_backend_get_default_buffer_type(gpu);
    if (ggml_backend_buft_alloc_buffer(buft, 4096)) {
        throw std::runtime_error("allocation should be refused");
    }
    unsetenv("KEPLER_DEVICE_MIB");
    if (std::getenv("KEPLER_TEST_ALLOCATOR")) {
        if (ggml_backend_buft_alloc_buffer(buft, 1234567)) {
            throw std::runtime_error("test allocator did not refuse");
        }
        if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("next graph failed after actual cudaMalloc refusal");
        }
        ggml_backend_tensor_get(target, readback, 0, sizeof readback);
        if (std::memcmp(readback + 4, values, 16) || std::memcmp(readback + 12, values + 4, 16)) {
            throw std::runtime_error("allocation recovery changed KV");
        }
        std::puts("actual cudaMalloc refusal followed by successful graph and exact KV");
    }
    auto retry = ggml_backend_buft_alloc_buffer(buft, 4096);
    if (!retry) {
        throw std::runtime_error("allocation retry failed");
    }
    ggml_backend_buffer_free(retry);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::puts("invalid indexed write preserved original cache; valid retry and allocation retry passed");
}

static void check_cache_scale(ggml_backend_t backend, bool inplace, ggml_type type) {
    auto ctx = ggml_init({1 << 20, nullptr, true});
    auto all = ggml_new_tensor_2d(ctx, type, 12, 3);
    const size_t scalar = ggml_type_size(type);
    auto view = ggml_view_2d(ctx, all, 6, 3, all->nb[1], 3 * scalar);
    auto result = inplace ? ggml_scale_bias_inplace(ctx, view, -0.5f, 1.25f)
                          : ggml_scale_bias(ctx, view, -0.5f, 1.25f);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) throw std::runtime_error("cache scale allocation failed");
    std::vector<float> input(36);
    std::vector<ggml_fp16_t> half(36);
    for (unsigned i=0; i<input.size(); i++) {
        input[i] = int(i)-11.f;
        half[i] = ggml_fp32_to_fp16(input[i]);
    }
    ggml_backend_tensor_set(all, type == GGML_TYPE_F32 ? (void*)input.data() : (void*)half.data(), 0, ggml_nbytes(all));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("cache scale compute failed");
    auto read = [&](ggml_tensor * t, size_t offset) {
        if (type == GGML_TYPE_F32) {
            float x;
            ggml_backend_tensor_get(t, &x, offset, sizeof x);
            return x;
        }
        ggml_fp16_t x;
        ggml_backend_tensor_get(t, &x, offset, sizeof x);
        return ggml_fp16_to_fp32(x);
    };
    for (int row=0; row<3; ++row) {
        for (int col=0; col<12; ++col) {
            float x = input[row*12+col];
            const bool selected = col>=3 && col<9;
            if (selected && read(result, row*result->nb[1]+(col-3)*scalar) != x*-0.5f+1.25f)
                throw std::runtime_error("incorrect affine scale");
            if (read(all, (row*12+col)*scalar) != (selected && inplace ? x*-0.5f+1.25f : x))
                throw std::runtime_error("cache scale modified unexpected elements");
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void check_concat(ggml_backend_t gpu, ggml_type type, int axis) {
    auto ctx = ggml_init({1 << 20, nullptr, true});
    const size_t width = ggml_type_size(type);
    auto parent = ggml_new_tensor_4d(ctx, type, 7, 5, 4, 4);
    int64_t first[4] = {3, 2, 2, 2}, second[4] = {3, 2, 2, 2};
    second[axis] = 1;
    auto view = [&](const int64_t *shape, size_t offset) {
        return ggml_view_4d(ctx, parent, shape[0], shape[1], shape[2], shape[3],
                            parent->nb[1], parent->nb[2], parent->nb[3], offset);
    };
    auto left = view(first, width);
    auto right = view(second, 2 * width + parent->nb[1]);
    auto output = ggml_concat(ctx, left, right, axis);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buf) throw std::runtime_error("concat buffer allocation failed");
    std::vector<uint8_t> input(ggml_nbytes(parent)), actual(ggml_nbytes(output));
    for (size_t i=0; i<input.size(); ++i) input[i] = uint8_t(i * 37 + i / 127);
    ggml_backend_tensor_set(parent, input.data(), 0, input.size());
    if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("concat graph failed");
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size());
    for (int64_t n=0; n<ggml_nelements(output); ++n) {
        int64_t rest=n, pos[4];
        for (int d=0; d<4; ++d) { pos[d]=rest%output->ne[d]; rest/=output->ne[d]; }
        const bool use_right=pos[axis]>=first[axis];
        if (use_right) pos[axis]-=first[axis];
        const auto src=use_right ? right : left;
        size_t offset=src->view_offs;
        for (int d=0; d<4; ++d) offset+=pos[d]*src->nb[d];
        if (std::memcmp(input.data()+offset,actual.data()+n*width,width)) throw std::runtime_error("incorrect concat bits");
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    ggml_backend_load_all();
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    auto gpu = ggml_backend_init_by_name("CUDA0", nullptr);
    if (!cpu || !gpu) {
        return 2;
    }
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int axis=0; axis<4; ++axis) check_concat(gpu, type, axis);
        check_cache_scale(gpu, true, type);
        check_cache_scale(gpu, false, type);
    }
    std::puts("all four concat axes with offset strided inputs bit-exact for FP16 and FP32");
    std::puts("strided in-place and out-of-place cache scale/bias exact, neighboring rows preserved");
    if (std::getenv("KEPLER_TEST_WORKSPACE_RETRY")) {
        setenv("KEPLER_DEVICE_MIB", "1", 1);
        packed(gpu, GGML_TYPE_Q4_0, 17);
        unsetenv("KEPLER_DEVICE_MIB");
        packed(gpu, GGML_TYPE_Q4_0, 17);
        ggml_backend_free(gpu);
        ggml_backend_free(cpu);
        std::puts("constrained and recovered projections matched the CPU oracle");
        return 0;
    }
    {
        auto ref = run(cpu, false, 33, true, true);
        auto got = run(gpu, true, 33, true, true);
        float worst = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) throw std::runtime_error("nonfinite YaRN attention");
            worst = std::max(worst, std::abs(ref[i] - got[i]));
        }
        if (worst > 0.003f) throw std::runtime_error("YaRN MRoPE and indexed attention mismatch");
        std::printf("YaRN MRoPE and indexed attention max abs=%g\n", worst);
    }
    for (bool indexed : { false, true }) {
        auto ref = run(cpu, false, 33, indexed, false, true);
        auto got = run(gpu, true, 33, indexed, false, true);
        float worst = 0.f;
        for (size_t i=0; i<got.size(); ++i) {
            const float delta = std::abs(ref[i]-got[i]);
            if (!std::isfinite(delta) || delta > 0.003f) throw std::runtime_error("extended attention mismatch");
            worst = std::max(worst, delta);
        }
        std::printf("attention with sinks, soft cap and ALiBi, indexed=%d max abs=%g\n", indexed, worst);
    }
    for (bool indexed : { false, true }) {
        for (int n : { 1, 7, 33, 257 }) {
            auto  ref = run(cpu, false, n, indexed), got = run(gpu, true, n, indexed);
            float worst = 0;
            for (size_t i = 0; i < got.size(); i++) {
                float delta = std::abs(ref[i] - got[i]);
                if (!std::isfinite(delta) || delta > 0.003f) {
                    std::fprintf(stderr, "mismatch tokens=%d index=%zu cpu=%g device=%g\n", n, i, ref[i], got[i]);
                    return 1;
                }
                worst = std::max(worst, delta);
            }
            std::printf("tokens=%d indexed=%d sequences=2 elements=%zu max abs=%g\n", n, indexed, got.size(), worst);
        }
    }
    for (auto type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        for (int n : { 1, 17 }) {
            packed(gpu, type, n);
        }
    }
    auto  cv = vision(cpu), gv = vision(gpu);
    float worst = 0;
    for (size_t i = 0; i < gv.size(); i++) {
        auto err = std::abs(gv[i] - cv[i]);
        if (!std::isfinite(err) || err > 0.003) {
            throw std::runtime_error("vision pipeline mismatch");
        }
        worst = std::max(worst, err);
    }
    std::printf("vision convolution, strided reshape, RoPE, norm, GELU and SwiGLU max abs=%g\n", worst);
    for (bool alias : { false, true }) {
        for (bool sink : { false, true }) {
            auto  ref = softmax_test(cpu, alias, sink), got = softmax_test(gpu, alias, sink);
            float worst = 0;
            for (size_t i = 0; i < got.size(); i++) {
                float diff = std::abs(got[i] - ref[i]);
                if (!std::isfinite(diff) || diff > 2e-6f) {
                    throw std::runtime_error("softmax mask/bias/sink mismatch");
                }
                worst = std::max(worst, diff);
            }
            std::printf("ordinary softmax inplace=%d sink=%d max abs=%g\n", alias, sink, worst);
        }
    }
    strict_placement(gpu, cpu);
    check_failure(gpu);
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
}
