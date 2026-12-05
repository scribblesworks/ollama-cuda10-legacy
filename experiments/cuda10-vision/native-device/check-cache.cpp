// Exercise the same llama_memory implementation that backs HTTP runner slots.
// The small GGUF is a separate lifecycle fixture. It does not qualify OCR.
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

static void require(bool ok, const char * msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

struct token_input {
    int token, position, sequence;
};

struct fixture {
    llama_model *   model;
    llama_context * ctx;
    llama_memory_t  memory;
    int             vocab;

    fixture(const char * path, bool gpu, bool unified, unsigned context = 256) {
        ggml_backend_dev_t chosen[] = { gpu ? ggml_backend_dev_by_name("CUDA0") : nullptr, nullptr };
        require(!gpu || chosen[0], "CUDA device missing");
        auto model_params         = llama_model_default_params();
        model_params.devices      = chosen;
        model_params.n_gpu_layers = gpu ? 99 : 0;
        model                     = llama_model_load_from_file(path, model_params);
        require(model, "model load failed");
        auto params            = llama_context_default_params();
        params.n_ctx           = context;
        params.n_seq_max       = 2;
        params.n_batch         = 128;
        params.n_ubatch        = 64;
        params.n_threads       = 1;
        params.n_threads_batch = 1;
        params.offload_kqv     = gpu;
        params.op_offload      = gpu;
        params.kv_unified      = unified;
        if (std::getenv("KEPLER_CONTROL_F32_KV")) {
            require(!gpu, "FP32 KV diagnostic requires the CPU control");
            params.type_k = GGML_TYPE_F32;
            params.type_v = GGML_TYPE_F32;
            std::puts("control KV storage: F32 K and V");
        }
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx                    = llama_init_from_model(model, params);
        require(ctx, "context failed");
        memory = llama_get_memory(ctx);
        vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    }

    ~fixture() {
        llama_free(ctx);
        llama_model_free(model);
    }

    std::vector<float> decode(const std::vector<token_input> & inputs, bool all_rows = false) {
        auto b     = llama_batch_init(inputs.size(), 0, 1);
        b.n_tokens = inputs.size();
        for (int i = 0; i < b.n_tokens; i++) {
            b.token[i]     = inputs[i].token;
            b.pos[i]       = inputs[i].position;
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = inputs[i].sequence;
            b.logits[i]    = all_rows || i == b.n_tokens - 1;
        }
        int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        require(rc == 0, "decode failed");
        float * p = llama_get_logits_ith(ctx, -1);
        require(p, "logits missing");
        return std::vector<float>(p, p + vocab);
    }
};

static std::array<int, 5> top_five(const float * values, int vocab) {
    require(vocab >= 5, "vocabulary too small for ranking test");
    // Break exact ties by increasing token ID on both backends.
    std::array<int, 5> ids = {-1, -1, -1, -1, -1};
    for (int token = 0; token < vocab; ++token) {
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || values[token] > values[ids[i]]) {
                std::move_backward(ids.begin() + i, ids.end() - 1, ids.end());
                ids[i] = token;
                break;
            }
        }
    }
    return ids;
}

static unsigned numerical_failures=0;
static void close(const std::vector<float> & a, const std::vector<float> & b, double limit, const char * label, double absolute_limit = INFINITY) {
    double delta = 0, squares = 0, peak = 0, near_zero_peak = 0;
    size_t near_zero = 0;
    for (size_t i = 0; i < a.size(); i++) {
        double d = double(a[i]) - b[i];
        require(std::isfinite(d), "nonfinite logits");
        delta += d * d;
        squares += double(a[i]) * a[i];
        peak = std::max(peak, std::abs(d));
        if (std::abs(a[i]) <= 1e-5f) {
            ++near_zero;
            near_zero_peak = std::max(near_zero_peak, std::abs(d));
        }
    }
    double relative = std::sqrt(delta / std::max(squares, 1e-12));
    std::printf("%s max abs %.9g relative RMS %.9g reference_l2 %.9g near_zero_n %zu near_zero_peak %.9g\n",
                label, peak, relative, std::sqrt(squares), near_zero, near_zero_peak);
    if (relative>limit || peak>absolute_limit) {
        ++numerical_failures;
        std::fprintf(stderr,"numerical gate failed: %s relative=%.9g limit=%.9g max_abs=%.9g abs_limit=%.9g\n",
                     label,relative,limit,peak,absolute_limit);
        if (!std::getenv("KEPLER_REPORT_ALL_LOGITS")) require(false,label);
    }
}

static void test(const char * path, const char * ref_path, bool unified, bool cpu_control) {
    fixture cuda(path, !cpu_control, unified), cpu(ref_path, false, unified);
    const bool expanded = std::strcmp(path, ref_path) != 0;
    // Fixture regression envelope frozen from separate last-position evidence.
    const double relative_limit = expanded ? 0.005 : 0.025;
    const double absolute_limit = expanded ? 0.1 : INFINITY;
    auto    both = [&](std::vector<token_input> tokens, const char * label) {
        auto cpu_logits = cpu.decode(tokens), gpu_logits = cuda.decode(tokens);
        close(cpu_logits, gpu_logits, relative_limit, label, absolute_limit);
        return gpu_logits;
    };
    both(
        {
            { 1,   0, 0 },
            { 120, 1, 0 },
            { 452, 2, 0 },
            { 718, 3, 0 }
    },
        "prefill");
    for (auto * f : { &cuda, &cpu }) {
        llama_memory_seq_cp(f->memory, 0, 1, 0, -1);
    }
    auto ref = both(
        {
            { 91, 4, 1 }
    },
        "forked continuation");
    auto src = both(
        {
            { 91, 4, 0 }
    },
        "independent source continuation");
    close(ref, src, 1e-5, "fork isolation");
    for (auto * f : { &cuda, &cpu }) {
        require(llama_memory_seq_rm(f->memory, 0, 3, -1), "truncate");
    }
    both(
        {
            { 24, 3, 0 },
            { 65, 4, 0 },
            { 78, 5, 0 }
    },
        "rewritten suffix");
    require(llama_memory_seq_pos_max(cuda.memory, 1) == 4, "fork was contaminated");
    size_t               n = llama_state_seq_get_size(cuda.ctx, 1);
    std::vector<uint8_t> saved(n);
    require(n && llama_state_seq_get_data(cuda.ctx, saved.data(), n, 1) == n, "save sequence");
    auto saved_next = cuda.decode({
        { 33, 5, 1 }
    });
    llama_memory_clear(cuda.memory, true);
    require(llama_memory_seq_pos_max(cuda.memory, 0) == -1, "clear left sequence");
    require(llama_state_seq_set_data(cuda.ctx, saved.data(), n, 0) == n, "restore sequence");
    close(saved_next,
          cuda.decode({
              { 33, 5, 0 }
    }),
          1e-5, "GPU state serialization/restoration");
    for (auto * f : { &cuda, &cpu }) {
        llama_memory_clear(f->memory, true);
    }
    const bool detailed = std::getenv("KEPLER_TOKEN_AUDIT") != nullptr;
    if (detailed) {
        // Exercise both sides of the pinned packed-dot / FP32 BLAS transition
        // with identical input prefixes and freshly cleared state.
        for (int length : {1, 7, 16, 31, 32, 33, 63}) {
            std::vector<token_input> input;
            for (int i = 0; i < length; ++i) input.push_back({100 + i % 30, i, 0});
            cpu.decode(input, true);
            cuda.decode(input, true);
            for (int i = 0; i < length; ++i) {
                auto left = llama_get_logits_ith(cpu.ctx, i);
                auto right = llama_get_logits_ith(cuda.ctx, i);
                require(left && right, "missing batch-shape logits");
                std::printf("shape split=%d length=%d position=%d\n", !unified, length, i);
                close({left, left + cpu.vocab}, {right, right + cuda.vocab}, relative_limit,
                      "batch-shape logits", absolute_limit);
            }
            for (auto * f : {&cuda, &cpu}) llama_memory_clear(f->memory, true);
        }
        // Each backend feeds its own greedy output back. Divergence here is
        // distinct from the comparisons on identical prefixes below.
        auto reference = cpu.decode({{1, 0, 0}, {120, 1, 0}});
        auto candidate = cuda.decode({{1, 0, 0}, {120, 1, 0}});
        int first_difference = -1;
        for (int step = 0; step < 16; ++step) {
            const int left = top_five(reference.data(), cpu.vocab)[0];
            const int right = top_five(candidate.data(), cuda.vocab)[0];
            if (left != right && first_difference < 0) first_difference = step;
            std::printf("greedy split=%d step=%d reference=%d candidate=%d\n", !unified, step, left, right);
            reference = cpu.decode({{left, step + 2, 0}});
            candidate = cuda.decode({{right, step + 2, 0}});
        }
        std::printf("greedy first_difference=%d steps=16\n", first_difference);
        for (auto * f : {&cuda, &cpu}) llama_memory_clear(f->memory, true);
    }
    // Use a short fixed context to exercise its actual end at little cost.
    int max = llama_n_ctx_seq(cuda.ctx);
    if (detailed) std::printf("context-layout split=%d rows=%d\n", !unified, max);
    for (int start = 0; start < max; start += 32) {
        std::vector<token_input> ids;
        for (int i = start; i < std::min(start + 32, max); i++) {
            ids.push_back({ 100 + i % 30, i, 0 });
        }
        if (!detailed) {
            both(ids, "context fill");
            continue;
        }
        require(cpu.vocab == cuda.vocab, "vocabulary sizes differ");
        cpu.decode(ids, true);
        cuda.decode(ids, true);
        for (size_t row = 0; row < ids.size(); ++row) {
            const float * left = llama_get_logits_ith(cpu.ctx, int(row));
            const float * right = llama_get_logits_ith(cuda.ctx, int(row));
            require(left && right, "missing position logits");
            auto a = top_five(left, cpu.vocab);
            auto b = top_five(right, cuda.vocab);
            int intersection = 0;
            for (int token : b) intersection += std::find(a.begin(), a.end(), token) != a.end();
            std::printf("ranking split=%d position=%d reference=%d candidate=%d top5_overlap=%d margin=%.9g\n",
                        !unified, ids[row].position, a[0], b[0], intersection, double(left[a[0]]) - left[a[1]]);
            close({left, left + cpu.vocab}, {right, right + cuda.vocab}, relative_limit, "per-position context fill", absolute_limit);
        }
    }
    require(llama_memory_seq_pos_max(cuda.memory, 0) == max - 1, "last context position");
    for (auto * f : { &cuda, &cpu }) {
        require(llama_memory_can_shift(f->memory), "shift unsupported for fixture");
        require(llama_memory_seq_rm(f->memory, 0, 0, 8), "drop prefix");
        // Compare absolute and rebased positions from identical KV bytes.
        // RoPE preserves relative positions after a common translation.
        const size_t         snapshot_size = llama_state_seq_get_size(f->ctx, 0);
        std::vector<uint8_t> snapshot(snapshot_size);
        require(snapshot_size && llama_state_seq_get_data(f->ctx, snapshot.data(), snapshot_size, 0) == snapshot_size,
                "save before shift");
        auto absolute = f->decode({
            { 53, max, 0 }
        });
        llama_memory_clear(f->memory, true);
        require(llama_state_seq_set_data(f->ctx, snapshot.data(), snapshot_size, 0) == snapshot_size,
                "restore before shift");
        if (detailed) {
            size_t restored_size = llama_state_seq_get_size(f->ctx, 0);
            std::vector<uint8_t> roundtrip(restored_size);
            require(restored_size && llama_state_seq_get_data(f->ctx, roundtrip.data(), restored_size, 0) == restored_size,
                    "could not read restored KV bytes");
            std::printf("archive comparison split=%d bytes=%zu restored=%zu identical=%d\n",
                        !unified, snapshot_size, restored_size, int(snapshot == roundtrip));
        }
        // Compacting a serialized sequence changes physical cache indices.
        // Check that separately before comparing two restored snapshots.
        auto restored_absolute = f->decode({{53, max, 0}});
        close(absolute, restored_absolute, 0.005, "absolute-position snapshot replay");
        llama_memory_clear(f->memory, true);
        require(llama_state_seq_set_data(f->ctx, snapshot.data(), snapshot_size, 0) == snapshot_size,
                "restore before translated probe");
        llama_memory_seq_add(f->memory, 0, 8, -1, -8);
        auto translated = f->decode({
            { 53, max - 8, 0 }
        });
        close(absolute, translated, 0.005, "same-backend shift equivariance");
        close(restored_absolute, translated, 0.005, "shift with matched cache restoration");
        require(llama_memory_seq_rm(f->memory, 0, max - 8, -1), "remove probe token");
    }
    both(
        {
            { 53, max - 8, 0 }
    },
        "shift and append");
}

static void shift_grid(const char * path, bool gpu, bool cost_only) {
    using clock = std::chrono::steady_clock;
    const char * policy = std::getenv("LLAMA_KEPLER_EXPERIMENTAL_DECODE");
    require(policy && (!std::strcmp(policy,"0") || !std::strcmp(policy,"1")), "explicit decode policy required");
    if (!cost_only) for (bool unified : {false, true}) {
        for (unsigned ctx : {256u, 1024u}) {
            fixture f(path,gpu,unified,ctx);
            const int capacity = llama_n_ctx_seq(f.ctx);
            std::vector<int> occupancies = {std::min(capacity, int(ctx == 256 ? 96 : 384))};
            if (ctx == 256 && occupancies.front() != capacity) occupancies.push_back(capacity);
            for (int used : occupancies) for (int shift : {1, 8, 17, used / 2}) {
                llama_memory_clear(f.memory,true);
                for (int pos=0;pos<used;pos+=32) {
                    std::vector<token_input> ids;
                    for (int j=pos;j<std::min(pos+32,used);++j) ids.push_back({100+j%30,j,0});
                    f.decode(ids);
                }
                require(llama_memory_seq_rm(f.memory,0,0,shift), "prefix removal failed");
                const size_t bytes=llama_state_seq_get_size(f.ctx,0);
                std::vector<uint8_t> snapshot(bytes);
                require(bytes && llama_state_seq_get_data(f.ctx,snapshot.data(),bytes,0)==bytes, "short snapshot");
                const auto original=f.decode({{53,used,0}});
                auto restore=[&](int seq) {
                    llama_memory_clear(f.memory,true);
                    require(llama_state_seq_set_data(f.ctx,snapshot.data(),bytes,seq)==bytes, "short restore");
                };
                restore(1);
                const auto archived=f.decode({{53,used,1}});
                restore(1);
                llama_memory_seq_add(f.memory,1,shift,-1,-shift);
                const auto shifted=f.decode({{53,used-shift,1}});
                std::printf("shift-case backend=%s fp32_decode=%s unified=%d context=%d used=%d shift=%d\n",
                            gpu?"cuda":"cpu",policy,unified,capacity,used,shift);
                close(original,archived,.005,"grid cross-slot absolute restore");
                close(original,shifted,.005,"grid original to shifted");
                close(archived,shifted,.005,"grid matched restore to shifted");
            }
        }
    }
    fixture f(path,gpu,true);
    for (int trial=0; trial<(cost_only ? 8 : 4); ++trial) {
        llama_memory_clear(f.memory,true);
        std::vector<token_input> prefix;
        for (int i=0;i<32;++i) prefix.push_back({100+i,i,0});
        f.decode(prefix);
        const auto start=clock::now();
        for (int i=0;i<32;++i) f.decode({{200+i,32+i,0}});
        const double ms=std::chrono::duration<double,std::milli>(clock::now()-start).count();
        std::printf("decode-cost backend=%s fp32_decode=%s warmup=%d tokens=32 milliseconds=%.6f\n",
                    gpu?"cuda":"cpu",policy,trial==0,ms);
    }
}

int main(int argc, char ** argv) {
    if (std::getenv("KEPLER_TOKEN_AUDIT")) std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc != 2 && argc != 3) {
        return 2;
    }
    ggml_backend_load_all();
    llama_backend_init();
    if (argc==3 && (!std::strcmp(argv[2],"--shift-grid-cpu") || !std::strcmp(argv[2],"--shift-grid-native") ||
                    !std::strcmp(argv[2],"--decode-cost-cpu") || !std::strcmp(argv[2],"--decode-cost-native"))) {
        shift_grid(argv[1], std::strstr(argv[2],"native") != nullptr, std::strstr(argv[2],"cost") != nullptr);
        llama_backend_free();
        return numerical_failures ? 1 : 0;
    }
    const bool cpu_control=argc==3 && std::strcmp(argv[2],"--cpu-control")==0;
    const char *reference=argc==3 && !cpu_control ? argv[2] : argv[1];
    test(argv[1],reference,false,cpu_control);
    test(argv[1],reference,true,cpu_control);
    llama_backend_free();
    return numerical_failures ? 1 : 0;
}
