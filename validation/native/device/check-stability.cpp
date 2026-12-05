// Reuse a live llama_context and KV allocation. Report memory after each batch.
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static size_t resident_kib() {
    std::ifstream file("/proc/self/status");
    std::string   line;
    while (std::getline(file, line)) {
        if (line.compare(0, 6, "VmRSS:") == 0) {
            return std::stoull(line.substr(6));
        }
    }
    throw std::runtime_error("Cannot read process RSS");
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 2;
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto dev = ggml_backend_dev_by_name("CUDA0");
    require(dev, "CUDA device missing");
    ggml_backend_dev_t devices[] = { dev, nullptr };
    auto               mp        = llama_model_default_params();
    mp.devices                   = devices;
    mp.n_gpu_layers              = 99;
    auto model                   = llama_model_load_from_file(argv[1], mp);
    require(model, "model load");
    auto cp    = llama_context_default_params();
    cp.n_ctx   = 256;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type                = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto ctx                          = llama_init_from_model(model, cp);
    require(ctx, "context load");
    auto reg       = ggml_backend_dev_backend_reg(dev);
    using reporter = void (*)(const char *);
    auto report    = reinterpret_cast<reporter>(ggml_backend_reg_get_proc_address(reg, "kepler_report_cumulative"));
    require(report, "native metrics missing");
    const int          vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> reference;
    auto               batch       = llama_batch_init(16, 0, 1);
    size_t             initial_rss = 0;
    for (int iteration = 0; iteration < 256; ++iteration) {
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.n_tokens = 16;
        for (int j = 0; j < batch.n_tokens; ++j) {
            batch.token[j]     = j == 0 ? 1 : 100 + j + 31 * (iteration % 4);
            batch.pos[j]       = j;
            batch.n_seq_id[j]  = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j]    = j == 15;
        }
        require(llama_decode(ctx, batch) == 0, "decode");
        float * logits = llama_get_logits_ith(ctx, -1);
        require(logits, "logits");
        if (iteration < 4) {
            reference.insert(reference.end(), logits, logits + vocab);
        }
        for (int j = 0; j < vocab; ++j) {
            require(std::isfinite(logits[j]) && std::abs(logits[j] - reference[(iteration % 4) * vocab + j]) < 1e-4,
                    "nonrepeatable logits");
        }
        if (iteration == 7 || iteration % 32 == 31) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            size_t rss = resident_kib();
            if (iteration == 7) {
                initial_rss = rss;
            }
            std::printf("cycles=%d rss_kib=%zu admission_bytes=%zu\n", iteration + 1, rss, free);
            report("stability");
            require(rss < initial_rss + 32 * 1024, "process RSS grew by 32 MiB after warmup");
        }
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    report("stability-released");
    llama_backend_free();
}
