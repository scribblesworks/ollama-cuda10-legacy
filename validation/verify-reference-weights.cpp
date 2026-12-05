// Offline comparison of every decoded weight against the exported FP32 oracle.
#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

struct file {
    ggml_context * tensors = nullptr;
    gguf_context * metadata;
    explicit file(const char * path) : metadata(gguf_init_from_file(path, {false, &tensors})) {
        if (!metadata || !tensors) throw std::runtime_error("could not load GGUF data");
    }
    ~file() { gguf_free(metadata); ggml_free(tensors); }
};

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    file packed(argv[1]), reference(argv[2]);
    const auto count = gguf_get_n_tensors(packed.metadata);
    if (!count || count != gguf_get_n_tensors(reference.metadata)) return 1;
    int64_t compared = 0;
    for (int64_t i = 0; i < count; ++i) {
        const char * name = gguf_get_tensor_name(packed.metadata, i);
        auto src = ggml_get_tensor(packed.tensors, name);
        auto dst = ggml_get_tensor(reference.tensors, name);
        if (!src || !dst || dst->type != GGML_TYPE_F32 || !ggml_are_same_shape(src, dst)) return 1;
        auto decode = ggml_get_type_traits(src->type)->to_float;
        if (!decode && src->type != GGML_TYPE_F32) return 1;
        const auto width = src->ne[0];
        std::vector<float> row(width);
        for (int64_t j = 0; j < ggml_nrows(src); ++j) {
            const char * input = static_cast<const char *>(src->data) + j * src->nb[1];
            const float * values = reinterpret_cast<const float *>(input);
            if (src->type != GGML_TYPE_F32) {
                decode(input, row.data(), width);
                values = row.data();
            }
            const auto expected = static_cast<const float *>(dst->data) + j * width;
            for (int64_t k = 0; k < width; ++k) {
                if (!std::isfinite(values[k]) || values[k] != expected[k]) {
                    std::fprintf(stderr, "%s row %lld column %lld mismatch\n", name,
                                 (long long) j, (long long) k);
                    return 1;
                }
            }
            compared += width;
        }
    }
    std::printf("exactly equal finite weight values=%lld tensors=%lld\n", (long long) compared, (long long) count);
}
