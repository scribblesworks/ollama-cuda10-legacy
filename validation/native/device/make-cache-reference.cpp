// Expand existing GGUF blocks for the CPU oracle. Preserve their decoded values.
#include "llama.h"

int main(int argc, char ** argv) {
    if (argc != 3) {
        return 2;
    }
    auto p             = llama_model_quantize_default_params();
    p.ftype            = LLAMA_FTYPE_ALL_F32;
    p.nthread          = 1;
    p.allow_requantize = true;
    return llama_model_quantize(argv[1], argv[2], &p);
}
