// Force the CUDA allocator itself to refuse exactly one test allocation.
// SIZE_MAX cannot describe an allocation in this process address space.
#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

extern "C" int cudaMalloc(void ** p, size_t bytes) {
    using alloc      = int (*)(void **, size_t);
    static auto real = reinterpret_cast<alloc>(dlsym(RTLD_NEXT, "cudaMalloc"));
    if (!real) {
        auto lib = dlopen("libcudart.so.10.2", RTLD_NOLOAD | RTLD_NOW);
        if (lib) {
            real = reinterpret_cast<alloc>(dlsym(lib, "cudaMalloc"));
        }
        if (!real) {
            std::abort();
        }
    }
    static std::atomic<bool> injected{ false };
    if (bytes == 1234567 && !injected.exchange(true)) {
        return real(p, SIZE_MAX);
    }
    return real(p, bytes);
}
