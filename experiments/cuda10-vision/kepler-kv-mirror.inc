// CPU-owned ggml KV remains authoritative. Keep a byte-verified device
// copy for the attention consumer, including when a runner reuses a slot.
namespace {
struct kv_mirror {
    const void * keys;
    const void * values;
    int width, heads, capacity;
    size_t bytes = 0;
    device_buffer device[2];
    std::vector<unsigned char> shadow[2];
    std::vector<unsigned char> valid[2];

    kv_mirror(const attention_view * views, int w, int h, int rows) :
        keys(views[1].data), values(views[2].data), width(w), heads(h), capacity(rows) {}

    ~kv_mirror() {
        std::lock_guard<std::mutex> budget(weight_budget_mutex);
        for (auto & buffer : device) {
            if (buffer.data) cudaFree(buffer.data);
            buffer.data = nullptr;
        }
        shared_kv_bytes -= bytes;
    }

    bool allocate(size_t cap) {
        const size_t one = size_t(width)*heads*capacity*sizeof(__half);
        if (2*one > cap) return false;
        for (int plane = 0; plane < 2; ++plane) {
            shadow[plane].resize(one);
            valid[plane].resize(size_t(heads)*capacity);
        }
        std::lock_guard<std::mutex> budget(weight_budget_mutex);
        const long shared = mib_setting(std::getenv("LLAMA_KEPLER_WEIGHT_CACHE_MIB"), 0);
        size_t free, total;
        const size_t headroom = reserve + max_budget_mib*MiB;
        if (!shared || shared_kv_bytes + 2*one > cap ||
            shared_weight_bytes + shared_kv_bytes + 2*one > size_t(shared)*MiB ||
            cudaMemGetInfo(&free, &total) != cudaSuccess ||
            free <= headroom || 2*one > free-headroom) return false;
        if (device[0].allocate(one) != cudaSuccess || device[1].allocate(one) != cudaSuccess) return false;
        shared_kv_bytes += 2*one;
        bytes = 2*one;
        return true;
    }

    bool refresh(const attention_view * views, int rows, uint64_t * ns) {
        const size_t row_bytes = width*sizeof(__half);
        for (int plane = 0; plane < 2; ++plane) {
            const auto & view = views[plane+1];
            for (int head = 0; head < heads; ++head) {
                const auto * host = static_cast<const unsigned char *>(view.data) + head*view.head_stride;
                const size_t dest = size_t(head)*capacity;
                const auto changed = [&](size_t row) {
                    return !valid[plane][dest+row] ||
                        std::memcmp(shadow[plane].data()+(dest+row)*row_bytes,
                            host+row*view.row_stride, row_bytes);
                };
                for (size_t row = 0; row < size_t(rows);) {
                    if (!changed(row)) {
                        ++row;
                        continue;
                    }
                    const size_t first = row++;
                    while (row < size_t(rows) && changed(row)) ++row;
                    const size_t count = row-first;
                    const size_t index = dest+first;
                    if (cudaMemcpy2D(reinterpret_cast<unsigned char *>(device[plane].data)+index*row_bytes,
                            row_bytes, host+first*view.row_stride, view.row_stride, row_bytes,
                            count, cudaMemcpyHostToDevice) != cudaSuccess) {
                        // A failed copy may have changed any part of the range.
                        std::fill_n(valid[plane].begin()+index, count, 0);
                        return false;
                    }
                    for (size_t i = 0; i < count; ++i) {
                        std::memcpy(shadow[plane].data()+(index+i)*row_bytes,
                            host+(first+i)*view.row_stride, row_bytes);
                    }
                    std::fill_n(valid[plane].begin()+index, count, 1);
                    ++ns[3];
                    ns[4] += count*row_bytes;
                }
            }
        }
        return true;
    }
};

std::mutex mirrors_mutex;
std::vector<std::unique_ptr<kv_mirror>> mirrors;
}

extern "C" const char * kepler_attention_mirror_v1(int width, int nq, int nk, int heads, int kv_heads,
        float scale, const attention_view * views, float * output, size_t * bytes, uint64_t * ns) {
    *bytes = 0;
    std::fill_n(ns, metrics, 0);
    if (width < 1 || width > 256 || nq < 1 || nq > 16384 || nk < 1 || nk > 16384 ||
        heads < 1 || heads > 128 || kv_heads < 1 || heads % kv_heads) return "unsupported mirrored attention shape";
    const long cap = mib_setting(std::getenv("LLAMA_KEPLER_KV_MIB"), 0);
    if (!cap) return "invalid KV mirror limit";
    const auto start = clock_type::now();
    std::lock_guard<std::mutex> lock(mirrors_mutex);
    try {
        auto entry = std::find_if(mirrors.begin(), mirrors.end(), [&](const std::unique_ptr<kv_mirror> & item) {
            return item->keys == views[1].data && item->values == views[2].data &&
                item->width == width && item->heads == kv_heads;
        });
        if (entry != mirrors.end() && (*entry)->capacity < nk) {
            mirrors.erase(entry);
            entry = mirrors.end();
        }
        if (entry == mirrors.end()) {
            std::unique_ptr<kv_mirror> fresh(new kv_mirror(views, width, kv_heads, ((nk+255)/256)*256));
            if (!fresh->allocate(size_t(cap)*MiB)) return "KV mirror budget or allocation refused";
            mirrors.push_back(std::move(fresh));
            entry = mirrors.end()-1;
        }
        auto & mirror = **entry;
        if (!mirror.refresh(views, nk, ns)) return "KV mirror upload failed";
        const size_t row = width*sizeof(__half);
        const size_t head = mirror.capacity*row;
        const attention_view packed[] = {views[0],
            {mirror.device[0].data, row, head}, {mirror.device[1].data, row, head}, views[3]};
        const uint64_t count = ns[3], total = ns[4];
        const auto update = clock_type::now()-start;
        const char * error = kepler_attention_tiled_impl(width, nq, nk, heads, kv_heads,
            scale, packed, output, bytes, ns, true);
        ns[3] += count;
        ns[4] += total;
        if (profiling()) {
            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(update).count();
            std::lock_guard<std::mutex> budget(weight_budget_mutex);
            std::fprintf(stderr, "attention KV mirror: resident=%zu copied=%llu copies=%llu update_us=%lld\n",
                shared_kv_bytes, static_cast<unsigned long long>(total),
                static_cast<unsigned long long>(count), static_cast<long long>(us));
        }
        return error;
    } catch (const std::bad_alloc &) {
        return "KV host shadow allocation failed";
    }
}
