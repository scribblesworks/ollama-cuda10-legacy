// Experimental CUDA-owned FP16 KV backing. Per-sequence slots are fixed
// at creation. Calls on one handle are serialized by its owner.
namespace {


struct kv_storage {
    int width, heads, slots, sequences;
    size_t admitted = 0;
    device_buffer keys, values;
    int lengths[16]{};

    kv_storage(int w, int h, int s, int n) : width(w), heads(h), slots(s), sequences(n) {}
    ~kv_storage() {
        std::lock_guard<std::mutex> lock(weight_budget_mutex);
        if (keys.data) cudaFree(keys.data);
        if (values.data) cudaFree(values.data);
        keys.data = nullptr;
        values.data = nullptr;
        shared_kv_bytes -= admitted;
    }
};
}

extern "C" void * kepler_kv_create_v1(int width, int heads, int slots, int sequences) {
    if (width < 1 || width > 256 || heads < 1 || heads > 128 || slots < 1 || slots > 16384 ||
        sequences < 1 || sequences > 16) return nullptr;
    const size_t one = size_t(width)*heads*slots*sequences*sizeof(__half);
    auto * cache = new (std::nothrow) kv_storage(width, heads, slots, sequences);
    if (!cache) return nullptr;
    bool success = false;
    {
        std::lock_guard<std::mutex> lock(weight_budget_mutex);
        const long cap_mib = mib_setting(std::getenv("LLAMA_KEPLER_WEIGHT_CACHE_MIB"), 0);
        size_t free, total;
        const size_t headroom = reserve + max_budget_mib*MiB;
        if (cap_mib && shared_weight_bytes + shared_kv_bytes + 2*one <= size_t(cap_mib)*MiB &&
            cudaMemGetInfo(&free, &total) == cudaSuccess && free > headroom && 2*one <= free-headroom &&
            cache->keys.allocate(one) == cudaSuccess && cache->values.allocate(one) == cudaSuccess) {
            cache->admitted = 2*one;
            shared_kv_bytes += cache->admitted;
            success = true;
        }
    }
    if (!success) {
        delete cache;
        return nullptr;
    }
    return cache;
}

extern "C" void kepler_kv_destroy_v1(void * storage) {
    delete static_cast<kv_storage *>(storage);
}

extern "C" int kepler_kv_truncate_v1(void * storage, int sequence, int length) {
    auto & cache = *static_cast<kv_storage *>(storage);
    if (sequence < 0 || sequence >= cache.sequences || length < 0 ||
        length > cache.lengths[sequence]) return 0;
    cache.lengths[sequence] = length;
    return 1;
}

extern "C" int kepler_kv_clear_v1(void * storage, int sequence) {
    return kepler_kv_truncate_v1(storage, sequence, 0);
}

// Materialize a packed CPU fallback copy of the live prefix only.
extern "C" int kepler_kv_read_v1(void * storage, int sequence, int count, void * keys, void * values) {
    auto & cache = *static_cast<kv_storage *>(storage);
    if (sequence < 0 || sequence >= cache.sequences || count < 1 ||
        count > cache.lengths[sequence]) return 0;
    const size_t row = cache.width*sizeof(__half);
    const size_t plane = cache.slots*row;
    const size_t offset = sequence*cache.heads*plane;
    const size_t packed_plane = count*row;
    return cudaMemcpy2D(keys, packed_plane, reinterpret_cast<char *>(cache.keys.data)+offset,
               plane, packed_plane, cache.heads, cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy2D(values, packed_plane, reinterpret_cast<char *>(cache.values.data)+offset,
               plane, packed_plane, cache.heads, cudaMemcpyDeviceToHost) == cudaSuccess;
}

// Append at the exact next cache position. Publish the new logical length
// only after both device copies succeed. An unsuccessful append leaves
// old slots visible and permits retry of the same positions.
extern "C" int kepler_kv_append_v1(void * storage, int sequence, int begin, int rows,
        const void * keys, const void * values) {
    auto & cache = *static_cast<kv_storage *>(storage);
    if (sequence < 0 || sequence >= cache.sequences || rows < 1 || rows > cache.slots ||
        begin != cache.lengths[sequence] || begin > cache.slots - rows) {
        return 0;
    }
    const size_t row_bytes = cache.width*sizeof(__half);
    for (int head = 0; head < cache.heads; ++head) {
        const size_t offset = ((size_t(sequence)*cache.heads+head)*cache.slots+begin)*row_bytes;
        const size_t source = size_t(head)*rows*row_bytes;
        if (cudaMemcpy(reinterpret_cast<char *>(cache.keys.data)+offset,
                static_cast<const char *>(keys)+source, rows*row_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(reinterpret_cast<char *>(cache.values.data)+offset,
                static_cast<const char *>(values)+source, rows*row_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            return 0;
        }
    }
    cache.lengths[sequence] += rows;
    return 1;
}

extern "C" const char * kepler_kv_attention_v1(void * storage, int sequence, int nq, int heads,
        float scale, const attention_view * query, const attention_view * mask,
        float * out, size_t * bytes, uint64_t * ns) {
    auto & cache = *static_cast<kv_storage *>(storage);
    if (sequence < 0 || sequence >= cache.sequences || cache.lengths[sequence] == 0) {
        return "empty or invalid device KV sequence";
    }
    const size_t row = cache.width*sizeof(__half);
    const size_t plane = cache.slots*row;
    const size_t offset = sequence*cache.heads*plane;
    const attention_view views[] = {*query,
        {reinterpret_cast<char *>(cache.keys.data)+offset, row, plane},
        {reinterpret_cast<char *>(cache.values.data)+offset, row, plane}, *mask};
    return kepler_attention_tiled_impl(cache.width, nq, cache.lengths[sequence], heads,
        cache.heads, scale, views, out, bytes, ns, true);
}
