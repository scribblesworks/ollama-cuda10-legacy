"""Estimate memory for tail-layer offload in the CUDA 10.2 text runner."""
import os
import re
import struct


MIB = 1024 * 1024
SCALARS = dict(enumerate(("B", "b", "H", "h", "I", "i", "f", "?", None, None, "Q", "q", "d")))
GGUF_STRING = 8
GGUF_ARRAY = 9


def model_layout(path):
    """Read GGUF metadata and tensor offsets without reading tensor data."""
    with open(path, "rb") as stream:
        size = os.fstat(stream.fileno()).st_size

        def read(count):
            if count > size - stream.tell():
                raise ValueError("truncated GGUF header")
            data = stream.read(count)
            if len(data) != count:
                raise ValueError("truncated GGUF header")
            return data

        def number(fmt):
            return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))[0]

        def skip(count):
            if count > size - stream.tell():
                raise ValueError("truncated GGUF value")
            stream.seek(count, os.SEEK_CUR)

        def string(keep):
            count = number("Q")
            if not keep:
                skip(count)
                return None
            if count > 4096:
                raise ValueError("invalid GGUF metadata or tensor name length")
            return read(count).decode("utf-8")

        def value(kind, keep=False):
            if kind == GGUF_STRING:
                return string(keep)
            if kind == GGUF_ARRAY:
                element, count = number("I"), number("Q")
                if element == GGUF_STRING:
                    if count > (size - stream.tell()) // 8:
                        raise ValueError("truncated GGUF string array")
                    for _ in range(count):
                        string(False)
                elif element in SCALARS and SCALARS[element]:
                    skip(count * struct.calcsize("<" + SCALARS[element]))
                else:
                    raise ValueError("unsupported GGUF array type")
                return None
            if kind not in SCALARS:
                raise ValueError("unsupported GGUF value type")
            return number(SCALARS[kind])

        if read(4) != b"GGUF" or number("I") not in (2, 3):
            raise ValueError("automatic fit requires little-endian GGUF v2/v3")
        tensor_count, field_count = number("Q"), number("Q")
        if tensor_count > 100_000 or field_count > 100_000:
            raise ValueError("GGUF header has too many entries")
        metadata = {}
        suffixes = (".block_count", ".embedding_length", ".context_length", ".attention.head_count",
                    ".attention.head_count_kv", ".attention.key_length", ".attention.value_length")
        for _ in range(field_count):
            key = string(True)
            keep = key in {"general.architecture", "general.alignment", "split.count"} or key.endswith(suffixes)
            entry = value(number("I"), keep)
            if keep:
                metadata[key] = entry
        tensors = []
        for _ in range(tensor_count):
            name = string(True)
            dimensions = number("I")
            if not 1 <= dimensions <= 4:
                raise ValueError("invalid GGUF tensor dimensions")
            skip(8 * dimensions + 4)  # dimension sizes and tensor type
            tensors.append((number("Q"), name))
        alignment = metadata.get("general.alignment", 32)
        if type(alignment) is not int or not 0 < alignment <= 4096:
            raise ValueError("invalid GGUF alignment")
        remaining = size - ((stream.tell() + alignment - 1) // alignment * alignment)

    architecture = metadata["general.architecture"]
    if architecture not in {"llama", "qwen2", "qwen3"} or metadata.get("split.count", 1) != 1:
        raise ValueError("automatic fit supports single-file Llama, Qwen2 and Qwen3 text models")
    prefix = architecture + "."

    def positive(key, default=None):
        value = metadata.get(prefix + key, default)
        if type(value) is not int or value <= 0:
            raise ValueError(f"missing or unsupported GGUF value: {prefix}{key}")
        return value

    count = positive("block_count")
    if count > 4096:
        raise ValueError("invalid GGUF block count")
    layers = [0] * count
    output, embedding = 0, 0
    tensors.sort()
    end_offsets = [offset for offset, _ in tensors[1:]] + [remaining]
    for (offset, name), end in zip(tensors, end_offsets):
        if not offset < end <= remaining:
            raise ValueError("invalid GGUF tensor offset")
        cost = end - offset
        block = re.match(r"blk\.(\d+)\.", name)
        if block:
            index = int(block[1])
            if index >= count:
                raise ValueError("GGUF tensor block exceeds declared layer count")
            layers[index] += cost
        elif name.startswith(("output.", "output_norm.")):
            output += cost
        elif name == "token_embd.weight":
            embedding = cost
    if not all(layers) or not embedding:
        raise ValueError("incomplete GGUF layer layout")
    # The old loader duplicates the embedding tensor for a tied output.
    if not any(name == "output.weight" for _, name in tensors):
        output += embedding
    heads = positive("attention.head_count")
    width = positive("embedding_length")
    kv_heads = positive("attention.head_count_kv", heads)
    kv_width = kv_heads * (positive("attention.key_length", width // heads) +
                           positive("attention.value_length", width // heads))
    return layers, output, positive("context_length"), width, heads, kv_width


def fit_layers(layout, free_mib, context, batch, offload_kv=True):
    layers, output, trained_context, width, heads, kv_width = layout
    context = context or trained_context
    padded_context = (context + 31) // 32 * 32
    batch = min(batch, padded_context)
    kv_per_layer = padded_context * kv_width * 2 if offload_kv else 0  # F16 K and V
    # Reserve estimated attention scratch, plus room for the driver, allocator
    # and other graph buffers. This is a preflight estimate, not an allocation.
    scratch = batch * (padded_context * heads + 8 * width) * 4
    reserve = max(256 * MIB, 128 * MIB + scratch)
    budget = free_mib * MIB - reserve
    selected = 0
    for weight in reversed(layers):
        budget -= weight + kv_per_layer
        if budget < 0:
            break
        selected += 1
    if selected == len(layers) and budget >= output:
        selected += 1
    return selected, context, reserve
