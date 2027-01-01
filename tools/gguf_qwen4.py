"""Read GGUF directories only. Match the Qwen4 preview before native admission."""
import math
import mmap
import struct


class Incompatible(ValueError):
    """Only fixed, public messages are safe to include in a Doctor report."""


class ManualScanDeferred(Exception):
    """A generic model exceeded the Studio's lightweight scan budget."""


F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, BF16 = 0, 1, 8, 12, 13, 14, 30
IQ3_XXS, IQ4_NL, IQ3_S, IQ4_XS = 18, 20, 21, 23
# Stored (elements, bytes) per block, matching src/model/container.cpp::layout.
# These describe container extents, not model-specific execution support.
BLOCKS = {
    F32: (1, 4), F16: (1, 2), 2: (32, 18), 3: (32, 20),
    6: (32, 22), 7: (32, 24), Q8_0: (32, 34), 9: (32, 36),
    10: (256, 84), 11: (256, 110), Q4_K: (256, 144), Q5_K: (256, 176),
    Q6_K: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    IQ3_XXS: (256, 98), 19: (256, 50), IQ4_NL: (32, 18), IQ3_S: (256, 110),
    22: (256, 82), IQ4_XS: (256, 136), 24: (1, 1), 25: (1, 2),
    26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56),
    BF16: (1, 2), 42: (64, 18), 143: (128, 28),
}
# GGUF file types and per-tensor GGML type IDs are separate namespaces.
FILE_TYPES = {18: "q6_k_xl", 23: "iq3_xxs"}
VOCAB, PLE_ROWS = 248320, 160003584
SCALARS = {i: struct.Struct("<" + fmt) for i, fmt in enumerate("BbHhIifBxxQqd") if fmt != "x"}
U64 = SCALARS[10]
HEADER_LIMIT = 32 << 20  # The preview's largest directory, including BPE strings, is 10.5 MiB.
MANUAL_HEADER_LIMIT = 256 << 20  # Native container.cpp header extent limit.
MAX_DESCRIPTORS = 1_000_000  # Native descriptor limit per shard.
MANUAL_TENSOR_LIMIT = 65536  # Bound the inventory's retained tensor names.
MANUAL_STRING_LIMIT = 2_000_000  # Aggregate string-array iterations per manual model.


def tensor_layout():
    """Mirror qwen_weights.cpp and qwen_mtp.cpp in on-disk GGML dimension order."""
    layout = {
        "token_embd.weight": (Q8_0, 2048, VOCAB),
        "output.weight": (Q8_0, 2048, VOCAB),
        "per_layer_token_embd.weight": (Q8_0, 128, PLE_ROWS),
        "blk.1.ple_conv1d.weight": (F16, 4, 8192),
        "blk.1.ple_key.weight": (BF16, 2048, 8192),
        "blk.1.ple_value.weight": (BF16, 2048, 2048),
        "blk.40.nextn.eh_proj.weight": (Q8_0, 4096, 2048),
        "blk.40.nextn.hnorm.weight": (F32, 8192),
        "blk.40.nextn.enorm.weight": (F32, 2048),
    }
    for name in ("conv", "key", "query"):
        layout[f"blk.1.ple_norm_{name}.weight"] = (F32, 8192)
    for head in ("output_hc_", "blk.40.nextn.hc_head_"):
        layout[head + "norm.weight"] = (F32, 8192)
        layout[head + "down.weight"] = (Q8_0, 8192, 256)
        layout[head + "up.weight"] = (Q8_0, 256, 8192)
    for layer in range(41):
        p = f"blk.{layer}."
        for connection in ("hc_attn_", "hc_ffn_"):
            layout[p + connection + "norm.weight"] = (F32, 8192)
            layout[p + connection + "down_inject.weight"] = (Q8_0, 8192, 260)
            layout[p + connection + "up.weight"] = (Q8_0, 256, 8192)
        layout[p + "ffn_gate_inp.weight"] = (F32, 2048, 256)
        layout[p + "ffn_gate_inp_shexp.weight"] = (F32, 2048)
        for op, x, y in (("gate", 2048, 512), ("up", 2048, 512), ("down", 512, 2048)):
            layout[p + f"ffn_{op}_exps.weight"] = (Q8_0 if layer == 40 else Q6_K, x, y, 256)
            layout[p + f"ffn_{op}_shexp.weight"] = (Q8_0, x, y)
        if layer % 4 == 3 or layer == 40:
            layout[p + "attn_q.weight"] = (Q8_0, 2048, 8192)
            layout[p + "attn_output.weight"] = (Q8_0, 4096, 2048)
            layout[p + "attn_v.weight"] = (Q8_0, 2048, 512)
            layout[p + "attn_k.weight"] = (Q8_0, 2048, 512)
            for op, width in (("q", 512), ("k", 128)):
                layout[p + f"attn_{op}_norm.weight"] = (F32, 256)
                layout[p + f"indexer.{op}_norm.weight"] = (F32, 128)
                layout[p + f"indexer.{op}_proj.weight"] = (BF16, 2048, width)
        else:
            layout[p + "attn_qkv_gate.weight"] = (Q8_0, 2048, 12288)
            layout[p + "ssm_beta_alpha.weight"] = (Q8_0, 2048, 64)
            layout[p + "ssm_conv1d.weight"] = (F32, 4, 8192)
            layout[p + "ssm_a"] = (F32, 32)
            layout[p + "ssm_dt.bias"] = (F32, 32)
            layout[p + "ssm_norm.weight"] = (F32, 128)
            layout[p + "ssm_out.weight"] = (Q8_0, 4096, 2048)
    return layout


TENSORS = tensor_layout()


def iq3_layout():
    """The IQ3 release shares all 912 shapes, with a mixed schedule in groups of eight."""
    kinds = {"token_embd.weight": Q5_K, "output.weight": Q6_K, "per_layer_token_embd.weight": IQ4_NL}
    for layer in range(40):
        p = f"blk.{layer}."
        kinds[p + "ffn_gate_exps.weight"] = kinds[p + "ffn_up_exps.weight"] = IQ3_XXS if layer < 8 else IQ3_S
        kinds[p + "ffn_down_exps.weight"] = (IQ3_S, IQ4_XS, Q4_K, IQ4_XS, IQ3_S)[layer // 8]
        if layer % 4 == 3:
            kinds[p + "attn_q.weight"] = kinds[p + "attn_output.weight"] = Q6_K
        else:
            kinds[p + "attn_qkv_gate.weight"] = Q5_K
    # All NextN matrices stored as Q8_0 in Q6_K_XL become Q4_K here.
    kinds.update({name: Q4_K for name, spec in TENSORS.items() if name.startswith("blk.40.") and spec[0] == Q8_0})
    return {**TENSORS, **{name: (kind, *TENSORS[name][1:]) for name, kind in kinds.items()}}


LAYOUTS = {"q6_k_xl": TENSORS, "iq3_xxs": iq3_layout()}


class Directory:
    def __init__(self, data, *, string_budget=None):
        self.data = data
        self.pos = 24
        self.string_budget = string_budget

    def read(self, kind):
        fmt = SCALARS.get(kind)
        if not fmt:
            raise struct.error
        value, = fmt.unpack_from(self.data, self.pos)
        self.pos += fmt.size
        return value

    def string(self):
        size = self.read(10)
        start = self.pos
        self.pos += size
        if self.pos > len(self.data):
            raise struct.error
        # Skip long descriptions and chat templates without decoding them.
        return self.data[start:self.pos].decode() if size <= 1024 else None

    def array(self):
        kind, count = self.read(4), self.read(10)
        if kind == 8:
            if count > (len(self.data) - self.pos) // 8:
                raise struct.error
            if self.string_budget is not None:
                if count > self.string_budget:
                    raise ManualScanDeferred
                self.string_budget -= count
            # Skip the vocabulary and merges in memory, without a seek per token.
            pos = self.pos
            for _ in range(count):
                pos += 8 + U64.unpack_from(self.data, pos)[0]
            self.pos = pos
        elif kind in SCALARS:
            if count <= 64:
                return tuple(self.read(kind) for _ in range(count))
            self.pos += count * SCALARS[kind].size
        else:
            raise struct.error
        if self.pos > len(self.data):
            raise struct.error
        # Keep array descriptors distinct from two-element numeric arrays.
        return dict(kind=kind, count=count)

    def metadata(self, count, *, identify=False, flash=False, manual=False):
        if count > 4096 and not identify:
            if manual:
                raise ManualScanDeferred
            raise struct.error
        meta = {}
        for i in range(count):
            # Still enforce the preview's original cap on recognized models.
            # Other architectures may return early to the manual check.
            if i >= 4096:
                raise struct.error
            key, kind = self.string(), self.read(4)
            if key is None and manual:
                raise ManualScanDeferred
            if key is None or key in meta:
                raise struct.error
            meta[key] = self.array() if kind == 9 else self.string() if kind == 8 else self.read(kind)
            if identify:
                if key == "general.architecture" and meta[key] != "qwen4exp":
                    return None
                # Flash Next shares the architecture name. Separate the two
                # families before scanning the large tokenizer arrays.
                if "qwen4exp.expert_count" in meta and "qwen4exp.embedding_length" in meta:
                    is_flash = (meta["qwen4exp.expert_count"] == 512 and
                                meta["qwen4exp.embedding_length"] == 2560)
                    if flash != is_flash:
                        return None
        if identify:
            if flash:
                if (meta.get("general.architecture") != "qwen4exp" or
                        meta.get("qwen4exp.expert_count") != 512 or
                        meta.get("qwen4exp.embedding_length") != 2560):
                    return None
            elif "general.architecture" not in meta and "qwen4exp.block_count" not in meta:
                return None
        return meta

    def tensors(self, count, alignment, length, remaining, *, blocks=BLOCKS, layout_error=None, range_error=None):
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise struct.error
        ranges = []
        for _ in range(count):
            name, rank = self.string(), self.read(4)
            if not 1 <= rank <= 4 or name not in remaining:
                raise Incompatible(layout_error or "Qwen4 张量重复或名称、维数不符。请检查分片是否来自同一套量化权重。")
            dims = tuple(self.read(10) for _ in range(rank))
            kind, offset = self.read(4), self.read(10)
            if remaining.pop(name) != (kind, *dims):
                if layout_error:
                    raise Incompatible(layout_error)
                if name.startswith("blk.40."):
                    raise Incompatible("Qwen4 NextN 草稿头布局与主干量化版本不符。")
                if name.endswith("_exps.weight"):
                    raise Incompatible("Qwen4 主干专家布局与 UD-Q6_K_XL 或 UD-IQ3_XXS 的逐层类型不符。")
                if name.endswith("token_embd.weight"):
                    raise Incompatible("Qwen4 词嵌入或 PLE 表布局与主干量化版本不符。")
                raise Incompatible("Qwen4 张量类型或形状不符。请使用 35B A3B 的 UD-Q6_K_XL 或 UD-IQ3_XXS。")
            block, size = blocks[kind]
            ranges.append((offset, offset + math.prod(dims) // block * size))
        base = (self.pos + alignment - 1) & -alignment
        previous = 0
        for start, end in sorted(ranges):
            if start % alignment or start < previous or end > length - base:
                raise Incompatible(range_error or "GGUF 张量偏移异常、区间重叠或数据被截断。请检查下载是否完整。")
            previous = end


def check_metadata(meta):
    expected = {
        "block_count": 41, "embedding_length": 2048, "expert_count": 256, "expert_used_count": 8,
        "expert_feed_forward_length": 512, "expert_shared_feed_forward_length": 512,
        "attention.head_count": 16, "attention.head_count_kv": 2,
        "attention.key_length": 256, "attention.value_length": 256,
        "hyper_connection.count": 4, "hyper_connection.low_rank": 256,
        "nextn_predict_layers": 1, "full_attention_interval": 4, "attention.indexer.top_k": 2048,
        "attention.recurrent_layers": (1, 1, 1, 0) * 10 + (0,),
        "rope.dimension_count": 64, "rope.freq_base": 1e7, "ple.layers": (1,), "ple.ngram_size": 3,
    }
    eps = meta.get("qwen4exp.attention.layer_norm_rms_epsilon")
    if (meta.get("general.architecture") != "qwen4exp"
            or any(meta.get("qwen4exp." + key) != value for key, value in expected.items())
            or not isinstance(eps, float) or not math.isclose(eps, 1e-6, rel_tol=1e-7)):
        raise Incompatible("模型架构或层参数不符。请选择 Qwen4 35B A3B（40 层主干和 1 层 NextN）。")
    kind = meta.get("general.file_type")
    if type(kind) is not int or kind not in FILE_TYPES:
        raise Incompatible("Qwen4 量化类型不符。请使用 UD-Q6_K_XL 或 UD-IQ3_XXS 的完整 GGUF。")
    if (meta.get("tokenizer.ggml.pre") != "qwen4"
            or meta.get("tokenizer.ggml.tokens") != dict(kind=8, count=VOCAB)
            or meta.get("tokenizer.ggml.token_type") != dict(kind=5, count=VOCAB)
            or meta.get("tokenizer.ggml.merges") != dict(kind=8, count=247587)):
        raise Incompatible("Qwen4 分词器元数据或词表长度不符。请检查权重版本。")
    for key, count in (("layer_multipliers", 3), ("head_offsets", 16), ("head_vocab_sizes", 16)):
        values = meta.get("qwen4exp.ple." + key)
        if not isinstance(values, tuple) or len(values) != count or any(type(v) is not int or v < 0 for v in values):
            raise Incompatible("Qwen4 的 PLE 索引参数不完整。请检查权重版本。")
    offsets, sizes = meta["qwen4exp.ple.head_offsets"], meta["qwen4exp.ple.head_vocab_sizes"]
    if (meta.get("qwen4exp.ple.eos_token_id") != 248044 or offsets[0] != 0
            or any(not size or start + size > limit for start, size, limit
                   in zip(offsets, sizes, offsets[1:] + (PLE_ROWS,)))):
        raise Incompatible("Qwen4 的 PLE 索引与嵌入表不匹配。请使用同一版本的完整权重。")
    return FILE_TYPES[kind]


def identify(parts, *, required=False):
    """Check every GGUF header. Inspect Qwen4 internals only for the preview model."""
    remaining = variant = None
    for index, (path, length) in enumerate(parts):
        if length < 24:
            raise struct.error
        with path.open("rb") as stream, mmap.mmap(stream.fileno(), min(length, HEADER_LIMIT),
                                                 access=mmap.ACCESS_READ) as data:
            magic, version, count, entries = struct.unpack_from("<4sIQQ", data)
            if (magic != b"GGUF" or version not in (2, 3) or not (count or entries)
                    or length < 24 + 24 * count + 13 * entries):
                raise struct.error
            if index and remaining is None:
                continue
            directory = Directory(data)
            meta = directory.metadata(entries, identify=index == 0)
            if index == 0:
                if meta is None:
                    if required:
                        raise Incompatible("请选择 Qwen4 35B A3B UD-Q6_K_XL 或 UD-IQ3_XXS。其他模型请使用手动预览。")
                    continue
                variant = check_metadata(meta)
                remaining = LAYOUTS[variant].copy()
            if len(parts) > 1 or any(key.startswith("split.") for key in meta):
                if (meta.get("split.no") != index or meta.get("split.count") != len(parts)
                        or meta.get("split.tensors.count") != len(TENSORS)):
                    raise Incompatible("GGUF 内部分片编号或张量总数不符。请补齐同一套 Qwen4 权重。")
            directory.tensors(count, meta.get("general.alignment", 32), length, remaining)
    if remaining:
        raise Incompatible("Qwen4 缺少必需张量。请检查 40 层主干、NextN 草稿头和 PLE 嵌入表是否齐全。")
    return variant


def check_manual_directory(parts):
    """Check unrecognized models for structural errors, without reading weights.

    Unknown encodings remain for native preview to decide. Never interpret
    their payload size as known or advertise model/execution compatibility.
    """
    names, totals, ids = set(), [], set()
    string_budget = MANUAL_STRING_LIMIT
    split_keys = ("split.count", "split.no", "split.tensors.count")
    for path, length in parts:
        if length < 24:
            raise struct.error
        with path.open("rb") as stream, mmap.mmap(stream.fileno(), min(length, MANUAL_HEADER_LIMIT),
                                                 access=mmap.ACCESS_READ) as data:
            magic, version, count, entries = struct.unpack_from("<4sIQQ", data)
            if (magic != b"GGUF" or version not in (2, 3)
                    or count + entries > MAX_DESCRIPTORS
                    or 24 + 32 * count + 13 * entries > len(data)):
                raise struct.error
            if len(names) + count > MANUAL_TENSOR_LIMIT:
                raise ManualScanDeferred
            directory = Directory(data, string_budget=string_budget)
            meta = directory.metadata(entries, manual=True)
            string_budget = directory.string_budget
            if len(parts) > 1 or any(key in meta for key in split_keys):
                slot = meta.get("split.no")
                if (type(meta.get("split.count")) is not int or meta["split.count"] != len(parts)
                        or type(slot) is not int
                        or not 0 <= slot < len(parts) or slot in ids):
                    raise Incompatible("GGUF 内部分片编号不符。请补齐同一套权重。")
                ids.add(slot)
                if "split.tensors.count" in meta:
                    if type(meta["split.tensors.count"]) is not int:
                        raise Incompatible("GGUF 分片张量总数无效。请检查权重文件。")
                    totals.append(meta["split.tensors.count"])
            alignment = meta.get("general.alignment", 32)
            if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
                raise struct.error
            ranges = []
            for _ in range(count):
                name, rank = directory.string(), directory.read(4)
                if not 1 <= rank <= 4:
                    raise Incompatible("GGUF 张量名称重复、缺失或维数无效。请检查权重文件。")
                if name is None:
                    raise ManualScanDeferred
                if not name or name in names:
                    raise Incompatible("GGUF 张量名称重复、缺失或维数无效。请检查权重文件。")
                names.add(name)
                dims = tuple(directory.read(10) for _ in range(rank))
                kind, offset = directory.read(4), directory.read(10)
                if not all(dims) or offset % alignment:
                    raise Incompatible("GGUF 张量维数或偏移无效。请检查权重文件。")
                # For known codecs check the full tensor extent. For unknown
                # ones only establish that there is data at the offset.
                size = 1
                if kind in BLOCKS:
                    block, stride = BLOCKS[kind]
                    if dims[0] % block:
                        raise Incompatible("GGUF 张量行宽与编码不符。请检查权重文件。")
                    size = math.prod(dims) // block * stride
                ranges.append((offset, offset + size))
            base = (directory.pos + alignment - 1) & -alignment
            if base > length:
                raise struct.error
            previous = 0
            for start, end in sorted(ranges):
                if start < previous or end > length - base:
                    raise Incompatible("GGUF 张量偏移异常、区间重叠或数据被截断。请检查下载是否完整。")
                previous = end
    if not names or any(total != len(names) for total in totals):
        raise Incompatible("GGUF 张量缺失或分片张量总数不符。请检查权重文件。")


def matches(parts, *, required=False):
    return identify(parts, required=required) is not None
