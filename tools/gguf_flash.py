"""Read-only admission for the tested Flash Next Q8G IQ3_S GGUF layout.

This checks descriptors, not model bytes or provenance. The engine's own
planner remains authoritative for resource and execution compatibility.
"""
import math
import mmap
import struct

if __package__:
    from .gguf_qwen4 import (Directory, Incompatible, HEADER_LIMIT, BLOCKS, VOCAB,
                            F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, BF16,
                            IQ3_XXS, IQ4_NL, IQ3_S, IQ4_XS)
else:
    from gguf_qwen4 import (Directory, Incompatible, HEADER_LIMIT, BLOCKS, VOCAB,
                           F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, BF16,
                           IQ3_XXS, IQ4_NL, IQ3_S, IQ4_XS)

MODEL_ID = "qwen3.8-flash-next-q8g"
VARIANT = "flash_q8g_iq3_s"
# Native Flash uses qwen4exp but different geometry. Mirror check_model() in
# src/flash/layers.cpp, and retain the tested release's exact stored layout.
GEOMETRY = {
    "block_count": 48, "embedding_length": 2560, "hyper_connection.count": 4,
    "hyper_connection.low_rank": 320, "full_attention_interval": 4,
    "attention.head_count": 24, "attention.head_count_kv": 2,
    "attention.key_length": 256, "attention.value_length": 256,
    "attention.indexer.top_k": 2048, "context_length": 262144,
    "attention.indexer.head_count": 4, "attention.indexer.key_length": 128,
    "rope.dimension_count": 64, "ssm.state_size": 128, "ssm.group_count": 16,
    "ssm.time_step_rank": 48, "ssm.conv_kernel": 4, "ssm.inner_size": 6144,
    "expert_count": 512, "expert_used_count": 10, "expert_feed_forward_length": 640,
    "expert_shared_feed_forward_length": 640, "ple.ngram_size": 3,
    "ple.conv_kernel": 4, "ple.heads_per_ngram": 8,
    "embedding_length_per_layer_input": 160, "ple.layers": (1,),
    "rope.freq_base": 1e7, "attention.compress_ratios": (0, 0, 0, 4) * 12,
}
FLASH_BLOCKS = {**BLOCKS, 22: (256, 82), 42: (64, 18)}
PLE = "per_layer_token_embd.weight"

# Metadata and exact descriptor schedule from the published Q8G IQ3_S pair,
# revision 148a8d27f94a3965e3acaf9044b15b49356ae839 at
# rSalone/Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g-GGUF.
# GGML per-tensor type IDs are independent of general.file_type.
IQ2_S, Q2_0 = 22, 42
PLE_ROWS = 320001536
FILE_TYPE = 26
MERGES = 247587


def tensor_layout():
    layout = {
        "output.weight": (Q6_K, 2560, 248320),
        "output_hc_down.weight": (BF16, 10240, 320),
        "output_hc_norm.weight": (F32, 10240),
        "output_hc_up.weight": (BF16, 320, 10240),
        "token_embd.weight": (IQ4_XS, 2560, 248320),
    }
    recurrent = tuple(l for l in range(48) if l % 4 != 3)
    full = range(3, 48, 4)

    def add(name, shape, kinds, layers=range(48)):
        if isinstance(kinds, int):
            kinds = (kinds,) * len(layers)
        assert len(kinds) == len(layers)
        for layer, kind in zip(layers, kinds):
            layout[f"blk.{layer}.{name}"] = (kind, *shape)

    # The two routed input matrices share the same per-layer schedule.
    routed = (
        IQ3_XXS, IQ2_S, IQ2_S, IQ2_S, IQ2_S, IQ2_S, IQ2_S, IQ3_XXS,
        IQ2_S, IQ2_S, IQ2_S, IQ2_S, IQ3_XXS, IQ2_S, IQ3_XXS, IQ2_S,
        IQ3_XXS, IQ3_S, IQ3_XXS, IQ2_S, IQ3_XXS, IQ3_S, IQ3_XXS, IQ2_S,
        IQ2_S, IQ3_S, IQ2_S, IQ3_S, IQ3_S, IQ3_S, IQ3_XXS, IQ3_XXS,
        IQ2_S, IQ3_XXS, IQ2_S, IQ3_S, IQ2_S, IQ3_XXS, IQ3_XXS, IQ2_S,
        IQ3_S, IQ3_XXS, IQ3_XXS, IQ3_XXS, IQ3_S, IQ3_S, IQ3_XXS, IQ4_XS,
    )
    for name in ("ffn_gate_exps.weight", "ffn_up_exps.weight"):
        add(name, (2560, 640, 512), routed)
    for name in ("hc_attn_", "hc_ffn_"):
        add(name + "down.weight", (10240, 320), BF16)
        add(name + "up.weight", (320, 10240), BF16)
        add(name + "inject.weight", (10240, 4), BF16)
        add(name + "norm.weight", (10240,), F32)
    add("attn_gate.weight", (2560, 6144), (
        Q4_K, Q6_K, IQ4_XS, Q6_K, Q4_K, IQ4_XS, IQ4_XS, Q4_K,
        Q6_K, IQ4_XS, Q4_K, Q5_K, IQ4_XS, Q6_K, IQ4_XS, Q6_K,
        Q6_K, Q4_K, Q6_K, Q6_K, Q6_K, Q6_K, Q6_K, Q4_K,
        Q5_K, Q6_K, IQ4_XS, Q4_K, Q4_K, Q5_K, Q6_K, Q4_K,
        IQ4_XS, Q4_K, Q6_K, Q5_K,
    ), recurrent)
    add("attn_k.weight", (2560, 512), (Q6_K, IQ4_XS) + (Q6_K,) * 10, full)
    add("attn_k_norm.weight", (256,), F32, full)
    add("attn_output.weight", (6144, 2560), (Q8_0,) * 11 + (Q6_K,), full)
    add("attn_q.weight", (2560, 12288), (
        IQ4_XS, IQ4_XS, Q4_K, IQ4_XS, Q5_K, Q5_K, Q5_K, Q6_K,
        Q6_K, Q6_K, Q6_K, Q6_K,
    ), full)
    add("attn_q_norm.weight", (256,), F32, full)
    add("attn_qkv.weight", (2560, 10240), (
        Q6_K, Q5_K, Q6_K, Q6_K, Q6_K, Q6_K, Q6_K, Q6_K,
        Q5_K, Q5_K, Q4_K, Q6_K, Q6_K, Q6_K, Q6_K, Q6_K,
        Q6_K, Q6_K, Q6_K, Q6_K, Q5_K, Q6_K, Q5_K, Q6_K,
        Q6_K, IQ4_XS, Q5_K, Q6_K, Q6_K, Q5_K, Q6_K, Q4_K,
        Q5_K, Q5_K, IQ4_XS, Q5_K,
    ), recurrent)
    add("attn_v.weight", (2560, 512), (
        Q6_K, Q6_K, Q5_K, Q6_K, Q5_K, Q6_K, Q6_K, Q6_K,
        Q6_K, Q6_K, Q6_K, Q6_K,
    ), full)
    add("ffn_down_exps.weight", (640, 2560, 512), (
        IQ4_NL, Q2_0, IQ4_NL, IQ4_NL, IQ4_NL, IQ4_NL, IQ4_NL, IQ4_NL,
        Q2_0, IQ4_NL, Q2_0, IQ4_NL, Q2_0, Q2_0, IQ4_NL, IQ4_NL,
        IQ4_NL, IQ4_NL, IQ4_NL, IQ4_NL, Q2_0, Q2_0, IQ4_NL, IQ4_NL,
        IQ4_NL, IQ4_NL, IQ4_NL, IQ4_NL, IQ4_NL, IQ4_NL, Q2_0, IQ4_NL,
        IQ4_NL, IQ4_NL, IQ4_NL, IQ4_NL, Q2_0, IQ4_NL, IQ4_NL, IQ4_NL,
        IQ4_NL, IQ4_NL, IQ4_NL, IQ4_NL, IQ4_NL, IQ4_NL, IQ4_NL, IQ4_NL,
    ))
    add("ffn_down_shexp.weight", (640, 2560), (Q8_0,) * 45 + (IQ4_NL, IQ4_NL, Q8_0))
    add("ffn_gate_inp.weight", (2560, 512), BF16)
    add("ffn_gate_inp_shexp.weight", (2560,), BF16)
    add("ffn_gate_shexp.weight", (2560, 640), (
        Q4_K, IQ4_XS, Q4_K, IQ4_XS, Q6_K, IQ4_XS, Q6_K, IQ4_XS,
        IQ4_XS, Q4_K, Q4_K, Q4_K, Q6_K, Q4_K, IQ4_XS, Q6_K,
        Q4_K, IQ4_XS, Q5_K, Q6_K, IQ4_XS, Q4_K, Q6_K, Q5_K,
        IQ4_XS, IQ4_XS, Q6_K, IQ4_XS, Q6_K, Q5_K, IQ4_XS, IQ4_XS,
        Q6_K, IQ4_XS, Q4_K, IQ4_XS, Q6_K, Q6_K, Q4_K, Q4_K,
        Q5_K, Q4_K, Q6_K, Q6_K, Q4_K, Q4_K, Q4_K, Q4_K,
    ))
    add("ffn_up_shexp.weight", (2560, 640), (
        IQ4_XS, Q4_K, Q6_K, Q4_K, Q5_K, Q6_K, Q4_K, IQ4_XS,
        Q4_K, IQ4_XS, Q4_K, Q6_K, Q6_K, IQ4_XS, IQ4_XS, IQ4_XS,
        Q4_K, Q4_K, Q5_K, Q6_K, Q4_K, IQ4_XS, IQ4_XS, Q5_K,
        Q5_K, Q6_K, Q6_K, IQ4_XS, Q6_K, IQ4_XS, Q4_K, Q5_K,
        Q4_K, Q4_K, Q5_K, Q6_K, Q6_K, Q5_K, IQ4_XS, Q4_K,
        IQ4_XS, Q4_K, IQ4_XS, Q6_K, Q4_K, Q6_K, Q6_K, Q5_K,
    ))
    add("indexer.k_norm.weight", (128,), F32, full)
    add("indexer.k_proj.weight", (2560, 128), BF16, full)
    add("indexer.q_norm.weight", (128,), F32, full)
    add("indexer.q_proj.weight", (2560, 512), BF16, full)
    add("ple_conv1d.weight", (4, 10240), F16, (1,))
    add("ple_key.weight", (2560, 10240), BF16, (1,))
    add("ple_norm_conv.weight", (10240,), F32, (1,))
    add("ple_norm_key.weight", (10240,), F32, (1,))
    add("ple_norm_query.weight", (10240,), F32, (1,))
    add("ple_value.weight", (2560, 2560), BF16, (1,))
    add("ssm_a", (48,), F32, recurrent)
    add("ssm_alpha.weight", (2560, 48), BF16, recurrent)
    add("ssm_beta.weight", (2560, 48), BF16, recurrent)
    add("ssm_conv1d.weight", (4, 10240), F32, recurrent)
    add("ssm_dt.bias", (48,), F32, recurrent)
    add("ssm_norm.weight", (128,), F32, recurrent)
    add("ssm_out.weight", (6144, 2560), (Q8_0,) * 34 + (Q6_K, Q5_K), recurrent)
    return layout


MAIN_TENSORS = tensor_layout()


def check_metadata(meta):
    eps = meta.get("qwen4exp.attention.layer_norm_rms_epsilon")
    if (meta.get("general.architecture") != "qwen4exp" or
            any(meta.get("qwen4exp." + key) != value for key, value in GEOMETRY.items()) or
            not isinstance(eps, float) or not math.isclose(eps, 1e-6, rel_tol=1e-7)):
        raise Incompatible("Flash Next 模型架构或层参数不符。请选择 48 层 Q8G IQ3_S 的完整权重。")
    if meta.get("general.file_type") != FILE_TYPE:
        raise Incompatible("Flash Next 主干量化版本不符，当前自动推荐仅支持 Q8G IQ3_S。")
    if (meta.get("tokenizer.ggml.pre") != "qwen35" or
            meta.get("tokenizer.ggml.tokens") != dict(kind=8, count=VOCAB) or
            meta.get("tokenizer.ggml.token_type") != dict(kind=5, count=VOCAB) or
            meta.get("tokenizer.ggml.merges") != dict(kind=8, count=MERGES)):
        raise Incompatible("Flash Next 分词器元数据或词表长度不符。请检查权重版本。")
    for key, count in (("layer_multipliers", 3), ("head_offsets", 16), ("head_vocab_sizes", 16)):
        values = meta.get("qwen4exp.ple." + key)
        if not isinstance(values, tuple) or len(values) != count or any(type(v) is not int or v < 0 for v in values):
            raise Incompatible("Flash Next 的 PLE 索引参数不完整。请检查权重版本。")
    offsets, sizes = meta["qwen4exp.ple.head_offsets"], meta["qwen4exp.ple.head_vocab_sizes"]
    if (meta.get("qwen4exp.ple.eos_token_id") != 248044 or offsets[0] != 0 or
            any(not size or start + size > limit for start, size, limit
                in zip(offsets, sizes, offsets[1:] + (PLE_ROWS,)))):
        raise Incompatible("Flash Next 的 PLE 索引与嵌入表不匹配。请使用同一版本的完整权重。")


def _tensors(directory, count, alignment, length, layout, message):
    if count != len(layout):
        raise Incompatible(message)
    directory.tensors(count, alignment, length, layout.copy(), blocks=FLASH_BLOCKS, layout_error=message,
                      range_error="Flash Next GGUF 张量区间重叠、偏移异常或数据被截断。请检查下载是否完整。")


def identify(parts, *, required=False):
    """Return True for the tested two-shard layout, False for another model.

    A recognized but malformed Flash model raises Incompatible rather than
    appearing ready for manual deployment. No weight payload is read.
    """
    path, length = parts[0]
    if length < 24:
        raise struct.error
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), min(length, HEADER_LIMIT),
                                             access=mmap.ACCESS_READ) as data:
        magic, version, count, entries = struct.unpack_from("<4sIQQ", data)
        if magic != b"GGUF" or version not in (2, 3) or length < 24 + 24 * count + 13 * entries:
            raise struct.error
        directory = Directory(data)
        meta = directory.metadata(entries, identify=True, flash=True)
        if meta is None:
            if required:
                raise Incompatible("请选择 Flash Next Q8G IQ3_S 的完整 GGUF 权重。")
            return False
        check_metadata(meta)
        total = len(MAIN_TENSORS) + 1
        if (len(parts) != 2 or meta.get("split.no") != 0 or meta.get("split.count") != 2 or
                meta.get("split.tensors.count") != total):
            raise Incompatible("Flash Next 需要主干和 PLE 两个 GGUF 分片，请补齐同一套权重。")
        _tensors(directory, count, meta.get("general.alignment", 32), length, MAIN_TENSORS,
                 "Flash Next 主干张量类型、形状或数量不符。请选择已验证的 Q8G IQ3_S 布局。")
    path, length = parts[1]
    if length < 24:
        raise struct.error
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), min(length, HEADER_LIMIT),
                                             access=mmap.ACCESS_READ) as data:
        magic, version, count, entries = struct.unpack_from("<4sIQQ", data)
        if magic != b"GGUF" or version not in (2, 3) or length < 24 + 24 * count + 13 * entries:
            raise struct.error
        directory = Directory(data)
        meta = directory.metadata(entries)
        if (meta.get("split.no") != 1 or meta.get("split.count") != 2 or
                meta.get("split.tensors.count") != total or
                meta.get("general.architecture", "qwen4exp") != "qwen4exp" or
                meta.get("general.file_type", FILE_TYPE) != FILE_TYPE or
                any(meta.get("qwen4exp." + key, value) != value for key, value in GEOMETRY.items())):
            raise Incompatible("Flash Next PLE 分片编号或架构不符，请核对同一版本的权重。")
        _tensors(directory, count, meta.get("general.alignment", 32), length,
                 {PLE: (IQ4_NL, 160, PLE_ROWS)},
                 "Flash Next 需要匹配主干的 IQ4_NL PLE 嵌入表，请核对配套分片。")
    return True
