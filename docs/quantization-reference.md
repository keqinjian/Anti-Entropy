# Qwen4 低位 K 量化 · CPU 参考与接入边界

[安装与诊断](preview.md#quant-compat) · [数值验收](evaluation.md)

本阶段建立 Q2_K 和 Q3_K 的原始 GGUF 解码与点积参考，不改变 Qwen4 的执行布局白名单。
它们仍不能用于 `ae run` / `ae serve` 的专家执行；不增加生产 CUDA、CPU 专家池或 Flash Next 算子。

## 编码与数值契约

每个 superblock 对应 256 个权重，分为 16 组、每组 16 个值。

| 格式 | 每块字节 | 实际 bits/weight（含尺度） | 解码 |
|---|---:|---:|---|
| Q2_K | 84 | 2.625 | `(d * s) * q - dmin * m`，4-bit 非负子尺度 s/m，q 为 0…3 |
| Q3_K | 110 | 3.4375 | `(d * s) * q`，6-bit 偏置子尺度 s 为 −32…31，q 为 −4…3 |

超块尺度 d、dmin 从原始 little-endian FP16 位模式读取，不通过 F16/BF16 的隐式转换。
两种格式共享低两位 bitplane 的排列，Q3_K 另有高位符号 mask 与跨字节的高两位子尺度。
参考实现按逻辑列顺序解包，输出 FP32；点积使用显式 FP32 FMA，顺序固定，但真实 GPU 内核的并行规约树可能不同。

`src/codec/k_lowbit.hpp` 提供内部参考接口：

- `lowbit_format(name)` 识别 Q2_K/Q3_K，不以文件名或标称模型量化判断。
- `block_bytes(format)` 与 GGUF 容器解析器共用块大小；未知枚举拒绝。
- `decode(format, encoded, values)` 与 `dot(format, encoded, x)` 接受精确匹配的完整块。空输入允许，不读取整张张量、不分配展开数组。源与目标不可重叠。
- `ae inspect model DIR --compat --json` 对这两种专家编码仍报告 `unsupported_expert_encoding`、`unsupported`，但在现有问题的 `detail` 中注明已具有 CPU 参考解码。这不是设备运行能力证明。

独立实现所用 GGUF 格式定义及外部对照固定于 llama.cpp [7f5d680](https://github.com/ggml-org/llama.cpp/tree/7f5d6806daf908a21f9ce87afc5ef23eb6e5086e)，见 [ggml-common.h](https://github.com/ggml-org/llama.cpp/blob/7f5d6806daf908a21f9ce87afc5ef23eb6e5086e/ggml/src/ggml-common.h) 与 [ggml-quants.c](https://github.com/ggml-org/llama.cpp/blob/7f5d6806daf908a21f9ce87afc5ef23eb6e5086e/ggml/src/ggml-quants.c)。默认构建无需 ggml。

## 离线验收

`ctest -R k_lowbit_reference --output-on-failure` 使用独立打包夹具检查符号、低位/高位/尺度、FP16 边界、非有限值类别、完整多块、未对齐源地址、输出边界和无效长度；并对照逻辑列顺序的 FMA 点积。

可选的外部差分工具使用 Linux 下 GNU 兼容的 C/C++ 编译器与链接器，只使用调用者已准备的、固定版本的 llama.cpp 源码，不下载依赖、不改变部署配置：

```bash
bash tests/reference/k_lowbit/run.sh . /path/to/llama.cpp
```

Linux x86-64 / GCC 14.2 实测每种格式 9,216 块：7,680 个有限半精度尺度的随机块、512 个不限尺度的随机原始块、1,024 个官方参考量化器生成的块（零值、常量、不同幅值、离群和异质尺度）。
两种合计 4,718,592 个 FP32 解码值、18,432 个逻辑顺序点积：非 NaN 逐位一致，NaN 分类一致。外部对照测试只验证表示与参考算术，不是模型精度或 GPU 性能报告。

## 候选权重的实际覆盖范围

ISTA-DASLab 发布的 [GSQ-RCO tensor-allocation](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/5b8788d17dd22efd7ba0b78c05ac2d02ce35a121/tensor-allocation) 提供每张量分配。
固定版本八份 911 项清单的 Git blob hash 已核对。将清单代入现有 Qwen4 描述符形状（并使用合成 Q8_0 PLE，零填充稀疏文件）重放诊断（可选复现：`python tests/reference/k_lowbit/replay_allocations.py --ae /path/to/ae --allocations /path/to/tensor-allocation`）：

| 标称量化包 | 120 个专家投影中 Q2_K/Q3_K 数量 | 其他尚不支持的专家投影数 | 不含 PLE/MTP 原始 GiB |
|---|---:|---:|---:|
| Q4_K_S | 10 | 0 | 19.024 |
| Q3_K_XL | 78 | 0 | 17.020 |
| Q3_K | 113 | 7 | 15.010 |
| Q3_K_XXS | 95 | 24 | 13.004 |
| Q2_K_XL | 0 | 71 | 13.006 |
| IQ3_S | 0 | 13 | 15.009 |
| IQ3_XXS | 0 | 44 | 14.007 |
| IQ2_S | 0 | 88 | 12.003 |

即使标称 Q2_K_XL 也没有使用 Q2_K 的路由投影，因此必须逐张量检查。上表的 Q2_K/Q3_K 仅具参考解码能力，所有八份仍报告未经准入。数值是合成描述符原始载荷，不代表原模型精度、GPU 实际占用或可运行状态。

建议实际 GPU 接入次序：先 Q4_K_S 验证最少 10 个新专家投影，再 Q3_K_XL 覆盖 78 个新投影（含 down），两者需要相同的非专家适配。此顺序以兼容性验证为目标，不代表 Q4_K_S 已有对应混合融合路径或更快的推理速度。真实发布的默认 PLE 分片为 BF16、另有可选 Q8_0，质量测评基于默认 BF16；不能假定可选分片精度相同。分配清单中的 `blk.1.ple_conv1d.weight` 为 BF16，旧绑定要求 F16，需要准确的 BF16 路径（不得将位模式当 F16 直接解释）。token embedding、HC、MTP 等非专家仍须单独对照完整绑定。

下一步先实现和验收基础 CUDA 行解码、矩阵投影及路由专家的 gate/up/down 算子，检查 slot pitch、传输和分层预算；对每个混合编码组合实测。
基础路径通过独立解码和 FP64 点积对照、真实模型 logits/任务、显存/锁页与端到端性能检查后，再决定可执行组合及专用 fused、MMA 等优化。参考解码通过不能自动批准用户的模型或扩大默认执行范围。
