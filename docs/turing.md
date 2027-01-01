# Turing（SM75）构建与实验调优

T4、RTX 20 系列和 GTX 16 系列可能同为 SM75，但 GTX 16 系列没有 Tensor Core。架构号不等同于实际硬件能力。以下为源码构建的实验路径，不代表旧版预编译包已经包含 SM75，也不表示在所有 Turing 型号上完成了性能验收。

## 构建

nvcc 默认包含 SM75、SM80、SM86、SM89、SM90；CUDA 12.x 还包含 SM70，CUDA 13.x 不再支持 Volta 离线编译。自 CUDA 12.8/12.9 起还加入对应 Blackwell 目标，完整列表见[架构矩阵](blackwell.md)。SM80/86 显式目标确保 A100、RTX 30 系列等 Ampere 设备能使用按 Ampere 编译的内核，而不只是从较旧的 PTX 即时编译回退路径。显式 `CMAKE_CUDA_ARCHITECTURES`（含已有缓存）优先；`CUDAARCHS` 仅在未指定目标列表时初始化。换用另一套编译器或 CUDA 工具链时，请使用新的构建目录。混用 V100 与 Turing/Ada 时保留 CUDA 12.x。

Linux 单卡 CLI 示例（需要支持的 CUDA 工具链、C++20 编译器及 ICU）：

```sh
cmake -S . -B out/turing -DCMAKE_BUILD_TYPE=Release -DAE_CUDA=ON -DAE_CUBLAS=ON -DAE_SERVER=OFF -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build out/turing --parallel 2
ctest --test-dir out/turing --output-on-failure
out/turing/ae devices
```

这是 CLI/算子测试的构建配置，不包含 HTTP 服务。请按实际可用显存和 RAM 选择预算。CLI 未显式传入 `--cores` 时默认不超过探测到的物理核数；显式预算不会被自动缩小，run/serve 超额仍报错。

## 实验开关

三个实验开关默认关闭，原数值策略不变。Strict 路径不启用近似专家乘法。以下开关独立，适用于相应的 Qwen4 IQ3 Boost 路径：

| 环境变量 | 作用 | 约束 |
|---|---|---|
| `AE_TURING_MMA=1` | 原生 SM75 INT8 Tensor Core 路由专家预填充 | 硬件名称保守匹配已知 TC 型号，并校验已编译 SM75 目标；GTX 16 或未知型号不启用此 Tensor Core 路径 |
| `AE_TURING_Q5_DP4A=1` | 复用三位补偿 Q5_K QKVZ 短序列算子 | SM75，Boost、混合 IQ、1–3 行、2048×12288 且无已准备的验证面板；无需 Tensor Core |
| `AE_QWEN_PROMPT_WINDOW=1` | 已知单次输入按实际 token 数缩小自动窗口，释放空间给专家缓存 | 不限制显卡架构；仅单卡 staged Boost 的 mixed IQ 基线（不使用 mapped、额外 decode/Down 缓存、MTP/lookup），全输入可放入窗口，保持相同驻留层与请求精度策略；不覆盖显式窗口或服务配置 |

强制验收 Turing Tensor Core 算子（已知 TC 的 SM75 设备）：

```sh
AE_TURING_MMA=1 AE_TEST_EXPECT_TURING=1 out/turing/ae_dense_test
```

## Bunny 实验筛选

在源码仓库中运行，按设备调整预算。此模式加载整模，建议独占一张 SM75 显卡。

```sh
python tools/bunny_kernels.py --mode turing --engine out/turing/ae --weights /path/to/Qwen4-IQ3 \
  --gpu 0 --cores 2 --vram-mib 13824 --ram-mib 8192 --out out/turing-trial
```

Bunny 在 512 词元输入上分别比较默认路径、DP4A、MMA 和二者联合。GTX 16 及未知型号只试 DP4A。用另一个 1002 词元输入反序复核最快方案。两次都要求生成的 128 个词元与对应基线一致、专家驻留和投影预算匹配、推理总耗时缩短超过 3%。MMA 还须实际执行整数专家行。

查看 `out/turing-trial/turing.json`。若状态为 `candidate`，将 `cli_environment` 应用于独立的 `ae run` 进程即可试用，`arguments` 为复测所用参数。该模式只给出单卡 Boost CLI 建议，保留已有算子表和服务默认设置。

## 实测参考：单张 Tesla T4

以 `d0ff9f5` 为基线的同一候选构建（含 Linux 可移植性修复），三个实验开关关闭作为对照。CUDA 13.0.88，[Qwen4 35B A3B UD-IQ3_XXS 固定版本](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-IQ3_XXS)，两片 SHA-256 分别为 `0a55bfdb706aef740d138c4d1c4c0ac19ca4d715eaf5c37523bb0a028edc20e4` 和 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`。相同权重、输入 token、greedy 输出，context 2048、window 512、显存预算 13824 MiB、RAM 8192 MiB、pinned 128 MiB、1 物理核、MTP/lookup 均关闭。以下是单次观测，不是跨设备性能保证。

| 512 输入 / 256 输出 | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| 原 Boost | 188.2 | 31.0 |
| SM75 MMA | 206.3 | 30.4 |
| Q5 DP4A | 181.3 | 33.2 |
| 两者同时 | 201.1 | 33.4 |
| 两者同时（复测） | 201.5 | 32.8 |

输出 256 个 token ID 全部一致。1002 输入/128 输出复测，原 Boost 241.3 / 30.1，两者同时 251.7 / 32.2，输出 ID 一致。强制 SM75 路径的五种 IQ/Q4 编码、7/16/33/65 token 路由形状及 Q5 1/2/3 行数值测试通过，当时的完整 CLI 构建 CTest 16/16 通过。上述结果来自复审前候选；复审补充的两位 Down、IQ3_S/P Down 和独立参考哨兵也已在 T4 上通过 GPU 数值回归。复审后完整构建与 CTest 17/17 通过（新增独立 CPU window planner 回归），Python 测试运行 462 项、跳过 3 项。此前 CUDA 13.0 的默认双架构配置下，routed_tensor 与 dense 两个 CUDA 对象交叉编译成功，cuobjdump 确认各自包含 SM75 和 SM89 cubin；这不是 SM89 真机运行或完整发布包验证；新增 SM80/86 目标也尚未完成 GPU 构建与真机验收。尚未验证 RTX 20、GTX 16、Windows、混卡或服务端真实硬件。

发布 Windows ZIP 时，应在 CUDA 12.8/12.9 构建中按[架构矩阵](blackwell.md)检查所用工具链默认或显式配置的全部实际目标，并用 `cuobjdump --list-elf` 核对最终解压包内的引擎二进制，不能把源码配置或 Linux 编译结果视作 ZIP 的实测证据。

已有 mapped codec 也值得在具备足够锁页内存的设备上实测：同一 T4 workload，显式 `--codec-policy mapped --pinned-mib 3072` 得到 233.2 / 33.8 tok/s，缓存 370 slots，对比上述 pageable 313 slots。追加等预算对照（两种 codec 都允许 pinned 3072 MiB）得到 baseline 199.6 / 32.0 tok/s、mapped 233.2 / 33.8 tok/s，256 个输出 ID 相同；实际锁页峰值分别约 103 MiB 与 2989 MiB，H2D 7.54 GB 与 5.60 GB。仍是单次观测，不要自动扩大用户的锁页内存限制。参见 [Bunny 调优](../tools/README-bunny.md)。

复现输入是随文档保存的纯合成 token 序列：[512 token](benchmark-inputs/turing-prompt-512.txt)、[1002 token](benchmark-inputs/turing-prompt-1002.txt)，SHA-256 分别为 `c7a46b976d1ed6ccb6356c1b64735b886d359591cb7abe5da11f3473fcc3de74` 与 `1e608d700d8e3836455fe7c5cdd1d7e701b4429919fb521f3aefbed9f0270814`。文件不含用户请求或模型数据。先确认显存预算适合目标设备，下面只复现 T4 观测的 512/256 条件，`MODEL` 是已有本地权重目录：

```sh
MODEL=/path/to/Qwen4-IQ3
INPUT=$(cat docs/benchmark-inputs/turing-prompt-512.txt)
# 先运行对照，保留 stderr 的计划和统计、stdout 的输出。
env -u AE_TURING_MMA -u AE_TURING_Q5_DP4A -u AE_QWEN_PROMPT_WINDOW \
  out/turing/ae run "$MODEL" --gpu 0 --cores 1 --vram-mib 13824 --ram-mib 8192 \
  --pinned-mib 128 --context 2048 --window 512 --ple-source file --matmul boost \
  --mtp 0 --lookup 0 --effort off --temperature 0 --seed 42 --tokens "$INPUT" --trace-input --trace-output --max-tokens 256
# 相同命令的 env 前缀替换为以下组合，其他条件不变：
# env -u AE_QWEN_PROMPT_WINDOW AE_TURING_MMA=1 AE_TURING_Q5_DP4A=1
```

1002 输入的对照只替换输入文件与 `--max-tokens 128`。独立轮次交替运行；分别报告加载、prefill、decode、输出 ID 和实际路由行计数，不能将加载耗时混入 token/s。该示例不下载权重，也不改变用户资源上限。

## 长输入与持续解码（T4，复审后源码）

复审后同一 SM75 二进制，所有参数不变、固定 greedy 与 Qwen4 IQ3 权重、显存 13824 MiB、RAM 8192 MiB、pinned 128 MiB、单物理核、baseline codec、file PLE、MTP/lookup 0、window 2048。对照关闭实验开关，新版只开启 MMA 与 DP4A。使用公开的逆熵技术文档与源码（固定基线 d0ff9f5）构造纯合成输入，末尾要求详细技术评审。输入 token 文件：[4096](benchmark-inputs/turing-docs-4096.txt)、[8192](benchmark-inputs/turing-docs-8192.txt)、[16384](benchmark-inputs/turing-docs-16384.txt)，SHA-256 依次为 `0746eb08de70e09d3039a1280b5bd4ce2eae618a1458fb7e19ebce43d53c0cc7`、`bbb44f36026dff05dbe43abe001e58ed24188a42638878c30163a5a0c625a380`、`f695d0dff9b0f4f75d63c0e60b52d06b97d6c2bb95156384ade9b916440a7da1`。

| 实际输入 | context 容量 | 输出 | 原 Boost pp / tg | 新版 pp / tg | 共同输出前缀 |
|---:|---:|---:|---:|---:|---:|
| 4096 | 8192 | 1024 | 110.5 / 29.5 | 118.7 / 31.7 | 1024 |
| 8192 | 12288 | 1024 | 114.1 / 26.7 | 126.4 / 30.0 | 4 |
| 16384 | 20480 | 1024 | 121.5 / 28.6 | 138.8 / 31.4 | 753 |

单位 tok/s；每组输入 ID 完全一致、没有截断、都在输出预算终止。对照全部为 FP32 专家预填充，启用后约半数专家行使用三位补偿原生 MMA。8K/16K 自然生成轨迹出现差异，符合 Boost 的混合精度设计但不是逐 token 等价；不同轨迹的 decode 速率仅作为单次独立观测，不能将全部差异归因于新算子。实际输出长度相同，不意味着路由相同。 8K 自然生成的首次分歧（第 5 个 token）使用完全相同的共享前缀另行运行 `--trace`，原版 ID 22275（Anti）和 37935（RFC）的 log 概率差 0.0416 nat，新版顺序相反、差 0.0365 nat。这是近似并列的选择翻转；该诊断不计入吞吐数据，也不代表所有后续 token 或任务的精度界限。

另做独立 [8192-token 固定答案检索](benchmark-inputs/turing-retrieval-8192.txt)（SHA-256 `532a06e2a308409bbc57be84a8603768e43ae8ff9212ed90b2275108b0e20189`），在约第 42、4083、8124 输入 token 分别插入唯一键，末尾要求 JSON。两组均准确返回 BIRCH-47、TOPAZ-83、CIRRUS-26，33 个输出 ID（含终止标志）完全一致，正常 EOS。单个检索题不代表全面任务质量验证。 Strict 的额外 A/B 使用同一 4096 输入、context 8192、window 2048、128 输出，三项实验开关全部打开与全部关闭时均为 161792 FP32 专家行，输入、输出 ID 完全一致。

复现长输入时，使用上面的命令，替换 `INPUT` 文件、`--context`、`--window 2048` 和 `--max-tokens 1024`，并指定 `--codec-policy baseline`。独立检索题使用 context 12288、window 2048、max-tokens 128。更长 KV 会挤占专家缓存，故不要在不改变容量设置的情况下直接归因比较不同长度的运行速度。

实验开关按单次 CLI 命令启用。Studio 和 Bunny 的常规调优及算子校准会清理这些继承的环境变量，避免产生未标注的测量结果；这些开关目前不属于已注册的调优策略；`ae serve` 明确拒绝启用它们。应先跑数值回归，再在目标硬件使用相同输入、预算和采样策略比较稳定吞吐与输出。不根据单算子微基准或一次测速承诺端到端收益。

手动 guarded 精度的 4096 输入、context 8192、window 2048、128 输出额外 A/B：原路径 138.2 / 29.4 tok/s，新路径 165.8 / 33.5 tok/s；原 161792 行 FP32，新 4096 行 FP32、96256 行两位补偿、61440 行三位补偿。共同输出前缀 4 token，因此不把它当作逐 token 等价或普遍任务质量证明。该手动档仍为实验功能。

临时 Q5 DP4A CUDA event 微基准（不纳入生产代码）：固定真实内核、相同合成 Q5 权重与激活，1/2/3 行短投影，单 bank 重用与双 bank 轮换各两次。单 bank 旧路径约 206/232–255/291–296 µs，新路径约 96/123/149 µs；双 bank 旧路径约 237–247/240–255/296–298 µs，新路径约 102/123/149 µs。微基准只证明该形状算子存在加速机会，不能等同于完整模型吞吐。
