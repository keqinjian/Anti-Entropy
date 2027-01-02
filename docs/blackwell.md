# Blackwell 原生编译与验收

本节区分构建能力、实际设备运行和性能。不能仅凭 CUDA 成功配置、显卡可枚举或 CPU CI 通过，宣称 Blackwell 整模已经可用。

## 架构矩阵

| 硬件 | CC / SM | 原生目标的最低 CUDA Toolkit |
|---|---|---|
| RTX 50 系列、RTX PRO Blackwell | 12.0 / 120 | 12.8 |
| B200 / GB200 | 10.0 / 100 | 12.8 |
| B300 / GB300 | 10.3 / 103 | 12.9 |
| GB10 | 12.1 / 121 | 12.9 |

来源：[NVIDIA CUDA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus)、
[CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)、
[CUDA 12.9 release notes](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-toolkit-release-notes/index.html)。
此表不意味着逆熵已完成对应型号、平台（例如 GB10 的 Arm 主机）的全系统验收。

不指定 CUDA 架构且使用配套 CUDA Toolkit 时，nvcc 默认目标如下（编译器与工具包版本不一致时保守取双方支持的范围）：

| CUDA | 默认 SM |
|---|---|
| 12.0–12.7 | 70, 75, 80, 86, 89, 90 |
| 12.8 | 70, 75, 80, 86, 89, 90, 100, 120 |
| 12.9 | 70, 75, 80, 86, 89, 90, 100, 103, 120, 121 |
| 13.x | 75, 80, 86, 89, 90, 100, 103, 120, 121 |

显式 `CMAKE_CUDA_ARCHITECTURES`（含现有缓存）、`CUDAARCHS` 或 Studio 的 `-Architectures` 保持优先级。Windows 源码启动器会对显式 SM100/120、SM103/121 提前核对编译器版本，不覆盖用户明确设置的 `CUDACXX`；使用 `native` 时仍由 CMake 探测设备，若机器安装多个 CUDA 版本，建议主动设置 `CUDACXX` 为适配硬件的 toolkit。默认目标不使用架构专有的 *a/*f 扩展，不要求设备支持新数值格式。CUDA 13 不再默认生成 SM70；混卡选用 CUDA 12.8/12.9，特别是包含 SM103/121 时选 12.9。

## 无 GPU 的编译验收

安装 CUDA Toolkit 和依赖（不需要 GPU 驱动参与编译），例如 Linux CUDA 12.9：

```sh
cmake -S . -B out/blackwell -DCMAKE_BUILD_TYPE=Release \
  '-DCMAKE_CUDA_ARCHITECTURES=100-real;103-real;120-real;121-real' \
  -DAE_CUDA=ON -DAE_CUBLAS=ON -DAE_SERVER=OFF -DBUILD_TESTING=OFF
cmake --build out/blackwell --target ae ae_calibrate --parallel 3
python3 tools/cuda_images.py --sm 100 --sm 103 --sm 120 --sm 121 \
  out/blackwell/ae out/blackwell/ae_calibrate
out/blackwell/ae --version
```

在 CUDA 12.8 只指定 `100-real;120-real`。默认发行构建保留传统卡和 PTX；单机专编可只包含所需目标，`-real` 不附带 PTX。
检查实际安装/发行的每个 CUDA 可执行文件中的相应 cubin，而非仅检查构建命令。验收工具调用 `cuobjdump`，任何文件缺少所需泛型原生目标即非零退出；指定 `--require-ptx` 可同时验收 PTX（显式 `-real` 构建不应传此选项）。可传入每个 CUDA 编译对象继续检查覆盖情况；镜像验收报告包含 SHA-256 和计数，不运行任何 CUDA 内核，也不证明每个链接后的内核对应所有目标。`ae devices` 中的可选 `cuda_targets` 是**配置的**目标列表（可能是 `native`），不是对加载或真实运行的保证；Doctor 会报告 Blackwell 原生目标是否显式配置。旧二进制缺少该字段时结论是未知，不直接认定硬件不支持。
PTX 的向前兼容与原生 cubin 不同，参考 [NVIDIA Blackwell compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/)。

## 实卡验收顺序

1. 核对驱动、`ae devices`、真实 `--plan` 的设备、显存、精度和上下文；分别测试严格档。
2. Linux 选择单张实际可见卡，运行 `CUDA_VISIBLE_DEVICES=0 bash tools/cuda_smoke.sh 120`（按实际 SM 替换）。脚本编译且执行原生数值测试，**不应在无卡主机上执行**。
3. 对固定 Qwen4 Q6/IQ3、Flash Next IQ3 相同权重、输入、资源上限与精度，比较 2K/8K/16K 预填和长答、续问、显存低预算/全驻留，并记录质量、峰值显存、冷启动与稳态。再测试 Boost、MTP、Graph、异构卡组合；对相同模型同尺度实测，不能从小规模合成测试推出速度。
4. 保留 SM89/SM70 实测限定的特定快速路径（例如 Flash RT 双步、某些固定 cuBLAS 方案）；不能把等号机械改成大于等于。现有 SM80+ 通用算子在硬件与编译能力允许时可复用；Blackwell NVFP4、特有 MMA 等是另行研究方向。未测量前不把它们接入严格档或宣称性能提升。

需要可复现的跨架构构建、逐对象检查和不支持目标的反例时，参见 [无 GPU 的跨架构编译验收](cuda-build-evidence.md)。
