# Pascal 编译兼容与验收（实验性）

| 计算能力 / SM | 代表设备 | 整数点积 |
|---|---|---|
| 6.0 / 60 | Tesla P100 | 通用整数运算 |
| 6.1 / 61 | Tesla P4、P40、GTX 10 系列（含 1080 Ti） | 原生 DP4A |

来源：[NVIDIA 旧款 CUDA GPU 计算能力列表](https://developer.nvidia.com/cuda/gpus/legacy)。
两代芯片都没有 Tensor Core；Pascal 的 FP32 路径不等于 Volta 的 FP16 MMA。
CUDA 13 已移除 SM60/61 离线目标的支持，参见
[NVIDIA CUDA Toolkit 架构支持说明](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/)。
因此本实现仅增设源码编译入口，不将 SM60/61 加入默认发行包，推荐匹配的 CUDA 12.8 或 12.9 工具链（其他 CUDA 12.x 版本未逐一测试）。

## 构建

Linux（无需 GPU 参与编译）：

```sh
cmake -S . -B out/pascal -DCMAKE_BUILD_TYPE=Release \
  '-DCMAKE_CUDA_ARCHITECTURES=60-real;61-real' \
  -DAE_CUDA=ON -DAE_CUBLAS=ON -DAE_SERVER=OFF -DBUILD_TESTING=OFF
cmake --build out/pascal --target ae ae_calibrate --parallel 3
python3 tools/cuda_images.py --sm 60 --sm 61 out/pascal/ae out/pascal/ae_calibrate
out/pascal/ae --version
```

Windows 源码构建：`tools\start-studio.ps1 -Architectures '60-real;61-real' -BuildOnly`，可使用
`CUDACXX` 显式选择 CUDA 12.8/12.9 的 nvcc。脚本对数字目标检查其实际编译器支持；
默认 `native` 由 CMake 探测，不保证自动切换 CUDA 版本。混用较新显卡时显式列出所需
目标，并选用兼容各目标的同一工具链。Studio 自动设备推荐仍保守面向既有验收设备，
Pascal 请优先通过 CLI 显式选择设备和参数，不能将源码启动器能编译视作 Studio 自动部署已验收。
SM60 与 SM61 分别编译，不能把 SM61 cubin
用于 SM60。Doctor 的 `pascal_build` 报告的是编译配置，不是运行结果。

## 执行边界

- Qwen4 和 Flash Next 的 Pascal 适配使用现有严格矩阵配方；严格档在 SM60/61 不选择
  Tensor Core/混合矩阵路径。Qwen4 显式选择非严格矩阵配方会拒绝（含混合 GPU 组合）；Flash Boost
  仍要求至少 SM70 及以上所有 GPU，且至少一张 SM80+。
- 编译阶段，SM60 的四个有符号字节点积使用等价整数积加；SM61 及以上保留原生 DP4A。
  双行/三行 Flash 专家选择在 SM60/61 使用满 warp shuffle 同值检测，保持同票时原始 ID 顺序与跨行合并顺序。Volta 及更新目标保留原有 MATCH.ANY。
- 其他模型、仅特定架构适用的快速方案及 Graph/MTP、压缩缓存等仍以各自现有条件为准；
  尚未在 Pascal 上完成这些组合的实卡质量与性能验收。没有降低其他设备的数值要求，
  也不从编译成功推导 Qwen4/Flash Next/Bonsai 整模已经可运行。

## 实卡验收

1. 分别在 P100（SM60）与 P40/P4/GTX10（SM61）上核对 CUDA 驱动、`ae devices` 的实际设备与目标、真实
   模型的 `--plan`、显存上限和资源计划。
2. 单卡执行 `CUDA_VISIBLE_DEVICES=0 bash tools/cuda_smoke.sh 60`（SM61 替换数字）。
   此脚本需要真实 GPU，不能在无卡编译主机上运行；包括 signed-byte dot 边界与成对专家路由的 CUDA 测试。
3. 首先使用 `--matmul strict --eager --parallel 1 --mtp 0` 验收基础生成：
   固定权重、输入及随机种子，比较单 token、2K/8K 等上下文与长答的 token/数值差异，
   同时记录内存、显存驻留与冷/热吞吐。仅在基础通过后再验证 Graph、MTP、混合 GPU、
   其他缓存布局或低位权重，且不要把单卡结果推广到所有 Pascal 设备。

无实卡的验证范围为编译器输出、cubin 覆盖与 CPU 测试；不宣称运行正确性和性能优势。
