# Hopper 原生编译与验收

H100、H200、GH200 的 CUDA Compute Capability 为 9.0（SM90）。
参见 [NVIDIA CUDA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus) 和
[Hopper compatibility guide](https://docs.nvidia.com/cuda/hopper-compatibility-guide/)。
项目最低 CUDA 12.0，nvcc 的通用默认构建目标包含 SM90；完整版本矩阵见 [GPU 架构矩阵](blackwell.md)。

这里的支持范围是**通用原生编译与现有通用算子的能力选择**，并非 Hopper 实卡推理或性能验收。
保留 SM70/SM89 专项路径的原有设备限制，不扩大 Ada RT、Bonsai MTP 等实测硬件限定。
已有 SM80+ 通用整数/半精度算子仍需满足原来的运行时能力门槛。
不引入仅 SM90a 可执行的指令；WGMMA、TMA、FP8 等 Hopper 特有优化需要独立数值与性能验证。
GH200 的 Grace Arm64 主机、CPU-GPU 一致性内存及平台发布包未单独验收。

## 无卡编译检查

可使用 CUDA 12.9 与项目依赖，也可选择兼容的受支持工具链。

```sh
cmake -S . -B out/hopper -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90-real -DAE_CUDA=ON \
  -DAE_CUBLAS=ON -DAE_SERVER=ON -DBUILD_TESTING=OFF
cmake --build out/hopper --target ae ae_calibrate --parallel 3
python3 tools/cuda_images.py --sm 90 out/hopper/ae out/hopper/ae_calibrate
out/hopper/ae --version
```

`90-real` 仅编译原生 cubin；使用 `90` 同时生成 PTX。
显式 CMake 架构列表、`CUDAARCHS` 或 Windows 源码启动器的 `-Architectures` 优先。
`ae devices` 的 `cuda_targets` 和 Doctor 表示配置的目标，不代替
`cuobjdump` 对最终包的核对；旧二进制无法报告该字段时，原生目标状态按未知处理。
可将 CUDA 编译对象一并传给镜像检查脚本核对覆盖。该检查不执行 CUDA 内核。

## 实卡验收

1. 核对驱动、`ae devices` 中的 GPU 与显存，并执行 `CUDA_VISIBLE_DEVICES=0 bash tools/cuda_smoke.sh 90`，该脚本必须在可用实卡上运行。
2. 用相同权重和输入验收 Qwen4 Q6/IQ3、Flash Next IQ3 严格档，包含长预填、长答、续问、低显存预算和全驻留；记录正确性、峰值显存及冷启动/稳态速度。
3. 再单独验收 Boost、MTP、Graph、混卡及服务端多请求。不要用其他架构的性能、数值或稳定性数据替代实测；未完成的路径不宣称通过。
