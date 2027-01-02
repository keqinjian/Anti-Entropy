# 无 GPU 的跨架构编译验收

已有的 `tools/cuda_images.py` 验收现成的 CUDA 二进制和对象文件。可选工具
`tools/cuda_build_evidence.py` 进一步复现构建过程，在新目录中编译并逐对象验收。
需要 Linux、CMake（项目最低 3.24；原始工具验收用 3.31.10，M5bx 后的 SM90 复验用
4.5.2；生成的 Ninja 编译数据库需包含 `output` 字段）、Ninja、Git、Python 3.10+、兼容的主机 C++ 编译器、ICU 开发文件，
以及同一套本地 CUDA Toolkit 的 `nvcc` 和 `cuobjdump`。工具不自动安装、
下载、运行推理或启动 CUDA 内核，不需要显卡、驱动或模型权重。

从干净的 Git 提交开始（允许本地实验提交），指定**源码树之外尚不存在的目录**。
生成文件和日志停留在本机；只有所有步骤成功时，stdout 才输出 JSON 验收报告。
例如 CUDA 12.8/12.9：

```sh
python3 tools/cuda_build_evidence.py \
  --cuda-root /usr/local/cuda-12.9 --work-dir ../ae-evidence-cuda12 \
  --sm 60 --sm 61 --sm 70 --sm 75 --jobs 2 --timeout 3600 \
  > ../ae-evidence-cuda12.json
```

CUDA 13 使用其支持的新目标；Pascal/Volta 已从 CUDA 13 的离线编译目标中移除：

```sh
python3 tools/cuda_build_evidence.py \
  --cuda-root /usr/local/cuda-13.0 --work-dir ../ae-evidence-cuda13 \
  --sm 90 --sm 100 --sm 103 --sm 120 --sm 121 --reject-sm 60 \
  --jobs 2 --timeout 3600 > ../ae-evidence-cuda13.json
```

工具先取得 `nvcc --list-gpu-code` 中的泛型 SM 列表，明确拒绝编译器不支持的正常构建目标。
之后以 Release、`AE_CUDA=ON`、`AE_CUBLAS=OFF`、`AE_SERVER=OFF`、`AE_DS41=OFF`、
`AE_DFLASH_PROBE=OFF`、`AE_DFLASH_CUDA=OFF`、
`BUILD_TESTING=OFF` 编译 `ae` 和 `ae_calibrate`，不继承 CMake 默认架构。另用新目录请求
一个不支持的 SM（默认 `999`），配置必须失败且日志给出针对该目标的诊断；缺依赖等
其他配置失败不是合格的反例。CUDA 13 指定 `--reject-sm 60` 可验证项目针对 Pascal 的诊断。

验收从新的 CMake 编译数据库枚举所有 `.cu` 编译项，包括还未生成的对象，而不是只扫描
磁盘上碰巧存在的文件。当前项目的 CUDA 编译单元都是 `.cu`，不声称覆盖未来采用其他
扩展名并显式标记为 CUDA 语言的源文件。每个验收对象以及两个可执行文件都必须包含所请求的泛型 native
cubin 和 PTX；专用 `a`/`f` 镜像不能替代泛型目标。报告记录源提交、编译和检查工具版本、
编译器目标列表、逐对象相对路径、镜像计数、大小和 SHA-256，以及拒绝目标的简要诊断
（完整原文仅留在本机日志）。它不证明链接后二进制里的每个内核都覆盖了所有 SM，逐对象验收覆盖的是编译单元。

`--jobs` 限制并行构建任务；`--timeout`（秒）限制 CMake 配置、构建、反例配置和镜像验收的总时长。
构建超时会终止 Linux 进程组，镜像检查单次命令超时不超过剩余时间；即使最后文件散列
超出时间预算也不签发成功报告。失败时查看工作目录中的 `configure.log`、`build.log` 或 `reject.log`，重新验收应另建新目录。
如果需要更换主机编译器，使用 `--cxx`；本地解压的 ICU 可以通过 `--icu-include` 和
`--icu-uc-library` 指定。对于临时 SDK 兼容调整等情况，使用 `--toolchain-note` 并在随附
报告中说明实际调整；该选项只保存操作者写入的说明，不核验 Toolkit 来源或修改 SDK。
分享前复核自定义工具的版本输出和操作者备注，避免带入本地路径或其他私有信息。

报告只证明该配置的**离线编译和镜像存在性**，不证明数值正确、实卡可运行、性能提升、
cuBLAS、服务端、DFlash2 或 STQ 实验路径、Windows、ARM64 或其他配置的支持。不要公开本机路径、私有日志或设备身份；
只分享可公开的汇总、验收报告和工具链限制。分别参考 [Pascal](pascal.md)、[Hopper](hopper.md)
和 [Blackwell](blackwell.md) 中的架构限制和实卡验收说明。
