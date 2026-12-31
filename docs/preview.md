# 逆熵 v0.1 技术预览 · 安装与排错

适用于 Windows x64 和 NVIDIA 显卡。先装好支持 CUDA 12.8 的驱动，将压缩包完整解压到可写目录，双击 **`Install.cmd`**。浏览器会打开 Studio，使用期间请保留终端窗口。安装器按需准备运行环境，模型另行下载。

- **Windows 预编译包**包含 `bin\ae.exe`。安装器优先使用已有的 Python 3.10+，缺少时下载项目专用版本。缺少 cuBLAS 12 时，会询问是否下载约 538 MiB 的 NVIDIA 组件。
- **源码包**会在本机编译。需要 Visual Studio 2022 的 C++ 桌面开发工具、Windows SDK、CUDA Toolkit、CMake 和 Ninja。安装器可按提示补齐工具，安装系统组件可能需要管理员权限。也可[自行构建](server.md#自行构建)。

<a id="practice"></a>

## 准备 Qwen4 权重

首发使用 **Unsloth Qwen4 35B A3B UD-Q6_K_XL** 的两片 GGUF（共 48.63 GiB），含 Q6_K 专家、Q8_0 嵌入表和草稿头。两片放在同一目录，无需另下 `engram` 文件。其他量化版本即使模型名相同，张量布局也可能不同。

- **首次下载**　建议在 SSD 上预留 50 GiB。在「部署」页点「一键下载 Qwen4」，选择下载源和目录。两片通过 SHA-256 校验后，点「配置部署」填入路径。也可以从 [Hugging Face 固定版本](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL) 下载 `00001-of-00002` 和 `00002-of-00002` 两片。也可以用 [ModelScope](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) 的 `0cf55b45d14d0748b18b60b317acef3f8acf6091` 版本。上游同名文件有过更新，请勿混用不同版本的分片。
- **已有权重**　在「部署」页选择整套分片所在的目录。目录里有多套权重时，选其中一片带编号的 GGUF。也可以把文件或目录直接拖到 `Install.cmd` 上。要核对文件完整性，可用 PowerShell 的 `Get-FileHash` 对照[两片的 SHA-256](../tools/studio_weights.py)。

## 第一次对话

从总览选择本机 GGUF 或下载 Qwen4。新手引导会检查文件，带你选择显卡、比较预算和启动服务。点左侧已完成的步骤可以返回修改，切换到完整部署会保留表单。顶部「?」可重新打开引导。模型就绪后，任选一条示例，编辑并发送，回答后可查看请求剖面。

总览列出可见显卡，标有「未选」的卡可在「部署」页勾选。若诊断提示 `CUDA_VISIBLE_DEVICES`，想让本次启动看到全部显卡，可在新的 PowerShell 窗口运行 `$env:CUDA_VISIBLE_DEVICES = $null`，再从同一窗口运行 `.\Install.cmd`。先退出旧工作台，避免重复打开已有实例。

1. 在「部署」页选择显卡，设定每张卡的显存上限、主存、锁页内存和 CPU 核数。锁页内存计入主存预算。
2. 点「预览预算」，通过后点「启动服务」。预览只核算容量，修改设置后需重新预览。
3. 等模型装载完成，在「运行」页输入问题，按 Ctrl+Enter 发送。

在「部署」页点「比较三档推荐」可自动填写参数。用 PowerShell 启动 Studio 时，`-Recommend` 支持以下三档。默认都用单路、严格计算和 FP32 历史。Boost 需手动选择，可能改变回答。

| 档位 | 适用场景 |
|---|---|
| 均衡 `balanced` | 日常对话，兼顾首字等待和连续生成。首次做本机调优时从这里开始。 |
| 速度优先 `fast` | 依照资源上限选择缓存、草稿或 GPU 直读专家。小显存直读可能占用大量锁页内存，先看预览。 |
| 节省资源 `economy` | 减少 CPU 用量，缩短上下文并关闭草稿和原文查找。 |

把下例的路径换成本机目录，启动后到「部署」页预览并确认。

```powershell
.\Install.cmd -Recommend fast -Weights "D:\models\Qwen4"
```

可追加 `-Gpu 0 -VramMiB 7168 -RamMiB 26624 -PinnedMiB 128 -Cores 8` 限定资源。本例给 0 号卡 7 GiB 显存、26 GiB 主存，其中最多锁页 128 MiB。

<a id="tune"></a>

## 首次实测调优（可选）

用一张或两张卡预览均衡档，保持模型未加载。已有服务请先「卸载模型」或「停止服务」。在「调优」页选择快速实测，或用下面的命令从本地权重直接开始。

```powershell
.\Install.cmd -QuickTune -Weights "D:\models\Qwen4"
```

快速实测以两轮总耗时为目标，在指定的资源和计算精度内挑选一个候选。最多 180 秒、6 次运行。前两次先筛选，未胜出就保留原方案。胜出后用另外两份材料交叉验证。试验会占用所选显卡，可随时取消，通过后由你决定是否应用。第一次建议用均衡档和 FP32 KV。完整试验可另选目标和预算。

[Bunny](../tools/README-bunny.md) 会在本机加载模型，对比当前策略和候选的首问与追问总耗时。初选胜出后，再换两组题并交换测试顺序。两组复测均达标后，可手动点「应用」。取消或未达标时沿用原策略。

想恢复原方案，可在「调优」页撤回。应用或撤回后，停止仍保留的旧服务，重新预览并启动。

## 管理模型和配置

- **保存与切换**　预览通过后点「保存配置」。换模型时先「停止服务」，再选新权重或从「配置库」载入已存配置，重新预览并启动。删除配置会保留权重和调优记录。
- **临时释放显存**　「卸载模型」保留 API 地址，点「重新装载」沿用原配置。「停止服务」会关闭地址。关闭浏览器标签页后服务仍会运行。完全退出时先停止服务，再到终端按 Ctrl+C。

<a id="long"></a>

## 遇到问题

| 现象 | 处理方法 |
|---|---|
| 分片缺失或校验失败 | 核对两片编号、权重版本和 SHA-256。若已有同名文件校验失败，请另选目录下载。 |
| 显存不足或长文放不下 | 先释放其他程序占用的显存，把并发降到 1。上下文要容纳问题、历史和回答，按实际需要调整后重新预览。可参考[不同显存预算的配置](performance.md)。 |
| 缺少 cuBLAS 12 | 预编译包可运行 `.\Install.cmd -InstallCuBLAS`，或将同一版本的 `cublas64_12.dll` 和 `cublasLt64_12.dll` 放入 `bin`。 |
| 页面提示入口失效 | 在原浏览器刷新，或重新打开桌面快捷方式。直接打开 HTML 只能离线浏览。 |

在解压目录打开 PowerShell。只检查本地依赖可用 `.\Install.cmd -CheckOnly`。下面第一行检查运行环境、引擎和显卡。已有权重时，还可用后两行检查 GGUF 文件头和分片编号，保存诊断报告。

```powershell
.\Install.cmd -Doctor
$weights = Read-Host '输入本机 GGUF 文件或分片目录的完整路径'
.\Install.cmd -Doctor -Weights $weights -Report .\diagnosis.json
```

`-Doctor` 不下载文件或加载模型。诊断结果为脱敏 JSON，请先按 `blocked` 项的提示排查。`-Report` 需指定新文件名。依赖齐全后可用 `.\Install.cmd -Offline` 离线启动。配置和试验记录默认保存在 `%LOCALAPPDATA%\AntiEntropy\Studio`。

<a id="speed"></a>

## 测速与本地 API

先在 Studio 卸载模型。根据[显卡与预算](performance.md)选择配置名，按实际设备修改显卡编号。下例的资源上限为 0 号卡 10 GiB 显存、32 GiB 内存和 8 核。

```powershell
$weights = Read-Host '输入 Qwen4 分片目录的完整路径'
.\Install.cmd -Benchmark q4-mapped-10 -Gpu 0 -Weights $weights
```

默认测三组代码审查和追问。加 `-Rounds 3` 可连续测三轮，加 `-Quality` 则改测 12 道工程题。两项分开使用。报告默认保存在 `out\measure`，可加 `-Report .\speed.json` 指定位置。汇总表仍在 `out\measure\results.csv`。

两个测速报告可用 `python tools/compare_preview.py first.json second.json` 对照。工具会核对七笔输入、输出与草稿计数，标明无法直接配对的原因。首轮和同一进程里重复材料的结果分开统计。

接入外部客户端时，先按[本地服务说明](server.md#启动)设置 `AE_API_KEY`。要保留 Studio 的部署选项，用 `.\Install.cmd -UseApiKey` 启动工作台，从「运行」页复制推理地址。直接用测速配置启动服务时，把上例的 `-Benchmark` 换成 `-Serve`。客户端使用同一密钥和 `GET /v1/models` 返回的模型 ID。
