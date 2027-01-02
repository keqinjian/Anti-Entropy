# 逆熵 v0.1 技术预览 · 安装与排错

适用于 Windows x64 和 NVIDIA 显卡。先装好支持 CUDA 12.8 的驱动。预编译包解压和运行前请参考[发布签名与校验指南](release-security.md#verify-release)。没有签名清单的旧版本尚不能通过此协议认证。确认来源后将压缩包完整解压到可写目录，双击 **`Install.cmd`**。安装器按需准备运行环境，模型另行下载。

**桌面快捷方式**　双击 `Install.cmd` 首次安装时，回车添加「逆熵 Studio」，输入 `n` 跳过。此选择只对本目录生效。以后可用 `Install.cmd -Shortcut` 补建。脚本安装可显式传入 `-Shortcut` 或 `-NoShortcut`，默认不创建。其他目录的同名快捷方式会保留。

**桌面版**　含 `bin\AntiEntropy.exe` 的安装包默认打开独立窗口。再次双击快捷方式会唤回同一窗口。空闲时点 × 退出，有模型服务、下载或任务时点 × 收到系统托盘。右击托盘图标还可在浏览器打开同一工作台。需要彻底退出时，先停止服务和任务，再关闭窗口。网页模式可用 `Install.cmd -Browser`，使用期间保留终端。

**从源码构建桌面版**　运行 `Install.cmd -Desktop`，或为 CMake 添加 `-DAE_DESKTOP=ON`，构建 `ae_desktop` 目标。首次构建下载带 SHA-256 校验的 [WebView2 SDK](https://www.nuget.org/packages/Microsoft.Web.WebView2/1.0.3537.50)。离线构建时，给安装器设置环境变量 `AE_WEBVIEW2_SDK`，或给 CMake 指定同名目录选项，指向已解压的 SDK 根目录。桌面版使用 [WebView2 Runtime](https://developer.microsoft.com/microsoft-edge/webview2/)，加载失败可切到浏览器。

- **Windows 预编译包**包含 `bin\ae.exe`。安装器优先使用已有的 Python 3.10+，缺少时下载项目专用版本。缺少 cuBLAS 12 时，会询问是否下载约 538 MiB 的 NVIDIA 组件。
- **源码包**会在本机编译。需要 Visual Studio 2022 的 C++ 桌面开发工具、Windows SDK、CUDA Toolkit、CMake 和 Ninja。安装器可按提示补齐工具，安装系统组件可能需要管理员权限。也可[自行构建](server.md#自行构建)。

**更新 Studio**　按 Ctrl+K 搜索「检查更新」，或点右上角「本机已连接」。确认版本和下载大小后点「立即更新」。独立窗口从 GitHub 下载 Windows 包，核对 SHA256，再解压到同级版本目录。等手上的请求完成，退出旧版，在更新窗口按回车启动新版，也可以稍后双击新版的 `Install.cmd`。原目录的模型、旧版程序和快捷方式保留，配置库沿用本机的默认位置。使用自定义 `--state` 时请继续指定原路径。

也可以双击根目录的 `Update.cmd`。在 PowerShell 中运行 `./Update.cmd --check --json` 只查版本。Preview 6 及更早的安装包需先手动下载一次带有更新入口的版本。

**CUDA 暂停与升级**　更新助手保留已有 `.local/PAUSE-CUDA`，并在新版记录直接升级来源 `.local/UPDATE-SOURCE`。支持来源检查的新版启动前会检查本目录和记录的直接前任；若已准备新版后才暂停 CUDA，直接启动也会被阻止。已准备的目录如无来源记录，可在已支持此记录的源安装中重新运行 `Update.cmd` 补齐；更早的更新助手尚不能写入记录，直接使用它准备的新版无法自动识别来源，须人工检查两边暂停状态。只查版本不会写入记录。来源目录移走、归档或记录无法核实时，启动保守停止：仅在手工确认主机恢复、核实旧目录确已不存在或已核实来源后，才可手动移走 `.local/UPDATE-SOURCE` 关联文件；不要自动删除暂停记录。检查限于本安装和直接升级来源，不扫描其他独立安装或全主机，也不保证早于直接前任的安装后来产生的暂停自动传遍升级链。

**使用 V100 或 TITAN V**　Windows 包内含 SM70 原生代码。源码编译请选择 CUDA 12.8 或 12.9。[NVIDIA 从 CUDA 13 开始移除了 Volta 的离线编译支持](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers)。多版本共存时可在本次 PowerShell 窗口设置 `$env:CUDACXX = "$env:CUDA_PATH_V12_8\bin\nvcc.exe"`。

**使用 H100 / H200 / GH200**　默认 CUDA 12+ 的 nvcc 构建包含通用 SM90；旧包可能仅依赖 PTX。请先核对 [Hopper 原生编译与验收](hopper.md)。真实运行、精度和性能尚待实卡验证；Grace Arm64 主机另需系统兼容性验收。

**使用 RTX 50 / RTX PRO Blackwell、B200/B300 或 GB10**　默认 CUDA 12.8 构建加入 SM100/120；12.9 及更新版还加入 SM103/121。带 V100 与 Blackwell 的混卡主机优先选择同时支持其设备架构的 CUDA 12.8/12.9；CUDA 13 不含 SM70 原生目标。旧版预编译包可能依赖 PTX 兼容，不能视为原生支持。请先用 `ae devices`、[Blackwell 编译与验收指南](blackwell.md)核对目标，并预览具体预算。Blackwell 实卡端到端性能、精度和 RT 等专用路径仍待验收。

**使用 Tesla P100/P40/P4 或 GTX 10 系列 Pascal**　需要 CUDA 12.x 源码编译并显式加入 SM60/61；默认发行目标不包含 Pascal。仅支持严格矩阵配方，不能据此推断整模已验收。参见 [Pascal 编译与验收指南](pascal.md)。

在「部署」中选中单张 V100 后，可按卡容量试算 Qwen4。16 GiB 档流式读取专家，32 GiB 档优先让全部专家留在显存。预算较紧的 32 GiB 卡同样可以走流式路径。先用常规锁页额度，主存宽裕时再确认是否启用 GPU 直读。[两档的上限和复测命令](field.md#v100)。

<a id="practice"></a>

## 准备 Qwen4 权重

打开「模型库」可以添加多个本机目录。Studio 在后台扫描子目录，同一模型的不同量化分别展示，分片合成一行。缺片时按提示补齐再点「重新扫描」。移动目录后可用「重新定位」，移除目录只更新列表，保留文件。

- **自动部署**　选好模型后点「一键启动」。Studio 检查分片、比较可行方案并预览预算，启动后进入连续对话。已通过预览的方案可直接启动。若想先看配置，点「预览自动方案」。
- **指定资源**　限定显卡顺序、显存、内存、CPU 核数和上下文，点「按指定资源启动」。需要更换正在运行的配置时，核对差异再确认。服务切换会清空会话，保留原端口，临时密钥会重新生成。
- **专业配置**　手动调整精度、驻留策略、并发和投机参数。刷新当前标签页可以恢复尚未预览的设置。长期使用的方案请保存到配置库。

首发使用 **Unsloth Qwen4 35B A3B UD-Q6_K_XL** 的两片 GGUF（共 48.63 GiB），含 Q6_K 专家、Q8_0 嵌入表和草稿头。两片放在同一目录，无需另下 `engram` 文件。其他量化版本即使模型名相同，张量布局也可能不同。

- **首次下载**　建议在 SSD 上预留 50 GiB。在「部署」页点「一键下载 Qwen4」，选择下载源和目录。两片通过 SHA-256 校验后，点「配置部署」填入路径。也可以从 [Hugging Face 固定版本](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL) 下载 `00001-of-00002` 和 `00002-of-00002` 两片。也可以用 [ModelScope](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) 的 `0cf55b45d14d0748b18b60b317acef3f8acf6091` 版本。上游同名文件有过更新，请勿混用不同版本的分片。
- **已有权重**　在「模型库」添加目录，或从「本机文件」直接选择 GGUF。目录里有多套权重时，选其中一片带编号的 GGUF。也可以把文件或目录直接拖到 `Install.cmd` 上。要核对文件完整性，可用 PowerShell 的 `Get-FileHash` 对照[两片的 SHA-256](../tools/studio_weights.py)。

**模型文件检查。** 为限制解析阶段的序列化元数据读取与物化规模，每个分片的 GGUF 描述头（包括张量目录，但不含对齐填充或权重数据）上限为 256 MiB，超限会报告 `GGUF metadata exceeds 256 MiB header limit` 或 `GGUF header counts exceed 256 MiB header limit`。单次按需解码 GGUF 元数据数组的估算上限同为 256 MiB（包括字符串向量及文本；超限报告 `GGUF array exceeds 256 MiB materialization limit`）。Safetensors JSON 头、索引文本以及单个元数据字符串仍保留 100,000,000 字节的上限。每个 GGUF 或 Safetensors 头以及每个 Safetensors 索引的元数据与张量描述条目合计最多 1,000,000 项（`exceeds descriptor count limit`），GGUF 词表等数组内部元素不计入此条目数。以上是解析器的保护性限制，不限制模型权重大小，也不是进程内存总量或多分片累计内存的硬上限；如遇合法但比此更大的模型元数据，应单独评估适配，不能把检查失败当成权重损坏的证明。文件检查不代替下载源和哈希核对，运行时也请不要修改正在使用的模型文件。

<a id="quant-compat"></a>

### 只读量化兼容性诊断

已有一套 Qwen4 GGUF（目录、单个带编号的分片，或全部分片）时，可以先查看权重布局，不启动推理，也不探测 GPU：

```powershell
.\bin\ae.exe inspect model D:\Models\Qwen4 --compat --json
```

报告使用现有容器和分片检查，从完整本地文件读取元数据而不读取权重载荷；不会创建权重缓存或改变模型文件。若后续分片显式声明不同的模型架构，将拒绝其结构兼容性，但这不代替同一下载来源及哈希核验。文件字节数是选中分片文件的逻辑长度，不是磁盘实际占用。普通 `ae inspect model` 的输出不变。`--compat` 不接受设备、显存、行数或单张量检查参数。

- `legacy_compatible` 表示专家投影、PLE 与已有 Q6 或混合 IQ 执行布局的结构契约相符，不代表任意同名量化均已通过推理验证；仍需加载器的其余检查（例如 dense、MTP、tokenizer 和 PLE 索引）以及设备与执行计划验证。
- `unsupported` 表示尚未支持的几何、编码或组合；`invalid` 表示本项结构契约不成立。文件损坏、缺片等容器错误仍由原解析器报告。合法的未支持模型也可生成诊断；不要把命令退出成功视为可运行。
- `groups` 按角色列出原始张量字节数和编码统计；`role_scope` 为 `qwen4_41_layer_names` 时按 Qwen4 41 层命名分类，否则所有张量归入 `other`，避免把其他模型的第 40 层误认成 MTP。`routed_projections` 列出各层专家投影；异常报告保留最多 256 项诊断和 256 个投影详情，并提供完整计数和截断标记。预算表比较选定文件描述的原始权重与 8/10/12/16/20/24/32/48 GiB 的理论容量（不含 PLE；MTP 单列），并明确常驻非专家原始权重本身是否超过预算，不是实际显存承诺。不计对齐、临时工作区、KV、桌面保留、内部重排等，也不认为所有必需张量都已通过绑定校验。

实际部署请继续通过 `ae run` 或 `ae serve` 的 `--plan` 检查资源与功能边界。本阶段不扩大可执行量化组合，不修改 Studio 的固定下载版本或自动选择行为。Q2_K/Q3_K 已有[独立 CPU 参考解码与点积](quantization-reference.md)，仍不代表这些专家编码可运行。

诊断中的 `profile` 对应部署计划的 `weight_profile`，描述专家执行布局。`variant` 根据专家各层编码、词嵌入、输出头和 PLE 的组合识别量化方案。可执行布局中的其他组合标为 `custom`，未通过布局检查的诊断返回 `null`。文件身份仍以发布方校验值为准。

<a id="iq3"></a>

### 小显存选项 · UD-IQ3_XXS

「一键下载」中切换到 **UD-IQ3_XXS**。两片共 26.84 GiB，包含 40 层主干、原生 MTP 和 10.73 GiB 的 IQ4_NL 分层嵌入表。可从 [Hugging Face](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-IQ3_XXS) 或 [ModelScope](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) 获取。ModelScope 对应版本为 `4f337fc72572913dbcadce9390076d255c6586e0`。与 Q6 分目录存放。

选择一张显卡、一路会话，先比较「速度优先」与「均衡」。历史缓存默认使用 FP32。长文挤占专家空间时，可在「历史精度」选择自适应，再用自己的任务核对答案与速度。低锁页预算使用普通上传，额度足够时 GPU 可以直接读取主存中的压缩专家。直读时用自动 MTP、关闭原文查找。Studio 支持硬件标定、预算预览和推荐。Q6 的调优方案、观测站标准分数与 IQ3 分开。

命令行可将下列 `--plan` 去掉启动服务。按实际显卡编号和可用内存修改额度。

```powershell
.\bin\ae.exe serve D:\Models\Qwen4-IQ3 --gpu 0 --context 16384 --vram-mib 11264 --ram-mib 24576 --pinned-mib 128 --cores 8 --matmul boost --mtp auto --lookup 7 --codec-policy baseline --plan
```

## 第一次对话

从总览选择本机 GGUF 或下载 Qwen4。新手引导会检查文件，带你选择显卡、比较预算和启动服务。点左侧已完成的步骤可以返回修改，切换到完整部署会保留表单。顶部「?」可重新打开引导。模型就绪后，任选一条示例，编辑并发送，回答后可查看请求剖面。

点顶部 GPU 数字查看显卡。「驱动识别」来自 NVIDIA 驱动，「CUDA 可见」是引擎能使用的设备，「已选」是本次分配。探测仅在启动和手动刷新时执行。若启动环境设置了 `CUDA_VISIBLE_DEVICES`，桌面版可在停止服务后点「显示全部显卡」，或运行 `.\bin\AntiEntropy.exe --all-gpus`。网页版可在新的 PowerShell 窗口运行 `$env:CUDA_VISIBLE_DEVICES = $null`，再运行 `.\Install.cmd`。系统设置保持原样。

1. 在「部署」页选择显卡，设定每张卡的显存上限、主存、锁页内存和 CPU 核数。锁页内存计入主存预算。
2. 点「预览预算」，通过后点「启动服务」。预览只核算容量，修改设置后需重新预览。
3. 等模型装载完成，在「运行」页输入问题，按 Ctrl+Enter 发送。

首次使用可在引导中点「测量并推荐」。Studio 会在所选显卡上测量显存读取、计算、上传和直读主存的速度，再按资源上限比较方案。尚未下载权重也可在「部署 → 专业配置」或「调优」页单独测量硬件。需要至少两个 CPU 物理核，先卸载正在运行的模型。

首次部署 Qwen4 默认「Boost 优先」，也可以点「严格计算」。Studio 按本机测量结果和资源预算预览，已有配置保留原精度。Boost 让部分预填走混合精度，回答可能变化。命令行直接运行 `ae run` 或 `ae serve` 默认仍用严格档，追加 `--matmul boost` 可按硬件选路。

在完整部署页可直接比较方案。PowerShell 的 `-Recommend` 支持以下三档，均以单路、FP32 历史起步。

| 档位 | 适用场景 |
|---|---|
| 速度优先 `fast` | 优先 Boost。按显存和链路选择投影缓存、专家驻留方式与草稿深度。直读专家可能需要较大的锁页预算，先看预览。 |
| 均衡 `balanced` | 日常对话，兼顾首字等待和连续生成，保留严格计算。 |
| 节省资源 `economy` | 减少 CPU 用量，缩短上下文并关闭草稿和原文查找。 |

把下例的路径换成本机目录，启动后到「部署」页预览并确认。

```powershell
.\Install.cmd -Recommend fast -Weights "D:\models\Qwen4"
```

可追加 `-Gpu 0 -VramMiB 7168 -RamMiB 26624 -PinnedMiB 128 -Cores 8` 限定资源。本例给 0 号卡 7 GiB 显存、26 GiB 主存，其中最多锁页 128 MiB。

<a id="tune"></a>

## 首次实测调优（可选）

用一张或两张卡预览部署方案。已有服务请先「卸载模型」或「停止服务」。在「调优」页选择快速实测，或用下面的命令从本地权重直接开始。

```powershell
.\Install.cmd -QuickTune -Weights "D:\models\Qwen4"
```

命令默认采用速度优先，追加 `-Recommend balanced` 可从严格档开始。快速实测在指定的资源和精度内挑选一个候选，最多 180 秒、6 次运行。试验会占用所选显卡，可在工作台取消。

[Bunny](../tools/README-bunny.md) 会在本机加载模型，对比当前策略和候选的首问与追问总耗时。初选胜出后，再换两组题并交换测试顺序。两组复测均达标后，可手动点「应用」。取消或未达标时沿用原策略。

想恢复原方案，可在「调优」页撤回。应用或撤回后，停止仍保留的旧服务，重新预览并启动。

### 日常调优

- **随推理调整**是默认选项。支持自适应 MTP 的方案会根据草稿接受情况调整验证量。
- **卸载后实测**适合只在收工时测一次。手动卸载后启动实测，结束后模型保持卸载。
- **空闲时重载**会在原生服务确认连续空闲 90 秒后暂时中断推理，完成一次实测，再加载原配置。预约在本次工作台会话内有效，实测候选仍需手动应用。

单卡 Qwen4 可在停止服务后做[算子标定](../tools/README-bunny.md#operators)。快速标定直接比较本机内核。深度标定另行编译候选，需要完整源码和编译工具。下次启动前可以清除本机选型。

### 多卡分层对照

两到四张显卡可在推荐中看到额外的「标定分层」。它按所选顺序分配 40 层，预测省时至少 5% 才会提交给原生规划器。时间估算与实际跑分分开展示。也可以用 CLI 的 `--stage-cut 14 --stage-cut 27` 为三张卡分配 14、13、13 层。

三、四卡用 Qwen4 均衡推荐或标定分层预览后，进入「调优 → 同题实测」。需要至少 4K 上下文、128 个输出位置。各方案依次启动本机临时服务，预热后审查同两份代码，每题最多生成 128 token。主卡能独立容纳整模时也参与对照。结果按两题总耗时比较，加载耗时另列，逐题标出输出差异。可点「预览此方案」核对部署并保存配置。切点仅在本机生效，配置导出时自动移除。

<a id="observatory"></a>
## 观测站

先在「部署」选好显卡和预算，停止服务或卸载模型。打开「调优」（Alt+3），无需权重即可标定硬件。要比较推理速度，选择官方两片 Qwen4 UD-Q6_K_XL，在「标准性能测试」中预览标准配置，确认后开始测试。Studio 保留硬件预算，缺少标定时先测量，再校验两片权重的 SHA-256，启动独立临时服务。结束后自动卸载。

新公开报告仅使用当前 Studio 同套安装目录中的配套 ae 与 ae_calibrate，原生版本声明须与 Studio 的报告版本一致。标定和跑分前后核对两个程序的本机完整文件指纹；没有对应指纹的旧标定需要重测才能贡献。外部 --ae、源码目录中的开发构建或无法对应版本的程序仍可本地推理、标定、调优，但暂停新公开报告。已有历史报告仍可查看、导出，保留生成时标签，不追认旧报告真实性。报告中的版本是配套安装的自报标签，不是对官方发布二进制的签名认证；发布校验见[发布安全指南](release-security.md)。文件指纹不进入公开 JSON。

标准题使用单路、8K 上下文、严格计算、FP32 KV，关闭思考，贪心生成。预热后依次审查分页代码和核对入库数量。每题最多输出 128 个词元，只核对首行答案。预填按未缓存输入计算，解码扣除每题首词。两题总耗时包含请求开销，准备、权重校验、装载和预热单独处理。

**贡献实测**　点「贡献实测」或「贡献标定」逐项预览，下载 JSON 或复制 Issue 正文。勾选确认后打开 GitHub，手动粘贴并提交。GitHub 会公开账号和正文，少见的显卡组合也可能被辨认。[投稿与纠错](https://github.com/keqinjian/Anti-Entropy-Observatory/blob/main/CONTRIBUTING.md)

**使用社区经验**　在「调优」页展开「社区经验」，默认关闭。启用或手动刷新时，Studio 从[公开目录](https://keqinjian.github.io/Anti-Entropy-Observatory/)下载数据并在本机校验。它按显卡顺序、资源上限、标定结果和工作量筛选两题均通过的记录。三、四卡可能增加一组分层候选，先走本机预算预览，再由你选择是否同题实测和采用。关闭后删除社区缓存，保留本机报告。贡献与下载相互独立。

## 管理模型和配置

- **保存与切换**　预览通过后点「保存配置」。换模型时先「停止服务」，再选新权重或从「配置库」载入已存配置，重新预览并启动。删除配置会保留权重和调优记录。
- **临时释放显存**　「卸载模型」保留 API 地址，点「重新装载」沿用原配置。「停止服务」会关闭地址。完全退出时先停止服务，再关闭桌面窗口。浏览器模式请在终端按 Ctrl+C。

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

接入外部客户端时，在「运行 → API 接入」创建密钥，复制推理地址和模型 ID。[本地服务说明](server.md#启动)也提供自备密钥的启动方式。直接用测速配置启动服务时，把上例的 `-Benchmark` 换成 `-Serve`。
