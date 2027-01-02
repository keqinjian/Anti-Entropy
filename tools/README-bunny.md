# Project Bunny 19C · 本机校准

使用 Python 3.10+ 标准库和已有的 CUDA 版 `ae`。默认测冷会话，`--service` 测[两轮对话](#热服务校准与原生加载)，`--session` 测[五步长会话](#五步长会话)，`--workflow` 测[工具调用与并发](#混合工作流)。服务模式还可[比较双卡与单卡](#比较双卡与单卡)和[复用策略与首题记录](#复用策略与首题记录)。请在 GPU 空闲时校准。试验使用独立进程，不下载权重，不修改已有服务或默认配置。

**源码包和安装版都可以离线取题。** 下文的 `python tools/...` 命令从源码根目录执行。使用安装版时，脚本位于安装目录的 `share/doc/AntiEntropy/tools`，将 `$ae` 和 `$weights` 指向实际程序和模型，`--state` 放在自己可写的目录。默认题目随工具源码更新。复测历史五步会话或并发工作流时，在包含原提交的 Git 仓库中显式追加 `--source-rev <提交号>`。缺少该提交时会停止，不能把新题与旧报告直接配对。

## Boost 前段精度

Qwen4 单路选中 guarded 后，可以在[默认 Boost 和更短的保护范围](../docs/matrix.md#m5cb)之间实测选择。以下以 IQ3、16 GiB 预算和 SM80 及更新显卡为例。先停用占用该卡的服务，将 `--run` 指向新目录。脚本依次测试默认档和 `--allow` 明确授权的组合。每档分别加载模型跑五步工具会话（143）和独立的 16 道题（legacy、low、1536）。源码版使用 execution 会话，安装版使用 clients。

```powershell
$budget = @('--goal', 'balanced', '--vram-mib', '16384', '--cores', '8', '--pinned-mib', '12288', '--ram-mib', '24576', '--max-tokens', '2048', '--kv-format', 'adaptive')
$choice = python tools/bunny_precision.py --run .local/precision --ae $ae --weights $weights --gpu 0 --context 262144 --allow 8+fast '--' @budget | ConvertFrom-Json
$choice | Select-Object status,selected,options
```

需要更激进的组合时，在分隔符前追加 `--allow 0+fast`。确认建议后可将 `$opt = $choice.options` 以 `@opt` 追加到同配置的 `--matmul boost` 启动命令。已有报告可离线重评，例如 `python tools/bunny_precision.py --pair s16.json q16.json --pair s8.json q8.json --allow 8+fast`。每对文件依次来自 `session_bench.py` 和 `bunny_precision.py quality`，后者调用 `quality_gate` 并记录设备。

同组须使用相同显卡、程序、权重、资源参数及任务。五步会话须全部完成，留出题须覆盖实际改变的投影和专家计算路径。快速注意力由生效计划核对，单独改变注意力缺少路径计数时保留默认档。默认不允许丢失已通过的题，新答对的题不能抵消丢分。可用 `--max-lost 1` 明确放宽一题。新截断或重复仍会否决候选。

经常修改长对话时，可在每个 `--pair` 末尾追加对应的 `long_edit_bench.py` 三轮报告。同题、同执行计划下，任一轮出错都会否决该候选。历史报告缺少设备和权重指纹，只用于排除风险，见 `edit_veto_only`。例如 M5cb 在 5090 限额 16 GiB 时，8 + fast 通过五步会话，却漏读了历史编辑。

在合格组合中，按实测总耗时、按原输出长度估算的总耗时、Bunny 均衡得分三者的最小提速比排序，要求至少 1.03 倍。任务答案可以变化。检查 `trials` 中的逐题得失与否决原因。建议只用于本次实测负载，`suggest` 返回可追加到原 Boost 命令的 `options`，`keep` 保留原设置。程序不改动已批准的 Bunny 配置。

<a id="operators"></a>

## 算子选型

### 快速标定与本机专编

将 `$ae` 指向实际使用的程序，旁边要有同一次构建的 `ae_opbench`。脚本从 Qwen4 Q6_K_XL 或 IQ3_XXS 抽取词嵌入和少量矩阵，用公开的代码与中文阅读题生成输入。用 `--vram-mib` 和 `--ram-mib` 指定预算，两者各留 512 MiB 可测超连接（HC），768 MiB 增加 2K 投影，1 GiB 可测到 4K。Volta、Turing、strict 和 staged 跳过长窗 Q8。Q8x4 权重还会比较两三行验证时分开投影与联合投影的速度，结果保存在本机。观测站仍接收 HC 和长窗 Q8。IQ3 的输入矩阵使用 Q5_K 和 Q6_K，跳过 Q8 投影，保留 HC 标定。

```powershell
$out = '.local/kernel-tune'
$quick = python tools/bunny_kernels.py --engine $ae --weights $weights --gpu 0 --out $out | ConvertFrom-Json
$quick | Select-Object status,measured,overrides,elapsed_ms,receipt
```

脚本只写本机收据和选择表。替代核须逐位一致，平均节时超过 2%，至少 60% 的配对轮次更快，各样本中位耗时最多上升 3%。`unchanged` 表示保留内置实现。若 `$quick.table` 非空，可在当前终端设置 `$env:AE_BUNNY_OPS=$quick.table` 后启动服务，撤回时清除此变量再启动。

`$quick.verify_panel` 分别比较 2 行和 3 行验证时的普通 HC 与预排面板，一次性准备成本另计。SM70–88 只为实测胜出的行数启用面板。该层段的专家全部驻留后，面板使用投影缓存的剩余预算。Ada 及更新设备沿用原先的预排策略。预览和启动须使用同一张表，Studio 会自动刷新预算。收据含本机设备标识，向观测站投稿时请用 `tools/share_experiment.py operator` 导出脱敏条目。

源码版可加 `--mode deep`。需要 CMake、Ninja、CUDA Toolkit、C++ 编译器和[服务端依赖](../docs/server.md)。`AE_DEPS` 使用绝对路径。已有构建目录可通过 `--build $build` 提供工具链位置，专编在 `$out/deep` 单独进行。新程序通过数值与计时筛选后可在同一终端手动试跑，原程序和服务配置保持原样。

专编前会用 `nvcc --list-gpu-code` 核对目标架构。V100 优先使用当前编译器，必要时尝试本机 CUDA 12.9、12.8。设置 `CUDACXX` 可固定编译器。Studio 的候选复测沿用已预览的设备、预算和推理选项，服务型任务请按界面提示单独启动。

```powershell
$job = python tools/bunny_kernels.py --engine $ae --weights $weights --gpu 0 --out $out --mode deep --seconds 900 | ConvertFrom-Json
$test = $job.deep
if ($test.local_selected) {
    $prevOps, $prevPath = $env:AE_BUNNY_OPS, $env:Path
    try {
        $env:AE_BUNNY_OPS = $test.table
        $env:Path = ($test.runtime_dirs -join ';') + ';' + $prevPath
        $trialArgs = $test.command | Select-Object -Skip 1
        & $test.engine @trialArgs
    } finally {
        $env:AE_BUNNY_OPS, $env:Path = $prevOps, $prevPath
    }
} else { $job.reason; $test.reason }
```

### 开发者整模回放 · M5at

先做好设备分工和显存预算。若同一种推理会反复运行，再考虑标定算子。下列命令在源码根目录执行，`$build` 指向本机启用 CUDA、cuBLAS 和测试的 Release 构建目录，`$bin` 是其中存放可执行文件的目录，`$weights` 为 Qwen4 Q6_K_XL 目录。选一个未占用的输出名。命令使用公开的固定输入，不读用户请求。

```powershell
cmake --build $build --config Release --target ae ae_opbench
$out = '.local/m5at-local'
New-Item -ItemType Directory -Path $out -Force | Out-Null
python tools/bench_ops.py --bench "$bin/ae_opbench.exe" --weights $weights --gpu 0 --mode guarded --prompt docs/matrix.md --prefix 8192 --layers 6 15 --rows 2 3 1726 2008 2048 3821 4096 --rounds 5 --both --bunny "$out/local.ops" --out "$out/receipt.json"
```

在当前终端的试用进程中设置 `$env:AE_BUNNY_OPS=(Resolve-Path "$out/local.ops").Path`，按平常方式启动匹配的 `ae`。加 `$env:AE_BUNNY_TRACE='1'` 查看加载、回退和命中。日志按选核计数，图录制命中一次后可以重放多次。正式计时关掉跟踪。撤回时将两个环境变量设为 `$null` 再启动。用户现有策略和系统环境保持原样。

- **两三行 HC** 覆盖低秩投影及混合。**Q8x4 输入投影**按矩阵形状、预排或临时、图模式、工作区、2K 分界和 64 行余数分组。表只在相应算术已经允许时选核，不改变精度档或新增激活量化。默认 Boost 保留整块条件。显式 `AE_Q8_MATRIX=auto` 可在 1,024–4,096 行尾窗也使用三段表示，会改变原来的 FP32 计算，单列实验。
- `receipt.json` 提供版本、候选、耗时和逐位结果。只选所有样本逐位相同且平均节时达到 2% 的替代核。表绑定本机设备、驱动、CUDA、源码和编译配置。缺条目、版本不符或表不可用时走内置选择。表不随用户提案跨机器分发。
本机算子表的构建指纹由 CMake 生成：按仓库相对路径排序，覆盖原生算子及相关执行、
资源、模型、规划源码、算子测量工具和构建脚本，并绑定当前编译器、CUDA 架构、构建开关及
实际配置对应的编译选项。这里刻意采用保守的源码范围（范围内无关改动也可能让旧表失效），
不包含文档、界面、私有权重或本机测量文件。更换源码、工具链、构建配置或 NVCC 环境参数后
请重新配置和构建，再重新标定；不同构建目录本身不会让表失效。旧指纹表会被识别为过期，
按原有启发式回退。这是本地调优兼容性标识，不是发布产物签名或实际二进制一致性证明。

- **开发者选做**　用 `python tools/bunny_compile.py --describe` 导出专编范围。用 `--build $build --unroll 8 --out "$out/build.json"` 生成独立的 HC 候选。切换到该构建的 `bunny_local/Release/hc8`，用其中的 `ae_opbench` 测上面的两三行，另存表和报告。用 `--compare "$out/build.json" "$out/local-bench.json" --calls 22960 72480` 对照最快预编译核。次数来自本机热六题，自己的工作负载应换成本机统计。普通推理不需要编译器。实测回本周期见[矩阵验收](../docs/matrix.md#m5at)。

## 低显存下的设备分工

双轮服务选拔用 `--v2 --probe --goal prefill --max-runs 6`，让同目录的 `ae_calibrate` 同时测各卡链路和主存原码计算速度。第一组请求提供冷专家访问分布，第二、三组换序验收。报告中的 `placement` 用来解释候选排序，决策仍看端到端时间。详见[跨卡实测与复现](../docs/matrix.md#m5ar)。

- Qwen4 双卡的 `stream_owner=2` 表示由授权列表第二张卡负责非驻留权重。原生命令用 `--stream-owner 2`。卡序变了需要重新调优。自定切层和独立预填助手不能叠加此选项。
- Flash Next 的 `codec=phase,cpu_experts=4` 允许 CPU 直接计算已在主存的稀疏专家。适用于单路、无 RT 草稿的分阶段执行，实际分工随主存命中和传输进度变化。若上传已被 GPU 计算覆盖，开启后可能没有收益。

## 用独立 Studio 校准

进入已安装的逆熵目录，在 PowerShell 运行第一条命令。需要 Python 3.10+ 和启用 CUDA、HTTP 服务的 `ae`。也可以用第二条指定 Python，或在有 CUDA 运行库的终端从源码目录执行第三条。

```powershell
.\bin\ae-studio.ps1 -Open
.\bin\ae-studio.ps1 -Python .\.venv\Scripts\python.exe -Open
python tools/studio_server.py --ae out/cuda/ae.exe --open
```

1. 选择本机 GGUF 文件或分片目录。Python 不带 Tk 时可直接粘贴路径，或在启动时用 `--weights` 预填。显卡顺序遵循当前 `CUDA_VISIBLE_DEVICES`。设定各卡显存、物理核、主存、上下文和目标后预览预算。多路并发可设共享 KV 池总词元数，留 0 用引擎默认值。预览时只查询所选设备的空闲显存。
2. 启动后可发送测试消息、观察请求或取消生成。卸载先排空请求，释放权重后保留进程。停止会再退出进程。Studio 只管理自己启动的服务。
3. 卸载或停止后进入 Bunny。自动选择支持 Qwen4 单卡与双卡、单卡 Bonsai 和双卡 Flash RT。首轮基线采用原生均衡方案。选择目标、候选、秒数和次数，先预览再开始。两轮对话用随包附带的工具源码，无需 Git。自备材料时在启动命令后追加三次 `--bunny-case 文件`，每份格式见[热服务校准](#热服务校准与原生加载)。同一预算下，匹配的旧选拔记录可用于排序和估时。新一轮独立测量，随时可以取消。
4. 少于 6 次只做选拔。通过两份留出验证后，仍需手动应用。切换后停止旧进程，重新预览并启动。撤回到初始方案时恢复部署页选择的目标。更换程序、模型、设备或预算会另存一组记录，原记录保留在 `%LOCALAPPDATA%/AntiEntropy/Studio`，可用 `--state` 指定本人控制的目录。

**从旧版升级。** Studio 现在按显卡编号、顺序、PCI 地址、型号、计算能力和显存总量匹配工作区，还会核对引擎、各个 GGUF 分片和 Flash RT 草稿文件的身份与内容采样。旧目录原样保留，旧审批不会自动沿用。要继续使用 Bunny，请重新预览、校准并手动应用通过验证的方案。只改监听端口或空闲显存波动不影响匹配。若在同一插槽换了同规格显卡，且引擎未提供设备 UUID，请用新的 `--state` 目录校准。

**多套配置。** 预览通过后可在配置库命名保存，包含本机权重路径。启动时加 `--preset 单卡日常` 可填入同名配置。原卡改号会按 PCI 地址与型号重排，缺卡时需重新选择。导出的资源偏好可用 `--preset-file 偏好.json` 导入，包含模型类别、目标和各项预算，不带路径、设备身份、端口、密钥和校准记录。换机后先选择本地权重和显卡，再预览。删除命名配置会保留校准记录。

**访问。** 管理页只监听 `127.0.0.1`。省略 `-Open` 可手动打开终端给出的一次性链接，刷新沿用浏览器会话。请勿转发入口。命令行 `--port` 是管理页端口，部署页端口属于推理服务。二者默认由系统分配。Studio 默认生成独立的临时推理密钥和管理密钥。需接入外部客户端时，在终端预设 `AE_API_KEY` 并加 `--use-api-key`，客户端使用同一推理账号。密钥不传给页面。

<a id="v2"></a>

## 给本地 Agent 的组合校准接口

**先核对显卡。** 直接运行 `bunny.py` 时，`--gpu` 和 `--helper-gpu` 按 CUDA 的 `PCI_BUS_ID` 顺序指定主机卡号。脚本为子进程重设 `CUDA_VISIBLE_DEVICES`，覆盖外层终端的同名变量。例如终端已设 `CUDA_VISIBLE_DEVICES=3,1`，要用这两张卡，命令行仍传 `--gpu 3 --helper-gpu 1`。Studio 的卡号则按启动时可见的列表选择，界面第 0、1 卡会映射回该列表中的 3、1，并校验 PCI 地址。

在 `describe`、`plan`、`trial` 或离线 `report` 查看 `devices`。`requested_gpu` 是调用方指定的编号，`gpu` 是计划中 `stages[].gpu` 使用的逻辑编号。用 `name`、`sm` 和 `vram_bytes` 核对型号、计算能力和物理显存。完整设备绑定保存在本机状态目录。

先决定模型、算术档和硬上限。默认 strict。Qwen4 单卡、Flash 双 SM89 以及 SM89 主卡搭配 SM70 尾卡的 RT 均可由用户明确加 `--matmul boost`。Flash RT 另给 `--helper-gpu`、`--helper-vram-mib`、`--flash-draft` 和 `--flash-checkpoint-mib`。RT 路径启用 Graph 和追问缓存，关闭双流。SM89 + SM70 可比较分阶段驻留的固定一步和两步，Boost 的 IQ 预填只在支持的卡上运行。双 SM89 要保留提前验证，命令行加 `--flash-ahead`，Studio 选均衡、分阶段驻留和自动深度，使用单路和至少两核。此时整轮固定 `codec=phase,mtp=auto`，默认只调窗口。旧版命名方案和已有策略仍走原协议。

**联合规划。** v2 默认用 FP32 KV。单路私有 KV 可显式加 `--kv-format fit`、`fit-i8`、`prefix8` 或 `adaptive`，每轮只授权一种额外策略。用 `describe` 确认支持范围，部署时给 `ae serve --bunny-state` 同样的授权。空配方保留 FP32 对照，只有指定策略的候选（如 `v2:kv=fit-i8`）可降低 KV 精度。答案变化会阻止批准。

若 Flash 的 FP32 图无法常驻全部专家，且已显式授权额外策略，Bunny 以该策略启动性能对照，报告会带 `fp32_control_unavailable: true`。这时同答检查的参照是压缩布局，需另行做 FP32 能力对照。已有活动方案继续绑定原配置。Ada + V100 按此顺序可试 `v2:codec=phase,kv=adaptive,mtp=2`。详见[实机数据](../docs/kv.md)。

`selection.profiles` 中的 `allocation` 列出专家全驻留还差的字节、投影缓存和空历史可用槽位的变化。`kv_prefix_tokens` 和 `kv_fp16_prefix_tokens` 分别记录 INT8 层和 FP16 层按 FP32 保存的前缀长度。若专家已全驻留、Graph 保持开启，第二个试验会优先补测另一种显存用法，比较 FP32 下增加投影缓存与压缩 KV 恢复 MTP。`experiments[].estimates` 中的 `allocation.prior_saved_ms` 拆分预估收益，`kv_risk` 表示低精度覆盖程度，用于排序。预算会为两组留出任务的对照和候选预留时间。

有专家需要上传时，用 `describe` 检查本机开放的取值。双卡单路 Qwen4 可以对照 `v2:codec=mapped,cpu_experts=4,lookup=0,mtp=2,stream_owner=2` 和不设 CPU 协助的同一方案。这里的 2 指授权顺序中的第二张卡。CPU 只承担预填，主模型验证仍在 GPU 上。追求首字也可试 `mtp=0`。

单卡 Flash 无 RT 时可比较 `v2:codec=phase,cpu_experts=4,sgemm=on,window=2048` 和原生预览允许的 3,072 行、8 槽方案。窗口变大会挤占专家缓存，减少一次长输入的切片却可能拖慢追问。保留相同核心数，比较首轮、追问、生成和装载总时间。参见[实测与反例](../docs/matrix.md#m5as)。

以下示例使用 4090 的长读预算。先给 `$ae` 和 `$weights` 赋值，参考实机改设备号和额度。默认只查看能力和预览。若需外部搜索，把 `describe` 的结果交给[仓外 C++ 示例](../examples/bunny/README.md)，将生成的 `--proposal 文件` 同时加在 plan、trial 后。每份提案只允许 format、context、candidates，最多 8 KiB、12 个候选。取值类型及枚举以当前引擎的 `bunny_capabilities` 为准。每个候选从原生默认值开始，留空的字段不继承上一份个人方案。

```powershell
$state = '.local/bunny/read'
$owner = @('--v2','--state',$state,'--ae',$ae,'--weights',$weights,
           '--gpu',0,'--cores',4,'--vram-mib',45056,'--ram-mib',24576,'--pinned-mib',512,
           '--reserve-mib',512,'--context',24576,'--max-tokens',512,'--seconds',300)
$test = @('--goal','ttft','--max-runs',10)
python tools/bunny.py describe @owner
python tools/bunny.py plan @owner @test
```

用户确认试验窗口后执行第一行。第二行可离线复核。6 次以上保留 4 次测量做两组逆序留出。预算 10 次允许基线外再筛选 5 个组合，可能提前结束。计划重算、输出或缓存历史异常会阻止推荐。只有 `eligible` 可以进入手动应用。

```powershell
$r = python tools/bunny.py trial @owner @test | ConvertFrom-Json
python tools/bunny.py report --v2 --state $state --trial $r.trial
# 用户决定采用后再执行
python tools/bunny.py activate @owner --trial $r.trial --expect $r.revision
# 如需撤回，使用应用后返回的 revision
python tools/bunny.py rollback @owner --expect ($r.revision + 1)
```

### R28 高性能档，七次以内比较两个候选

先设置 `$ae`、`$weights`，Flash 另设 Q4_0 RT 目录 `$draft`。下例按 4090 44 GiB 和可选的 4080 SUPER 28.75 GiB 预算编写。按本机授权修改卡号、预算和空状态目录。显式选择 Boost 可能改变回答，整轮保持同档。Flash 的原生基线用 RT 单步、分阶段驻留、SGEMM 和常驻打包专家。缺任一条件或实际窗口低于 512 行会拒绝预览。

```powershell
$flash = $true  # Qwen4 单卡改成 $false
$state = if ($flash) { '.local/bunny/r28-flash' } else { '.local/bunny/r28-qwen' }
$owner = @('--v2','--state',$state,'--ae',$ae,'--weights',$weights,'--matmul','boost',
           '--gpu',0,'--vram-mib',45056,'--cores',4,'--context',65536,'--max-tokens',512,'--seconds',300)
if ($flash) {
    $owner += @('--helper-gpu',1,'--helper-vram-mib',29440,'--ram-mib',6144,
                '--flash-draft',$draft,'--flash-checkpoint-mib',3840)
    $choices = @(@{mtp='auto'}, @{mtp='auto';window=4096})
} else {
    $owner += @('--ram-mib',24576,'--pinned-mib',512)
    $choices = @(@{mtp='2';lookup=7}, @{mtp='auto';lookup=0})
}
$d = python tools/bunny.py describe @owner | ConvertFrom-Json
if (!$d.context) { throw $d.error }
New-Item -ItemType Directory -Path $state -Force | Out-Null
$proposal = Join-Path $state 'candidates.json'
@{format=$d.proposal.format;context=$d.context;candidates=$choices} |
    ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $proposal -Encoding utf8
$test = @('--goal','complete','--max-runs',7,'--proposal',$proposal)
python tools/bunny.py plan @owner @test
```

检查 `screening_order` 和 `rejected`。Flash 若已用 4,096 行，改试预览支持的 2,048 行。确认窗口后按上面的 `trial @owner @test`、`activate` 与 `rollback` 流程操作。部署时保持原预算和 `--matmul boost`，使用 `--bunny-state`，不要另传 `--codec-policy`、`--mtp` 或 `--window`。撤回恢复原配方，切换构建需另行复核。

### 已有合格方案，换一种用法还值得吗？

重算主动搜索或固定提案的报告，无需启动模型。以下示例按还要做 100 组、每加载一次做 10 组计算。原报告、启用状态和准入结论保持不变。

```powershell
$report = python tools/bunny.py report --v2 --state $state --trial $r.trial --horizon 100 --load-span 10 | ConvertFrom-Json
$report.cost.holdouts.adoption
```

只对两份同答留出均达标且有启动计时的候选提供 `adoption`。每份材料有换序复测时先取该题平均。看 `direct_ms` 判断直接采用能省多少时间，`net_ms` 再扣本次实付校准时长。正数为节省。加载次数向上取整。只改一个参数时沿用报告中的另一个，没有预计组数时给出每次完整加载至少用几组才能在两题上都抵消启动差额（`min_span`）。

有预计组数时，`advice` 给出成本建议。负收益或持平时保留基线（`keep_baseline`）。平均有收益但某题不省时时看 `cases`（`varies_by_task`）。两题均省时时，区分直接用旧成果划算（`use_existing`）与计入本次校准仍可回本（`pays_back`）。例如 [R27 的 Flash 3,072 窗](../docs/matrix.md#m5at-bunny)，按 10 组、每组重载，直接采用预计省 136 秒，计入实付校准则多花 39 秒。更换构建后仍需升级复核。

### 主动选样

Studio 对组合校准默认给 300 秒、12 次运行，按实测重排候选。安装目录有 `ae_calibrate` 时先标定所选设备。命令行用 `--probe` 开启，单独构建时增加同名 CMake 目标。预览不占用推理进程。完整试验会计入物理标定、启动和复测的时间。

工作台默认在正常卸载或停止时保存当前部署的分类计数及耗时。`workload.predictions` 是用这些摘要预测的收益，影响试验优先级。停止服务后可在「当前策略 → 本地学习」关闭并清除摘要。历史试验仍保留当时的预测与结论。

| 控制项 | 使用方式 |
|---|---|
| `--search active` | v2 默认。首题测基线，排除重复的窗口试验，再按预计收益、探索空间和占机时间选候选。 |
| `--horizon 400 --load-span 20` | 还会做 400 组类似任务，每加载一次做 20 组。一组含首问与追问。主动组合搜索至少给 6 次运行，才会在标定前、首题后评估是否回本。未填 `--load-span` 时用至少两个加载周期的本机记录，记录不足按常驻一次估计。未填 `--horizon` 时不按回本时间提前停止。 |
| `--search fixed --reload-each` | 固定顺序，每次独立启动，适合作对照。单用 `--reload-each` 仍会主动排序。指定 `--proposal` 保留外部 Agent 顺序。 |
| `--recheck` | v2 双轮对话可选，Studio 自动组合默认开启。建议 `--max-runs 12`。临界任务换序复测一次，结果看 `decision.paired_check` 和 `decision.validation[].samples`。[触发条件与实测](../docs/tuning.md#m5ao)。 |
| `--prior 文件` | 从另一套部署导入排序提示。仅自动搜索使用。不会导入批准、原始问题、硬件路径或操作命令。 |
| `mtp=cost` | 候选动作。运行时参考本次生成的实际草稿深度、接受数与每批耗时。以 `describe` 返回的可用动作决定能否试用。 |

**按加载频率重排。** Studio 自动查找匹配记录，命令行可在 `plan` 或 `trial` 加 `--history 试验ID --horizon 100 --load-span 2`。主动选样用同答首题的热耗时与启动差额重算使用收益，预计不省时的候选后测。预览看 `selection.profiles` 下的 `prior_timing`。例如[4070S 的首题](../docs/tuning.md#m5ap)映射读取每组省 1.243 秒，每次启动多用 2.626 秒。未来 100 组，每次加载用 2 组预计多花 7 秒，用 10 组预计省 98 秒。这里未扣校准费用。追加试跑时，`experiments` 中的 `net_ms` 改与本轮领先者比较，扣除差额加载和追加试跑成本。两份留出仍需独立实测。

**复测窗口。** Studio 在最近八份记录中按窗口取最新一次实测，跳过记录不续期。命令行用 `--history 试验ID` 指定一份。环境、基线、选拔题和原生计划都得匹配。对只改窗口的候选，两轮均同答、实际分块和计算计数一致，且目标得分、热耗时、加载时间都没改善、各自差距不超过 3%，才算近乎持平。本轮基线重现相同工作量且总耗时变化不超过 3% 时，主动搜索会跳过这项，见 `selection.profiles` 中的 `skip=repeated_window` 和 `previous_trial`。缺计数、单项明显退化或超出上述范围均可重测。用 `--search fixed` 或外部提案可直接复测。旧记录不能替代留出验收。

**Flash 双卡。** 在 `experiments[].estimates` 查 `flash_tiles`。例如 R28 的 5,874 行首问分成 2,048、2,048、1,536、242 行，追问新增 1,065 行。8,192 与 4,096 的窗口上限执行了相同分块，冷切点同在第 29 层，但解码切点从 36 移到 37，PLE 缓存由 24 降至 12 MiB。首次仍要测。若冷读保持原分层、追问按设备串行执行，`follow_saved_ms` 按追问各段实测的每层均时估算移动切点的收益。

异构双卡 RT 支持固定一步和两步时，自动搜索对比原生窗口和相邻窗口，缩窗后分别尝试自动切分、保留原切分和移动一层。FP32 图放不下时，自动候选沿用已授权的 KV 策略，外部提案仍逐项按原值检查。首题的两段计时和实际分块用于估算每块固定开销。两卡流水每一轮等较慢的一段，串行追问则计两段之和。`cold_saved_ms` 和 `follow_saved_ms` 只估计流水和切分的变化，投影缓存与验证深度的影响分别看 `allocation.prior_saved_ms` 下的 `projection` 和 `draft`。

导出时指定原试验目录或按摘要命名的完整报告。目标机器重新指定自己的 `$owner` 和 `$test`，不要复制原试验目录。

```powershell
python tools/bunny_transfer.py export $state --out prior.json
python tools/bunny.py trial @owner @test --probe --prior prior.json
python tools/bunny_transfer_eval.py --source $sourceState --target $fixedState
```

默认导出 `bunny-prior-v4`。除草稿深度和分阶段收益方向，还比较基线草稿策略、各卡最小显存余量、投影缓存变化和候选的驻留路径。跨机只带分档和胜平负。目标机仍需本地选拔和复测。兼容 v1–v3，给旧工具可用 `--format bunny-prior-v3`。

离线评估以固定选拔结果为目标，按 PCI 位置和任务排除重复样本。`--probes` 可用同配置的物理标定记录补齐缺测，`--goal decode` 可按解码重新评分。确实来自两台主机时加 `--separate-hosts`，源主机标定单独传 `--source-probes`。

Studio 的[本机标定与分层对照](../docs/preview.md#tune)使用同一套探针。主动搜索会在报告中写入 `calibration_source`，分别以 `cache`、`probe` 和 `fallback` 标识复用记录、现场测量和跳过探测。快速试验优先保留推理时间，探测最多占剩余时间的 10%，上限 10 秒。更换引擎或设备后请重新测量。

`economy.stages` 记录各阶段估算。`deferred` 表示暂缓，保留基线。`economy.realized` 用实付校准时长和留出测量推算未来净收益，是否允许应用仍看 `decision.status`。投机成本诊断可用 `python tools/bunny_draft.py 报告.json`，只分析配置可比的自动档和成本档。[实测及复算](../docs/tuning.md#m5ap)。

外部工具可读 `experiments` 查看每次选样前的预测、剩余预算和最终决定，读 `cost.launches` 查看实际加载次数。固定顺序测过多个候选后，`replay` 在同一批已测候选内模拟主动选样，`score_gap` 越大说明漏掉的机会越大。复盘不生成新批准。详见[测量与边界](../docs/tuning.md#m5an)。

部署用相同资源和精度的 `ae serve` 加 `--bunny-state 目录`。升级时使用 `python tools/bunny_upgrade.py --v2 --old-trial 旧报告.json --old-ae 旧程序 --new-ae 新程序 --out 新目录`，附上同一组权重、设备、限额和秒数。用 `--plan` 可仅生成新环境的提案。省略它将用三组新任务对比旧个人、新默认和新个人，新默认已吸收个人方案时省去第三路。新试验在空状态目录进行，旧批准不可移植。自编核心用 `--compare-builds` 替换 `--old-trial 旧报告.json`，只对照两份独立程序，结果不能直接发布。

## 在相同预算下比较驻留和表示

先预览基线，再选择策略重新预览。Studio 用同一预算核算两份原生计划。对照常驻层、动态槽、投影缓存和由原分片提供的后备字节。后备大小表示容量，实际读取量还取决于请求与系统缓存。Qwen4 需要从原文件调入专家时可先试 `residency`。提前加载权重可能缩短首问，也可能增加启动耗时。

| 模型 | 可试策略与条件 |
| --- | --- |
| Qwen4 35B A3B | 单卡 SM89、单路、严格计算且需要动态槽。存在文件后备时可试 `residency` 或 `joint`。有 SGEMM 时可试 `representation`。表示与联合方案最多拨 128 MiB 给投影缓存，计入原显存预算。 |
| Flash Next Q8G | GPU 专家槽放不下全部专家时可试 `residency`。SGEMM 窗口至少 128 行时可试 `representation`，两者兼备可试 `joint`。面板只用专家分配后的余量。 |
| Bonsai 27B / 2B | 27B 的 PTQ1_0 可试 `representation`。2B 保留 `baseline`。 |

手选策略单独保存，切回 `baseline` 后恢复原预算对应的 Bunny 记录和已批准方案。调整策略后，先停止旧服务再启动新计划。更换版本时保留旧安装和状态目录，在新目录预检。旧配置缺少策略字段时按 `baseline` 处理。旧引擎不支持所选策略、预算不足或布局没有实际变化时，换回基线。

**Bonsai 27B 草稿。** 单路预览后可设置多词元预测（MTP）和文本查找。默认由引擎按目标、NextN 草稿头和预算选择。要关闭草稿，两项都填 0。对重复代码较多的任务，可用 MTP 自动调节配合查找长度 31，再核对实际采纳量、修复次数和端到端耗时。缺少 NextN 时仍可单独用文本查找。并发部署请把两项都交给引擎。

Qwen4 的 Bunny 还可显式比较 `codec-residency`、`codec-representation`、`codec-joint`。部署页先选基线，进入 Bunny 后指定其中一项。自动筛选不会加入这三项。仍需完成两份留出验证、手动激活和重启。命令行沿用下文的服务参数，先执行一次只读预检。

```powershell
python tools/bunny.py plan --service --state .local/bunny/stream --ae $ae --weights $weights `
  --gpu 0 --cores 4 --vram-mib 24576 --ram-mib 16384 --reserve-mib 512 --pinned-mib 512 `
  --context 12288 --max-tokens 512 --parallel 1 --candidate codec-residency --goal complete --seconds 30
```

### 用原生计划筛选单卡与双卡换入策略

低显存运行 Qwen4 时，用两道不同的真实题。第一道校准冷、热两次，第二道只评分，不参与选择。示例给 8 GiB 显存、8 GiB 主存、64 MiB 锁页和 4 个核，按每次启动服务四笔独立审查、每笔约 720 个输出估计。

```powershell
python tools/phase_trial.py --ae $ae --weights $weights --out out/trial.json `
  --prompt calibration.txt --holdout review.txt --holdout-tokens 1200 `
  --context 65536 --task review --expected-output 720 --horizon 4 --policies auto -- `
  --vram-mib 8192 --ram-mib 8192 --pinned-mib 64 --cores 4 --sgemm --window 1024 `
  --mtp 0 --lookup 0 --projection-cache-mib 128 --max-tokens 1200 --goal decode
```

`screen` 给出原生预检排除的布局和原因。看 `advice.selected`、校准成本、回本次数，再看 `score` 的换题结果。用 `--launches` 限定可接受的回本启动次数。结果只供选择，不会改服务配置。选定后在相同预算下显式传入 `--codec-policy elastic` 或相应策略。映射后备需要更多锁页，预算不足时直接跳过。

**按会话选档。** 在下面的命令中用 `--requests 9500:700 32000:700` 替换 `--expected-output 720 --horizon 4`。每对表示一笔请求的新读与预期输出，按给定顺序分别估计首笔与后续开销。可再加一次 `--holdout second.txt`，按相同顺序对照两份未参与校准的材料。把 `adaptive` 加进策略列表时，原生计划必须实际给出可借面板与锁页专家。不同权重、机器或新版程序请重新校准。跨长度的估计仍来自同一校准点，选型时应看留出误差。

**比较目标。** 显式写 `--policies baseline mapped mapped@prefill` 可在同一组卡和上限下比较均衡与长读。例子里的 `--` 要保留，后面的 `--gpu 1` 指第二张卡。把窗口、投机深度和查找长度写明，避免自动调节同时改变这些变量。

```powershell
python tools/phase_trial.py --ae $ae --weights $weights --out out/pair.json `
  --prompt calibration.txt --holdout review.txt --holdout-tokens 1800 `
  --context 65536 --task review --expected-output 720 --horizon 4 `
  --policies baseline mapped mapped@prefill -- `
  --vram-mib 12288 --gpu 1 --vram-mib 12288 --ram-mib 32768 --pinned-mib 17920 `
  --cores 4 --sgemm --window 1024 --mtp 2 --lookup 0 --projection-cache-mib 128 `
  --max-tokens 1800 --goal balanced
```

服务启动使用 `advice.selected_layout` 里的原生 `codec_policy` 和 `goal` 两个字段。`@` 只在本试验工具里解析。核对 `score.regret_ms`，零表示选中的配置在留出题上也最快。

## 选模型、显卡和预算

在逆熵根目录用 PowerShell 运行。GPU 编号按 PCI 总线排序，子进程只看到授权的显卡。示例给引擎 8 GiB 显存、32 GiB RAM 和 4 核 CPU，另要求 GPU 至少留出 512 MiB 空闲。

```powershell
$state = '.local/bunny/qwen4'
$common = @('--ae','out/cuda/ae.exe','--weights','D:/models/qwen4',
            '--gpu','0','--vram-mib','8192','--reserve-mib','512',
            '--ram-mib','32768','--pinned-mib','64','--cores','4',
            '--context','2048','--max-tokens','128','--state',$state)
python tools/bunny.py describe --state $state
python tools/bunny.py plan @common --seconds 30
$trial = python tools/bunny.py trial @common --seconds 600 --max-runs 8 --goal balanced | ConvertFrom-Json
$trial.decision
```

`describe` 离线显示已登记的候选和当前代次。`plan` 调用原生规划器，不生成文本。先看 `screening_order`、`plans` 和 `rejected`，再决定是否运行 `trial`。

| 权重 | 默认从 256 行窗口出发，8 次预算能比较的三个挑战者 |
|---|---|
| Qwen4 35B A3B，分片目录，启用 cuBLAS | 512 行 FP32 SGEMM，分别关闭草稿、用原生 MTP 1 步、用原生 MTP 2 步 |
| 同模型，构建不含 cuBLAS | 512 行原生投影，分别关闭草稿、MTP 1 步、MTP 2 步 |
| Ternary Bonsai 2B，**一个** PTQ1_0 或 Q2_0 文件 | 512、128、64 行。使用原生三值投影，无 MTP 和 PLE |

- Bonsai 请将 `--weights` 指向一份完整 GGUF。两种打包格式分别建目录校准。暂不支持 Bonsai 27B。
- Qwen4 使用 `--ple-source auto`。引擎先安排专家，再决定是否为整张 PLE 表预留 RAM。计划中 `ple_mapping_bytes` 为零时按行读文件。映射额度并非物理常驻量。对照 `expert_cache_slots`、`ssd_backing_bytes` 和每次实测的 `expert_h2d_bytes` 判断是否因草稿或窗口增大而挤出专家。
- 可多次传入 `--candidate` 限定挑战者，例如 `--candidate sgemm-mtp1 --candidate sgemm-mtp2`。旧名 `mtp` 仍为 256 行、原生投影、MTP 2 步。使用 `--goal decode` 自动选择时优先试 1 步、2 步。预算不足以覆盖全部候选时按顺序截取。
- 同一目录一次只允许一个写入者。更换程序、驱动、权重、资源边界或校准脚本后，使用独立 `--state`。文件锁用于协调本地操作，个人目录不作为外部策略包导入。

## 试验与判定

默认任务覆盖代码、中文调度分析和结构化转换。建议传入三次 `--case UTF8文件`，依次作为选拔、留出甲、留出乙。校准器只记录任务摘要、计时、资源计划、接受数和传输统计。输入文件保留在本地。

1. 先测当前方案，再测候选。只有选拔分数提高，才让排名第一的合格候选进入两题留出验证。两题交换先后顺序，验证失败后不会拿同一对留出题另挑赢家。
2. `--max-runs` 为 2–5 时只选拔，不可激活。6–16 时预留四次给验证。时间预算包含规划、模型加载、测量和清理。进度写 stderr，结论写 stdout，证据存入指定目录。中断遗留的 `pending-*` 不可激活。
3. 每次都是冷会话贪心生成。目标可选 `decode`、`ttft`、`prefill` 或三项提速比的几何平均 `balanced`。计分使用引擎的首采样后解码速度、首采样延迟和整个新输入的预填速度。加载和进程墙钟另列。整段预填与首采样高度相关，请按实际业务选目标。这里不测历史增量预填、服务排队或多路吞吐。
4. 每对比较要求输入 ID、可见输出、生成数和停止原因一致。各项提速比均须达到 0.95，两个不同的留出任务都须达到 1.03 的目标提速比。运行计划漂移、超预算或证据不足时保留原方案。本机校准不替代[正式验收](../docs/evaluation.md)。

## 冷会话的人工激活和撤回

只有 `eligible` 试验可以激活。确认 `$trial.decision` 后按需逐条执行。操作只影响该目录后续的 `bunny.py run`。

```powershell
$active = python tools/bunny.py activate @common --seconds 30 --trial $trial.trial --expect $trial.baseline.revision | ConvertFrom-Json
python tools/bunny.py run @common --seconds 120 --prompt-file request.txt
python tools/bunny.py rollback @common --seconds 30 --expect $active.revision
```

激活前重算评审，检查设备、程序、策略、权重、预算和代次，重新取得原生计划并对照试验记录。模型使用头、中、尾采样摘要和修改时间标识，未对全部权重校验。

## 热服务校准与原生加载

Qwen4 使用启用 `AE_SERVER` 的 CUDA 构建可用 `--service`。请单独选择状态目录。以下预算适合 48 GiB 卡，启动前用 `ae devices` 核对 PCI 地址和卡号。

```powershell
$ae = 'out/cuda/ae.exe'
$weights = 'D:/models/qwen4'
$httpState = '.local/bunny/qwen4-http'
$limit = @('--gpu','0','--vram-mib','44032','--ram-mib','24576',
           '--reserve-mib','512','--pinned-mib','512','--cores','4',
           '--context','24576','--max-tokens','512','--parallel','1')
$http = @('--service','--state',$httpState,'--ae',$ae,'--weights',$weights) + $limit
python tools/bunny.py plan @http --seconds 30 --candidate wide-cache
$test = python tools/bunny.py trial @http --seconds 240 --max-runs 6 --candidate wide-cache --goal ttft | ConvertFrom-Json
$test.decision
```

- 每个候选在临时端口启动独立服务，先用无关短问题热身，再发新问题、拼接真实回答、追加资料。默认使用仓库源码，亦可追加三个 `--case`，各指向一个包含两段用户消息的 UTF-8 JSON 数组，如 `["首轮问题和材料","新增材料及追问"]`。两轮都使用贪心采样并关闭思考。即使配置多路，测量也只覆盖串行对话。
- `ttft` 取首问客户端收到首个可见字符的时间，`prefill` 取追问命中前缀后的增量速度，`decode` 按两轮解码总量除以总解码时长，`complete` 优先降低两轮请求总耗时。沿用前面的两题留出门槛，并检查首问预填、追问首字、两轮耗时。每对核对消息、可见输出摘要、输入输出长度和结束原因。
- **即使两边同时截断且输出完全一致，也不能激活。** 截断时保留测速并标记 `incomplete`。未输出、HTTP 错误或账本不符时查看 `aborted` 和 `attempt`。必要时提高输出上限并在新目录重测。
- `default` 对应原生 `--goal balanced`。另可试 `wide`（4096 行）、`wide-cache`（4096 行并自动分配投影缓存）、`compact`（512 行）和 `no-draft`（关闭草稿和查找）。仅允许 strict 数值档。预算不足时先查看 `rejected`。

人工确认 `eligible` 后执行下列操作。激活后用 `--plan` 查看 `bunny_profile` 和 `bunny_revision`，正式启动需设置 `AE_API_KEY` 并去掉 `--plan`。普通 `ae serve` 不读取校准目录。

```powershell
$chosen = python tools/bunny.py activate @http --seconds 30 --trial $test.trial --expect $test.baseline.revision | ConvertFrom-Json
& $ae serve $weights @limit --bunny-state $httpState --plan
```

原生服务仅在启动或显式重新加载模型时读取本机 `active.json`，逐次请求不读盘查策略。加载时核对程序与权重分片大小和修改时间、驱动、设备、预算及重新规划的结果。环境变化时用新目录重测，或省略 `--bunny-state`。只能使用本人控制的目录。

撤回前先停服或用已配置 `AE_CONTROL_KEY` 的 `ae control unload` 排空并卸载。在同一预算下执行 `python tools/bunny.py rollback @http --seconds 30 --expect $chosen.revision`，成功后再启动或用 `ae control load` 加载。跨版本可用[三方对照](#升级前做三方对照)复核。

## 五步长会话

`--session` 复用 [session_bench.py](session_bench.py) 的五步流程，把工具调用、审查报告、修复表达式和两个不同长度的审计追问放进同一条会话。每组从空前缀开始，不预热。下面沿用上节的程序和权重，先预览再试验。

```powershell
$long = @('--session','--state','.local/bunny/qwen4-session','--ae',$ae,'--weights',$weights,
          '--gpu','0','--vram-mib','44032','--ram-mib','24576','--reserve-mib','512',
          '--pinned-mib','512','--cores','4')
python tools/bunny.py plan @long --candidate wide-cache --seconds 30
python tools/bunny.py trial @long --candidate wide-cache --seconds 120
```

- 默认从随包的服务、Studio 和 Bunny 工具中分别取一份源码节选，每份最多 96,000 字符。`--extra` 上限为 240,000 字符。报告中的 `session.corpora` 标明材料组，`session.scenarios` 记录实际任务摘要。显式指定 `--source-rev` 时沿用历史版服务、客户端与执行器三组文件。
- 默认单路、49152 上下文、1792 输出预算，只选拔两次。需要留出验证时预先指定 `--max-runs 6 --seconds 300`，依次使用种子 19、23、37。加 `--extra` 切到 131072 上下文和种子 47、53、61，建议另开目录并给六次对照预留 480 秒。也可用三次 `--case` 自备不同的 UTF-8 纯文本背景，替代内置素材和版本参数。
- 默认目标 `complete` 比较五步墙钟，含工具和追问等待，加载另列。`ttft_ms` 是首个可见工具事件，`text_ms` 是从发起首问到看到审查正文的时间。`prefill_tps` 用后四次实际新增 token 总数除以这四次预填总时长。`decode_tps` 按五次首采样后的解码总量和总时长统计。
- 查看 `runs[].session.steps` 中每一步的命中、新增、首字和耗时。初始必须零命中，后续允许上次最后一个 token 尚未写入 KV。若需重算更多历史，保留分步数据并拒绝晋级。五项任务都需通过，另检查首段正文、冷读预填和后四次累计首字等待。激活和回退使用 `@long`，保留原预算和模式，无需传入素材。

## 比较双卡与单卡

三个服务模式都可同时提供 `--helper-gpu` 和 `--helper-vram-mib`。此时 `default` 等原候选使用双卡，`primary` 只用主卡执行均衡策略，`primary-cache` 只用主卡并启用 4096 行窗口和自动投影缓存。[`prefill-helper`](../docs/tuning.md#bunny-placement) 让两卡接力初读长文，后续留在主卡。它启用自动投影缓存，单路用 4096 行窗口，多路用 2048 行，触发门槛分别为 16384、8192 个冷输入 token。所有候选都锁定 strict 数值档。

要单独比较双卡调度，使用 `--candidate prefill-aligned`。它沿用基线的窗口和投影缓存开关，核对 SGEMM、草稿、查找和批处理设置。默认 1024 行窗口时，冷输入达到 4096 个 token 就可交接。更换调度后仍逐题核对生成结果。参见 [4090 与 4070 SUPER 同窗口复测](../docs/tuning.md#aligned-example)。

```powershell
$pair = @('--session','--state','.local/bunny/qwen4-pair','--ae',$ae,'--weights',$weights,
          '--gpu','0','--vram-mib','44032','--helper-gpu','1','--helper-vram-mib','28672',
          '--ram-mib','24576','--reserve-mib','512','--pinned-mib','512','--cores','4')
python tools/bunny.py plan @pair --candidate primary --seconds 30
python tools/bunny.py trial @pair --candidate primary --seconds 300 --max-runs 6
```

把示例卡号换成对应 PCI 设备。试验按主卡、辅助卡顺序映射为逻辑 0、1，原生规划器可反向分层。查看 `plans` 中的 `bunny.pci`、`bunny.helper.pci` 和 `stages`。显存按各自卡号核算。即使仅主卡胜出，激活和撤回仍用完整的 `@pair`。更改授权设备或上限后需要新目录。

通过验收并手动激活后，原生服务用两组 `--gpu` 与 `--vram-mib`，并显式给出校准时的默认会话预算。先用 `ae devices` 核对这个终端里两张卡的实际编号。

```powershell
& $ae serve $weights --gpu 0 --vram-mib 44032 --gpu 1 --vram-mib 28672 `
    --ram-mib 24576 --pinned-mib 512 --reserve-mib 512 --cores 4 `
    --context 49152 --max-tokens 1792 --parallel 1 --bunny-state .local/bunny/qwen4-pair --plan
```

## 复用策略与首题记录

以下命令沿用 `@pair`。先比较当前基线和辅助预填，再用首题实测的两段耗时推算新分层。可将策略文件带到另一台机器，显卡、资源、试验额度仍由命令行指定。

```powershell
New-Item -ItemType Directory -Force .local/bunny | Out-Null
$pref = '.local/bunny/long.json'
'{"format":"bunny-policy-v1","goal":"complete","profiles":["primary","prefill-helper","wide-cache"],"tasks_per_load":32,"resident_experts":true}' |
    Set-Content -Encoding utf8 $pref
$fixed = @('--policy',$pref)
$probe = python tools/bunny.py trial @pair @fixed --candidate prefill-helper --max-runs 2 --seconds 120 | ConvertFrom-Json
$probe.decision
```

基线和辅助方案都完成首题、输出匹配且辅助卡确实接手时，再运行下面的命令。先看 `proposal`、`screening_order` 和 `selection.estimated_seconds`。将 `--max-runs` 改成 2 可只做新一轮选拔。没有旧记录时，去掉 `--history` 和 ID，分别给 3 次或 7 次预算。

要让推导分层也沿用基线窗口，将上例策略和命令中的 `prefill-helper` 同时换成 `prefill-aligned`。若两类方案都列在策略中，给首轮和复测都传 `--candidate prefill-aligned` 指定测量来源。

```powershell
$retry = @('--history',$probe.trial,'--learn-split','--max-runs','6','--seconds','300')
python tools/bunny.py plan @pair @fixed @retry
$trial = python tools/bunny.py trial @pair @fixed @retry | ConvertFrom-Json
$trial.decision
```

- `--policy` 与 `--history` 仅供三个服务模式的 `plan` 和 `trial` 使用。UTF-8 JSON 最多 4096 字节，只需声明 `format`。其余字段可省略。目标须与 `--goal` 一致。`profiles` 限定挑战者，基线始终另测。可用 `--candidate` 再缩小范围并指定顺序。`resident_experts` 为真时只接受专家全驻留的挑战者。
- `tasks_per_load` 为 1 至 1000000 的整数，表示一次加载预计服务多少个同类任务。选拔与留出都取原目标和摊入加载时间后的提速比中较低值。查看 `load.break_even_tasks` 了解热任务节省的时间需要几次才能抵消额外加载成本。省略这一项时加载耗时只作参考。
- `--history` 接受同一 `--state` 下的完整试验 ID。旧案只提供首题的候选排序、预算估计和分层测量。换设备、驱动、程序、权重、预算或校准脚本后，换新目录并去掉 `--history` 重测。活动版本、首题或原生计划变化也会使相应记录失效。激活仍要求本轮独立通过两题留出。

## 混合工作流

`--workflow` 复用 [workflow_bench.py](workflow_bench.py) 的六项任务。主线调用 CI 工具、审查代码、提交可验证的修复表达式。收到审查首字后，三个客户按固定间隔穿插查询工单、配置和显存预算。默认 4 槽、16384 上下文、1792 输出预算。模型加载单列，工具等待和追问间隔计入任务墙钟。下面沿用上节的程序、权重和资源上限。

```powershell
$mix = @('--workflow','--state','.local/bunny/qwen4-mixed','--ae',$ae,'--weights',$weights,
         '--gpu','0','--vram-mib','44032','--ram-mib','24576','--reserve-mib','512',
         '--pinned-mib','512','--cores','4')
$cases = @('--goal','throughput','--candidate','wide-cache')
python tools/bunny.py trial @mix @cases --seconds 100
```

- 默认只选拔两次。需要发布证据时，事先确定目标、候选和素材，运行 `python tools/bunny.py trial @mix @cases --seconds 240 --max-runs 6`。种子 19 选拔，23 和 37 留出。希望用自己的项目时，追加三次 `--case 本地文件`，各用一份不同的 UTF-8 纯文本作审查背景，保留相同的任务和评分。报告记录场景摘要和显式指定的版本，不保存正文。
- `throughput` 取全部请求的输出 token 数除以工作流墙钟，`complete` 优先缩短工作流墙钟。`ttft`、`decode`、`prefill` 取主线审查请求的可见首字、解码、增量预填。另检查工具调用、修复完成、工单和最慢短请求的延迟，单项提速比低于 0.95 就淘汰。
- 六项必须全部答对，审查与旁路请求有实际重叠，主线连续命中历史且账本平衡。基线失败立即停止，查看 `decision.baseline_failures`。失败任务的计分吞吐为 `null`。在试验文件中查看 `runs[].workflow.steps` 的逐笔用量、输入输出摘要和 `review_overlap_ms`。`runs[].activity` 汇总各笔请求的专家传输、跨卡交接、缓存驱逐和调度等待。
- 双卡可沿用上面的 `--learn-split`，也可以只测 `--candidate prefill-helper`。激活和撤回命令使用 `@mix` 代替 `@http`，双卡时带齐原授权，无需再次传入素材、策略或历史。

### 给不同请求设置首字上限

只有 `--workflow` 接收 `workflow_first_ms`。可为 `inspect`、`review`、`patch`、`archive`、`config`、`budget` 中任意几项指定首字上限，单位为毫秒，取正的 32 位有符号整数。以下示例按主卡 43 GiB、辅助卡 6 GiB 规划。要换成自己的审查材料，追加三次 `--case`。

```powershell
$state = '.local/bunny/qwen4-waits'
New-Item -ItemType Directory -Force $state | Out-Null
$pref = Join-Path $state 'policy.json'
'{"format":"bunny-policy-v1","goal":"ttft","profiles":["primary","prefill-helper","prefill-aligned"],
  "workflow_first_ms":{"inspect":2000,"review":300,"archive":4000,"config":100,"budget":100}}' |
    Set-Content -Encoding utf8 $pref
$route = @('--workflow','--state',$state,'--ae',$ae,'--weights',$weights,
           '--gpu','0','--vram-mib','44032','--helper-gpu','2','--helper-vram-mib','6144',
           '--ram-mib','24576','--reserve-mib','512','--pinned-mib','512','--cores','4',
           '--policy',$pref,'--max-runs','7','--seconds','240')
python tools/bunny.py plan @route
$test = python tools/bunny.py trial @route | ConvertFrom-Json
$test.decision
```

- 自动选拔在预算够用时保留一组主卡独跑和一组辅助预填。新目录通常需 3 次选拔，7 次含验证。只有 2 次或 6 次时只能测一个挑战者。可用同一状态目录下的 `--history` 复用首题记录，改变上限后会重新排序。
- 不设置上限时，`ttft` 沿用主线审查首字。设置后，按各项首字耗时除以上限的最大值比较，见 `ratios.workflow_first`。`ratios.ttft` 仍单列审查首字。无论优化哪个目标，挑战者在选拔或任一留出超限都不能获准。查看 `workflow_first_ms.candidate.missed`。
- 基线失败时，`decision.baseline_first_ms` 列出已测的首字毫秒数、超限项 `missed` 和缺少计时的请求 `missing`。这些数据只供诊断，试验仍以 `incomplete` 停止。
- `selection.profiles` 的 `workflow_eligible` 列出满足长度门槛的冷请求，`workflow_targeted` 优先列基线超限且有机会交接的请求。实际接手看试验文件 `runs[].workflow.helper.relayed` 和逐笔 `handoff_bytes`。参见[六笔回放](../docs/tuning.md#workflow-first-budget)。

## 升级前做三方对照

`bunny_upgrade.py` 比较旧构建的获准方案、新构建默认方案、新构建沿用个人方案。三道题轮换出场顺序，共 **9 次独立测量**。计时取本次重测，旧分数不参与比较。工具不读取活动指针、不激活任何配置。每次输出到新目录。

**两轮服务。** 有旧版获准记录时，使用 `--service --old-trial 原试验.json` 及原预算。没有获准记录时，改用下例比较旧版均衡、新版均衡和新版临时候选。安装版脚本位于 `share/doc/AntiEntropy/tools`。

```powershell
$httpCheck = @('--service','--candidate','wide-cache','--goal','complete',
               '--old-ae','D:/builds/old/ae.exe','--new-ae','D:/builds/new/ae.exe',
               '--weights','D:/models/qwen4','--gpu','0','--vram-mib','44032',
               '--ram-mib','24576','--cores','4','--pinned-mib','512','--reserve-mib','512',
               '--context','8192','--max-tokens','512')
python tools/bunny_upgrade.py @httpCheck --plan --seconds 30 --out .local/bunny/preflight
python tools/bunny_upgrade.py @httpCheck --seconds 300 --out .local/bunny/dialogues
```

工具先固定三份新材料，可用三次 `--case` 指定两轮对话文件。会拒绝重复材料和原试验用过的材料。每次测量启动独立本机服务，先预热，再连续完成两轮。截断记为 `incomplete`，可见输出变化记为 `output_changed`。临时候选最多获得 `candidate_for_trial`，仍需另做校准。

**冷会话。** 沿用上面的资源参数。旧程序应保留原文件名和内容，`--old-trial` 指向原始 `eligible` 证据文件。若旧试验自带题目，按原顺序追加三次 `--case`。

```powershell
$upgrade = @('--old-ae','D:/builds/old/ae.exe','--new-ae','D:/builds/new/ae.exe',
             '--old-trial',(Join-Path $state ($trial.trial + '.json')),
             '--weights','D:/models/qwen4','--gpu','0','--vram-mib','8192',
             '--ram-mib','32768','--cores','4','--context','2048','--max-tokens','128')
python tools/bunny_upgrade.py @upgrade --plan --seconds 30 --out .local/bunny/check-v2
python tools/bunny_upgrade.py @upgrade --seconds 600 --out .local/bunny/upgrade-v2
```

- `--plan` 只做预检。工具重算旧试验判定，比对程序、权重、驱动、预算、校准器和策略指纹，再让引擎检查三个实际计划。新版默认配置与已登记的默认方案不同，或原策略缺少必要能力时，预检会说明原因。
- `report.json` 保存各组计划和结果。`native_vs_old` 与 `personal_vs_old` 对照旧构建，`personal_vs_native` 单独衡量个人策略或临时候选。查看 `assessment.status`，仅 `phase=complete` 且跑完 9 次才有完整对照。
- `revalidate_personal` 建议在新构建下重新校准。个人策略须在三题上对新版默认都提高至少 3%，相对旧版和新版默认的各单项均不退化超过门槛。`consider_native` 表示新版默认守住旧版单项门槛，个人方案在任一单项上都没再取得 3% 优势，可考虑停用。其余结果先查输出、退化项或环境差异。升级报告不能作为 `activate` 的试验凭证。

## 双卡映射的切点评估

构建带 CUDA、cuBLAS 和测试的版本，选择 `ae_bunny_split` 或 `ae_benchmarks`。这个本机工具只给建议，不写入引擎策略。适用于两张相同计算能力、容量不足以在单卡常驻全部专家的 Qwen4。把每项 `--input` 设成你经常遇到的输入长度。以下命令只做规划。

```powershell
$args0 = @('D:/models/qwen4','--gpu','0','--gpu','1','--vram-mib','12288','--vram-mib','12288',
           '--ram-mib','32768','--pinned-mib','17920','--reserve-mib','512','--cores','4',
           '--context','65536','--window','1024','--sgemm','--codec-policy','mapped','--mtp','2',
           '--projection-cache-mib','128','--max-tokens','512','--input','4096','--input','8192','--input','12288')
./ae_bunny_split @args0
```

另备两份本机 UTF-8 任务，一短一长，涵盖预期输入区间。两份都应有足够的正常生成，且能在输出上限内完成。追加 `--pilot short.txt --pilot long.txt --uses 128 --budget-ms 75000` 才加载模型。预算包括启动和测量，运行中的算子在可取消位置停止。标准输出只有 JSON 决策，诊断流列出每个切点和计时。

1. 先按真实显存、锁页、主存和一次分层扫读的容量过滤。估算每张卡的层数与 SM 数之比，在与最优估算相差约 3% 的方案里优先保留更多每层缓存。最多实测默认和一个候选。
2. 两问都要自然结束、输出 ID 相同。用两次首字时间插值，分别以冷、热解码斜率推算第一个词、转折点和最长回答的整题耗时。任一情形没有超过 3% 的优势就放弃。把总标定成本与额外装载计入回本次数。
3. 只有 `proposed_split` 非零才建议拿第三份任务复核。检查实际请求的完成时间和输出。新切分可能缩短首字却拖慢后续生成。M5aa 双 12 GiB 试验中，长题快 844 ms、短题慢 100 ms，考虑 512 输出和 44 秒标定成本后，三个长度都保留默认。
