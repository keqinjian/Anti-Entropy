# 本地服务与管理命令

v0.1 主推 [Qwen4 35B A3B UD-Q6_K_XL 双分片](preview.md#practice)。[UD-IQ3_XXS](preview.md#iq3)、Flash Next 和 Bonsai 处于实验阶段。

[发送与取消](#发送与取消) · [函数调用与回填](#tools) · [JSON 输出](#json-output) · [服务管理](#用命令行管理)

## 启动

**Studio**　打开「运行 → API 接入」，创建本机密钥。正在运行的模型立即可用。把推理地址、模型 ID 和密钥分别复制到客户端。选用自动端口时，服务重启后地址可能变化，长期接入建议在「部署」里固定推理端口。使用 DSH 可直接跟随[三步引导](#deepseek-harness-与控制台)。

默认密钥是临时的。创建后 Windows 用当前用户的 DPAPI 加密保存，其他系统使用仅当前用户可读写的文件。重置或撤销前，请先停止使用此密钥的所有服务实例，单独卸载模型会保留监听端口。新密钥需同步给客户端。

**命令行或自备密钥**　在解压目录打开 PowerShell。客户端和服务端共用一份 `AE_API_KEY`。已有密钥时沿用，没有时可在当前会话生成。

```powershell
if (-not $env:AE_API_KEY) {
    $bytes = New-Object byte[] 32
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $env:AE_API_KEY = [Convert]::ToBase64String($bytes)
}
```

需要从另一个终端发请求时，可在启动服务前运行 `Start-Process powershell.exe`，让新终端继承密钥。回到原终端，选择以下一种方式启动。

**通过 Studio 使用自备密钥**　退出原工作台，再运行下列命令。外部密钥由启动环境管理，Studio 不提供复制或重置。`-Port` 指定工作台端口，推理端口在部署页设置。

```powershell
.\Install.cmd -UseApiKey -Weights 'D:\models\Qwen4'
```

**直接启动服务**　按[实测配置](performance.md)选择适合的预算。下例为单卡严格档，分配 10 GiB 显存、8 个 CPU 核和 32 GiB RAM，其中锁页内存上限为 26 GiB。

```powershell
.\Install.cmd -Serve q4-mapped-10 -Gpu 0 -Weights 'D:\models\Qwen4' -Port 8080 -Effort low -MaxTokens 4096
```

等服务就绪后，客户端填入推理地址（上例为 `http://127.0.0.1:8080/v1`）、同一密钥和 `GET /v1/models` 返回的模型 ID。直接发送 HTTP 请求时用 `Authorization: Bearer <密钥>`。以下示例采用 8080 端口。

### 自行构建

需要 C++20、CUDA 和本地 GGUF。下文以 Qwen4 为例，[Bonsai 2B](bonsai.md) 的上下文、思考和模态能力按自身模型声明。HTTP 服务是可选构建项。把 cpp-httplib 0.54.1 的 `httplib.h` 和 nlohmann/json 3.12.0 的单头文件分别放在 `.local/deps/cpp-httplib/` 和 `.local/deps/nlohmann/`。也可以用 `-DAE_DEPS=...` 指向已有目录。使用 PowerShell 7 和已配置好编译器的终端。

```powershell
cmake -S . -B out/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DAE_CUDA=ON -DAE_CUBLAS=ON -DAE_SERVER=ON
cmake --build out/cuda --target ae ae_server_test
out/cuda/ae_server_test.exe
$env:AE_API_KEY = [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
& .\out\cuda\ae-local.ps1 serve D:\Qwen4\weights --gpu 0 --context 8192 --parallel 4 --ram-mib 24576 --goal balanced
```

仅修改 HTTP 协议、请求队列或 JSON Schema 时，可以先在没有 CUDA、模型权重及推理密钥的环境中运行离线回归。测试使用本机回环连接与合成生成回调；它不能替代 GPU 推理验收，也不会给 CPU 版 CLI 启用 `serve`。将上述两个固定版本的头文件准备好后执行：

```sh
cmake -S . -B out/http-test -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DAE_CUDA=OFF -DAE_SERVER=OFF -DAE_HTTP_TESTS=ON
cmake --build out/http-test --config Release --parallel 3
ctest --test-dir out/http-test -C Release --output-on-failure
```

默认监听 `127.0.0.1:8080`，可用 `--port` 指定端口，传 0 可从标准错误的 `listening` 记录读取系统分配的端口。按 Ctrl+C 停止。客户端需使用同一份密钥，环境变量只传递给子进程。同一密钥内允许命中历史。另一密钥不能命中它的前缀、读取它的请求或取消它的生成。可用 `--no-prefix-cache` 禁用缓存。

Qwen4 允许同一密钥下的请求复用[正在计算的长文前缀](verification.md)。前提是开启预填交错和前缀缓存、窗口至少 128 行，启动计划显示 `share_prefix: true`。每路仍有自己的 KV 空间。请求的 `shared_prefix_tokens` 是本次少算的在途输入，已经包含在 `cached_tokens` 中。实际预填行数为输入减缓存。用 `--no-prefix-share` 仅关在途复用，保留历史。

追问时，重新分词可能改变上一轮回答末尾的 token ID。Qwen4 优先复用完整历史。多路开启前缀缓存、未启用 `duplex` 且每路预填缓冲足以容纳循环状态和待补写的草稿历史时，解码每消费约 512 个 token 就更新一次保存点。完整历史不匹配时，同一账号可从最近的保存点续算，之前的 ID 仍须逐个相同。保存点复用已有显存，原提示的精确重试独立保留。主卡承载全部 40 层时，1024 行缓冲不足，2048 行可容纳循环状态。

`/v1/requests` 的 `health` 与队列在同一时刻采集。服务负载统计涵盖所有账号，具体请求与历史只显示当前账号。需要单独探活时仍可用 `/health`。

在 `/v1/requests` 的 `recent` 中，`history_common_tokens` 是本次输入与实际命中的同账号历史之间从头连续相同的 token 数，`history_gap_tokens` 是其中超出可恢复位置的数量。比如前 33,600 个 ID 相同、命中 33,516 个，差额就是 84，冷读或仅复用在途前缀时两项均为 0。

在上述 CUDA 构建目录用 GPU 0 复核。此用例关闭 MTP，以两次工具返回后的连续解码为参照，逐位核对恢复和精确重试的全词表分数。长分支覆盖预填缓冲并回收 KV 页后，再与另一账号的独立冷算逐位对照。

```powershell
cmake -S . -B out/cuda -DAE_REPLAY_DIR=D:/Qwen4/weights
cmake --build out/cuda --target ae_replay_test
& .\out\cuda\ae_replay_test.exe D:/Qwen4/weights --rolling
```

[Flash Next Q8G](flash.md#service) 默认单路文本，校准时可指定 `--flash-profile`。双卡 RT 服务可加 [`--flash-duet`](flash.md#duet) 接纳第二路文本，启动计划会报告实际容量和回退原因。或改用 [`--flash-ahead`](flash.md#ahead)，让单个请求提前计算下一批。两项互斥，均默认关闭。下文的并行与投机选项针对 Qwen4。

`--parallel` 默认 1，范围 1–8。每路拥有独立的 `--context` 预算，包含输入、模板、图片和输出。模型权重共享，增加路数会为每条会话额外预留状态。生成与输入计数共用准入额度，另有两个等待位。队列满时两类请求都返回 429，保留管理通道。容量和实测吞吐请分别看启动计划与请求记录。

### STQ 实验入口

Qwen4 STQ 4.0 可通过单独的 `ae_stq` 进程运行。构建时启用 `AE_CUDA`、`AE_CUBLAS`、`AE_DFLASH_CUDA` 与 `AE_SERVER`，显式构建 `ae_stq` 目标。按上文设置 `AE_API_KEY`，用单张可见显卡运行。在仓库根目录通过下列入口启动，它会在 Windows 上检查当前及关联工作树的 CUDA 暂停标记和 CPU 亲和掩码。原生入口也会检查 CPU 亲和掩码，但不负责工作树暂停状态。

```powershell
python tools/stq_launch.py ae_stq.exe "D:\Models\model.basalt" 1024 16384 --serve 8080
```

两个数字依次为预填块大小和上下文上限。模型名为 `qwen4-35b-a3b-stq`，本机单路排队，共用 Chat Completions、Responses、思考档、文本工具、结构化输出与取消接口。不同调用身份独立使用上下文。图像和 Studio 部署继续使用 GGUF 入口。服务占用一个模型进程，退出时用 Ctrl+C。

`/v1/models` 返回 `matmul=stq4-native` 和 `draft_backend=dflash2`。原生 MTP 与独立草稿模型分开记，`mtp_max=0` 时仍可使用 DFlash2。

省略 `--serve 8080` 进入逐行 JSON 模式，默认逐步生成，传入 `"draft":true` 使用 DFlash2。聊天输入可指定 `reasoning_effort`（`off`、`low`、`high`、`xhigh`）与 `preserve_thinking`。固定 `temperature`、`top_p`、`top_k` 与 `seed` 后可以对照不同验证窗的采样结果。见 [M5bx](matrix.md#m5bx)。

<a id="policy"></a>

### 选择运行策略

`--goal` 在装载权重前使用实际分配器的容量模型，不跑测速。先选指定路数能共同执行的方案，再试减小窗口。Qwen4 凑不齐全驻留时允许改用分时执行，保留会话数量。自动草稿不能把常驻专家挤回主存。命令行未指定目标时维持手动设置。启动计划 JSON 包含最终窗口、合批、MTP、查找深度、SGEMM 与切片。

| 目标 | Qwen4 起始建议 | 多路需要按块让出时的切片上限 |
|---|---|---:|
| `balanced` | 1024 行，自动 MTP 与源文查找。单卡 guarded 启用投影缓存时先试 4096 行，必要时先降窗保留 MTP | 64 |
| `decode` | 512 行，自动 MTP 与源文查找 | 64 |
| `ttft` | 1024 行，优先缩短同伴的等待 | 32 |
| `prefill` | 单卡从 4096 行开始，多卡从 1024 行开始，按显存和锁页预算降窗 | 512 |
| `throughput` | 1024 行，优先多路合批 | 256 |

Qwen4 的 `--mtp auto` 以 `--plan` 和服务报告的 `mtp_max` 为上限。SM86 或 SM120 单卡单路、Boost（guarded）、混合 IQ 全驻留且启用 CUDA 图时，若查找上限至少为 3、窗口至少为 8，可借用已有的四行验证空间。贪心纯文本生成按前两枚草稿的联合分数分组（0.80 至 0.95，或不低于 0.95），分别比较两步和三步每个提交词元的实测耗时。低于 0.80 沿用原策略。固定深度、成本调优档与拒绝回放保持原策略。

Bonsai 2B 从 128 行开始，27B 从 512 行开始。带 NextN 的 27B 在单路 `balanced` 和 `decode` 下优先尝试 `--mtp auto --lookup 7`，不够放则尝试无草稿。多路使用主干合批。Bonsai 全系列使用原生三值投影。显式给定的窗口、切片、草稿和查找深度优先。可单独用 `--mtp 0`、`--lookup 0`、`--no-batch-decode` 和 `--no-sgemm` 关闭相应路径。普通 `reload` 沿用选定参数并重核预算。用 `--bunny-state` 启动时，重新加载还会读取该目录的活动方案。

<a id="qwen-math"></a>

### Qwen4 计算档位

对比实测见[四引擎同题](compare.md#m5ai)。[显存紧张时](matrix.md#m5ai)可将 `--projection-cache-mib` 设为 0，保留压缩权重和原有计算档位，临时展开权重。此开关只管投影缓存，KV 与专家预算另计。

新装 Studio 部署 Qwen4 时优先预览 **Boost**。命令行可显式传入 `--matmul boost`，省略时沿用严格档。已有配置与手选精度保留。Boost 允许混合精度预填，可能改变回答。修改精度需重载，Bunny 在选定精度内调优。Bonsai 保持原精度。

- Flash Next 双 Ada 通过计划预览时可选 `flash-iq`，由引擎根据块长和路由密度选择计算方式。RT 草稿、交错和提前验证分别配置。见[分项结果](matrix.md#m5av)。
- Qwen4 单卡、双卡单路支持 SM 70 起的 GPU。含 SM 70 或 SM 80 以上设备的常规部署可用 `guarded`，按层、块长和布局决定稠密投影与专家计算精度。Volta 用半精度分段乘加，较新显卡可用整数张量核。受限显存也可以启用。两三行小批验证可先筛选词表再对候选求值。[查看数值对照](matrix.md#m5av)。
- 单独使用 SM 75 或启用辅助预填时可以选 `staged`，保留前 20 层 FP32。V100 作为 SM 89 主卡的**辅助预填设备**时只承担前段，需要 `--codec-policy phase --window 4096` 和足够的锁页预算。V100 独立运行或按层分工时可执行完整模型的任意段。
- `--plan` 的 `boost_matmul` 表示推荐，空值表示没有对应方案。`matmul` 显示实际执行方案。高性能自动打开 SGEMM，guarded 和辅助预填默认用剩余预算缓存投影。可用 `--projection-cache-mib N` 设上限，0 禁用。窗口、MTP 和缓存实际用量看 `prefill_window`、`mtp_max` 和 `projection_cache_bytes`。
- 固定实验设置时用 `ae --help-matmul` 查看各配方，再用 `--sgemm --matmul 名称` 显式选择。旧配方和参数语义保留。请求的 `prefill_dense_rows` 只统计每层注意力输出投影，`prefill_expert_rows` 可查看各类补偿行数。[精度验收](evaluation.md#precision-review)分别记录分布、交付质量和整题耗时。

<a id="phase-bank"></a>

### Qwen4 单路低显存

**单卡 8 GiB 长答**　工作台选 GPU 直取专家，在高级推理中给 CPU 分 4 个专家槽。等效命令行配置为 `--parallel 1 --context 65536 --codec-policy mapped --cpu-experts 4 --cores 8 --mtp 0 --lookup 0`。需要支持 AVX2/FMA 的 CPU、足够的主存和锁页预算。本机给 RAM 32 GiB、锁页 26 GiB。预览核对 `cpu_gate_slots=4`、`cpu_gate_workers=6` 和 `expert_down_slots`。解码时 CPU 并行计算一部分冷专家的 Gate 和 Up，GPU 继续计算 Down，给近期用过的投影保留显存。给低功耗 CPU 或主存紧张的机器先试 0 和 2，再比较整题。单卡全驻留时用 0。

**多轮增量预填**　沿用上述配置，或将两张卡各限 8 GiB，保持单路。按层分配后由第一个适合的流式阶段调度冷专家。CPU 可直接读取 Q6_K，成对处理命中同一专家的行，GPU 计算激活函数并保留合并顺序。设置的 4 槽限制解码每层的 CPU 专家数，预填会按批次、可用暂存区和传输进度自行分工。双路共池仍只启用解码协助。命令行选 `elastic` 时完整驻留主存的层也能走成对预填。详见[测量与复现](matrix.md#m5aq)。

**请求计数**　`expert_cpu_prefill` 统计交给 CPU 的预填专家组，`expert_cpu_rows` 是对应的词元与专家配对数，`expert_cpu_wire_bytes` 包含这些计算双向交换的张量字节。与 `expert_prefill_bytes` 的预填权重上传分开。Flash 的 `expert_host_hit_bytes` 含预填和解码两阶段复用的主存压缩权重，不能从上传量中扣减。

资源受限时，先用 `--plan` 看各卡的 `stages` 和 `codec_decision`。以下示例以 CUDA 可见设备 0 和 1 为例，两卡分别限 12 GiB。删去 `--plan` 即可加载。

```powershell
ae serve $weights --gpu 0 --vram-mib 12288 --gpu 1 --vram-mib 12288 `
  --ram-mib 32768 --pinned-mib 17920 --cores 4 --parallel 1 --context 65536 `
  --matmul strict --codec-policy mapped --goal prefill --window 1024 --sgemm `
  --projection-cache-mib 128 --mtp 2 --lookup 0 --max-tokens 1800 --plan
```

- **锁页充足**　`mapped` 让 GPU 在图内选取并搬运 Q6_K 专家。单路、严格计算、启用计算图，MTP 与原文查找各不超过 2。长文用 `--goal prefill` 增加固定层，长答用 `--goal balanced` 保留更多动态槽。计划中 `mapped_expert_bytes` 必须大于零。预算不足时检查 `unchanged` 原因。
- **单卡双路**　小显存有两笔长任务要同时出字时，可将上方单卡 CPU 协作设为 `--parallel 2 --no-batch-decode --kv-pool-tokens 65536`，保持 MTP 和原文查找关闭。两路共用 64K。两个冷请求可按层共读专家，解码时轮换，并将最高保留页之后的闲置 KV 空间借给专家。分配新页前收回，取消时释放对应预约。两笔任务要求最快全部完成时先试单路。
- **动态驻留**　把示例改成 `--codec-policy adaptive --goal balanced`。和 `mapped` 共用锁页后备。均衡档先算固定几层能让稀疏嵌入整表进入主存，`--goal decode` 则给热专家留更多槽。预填窗至少 512 行，单次分层处理达到 2,048 行且扣掉激活后还有空间时，每 256 槽可临时拼一层 Q6x4，上限两层。第一层可与注意力和路由重叠，第二层提前准备下一层权重。最后一块至多 128 行的真实路由决定热槽更新。生成前把借用区恢复为原码，短批不做整层轮换。
- **核实生效**　`adaptive_layers` 是全机可借面板总数。请求中 `expert_panel_bytes` 记录参与轮换的逻辑量，`expert_panel_reuse_bytes` 记录其中取自已有显存槽的部分，`expert_promoted_bytes` 记录转回热槽的字节。换入和提前上传在原有统计里，不能再加面板逻辑量。没有触发轮换时三项为零。
- **锁页较少**　可选 `elastic`。预填时跨窗口使用同一批专家，生成时把闲置工作区和 KV 尾部借给被换出的专家。主存额度不足的部分从文件取。设备额度若能放下全模型，优先直接常驻。
- **读账本**　`mapped_expert_bytes` 已含在锁页额度内，主存预算核对 `host_weights + ple_mapping_bytes + peak_pinned_bytes`。预填区借出的 `decode_extra_slots` 与随历史增长收回的 `kv_loan_slots` 都来自既有分配。请求中的 `expert_prefetch_bytes` 属于上传量，`expert_shadow_bytes` 记录从临借槽复用的量。详见同题对照。

<a id="prefill-helper"></a>

### 多卡辅助预填

经常先读长文再多轮追问时，可在 Qwen4 35B A3B 的 `ae serve` 或 `ae run` 加 `--prefill-helper`。服务支持 1–8 路。可选 2–4 张 CUDA 卡，默认要求计算能力相同且不低于 8.0，每张至少配一个 CPU 核，窗口至少 128 行。SM 8.9 主卡用严格档、`--codec-policy phase --sgemm --window 4096` 时，还可加入 SM 7.0 辅助卡，按主卡投影归约执行完整窗口。首个 `--gpu` 是主卡，须能常驻全部 40 层专家。其余卡按列出顺序依次负责一段连续的层，引擎在各自预算内选择分界。双卡可用 `--split N` 指定前 2–39 层。

```powershell
$ae = 'out/cuda/ae.exe'
$weights = 'D:/Qwen4/weights'
$limits = @('--gpu','0','--vram-mib','44032','--gpu','3','--vram-mib','28672',
            '--ram-mib','24576','--pinned-mib','512','--reserve-mib','512','--cores','4',
            '--context','49152','--max-tokens','1792','--parallel','1')
& $ae serve $weights @limits --goal balanced --sgemm --projection-cache-mib auto --prefill-helper --window 2048 --split 14 --plan
```

启动计划的 `stages` 只列主卡，`prefill_helper` 单列辅助卡号、层数、占用字节和触发门槛 `minimum_tokens`。独占时门槛为 4 个预填窗口，示例为 8,192 token。若请求到达时已有其他路在生成且支持分层让位，按 `while_decoding_minimum` 判断。4,096 行宽窗会从 16,384 降至 8,192。账本中的 `decoding_on_arrival` 表示到达状态，实际交接看 `handoff_bytes`。辅助卡算下一窗的前几层，主卡同时算上一窗的后续层。多路共用一份副本，同一时刻只有一个请求能借用。等待共享前缀的请求不占用副本。副本忙时，其他独立请求直接走主卡。解码、命中历史的追问、短输入和图片请求也由主卡处理。

三卡以上按实验方案使用。在命令行给每张辅助卡各加一次 `--prefill-cut` 可重放指定的分配，不与 `--split` 混用。以三卡 `--gpu 0 --gpu 2 --gpu 3 --prefill-helper --prefill-cut 7 --prefill-cut 18` 为例，2 号卡算 0–6 层，3 号卡算 7–17 层，0 号卡算 18–39 层。`prefill_helper.following` 按执行顺序列出第二段以后的辅助卡及其左闭右开层范围。每多一段同时增加两块锁页中转区。三卡 4096 行四路容量可先试 `--pinned-mib 768` 并用 `--plan` 检查。

多路可配合 `--batch-verify` 和 `--kv-pool-tokens`。例如限制辅助卡使用 6 GiB，预览四路共享 65,536 个 KV 位置的计划。

```powershell
& $ae serve $weights --gpu 0 --vram-mib 44032 --gpu 2 --vram-mib 6144 --ram-mib 24576 --pinned-mib 512 --cores 4 `
    --parallel 4 --context 40960 --kv-pool-tokens 65536 --goal balanced --batch-verify --prefill-helper --window 1024 --plan
```

辅助卡只留一份前段状态，大小随上下文和层数变化。主卡负责各路的 KV 页、前缀快照和投机验证，`per_lane_bytes` 不含辅助卡。预填结束时，主卡用独立 CUDA 流按请求的页表接收 KV 和循环状态，期间可继续处理其他请求。若同一账号的请求在完整窗口处分叉，先交回截至该窗的新增 KV、索引和最新循环状态，等主卡完成后续层再复制给跟读请求。各路独立续算。

用 [session_handoff.py](../tools/session_handoff.py) 复测交还期间的响应。公开 `--source-rev f690ce3 --case 47 --extra` 工单在长文读完 94,208 行时启动代码审查，读完 102,400 行时再发 53 token 的短问。三卡按第 7、18 层切分，四路、4096 行窗口、strict。U2 与 U3b 各一次，只改动长文回传调度及共用分词器等集成项，单窗调度策略不变。短问首字 322 → 59 毫秒，排队 274 → 18 毫秒，审查输出间隔 P95 约 28 毫秒，最长间隔 248 → 53 毫秒。103,670 token 长文首字 15.51 → 15.54 秒。两组请求输入输出、账目和插入位置相同。回传本身从 221 增至 315 毫秒，允许与其它请求重叠。加 `--short-only` 可去掉并发审查。

主卡和辅助卡能同时锁定各自的上传区且主存预算充足时，`prefill_helper.parallel_load` 为真。主卡和辅助卡分别读权重，主卡的传输与依次装载的辅助段重叠。预算不足则依次装载。查看 `peak_pinned_bytes` 核对启动峰值。对 31,926 输入、2048 行窗口，本机启动时由 148.25 增至 160 MiB，启动时间从 10.41 减至 8.76 秒。

异构卡交接可显式选 `--handoff adaptive`。对于大块状态，先比较双缓冲与无损编码的传输用时，按传输方向复用选择。用 `handoff_bytes` 与 `handoff_wire_bytes` 区分原始数据量和实际传输量。

用 `ae control requests` 查看 `recent`。已完成请求的 `handoff_bytes` 大于零表示发生过状态交接，`handoff_ms` 计交接耗时，可与其他请求的计算重叠。`helper_stages_ms` 按执行顺序列出各段用时。`prefix_stage_ms` 取最忙的辅助段，`suffix_stage_ms` 计主卡后段，两者有重叠。整段预填看 `prompt_ms`。比较方案时一起看首字和解码速度，避免把交接成本漏掉。

### 加载 Bunny 方案

沿用上面的预算，用 `--bunny-trial` 试用单个登记方案，或在[实测并激活](tuning.md#bunny-placement)后用 `--bunny-state` 读取本机方案。两者互斥，均使用 strict，不能再叠加 `--goal`、`--window`、`--split`、`--prefill-helper` 等手动选项。

```powershell
& $ae serve $weights @limits --bunny-trial prefill-helper --plan
& $ae serve $weights @limits --bunny-state .local/bunny/qwen4-pair --plan
```

核对 `bunny_profile`、活动方案的 `bunny_revision` 和两卡的 PCI 地址。即使选中 `primary`，也要按校准顺序传入两张卡及各自的显存上限。设置 `AE_API_KEY` 并去掉 `--plan` 即可启动。若出现 `STALE_CONTEXT` 或 `STALE_PLAN`，请核对程序、权重、驱动和预算，换新目录校准，或把 `--bunny-state 目录` 换成 `--goal balanced` 重新启动。

### 用命令行管理

`AE_API_KEY` 是 local 账号的调用密钥。可在启动前另设 `AE_CLIENT_KEYS`，值为 JSON 对象，例如 `{"editor":"<独立密钥>","review":"<另一独立密钥>"}`。所有密钥必须互异。用量、请求历史、取消和前缀身份按账号区分，排队与计算资源共用。用可信的凭据管理方式将相应变量传给服务进程和操作终端。

需要运维操作时再单独设置 `AE_CONTROL_KEY`。未设置时不注册管理接口。管理密钥不具备推理权限。下列命令在另一终端执行，均返回 JSON，默认端口 8080。

| 命令 | 作用 |
|---|---|
| `ae control status` | 无需密钥。显示 ok、draining、unloaded、loading 或 unloading 以及活动、排队、计数中的任务数 |
| `ae control requests`、`stats`、`cancel ID` | 使用 AE_API_KEY 查看本账号的请求、用量，或撤销一笔调用 |
| `ae control totals` | 用管理密钥取全机该进程合计与 clients 分组 |
| `ae control drain`、`resume` | 停止接收新请求并让已接收任务完成，或恢复接收 |
| `ae control unload --wait 90` | 排空并等至空闲，再释放模型。等待默认 30 秒，超时保持排空，可继续等或显式 resume |
| `ae control load`、`reload --wait 90` | 从原路径载入，或先排空并卸载再载入。重测硬件余量，丢弃旧模型缓存，进程用量保留 |

控制台对接使用 `GET /v1/admin/stats` 和 `POST /v1/admin/{drain,resume,unload,load}`，均带管理 Bearer 密钥。裸 unload 遇到活动、队列、输入计数或双流恢复中的模型均返回 409。健康检查中的 `submitting` 表示仍在使用模型的双流提交者，可能覆盖活动中的请求，不能累加到并发数中。reload 是 CLI 组合操作。排空中或模型未加载时新推理返回 503。重载失败会留在 unloaded，检查错误后重新 load。进程结束会清空统计。

### 可选的进程回退

需要在异常退出后切回已验证的本机构建时，使用前台监督程序。两份程序要支持同一组参数。在能找到 CUDA DLL 的终端运行。

```powershell
python tools/serve_guard.py --ae .\candidate\ae.exe --fallback .\approved\ae.exe --weights D:\Qwen4\weights --port 8080 -- --gpu 0 --context 8192 --parallel 4
```

只有候选进程已经报告在指定端口监听，随后异常退出，才启动一次备用程序。正常退出、手动停止、装载失败和端口冲突不切换。未完成的请求、历史与进程内统计不会恢复。工具不重发请求，避免重复执行工具调用。

### 先核算容量

对完整的 `serve` 命令附加 `--plan`，无需密钥即可预览，不会装载模型或监听端口。标准错误的 JSON 会列出各卡的层范围、常驻与流送、`per_lane_bytes` 和 `context_per_lane`。单个会话的增量内存含对应的循环状态、索引、KV、草稿缓存和已选择的快照。整机还要给桌面、图和驱动留余量。

Qwen4 可加 `--kv-pool-tokens 262144`，在各路之间共享 256K 容量。每路仍受 `--context` 限制。要求并发至少 2、上下文大于 2048、池大小为 64 的倍数，并覆盖至少一条完整上下文。按输入加请求的输出上限预订，申报过大的输出会增加其它请求的等待。先回收空闲历史，使用中的页保留。观察 `waiting_kv`、`kv_wait_ms`、`kv_reserved_tokens` 与 `kv_evicted_tokens`。

Qwen4 的 `--window` 上限为 4096。它决定能一起分组多少行专家输入。[压缩矩阵执行器](matrix.md)以 1024 行为参照选择归约，满足条件时可合并多个面板。全驻留、开启合批或辅助预填且能保留各路残差时，长文可在层间给解码和短题让路。已有生成时，普通预填的交互窗随 `--prefill-slice` 缩小，默认 64 对应至多 1024 行。辅助预填保留整窗，主卡有残差空间时按层让路，否则按窗让路。用 `prefill_chunks` 查看每次分块长度与连续次数，`packed_prefill_tokens` 记录与其它会话合并的输入。

三、四卡按 `--gpu` 给定的顺序划分连续层，要求所有专家驻留。首段负责输入和分层嵌入，尾段负责采样和起草。每条相邻链路的锁页双缓冲需要 `2 × window × 32 KiB`，此外要给装载和输入留余量。四卡 1024 行可先给 `--pinned-mib 512`。手动 `--split` 仅支持双卡。

双卡 1024 行建议 `--pinned-mib 128`，4096 行建议至少 320 MiB。大窗双缓冲本身需要 256 MiB，紧凑 PLE 另需 8.5 MiB。用 `--plan` 检查真实分配的窗口、`attention_scratch_bytes` 和 `projection_cache_bytes`。

搭配 `--sgemm` 可显式选 `--projection-cache-mib auto` 或每卡的 MiB 上限。默认 0。只在全驻留的阶段保留部分稠密矩阵的 FP32 展开副本，优先保证专家、KV 和按层让路。副本由加载时原码生成，解码继续读原码。显存宽裕且频繁追加短段时值得试，长文吞吐通常更依赖执行窗口。

## 发送与取消

以下 Python 片段从同一环境读取密钥，用标准库向本机提问。

```python
import json, os, urllib.request

def call(path, body=None):
    headers = {'Authorization': 'Bearer ' + os.environ['AE_API_KEY'], 'Content-Type': 'application/json'}
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request('http://127.0.0.1:8080/v1/' + path, data, headers)
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)

model = call('models')['data'][0]['id']
print(call('chat/completions', dict(model=model, max_tokens=64, reasoning_effort='off',
                                   messages=[dict(role='user', content='只回答数字：19 加 23 等于几？')])))
print(call('responses', dict(model=model, input='介绍逆熵。', max_output_tokens=128,
                             reasoning={'effort': 'low'})))
print(call('requests')['recent'][0])
```

| 路径 | 用法 |
|---|---|
| `GET /health` | 免鉴权，报告存活和 parallel、active、queued |
| `GET /v1/models` | 模型名、思考等级、工具、视觉上限、并发容量及每路上下文 |
| `GET /v1/models/{id}` | 查询当前模型的同一份信息，未知 ID 返回 404 |
| `POST /v1/chat/completions` | 每次带齐 messages。输出上限用 max_tokens 或 max_completion_tokens，二选一 |
| `POST /v1/responses` | input 可为字符串或历史数组，支持 instructions 和 max_output_tokens。历史由客户端保存 |
| `POST /v1/responses/input_tokens`、`POST /v1/chat/completions/input_tokens` | 使用对应请求体，按真实模板计算文本和工具用量，返回 input_tokens 和 remaining_tokens。图片暂不支持预先计数，不产生推理账单 |
| `GET /v1/requests` | requests 列出运行和等待任务，recent 留存最近 32 笔的计数与耗时 |
| `POST /v1/requests/{id}/cancel` | 发送空对象取消运行或等待任务。202 表示已接受，404 表示 ID 不在队列。Responses 也支持 /v1/responses/{id}/cancel |
| `GET /v1/stats` | 本账号在本进程的累计，输入已包含缓存命中，输出已包含思考和实际采样到的停止符 |

流式请求设置 `stream: true`，从 `X-Request-Id` 取 ID。Chat 逐个接收 `delta`，结束于 `[DONE]`，加 `stream_options.include_usage: true` 获取最终用量。Responses 使用具名事件。只消费正常结束的工具调用，断流、取消、长度截断或 error 时丢弃未完成的参数。队列中和生成中都能取消，Chat 取消返回 409 或流内错误，Responses 返回 cancelled。

展示总吞吐时取同一账号、同一进程连续两次 `/v1/requests` 的 `token_sequence` 差，乘 1000 除以 `at_ms` 差。重启后重新采样。每路的 `decode_tps` 是该请求首 token 以来的均速，首个 token 前或分母为零时留空。不要把不同时间段的均速加起来。

<a id="tools"></a>

### 函数调用与回填

只支持 `function` 工具。服务生成和解析调用，客户端检查权限和参数、执行函数并回传结果。两种 API 的 `tool_choice` 写法如下。

| 目标 | Chat Completions | Responses |
|---|---|---|
| 让模型决定是否调用 | `"auto"`（默认） | `"auto"`（默认） |
| 本轮禁用工具 | `"none"` | `"none"` |
| 至少调用一次 | `"required"` | `"required"` |
| 只调用一次指定函数 | `{"type":"function","function":{"name":"read_sensor"}}` | `{"type":"function","name":"read_sensor"}` |

默认允许并行调用。设置 `parallel_tool_calls: false` 后，`auto` 最多调用一次，`required` 恰好调用一次。指定函数时，模型只会看到该函数。强制调用会加入系统指令，计入输入词元。工具的 `strict: true` 使用下文的 Schema 子集，在调用完成前校验整组参数。定义有误返回 400，模型生成的参数不符合要求时返回 502。客户端应等到正常结束再执行。

工具的 XML 参数会根据声明类型解释：对象和数组解析为 JSON，普通字符串保持原文（包括引号、空格和数字编号），不把原始文本猜成其他类型。对明确同时允许字符串和 null 的参数（例如 `anyOf(T, null)` 中 T 为字符串），只将去掉 XML 参数首尾框架换行后恰好为 `null` 的文本解释为 JSON null；恰好为 `"null"` 的文本表示字符串 `null`。这两种拼写之外，仍保留字符串原文，不裁剪空格或去除引号。此约定同样适用于非严格工具的可空字符串，普通非可空字符串不受影响。非严格工具的无类型/无约束联合分支仍沿用原始字符串约定，不猜测任意文本的类型；声明了本地引用的分支先解析引用。

回填历史时，如本轮仍提供相同工具定义，即使设为 `tool_choice: "none"`，也按可空字段规则还原字符串 `null` 的引号标记，与 JSON null 区分。历史工具定义不会被自动继承或记录其版本：仅当本轮同名工具字段明确声明字符串与 null 时还原该标记，否则沿用旧版原始文本规则，不凭历史值推断字段类型。若更换工具定义，无法保证原 XML 拼写；需要无歧义回放时，应在本轮保留原工具定义。

- **Chat**　将原始 assistant 消息追加到 `messages`，再为每次调用追加一条 `role: "tool"` 消息。用 `tool_call_id` 对应 `tool_calls[].id`，结果放在 `content`。
- **Responses**　将本轮 `output` 按原顺序追加到历史 `input` 数组，保留调用前后或调用之间的助手文本。随后逐条追加 `{"type":"function_call_output","call_id":"…","output":"17.8"}`。用调用的 `call_id` 配对。

同一轮的结果可以乱序，必须紧跟整组输出且每个 ID 只回填一次。下一轮需要直接作答时改用 `tool_choice: "none"`。

**Responses 续聊**　默认由客户端携带历史。要让服务暂存，在该轮显式传 `store: true`，下一轮用 `previous_response_id` 指向已完成的响应，只提交新增输入或工具回填。每轮单独指定 `instructions`、工具和是否保存。用同一密钥 `GET` 或 `DELETE /v1/responses/{id}` 查询或删除。历史只保留在服务进程内，最多 128 条、合计 64 MiB，先淘汰最早的记录。单条累计输入上限 4 MiB。每条记录独立，删除父项不会删除已保存的后续对话。

模型自然停止却未按要求调用时返回 HTTP 502（`missing_tool_call`）。函数名或参数无效为 `invalid_tool_call`，不允许的额外调用为 `unexpected_tool_call`。流已开始时，错误通过流内 `error` 返回。等整轮正常结束再执行工具，取消、截断和报错时放弃本轮调用。

<a id="json-output"></a>

### JSON 对象与数组

需要程序读取结果时，在请求里指定 `json_object`。Chat 使用 `response_format`，Responses 使用 `text.format`。省略格式或指定 `{"type":"text"}` 时沿用普通文本生成。以下示例复用上面的 `call` 和 `model`。

```python
question = '生产配置 parallel=4。请输出 JSON 对象，字段 parallel 为整数。'
chat = call('chat/completions', dict(model=model, messages=[dict(role='user', content=question)],
    reasoning_effort='off', response_format={'type': 'json_object'}, max_tokens=64))
response = call('responses', dict(model=model, input=question, reasoning={'effort': 'off'},
    text={'format': {'type': 'json_object'}}, max_output_tokens=64))
if chat['choices'][0]['finish_reason'] == 'stop':
    print(json.loads(chat['choices'][0]['message']['content']))
if response['status'] == 'completed':
    print(json.loads(response['output'][0]['content'][0]['text']))
```

需要顶层数组时用逆熵扩展 `json_array`。两种格式都能配合该模型支持的思考档，解码器只约束最终正文。可先查询 `/v1/models` 的 `response_formats` 和 `json_with_reasoning`。Flash 和 Bonsai 的结构化请求由主机筛选词表，普通文本仍用原采样路径。

**按字段约束生成**　Chat 和 Responses 使用同一套 `json_schema` 约束。下面的例子将字段限定为整数。

```python
spec = dict(name='config', strict=True, schema=dict(type='object',
    properties={'parallel': {'type': 'integer'}}, required=['parallel'], additionalProperties=False))
chat_format = dict(type='json_schema', json_schema=spec)   # response_format
response_text = dict(format=dict(type='json_schema', **spec))  # text
```

支持对象或数组根、嵌套属性与必填项、数组长度、标量类型、枚举、常量、本地 `#/$defs/name` 引用和 `anyOf(T, null)`。对象只生成声明过的属性。最多 16 层、512 个节点，每个对象或枚举最多 64 项。超出支持范围会返回 400。

工具回填后要 JSON，可保留工具列表并设置 `tool_choice: "none"`。结构化正文要求纯文本输入且本轮关闭工具。流式调用应在正常结束后拼接正文再解析。思考与正文共享输出上限，达到上限或取消时可能只收到前缀。

## 用 OpenAI Python SDK 复验

按[启动步骤](#启动)运行本机 Qwen4 服务，保留服务终端。另开终端，在项目根目录激活带 pip 的 Python 开发环境，设置与服务端相同的 `AE_API_KEY`。SDK 只需安装在客户端开发环境。按实际端口和 `GET /v1/models` 返回的模型 ID 调整命令。

```powershell
python -m pip install "openai==3.22.1"
python tests/sdk_smoke.py --base-url http://127.0.0.1:8080/v1 --model qwen4-35b-a3b
```

[复验脚本](../tests/sdk_smoke.py)只连接本机，核对模型 ID、回答和词元用量。通过后末行显示 `SDK smoke passed`。

- **Chat Completions 四笔**　普通问答、流式追问、流式工具调用、回填结果后作答。
- **Responses**　流式调用与回填、JSON 对象、严格工具、存储与续聊、嵌套类型解析和删除。

工具由客户端模拟。脚本核对 `read_sensor` 的参数是 `bay3`，再带上原始调用和对应的 `tool_call_id`（Chat）或 `call_id`（Responses）回填 `17.8`，无需真实传感器。

### 无权重的外部 SDK 对照

已有 CUDA 服务和真实模型时继续使用上面的 `sdk_smoke.py`。如果只验证
HTTP 适配器与 Python SDK 的实际解析、思考档别名、流式重组和历史回填，可使用离线
`ae_server_test` 的合成生成回调。它不装载模型、不执行工具，也不连接
外部 API；测试自动启动随机端口的本地服务并在结束时关闭。需要测试专用
构建（按[自行构建](#自行构建)准备 HTTP 头文件）和独立 Python 环境：

```sh
cmake -S . -B out/http-tests -DBUILD_TESTING=ON -DAE_HTTP_TESTS=ON -DAE_CUDA=OFF -DAE_SERVER=OFF
cmake --build out/http-tests --target ae_server_test ae
python -m pip install openai==3.22.1 httpx2==2.18.4
python tests/sdk_fixture.py --fixture out/http-tests/ae_server_test --ae out/http-tests/ae
```

Windows 多配置构建请指定实际生成的 `ae_server_test.exe` 与 `ae.exe` 路径。
`--ae` 可省略；提供时，另用空目录检查原生命令行的数值词法边界，
不装载权重。输出 `reached_model_discovery` 只表示参数已通过词法解析，
不表示运行时已接受该参数。
结果只证明给定 SDK 版本与合成输入下的 HTTP 协议行为，不证明真实
模型生成、硬件性能、所有 SDK 版本或完整 OpenAI API 兼容性。
本地扩展事件 `response.cancelled` 可通过 SDK 的
`responses.create(..., stream=True)` 观察到，但该版本的
`responses.stream(...).get_final_response()` 在没有
`response.completed` 时会抛出异常。需要处理取消或长度截断时应检查实际事件
类型，不把未完成的部分正文或工具参数当作正常结果。

## DeepSeek Harness 与控制台

1. 在 DSH 的「设置 → 模型 → 添加模型提供商 → 自定义模型 API」选择 OpenAI Chat Completions。Provider ID 可填 `anti-entropy`，地址使用 Studio 显示的推理地址（含 `/v1`）。填入密钥，获取模型并更新列表。
2. 展开对应模型的「模型选项 → 推理等级」。Qwen4 使用 `off`、`low`、`high`、`xhigh`。每行两栏填相同的值，关闭档也要填 `off`。其他模型按 Studio 显示的档位设置。
3. 打开 Studio 接入向导的「验证请求」，从 DSH 发一条短消息。回执显示本机服务最近完成的新请求及其实际思考档位。建议使用至少 8192 token 上下文，DSH 会预留 4096 token。

可用 [DSH 验收脚本](../tests/dsh_smoke.py) 在临时工作区复测文件读取、工具结果回填和跨进程续聊。安装 DSH CLI 并配置 `AE_API_KEY` 后执行 `python tests/dsh_smoke.py --port 8080 --context 32768 --effort low`，按部署配置替换端口和上下文。

控制台同时传顶层 `reasoning_effort` 和 `chat_template_kwargs` 时，两处要一致。工具结果如附带 `name`，须与对应 `tool_call_id` 的函数名一致。查看 `/v1/requests` 的 `recent` 可核对实际解析的 `reasoning_effort` 和 `max_tokens`。两者与实际已生成的 `reasoning_tokens`、`output_tokens` 分开记录。输入与输出预算合计超窗时返回 `context_length_exceeded`，已开始的流会发送错误事件。

## 参数与限制

- 思考支持 off、low、high、xhigh。Chat 使用 reasoning_effort，Responses 使用 reasoning.effort。兼容别名 none、medium、max 分别映射到 off、high、xhigh。Chat 的 `reasoning_content` 与正文分离。默认剥离旧轮思考，若要保留可传 `chat_template_kwargs.preserve_thinking`。采样支持 temperature、top_p、top_k、seed。
- 两种接口都支持 `presence_penalty`、`frequency_penalty`（−2 到 2）、`repetition_penalty`（正数）与 `min_p`（0 到 1）。惩罚只统计本次已确认的生成 token。`penalty_last_n` 默认 −1 统计全部，正整数限定最近窗口，0 关闭历史惩罚。
- Chat 文本请求可设 `n=1..8`。多候选共用一次请求接纳，各候选按 FIFO 逐个排队，依次递增种子，流式按 `index` 区分。排空时已接纳的请求仍可完成全部候选；使用初始响应头 `X-Request-Id` 的逻辑请求 ID 可取消整次生成，包括候选之间的交接。HTTP 用量只计一次输入，各候选分别进入本地执行记录。图片与项目草稿要求 `n=1`。
- Windows 可加 `--vision-reader D:\bin\strata-vision.exe --mmproj D:\Qwen4\mmproj-F16.gguf --image-tokens 512`。需要可信的独立 SVE1 视觉塔，支持省略 --model、设置 --min-tokens 和 --max-tokens。CPU 双线程，额外预留 2 GiB 主存，一笔请求的各图依次经过同一视觉塔，投影期间允许其它文本调用。此模式关闭图片请求的前缀复用和草稿验证。
- 每个请求允许至多四张用户消息内联图，计入历史图片。`--image-tokens` 是整笔额度，按图均分，每张至少 4 个位置。Chat 内容片段用 `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`，Responses 用 `{"type":"input_image","image_url":"data:image/jpeg;base64,..."}`。仅 PNG/JPEG，解码前的图像文件 ≤2 MiB，宽高分别 ≤8192，像素总数 ≤1600 万。整笔请求 ≤4 MiB。仅支持 detail=auto。禁用网络图片及本地路径。

## 复测

```powershell
python tools/replay_clients.py --ae out/cuda/ae.exe --weights D:\Qwen4\weights --gpu 0 --context 8192
python tools/replay_service.py --ae out/cuda/ae.exe --weights D:\Qwen4\weights --gpu 0 --tools
python tools/overlap_service.py --ae out/cuda/ae.exe --weights D:\Qwen4\weights --gpu 0 --parallel 4 --context 8192 --ram-mib 16384 --out out/overlap-4.json
python tools/throughput_service.py --ae out/cuda/ae.exe --weights D:\Qwen4\weights --gpu 0 --parallel 4 --max-tokens 128 --out out/reference-4.json
```

`tools/replay_lifecycle.py` 检查交接、用量和身份隔离。`tools/replay_vision.py` 需要提供读图器与投影器，会先正序再反序提交色块。各脚本都会启动并关闭一份临时服务。`replay_clients.py` 用合成内容回放控制台四档、DSH 双工具乱序结果和模板参数，核对 SSE、用量与生效选项，不连接 DSH 或执行工具。

交错测试可将并发改为 8。它先让一条长输出开始生成，再发长输入和多笔短题，取消长输出后追加新题。对比客户端首个非空文本到达时间、长预填期间仍收到的长输出文本块、取消延迟以及每笔用量。文本块数量不能换算为 token 数。

服务端每笔 `prefill_tps` 按未缓存输入计，`decode_tps` 排除首 token。二者均含调度等待，`scheduler_ms` 单列引擎内部等待。`replay_service.py` 的 `model_first_ms` 是引擎首采样耗时，`http_total_ms` 是收到整个 HTTP 响应的时间。需要测量客户端首字时使用 SSE。

同步测试让 1、2、4 或 8 个客户端同时发出不同请求。加 `--baseline out/reference-4.json` 并另选输出路径，可以逐路核对输入长度、停止原因、输出长度和正文 SHA-256。开启 `--mixed` 时偶数路以固定种子和 0.7 温度采样，奇数路贪心，对照组和实验组需一致。

专家全部驻留时，Qwen4 的 `--batch-decode` 支持一至四张卡，窗口行数不小于并发容量。允许搭配 `--mtp auto --lookup 7`。多路共同解码时使用目标模型合批，只剩一路时切回投机。`coalesced_tokens` 是参与合批的本路 token 数，`coalesced_rows` 累加这些 token 各自所在批次的行数，两者相除得到按合批 token 加权的平均批量。

<a id="streamed-pair"></a>

**单卡 8 GiB 双路。** 两篇独立材料并行读，冷专家按组上传。启用 CPU 协作时，单路独用的冷专家可在主存计算，共用专家留在 GPU。适合两人同时审查短材料。以下是两份工作台预设的主要参数，先用 `--plan` 看实际分配。

```powershell
& $ae serve $weights --gpu $gpu --vram-mib 8192 --reserve-mib 512 --ram-mib 32768 --pinned-mib 128 `
  --parallel 2 --context 4096 --max-tokens 512 --matmul strict --cores 8 --cpu-experts 4 `
  --goal prefill --codec-policy elastic --window 512 --prefill-slice 512 --sgemm `
  --batch-decode --mtp 0 --lookup 0 --no-prefix-cache --plan
```

这里的 Q6_K 专家可以部分驻留。至少需 256 个槽，严格档，关闭草稿与原文查找。CPU 协助需 `elastic`、支持 AVX2 的处理器及至少一层主存权重。8 核预算下本机为 5 个计算线程、2 个上传线程，计划会分别列出 `cpu_gate_workers` 和 `cpu_upload_workers`。不协助时可用 `baseline`。此配置关闭前缀缓存，长工具历史宜换回上文 64K 共池或单路增量预填。

**交错请求实验。** 三项均默认关，启动前在当前进程设置，删除环境变量并重新启动即可恢复。

- `AE_QWEN_SHORT_FIRST=1` 让后来排队的短问在长输入的层间进入。适用单阶段、全驻留、可按层让路的 Qwen4 Strict 均衡方案，需 SGEMM 和解码合批。已有拼行或副本回填策略优先。主任务的首字会变晚，默认关闭。详见[长短请求配对](matrix.md#m5au-latency)。
- `AE_MIXED_TURN=1` 让单卡全驻留的 Strict 或 guarded 在同轮拼入预填行和验证行。需合批、至少两路、无预填辅助卡。Strict 在可按层让路时还能用较宽的窗口。检查 `mixed_turns`、`mixed_prefill_tokens` 和 `mixed_decode_rows`。最长停顿可能变短，常规生成间隔可能变长。
- `AE_QWEN_REPLICA_ETA=1` 适合 `balanced`、副本容量不等且有长追问的队列。需要启用预填避让，等宽副本继续原分配。在已按层让路的副本上禁用上述拼行。对比主任务结束、短问首字与整组完成，见[并发实测](matrix.md#m5at-w)。

Qwen4 一至四卡可选 `--batch-verify --mtp auto --lookup 7`，把不同请求的原生 MTP 或原文候选交给目标模型联合验证。每路独立采样和提交。`wave_prefill_tokens` 记录本路在跨请求分层流水中处理的输入数，与同层拼行的 `packed_prefill_tokens` 分开统计。双卡计划的 `duplex` 表示支持两组交错解码，`pipelined_tokens` 统计本路实际经此路径生成的 token，含普通合批步骤。详见[适用负载与复测方法](verification.md)。

| 同步测试指标 | 计时区间 |
|---|---|
| `first_ms` | 各客户端发出请求到收到首个非空文本 |
| `total_tps` | 总输出数除以最先发出到最后接收结束的墙钟时间，包含预填 |
| `decode_tps` | 最后一路发出首 token 后，至最后一路完成，含末段并发下降 |
| `full_width_tps` | 最后一路发出首 token 后，至第一路完成，所有会话都处于解码阶段 |

后两项按服务端 token 回调序号与单调时钟计算。客户端与服务端分别计时，全程使用独占服务进程。若旧版引擎没有记录序号，两个字段返回 null。

<a id="replicas"></a>

### Qwen4 多组常驻副本

多份独立长答可把设备分成两组或三组，每组各放一份权重，共用一个 HTTP 端口和等待队列。以下例子按 CUDA 可见编号依次选择 4090、4080 SUPER、4070 SUPER。副本 A 独占首卡，副本 B 在后两张卡上分层。每个 `--replica` 的三个数依次是卡数、会话路数、预填窗口行数。

```powershell
ae serve $weights --gpu 0 --vram-mib 45056 --gpu 3 --vram-mib 30720 --gpu 2 --vram-mib 8192 `
  --ram-mib 49152 --pinned-mib 1024 --cores 8 --parallel 8 --context 16384 `
  --sgemm --projection-cache-mib auto --mtp auto --lookup 7 --batch-verify `
  --replica 1:6:4096 --replica 2:2:2048 --plan
```

先核对 `replicas` 中各组的算力预算、层段和窗口，再移除 `--plan`。每组按原精度全驻留，使用独立 KV。多路组用联合验证，单路组独立投机。主存、锁页与核心按组平分，余量按顺序分给前面的组。不能叠加共享 KV、辅助预填或全局窗口。任一组预算不足时应减少上下文或改回单副本。

每个空闲名额先考虑同一账号的最长消息前缀。同等亲和度下，调度器优先避开正在读长材料的副本，再比较组内忙碌比例和请求数。提示只引导选组，复用前另行核对完整历史。取消一个请求只释放该路。各组独立维护前缀，多个请求共读同一篇长文时，单副本共享预填通常更划算。启动前设置 `AE_QWEN_REPLICA_PREFILL=0` 可复查旧的分配顺序。

Flash 的单路 RT 支持[提前验证与全词表采样](flash.md#ahead)。`--flash-ahead` 只用于单流，双流改用 `--flash-duet`。关闭提前验证仍保留满足条件时的 GPU 采样。

如果有一张空闲的旧卡，能放下模型和独立上下文，可以让它单独跑一路。以下示例为四卡的 5＋2＋1 组合。卡号按本机 PCI 顺序，部署前先查 `ae devices` 并换成自己的可见卡号。显存按每张卡单独计，主机预算合计 72 GiB、锁页上限 1.5 GiB。服务器一次检查三组，全部符合才会并行加载。

```powershell
ae serve $weights --gpu 0 --vram-mib 45056 --gpu 3 --vram-mib 30720 `
  --gpu 2 --vram-mib 8192 --gpu 1 --vram-mib 31500 `
  --ram-mib 73728 --pinned-mib 1536 --cores 8 --parallel 8 --context 16384 `
  --sgemm --projection-cache-mib auto --mtp auto --lookup 7 --batch-verify `
  --replica 1:5:4096 --replica 2:2:2048 --replica 1:1:2048 --plan
```

若希望第一路早点完成，可以把前两组改成 `1:4:4096`、`2:3:2048`。工作台只有在引擎支持且所选设备、核数和独立上下文符合要求时才开放相应分组。卡序变化后请重新确认。

**验算额外陈述。** 在 `tools/review_batch.py` 的引擎参数之前加 `--audit-counts`，等计时结束后从 CI 日志重数失败和通过条数，核对答复中主动给出的成对数字。结果保存在 `review_counts`，不保存正文。未识别到成对数字记为 `omitted`。原任务只要求诊断和首例换算，通过这几项的报告仍可能含有错误陈述。

**值不值得多加载几份？** 将同一批输入、相同到达方式下的多份 `tools/review_batch.py` 记录传给下面的离线工具。它会先筛掉未通过的任务组和违反等待上限的方案，再算出每种部署在服务存活期间处理多少批最省时间。跨模型、精度、上下文、题目或到达策略的记录不能混用。

```powershell
python tools/review_frontier.py single.json pair.json triple.json --max-ttft-ms 2000 --first-request-ms 6000
```

`max-ttft-ms` 限制每个人从发送到首字的时间。`first-request-ms` 限制最早到达的请求何时写完。还可限制卡数、正文间隔 P95 和最长停顿。输出 `waves` 是按「加载一次 + N 批各自的整组耗时」算出的整数区间，两案等速时区间会重叠。该估算适合独立工作批次，忽略跨批缓存和请求间空闲。用不同到达分布的实测来复核，尤其要留意新到的一路落在哪张卡上。

<a id="project-drafts"></a>

### 让同一项目的已完成答复提供草稿

适合批量生成结构相近的文本和 JSON。该功能默认关闭。只有显式启用的单路 Qwen4 服务接收项目头，要求原精度、开启 MTP 与查找、关闭普通前缀缓存。服务会从 RAM 预算中预留 16 MiB。可以查 `/v1/models` 中的 `project_draft` 确认。

```powershell
ae serve $weights --gpu 0 --parallel 1 --context 16384 --no-prefix-cache `
  --sgemm --mtp auto --lookup 15 --matmul strict --experimental-project-draft
```

1. 参与的 `POST /v1/chat/completions` 逐笔带上 `X-AE-Draft-Project: my-project`，项目名区分大小写，允许 1–64 个英文字母、数字、点、下划线和连字符。用纯文本、`reasoning_effort="off"`、温度 0 或 `top_k=1`。带项目头时不接受工具、思考记录、图片、显式 `store`（包括 false）、Responses 和计数请求。不发送项目头的普通问答不读写该索引。
2. 同一账号的所有项目合计只在内存保留最近四份符合条件的答复。服务端自然停止、无控制 token 且可见纯文本至少 12 个 token 才会收录，每份取末尾至多 4,096 个。检索只使用本轮已确认的后缀，不把历史放进提示。草稿全部经主模型逐词验证。在 `GET /v1/requests` 返回的 `recent[].project_draft` 中核对来源、提议和采纳数。**共用 API key 即共用身份**，请给不同用户分配不同的命名凭据。
3. 向 `POST /v1/project-draft/clear` 发送相同的授权和项目头，即可清空该账号的这一项目。清除前已开始的一轮检索或验证可以结束。后续轮次不再读取旧索引，清除时仍在途的请求也不会回写。卸载模型时清空所有项目。若更在意长文历史复用，请关掉项目草稿，保留普通 KV 缓存。
