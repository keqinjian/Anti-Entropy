# 自然任务与质量复测

[预览](preview.md) · [计量规则](evaluation.md) · [固定工作量](compare.md)

各项测试都启动独立的本机 `ae serve`，使用临时密钥测量 HTTP 流式响应。默认贪心、关闭思考、保留自然停止。重放材料来自仓库和固定种子生成的工单，不读取 DSH 账户或历史，也不执行模型请求的工具和代码。它们模拟 DSH 的交互形态，绕过实际的控制台、网关和外部工具。

## 如何复测

以下命令从逆熵仓库根目录运行。将权重和程序替换为本机路径。需要 Python 3.10+ 和可用的 CUDA 运行库。M5s 的测试材料固定到 M5r 末次整理时的仓库版本。若没有该 Git 历史，去掉两组命令中相同的 `--source-rev f690ce3`，在同一源码副本重新建立基线。

```powershell
$run = @('--ae','out/cuda/ae.exe','--weights','D:\Qwen4\weights','--gpu','0',
         '--parallel','4','--context','16384','--cores','4','--ram-mib','24576',
         '--pinned-mib','512','--goal','balanced','--sgemm','--source-rev','f690ce3')
python tools/workflow_bench.py @run --out out/bench/base.json
python tools/workflow_bench.py @run --solo --baseline out/bench/base.json --out out/bench/solo.json
python tools/quality_gate.py @run --out out/bench/quality.json

python tools/workflow_bench.py @run --matmul fast --baseline out/bench/base.json --out out/bench/fast.json
python tools/quality_gate.py @run --matmul fast --baseline out/bench/quality.json --out out/bench/quality-fast.json
```

可以将 `fast` 换成 `compensated`。不同矩阵计算档位会标记 `same_numeric_contract=false`，分别比较能力和体验。单独验证调度收益时固定矩阵档位、显卡、上下文、CPU 和并发容量。给多张卡时，把第二个及以后的 `--gpu` 放在命令末尾的 `--` 之后。

<a id="session"></a>

## 五步连续任务

[session_bench.py](../tools/session_bench.py) 保留完整对话。读源码后调用工具，350 ms 后回填 CI 报告，生成审查，220 ms 后要求给出补丁，接着核算两批日志。整段计入 HTTP、生成、排队、状态交接和两次等待。第一步首响应指流式工具调用的首个有效增量。程序启动另计。断流、截断、漏调工具、格式错误、算错、账目不平或队列未排空都会让验收失败。

本机 Qwen4 历史统计中，有命中的请求输入中位数约 3.1 万，新增量 P50 / P75 / P90 为 326 / 1,126 / 3,483。统计含内部测试，只取用量字段。下列任务覆盖初读、约千 token 增量、几十到几千 token 的追加和长回答。它们使用固定公开材料，便于在不同机器上对照。

```powershell
$weights = 'D:/Qwen4/weights'
$run = @('--ae','out/cuda/ae.exe','--weights',$weights,'--gpu','0','--parallel','1',
         '--cores','4','--ram-mib','24576','--pinned-mib','512','--goal','balanced',
         '--matmul','strict','--sgemm','--projection-cache-mib','auto','--source-rev','f690ce3')
$pair = @('--prefill-helper','--vram-mib','44032','--','--gpu','3','--vram-mib','28672')
python tools/session_bench.py @run --case 19 --window 4096 --out out/bench/base32.json
python tools/session_bench.py @run --case 19 --window 2048 --split 14 --baseline out/bench/base32.json --export-turn review --out out/bench/pair32.json @pair
python tools/session_bench.py @run --case 47 --extra --window 4096 --out out/bench/base104.json
python tools/session_bench.py @run --case 47 --extra --window 4096 --baseline out/bench/base104.json --out out/bench/pair104.json @pair
# 离线重算，无需模型和 GPU
python tools/session_bench.py --analyze out/bench/pair104.json --baseline out/bench/base104.json
```

第二张卡的参数最后传入。这里主卡为 4090，辅卡为 4080 SUPER。两次对照分别使用 49,152 和 131,072 上下文。每项为一次完整实测，五步全部通过，单卡与相应辅助方案输入输出摘要和长度逐步相同。第一对同时调整窗口与设备。第二对保持窗口一致。变更配置和基线文件摘要随新报告保存。

| 输入与配置 | 计划显存合计 GiB | 启动 s | 首响应 s | 初读 tok/s | 工具回填 tok/s | 审查解码 tok/s | 完成 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 31,926 · 单卡 | 38.07 | 8.34 | 7.011 | 4582 | 4290 | 242 | 13.192 |
| 31,926 · 辅助 14 层 | 51.04 | 8.76 | 5.153 | 6260 | 4286 | 242 | 11.288 |
| 103,670 · 单卡 | 41.66 | 8.49 | 23.255 | 4474 | 4045 | 256 | 29.365 |
| 103,670 · 辅助 16 层 | 58.38 | 9.11 | 18.037 | 5770 | 4108 | 257 | 24.101 |

这两组分别节省 14.4% 和 17.9% 的热服务时间。初读后只交接一次，分别传输 409 和 1,696 MiB，用时 40.1 和 151.8 ms。原来按顺序装载，第一组多花 2.07 秒，抵消了整次收益。使用并行装载后，含启动总耗时分别从 21.53 降至 20.05 秒，从 37.86 降至 33.21 秒。未清空操作系统文件缓存。

固定单卡评估版本变化时，复用同一组参数，仅替换程序路径。比较字段 `comparable` 检查任务完成、数值档和五步转录一致性。设备预算、窗口及硬件仍需核对。

手动基准与 Bunny 共用计量规则。离线分析会从逐笔日志重算 `metrics`。初读必须没有缓存。后四步允许至多一个尚未提交的末尾 token。增量预填按四次新增输入总量除以预填总秒数，解码按各次输出扣除首 token 后的总量除以解码总秒数。`text_ms` 从发出请求算到审查正文首次出现，含工具等待。`max_text_gap_ms` 是四笔正文响应中最长的可见增量间隔。合计缓存命中会重复计算每轮都读到的上下文。

| 输入与配置 | 正文首次出现 s | 四次增量 tok/s | 整段解码 tok/s | 正文最大间隔 ms |
|---|---:|---:|---:|---:|
| 31,926 · 单卡 | 7.737 | 4253 | 239.4 | 20.61 |
| 31,926 · 辅助 14 层 | 5.899 | 4234 | 240.3 | 20.30 |
| 103,670 · 单卡 | 24.032 | 4005 | 251.3 | 20.44 |
| 103,670 · 辅助 16 层 | 18.790 | 4075 | 252.6 | 19.77 |

### 从慢请求回到算子

`--export-turn review` 把基准里这一笔完整的请求写入本地报告。启用 HTTP 和 CUDA 构建后，按[算子基准](matrix.md#opbench)准备程序。读取缓存计数和实测分块，选择第一个新增块。用 `--tile 1` 选择第二块，窗口索引从 0 开始。

```powershell
$probe = @('--bench','out/cuda/ae_opbench.exe','--weights',$weights,'--layers','6','15','38',
           '--mode','compensated','--rounds','7','--decode-history','--session','out/bench/pair32.json')
python tools/bench_ops.py @probe --out out/bench/ops.json
# 换构建后复用同一份导出的请求
python tools/bench_ops.py @probe --baseline out/bench/ops.json --out out/bench/updated.json
```

单卡严格参考路径提供真实激活和路由，候选只写私有输出。默认将历史内容一次预填。加 `--decode-history` 可逐轮重生成，核对前缀命中、已提交 token 和投机提议、接受、批次总数。要求单路严格档、历史连续命中。计时只包围目标算子，原服务的多卡调度和解码图不参加计时。

实例中，31,957 个缓存 token 来自 31,926 初读与 31 个已提交的生成 token。之后工具回填 1,078 个。逐轮解码与整段预填在第 6、38 层得到不同的路由指纹。两种回放必须分组比较。重建逐轮历史后换用最终构建和新服务记录，42 条算子数据的参考值和路由全部匹配。逐轮回放的第 6、15、38 层，三段 INT8 的门升投影中位数均值从 1.288 降到 0.944 ms，下投影从 0.702 降到 0.499 ms。整模数值判据另见[误差诊断](matrix.md#matrix-gate)。

### 首窗和后续预填耗时

用 [prefill_profile.py](../tools/prefill_profile.py) 读取单次 `ae run` 的[分层计时日志](compare.md#prefill-cost)。可用 `--sm 0:89` 标注设备，并为其它 GPU 重复该参数。例中两份日志均有两个 4096 行窗口。

```powershell
python tools/prefill_profile.py out/m5r/d6c.log --baseline out/m5r/d6.log --sm 0:89 --out out/bench/layers.json
```

`first` 统计首窗，`later` 取后续完整窗均值，尾窗行数单列。每张卡分别给出 GDN、QSA 和十段事件耗时。多卡工作可重叠，整次首字和吞吐取原日志的 `ttft_ms` 和 `prefill_tps`。`remove_x` 假设某组成本归零、其它不变，计算该卡层内耗时的理论加速上限。窗口、尾长和分层位置一致时，`delta_ms` 为本次减基线。两次都用 `--trace-input` 记录公开输入时会核对 token 摘要，不同则省略差值。未记录时 `same_input` 为 `null`。

跨工具核对输入时，用 `input_ids_sha256` 和 `prompt_tokens`。分层计时与[引擎对照](compare.md)都按顺序将十进制 ID 用英文逗号连接，对不带空格和换行的 ASCII 字节计算 SHA-256。分层报告保留旧的 `input_sha256` 供历史 JSON 数组摘要核对。会话报告中的 `requests.*.input_sha256` 则对应规范化请求体，供算子回放使用。题组摘要 `scenario_sha256` 和输出正文摘要 `visible_sha256` 也各自独立。

<a id="m5t-session"></a>

## M5t · 先测主副卡的工作量，再选择分层

在同一台机器复用上文第 19、47 题。4090 单卡或增加 4080 SUPER，严格计算，4 核，4096 窗，主卡常驻，开启投影缓存和自动草稿。五行使用同一份 `ae-meter.exe`。每行一次，逐题检查五步的输入、输出、缓存、请求账本与排空。31,926 初读题生成 990 个 token，103,670 初读题生成 995 个。同题五步的请求与回答摘要、输入与输出 token 数均一致。

| 初读与设备 | 计划显存合计 GiB | 初读 tok/s | 初读首响应 s | 等到审查正文 s | 四步增量 tok/s | 整段解码 tok/s | 完成 s | 含启动 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 103,670 · 单卡 | 41.66 | 4863 | 21.39 | 22.14 | 4418 | 252.6 | 27.37 | 35.44 |
| 同题 · 辅助 16 层 | 58.32 | 6159 | 16.90 | 17.63 | 4387 | 251.9 | 22.88 | 31.92 |
| 同题 · 辅助 14 层 | 56.16 | 6929 | 15.06 | 15.79 | 4390 | 252.0 | 21.07 | 29.97 |
| 31,926 · 单卡 | 38.07 | 4795 | 6.72 | 7.46 | 4434 | 226.9 | 13.00 | 22.81 |
| 同题 · 辅助 14 层 | 51.57 | 6297 | 5.13 | 5.86 | 4443 | 239.1 | 11.20 | 19.87 |

**怎样得到 14 层。** 先用 16 层记录两端实际运行时间。交给 [Bunny](../tools/bunny_service.py) 的 `balanced_prefix`，使用 `prefill-aligned` 固定窗口，仅调整层数。按 16.20 秒 ÷ 16 与 12.85 秒 ÷ 26 估算两端的单层成本，包含主卡 MTP 等效两层，求两端平衡点得到 14。实测变成 14.20 与 14.00 秒，两段重叠，故不能相加。状态交接从 1,696 降至 1,276 MiB。换另一份材料时保持 14 层，仍节省 13.9% 热任务时间。这里用的是调优器的估算函数，未激活个人策略。

**实际分派。** 103,670 输入的单卡和两种辅助方案的首轮 `qsa_interval_rows` 均为 706,560，后续四笔依次为 10,240、0、0、40,960。首轮中有 70,656 行进入 10 层 QSA 筛选。短题首轮为 0。31,926 会话的最后一笔追加计入 40,960 行。

复测沿用上面的单卡命令。辅助组固定 `--window 4096`，在命令末尾加 `--prefill-helper --split 16 --vram-mib 44032 -- --gpu 3 --vram-mib 28672`，再将 16 改为 14。输入摘要、设备次序和交接记录见 `out/m5t/{meter47,relay47,estimate47,meter19,estimate19}.json`。更多见五步时间轴。

<a id="daily"></a>

### 安装版的日常配置

将 [M5t 试用版](preview.md) 配成 4 路、每路最多 262,144、全服务共享 262,144 个 KV 位置。沿用第 19 题，**一次只运行一个会话**。4 核，主卡上限 44 GiB，主存 24 GiB，锁页 512 MiB。每组各一次，五步均通过，输入、回答摘要和生成数一致。速率单位 tok/s，用时单位秒。

| 计划 | 计划显存 GiB | 初读 | 首响应 | 增量 | 解码 | 五步 | 含启动 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4090 · balanced 默认 1024 窗 | 41.84 | 4534 | 7.10 | 4127 | 239.2 | 13.27 | 21.45 |
| 同卡 · 4096 窗和自动投影缓存 | 44.00 | 4746 | 6.79 | 4313 | 239.1 | 12.89 | 20.71 |
| 再加 4080 SUPER · 辅助 14 层 | 60.11 | 5790 | 5.55 | 4295 | 238.7 | 11.71 | 20.35 |

双卡相对默认单卡节省 11.7%，计入启动节省 5.2%。这笔有 8 个初读窗口，只有初读触发交接，约 409 MiB、37.8 ms。解码用主卡。常跑短任务时，优先保留单卡和剩余显存。显存接近额定上限的卡还要给 CUDA 和桌面留余量。

复现时把上面的 `$run` 换为下列公共参数，依次加上表中参数。先用 `ae devices` 核对设备，再用同一个工具逐组运行。两张卡的次序以本机 PCI 编号为准。

```powershell
$run = @('--ae','out/m5t/trial/bin/ae.exe','--weights',$weights,'--source-rev','f690ce3',
         '--gpu','0','--cores','4','--ram-mib','24576','--pinned-mib','512','--vram-mib','45056',
         '--context','262144','--kv-pool-tokens','262144','--parallel','4','--goal','balanced','--case','19')
$wide = @('--sgemm','--matmul','strict','--window','4096','--projection-cache-mib','auto')
$aux = @('--prefill-helper','--split','14','--','--gpu','3','--vram-mib','28672')
python tools/session_bench.py @run --out out/bench/user-day.json
python tools/session_bench.py @run @wide --baseline out/bench/user-day.json --out out/bench/user-wide.json
python tools/session_bench.py @run @wide --baseline out/bench/user-day.json --out out/bench/user-relay.json @aux
```

<a id="session-overlap"></a>

## 两个账号同时使用服务

[session_overlap.py](../tools/session_overlap.py) 保留五步任务中的读源码、审查和补丁。审查首字出现后，另一账号在第 40 ms 提交一份独立的 CI 报告和发布工单，提取三个校验码，收到回答再等 220 ms 追问报告中的运行号和首条预期值。原账号在第 160 和 310 ms 分别查询生产配置与显存预算。两条会话都回传各自实际生成的回答。

```powershell
$run = @('--ae','out/cuda/ae.exe','--weights','D:/Qwen4/weights','--gpu','0','--vram-mib','44032',
         '--parallel','4','--context','40960','--kv-pool-tokens','65536','--window','2048',
         '--cores','4','--ram-mib','24576','--pinned-mib','512','--goal','balanced','--sgemm',
         '--matmul','strict','--projection-cache-mib','auto','--source-rev','f690ce3','--case','19')
python tools/session_overlap.py @run --out out/bench/mixed-base.json
$pair = @('--prefill-helper','--split','14','--','--gpu','3','--vram-mib','28672')
python tools/session_overlap.py @run --baseline out/bench/mixed-base.json --out out/bench/mixed-pair.json @pair
```

`metrics.total_ms` 从初读发出计至七笔任务全部结束，包含工具和追问间隔。`ttft_ms` 逐笔记录首个有效流式增量。`text_ms` 计至审查首字。`review_gap_ms` 和 `review_p95_gap_ms` 记录相邻正文增量的最大与 P95 间隔。`review_overlap_ms` 取三笔在途请求与审查首末正文之间的交集，单位毫秒。

计时结束后用第二个账号重发同一条预算题，要求零命中且答案一致。两个账号分别按请求 ID 核对用量和队列。续问允许上一轮末尾一个 token 未写入缓存。启用辅助卡时，检查达到门槛的两次初读是否交接状态，短题和续问应留在主卡。验收失败或对照不可比时退出 2。仅在两组严格档任务都通过，路数、上下文、共享池容量以及逐笔输入输出摘要与长度一致时报告提速。

Qwen4 可显式用 `--history-repair 256`。关闭思考的纯文本回答自然结束后，若模型分词与客户端回传文本重新分词不同，引擎从最近的可恢复点重算尾部。超出预算就留给下一轮正常处理。重算计入本轮完成耗时，在 `history_recomputed` 和 `history_repair_ms` 可查。此项默认关闭，适合相邻多轮且优先降低下轮首字等待的服务。

`--json-object` 让两笔要求返回配置对象的请求使用 API 的 JSON 模式。对照双方应同时开启，原始自然回答另测。

## 六笔服务调用

| 请求 | 触发时刻 | 判分 |
|---|---|---|
| inspect | 服务就绪后读四个真实 Python 文件和一个有错的函数 | 函数名、运行编号和调用数准确 |
| review | 工具调用结束后 350 ms 回填合成的 CI 报告 | 包含运行号、首条失败样例的正确数值、变量名和修复、测试要点 |
| archive | 审查开始流出可见内容后 40 ms | 长文中三条工单校验码按提问顺序组成 JSON 数组 |
| config、budget | 同一时刻起分别延后 160、310 ms | 两个独立任务分别只答一个正确数字 |
| patch | 审查自然完成 220 ms 后追问，沿用本次实际生成的回答 | 仅解析 JSON 中的算术表达式，按白名单逐节点计算，核对三组未命中与部分命中样例 |

`--solo` 保留相同资源，把另三笔请求顺延到主任务之后串行发出，便于量化读长文带来的停顿。切换 `--case` 可以更换 CI 数据和工单。试跑前确定用哪些编号，所有版本都跑同一组。改变实际生成内容会改变后续输入，`comparison.input_match` 列出请求内容一致的项目，工具调用的随机句柄不参与比较。

- `summary.task_ms` 为主线完成时间，`workflow_ms` 为全部请求的墙钟跨度，均保留工具与追问间隔。服务启动时间单列为 `startup_s`。
- `requests.*.first_ms` 计请求发出至首个非空正文或首个工具增量。完整工具调用用时看 `inspect_ms`。停顿来自客户端相邻可见 SSE 增量，增量数不能当作 token 数。并发峰值按客户端同时在途请求计。
- 每笔 `engine` 保留服务端排队、调度等待、历史命中、预填和解码。预填分子仅含未缓存输入，计时包含调度等待。`archive_wait_ms` 是整笔归档任务的调度等待。总吞吐含模型计量的全部输出，合格请求的输出另列。
- 缺失、截断、判错或账目异常时保留失败并退出 2。仅当两份报告均全部通过才给耗时变化。审查文字按关键事实核对，不评价文风或推理全过程。

## 十六题质量检查

`quality_gate.py` 报告里的 `prefill_expert_coverage` 按实际命中算子统计任务数、通过数与专家行数。长输入若收尾切换 FP32，会同时计入两类。小题全走 FP32 时，即使指定补偿档也未测到补偿算子。`reasoning_tokens` 单列共享输出预算中的思考消耗。

`quality_gate.py` 按代码行为、组合逻辑、长文定位与工具交互各四题串行执行。题目包含 LRU 到期、SSE 边界、依赖顺序、负数窗口、带容量约束的调度、精确计费、历史计划、乱序修订、权限覆盖和并行工具参数。答案按 JSON 类型与值核对，拒绝重复键和多余说明。并行工具允许乱序。

可用 `--effort low --max-tokens 2048` 另立思考档对照。两侧须使用相同预算。每题留下期望值、可解析的结构化答案、计时、终止原因与摘要。格式错误、长度截断、接口故障、没有可见输出和疑似重复单列，分母始终是 16。退出 2 表示传输或对账错误，正常退出也要看 `summary.passed` 和 `comparison.lost`。新增失分和挽回的题不能互相抵消。该套件用于发现回归，大范围质量结论还需全词表对照和独立任务集。

两套报告均保留程序完整 SHA-256 与每个 GGUF 分片首、中、尾的抽样摘要。速度和质量复测应同时保存 Git 版本、GPU 顺序、驱动版本及实际资源限制。
