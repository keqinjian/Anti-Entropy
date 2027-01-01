# 在本机核对 Qwen4 的推荐配置

准备同一版的 `ae`、`ae_calibrate` 和本地 Qwen4 35B A3B GGUF。UD-Q6_K_XL 和 UD-IQ3_XXS 均可本地测速，按实际张量布局标注和分组。观测站标准跑分只接受校验通过的官方 UD-Q6_K_XL。先让目标卡空闲。在仓库根目录运行，示例给一张 16 GiB 显卡分别划出 12 和 14 GiB。

```powershell
python tools/field_bench.py run --ae bin/ae.exe --weights D:/Models/Qwen4 --gpu 0 --vram-mib 12288 14336 --against none --out out/field
python tools/field_bench.py report out/field
```

每档使用独立进程，串行回放三次代码审查和三次追问。标定与推荐沿用 Studio，优先选择速度方案，无法预览时选均衡方案。固定单路、16K 上下文、贪心、关闭思考。工具使用临时配置，不影响 Studio 已保存的方案。每次选一个新输出目录，逐份保存计时、预算、配置和内容摘要。

资源上限沿用 Studio 默认值，可显式传 `--cores`、`--ram-mib`、`--pinned-mib` 和显存预留 `--reserve-mib`。锁页内存计入主存上限。

- `--against none` 每档只测推荐方案。省略此参数时，每档再试一个同精度对照。优先换回基线布局并撤下关联的 CPU 专家协助，已经使用基线时切换 MTP。
- `--against baseline`、`mtp0`、`mtp2` 可指定对照。相同设置跳过。留意报告中的实际显存上限，桌面预留会减少可用空间。
- `best measured` 要求同一轮、同一张卡、同一份权重和程序，精度、主存和 CPU 上限一致，六笔输入、缓存长度、输出均匹配且未截断。较小显存预算也可入选。百分比是推荐方案比实测最快方案多用的时间。回答变化时，`fresh` 仍可单独对照三次相同输入的预填速度。只有一次有效测量时不计算差距。
- `previous budget` 对比上一档推荐值。耗时为正表示变慢，速度为正表示变快。回答变化时单列生成长度和解码速率各自贡献的秒数，按两组实测每步耗时的均值拆分。第七题单独判分。专家搬运量取引擎解码阶段的逻辑字节数。
- 开启投机时，可对照草稿接受率、每批解码步数、时间和专家搬运量。每批数值用整段解码数据除以验证批数，包含修复、回退和等待。

`report` 支持离线读取 [preview_bench](../tools/preview_bench.py) 和 [compare_qwen](../tools/compare_qwen.py) 的计时报告。旧配方只有完整参数摘要吻合才显示显存上限。用 `python tools/field_bench.py report --pair before.json after.json` 可拆解两次六轮实测的时间变化，适合核对升级前后或不同精度的表现。

在同一张卡上比较两种量化，运行 `python tools/field_bench.py report --cross-quant q6.json iq3.json`。先看首轮预填，再看生成长度、每批验证耗时和草稿接受率各自影响了多少时间。追问会继承上一轮回答，工具会标出实际变化的历史。

跨引擎长读对照可以直接复用 Studio 下载的 GGUF 目录。将 `--data` 指向单一量化的两份分片，`--prompt-file` 传入本地 UTF-8 文件。每个引擎读两次相同输入，关闭提示缓存。报告区分首轮与复读、精度和草稿设置。Strata 或原始 ID 回放仍需带转换文件的目录。

```powershell
python tools/compare_qwen.py --ae bin/ae.exe --llama D:/llama/llama-server.exe --only boost-mtp boost llama --data D:/Models/Qwen4-35B-A3B-UD-IQ3_XXS --prompt-file prompt.txt --gpu 0 --vram-mib 22528 --out out/compare.json
```

固定配方可用 `preview_bench.py --recipe` 复现。比较 `q4-mapped-12` 和 `q4-boost-mapped-12` 时，只有矩阵计算档不同。同组还有 7 和 24 GiB 两档，三档均需 32 GiB 主存预算，含 26 GiB 锁页额度。要复现 Q6 与 IQ3 的等显存对照，用 `q4-boost-auto-11` 或 `q4-boost-auto-22` 跑 Q6，主存和锁页额度相同，草稿深度自动选择。

UD-IQ3_XXS 使用 `q4-iq3-boost-5`、`-7`、`-11`、`-15`、`-18`、`-22` 或 `-31`，末尾数字是显存预算（GiB）。预填窗口和 MTP 自动选择，常规锁页上限 128 MiB。主存宽裕时可对照 `q4-iq3-mapped-5`、`-7`、`-11`、`-15`，锁页上限分别为 13596、12288、8192、3072 MiB，关闭原文查找，用 GPU 直读压缩专家。两组配方都给引擎 24 GiB 主存。其余 `q4-*` 配方用于 UD-Q6_K_XL，启动前会检查实际量化布局。

### V100

| 卡容量 | 配方 | 显存上限 | 主存上限 | 执行方式 |
| --- | --- | ---: | ---: | --- |
| 16 GiB | `q4-v100-16` | 15 GiB | 32 GiB | 按需搬运，锁页上限 128 MiB |
| 16 GiB | `q4-v100-16-mapped` | 15 GiB | 32 GiB | GPU 直读主存，锁页上限 26 GiB |
| 32 GiB | `q4-v100-boost` | 31 GiB | 24 GiB | 专家全驻留，4,096 行预填，自动草稿 |

锁页包含在主存额度内。直读适合主存宽裕、希望缩短连续追问等待的工作站。先在 Studio 查可用量，系统和其它程序需要的内存应留在额度之外。卡上还有其它任务时，按实际余量降低上限。

跨引擎的首轮和热轮分列，HTTP 计首次可见文字，管道计首个 token。同一文件中相同的 `text` 或 `ids` 编号表示对应输出摘要一致。不同接口的摘要不能互比。详见[跨引擎复测](compare.md)。
