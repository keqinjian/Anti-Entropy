# Qwen4 CPU 研发试跑（尚未实模验收）

这是一个**显式构建的研究工具**，不是 `ae run --cpu` 的新增模型，也不是
安装包、HTTP 或 Studio 入口。真实 Qwen4 35B 权重整模生成、与 CUDA 的数值
对照、跨系统稳定性和性能尚未验收。合成夹具只验证了其组成部分和状态编排。
请勿将它用于用户默认部署。无需下载权重；只使用本地已有的原始 GGUF 分片。

先构建独立目标：

```sh
cmake -S . -B out/cpu -DAE_CUDA=OFF -DAE_SERVER=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build out/cpu --config Release --target ae_cpu_qwen_trial
```

先运行仅元数据计划（不会装载权重/词表、分配模型执行内存或启动工作线程）。
下面数值只是示例的授权上限，**不是实测所需内存或速度**；按本机允许的资源调整：

```sh
out/cpu/ae_cpu_qwen_trial /path/to/weights --cores 4 --ram-mib 8192 --context 2048 --window 16 --max-tokens 64 --core fit --experts fit --plan
```

计划显示原码权重体积、状态/工作区/预留、预计 RAM 上限、是否保留 packed
核心/路由专家、流式原码体积和 GDN 候选。仅计划成功不证明权重可用、整模生成正确或
已测得可用内存。若决定进行实卡无关的 CPU 研究，选择明确的小输入与输出：

```sh
out/cpu/ae_cpu_qwen_trial /path/to/weights --cores 4 --ram-mib 8192 --context 512 --window 16 --max-tokens 8 --core stream --experts stream --staging-mib 8 --prompt "请只回答数字：2+3等于几？" --output-ids
out/cpu/ae_cpu_qwen_trial /path/to/weights --cores 4 --ram-mib 8192 --context 512 --window 16 --max-tokens 8 --core fit --experts fit --tokens 123,456 --output-ids
out/cpu/ae_cpu_qwen_trial /path/to/weights --cores 4 --ram-mib 8192 --context 8192 --window 16 --max-tokens 32 --input-mib 2 --prompt-file /path/to/article.txt
```

Windows 使用对应构建目录下的 `ae_cpu_qwen_trial.exe`。目录含空格时用引号。
`--prompt` 默认使用模型 chat template；`--plain` 仅用于不加模板的普通文本。
`--tokens` 直接使用所给的原始词元 ID，绝不重新分词，示例 ID 不代表上面文本。
长输入使用 `--prompt-file PATH`，同样支持 `--plain`，不与其它输入形式混用。
按 UTF-8 原始字节读取常规文件，读取前检查文件大小并限制实际读取长度。
固定词元长序列（尤其 Windows 命令行长度不足时）使用 `--tokens-file PATH`。
文件为十进制 ID 的逗号分隔文本，例如 `123,456,789`。允许数字两侧空格、
Tab、LF/CRLF；不允许空项、尾逗号、不带逗号的换行分隔、BOM、负数或溢出。
它与 `--tokens` 完全一样使用原始 ID，不重分词、不开启 chat template，
不能与 `--plain` 混用。两个文件入口均受 `--input-mib` 限制，
四种输入形式必须四选一，并为生成预留上下文空间。

同一合成词元序列的 CPU/GPU 数值验收示例：

```sh
out/cpu/ae_cpu_qwen_trial /path/to/weights --cores 4 --ram-mib 8192 --context 8192 --window 16 --max-tokens 32 --tokens-file /path/to/synthetic-ids.txt --input-ids --trace --output-ids
```

- `--input-ids`：实际送入模型的 ID，以 `{"input_ids":[...]}` 单行 JSON 写 stderr。
  仅显式启用，可确认模板、分词及固定输入是否一致。
- `--trace`：实际采样后以 `{"token":N,"top_logprobs":[[id,logp],...]}`
  单行 JSON 写 stderr，与现有 `ae run --trace` 样本格式相同。
  返回最多五个有效词元，按原始 logit 降序（并列按 ID 升序），logp 分母是
  全词表有限 logit 的稳定 softmax，不是前五个的归一化。它不改变采样配置、
  logits 或所选词元。不隐式记录输入 ID；如需输入核对请同时开启 `--input-ids`。
- `--output-ids`：原有完成报告中的 sampled ID。三项开关均默认关闭。
  数值验收只使用公开/合成输入，词元 ID 同样可以还原文本，请勿上传私有语料或日志。
  开启输入或采样 trace 会增加计时开销；结果标记 `timing_comparable:false`，
  速度字段置 null，原始毫秒数保留作调试，不用于性能比较。速度测试须另跑无 trace 的同输入。


- `--core` 和 `--experts` 分别控制 packed 核心与路由专家是否保留。
  `stream` 不保留；`fit` 仅在预算容许时保留；`resident` 明确要求保留，
  否则拒绝。显式 `resident` 优先计入预算，再依次尝试可选的核心和整组路由
  专家驻留。无法保留整组时流式读取，不自动部分驻留，两者共用总 RAM 预算。
  PLE 与 token embedding 表仍按原始文件读取。
- `--cores` 和 `--ram-mib` 是必填授权，运行会检查可用物理核/主存。
  `--staging-mib` 是原码 stripe 上限，不是后端额外免费内存。不会静默扩大预算。
  `--input-mib` 是原始文本字节上限（默认 1 MiB，不超过 INT_MAX/2 字节）；
  计划会按该额度的 128 倍保守预留分词相关内存。输入文件大小和词元上下文预算
  独立检查，不会静默截短。
- `--gqa scalar|shared4|shared8` 默认标量，后两者借用同一会话线程池，
  按活跃头块数与最大可见历史计入工作区，先于可选权重驻留计价。
  保持标量 FP32 累加次序；不支持 AVX2/FMA 或预算不足时拒绝，
  可显式重新选择 `scalar`，不隐式改变执行方式。仅供实验。
- `--gdn-simd` 选择当前宿主可用的 AVX2/FMA 候选，不支持时使用标量。
  这不是 GPU 逐位等价或整模性能保证。
- 默认确定性 greedy，单路文本，FP32 状态；不支持工具、视觉、并发、投机、
  跨请求缓存、GPU 或 HTTP。Ctrl-C 在可取消边界退出并丢弃私有未完成状态。

计划 JSON 写标准输出；生成文字写标准输出，计划与完成 JSON 写 stderr。
`load_ms` 仅表示运行时构造/装载（不含此前模型目录/元数据扫描）。
`prefill_ms`、`ttft_ms`、`decode_ms` 使用运行器实际计时；
`request_file_bytes` 和 `request_resident_bytes` 是本请求读取的逻辑字节，
不含初始 resident core/expert 装载，也不等于 SSD/DRAM 的物理流量。
取消、失败、单词元短流不能当作可比赛的速度。输出 ID 仅显式请求时出现在
完成 JSON，包含采样的终止词元（如果有）。正常报告不写输入文本或本机模型目录；
`--input-ids` 和 `--trace` 仅按上述显式约定记录 ID/概率。

离线 CLI 验收（不下载/读取模型）：

```sh
AE_CPU_QWEN_TRIAL="$PWD/out/cpu/ae_cpu_qwen_trial" python -m unittest discover -s tests -p test_cpu_qwen_trial.py
```
