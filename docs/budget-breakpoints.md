# 离线显存预算断点扫描

`tools/budget_breakpoints.py` 只读取**已经成功获得**的 `ae serve --plan` JSON，
按有效显存预算排序，列出相邻观测点之间的驻留专家层数、专家槽位、MTP、
预填窗口、KV 表示（包含各类层数和保护前缀）、矩阵与编码策略等变化。
还会比较文档检查点、解码额外槽位、CPU 专家槽位、投影缓存和权重放置。
旧版计划统一缺少的字段会跳过，只有部分观测点缺失时拒绝比较，避免将缺失当成零。
不启动引擎、不探测硬件、不下载权重，也不改动原生规划。

## 采集与对照口径

M5by 起，Qwen4 单卡计划直接输出本次可用的 `effective_vram_bytes` 和
`effective_ram_bytes`。采集这类计划时，下面的元数据可以省去这两项。
若同时提供，扫描器会核对数值。旧报告仍须附带实测预算。

原生计划的 `vram_bytes` 是规划分配量，**不是显存预算**。
实际 GPU 预算取 `min(请求上限, max(当时可用显存 - 每卡保留量, 0))`
（见 `src/planner/inspect.cpp` 的 `gpu_budget`）。
单凭原生计划也不能识别物理机器、完整权重或构建版本：
`stages[].gpu` 只是本次枚举序号，`model_id` 也不是权重身份。
因此本工具不猜测这些信息，要求操作者在采集时记录相应元数据。
无法确认有效预算（比如只知道事先请求的 MiB，而不知规划时上限是否被
可用显存压低）、同一机器/卡、同一权重或其它固定条件的计划，不用于扫描。

第一版限定**单张 GPU、无 helper、无双流、无副本拓扑**，其它预算维度
保持不变。暂不支持会额外预留主存的 `--vision-reader` 和
`--experimental-project-draft`。使用相同的完整显式参数（除了 `--vram-mib`）、相同引擎及
权重、相同物理卡与枚举、相同驱动/环境/本机调优状态。举例：在此前已获准
的本机实验窗口中，用户可预先记录这样的请求，按需要改变 `--vram-mib` 一项：

```sh
ae serve WEIGHTS --gpu 0 --vram-mib 8192 --reserve-mib 512 --ram-mib 8192 --pinned-mib 128 --disk-mib 0 --cores 4 --context 8192 --parallel 1 --max-tokens 1024 --matmul boost --mtp auto --lookup 7 --plan
```

将 stderr 中完整的一行原生计划 JSON 单独保存为文件。每个观测点另存一份
元数据 JSON，例如 `8g.point.json`。下面是**合成的格式示例**，
数值与标签不代表任何实测设备，故不能直接当成真实验证：

```json
{
  "format": "ae.budget-point/1",
  "identity": {
    "host": "local-host-a",
    "device": "local-card-a",
    "engine": "local-build-a",
    "weights": "local-weight-snapshot-a",
    "settings": "local-environment-and-profile-a"
  },
  "fixed_args": ["--gpu", "0", "--reserve-mib", "512", "--ram-mib", "8192", "--pinned-mib", "128",
                 "--disk-mib", "0", "--cores", "4", "--context", "8192", "--parallel", "1",
                 "--max-tokens", "1024", "--matmul", "boost", "--mtp", "auto", "--lookup", "7"],
  "requested_vram_mib": 8192,
  "effective_vram_bytes": 8589934592,
  "effective_ram_bytes": 8589934592,
  "plan": "8g.native.json"
}
```

- `identity` 中的值是操作者记录的非空不透明标签，每个标签必须唯一对应
  本次已确认的物理机器/卡、精确构建、精确权重集合及固定环境（包括本机调优、
  校准状态和影响规划的环境变量）。可以用本机保存的文件摘要或快照标识，
  不需要将真实设备 UUID、路径或身份写入报告。工具只比较标签，不验证其来源。
- `fixed_args` 记录传给原生 `serve` 的原参数顺序，省略程序名、`serve`、
  权重路径、`--plan` 和唯一一对 `--vram-mib N`；保留所有其它选项。
  示例所列的 GPU、RAM、锁页、保留量、磁盘、CPU、上下文、并发及输出上限
  必须明确记录，不推断默认值。请求政策（如 `--mtp auto`）也必须固定，
  允许原生规划在不同预算下选择不同实际值。字符串选项向量不同即拒绝对照。
- `requested_vram_mib` 是请求上限；`effective_vram_bytes` 是经过可用显存及保留量
  约束后，操作者明确确认的真实规划预算，单位是字节。若能确认采集时请求上限
  未被压低，等于请求 MiB × 1048576；否则记录当时确定的有效预算。
  `effective_ram_bytes` 同理记录采集时 `min(请求 RAM 上限, 可用 RAM)`。
  不应拿采集前后不确定的余量冒充规划时的有效值。未知就不要比较。
- `plan` 可为完整的原生 JSON 对象，也可为该 JSON 文件的路径（相对于元数据文件）。
  文件只接受单个 JSON 对象，不读取完整混合日志。保留元数据、原始计划和路径在本机。
  程序核对实际规划中的模型、GPU ordinal/SM（若有上报）、层范围、上下文/并发、
  分配显存、峰值主存/锁页等，不以同名模型或相同显卡型号作为同一机器/权重的证明。
  这里的峰值主存/锁页只是原生上报字段与预算的一致性检查，不是真实运行时测量；
  例如 Flash/Bonsai 计划的 `peak_host_bytes` 可为零，不代表实际无需主存。
  当前未上报 SM 的计划将其标为未知，仍要求操作者确认物理卡身份。

## 读取已保存的计划

```sh
python tools/budget_breakpoints.py 8g.point.json 8256.point.json 8448.point.json
python tools/budget_breakpoints.py --table 8g.point.json 8256.point.json 8448.point.json
```

默认返回 JSON：`observations` 是所有预算点（按实际有效预算排序，含请求上限、
规划分配、有效预算余量和样本数）；`transitions` 只保留所跟踪字段有变化的
相邻观测区间，含前后预算、实际预算增量、规划分配变化及字段前后值。
`--table` 提供 TSV 视图。输出不复制本机身份标签、完整参数或日志路径。
相同有效预算且原生计划完全一致的重复点折叠并计数；同一预算的不一致计划、
混入任何其它身份或固定参数、有冲突的资源账本及不足两个不同有效预算的输入
均拒绝输出，需先独立整理数据。单点读取、解析或校验失败时，错误提示给出
命令行中从 1 开始的输入序号；跨点冲突同时给出原参考点的序号，不显示本机路径。

相邻两点的变化只能说明**记录了两个不同的规划结果**，不能推出中间的精确
最小显存门槛、单调性、推理性能或真实运行时是否成功。若需缩小疑似跳变区间，
先在同一组已批准的资源限制下取得更多规划点；工具本身不会进行试探或扩大预算。
