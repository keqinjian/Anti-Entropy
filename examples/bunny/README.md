# 仓外 C++ 搜索器

把此目录复制到自己的工程。程序从标准输入读一份 Bunny v2 的 `describe`，向标准输出写一份提案。它只需要 C++20 和已有的 `nlohmann/json.hpp`。进程退出后，计划、评分和激活仍由逆熵处理。

下面在 PowerShell 的逆熵源码目录运行。将 `$weights`、程序路径、硬件预算和头文件目录换成本机值。这里假设经常新增约 1,500 个 token，历史命中不计入。设为 0 时按 `interactive`、`prefill` 或 `decode` 分别取 1,024、4,096 或 512。

```powershell
$lab = Join-Path $HOME 'bunny-personal'
Copy-Item -Recurse examples/bunny $lab
cmake -S $lab -B "$lab/build" -G Ninja -DAE_JSON_INCLUDE="$PWD/.local/deps" -DBUNNY_NEW_TOKENS=1500
cmake --build "$lab/build"

$owner = @('--v2','--state',"$lab/state",'--ae','out/cuda/ae.exe','--weights',$weights,
           '--gpu',0,'--vram-mib',44032,'--ram-mib',24576,'--cores',4,'--seconds',30)
python tools/bunny.py describe @owner | & "$lab/build/propose.exe" interactive |
    Set-Content "$lab/proposal.json" -Encoding utf8
if ($LASTEXITCODE -eq 0) {
    python tools/bunny.py plan @owner --proposal "$lab/proposal.json" --max-runs 8
}
```

示例按需求选两个因素，先提联合方案，再分别提单项。若默认路径需要从主存传专家，优先改变布局。全驻留时可比较预排面板。`decode` 优先比较草稿，其余优先比较预填窗口。窗口先按预计分块数排序，同等块数取较小的窗口。实际分配、退化与收益以原生规划和独立试验为准。没有替代方案时程序返回 2。

个人 Agent 可以只改仓外的 `search()`。每份候选都相对原生默认值独立解析，未填写的键不会继承个人策略。切换设备、预算、活动版本或升级引擎后，重新生成描述和提案。示例不会执行试验或发布策略。
