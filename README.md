# Anti-Entropy · 逆熵

**简体中文** · [English](README.en.md)

C++20 / CUDA 本地推理引擎。可以混用不同型号的显卡，分别设置显存、内存和 CPU 核心上限。Studio 支持对话、部署和本机调优。外部客户端可接入 OpenAI Chat Completions 和 Responses 的[常用接口](docs/server.md#发送与取消)。

**v0.1 技术预览** · Windows x64 · NVIDIA GPU

## Why Anti-Entropy

**手边的硬件，还能跑多快？**

同一份显存，该留给上下文、常用专家，还是投机解码？

用 RTX 4070 SUPER 跑 Qwen4 35B A3B UD-Q6_K_XL，给引擎 7 GiB 显存和 26 GiB 主存。关掉两步草稿，腾出的空间能多放 402 个专家。六次请求中，解码搬运量从 559 GiB 降到 174 GiB，速度从 **13.8 提到 31.7 tok/s**，逐条输出相同。

逆熵把压缩、搬运和计算放在一起设计。权重尽量以紧凑形式传输，在计算时按需展开。不同代的显卡可以分担预填和生成，显存放不下的权重由主存和磁盘接力。哪些取舍值得做，交给本机实测。

同一套权重在 RTX 4090 48 GiB 上，给引擎 44 GiB 显存，开启 Boost，单路首轮预填 **8,725 tok/s**，解码 **314.1 tok/s**。同一张卡把预算收紧到 22 GiB，Q6 解码 **217.9 tok/s**，换用 UD-IQ3_XXS 后为 **283.6 tok/s**。[实测条件、质量对照与复现方法](docs/performance.md)

我们想做一款**属于每个研究者的推理引擎**。你有自由决定资源上限和计算精度，也可以让[自己的 Agent](examples/bunny/README.md) 提出新策略，交给逆熵在本机验证。是否采用、何时撤回，由你决定。个人方案与引擎源码分开保存。

## 安装

下载 [Windows 预编译包（v0.1.0-preview）](https://github.com/keqinjian/Anti-Entropy/releases/download/v0.1.0-preview/Anti-Entropy-v0.1.0-preview-windows-x64.zip)，[核对发布文件](docs/release-security.md#verify-release)后完整解压，双击 **`Install.cmd`**。源码包会在本机编译。首次使用可能需要联网，安装系统组件前会询问。

**main 分支**　双击安装时可选择添加桌面快捷方式。从源码构建独立窗口并添加快捷方式，运行 `Install.cmd -Desktop -Shortcut`。含 `bin\AntiEntropy.exe` 的安装包默认打开桌面版。模型或下载仍在运行时，关闭窗口会收到托盘。[安装选项](docs/preview.md)

带有 **`Update.cmd`** 的版本可以双击它更新，也可以在 Studio 按 **Ctrl+K** 搜索「检查更新」。新版校验后安装在同级目录，旧版、权重和配置都会保留。

接入自己的客户端，在 Studio 打开 **运行 → API 接入**，创建密钥，复制推理地址和模型 ID。[DSH 接入指南](docs/server.md#deepseek-harness-与控制台)还会带你配置思考等级、验证第一条请求。

首发模型为 **Qwen4 35B A3B**。首次打开 Studio，跟随「新手引导」一键下载或选择本地权重。默认使用 UD-Q6_K_XL；已核验为相同权重的镜像可自动测速切换，并支持续传。权重窗口的「自由下载」可查找双方公开模型，通过文件清单选择下载，不代表模型已适配逆熵。显存有限也可以试用 [UD-IQ3_XXS](docs/preview.md#iq3)，共 26.84 GiB，支持单卡单路和原生 MTP。顶部的「?」可以重新打开引导。

手动下载时，请把 [Unsloth UD-Q6_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL) 的两片 GGUF 放在同一目录，共 48.63 GiB，已含 Q8_0 嵌入表。在「部署」页选择目录，或将目录拖到 `Install.cmd`。

在首页打开**模型库**，添加本地目录，选中模型后点**一键启动**。Studio 自动分配资源并进入连续对话，按 Ctrl+Enter 发送。也可以在「部署 → 指定资源」限定显卡、内存和上下文，或打开「专业配置」调整推理参数、保存常用方案。

想先检查环境，运行 `.\Install.cmd -Doctor`。已有 Q6 权重可用 `.\Install.cmd -QuickTune -Weights D:\models\Qwen4` 做[首次实测调优](docs/preview.md#tune)。想看自己的显卡在不同预算下如何取舍，可以[对照实测](docs/field.md)。

在[逆熵观测站](https://keqinjian.github.io/Anti-Entropy-Observatory/)查找相近配置的实测结果。也可以在 Studio 的「调优」页，[测一测自己的机器](docs/preview.md#observatory)，自愿分享结果。

[安装与排错](docs/preview.md) · [Qwen4 实测](docs/performance.md) · [HTTP 接入](docs/server.md) · [自动调优](tools/README-bunny.md)

## Qwen4 怎么选

| 选项 | 原理与建议 |
|---|---|
| 权重 | **Q6** 保留更多权重细节，建议先用。**IQ3** 体积更小，显存有限时能让更多权重留在显卡上。 |
| 计算档 | **Boost** 在读取提示词时用混合精度加速，适合日常使用。**Strict** 用更高精度做矩阵计算，适合对照结果。切档沿用同一份权重，回答可能变化。 |
| 显存 | 每个词元只用到部分专家。放不下全部权重时，逆熵会按需从主存取用。主存宽裕可试 **GPU 直读**，先看预览中需要锁定多少内存。 |
| 投机解码 | **MTP** 先猜后续词元，再由主模型一起验证。先选自动。如果显存吃紧、生成反而慢了，试试关闭，把空间留给专家。 |

已有其他 Qwen4 GGUF 量化时，可用 `ae inspect model DIR --compat --json` [检查权重布局](docs/preview.md#quant-compat)，不启动推理。结构兼容不等于实际显存足够或推理已验证。

Studio 首次部署优先用 Boost。命令行默认用 Strict，加 `--matmul boost` 切换。

## 运行 Qwen4

也可以直接使用命令行。在 PowerShell 中把路径换成本机的权重目录。

```powershell
$ae = if (Test-Path .\bin\ae.exe) { '.\bin\ae.exe' } else { '.\out\studio\ae.exe' }
& $ae run 'D:\models\Qwen4' --gpu 0 --vram-mib 45056 --cores 4 --context 8192 --goal balanced --matmul boost --prompt '用三句话解释前缀缓存。'
```

上例给 0 号卡分配 44 GiB。显存较少时请先用 Studio 查看可行配置。[从源码构建](docs/server.md#自行构建) · [引擎设计](docs/architecture.md) · [接入自己的 Agent](examples/bunny/README.md)

<details>
<summary>实验性功能 · 其他模型</summary>

这些模型的适配仍在进行。Flash Next 的已验证权重可通过 Studio 下载并预览推荐配置；其他模型请自行准备权重，按下表选择入口。

| 模型 | 测过的权重 | 可用入口 |
|---|---|---|
| [Qwen3.8 Flash Next](docs/flash.md) | Q8G IQ3_S，可选 RT Q4_0 草稿 | Studio、CLI、HTTP |
| [Ternary Bonsai](docs/bonsai.md) | 2B PTQ1_0 / Q2_0，2.5 27B PTQ1_0-mtp | Studio、CLI、HTTP |
| [DeepSeek V4.1 Flash 1214](docs/deepseek.md) | 原生 safetensors | 独立实验程序，单请求，输入和输出合计 2,048 词元 |

</details>

## 许可

[MIT + No Capture 1.1](LICENSE)（`LicenseRef-MITNC-1.1`），源码可见。第三方组件另见[声明](THIRD_PARTY_NOTICES.md)。

<details>
<summary>项目立场</summary>

智能应当属于每一个人。个人研究者应当能在自己的硬件上运行、研究和改进模型。

我们反对 Anthropic 对公众和机构采用不对等的 AI 研究限制。对 OpenAI 或其他组织的同类做法，我们持相同立场。

这项声明不改变许可条款。

</details>
