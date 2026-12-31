# Anti-Entropy · 逆熵

C++20 / CUDA 本地推理引擎。可以混用不同型号的显卡，分别设置显存、内存和 CPU 核心上限。Studio 支持对话、部署和本机调优。外部客户端可接入 OpenAI Chat Completions 和 Responses 的[常用接口](docs/server.md#发送与取消)。

**v0.1 技术预览** · Windows x64 · NVIDIA GPU

## 安装

完整解压，双击 **`Install.cmd`**。有预编译程序时直接使用，源码包会在本机编译。首次使用可能需要联网，安装系统组件前会询问。

首发模型为 **Qwen4 35B A3B**。请准备 [Unsloth UD-Q6_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL) 的两片 GGUF，共 48.63 GiB，已含 Q8_0 嵌入表。将两片放在同一目录，在 Studio「部署」页选择该目录，或将目录拖到 `Install.cmd`。

选好显卡和资源上限，点「预览预算」，通过后点「启动服务」。在「运行」页按 Ctrl+Enter 发送问题。常用部署可以保存到「配置库」。

想先检查环境，运行 `.\Install.cmd -Doctor`。已有权重可用 `.\Install.cmd -Recommend balanced -Weights D:\models\Qwen4` 填入均衡档，再预览启动。想比较本机的实际速度，可做[首次实测调优](docs/preview.md#tune)。

[安装与排错](docs/preview.md) · [Qwen4 实测](docs/performance.md) · [HTTP 接入](docs/server.md) · [自动调优](tools/README-bunny.md)

## 运行 Qwen4

也可以直接使用命令行。在 PowerShell 中把路径换成本机的权重目录。

```powershell
$ae = if (Test-Path .\bin\ae.exe) { '.\bin\ae.exe' } else { '.\out\studio\ae.exe' }
& $ae run 'D:\models\Qwen4' --gpu 0 --vram-mib 45056 --cores 4 --context 8192 --goal balanced --prompt '用三句话解释前缀缓存。'
```

上例给 0 号卡分配 44 GiB。显存较少时请先用 Studio 查看可行配置。[从源码构建](docs/server.md#自行构建) · [引擎设计](docs/architecture.md) · [接入自己的 Agent](examples/bunny/README.md)

<details>
<summary>实验性功能 · 其他模型</summary>

这些模型的适配仍在进行。请自行准备权重，按下表选择入口。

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
