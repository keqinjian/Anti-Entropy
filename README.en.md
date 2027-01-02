# Anti-Entropy · 逆熵

[简体中文](README.md) · **English**

Anti-Entropy is a local inference engine written in C++20 and CUDA. Mix GPU generations, set a VRAM budget for each card, and choose how much RAM and how many CPU cores to use. Studio handles deployment, chat and tuning. External clients can use [common OpenAI Chat Completions and Responses endpoints](docs/server.md#发送与取消).

**v0.1 Technical Preview** · Windows x64 · NVIDIA GPUs

## Why Anti-Entropy

**How much faster can your own hardware go?**

If you had a little more VRAM, would you spend it on a longer context, frequently used experts, or speculative decoding?

On an RTX 4070 SUPER, we gave Qwen4 35B A3B UD-Q6_K_XL 7 GiB of VRAM and 26 GiB of system RAM. Turning off two-token drafting made room for 402 more experts. Across six requests, transfers during decode fell from 559 GiB to 174 GiB. Decode speed rose from **13.8 to 31.7 tok/s**. All six answers stayed identical.

We design compression, data movement and computation together. Weights travel in compact form where possible and expand as the kernels need them. GPUs from different generations can share prefill and generation. System RAM and disk hold weights that do not fit on the cards. We measure the trade-offs on the machine that will run the model.

On a 48 GiB RTX 4090 with a 44 GiB budget, the same Q6 weights in Boost mode reached **8,725 tok/s** on the initial prefill and **314.1 tok/s** during single-stream decode. At 22 GiB, Q6 decoded at **217.9 tok/s**. Switching to UD-IQ3_XXS brought it to **283.6 tok/s**. [Setup, quality checks and reproduction steps](docs/performance.md)

We want **every researcher to have the freedom to shape their inference engine**. Set the resource limits and numerical precision yourself, or let [your own agent](examples/bunny/README.md) propose strategies for Anti-Entropy to test locally. You decide what to keep and when to roll back. Local strategies live outside the engine source tree.

## Installation

Download the [Windows build (v0.1.0-preview)](https://github.com/keqinjian/Anti-Entropy/releases/download/v0.1.0-preview/Anti-Entropy-v0.1.0-preview-windows-x64.zip), [verify the download](docs/release-security.md#verify-release), extract the entire archive and double-click **`Install.cmd`**. The source archive builds locally. First use may require an internet connection. The installer asks before installing system components.

**On main**, the interactive installer offers a desktop shortcut. Run `Install.cmd -Desktop -Shortcut` to build the desktop app from source and add the shortcut. Packages with `bin\AntiEntropy.exe` open Studio in a desktop window. Closing it keeps active services and downloads in the system tray. [Installation options](docs/preview.md)

If your build includes **`Update.cmd`**, double-click it to update. You can also press **Ctrl+K** in Studio and search for **Update** (检查更新). The updater verifies the download and installs it alongside your current version. Your existing installation, weights and settings stay in place.

To connect a client, open **运行 → API 接入** in Studio. Create a local key and copy the inference URL and model ID. The [DeepSeek Harness guide](docs/server.md#deepseek-harness-与控制台) walks you through reasoning levels and your first request.

Start with **Qwen4 35B A3B**. On first launch, use the setup guide to download weights or select an existing directory. The default is UD-Q6_K_XL. Known identical mirrors are ranked automatically and transfers can resume across them; manual source selection remains available. The free-form downloader also searches public Hugging Face and ModelScope repositories and saves explicitly selected, verified files without implying engine compatibility. For smaller VRAM budgets, [UD-IQ3_XXS](docs/preview.md#iq3) is a 26.84 GiB download with native MTP on a single GPU and one stream. The **?** button reopens the guide.

For a manual download, put both [Unsloth UD-Q6_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL) GGUF shards in one directory. Together they occupy 48.63 GiB, including the Q8_0 embedding table. Select the directory under **Deploy** (部署) or drag it onto `Install.cmd`.

Open **Model library** (模型库) on the home page, add a local folder, select a model and click **Start** (一键启动). Studio allocates resources and opens a conversation. Press Ctrl+Enter to send. Use **指定资源** to set GPU, memory and context limits or **专业配置** to adjust inference settings and save a preset.

Run `.\Install.cmd -Doctor` to check your environment. If you already have Q6 weights, run `.\Install.cmd -QuickTune -Weights D:\models\Qwen4` for a [first tuning pass](docs/preview.md#tune). You can also [compare different VRAM budgets](docs/field.md).

Browse results for similar hardware in the [Anti-Entropy Observatory](https://keqinjian.github.io/Anti-Entropy-Observatory/). To [benchmark your machine](docs/preview.md#observatory), open **Tuning** (调优) in Studio. Sharing your results is optional.

[Setup and troubleshooting](docs/preview.md) · [Qwen4 performance](docs/performance.md) · [HTTP API](docs/server.md) · [Automatic tuning](tools/README-bunny.md)

## Choosing Qwen4 settings

| Setting | How to choose |
|---|---|
| Weights | Start with **Q6** for finer weight precision. **IQ3** is smaller, so more of the model can stay on a GPU with limited VRAM. |
| Compute | **Boost** speeds up prompt processing with mixed precision. Use **Strict** for higher-precision matrix math when comparing results. Both use the same weights, but answers can differ. |
| VRAM | Each token uses only a subset of experts. When the model exceeds VRAM, the engine fetches experts from system RAM as needed. If you have RAM to spare, try **direct GPU reads** after checking the pinned memory estimate. |
| Speculative decoding | **MTP** drafts upcoming tokens for the main model to verify together. Start with Auto. If VRAM is tight and generation slows down, try turning it off to free space for experts. |

For other Qwen4 GGUF quantizations, use `ae inspect model DIR --compat --json` to [inspect the weight layout](docs/preview.md#quant-compat) without starting inference. Structural compatibility does not establish VRAM fit or verified inference.

Studio prefers Boost on first deployment. The CLI defaults to Strict. Pass `--matmul boost` to switch.

## Run Qwen4

In PowerShell, replace the example path with your local weights directory.

```powershell
$ae = if (Test-Path .\bin\ae.exe) { '.\bin\ae.exe' } else { '.\out\studio\ae.exe' }
& $ae run 'D:\models\Qwen4' --gpu 0 --vram-mib 45056 --cores 4 --context 8192 --goal balanced --matmul boost --prompt 'Explain prefix caching in three sentences.'
```

This example allocates 44 GiB to GPU 0. For smaller cards, preview a configuration in Studio first. [Build from source](docs/server.md#自行构建) · [Architecture](docs/architecture.md) · [Connect your agent](examples/bunny/README.md)

<details>
<summary>Experimental models</summary>

Flash Next’s tested weights are available through the Studio downloader and deployment preview. Bring your own weights for other experimental models.

| Model | Tested weights | Interfaces |
|---|---|---|
| [Qwen3.8 Flash Next](docs/flash.md) | Q8G IQ3_S with optional RT Q4_0 draft | Studio, CLI, HTTP |
| [Ternary Bonsai](docs/bonsai.md) | 2B PTQ1_0 / Q2_0, 2.5 27B PTQ1_0-mtp | Studio, CLI, HTTP |
| [DeepSeek V4.1 Flash 1214](docs/deepseek.md) | Native safetensors | Standalone experimental executable, one request at a time, 2,048 tokens total for input and output |

</details>

## License

Source available under [MIT + No Capture 1.1](LICENSE) (`LicenseRef-MITNC-1.1`). See [third-party notices](THIRD_PARTY_NOTICES.md) for dependencies.

<details>
<summary>Project position</summary>

Intelligence should belong to everyone. Independent researchers should be able to run, study and improve models on hardware they own.

We oppose Anthropic’s unequal restrictions on AI research by individuals and institutions. We take the same position when OpenAI or any other organization adopts similar practices.

This statement leaves the license terms unchanged.

</details>
