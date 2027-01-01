'use strict';

// Disk sizes refer to these specific GGUF releases. Reference budgets describe individual runs.
const models = (() => {
    const catalog = {
        'qwen4-35b-a3b': {
            title:'Qwen4 35B A3B', disk:'两片 · 48.63 GiB',
            format:'UD-Q6_K_XL · 选择包含两片 GGUF 的目录。支持多卡与共享 KV 池。单卡单路、独立历史且上下文大于 2,048 时可试自适应 KV。',
            // docs/preview.md, M5u Studio installation smoke test
            examples:[
                [8192,32768,'4070 SUPER · 实测','4 路 × 4,096，预填 1,024 行，关前缀缓存。按需调入专家，解码约 18–19 tok/s。'],
                [45056,24576,'4090 48 GiB · 实测','单路 32,768，预填 1,024 行，计划显存 30.27 GiB。'],
            ],
            note:'4090 48 GiB 的长文并发示例，内存限额 24 GiB。单路上限 256K，四路共用 256K 池，计划显存 41.81 GiB。'
        },
        'ternary-bonsai-2.5-27b': {
            title:'Bonsai 27B', disk:'单文件 · 5.80 GiB',
            format:'Ternary Bonsai 2.5 · PTQ1_0-mtp。内置草稿头。单卡文本模型，代码修订可试自动草稿与原文查找。',
            // M5u 4070 SUPER runs and nextn capacity boundaries with a simulated free-memory limit
            examples:[
                [8192,null,'4070 SUPER 12 GiB · 实测','单路 4,096，预填 128 行，开前缀缓存。自动草稿与原文查找计划占 6.70 GiB，关闭两者约 6.42 GiB。']
            ],
            note:'容量模拟 · 同窗口与前缀，自动草稿与原文查找 7。空闲 12 GiB、限 8 GiB 时，最多 14,084 token。若只空闲 8 GiB，预留 1.5 GiB 后剩 6.5 GiB，最多 2,519 token。'
        },
        'ternary-bonsai-2-2b': {
            title:'Bonsai 2B', disk:'二选一 · 409 或 521 MiB',
            format:'Ternary Bonsai 2 · PTQ1_0 约 409 MiB，Q2_0 约 521 MiB。每次只选一个文件。单卡纯文本，无草稿。',
            // docs/bonsai.md
            examples:[
                [1024,null,'单卡 CUDA · 命令示例','PTQ1_0 单路 4,096，预填 128 行。仅 FP32 KV 缓存就需 96 MiB，另计权重、状态和工作区。']
            ],
            note:'每路每 token 需要 24 KiB KV 缓存。上下文扩大到 256K 时，每一路仅缓存就要 6 GiB。'
        },
        'qwen3.8-flash-next-q8g': {
            title:'Flash Next Q8G', disk:'主权重与 PLE · 78.09 GiB',
            format:'Qwen3.8 · rSalone GSQ-RCO Q8G IQ3_S。请将同一发布的主权重和匹配 PLE 放在独立目录。建议先以严格单路、FP32 历史预览部署。可选 RT Q4_0 草稿需独立准备。',
            // docs/flash.md, V100 repeated tool calls
            examples:[
                [16384,3072,'V100 32 GiB · 实测','单路 16,384，预填 2,048 行。计划显存 15.95 GiB，锁页 64 MiB，主机断点限额 640 MiB。']
            ],
            note:'主机断点可让请求交错生成。两份历史共用断点额度，单份可暂存的长度见本机预览。工具调用由外部客户端处理。'
        }
    };
    const primary = 'qwen4-35b-a3b';
    const experimental = id => !!id && id !== primary;
    const name = id => (catalog[id]?.title || id || '本机模型') + (experimental(id) ? ' · 实验性' : '');

    function open(draft, state) {
        const grant = draft?.gpus[0];
        const device = grant && state.devices.find(d => d.gpu === grant.gpu);
        const free = device?.free_bytes;
        const available = hasNumber(free) ? Math.max(0, Math.floor(free / 2**20) - draft.reserve_mib) : Infinity;
        const cap = device && Math.min(grant.vram_mib,available);
        const ram = draft?.ram_mib;
        const bytes = n => memory(n * 2**20);
        const selected = draft && draft.weights === state.config.weights && state.capabilities.model_id;
        modal('模型与实验性功能',html`<section id="capacity">
            <p>卡片标注 GGUF 磁盘大小。下方按单卡样例的限额对比，实际需求请用本机权重预览预算。</p>
            <div id="model-list" role="group" aria-label="选择模型">
                <button class="stable-model" data-model="${primary}">
                    <strong>${catalog[primary].title}</strong><small>技术预览 · ${catalog[primary].disk}</small>
                </button>
                <details ${experimental(selected) ? 'open' : ''}>
                    <summary>实验性功能 · 其他模型</summary>
                    <div class="experimental-models">
                    ${Object.entries(catalog).filter(([id])=>experimental(id)).map(([id,m]) => html`<button data-model="${id}">
                        <strong>${m.title}</strong><small>${m.disk}</small></button>`)}
                    </div>
                    <p>以上模型请从部署页选择本机权重。DeepSeek V4.1 Flash 1214 需使用单独的实验程序，目前不接入 Studio。</p>
                </details>
            </div>
            <div id="model-detail" aria-live="polite"></div>
        </section>`);
        function show(id) {
            const m = catalog[id];
            for (const button of el('model-list').querySelectorAll('[data-model]')) button.setAttribute('aria-pressed', button.dataset.model === id);
            write('model-detail',html`<h3>${name(id)}</h3><p>${m.format}</p>
                ${qwenDownload.supports(state?.download, id) ? html`<button class="primary" data-qwen="${id}">${id === primary ? '准备 Qwen4 权重' : '准备 Flash Next 权重'}</button>` : ''}
                ${id === 'qwen3.8-flash-next-q8g' ? html`<p>没有可用 CUDA 显卡时可在命令行使用 <code>ae run &lt;权重目录&gt; --cpu</code>，先用 <code>--plan</code> 检查预算。Studio 仍需可用 CUDA 显卡。</p>` : ''}
                ${hasNumber(cap) ? html`<p class="local-budget">主卡 ${gpuName(device)} · ${hasNumber(free) ? '扣除预留后最多' : '限额'} ${bytes(cap)}
                    ${hasNumber(ram) ? ' · 内存限额 ' + bytes(ram) : ''}</p>` : ''}
                ${m.examples.map(([vram,host,hardware,description]) => {
                    const gaps = [];
                    if (cap < vram) gaps.push('主卡少 ' + bytes(vram - cap));
                    if (host && ram < host) gaps.push('内存少 ' + bytes(host - ram));
                    return html`<div class="capacity-example">
                        <div class="row"><strong>${hardware}</strong><small>显存限 ${bytes(vram)}${host ? ' · 内存限 ' + bytes(host) : ''}</small></div>
                        <p>${description}</p>
                        ${gaps.length ? html`<p class="warm">相比样例限额，${gaps.join('，')}。</p>` : ''}
                    </div>`;
                })}
                <p>${m.note}</p>`);
        }
        el('model-list').onclick = event => {
            const button = event.target.closest('button');
            if (button) show(button.dataset.model);
        };
        const experiments = el('model-list').querySelector('details');
        experiments.ontoggle = () => { if (!experiments.open) show(primary); };
        show(Object.hasOwn(catalog, selected) ? selected : primary);
    }
    return {open,name,experimental};
})();
