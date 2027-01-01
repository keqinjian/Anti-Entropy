'use strict';

const deploy = (() => {
    const labels = {
        cores:'CPU 物理核', ram_mib:'内存上限 · MiB', context:'单路上下文上限', parallel:'并发路数',
        max_tokens:'输出上限', pinned_mib:'锁页内存 · MiB', reserve_mib:'每卡预留 · MiB', port:'端口 · 0 自动',
        kv_pool_tokens:'共享 KV 池 · token'
    };
    const goalHelp = {
        balanced:'兼顾首字、长文与生成速度', ttft:'优先缩短第一条响应的等待',
        prefill:'优先处理大段新增输入', decode:'优先提高连续输出速度', throughput:'优先多路合批'
    };
    const presets = [
        ['日常 8K', 'balanced', 8192, 1], ['长文 32K', 'prefill', 32768, 1],
        ['并发四路', 'throughput', 8192, 4]
    ];
    let draft, submitted, lastConfig, loadedTask, cards, dirty, policyReset, inferenceNote, previousPlan;
    let cutReview, kvReset, adjustment, kvDevices;
    const key = c => c && JSON.stringify([c.weights,c.goal,c.codec_policy || 'baseline',c.kv_format ?? 'f32',...inference.key(c),
        ...Object.keys(labels).map(k => c[k] ?? 0),c.gpus.map(g => [g.gpu,g.vram_mib])]);
    const current = state => Boolean(!dirty && state.plan && key(state.config) === key(draft || state.config));
    const modelId = state => draft.weights === state.config.weights ? state.plan?.model_id || state.capabilities.model_id : null;
    const deviceKey = state => JSON.stringify(draft.gpus.map(({gpu}) => {
        const device = state.devices.find(d => d.gpu === gpu);
        return [gpu,device?.pci,device?.name];
    }));
    const canStart = state => state.service.status === 'stopped' || (state.service.status === 'error' && !state.service.config);
    const ceiling = (d, reserve) => Math.max(1, Math.floor((d.free_bytes ?? d.vram_bytes) / 2**20) - reserve);
    const shorter = () => Math.min(draft.context, Math.max(2048, draft.max_tokens + 1, Math.floor(draft.context / 2)));

    function init(state) {
        const max = {cores:state.host.physical_cores, parallel:8, port:65535};
        const fields = keys => keys.map(name => html`<label>${labels[name]}
            <input type="number" id="${name}" name="${name}" inputmode="numeric" required
                min="${['pinned_mib','reserve_mib','port','kv_pool_tokens'].includes(name) ? 0 : 1}" max="${max[name] ?? 2147483647}">
        </label>`);
        write('deploy', html`<div id="deploy-diag"></div>
            <div class="columns deployment">
                <form class="panel editor" id="limits" autocomplete="off">
                    <div class="press-heading">
                        <h1>部署模型</h1>
                        <div class="actions">
                            <select id="quick-config" aria-label="按模型加载已保存配置" title="只填入部署表单，预览后才能启动" hidden></select>
                            <button id="open-library" type="button" aria-haspopup="dialog" title="部署配置库 · Alt + L">${icon('library')} 配置库</button>
                        </div>
                    </div>
                    <div class="row" id="weight-heading"><h2>权重与目标</h2>
                        <button type="button" class="link" id="assess" aria-haspopup="dialog">模型与实验性功能 ${icon('arrow')}</button>
                    </div>
                    <div class="fields model-fields">
                        <label>本机 GGUF 文件或分片目录
                            <input id="weights" name="weights" required spellcheck="false" placeholder="粘贴权重路径，或从配置库加载" dir="auto">
                        </label>
                        <label>优化目标<select id="goal" name="goal">
                            <option value="replicas" hidden>多副本 · 手动</option>
                            ${state.capabilities.goals.map(g => html`<option value="${g}">${goals[g] || g}</option>`)}
                        </select></label>
                    </div>
                    <div class="actions" id="model-tools">
                        <button type="button" data-qwen id="deploy-download"></button>
                        ${state.capabilities.pick_weights ? html`
                            <button type="button" data-pick="file">${icon('file')} 选择文件</button>
                            <button type="button" data-pick="directory">${icon('folder')} 选择目录</button>` : ''}
                        <small id="model-identity"></small>
                    </div>
                    <div id="compute-choice" hidden>
                        <div class="actions" role="group" aria-label="计算档" aria-describedby="compute-note">
                            <strong>计算档</strong>
                            <button type="button" id="compute-daily">日用 · 严格</button>
                            <button type="button" id="compute-performance">高性能 · 实验</button>
                        </div>
                        <p id="compute-note" aria-live="polite"></p>
                    </div>
                    <div class="row divider" id="device-heading"><h2 id="gpu-heading">设备与显存上限</h2>
                        <button type="button" class="link" id="probe">${icon('refresh')} 重新探测</button>
                    </div>
                    <div id="gpu-list"></div>
                    ${prefill.editor()}
                    <div id="deploy-cut-card" hidden></div>
                    <div class="row divider" id="capacity-heading"><h2>容量上限</h2><small id="host-info"></small></div>
                    <div id="presets" role="group" aria-label="常用配置">
                        <small>常用配置</small>
                        ${presets.map(([name,goal,context,n],i) => html`<button type="button" data-preset="${i}" id="preset-${i}"
                            title="${goals[goal]} · ${number(context)} 上下文 · ${n} 路">${name}</button>`)}
                        <button type="button" id="cap-vram" title="将已选显卡的限额各自收紧至 8192 MiB 以内">每卡 ≤ 8 GiB</button>
                    </div>
                    <div class="fields">${fields(['cores','ram_mib','context','parallel'])}</div>
                    <details id="advanced">
                        <summary id="advanced-label">历史精度、输出、内存预留与端口</summary>
                        <label class="reference">历史精度
                            <select id="kv_format" name="kv_format" aria-describedby="kv-note">
                                <option value="f32">FP32 · 默认</option>
                                <option value="adaptive">允许自适应 KV · 实验</option>
                            </select>
                        </label>
                        <p id="kv-note" aria-live="polite"></p>
                        <button type="button" class="link" id="kv-graph" hidden>启用 Graph 并允许自适应 KV</button>
                        <div class="fields">${fields(['max_tokens','kv_pool_tokens','pinned_mib','reserve_mib','port'])}</div>
                        <div id="replica-settings" hidden>
                            <label class="reference">副本分组
                                <select id="replica-lanes" aria-describedby="replica-note">
                                    <option value="0">关闭</option>
                                    <option value="2" data-pair>双副本 · 2 + 2</option>
                                    <option value="3" data-pair>双副本 · 3 + 1</option>
                                    <option value="6">双副本 · 6 + 2</option>
                                    <option value="5">双副本 · 5 + 3</option>
                                    <option value="5:3" data-triple>三副本 · 5 + 2 + 1</option>
                                    <option value="4:3" data-triple>三副本 · 4 + 3 + 1</option>
                                </select>
                            </label>
                            <p id="replica-note" aria-live="polite"></p>
                        </div>
                        <p>上下文包含输入和输出。<span id="pool-hint">共享 KV 池填 0 关闭，多路可填写总额度。</span>锁页内存计入 RAM 上限。</p>
                    </details>
                </form>
                <div class="stack allocation-stack">
                    <div id="budget-card"></div>
                    <section class="panel forecast" id="forecast"></section>
                    <div id="next-step"></div>
                </div>
            </div>
            <div class="deploy-bar">
                <div class="press-mark" aria-hidden="true"><i></i>AE</div>
                <div id="budget-summary" role="status"></div>
                <button type="button" class="link" id="restore" title="恢复管理端最近一次配置">撤销修改</button>
                <button form="limits" type="submit" id="preview">${icon('settings')} 预览预算</button>
                <button id="start" class="primary">${icon('play')} 启动服务</button>
                <a class="button" href="#runtime" id="service-shortcut">管理服务 ${icon('arrow')}</a>
            </div>`);
        stackPortrait.mount('budget-card','gpu-list');
        el('open-library').onclick = library.open;
        el('quick-config').onchange = event => {
            const name = event.target.value;
            event.target.value = '';
            library.choose(name);
        };
        el('assess').onclick = () => models.open(draft,app.state);
        el('model-tools').onclick = event => {
            const button = event.target.closest('[data-pick]');
            if (button) app.act('pick_weights',{kind:button.dataset.pick});
        };
        el('compute-choice').onclick = event => {
            const button = event.target.closest('button');
            if (!button) return;
            const fast = button.id === 'compute-performance';
            const saved = savedBoost(app.state);
            if (saved) {
                if (el('preview').disabled || !el('limits').reportValidity()) return;
                return fast ? quote({inference:saved.inference}) : el('preview').click();
            }
            if (fast === inference.mixed(draft)) return;
            const settings = inference.precision(draft, fast);
            if (current(app.state) && !problem(app.state)) return quote(settings);
            Object.assign(draft, settings);
            modified();
        };
        el('probe').onclick = () => app.act('refresh');
        el('start').onclick = () => {
            const state = app.state;
            if (!current(state) || !canStart(state) || app.busy() || problem(state)) return;
            const start = () => app.act('start',{config:{...state.config,kv_format:draft.kv_format}});
            const model = state.plan.model_id;
            if (models.experimental(model)) {
                modal('启动实验性模型',html`<p>${models.name(model)} 的硬件兼容性、精度和多轮对话仍在验证。此次启动沿用已预览的配置。</p>`,'继续启动',start);
            } else start();
        };
        el('kv-graph').onclick = () => {
            draft.inference = {model_id:'qwen3.8-flash-next-q8g',checkpoint_mib:0,draft_dir:'',...draft.inference,graph:true};
            selectKv('adaptive');
        };
        el('presets').onclick = event => {
            const button = event.target.closest('button');
            if (!button) return;
            if (button.id === 'cap-vram') {
                for (const g of draft.gpus) g.vram_mib = Math.min(g.vram_mib,8192);
            } else {
                const [,goal,context,parallel] = presets[button.dataset.preset];
                Object.assign(draft, {goal,context,parallel,kv_pool_tokens:0});
                for (const k of ['goal','context','parallel','kv_pool_tokens']) el(k).value = draft[k];
            }
            modified();
        };
        el('restore').onclick = () => { cutReview = null; reset(app.state); render(app.state); };
        el('helper-note').onclick = event => { if (event.target.closest('[data-pinned]')) editPinned(); };
        el('limits').oninput = event => {
            const field = event.target;
            if (field.id === 'quick-config') return;
            if (field.id === 'kv_format') return selectKv(field.value);
            if (field.id === 'weights') resetKv();
            if (field.id === 'replica-lanes') {
                const [lanes,count] = field.value.split(':').map(Number);
                draft.inference = lanes ? {model_id:'qwen4-35b-a3b',replica_lanes:lanes} : {};
                if (count) draft.inference.replica_count = count;
                if (lanes) el('parallel').value = draft.parallel = replicaParallel(lanes);
                inferenceNote = '';
                modified();
                return;
            }
            if (field.closest('#helper-settings')) {
                prefill.read(draft);
                changed();
                preview(app.state);
                return;
            }
            if (field.type === 'checkbox' || field.matches('[data-role]')) return;
            if (field.dataset.limit) {
                if (field.type === 'range') el('vram-' + field.dataset.limit).value = field.value;
                draft.gpus.find(g => g.gpu === Number(field.dataset.limit)).vram_mib = field.valueAsNumber;
            } else draft[field.name] = field.type === 'number' ? field.valueAsNumber : field.value;
            changed();
            preview(app.state);
        };
        el('weights').onchange = event => {
            const clean = event.target.value.trim().replace(/^"(.+)"$/, '$1');
            if (clean !== draft.weights) picked(clean);
        };
        el('limits').addEventListener('invalid', event => {
            if (event.target.closest('details')) el('advanced').open = true;
        }, true);
        el('limits').onsubmit = event => {
            event.preventDefault();
            if (app.busy() || problem(app.state)) return;
            quote();
        };
        el('gpu-list').onchange = event => {
            if (event.target.matches('[data-role],[data-gpu]')) changedOrder();
            const select = event.target.closest('[data-role]');
            if (select) {
                const from = Number(select.dataset.role), to = Number(select.value);
                const grants = draft.gpus;
                [grants[from],grants[to]] = [grants[to],grants[from]];
                modified();
                return;
            }
            if (!event.target.matches('[data-gpu]')) return;
            const gpu = Number(event.target.dataset.gpu);
            if (!event.target.checked) draft.gpus = draft.gpus.filter(g => g.gpu !== gpu);
            else {
                const device = app.state.devices.find(d => d.gpu === gpu);
                draft.gpus.push({gpu,vram_mib:ceiling(device,draft.reserve_mib || 0)});
            }
            modified();
        };

        el('next-step').onclick = event => {
            if (event.target.closest('#restore-policy')) quote(storagePolicy.settings(draft));
            if (event.target.closest('#reset-inference'))
                quote(inference.mixed(draft) ? inference.precision(draft,false) : inference.draftSettings(draft));
        };
        el('forecast').onclick = event => {
            const gpu = event.target.closest('[data-edit-gpu]')?.dataset.editGpu;
            if (gpu) {
                const field = el('vram-' + gpu);
                field.focus();
                field.select();
            }
            const command = event.target.closest('#copy-command');
            if (command) copyCommand(command,app.state.command);
            if (event.target.closest('#choose-policy')) storagePolicy.choose(app.state,quote);
            if (event.target.closest('#configure-draft')) inference.configureDraft(app.state,quote);
            if (event.target.closest('#configure-flash')) inference.configureFlash(app.state,quote);
            if (event.target.closest('#drop-wide')) {
                inference.clearWide(draft);
                modified();
            }
            if (event.target.closest('#drop-cpu')) quote(storagePolicy.settings(draft,draft.codec_policy));
            if (event.target.closest('#drop-chain')) quote({inference:{...draft.inference,rt_chain:false,ahead:false}});
            if (event.target.closest('#drop-ahead')) quote({inference:{...draft.inference,ahead:false}});
            if (event.target.closest('#drop-duet')) quote({inference:{...draft.inference,duet:false}});
            if (event.target.closest('#drop-verify')) quote({inference:{...draft.inference,batch_verify:false}});
            if (event.target.closest('#reset-kv')) selectKv('f32');
            if (event.target.closest('#retry-engine')) quote(inference.settings(draft));
            if (event.target.closest('#retry-baseline')) quote(storagePolicy.settings(draft));
            if (event.target.closest('#default-policy')) {
                Object.assign(draft,storagePolicy.settings(draft));
                modified();
            }
            if (event.target.closest('#drop-missing')) {
                changedOrder();
                draft.gpus = draft.gpus.filter(g => app.state.devices.some(d => d.gpu === g.gpu));
                modified();
            }
            if (event.target.closest('#edit-pinned')) editPinned();
            if (event.target.closest('#undo-budget')) {
                ({draft,dirty,policyReset,kvReset,inferenceNote} = adjustment);
                adjustment = null;
                fill();
                render(app.state);
            }
            if (event.target.closest('#reduce')) {
                const before = rememberBudget();
                draft.parallel = 1;
                draft.kv_pool_tokens = 0;
                draft.context = shorter();
                modified(before);
            }
            if (event.target.closest('#fit-free')) {
                const before = rememberBudget();
                for (const grant of draft.gpus) {
                    const d = app.state.devices.find(d => d.gpu === grant.gpu);
                    if (hasNumber(d?.free_bytes)) grant.vram_mib = Math.min(grant.vram_mib, ceiling(d,draft.reserve_mib));
                }
                modified(before);
            }
        };
    }
    async function copyCommand(button, command) {
        try {
            await navigator.clipboard.writeText(command);
            const label = button.dataset.label ||= button.textContent;
            button.textContent = '已复制 · 含本机路径';
            setTimeout(() => { button.textContent = label; },2500);
        } catch {
            modal('复制本机预览命令',html`<p>命令包含本机文件路径。选中后复制到本机 PowerShell。</p>
                <textarea readonly id="plan-command" aria-label="本机 PowerShell 命令" rows="6">${command}</textarea>`);
            el('plan-command').select();
        }
    }
    function editPinned() {
        el('advanced').open = true;
        el('pinned_mib').focus();
        el('pinned_mib').select();
    }
    function quote(settings) {
        if (app.busy()) return;
        adjustment = null;
        const prior = settings && !settings.codec_policy && current(app.state) && app.state.plan;
        if (settings) Object.assign(draft,settings);
        // Polling may still show the previous successful task while the new request is in flight.
        submitted = {key:key(draft),after:app.state.task?.id};
        previousPlan = prior ? {for:submitted.key,plan:prior} : null;
        dirty = true;
        app.act('plan',{config:structuredClone(draft)});
    }
    function selectKv(format) {
        draft.kv_format = format;
        kvDevices = deviceKey(app.state);
        kvReset = false;
        invalidate();
        preview(app.state);
    }
    function resetKv() {
        if (draft.kv_format === 'adaptive') kvReset = true;
        draft.kv_format = 'f32';
    }
    function changedOrder() {
        resetKv();
        const v = draft.inference;
        if (v?.replica_lanes) {
            draft.inference = {};
            inferenceNote = '显卡或顺序已变，请重新选择副本分组。';
        }
        if (v?.cuts && v.cuts.length+1 === draft.gpus.length) {
            delete v.cuts;
            inferenceNote = '显卡或顺序变化，已改回自动分段并保留每卡限额。';
        }
    }
    function invalidate() {
        cutReview = submitted = previousPlan = adjustment = null;
        dirty = true;
    }
    function changed() {
        invalidate();
        const policy = draft.codec_policy;
        inferenceNote = inference.adapt(draft,app.state.config,app.state.devices) || inferenceNote;
        if (policy !== draft.codec_policy) policyReset = draft.codec_policy === 'baseline';
        if (prefill.enabled(app.state.config) && inference.mixed(app.state.config) && !inference.mixed(draft))
            inferenceNote ||= '分段设置已变，计算档已恢复日用。';
    }
    function picked(path, modelId) {
        if (path !== draft.weights) {
            draft.inference = {};
            draft.codec_policy = 'baseline';
            draft.kv_format = 'f32';
        }
        draft.weights = el('weights').value = path;
        if (modelId === 'qwen3.8-flash-next-q8g') {
            draft.parallel = 1; draft.kv_pool_tokens = 0;
            draft.context = Math.min(draft.context, 262144);
            draft.max_tokens = Math.min(draft.max_tokens, draft.context - 1);
            fill();
        }
        resetKv();
        changed();
        preview(app.state);
    }
    function rememberBudget() {
        return {draft:structuredClone(draft),dirty,policyReset,kvReset,inferenceNote};
    }
    function modified(before) {
        changed();
        adjustment = before;
        fill();
        render(app.state);
    }
    function reset(state) {
        draft = structuredClone(state.config);
        draft.kv_pool_tokens ??= 0;
        draft.kv_format ??= 'f32';
        kvDevices = deviceKey(state);
        dirty = policyReset = kvReset = false;
        inferenceNote = '';
        adjustment = submitted = null;
        fill();
    }
    function fill() {
        cards = null;
        delete el('gpu-list').rendered;
        for (const k of ['weights','goal',...Object.keys(labels)]) el(k).value = draft[k];
    }

    function devices(state) {
        const absent = !state.devices.length && state.diagnostics.find(d => d.code === 'no_gpu')?.message;
        const signature = JSON.stringify([state.devices,draft.gpus.map(g => g.gpu),absent]);
        if (cards === signature) return;
        cards = signature;
        const ordered = [...state.devices].sort((a,b) => rank(a.gpu) - rank(b.gpu));
        function rank(gpu) {
            const index = draft.gpus.findIndex(g => g.gpu === gpu);
            return index < 0 ? 99 : index;
        }
        write('gpu-list', ordered.length ? ordered.map(d => {
            const i = rank(d.gpu), grant = draft.gpus[i];
            const label = gpuName(d), free = hasNumber(d.free_bytes) ? '空闲 ' + usedOf(d.free_bytes,d.vram_bytes) : '总计 ' + memory(d.vram_bytes);
            const limit = Math.floor(d.vram_bytes / 2**20);
            return html`<div class="gpu-row ${grant ? 'enabled' : ''}" data-board="${d.gpu}">
                <label class="toggle">
                    <input type="checkbox" id="gpu-${d.gpu}" data-gpu="${d.gpu}" ${checked(grant)} ${disabled(!grant && draft.gpus.length >= 4)}>
                    <span class="gpu-label"><strong title="${d.pci}"><span>GPU ${d.gpu}</span> ${label}</strong>
                        <small>${free}</small></span>
                </label>
                ${grant ? html`<div class="role">${draft.gpus.length === 1 ? '主卡' :
                    html`<select data-role="${i}" id="role-${d.gpu}" aria-label="GPU ${d.gpu} 部署角色"
                        title="选择角色交换顺序，显存限额随卡保留">
                        ${draft.gpus.map((_,j) => html`<option value="${j}" ${selected(j===i)}>${j ? '副卡 ' + j : '主卡'}</option>`)}
                    </select>`}</div>
                    <label class="amount"><input type="number" inputmode="numeric" required min="1" max="${limit}"
                        aria-label="GPU ${d.gpu} 显存上限 MiB" value="${grant.vram_mib}" data-limit="${d.gpu}" id="vram-${d.gpu}"> MiB</label>
                    <div class="cap-range"><input type="range" min="1" max="${limit}" data-limit="${d.gpu}" id="slider-${d.gpu}"
                        aria-label="调整 GPU ${d.gpu} 显存上限" value="${grant.vram_mib}">
                        <output for="vram-${d.gpu} slider-${d.gpu}" id="grant-${d.gpu}"></output></div>` :
                    hasNumber(d.free_bytes) ? html`<span class="gpu-free" title="${d.pci} · ${free}">
                        <i style="--free:${pct(d.free_bytes,d.vram_bytes)}%"></i>
                        ${decimal(pct(d.free_bytes,d.vram_bytes),0)}%
                    </span>` : html`<small class="pci">${d.pci || '未分配'}</small>`}
            </div>`;
        }) : html`<p class="empty">${absent || '设备清单不可用，请查看本机诊断。'}</p>`);
    }
    function limits() {
        for (const {gpu,vram_mib} of draft.gpus) {
            const slider = el('slider-' + gpu);
            if (!slider) continue;
            if (slider.valueAsNumber !== vram_mib) slider.value = vram_mib || 1;
            const label = compactGiB(vram_mib) + ' GiB';
            slider.style.setProperty('--fill', pct(vram_mib,Number(slider.max)) + '%');
            slider.setAttribute('aria-valuetext',label);
            put('grant-' + gpu, label);
        }
    }

    function replicaIssue() {
        const count = draft.inference?.replica_count || 2;
        if (draft.inference?.replica_lanes && draft.parallel === 4 && draft.gpus.length !== 2)
            return '四路双副本需要两张显卡，每组独占一张。';
        if (draft.gpus.length < count) return `请至少选择 ${count} 张显卡，每组独占一张或多张卡。`;
        if (!(draft.context >= 4096 && draft.context <= 262144)) return '每路上下文需在 4,096–262,144 之间。';
        if (!(draft.cores >= count)) return `每组至少分配一个物理核，请选择 ${count} 核或更多。`;
        if (draft.kv_pool_tokens) return '多副本使用独立上下文，请将共享 KV 池设为 0。';
        if ((inference.custom(draft) && !draft.inference?.replica_lanes) || (draft.codec_policy && draft.codec_policy !== 'baseline'))
            return '请先关闭手选推理设置，恢复默认分配。';
        return '';
    }

    function modelControls(id, caps) {
        const flash = id === 'qwen3.8-flash-next-q8g', bonsai = id?.startsWith('ternary-bonsai-');
        const history = el('kv_format'), adaptive = draft.kv_format === 'adaptive';
        const reason = inference.kvIssue(draft,id,caps);
        history.value = draft.kv_format;
        history.options[1].disabled = !!reason;
        history.disabled = !adaptive && !!reason;
        el('kv-graph').hidden = !flash || !!draft.inference?.graph || !!draft.inference?.duet ||
            draft.parallel !== 1 || !!draft.kv_pool_tokens || !caps.kv_formats?.includes('adaptive');
        const scope = flash ? 'Flash 单流 Graph 可用，双流交错保留 FP32。' : id ?
            'Qwen4 限单卡单路独立 KV，上下文须大于 2,048。' : '预览时核对模型支持。';
        put('kv-note', (reason || scope) + (bonsai ? '' :
            '自适应允许引擎按层使用 FP16 或 INT8，可能改变回答。切换计算档不会修改此选择。'));
        const first = draft.inference?.replica_lanes, active = !!first;
        const offer = active || (draft.gpus.length >= 2 && id === 'qwen4-35b-a3b' && caps.replica_option);
        el('replica-settings').hidden = !offer;
        if (offer) {
            const issue = replicaIssue();
            const select = el('replica-lanes'), triple = draft.inference?.replica_count === 3;
            select.value = triple ? first + ':3' : first || 0;
            for (const option of select.querySelectorAll('[data-pair]'))
                option.hidden = draft.gpus.length !== 2;
            for (const option of select.querySelectorAll('[data-triple]'))
                option.hidden = !option.selected && (!caps.triple_replica_option || draft.gpus.length < 3);
            select.disabled = app.busy() || (!active && !!issue);
            put('replica-note', issue || (triple ? '首卡 A 组，中间 B 组，末卡 C 组仅接一路。' : '首卡 A 组，其余 B 组。') +
                '每组常驻 40 层，均分 CPU、内存和锁页额度。各路上下文独立。');
        }
        el('goal').disabled = active;
        el('goal').value = active ? 'replicas' : draft.goal;
        const poolHidden = active || ((flash || bonsai) && draft.kv_pool_tokens === 0);
        el('kv_pool_tokens').parentElement.hidden = el('pool-hint').hidden = !!poolHidden;
        const pool = poolHidden ? '' : draft.kv_pool_tokens > 0 ?
            ` · ${number(draft.parallel)} 路共用 ${number(draft.kv_pool_tokens)} token` : '、共享池';
        const mode = adaptive ? '已允许自适应 KV' : '历史精度 · FP32';
        put('advanced-label', (active ? inference.summary(draft) + ' · ' : offer ? '多副本、' : '') + mode + pool + '、输出、预留与端口');
        el('preset-2').hidden = flash;
        el('parallel').disabled = active || (flash && draft.parallel === 1);
        el('context').max = active || flash || bonsai ? 262144 : 2147483647;
        put('gpu-heading', bonsai ? '单卡显存上限' : '设备与显存上限');
        for (const input of el('gpu-list').querySelectorAll('[data-gpu]')) {
            input.disabled = !input.checked && draft.gpus.length >= (bonsai ? 1 : 4);
        }
    }

    function savedBoost(state) {
        const task = state.task;
        if (!dirty && task?.action === 'load_config' && task.status === 'done' && key(draft) === key(state.config))
            return task.result?.saved_boost;
    }
    function computeControls(state, model, plan) {
        const mixed = inference.mixed(draft), fast = el('compute-performance'), daily = el('compute-daily');
        const saved = savedBoost(state);
        el('compute-choice').classList.toggle('restore-boost', !!saved);
        put('compute-daily',saved ? '按日用预览' : '日用 · 严格');
        if (saved) {
            el('compute-choice').hidden = false;
            daily.disabled = fast.disabled = el('preview').disabled;
            daily.removeAttribute('aria-pressed');
            fast.removeAttribute('aria-pressed');
            put('compute-performance','恢复 Boost 并预览');
            put('compute-note',`「${saved.name}」保存时使用 ${saved.matmul}。当前为日用档，恢复 Boost 可能改变回答。`);
            return;
        }
        const issue = inference.performanceIssue(draft,state,model);
        const flash = model === 'qwen3.8-flash-next-q8g' || inference.flashBoost(draft);
        el('compute-choice').hidden = !mixed && !!model && !flash && model !== 'qwen4-35b-a3b';
        put('compute-performance',flash ? 'Flash Boost · 实验' : '高性能 · 实验');
        daily.setAttribute('aria-pressed',!mixed);
        fast.setAttribute('aria-pressed',mixed);
        daily.disabled = app.busy();
        fast.disabled = app.busy() || (!mixed && (!!issue || !plan));
        let hint;
        if (flash) {
            hint = !plan ? '预览预算后核对 Flash Boost 是否可用。' : issue || (mixed ?
                '已选 flash-iq。大块预填可使用 IQ 专家计算，回答可能变化。' :
                '当前方案支持 Flash Boost。切换会重新核算，回答可能变化。');
        } else if (mixed) {
            const sm = state.devices.find(d => d.gpu === draft.gpus[0]?.gpu)?.sm;
            const path = draft.inference.matmul === 'guarded' ? '大块预填采用两段和三段整数补偿，短块保留 FP32。' :
                '前 20 层采用 FP32，后续可用三段整数补偿，末 12 层可用 FP16 投影。';
            hint = path + inference.performanceHint(plan,sm) + '回答可能变化。';
        } else {
            hint = issue || (!plan ? '预览预算后可切换高性能档。' : prefill.enabled(draft) ?
                '高性能档将使用分阶段驻留，窗口固定为 4,096 行。回答可能变化。' :
                '高性能预填采用 ' + state.capabilities.performance_mode + '，可能改变回答。');
        }
        const old = state.service.config;
        const restart = old && ((old.inference?.matmul || 'strict') !== (draft.inference?.matmul || 'strict') ||
            (old.kv_format ?? 'f32') !== draft.kv_format);
        put('compute-note',hint + (restart ? ' 运行中的服务沿用原精度设置。停止服务并重新启动后生效。' : ''));
    }

    function problem(state) {
        if (!state.capabilities.engine) return '未检测到本机引擎。请用 --ae 指定安装的程序。';
        if (!state.capabilities.server) return '当前引擎未启用本地服务，无法预览或启动。';
        if (!draft.weights.trim()) return state.capabilities.pick_weights ? '请选择本机 GGUF 文件或分片目录。' : '请粘贴模型完整路径，或用 --weights 指定权重。';
        if (!draft.gpus.length) return '至少选择一张显卡，最多可选四张。';
        if (draft.gpus.some(g => !state.devices.some(d => d.gpu === g.gpu))) return '已选显卡不可用，请重新探测并选择设备。';
        if (draft.kv_format === 'adaptive') {
            const issue = inference.kvIssue(draft,modelId(state),state.capabilities);
            if (issue) return issue;
        } else if (draft.kv_format !== 'f32') return '请选择 FP32 或自适应 KV。';
        if (draft.inference?.replica_lanes) {
            const issue = replicaIssue();
            if (issue) return issue;
        }
        if (draft.inference?.wide_cache) {
            const issue = inference.wideIssue(draft);
            if (issue) return issue;
        }
        if (prefill.enabled(draft)) {
            const issue = prefill.constraint(draft,state.devices);
            if (issue) return issue;
            if (!el('helper-split').validity.valid) return '副卡层数须为 2–39 的整数，留空自动分配。';
        }
        if (draft.context > Number(el('context').max)) return '此模型每路上下文最多为 262,144 token。';
        if (draft.max_tokens >= draft.context) return '输出上限须小于每路上下文，请调整高级设置。';
        if (draft.pinned_mib > draft.ram_mib) return '锁页内存已超出总内存上限，请调低锁页内存。';
        const {kv_pool_tokens:pool,context,parallel} = draft;
        if (pool && (parallel < 2 || context <= 2048)) return '共享 KV 池要求多路且每路上下文大于 2,048。填 0 可关闭。';
        const max = Math.ceil(context / 64) * 64 * parallel;
        if (pool && (pool % 64 || pool < context || pool > max)) return `共享 KV 池应在 ${number(context)}–${number(max)} 之间，取 64 的倍数。`;
        const invalid = el('limits').querySelector('input:invalid');
        if (invalid) {
            const name = labels[invalid.name] || invalid.getAttribute('aria-label') || '数值';
            return name + ' · ' + invalid.validationMessage;
        }
        return '';
    }
    function preview(state) {
        const ready = current(state), plan = ready ? state.plan : null;
        const manual = draft.codec_policy && draft.codec_policy !== 'baseline';
        const fixed = prefill.needsPhase(draft,state.devices);
        const model = modelId(state);
        modelControls(model,state.capabilities);
        const wide = draft.inference?.wide_cache;
        const goalHint = wide && draft.inference.batch_verify && draft.parallel > 1
            ? (draft.goal === 'decode' ? '优先让正在写的请求连续生成，后到请求可能等待更久' :
                '合并后到的请求，减少整体等待。想让首路更早写完，可选「连续生成」')
            : goalHelp[draft.goal];
        const replicas = draft.inference?.replica_lanes;
        prefill.render(draft,state,wide || replicas ? null : model);
        const review = cutCard(state,false);
        el('deploy-cut-card').hidden = !review;
        write('deploy-cut-card',review);
        const custom = inference.custom(draft);
        const showCost = ready && inference.priced(draft);
        const cache = plan?.prefill_helper && !showCost ?
            prefill.reserves(plan,!prefill.enabled(draft) && state.bunny.trial,!!review) : '';
        const enabled = canStart(state);
        const warning = problem(state);
        const total = draft.gpus.reduce((sum,g) => sum + g.vram_mib,0) * 2**20;
        const over = draft.gpus.map(g => {
            const d = state.devices.find(d => d.gpu === g.gpu);
            if (!hasNumber(d?.free_bytes)) return;
            const room = Math.floor(d.free_bytes / 2**20) - draft.reserve_mib;
            if (g.vram_mib > room) return {gpu:g.gpu,room,short:g.vram_mib-room};
        }).filter(Boolean);
        const busy = app.busy();
        const computing = busy && state.task?.action === 'plan';
        const refused = !ready && state.task?.action === 'plan' && state.task.status === 'error' &&
            (submitted?.key === key(draft) || (!dirty && key(state.config) === key(draft)));
        const failed = refused && (!state.task.code || ['engine_error','budget_shortfall'].includes(state.task.code)) &&
            /feasible|budget|alloc|memory|capacity|fit|预算|显存|内存|容量/i.test(state.task.message);
        const fallback = refused && manual && state.codec_baseline;
        el('preview').disabled = busy || !!warning;
        computeControls(state,model,plan);
        el('forecast').dataset.mode = ready ? 'plan' : 'draft';
        el('preview').classList.toggle('primary', !ready);
        el('start').hidden = !enabled;
        el('start').disabled = !ready || busy || !!warning;
        el('service-shortcut').hidden = enabled;
        presets.forEach(([,goal,context,parallel],i) => {
            el('preset-'+i).setAttribute('aria-pressed', draft.goal === goal && draft.context === context && draft.parallel === parallel && !draft.kv_pool_tokens);
        });
        el('cap-vram').disabled = !draft.gpus.some(g => g.vram_mib > 8192);
        const summary = ready ? `计划占用 ${memory(plan.vram_bytes)} 显存 · ${laneLabel(plan)}` :
            state.plan ? '配置已修改，请重新预览' : `已选 ${draft.gpus.length} 张显卡 · 限额合计 ${memory(total)}`;
        put('budget-summary', warning || summary);
        el('budget-summary').classList.toggle('warning', !!warning);
        el('preview').title = warning || '仅核算分配方案，保留当前服务';
        el('probe').disabled = busy;
        el('open-library').disabled = busy;
        el('open-library').hidden = !Array.isArray(state.presets);
        library.quick(state.presets,busy);
        for (const button of el('model-tools').querySelectorAll('[data-pick]')) button.disabled = busy;
        el('restore').disabled = !dirty;
        const missing = draft.gpus.filter(g => !state.devices.some(d => d.gpu === g.gpu));
        put('model-identity', model ? models.name(model) : '');
        put('deploy-download',qwenDownload.label(state.download));
        limits();
        const phase = computing ? '核算中' : ready ? '已核算' : refused ? '未通过' : state.plan ? '已修改' : '待核算';
        stackPortrait.update(draft,state.devices,plan,model,phase);
        write('forecast', html`${ready ? html`<p class="identity">${models.name(model)}</p>` : ''}
            <p class="goal-line">${replicas ? html`<strong>${inference.summary(draft)}</strong>　${draft.inference.replica_count === 3 ?
                '首尾两卡各自独立，中间卡组成一组' : '首卡独立，其余卡组成第二组'}` :
                ready && ((!manual && !custom) || state.capabilities.bunny_v2) && state.bunny.trial ?
                html`<strong>Bunny · ${bunny.profile(state.bunny.profile)}</strong>　按已应用的策略分配` :
                html`<strong>${goals[draft.goal]}</strong>　${goalHint}`}</p>
            ${ready ? html`${describePlan(plan, draft, state.devices)}
                <dl class="facts plan-facts">
                    ${contextFacts(plan,draft)}
                    <dt>计算档</dt>
                    <dd>${plan.matmul === 'strict' || !plan.matmul ? '日用 · 严格' :
                        plan.matmul === 'flash-iq' ? 'Flash Boost · flash-iq' : '高性能 · ' + plan.matmul}</dd>
                    <dt>每卡预留</dt><dd>${memory(draft.reserve_mib * 2**20)}</dd>
                    <dt>预填窗口</dt><dd>${plan.replicas ? plan.replicas.map(p => number(p.prefill_window)).join(' / ') : number(plan.prefill_window)} 行</dd>
                    ${hasNumber(plan.peak_pinned_bytes ?? plan.pinned_bytes) ? html`<dt>锁页峰值</dt><dd>${memory(plan.peak_pinned_bytes ?? plan.pinned_bytes)}</dd>` : ''}
                </dl>
                ${review ? cache : ''}
                ${storagePolicy.render(plan,state)}
                <div class="row forecast-tail"><small>驱动和系统缓存另计。</small>
                    ${state.command ? html`<button class="link" id="copy-command" title="含本机路径，请勿直接分享"
                        aria-live="polite" ${disabled(busy)}>复制预览命令（含本机路径）</button>` : html`<small>实际耗时见运行页。</small>`}
                </div>` :
                html`<div class="estimate">
                    <div class="row"><h3>显存分配上限</h3>${draft.gpus.length ? html`<small>限额 / 总显存</small>` : ''}</div>
                    ${draft.gpus.map(({gpu,vram_mib},i) => {
                        const d = state.devices.find(d => d.gpu === gpu), bytes = vram_mib * 2**20;
                        const free = d?.free_bytes, capacity = d?.vram_bytes;
                        const available = hasNumber(free) ? Math.max(0,free - draft.reserve_mib * 2**20) : null;
                        const excess = bytes > available && hasNumber(available);
                        return html`<button class="estimate-row" data-edit-gpu="${gpu}" ${disabled(!d)}
                            title="调整 GPU ${gpu} 显存上限" style="--device:${hardware.colors[i]}">
                            <span class="row"><strong>GPU ${gpu} · ${d ? gpuName(d) : '未探测到'}</strong>
                            <span>${usedOf(bytes,capacity)}</span></span>
                            <span class="budget-track"><i style="width:${pct(bytes,capacity)}%"></i>
                            ${hasNumber(available) ? html`<em style="left:${pct(available,capacity)}%"></em>` : ''}</span>
                            <span class="row fine"><span>${i ? '副卡 ' + i : '主卡'}</span>
                            <span class="${excess ? 'warning' : ''}">${hasNumber(available) ?
                                (excess ? '超出 ' : '可再分配 ') + memory(Math.abs(available-bytes)) : '空闲量未知'}</span></span>
                        </button>`;
                    })}
                    <p>${draft.gpus.length ? '竖线标出上次探测的空闲显存扣除预留后的可用量。点击设备调整限额。' : '先选一张主卡。再选其他显卡，可交换主副卡顺序。'}</p>
                </div>`}
            ${!ready ? cutEditor.preview(draft) : ''}
            ${fallback ? html`<div class="caution"><p>「${storagePolicy.title(draft.codec_policy)}」未通过，以下为同预算的默认方案。</p>
                <button class="link" id="retry-baseline">切回默认并重新预览</button></div>${storagePolicy.render(fallback,state)}` :
                !ready && !computing && manual && !fixed ? html`<div class="caution"><p>配置指定「${storagePolicy.title(draft.codec_policy)}」，需重新预览。</p>
                <button class="link" id="default-policy">改回默认分配</button></div>` : ''}
            ${!ready && inferenceNote ? html`<p class="hint">${inferenceNote}</p>` : ''}
            ${kvReset ? html`<p class="hint">权重或显卡已变，历史精度已恢复 FP32。可在高级设置中重新选择。</p>` : ''}
            ${!ready && draft.kv_format !== 'f32' ? html`<div class="caution">
                <p>${inference.kvIssue(draft,model,state.capabilities) || '已允许自适应 KV，历史精度可能影响回答。预览可查看各层分配。'}</p>
                <button class="link" id="reset-kv">改回 FP32</button></div>` : ''}
            ${!ready && !busy && custom && !review ? html`<div class="caution"><p>保留设置 · ${inference.summary(draft)}。预览时将重新核验。</p>
                ${wide ? html`<button class="link" id="drop-wide">仅关闭大窗口</button>` : ''}
                ${draft.inference?.cpu_experts ? html`<button class="link" id="drop-cpu" ${disabled(!!warning)}>${draft.codec_policy === 'elastic' ?
                    '关闭 CPU 协助并预览默认分配' : '仅关闭 CPU 协助并预览'}</button>` : ''}
                ${draft.inference?.ahead ? html`<button class="link" id="drop-ahead" ${disabled(!!warning)}>仅关闭提前验证并预览</button>` : ''}
                ${draft.inference?.rt_chain ? html`<button class="link" id="drop-chain" ${disabled(!!warning)}>切回 RT 单步并预览</button>` : ''}
                ${draft.inference?.duet ? html`<button class="link" id="drop-duet" ${disabled(!!warning)}>仅关闭双流交错并预览</button>` : ''}
                ${draft.inference?.batch_verify ? html`<button class="link" id="drop-verify" ${disabled(!!warning)}>仅关闭联合验证并预览</button>` : ''}
                ${fixed ? '' : html`<button class="link" id="retry-engine" ${disabled(!!warning)}>跟随目标并重新预览</button>`}</div>` : ''}
            ${!ready && policyReset ? html`<p class="hint">原驻留策略已恢复为默认分配。重新预览后可再选策略。</p>` : ''}
            ${over.length ? html`<div class="caution"><p>按上次探测的空闲显存，计入每卡预留后，
                ${over.map(g => `GPU ${g.gpu} 差 ${number(g.short)} MiB`).join('，')}。</p>
                ${over.some(g => g.room < 1) ? html`<p>预留后没有可分配空间。请释放显存后重新探测，或换卡。</p>` :
                    html`<button class="link" id="fit-free">按空闲量调低限额</button>`}</div>` : ''}
            ${adjustment ? html`<button class="link" id="undo-budget">撤销本次预算调整</button>` : ''}
            ${failed && /pinned|锁页/i.test(state.task.message) ? html`<div class="caution">
                <p>${prefill.enabled(draft) ? '可先缩小预填窗口，或' : '请'}在内存总上限内调整锁页预算。</p>
                <button class="link" id="edit-pinned">调整锁页上限</button></div>` :
            failed ? html`<div class="caution"><p>可先减少缓存占用，再预览。若权重本身装不下，请改选更小的模型或提高限额。</p>
                ${draft.parallel > 1 || draft.context > shorter() ? html`<button class="link" id="reduce">${[
                    draft.parallel > 1 && '改用单路', draft.context > shorter() && '上下文缩至 ' + number(shorter())
                ].filter(Boolean).join(' · ')}</button>` : ''}</div>` : ''}
            ${missing.length ? html`<button class="link" id="drop-missing">移除未探测到的设备</button>` : ''}`);
        const compare = ready && state.codec_baseline;
        const prior = previousPlan?.for === key(draft) && state.task?.action === 'plan' ? previousPlan.plan : null;
        const details = showCost ? inference.cost(state,prior) : !review && cache ?
            html`<section class="panel helper-budget">${cache}</section>` : '';
        const handoff = ready && state.capabilities.bunny_handoff;
        el('next-step').hidden = !compare && !details && !state.capabilities.bunny_v2 && !handoff &&
            Boolean(manual || custom || (model && model !== 'qwen4-35b-a3b') || draft.gpus.length > 2);
        write('next-step', html`${details}${compare ? storagePolicy.cost(state) : ''}
            ${handoff || (ready && state.capabilities.bunny_v2) || !(compare || details) ? html`<a class="bunny-link" href="#bunny">${icon('bunny')} <span><strong>自动调优</strong>
            <small>${handoff ? '查看需暂时交给 Bunny 的选项 · 可恢复' : '同预算对照 · 两份独立复测 · 手动应用'}</small></span>${icon('arrow')}</a>` : ''}`);
    }
    function render(state) {
        if (!el('limits')) init(state);
        const config = key(state.config);
        const loaded = ['load_config','import_config'].includes(state.task?.action) && state.task.status === 'done' &&
            loadedTask !== state.task.id;
        if (loaded) { loadedTask = state.task.id; previousPlan = cutReview = null; }
        if (!draft || loaded) reset(state);
        else if (draft.kv_format === 'adaptive' && kvDevices !== deviceKey(state)) {
            resetKv();
            invalidate();
        } else if (accepted(state) || (config !== lastConfig && !dirty)) reset(state);
        lastConfig = config;
        const d = state.diagnostics.find(item => item.level !== 'info' && item.code !== state.task?.code &&
            !(state.plan?.prefill_helper && ['helper_context','helper_experiment'].includes(item.code)) &&
            !state.task?.result?.notes?.includes(item.message));
        write('deploy-diag', d ? html`<div class="banner ${d.level === 'error' ? 'danger' : ''}">${icon('alert')}<div>${d.message}</div><button class="link" data-diag>诊断</button></div>` : '');
        const host = state.host, inventory = [];
        if (host.physical_cores) inventory.push(number(host.physical_cores) + ' 物理核');
        if (hasNumber(host.available_bytes)) inventory.push('可用内存 ' + gib(host.available_bytes) + ' GiB');
        else if (hasNumber(host.ram_bytes)) inventory.push('总内存 ' + gib(host.ram_bytes) + ' GiB');
        put('host-info', inventory.join(' · ') || '尚未取得主机信息');
        devices(state);
        preview(state);
    }
    const cutKey = (config,state) => JSON.stringify([key(config),state.capabilities.engine,
        config.gpus.map(g => state.devices.find(d => d.gpu === g.gpu)?.pci)]);
    function cutContext(state) {
        const config = dirty && draft ? draft : state.config;
        const ready = current(state);
        const active = !['stopped','unloaded'].includes(state.service.status);
        const fresh = ready && state.capabilities.prefill_cuts && state.prefill_advice;
        const review = cutReview && cutReview.target === cutKey(config,state) &&
            [cutReview.base,cutReview.target].includes(cutKey(state.config,state)) ? cutReview : null;
        const previous = fresh ? null : review;
        const advice = fresh || previous?.advice;
        const sample = review?.advice;
        const earlier = fresh && sample && fresh.input_tokens === sample.input_tokens &&
            fresh.window === sample.window ?
            sample.candidates.find(c => cutEditor.same(c.cuts,fresh.original)) : null;
        const failed = state.task?.action === 'plan' && state.task.status === 'error';
        const canPlan = !active && !app.busy() && (!el('limits') || !problem(state));
        return {config,plan:ready ? state.plan : null,ready,active,advice,earlier,previous,failed,canPlan};
    }
    function cutCard(state,runtime) {
        if (!state.prefill_advice && !cutReview) {
            const helper = state.plan?.prefill_helper;
            if (runtime && state.service.status === 'ok' && state.capabilities.prefill_cuts &&
                helper?.following?.length && key(state.service.config) === key(state.config) &&
                state.config.context > helper.minimum_tokens) {
                return html`<p class="cut-help">发送至少 ${number(helper.minimum_tokens)} token 的全新纯文本。
                    完成跨卡预填后，可按各卡实测用时重算切点。</p>`;
            }
            return '';
        }
        return cutEditor.card(cutContext(state),runtime);
    }
    function cutAction(action) {
        const state = app.state;
        if (app.busy() || !state) return;
        render(state); // The runtime page can be opened before the deployment form.
        const ctx = cutContext(state), {config,previous,advice} = ctx;
        const source = cutKey(config,state);
        if (!prefill.enabled(config)) return;
        function apply(next) {
            const now = app.state, live = cutContext(now);
            if (source !== cutKey(live.config,now) || live.advice?.request_id !== advice?.request_id ||
                app.busy() || live.active !== ctx.active) {
                notice('预算、服务或最近实测已变化，请重新选择切点。');
                return;
            }
            const issue = inference.mixed(config) && prefill.cutIssue(config,now.devices,next || []);
            if (issue) return notice(issue);
            const value = {...config.inference};
            if (next) value.cuts = next;
            else delete value.cuts;
            const target = {...config,inference:value};
            if (live.ready && key(target) === key(now.config)) {
                cutReview = null;
                reset(now);
                app.paint();
                return;
            }
            // A recommendation is temporary. Keep the original automatic/manual choice only for this comparison.
            if (action === 'undo' || action === 'auto') cutReview = null;
            else if (action !== 'preview' && (ctx.ready || previous)) {
                const original = previous ? previous.original : advice?.automatic ? null : config.inference.cuts;
                cutReview = {base:cutKey(now.config,now),target:cutKey(target,now),advice,original,next,
                    vram:previous ? previous.vram : now.plan.vram_bytes};
            }
            if (live.canPlan && action !== 'auto') {
                if (el('deploy').hidden) location.hash = 'deploy';
                quote({inference:value});
            } else {
                draft.inference = value;
                dirty = true;
                submitted = previousPlan = null;
                app.paint();
            }
        }
        if (action === 'edit') cutEditor.open(ctx,apply);
        if (action === 'suggest' && advice?.candidates.length) apply(advice.candidates[0].cuts);
        if (action === 'undo' && previous) apply(previous.original);
        if (action === 'preview' && previous) apply(previous.next);
        if (action === 'auto') apply(null);
    }
    // Other views can preview a new configuration while this form is hidden.
    function accepted({task,config,plan}) {
        return !!(submitted && plan && task?.action === 'plan' && task.status === 'done' &&
            task.id !== submitted.after && submitted.key === key(draft) &&
            (!task.result?.config || key(task.result.config) === key(config)));
    }
    function matches(state) {
        if (accepted(state)) reset(state);
        return !dirty;
    }
    return {render,picked,cutCard,cutAction,configKey:key,matches};
})();
