'use strict';

const nxDeploy = (() => {
    const FIELDS = ['cores','ram_mib','context','parallel','max_tokens','kv_pool_tokens','pinned_mib','reserve_mib','port'];
    const LABELS = {cores:'CPU 物理核', ram_mib:'内存上限 · MiB', context:'单路上下文 · token', parallel:'并发路数',
        max_tokens:'输出上限 · token', kv_pool_tokens:'共享 KV 池 · token', pinned_mib:'锁页内存 · MiB', reserve_mib:'每卡预留 · MiB', port:'端口 · 0 自动'};
    const PRESETS = [['日常 8K','balanced',8192,1], ['长文 32K','prefill',32768,1], ['并发四路','throughput',8192,4]];
    const INTENT = 'ae.studio.intent.v1';
    let root, draft = null, planning = null, lastError = '', review = '';
    // Notes left by automatic option changes, and the plan a re-quote is compared against.
    let note = '', policyReset = false, kvReset = false, prior = null;

    const key = c => c && JSON.stringify([c.weights, c.goal, c.kv_format ?? 'f32', c.codec_policy || 'baseline',
        JSON.stringify(c.inference || {}), ...FIELDS.map(k => c[k] ?? 0), c.gpus.map(g => [g.gpu, g.vram_mib])]);
    // Bind a draft to physical devices. Free memory changes between probes and is not an identity.
    const cardKey = d => d?.identity || ((d?.pci || d?.uuid) ?
        JSON.stringify([d.pci, d.uuid, d.name, d.sm, d.vram_bytes]) : null);
    const inventoryKey = s => JSON.stringify([s.capabilities.engine, s.host.cuda, s.host.driver,
        s.devices.map(d => [d.gpu, cardKey(d)])]);
    // Persist drafts by confirmed physical identity and config, not by the
    // transient ability to submit an action. Pending actions use a stricter key.
    const draftKey = (s, c = s.config) => JSON.stringify([key(c), inventoryKey(s)]);
    const setupKey = (s, c = s.config) => nxOpt.inventoryIssue(s) ?
        JSON.stringify([draftKey(s,c), 'inventory_stale']) : draftKey(s,c);
    const base = s => draft || s.config;
    const clean = s => !review && key(base(s)) === key(s.config);
    const current = s => Boolean(s.plan && !planning && clean(s) && !nxOpt.inventoryIssue(s));
    const launchable = s => s.capabilities.server && current(s) && nxFacts.canStart(s) && !nxOpt.problem(s, s.config);
    const maxMib = d => Math.floor(d.vram_bytes / 2**20);
    const gpuRoom = (d, reserve) => Math.max(0,
        Math.floor(Math.min(d.vram_bytes, d.free_bytes ?? d.vram_bytes) / 2**20) - (reserve || 0));
    const idOf = (s, c) => nxOpt.selectedModel(s,c);
    const active = s => !['stopped','unloaded'].includes(s.service.status);
    const shorter = c => Math.min(c.context, Math.max(2048, c.max_tokens + 1, Math.floor(c.context / 2)));
    const savedBoost = s => clean(s) && s.task?.action === 'load_config' && s.task.status === 'done' ? s.task.result?.saved_boost : null;

    function edit(change, {adapt = true} = {}) {
        // A recommendation can already have changed the card order before its first quote.
        const s = nx.state, before = base(s);
        draft = structuredClone(before);
        change(draft);
        if (adapt) {
            const policy = draft.codec_policy;
            note = nxOpt.adapt(draft, before, s) || note;
            if (policy !== draft.codec_policy) policyReset = draft.codec_policy === 'baseline';
            if (nxOpt.helperOn(before) && nxOpt.mixed(before) && !nxOpt.mixed(draft)) note ||= '分段设置已变，计算档已恢复日用。';
            if (before.weights === draft.weights && before.inference?.stage_cuts && !draft.inference?.stage_cuts) review = '';
        }
        lastError = '';
        prior = null;
        render(s);
    }
    function apply(config) {
        draft = config ? structuredClone(config) : null;
        prior = null;
        lastError = review = note = '';
        policyReset = kvReset = false;
        render(nx.state);
    }
    const reset = () => apply(null);
    // Device identity or order changed: drop choices tied to the old layout.
    function reorder(c) {
        if (c.kv_format === 'adaptive') { c.kv_format = 'f32'; kvReset = true; }
        const v = c.inference;
        if (v?.replica_lanes) { c.inference = {}; note = '显卡或顺序已变，请重新选择副本分组。'; }
        if (v?.cuts && v.cuts.length + 1 === c.gpus.length) { delete v.cuts; note = '显卡或顺序变化，已改回自动分段并保留每卡限额。'; }
    }
    function picked(weights) {
        if (weights == null || weights === base(nx.state).weights) return;
        review = '权重已更换，请重新预览。';
        edit(c => {
            if (Object.keys(c.inference || {}).length || c.codec_policy !== 'baseline' || c.kv_format !== 'f32')
                review = '权重已更换，推理与驻留设置已恢复默认，历史精度已恢复 FP32。请重新预览。';
            Object.assign(c, {weights, inference:{}, codec_policy:'baseline', kv_format:'f32'});
            if (nxOpt.selectedModel(nx.state,c) === nxOpt.FLASH) {
                c.parallel = 1; c.kv_pool_tokens = 0;
                if (c.context > 262144) c.context = 262144;
                if (c.max_tokens >= c.context) c.max_tokens = Math.floor(c.context / 4);
            }
        });
    }
    function readHelper(c) {
        const {mtp = 'engine', lookup = null, cuts} = c.inference || {};
        const plain = {model_id:nxOpt.QWEN, mtp, lookup};
        if (!root.querySelector('#dp-helper').checked) {
            c.inference = mtp === 'engine' && lookup == null ? {} : plain;
            return;
        }
        if (c.inference?.stage_cuts) note = '已启用长文分段预填，固定分层已关闭。';
        const field = root.querySelector('#dp-helper-split'), math = c.inference?.matmul;
        const split = c.gpus.length === 2 && field?.value ? field.valueAsNumber : null;
        c.inference = {...plain, prefill_helper:true, window:Number(root.querySelector('#dp-helper-window')?.value) || null, split};
        if (cuts) c.inference.cuts = cuts;
        if (math && c.inference.window === 4096) c.inference.matmul = math;
    }

    function mount(node) {
        root = node;
        const field = name => html`<label class="f"><span>${LABELS[name]}</span>
            <input type="number" id="dp-${name}" data-field="${name}" inputmode="numeric" required
                min="${['pinned_mib','reserve_mib','port','kv_pool_tokens'].includes(name) ? 0 : 1}" max="${name === 'parallel' ? 8 : name === 'port' ? 65535 : 2147483647}"></label>`;
        root.innerHTML = esc(html`<div id="dp-diag"></div><form class="g" id="dp-form" autocomplete="off" novalidate>
            <div class="c7 stack">
                <section class="p" id="dp-model">
                    <div class="ph"><span class="pi">01</span><h2>模型权重</h2><span class="en">MODEL</span>
                        <div class="tools"><button type="button" class="b sm ghost" data-opt="models">${ic('file')} 模型说明</button>
                            <button type="button" class="b sm ghost" id="dp-library">${ic('library')} 配置库</button></div></div>
                    <label class="f"><span>本机 GGUF 文件或分片目录</span>
                        <input id="dp-weights" class="mono" required spellcheck="false" placeholder="粘贴本机路径，或从配置库载入" dir="auto"></label>
                    <div class="row" style="margin-top:10px" id="dp-pick"></div>
                    <div class="divider"></div>
                    <div class="row between" style="margin-bottom:8px"><span class="lab">优化目标</span><span class="small muted" id="dp-goal-help"></span></div>
                    <div class="seg" id="dp-goal" role="group" aria-label="优化目标"></div>
                    <div id="dp-offers"></div>
                </section>
                <section class="p" id="dp-cards">
                    <div class="ph"><span class="pi">02</span><h2>显卡与显存上限</h2><span class="en">DEVICE GRANTS</span>
                        <div class="tools"><button type="button" class="b sm ghost" id="dp-probe">${ic('refresh')} 重新探测</button></div></div>
                    <p class="note" style="margin:-6px 0 4px"><b id="dp-selection"></b>第一张为主卡。上限按 MiB 计，竖线为探测时扣除预留后的可用量。</p>
                    <div id="dp-filter" class="gpu-filter" hidden></div>
                    <div id="dp-devices"></div>
                    <div id="dp-room" role="status"></div>
                </section>
                <section class="hw-readout" id="dp-hardware" aria-label="本机测速" hidden></section>
                <section class="p" id="dp-budget">
                    <div class="ph"><span class="pi">03</span><h2>容量上限</h2><span class="en">CAPACITY</span>
                        <div class="tools"><span class="lab" id="dp-host"></span></div></div>
                    <div class="chips" id="dp-presets" style="margin-bottom:14px">
                        ${PRESETS.map(([name,,context,lanes], i) => html`<button type="button" data-preset="${i}">${name}
                            <small class="ng-tip">每路 ${fmt.tokens(context)} · ${lanes} 路</small></button>`)}
                        <button type="button" data-cap="8192" title="将已选显卡的上限各自收紧到 8 GiB 以内">每卡 ≤ 8 GiB</button>
                    </div>
                    <div id="dp-v100"></div>
                    <div class="fields">${['cores','ram_mib','context','parallel'].map(field)}</div>
                    <div id="dp-pin-note" role="status"></div>
                    <div id="dp-stages"></div>
                    <details class="fold" id="dp-adv" style="margin-top:8px"><summary id="dp-adv-label">输出、共享 KV 池、内存预留、历史精度与端口</summary>
                        <div class="fields">${['max_tokens','kv_pool_tokens','pinned_mib','reserve_mib','port'].map(field)}
                            <label class="f" id="dp-kv-wrap"><span>历史精度</span><select id="dp-kv"></select></label></div>
                        <p class="note" id="dp-kv-note"></p>
                        <p class="note"><span id="dp-pool-hint">共享 KV 池填 0 关闭，多路时可填写总额度。</span>上下文包含输入和输出。锁页内存计入内存上限。</p>
                    </details>
                </section>
                <section class="p" id="dp-opts-panel">
                    <div class="ph"><span class="pi">04</span><h2>推理设置</h2><span class="en">ENGINE OPTIONS</span>
                        <div class="tools"><span class="lab" id="dp-opts-tag"></span></div></div>
                    <div id="dp-opts"></div>
                </section>
            </div>
            <div class="c5 sticky"><section class="p dark" id="dp-plan"></section></div>
        </form><div id="ng-actions" hidden></div>`);

        const form = root.querySelector('#dp-form');
        form.addEventListener('input', event => {
            const t = event.target;
            if (t.id === 'dp-weights') return picked(t.value.trim().replace(/^"(.+)"$/, '$1'));
            if (t.dataset.field) edit(c => { c[t.dataset.field] = t.valueAsNumber; });
            if (t.dataset.vram) {
                const gpu = Number(t.dataset.vram);
                edit(c => { c.gpus.find(g => g.gpu === gpu).vram_mib = t.value ? t.valueAsNumber : null; });
            }
            if (t.id === 'dp-helper-split') edit(readHelper);
        });
        form.addEventListener('change', event => {
            const t = event.target;
            if (t.id === 'dp-kv') return edit(c => { c.kv_format = t.value; kvReset = false; }, {adapt:false});
            if (t.id === 'dp-helper' || t.id === 'dp-helper-window') return edit(readHelper);
            if (t.id === 'dp-replicas') {
                const [lanes, count] = t.value.split(':').map(Number);
                return edit(c => {
                    c.inference = lanes ? {model_id:nxOpt.QWEN, replica_lanes:lanes} : {};
                    if (count) c.inference.replica_count = count;
                    if (lanes) c.parallel = nxOpt.replicaParallel(lanes);
                    note = '';
                });
            }
            if (!t.dataset.grant) return;
            const gpu = Number(t.dataset.grant), d = nx.state.devices.find(x => x.gpu === gpu);
            edit(c => {
                reorder(c);
                if (t.checked) c.gpus.push({gpu, vram_mib:Math.max(1, gpuRoom(d, c.reserve_mib))});
                else c.gpus = c.gpus.filter(g => g.gpu !== gpu);
            });
        });
        form.addEventListener('click', event => {
            const b = event.target.closest('button');
            if (!b) return;
            if (b.dataset.opt) return option(b.dataset.opt);
            if (b.dataset.goal) edit(c => { c.goal = b.dataset.goal; });
            if (b.dataset.preset) {
                const [, goal, context, parallel] = PRESETS[b.dataset.preset];
                edit(c => {
                    Object.assign(c, {goal, context, parallel, kv_pool_tokens:0});
                    if (c.max_tokens >= context) {
                        c.max_tokens = context / 2;
                        nx.notice('已将输出上限调至 ' + fmt.num(c.max_tokens) + ' token，为输入留出一半上下文。');
                    }
                });
            }
            if (b.dataset.cap) edit(c => c.gpus.forEach(g => { g.vram_mib = Math.min(g.vram_mib, Number(b.dataset.cap)); }));
            if (b.dataset.move) {
                const [gpu, step] = b.dataset.move.split(':').map(Number);
                edit(c => {
                    const i = c.gpus.findIndex(g => g.gpu === gpu), j = i + step;
                    if (i < 0 || j < 0 || j >= c.gpus.length) return;
                    reorder(c);
                    [c.gpus[i], c.gpus[j]] = [c.gpus[j], c.gpus[i]];
                });
            }
            if (b.dataset.pick) nx.act('pick_weights', {kind:b.dataset.pick}, task => {
                if (task.status === 'done') picked(task.result?.weights);
            });
            if (b.id === 'dp-download') nxDownload.open();
            if (b.id === 'dp-recommend') recommend();
            if (b.id === 'dp-v100-compare') recommend(null, voltaBudget(nx.state, base(nx.state)));
            if (b.id === 'dp-calibrate') calibrate();
            if (b.id === 'dp-probe') nx.act('refresh');
            if (b.id === 'dp-library') library();
            if (b.id === 'dp-quote') quote();
            if (b.id === 'dp-start') start();
            if (b.id === 'dp-undo') reset();
            if (b.hasAttribute('data-fit-vram')) edit(c => c.gpus.forEach(g => {
                const d = nx.state.devices.find(x => x.gpu === g.gpu);
                const room = d && gpuRoom(d, c.reserve_mib);
                if (room) g.vram_mib = Math.min(g.vram_mib, room);
            }));
            if (b.id === 'dp-reduce') edit(c => { c.parallel = 1; c.kv_pool_tokens = 0; c.context = shorter(c); });
            if (b.hasAttribute('data-adjust-pin')) {
                const field = root.querySelector('#dp-pinned_mib');
                root.querySelector('#dp-adv').open = true;
                if (!field.getClientRects().length) nxGuide.reveal(field);
                field.focus();
                field.select();
            }
            if (b.id === 'dp-save') save();
        });
        form.addEventListener('submit', event => {
            event.preventDefault();
            if (nxGuide.advance()) return;
            if ($('nx-main').dataset.quick === 'custom') $('nq-preview')?.click();
            else quote();
        });
        form.addEventListener('keydown', event => {
            if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
                event.preventDefault();
                if (nxGuide.advance()) return;
                if ($('nx-main').dataset.quick === 'custom') $('nq-preview')?.click();
                else current(nx.state) ? start() : quote();
            }
        });
    }

    function option(name) {
        const s = nx.state, c = base(s);
        if (!s) return;
        if (name === 'models') return nxOpt.modelsDialog(s, c);
        if (nx.busy()) return;
        const devices = s.devices;
        const before = setupKey(s, c);
        const onCurrent = apply => value => {
            const now = nx.state;
            if (!now || nx.busy() || before !== setupKey(now, base(now)))
                return nx.notice('设备或部署设置已变化，请重新打开选项。');
            apply(value);
        };
        const actions = {
            draft:() => nxOpt.draftDialog(s, onCurrent(quote)),
            flash:() => nxOpt.flashDialog(s, onCurrent(quote)),
            policy:() => nxOpt.policyDialog(s, onCurrent(quote)),
            cuts:() => nxOpt.cutDialog(s, c, s.prefill_advice, canPlan(s, c), onCurrent(cuts)),
            'cut-suggest':() => cuts(s.prefill_advice?.candidates[0]?.cuts),
            'cut-auto':() => cuts(null),
            'stage-auto':() => edit(d => {
                nxOpt.clearStageCuts(d);
                note = '已改回自动分层，请重新预览。';
            }),
            daily:() => compute(false),
            fast:() => compute(true),
            'restore-policy':() => quote(nxOpt.policySettings(c, devices)),
            'reset-inference':() => quote(nxOpt.mixed(c) ? nxOpt.precision(c, false, s) : nxOpt.draftSettings(c)),
            'drop-wide':() => edit(d => nxOpt.clearWide(d)),
            'drop-cpu':() => quote(nxOpt.policySettings(c, devices, c.codec_policy)),
            'drop-chain':() => quote({inference:{...c.inference, rt_chain:false, ahead:false}}),
            'drop-ahead':() => quote({inference:{...c.inference, ahead:false}}),
            'drop-duet':() => quote({inference:{...c.inference, duet:false}}),
            'drop-verify':() => quote({inference:{...c.inference, batch_verify:false}}),
            'reset-kv':() => edit(d => { d.kv_format = 'f32'; kvReset = false; }, {adapt:false}),
            'retry-engine':() => quote(nxOpt.settings(c)),
            'retry-baseline':() => quote(nxOpt.policySettings(c, devices)),
            'default-policy':() => edit(d => Object.assign(d, nxOpt.policySettings(d, devices))),
            'drop-missing':() => edit(d => { reorder(d); d.gpus = d.gpus.filter(g => devices.some(x => x.gpu === g.gpu)); }),
        };
        actions[name]?.();
    }
    const canPlan = (s, c) => !active(s) && !nx.busy() && !nxOpt.problem(s, c);
    function cuts(next) {
        const s = nx.state, c = base(s);
        if (!nxOpt.helperOn(c)) return;
        const issue = nxOpt.mixed(c) && nxOpt.cutIssue(c, s.devices, next || []);
        if (issue) return nx.notice(issue);
        const value = {...c.inference};
        if (next) value.cuts = next;
        else delete value.cuts;
        if (canPlan(s, c)) quote({inference:value});
        else edit(d => { d.inference = value; }, {adapt:false});
    }
    function compute(fast) {
        const s = nx.state, c = base(s), saved = savedBoost(s);
        if (saved) return fast ? quote({inference:saved.inference}) : quote();
        if (fast === nxOpt.mixed(c)) return;
        const settings = nxOpt.precision(c, fast, s);
        if (current(s) && !nxOpt.problem(s, c)) return quote(settings);
        edit(d => Object.assign(d, settings));
    }

    function validForm() {
        const form = root.querySelector('#dp-form');
        if (!form.checkValidity()) {
            const bad = form.querySelector(':invalid');
            if (!bad.getClientRects().length && !bad.closest('details')) nxGuide.reveal(bad);
            if (bad?.closest('details')) bad.closest('details').open = true;
            form.reportValidity();
            return false;
        }
        return true;
    }
    // The setup guide and the full form share the same selection, including card order.
    const measured = (hw, c) => hw?.source === 'local' && c.gpus.length > 0 &&
        hw.gpus?.length === c.gpus.length && c.gpus.every((g,i) => hw.gpus[i] === g.gpu);
    // Session history is for display only. The server checks the cache for each recommendation.
    const history = new Map();
    let inventory, previousCards;
    function remember(hw) {
        if (hw?.source === 'local') history.set(hw.gpus.join(','),hw);
    }
    function observe(s) {
        const id = s && inventoryKey(s);
        if (id !== inventory) {
            inventory = id;
            history.clear();
            // An ordinal can move after widening CUDA visibility, including from a second tab.
            if (draft && s && previousCards) {
                const grants = draft.gpus.map(g => {
                    const identity = cardKey(previousCards.find(d => d.gpu === g.gpu));
                    const matches = identity && s.devices.filter(d => cardKey(d) === identity);
                    if (matches?.length === 1) return {...g, gpu:matches[0].gpu};
                });
                prior = null;
                if (grants.every(Boolean) && new Set(grants.map(g => g.gpu)).size === grants.length) draft.gpus = grants;
                else {
                    const before = draft;
                    draft = structuredClone(before);
                    reorder(draft);
                    draft.gpus = [];
                    nxOpt.adapt(draft, before, s);
                    lastError = note = '';
                    review = '设备列表已变化，已清除旧卡分配。请重新选择显卡并预览。';
                }
            }
            if (s) previousCards = s.devices;
        }
        remember(s?.hardware);
    }
    function hardwareFor(s, c) {
        return measured(s.hardware,c) ? s.hardware : history.get(c.gpus.map(g => g.gpu).join(','));
    }
    const gpuOrder = ids => 'GPU ' + ids.join(' → ');
    function calibrationIssue(s, c) {
        if (nxOpt.inventoryIssue(s)) return nxOpt.inventoryIssue(s);
        if (!s.capabilities.calibrate) return '当前引擎不支持测量。';
        if (active(s)) return '请先卸载模型或停止服务。';
        if (!c.gpus.length) return '先选择要测量的显卡。';
        if (c.gpus.some(g => !s.devices.some(d => d.gpu === g.gpu))) return '有显卡不可用，请重新选择。';
        if (!(c.cores >= 2)) return '请在容量上限中分配至少 2 个 CPU 物理核。';
        return '';
    }
    function needsMeasurement(s,c) {
        // IQ3 prices a single native plan from capacity; a multi-card probe cannot improve it.
        return idOf(s,c) !== nxOpt.FLASH && !nxOpt.isIQ3XXS(s,c) && !hardwareFor(s,c) && !calibrationIssue(s,c) &&
            !(s.task?.action === 'calibrate' && s.task.status === 'error');
    }
    function guideRecommendation() {
        const s = nx.state, c = base(s);
        if (nxOpt.pinIssue(s,c) || !needsMeasurement(s,c)) return recommend();
        if (!validForm()) return;
        const before = setupKey(s,c);
        calibrate(() => {
            if (nx.view !== 'deploy' || !nx.state || before !== setupKey(nx.state,base(nx.state))) return;
            recommend();
        });
    }
    function calibrate(next) {
        const s = nx.state;
        if (!s || nx.busy()) return;
        const c = base(s), issue = calibrationIssue(s, c);
        if (issue) return nx.notice(issue);
        return nx.act('calibrate', {config:structuredClone(c)}, task => {
            if (task.status === 'done' && inventoryKey(nx.state) === inventoryKey(s)) {
                remember(task.result);
                next?.();
            }
        });
    }
    function readings(hw) {
        const metric = (name,value,unit = 'GB/s') => html`<div class="hw-metric"><span>${name}</span>
            <b>${fmt.finite(value) ? html`${fmt.dec(value,1)} <small>${unit}</small>` : '—'}</b></div>`;
        return html`<details class="fold hw-details"><summary>${hw.demo ? '查看模拟数据' : '查看每张卡的数据'}${fmt.finite(hw.elapsed_ms) ? ' · 耗时 ' + fmt.sec(hw.elapsed_ms) + ' 秒' : ''}</summary>
            ${hw.rows.map(r => html`<div class="hw-result">
                <b>GPU ${r.gpu}</b>${metric('显存读取',r.device_gbps)}${metric('FP32 计算',r.fp32_tflops,'TFLOPS')}
                ${metric('内存传到显卡',r.copy_gbps)}${metric('显卡直读内存',r.mapped_gbps)}</div>`)}
        </details>`;
    }
    function hardwarePanel(s, c) {
        const task = s.task?.action === 'calibrate' ? s.task : null;
        const hw = hardwareFor(s,c), running = task?.status === 'running';
        const issue = calibrationIssue(s,c), order = c.gpus.map(g => g.gpu);
        const title = hw?.demo ? '模拟测量' : !hw ? '显卡测速' : hw === s.hardware ? '本机实测' : '本次会话实测';
        const hint = running ? task.events?.at(-1)?.message || task.message || '正在测量显卡的计算和传输速度…' :
            issue || (window.nxDemo?.active ? '演示模式使用模拟数据，不会调用本机显卡。' :
                nxOpt.isIQ3XXS(s,c) ? 'IQ3 按可用显存推荐单卡方案。可直接比较，也可单独测量硬件。' :
                hw ? '比较推荐方案时会核对这些数据和本次预算。' :
                s.hardware?.source === 'local' ? `上次测量的是 ${gpuOrder(s.hardware.gpus)}，与所选显卡或顺序不符。可重新测量，或比较方案时查找已有记录。` :
                '短暂使用所选显卡，测量计算和传输速度，供推荐时参考。无需加载模型。');
        return html`<div class="hw-head">
            <div class="hw-info" role="status"><div class="row">
                <b>${running ? '测量中' : title}</b>
                ${order.length ? html`<span class="lab">${gpuOrder(order)}</span>` : ''}</div>
                <div class="small muted" id="dp-hw-hint">${hint}</div></div>
            <button type="button" class="b" id="dp-calibrate" aria-describedby="dp-hw-hint" ${attr('disabled', !!issue || nx.busy())}>
                ${running ? html`<i class="spin"></i>` : ic('runtime')}${running ? '正在测量' : hw ? '重新测量' : '测量本机'}</button>
        </div>${hw && !running ? readings(hw) : ''}`;
    }
    // Tuning can request a full baseline before the deployment form is mounted.
    function preview(config, done) {
        const s = nx.state;
        if (!s || nx.busy() || !clean(s)) return;
        if (nxOpt.inventoryIssue(s)) return nx.notice(nxOpt.inventoryIssue(s));
        draft = prior = null;
        return nx.act('plan', {config:nxLaunch.retainPort(s, structuredClone(config))}, done);
    }
    function offerCard({kind,title,reason,ok,config:c,plan,error}, preferred) {
        const heading = html`<div class="ph"><span class="pi">${kind.toUpperCase()}</span><h2>${title}</h2></div>`;
        if (!ok) return html`<section class="p">${heading}<span class="tag" data-tone="warn">未通过</span>
            <p class="note">${error?.message || reason}</p></section>`;
        const grants = c.gpus.map(g => fmt.mibGiB(g.vram_mib)).join(' + ');
        const mixed = nxOpt.mixed(c);
        const assisted = plan.cpu_gate_slots && plan.mtp_max;
        return html`<section class="p" data-kind="${kind}" ${preferred ? html`data-preferred` : ''}>${heading}
            <dl class="kv">
                <dt>计算档</dt><dd>${mixed ? 'Boost · ' + c.inference.matmul : '严格 · FP32'}</dd>
                <dt>专家驻留</dt><dd>${nxOpt.title(c.codec_policy || 'baseline')}</dd>
                ${c.gpus.length > 1 ? html`<dt>显卡顺序</dt><dd>${gpuOrder(c.gpus.map(g => g.gpu))}</dd>` :
                    plan.variant === 'iq3_xxs' ? html`<dt>单卡 · IQ3</dt><dd>GPU ${c.gpus[0].gpu}</dd>` : ''}
                <dt>显存上限</dt><dd>${grants} GiB</dd>
                <dt>计划显存</dt><dd>${fmt.mem(plan.vram_bytes)}</dd>
                <dt>CPU</dt><dd>${c.cores} 核${assisted ? ' · 仅协助预填' : ''}</dd>
                ${assisted || plan.variant === 'iq3_xxs' ? html`<dt>MTP</dt><dd>${nxOpt.mtpLabel(plan)}</dd>` : ''}
                <dt>内存上限</dt><dd>${fmt.mibGiB(c.ram_mib)} GiB</dd>
                <dt>锁页上限</dt><dd>${fmt.mem(c.pinned_mib * 2**20)}</dd>
                ${nxOpt.hostWeights(plan) > 0 ? html`<dt>主存权重</dt><dd>${fmt.mem(nxOpt.hostWeights(plan))}</dd>` : ''}
                ${plan.mapped_expert_bytes > 0 ? html`<dt>其中直读专家</dt><dd>${fmt.mem(plan.mapped_expert_bytes)}</dd>` : ''}
                <dt>上下文</dt><dd>${fmt.tokens(c.context)}</dd>
                ${c.inference?.stage_cuts ? html`<dt>分层切点</dt><dd>${c.inference.stage_cuts.join(' / ')}</dd>` : ''}
            </dl>
            <p class="note" style="flex:1;margin-bottom:14px">${reason}</p>
            <button type="button" class="b ${preferred ? 'pri' : ''}" data-offer="${kind}">填入${title} ${ic('arrow')}</button>
        </section>`;
    }
    // Give the native recommender a budget, never force a codec, draft depth or placement.
    function voltaBudget(s,c) {
        if (nxOpt.inventoryIssue(s) || !s.capabilities.recommend || active(s) || c.gpus.length !== 1 || nxOpt.isIQ3XXS(s,c) ||
            (idOf(s,c) || nxGuide.checkedModel(c)) !== nxOpt.QWEN) return null;
        const [grant] = c.gpus, card = s.devices.find(d => d.gpu === grant.gpu);
        if (card?.sm !== 70 || !/\bV100S?\b/i.test(card.name)) return null;
        const size = Math.round(card.vram_bytes / 2**30);
        if (size !== 16 && size !== 32) return null;
        const room = gpuRoom(card, c.reserve_mib);
        // Match the Q6_K_XL capacity estimate in studio_recommend. A smaller
        // grant can put the 32 GiB model in the same class as the 16 GiB one.
        const streamed = Math.min(grant.vram_mib, room) + 64 < 30 * 1024;
        const vram = Math.min(room, streamed ? Math.max(15 * 1024, grant.vram_mib) : 31 * 1024);
        const free = s.host.available_bytes;
        const ram = Math.min((streamed ? 32 : 24) * 1024, fmt.finite(free) ? Math.floor(free / 2**20) - 6144 : c.ram_mib);
        if (vram < 7 * 1024 || ram < 1024 || !c.pinned_mib) return null;
        return {name:`V100 ${size} GiB · ${streamed ? '流式专家' : '优先全驻留'}`,
            config:{...c, gpus:[{gpu:card.gpu, vram_mib:vram}], ram_mib:ram, pinned_mib:Math.min(c.pinned_mib,ram),
                cores:Math.min(s.host.physical_cores, streamed ? 8 : 4)}};
    }
    function grantCost(c, next) {
        const increases = ['ram_mib', 'pinned_mib'].filter(k => next[k] > c[k]).map(k =>
            (k === 'ram_mib' ? '内存' : '锁页') + ' ' + fmt.mem(c[k] * 2**20) + ' → ' + fmt.mem(next[k] * 2**20));
        if (next.cores > c.cores) increases.push(`CPU ${c.cores} → ${next.cores} 核`);
        for (const g of next.gpus || []) {
            const before = c.gpus.find(d => d.gpu === g.gpu)?.vram_mib;
            if (g.vram_mib > before) increases.push(`GPU ${g.gpu} 显存 ${fmt.mibGiB(before)} → ${fmt.mibGiB(g.vram_mib)} GiB`);
        }
        return increases.join('，');
    }
    function recommend(grant = null, preset = null) {
        if (nx.busy() || !validForm()) return;
        if (nxOpt.inventoryIssue(nx.state)) return nx.notice(nxOpt.inventoryIssue(nx.state));
        const original = structuredClone(base(nx.state));
        if (nxOpt.pinIssue(nx.state, original)) return root.querySelector('#dp-pin-note button')?.click();
        // A larger grant is a separate quote. Keep the user's form intact until adoption.
        const target = preset?.config || original;
        const config = grant ? {...target, ram_mib:Math.max(grant.ram_mib, target.ram_mib),
            pinned_mib:Math.max(grant.pinned_mib, target.pinned_mib)} : target;
        const before = setupKey(nx.state, original);
        const unchanged = () => nx.state && setupKey(nx.state, base(nx.state)) === before;
        const retry = () => nx.notice('部署设置已变化，请按新设置重新比较。');
        nx.act('recommend', {config}, task => {
            if (task.status !== 'done' || nx.view !== 'deploy') return;
            if (!unchanged()) return retry();
            const {recommendations:rows, hardware:hw, model_id:modelId} = task.result;
            remember(hw);
            const fast = rows.find(r => r.ok && r.kind === 'fast'), pin = fast?.pin_offer;
            const flash = (modelId || rows[0]?.model_id || rows.find(r => r.ok)?.plan?.model_id || idOf(nx.state,config)) === nxOpt.FLASH;
            const preferred = !flash && fast && nxOpt.mixed(fast.config) && nxGuide.boostPreferred() ? fast :
                rows.find(r => r.ok && r.kind === 'balanced') || rows.find(r => r.ok);
            const title = preset?.name || (flash ? 'Flash Next · 部署推荐' : rows.length === 3 ? 'Qwen4 · 三档推荐' : 'Qwen4 · 部署推荐');
            const dialog = nx.modal({title, sec:'PRTS', wide:true, body:html`
                ${!flash && hw ? html`<div class="hw-readout">${measured(hw,config) ? html`
                    <div class="row"><b>${hw.demo ? '模拟数据' : '参考本机实测'}</b><span class="lab">${gpuOrder(hw.gpus)}</span></div>
                    ${readings(hw)}` : '按所选显卡和资源上限核算，本次未使用匹配的本机测量数据。'}</div>` : ''}
                ${grant || pin ? html`<div class="dp-direct">
                    <div><b>${grant ? (fast?.plan?.mapped_expert_bytes ? '直读方案已通过预览' : '新上限下未采用直读') : '让 GPU 直读主存专家'}</b>
                        <span>${grantCost(target, grant || pin)}。锁页计入内存，运行时系统无法回收这部分容量。</span></div>
                    <button class="b sm" type="button" data-compare-pin>${grant ? '恢复原锁页上限' : '预览直读方案'}</button>
                </div>` : ''}
                <div class="dp-offer-grid">${rows.map(r => offerCard(r, r === preferred))}</div>
                <p class="note">${rows.some(r => r.ok && r.config.kv_format === 'adaptive') ?
                    '已保留自适应 KV，历史精度按可用显存分配。' : '各方案按单路和 FP32 历史核算。'}${flash ? 'Flash Next 为实验性支持，速度请以实测为准。' : ''}${rows.some(r => r.ok && nxOpt.mixed(r.config)) ?
                    'Boost 使用混合精度预填，回答可能变化。' : ''}填入会替换表单里的高级设置，重新预览后才能启动。</p>`,
                actions:[{label:'保留原设置'}, ...(preset ? [{label:'按原上限比较', run:() => unchanged() ? recommend() : retry()}] : [])]});
            $('nx-modal-body').onclick = event => {
                if (event.target.closest('[data-compare-pin]')) {
                    dialog.close();
                    return unchanged() ? recommend(grant ? null : pin, preset) : retry();
                }
                const kind = event.target.closest('[data-offer]')?.dataset.offer;
                const row = rows.find(o => o.kind === kind && o.ok);
                if (!row) return;
                dialog.close();
                const increase = grantCost(original, row.config);
                if (increase) return nx.confirm('确认调整本次资源上限',
                    `${increase}。` + (row.config.pinned_mib > original.pinned_mib ? '锁页计入内存，系统无法回收这部分容量。' : '') + '仅填入部署草稿，保留已保存的配置。',
                    '填入新预算', () => adopt(row));
                adopt(row);
            };
            function adopt(row) {
                if (!unchanged()) return retry();
                draft = structuredClone(row.config);
                review = `已填入「${row.title}」，请预览预算。`;
                lastError = note = '';
                policyReset = kvReset = false;
                prior = null;
                render(nx.state);
                if (!nxGuide.adopted(row.title, config.weights)) $('dp-quote').focus();
            }
        });
    }
    function quote(settings, {preferBoost = false, strict = null, fallback = false} = {}) {
        const s = nx.state;
        if (!s || nx.busy()) return;
        let compare = null;
        if (settings) {
            compare = !settings.codec_policy && current(s) ? s.plan : null;
            if (!draft) draft = structuredClone(s.config);
            Object.assign(draft, settings);
        }
        if (!validForm()) return render(s);
        const config = nxLaunch.retainPort(s, structuredClone(base(s)));
        const issue = nxOpt.problem(s, config);
        if (issue) { lastError = issue; return render(s); }
        planning = key(base(s));
        lastError = '';
        nx.act('plan', {config}, task => {
            const edited = !nx.state || inventoryKey(nx.state) !== inventoryKey(s) || (draft && key(draft) !== planning);
            planning = null;
            if (edited) return;
            if (task.status === 'done') {
                reset();
                // The native plan, including the selected GPU order, owns the Boost recipe.
                const now = nx.state;
                if (preferBoost && nx.view === 'deploy' && $('nx-main').dataset.setup === 'budget' &&
                    now.plan?.model_id === nxOpt.QWEN && now.capabilities.qwen_stream_boost && !now.bunny?.revision &&
                    !nxOpt.performanceIssue(now.config, now, nxOpt.QWEN)) {
                    return quote(nxOpt.precision(now.config, true, now), {strict:now.config});
                }
                if (fallback) nx.notice('当前预算未通过 Boost 预览，已采用严格计算。');
                prior = compare && {key:key(config), plan:compare};
                render(nx.state);
                return nxGuide.quoted();
            }
            if (strict && task.action === 'plan' && task.status === 'error' &&
                !['cancelled', 'cuda_host', 'device_changed', 'closing'].includes(task.code)) {
                draft = structuredClone(strict);
                return quote(null, {fallback:true});
            }
            lastError = task.message || '预览未通过。';
            render(nx.state);
        }).then(id => { if (!id) { planning = null; render(nx.state); } });
        render(s);
    }
    const start = () => nxLaunch.start();

    // ---------- library ----------
    const historyLabel = p => p.kv_format === 'adaptive' ? '允许自适应 KV' : 'FP32 历史';
    const nameOf = p => p.cpu_experts ? `${p.name} · ${nxOpt.cpuSummary(p.portable.cores, p.cpu_experts, p.portable.inference?.mtp)}` :
        p.replica_lanes ? `${p.name} · ${nxOpt.replicaLabel(p)}` :
        p.rt_chain ? `${p.name} · RT ${p.rt_chain === 'auto' ? '自动' : '三行验证'}${p.ahead ? ' · 提前验证（实验）' : ''}` : p.name;
    function save() {
        const s = nx.state, boost = nxOpt.mixed(s.config);
        nx.modal({title:'保存到配置库', sec:'LIBRARY', body:html`<label class="f"><span>配置名称</span><input id="dp-save-name" maxlength="48" placeholder="例如：4090 长文 32K"></label>
            <p class="note">把这套验证过的预算存档，含「${historyLabel(s.config)}」设置。下次一键载入，重新预览就能启动。${boost ? '同时记住本机的 Boost 计算档。' : ''}</p>
            <p class="note warn" id="dp-save-error" role="alert"></p>`,
            actions:[{label:'取消'}, {label:boost ? '保存 Boost 配置' : '保存', cls:'pri', keep:true, run:() => {
                const name = $('dp-save-name').value.trim();
                if (!name) return write('dp-save-error', '请填写配置名称。');
                if (!nx.state || !current(nx.state) || setupKey(nx.state) !== setupKey(s))
                    return write('dp-save-error', '设备或预览已变化，请核对后重新保存。');
                if (nx.state.presets.some(p => p.name === name)) return write('dp-save-error', '本机已保存同名配置，请换一个名称。');
                $('nx-modal').close();
                nx.act('save_config', {name, config:nx.state.config, remember_boost:boost});
            }}]});
        $('dp-save-name').focus();
    }
    function load(name) {
        const go = () => nx.act('load_config', {name}, task => { if (task.status === 'done') reset(); });
        if (clean(nx.state)) return go();
        nx.confirm('替换当前修改？', `载入「${name}」会替换表单中未预览的修改。正在运行的服务保持原配置。`, '载入配置', go);
    }
    function exportIntent(p) {
        const url = URL.createObjectURL(new Blob([JSON.stringify(p.portable, null, 2)], {type:'application/json'}));
        const link = document.createElement('a');
        link.href = url;
        link.download = `ae-studio-${p.portable.context}-${p.portable.parallel}.json`;
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
    function library() {
        const s = nx.state, list = s.presets || [], models = [...new Set(list.map(p => p.model_id))];
        const canSave = current(s);
        nx.modal({title:'配置库', sec:'LIBRARY', wide:true, body:html`
            <p class="note" style="margin-top:0">本机载入保留历史精度设置，计算档默认用日用档；保存时记住 Boost 的配置可确认恢复。运行中的服务保持原配置。</p>
            ${list.length ? html`<div class="row" style="gap:8px;margin-bottom:10px">
                <input id="dp-lib-q" type="search" style="flex:1" placeholder="搜索名称、显卡、用途或 64K" aria-label="搜索配置库">
                ${models.length > 1 ? html`<select id="dp-lib-model" aria-label="按模型筛选"><option value="">全部模型</option>${models.map(id => html`<option value="${id}">${nxOpt.name(id)}</option>`)}</select>` : ''}
                <span class="lab" id="dp-lib-count"></span></div>
                <div class="scroll-x"><table class="tbl"><thead><tr><th>名称 · 显卡</th><th>模型 · 目标</th><th class="r">上下文 × 路</th><th></th></tr></thead>
                <tbody id="dp-lib-rows">${list.map((p, i) => html`<tr data-row="${i}">
                    <td class="t"><b>${p.name}</b><br><small class="muted">${p.devices.map(d => fmt.gpu(d) + ' ' + fmt.mibGiB(d.vram_mib) + 'G').join(' + ')}</small>
                        ${nameOf(p) !== p.name ? html`<br><small class="muted">${nameOf(p).slice(p.name.length + 3)}</small>` : ''}</td>
                    <td class="t">${modelName(p.model_id) || '—'} · ${p.replica_lanes ? '日用严格' : L.goals[p.goal] || p.goal}<br><small class="muted">${historyLabel(p)}${
                        p.codec_policy && p.codec_policy !== 'baseline' ? ' · ' + nxOpt.title(p.codec_policy) : ''}</small></td>
                    <td class="r">${fmt.tokens(p.context)} × ${p.parallel}</td>
                    <td class="r" style="white-space:nowrap"><button type="button" class="b sm" data-load="${i}">载入</button> <button type="button" class="b sm ghost" data-export="${i}" title="导出可迁移的资源偏好">导出</button>
                        <button type="button" class="b sm dan" data-del="${i}">删除</button></td></tr>`)}</tbody></table></div>
                <div class="empty" id="dp-lib-none" hidden>没有匹配的配置。可尝试输入显卡型号或模型名称。</div>` :
                html`<div class="empty">${ic('library')}还没有保存的配置。预览通过后可在右侧保存。</div>`}
            <div class="divider"></div>
            <div class="row between"><div><b>迁移到其他设备</b>
                <p class="note" style="margin:4px 0 0">导出的 JSON 只含模型、目标和资源偏好。导入后历史精度恢复 FP32，请重选权重、显卡和实验选项；多副本、CPU 协助与 RT 目录需在本机设置。</p></div>
                <div class="row" style="flex:none"><button type="button" class="b sm" id="dp-lib-import">${ic('down')} 导入偏好</button>
                    <button type="button" class="b sm pri" id="dp-lib-save" ${attr('disabled', !canSave)} title="${canSave ? '' : '当前配置还未通过预算预览'}">${ic('library')} 保存当前</button></div></div>
            <input type="file" id="dp-lib-file" hidden accept=".json,application/json">
            <p class="note warn" id="dp-lib-error" role="alert"></p>`});
        const body = $('nx-modal-body');
        const rows = [...body.querySelectorAll('[data-row]')];
        const index = rows.map((row, i) => [row.textContent, list[i].model_id, fmt.tokens(list[i].context)].join(' ').toLowerCase());
        function search() {
            const terms = ($('dp-lib-q')?.value || '').trim().toLowerCase().split(/\s+/), model = $('dp-lib-model')?.value;
            let count = 0;
            rows.forEach((row, i) => {
                row.hidden = (model && list[i].model_id !== model) || !terms.every(t => index[i].includes(t));
                if (!row.hidden) count++;
            });
            if ($('dp-lib-none')) $('dp-lib-none').hidden = count > 0;
            write('dp-lib-count', `${count} / ${list.length} 份`);
        }
        if (list.length) {
            $('dp-lib-q').oninput = search;
            if ($('dp-lib-model')) $('dp-lib-model').onchange = search;
            search();
            $('dp-lib-q').focus({preventScroll:true});
        }
        body.onclick = event => {
            const b = event.target.closest('button');
            if (!b) return;
            if (b.dataset.load) { $('nx-modal').close(); load(list[b.dataset.load].name); }
            if (b.dataset.export) exportIntent(list[b.dataset.export]);
            if (b.dataset.del) {
                const name = list[b.dataset.del].name;
                nx.confirm('删除本机配置', `只删除「${name}」这份配置，保留权重、策略和试验记录。运行中的服务照常工作。`, '删除', () => nx.act('delete_config', {name}), 'dan');
            }
            if (b.id === 'dp-lib-save') save();
            if (b.id === 'dp-lib-import') $('dp-lib-file').click();
        };
        $('dp-lib-file').onchange = async event => {
            const file = event.target.files[0];
            if (!file) return;
            event.target.value = '';
            try {
                const preset = JSON.parse(await file.text());
                if (preset?.format !== INTENT) throw Error();
                $('nx-modal').close();
                nx.act('import_config', {preset}, task => { if (task.status === 'done') reset(); });
            } catch {
                write('dp-lib-error', '无法识别偏好，请使用 Studio 导出的 ae.studio.intent.v1 JSON。');
            }
        };
    }

    // ---------- rendering ----------
    function devices(s, c) {
        // Structure only. Live values are filled separately so dragging a slider survives polling.
        const rows = [...c.gpus.map(g => s.devices.find(d => d.gpu === g.gpu)).filter(Boolean),
            ...s.devices.filter(d => !c.gpus.some(g => g.gpu === d.gpu))];
        const most = nxOpt.gpuMax(s,c);
        write('dp-selection', `已选 ${c.gpus.length} / ${rows.length} 张。` +
            (rows.length > most ? `此模型最多选 ${most} 张。` : ''));
        if (!rows.length) return html`<div class="empty">${ic('alert')}${s.diagnostics.find(d => d.code === 'no_gpu')?.message || '未发现 CUDA 设备。'}</div>`;
        return rows.map(d => {
            const i = c.gpus.findIndex(g => g.gpu === d.gpu), on = i >= 0;
            const free = d.free_bytes != null ? gpuRoom(d, c.reserve_mib) : null;
            return html`<div class="dev" ${attr('data-off', !on)}>
                <input type="checkbox" id="dp-grant-${d.gpu}" data-grant="${d.gpu}" ${attr('checked', on)} ${attr('disabled', !on && c.gpus.length >= most)} aria-label="使用 GPU ${d.gpu} ${fmt.gpu(d)}">
                <label class="who" for="dp-grant-${d.gpu}"><span class="role ${i === 0 ? 'primary' : ''}">${i === 0 ? '主卡' : on ? '辅卡 ' + i : 'GPU ' + d.gpu}</span>
                    <b>${fmt.gpu(d)}</b><small>${on ? 'GPU ' + d.gpu + ' · ' : ''}SM ${d.sm ? (d.sm / 10).toFixed(1) : '—'} · ${fmt.finite(d.free_bytes) ? '空闲 ' + fmt.gib(d.free_bytes) + ' / ' : ''}${fmt.gib(d.vram_bytes)} GiB</small>
                    ${d.sm > 0 && d.sm < 70 ? html`<small class="warn">预编译版建议使用 SM 7.0 及以上显卡。</small>` : ''}</label>
                <div class="order">${on ? html`<button type="button" data-move="${d.gpu}:-1" ${attr('disabled', i === 0)} aria-label="上移">${ic('up')}</button>
                    <button type="button" data-move="${d.gpu}:1" ${attr('disabled', i === c.gpus.length - 1)} aria-label="下移">${ic('down')}</button>` : ''}</div>
                ${on ? html`<div class="ctl">
                    <div style="position:relative"><input type="range" id="dp-range-${d.gpu}" data-vram="${d.gpu}" min="512" max="${maxMib(d)}" step="256" aria-label="GPU ${d.gpu} 显存上限">
                        ${free ? html`<b style="position:absolute;top:2px;bottom:2px;width:2px;background:var(--err);left:${fmt.pct(free, maxMib(d))}%" title="可用 ${free} MiB"></b>` : ''}</div>
                    <input type="number" id="dp-vram-${d.gpu}" data-vram="${d.gpu}" min="1" max="${maxMib(d)}" required aria-label="GPU ${d.gpu} 显存上限 MiB">
                    <span class="unit" id="dp-gib-${d.gpu}"></span></div>` : ''}
            </div>`;
        });
    }

    function fill(c) {
        const focus = document.activeElement;
        // write() restores focus even when the element was rebuilt by a probe.
        // Preserve equivalent numeric edits, but populate a newly focused field.
        const set = (node, value) => {
            if (!node || (node === focus && (node.id === 'dp-weights' || node.valueAsNumber === value))) return;
            const text = value == null || Number.isNaN(value) ? '' : String(value);
            if (node.value !== text) node.value = text;
        };
        set(root.querySelector('#dp-weights'), c.weights || '');
        for (const k of FIELDS) set(root.querySelector('#dp-' + k), c[k]);
        set(root.querySelector('#dp-kv'), c.kv_format || 'f32');
        for (const g of c.gpus) {
            const range = root.querySelector('#dp-range-' + g.gpu);
            set(range, g.vram_mib);
            set(root.querySelector('#dp-vram-' + g.gpu), g.vram_mib);
            if (range) range.style.setProperty('--fill', fmt.pct(g.vram_mib, Number(range.max)) + '%');
            const unit = root.querySelector('#dp-gib-' + g.gpu);
            if (unit) unit.textContent = fmt.mibGiB(g.vram_mib) + ' GiB';
        }
        const helper = c.inference || {}, split = root.querySelector('#dp-helper-split');
        set(root.querySelector('#dp-helper-window'), helper.window || '');
        set(split, helper.split ?? '');
        const replicas = root.querySelector('#dp-replicas');
        if (replicas) set(replicas, helper.replica_count === 3 ? helper.replica_lanes + ':3' : String(helper.replica_lanes || 0));
    }

    function layerMap(plan, s) {
        const stages = plan.stages || [];
        if (!stages.length) return '';
        const layered = stages.every(x => fmt.finite(x.begin) && fmt.finite(x.end));
        const total = layered ? Math.max(...stages.map(x => x.end)) : stages.reduce((n, x) => n + x.bytes, 0);
        return html`<div class="lab" style="margin-top:18px">层分布 · LAYER MAP</div>
            <div class="layers">${stages.map(x => {
                const w = layered ? (x.end - x.begin) / total * 100 : x.bytes / total * 100;
                const tag = 'GPU ' + x.gpu + (layered ? ` · L${x.begin}–${x.end - 1}` : '') + (fmt.finite(x.replica) ? ' · ' + 'ABC'[x.replica] : '');
                const order = s.config.gpus.findIndex(g => g.gpu === x.gpu);
                return html`<div class="${order >= 0 ? 'gc' + order % 4 : ''}" style="width:${w}%" title="${tag} · ${fmt.mem(x.bytes)}">${tag}</div>`;
            })}</div>
            ${layered ? html`<div class="scale"><span>L0</span><span>L${Math.round(total / 2)}</span><span>L${total}</span></div>` : ''}`;
    }

    // Host bus to each granted card. With a plan: share of the limit and layer ranges; without: limit share of the card.
    function topology(s, c, plan) {
        return nxHw.topo(c.gpus.map(g => {
            const d = s.devices.find(x => x.gpu === g.gpu), lim = g.vram_mib * 2**20;
            if (!plan) return {title:`GPU ${g.gpu} · ${fmt.gpu(d)}`, sub:'限额 / 整卡', value:`${fmt.gib(lim)} / ${fmt.gib(d?.vram_bytes)}`, fill:fmt.pct(lim, d?.vram_bytes)};
            const bytes = nxFacts.stageBytes(plan, g.gpu);
            const spans = (plan.stages || []).filter(x => x.gpu === g.gpu && fmt.finite(x.begin)).map(x => `L${x.begin}–${x.end - 1}`).join(' ');
            return {title:`GPU ${g.gpu} · ${fmt.gpu(d)}`, sub:spans || '计划 / 限额', value:`${fmt.gib(bytes)} / ${fmt.gib(lim)}`, fill:fmt.pct(bytes, lim)};
        }), `${c.cores}C · ${fmt.mibGiB(c.ram_mib)}G`);
    }

    function optionsPanel(s, c) {
        const caps = s.capabilities, ok = current(s), plan = ok ? s.plan : null, busy = nx.busy();
        const id = idOf(s, c), v = nxOpt.get(c), replicas = v.replica_lanes, wide = v.wide_cache;
        const custom = nxOpt.custom(c), manual = c.codec_policy && c.codec_policy !== 'baseline';
        const flash = id === nxOpt.FLASH || nxOpt.flashBoost(c), mixed = nxOpt.mixed(c);
        const issue = nxOpt.problem(s, c), fixed = nxOpt.needsPhase(c, s.devices);
        const parts = [];

        // Compute tier
        const saved = savedBoost(s);
        if (saved || mixed || !id || flash || id === nxOpt.QWEN) {
            const perf = nxOpt.performanceIssue(c, s, id);
            let hint;
            if (saved) hint = `「${saved.name}」保存时使用 ${saved.matmul}。当前为日用档，恢复 Boost 可能改变回答。`;
            else if (flash) hint = !plan ? '预览预算后核对 Flash Boost 是否可用。' : perf || (mixed ? '已选 flash-iq。大块预填可使用 IQ 专家计算，回答可能变化。' : '当前方案支持 Flash Boost。切换会重新核算，回答可能变化。');
            else if (mixed) {
                const sms = c.gpus.map(g => s.devices.find(d => d.gpu === g.gpu)?.sm);
                hint = nxOpt.performanceHint(c.inference.matmul, plan, sms) + '回答可能变化。';
            } else hint = perf || (!plan ? '预览预算后可切换高性能档。' : nxOpt.helperOn(c) ? '高性能档将使用分阶段驻留，窗口固定为 4,096 行。回答可能变化。' :
                '高性能预填采用 ' + caps.performance_mode + '，可能改变回答。');
            const old = s.service.config;
            const restart = old && ((old.inference?.matmul || 'strict') !== (c.inference?.matmul || 'strict') || (old.kv_format ?? 'f32') !== (c.kv_format || 'f32'));
            const lock = busy || !!issue;
            parts.push(html`<div class="row between" style="margin-bottom:8px"><span class="lab">计算档</span></div>
                <div class="seg" role="group" aria-label="计算档">
                    <button type="button" data-opt="daily" aria-pressed="${!saved && !mixed}" ${attr('disabled', saved ? lock : busy)}>${saved ? '按日用预览' : '日用 · 严格'}</button>
                    <button type="button" data-opt="fast" aria-pressed="${!saved && mixed}" ${attr('disabled', saved ? lock : busy || (!mixed && (!!perf || !plan)))}>${
                        saved ? '恢复 Boost 并预览' : flash ? 'Flash Boost · 实验' : 'Boost · 高性能'}</button></div>
                <p class="note">${hint}${restart ? ' 确认切换并重启后，新精度设置才会生效。' : ''}</p>`);
        }

        // Plan-priced options
        if (ok) {
            const st = nxOpt.status(s);
            const canChoose = nxOpt.available(s).length > 1 && !wide && !plan.replicas;
            const policy = plan.prefill_helper ? (plan.codec_policy === 'phase' ? '按长度分段 · 自适应传输' : '固定分段 · 原码传输') : nxOpt.title(plan.codec_policy || 'baseline');
            const rows = [st && [st.label, st.text, st.action, '调整'], canChoose && ['压缩与驻留', policy, 'policy', '切换策略']].filter(Boolean);
            if (rows.length) parts.push(html`<div class="opt-rows">${rows.map(([label, text, action, verb]) => html`<div class="opt-row">
                <span class="lab">${label}</span><span class="small">${text}</span>
                ${action ? html`<button type="button" class="b sm" data-opt="${action}" ${attr('disabled', busy)}>${verb} ${ic('arrow')}</button>` : html`<span></span>`}</div>`)}</div>`);
        } else if (!custom && !replicas) {
            parts.push(html`<p class="note">预览通过后，可在这里调整草稿、查找与驻留策略。</p>`);
        }

        // Segmented prefill
        const helperOn = nxOpt.helperOn(c), n = c.gpus.length;
        if (helperOn || (!wide && !replicas && id === nxOpt.QWEN && !nxOpt.isIQ3XXS(s,c) && caps.prefill_helper && n >= 2)) {
            const required = nxOpt.constraint(c, s.devices), volta = nxOpt.volta(c, s.devices);
            const opts = nxOpt.helperOptions(v), cutsSet = v.cuts, editable = n >= 3 && caps.prefill_cuts;
            const windows = opts.window && !nxOpt.WINDOWS.includes(opts.window) ? [...nxOpt.WINDOWS, opts.window] : nxOpt.WINDOWS;
            const staging = nxOpt.bridge(n, opts.window);
            const approved = !helperOn && s.plan?.prefill_helper && s.bunny?.trial;
            const hint = helperOn ? '主卡需常驻 40 层。' + (volta ? 'SM 70 副卡需分阶段驻留，高性能限前 20 层。' : '') +
                    (staging ? '跨卡中转用 ' + fmt.mem(staging) + ' 锁页。' : '每次跨卡交接用两块锁页中转区。') + (n > 2 ? '交换顺序后重新分段。' : '手选期间暂停 Bunny。') :
                v.stage_cuts ? '长文分段预填与固定分层不能同时使用。勾选后会关闭固定分层。' :
                volta ? '含 SM 70 副卡。勾选后使用分阶段驻留，窗口固定为 4,096 行。' :
                approved ? 'Bunny 已启用辅助预填。勾选后改用手动设置。' : '副卡分担首次长文，生成留在主卡。上下移动显卡可交换顺序。';
            const tight = helperOn && !required && staging && staging >= c.pinned_mib * 2**20;
            parts.push(html`<div class="divider"></div>
                <div class="row between"><label class="check"><input type="checkbox" id="dp-helper" ${attr('checked', helperOn)} ${attr('disabled', busy || (!helperOn && !!required))}>
                    长文分段预填 ${nxOpt.pilot(n) ? html`<span class="tag" data-tone="warn">${nxOpt.pilot(n)}</span>` : ''}</label></div>
                ${helperOn ? html`<div class="fields" style="margin-top:10px">
                    <label class="f"><span>预填窗口 · 行</span><select id="dp-helper-window" ${attr('disabled', volta && v.window === 4096)}>
                        <option value="">自动</option>${windows.map(w => html`<option value="${w}">${fmt.num(w)}</option>`)}</select></label>
                    ${n === 2 && !cutsSet ? html`<label class="f"><span>副卡层数 · 2–39</span><input type="number" id="dp-helper-split" min="2" max="39" inputmode="numeric" placeholder="自动"></label>` : ''}
                    ${editable || cutsSet ? html`<div class="f"><span>切点</span><button type="button" class="b" data-opt="${editable ? 'cuts' : 'cut-auto'}" ${attr('disabled', busy)}>
                        ${editable ? '切点 · ' + nxOpt.cutLabel(cutsSet) : '恢复自动分段'}</button></div>` : ''}</div>` : ''}
                <p class="note ${tight ? 'warn' : ''}">${tight ? html`跨卡中转需 ${fmt.mem(staging)} 锁页，装载还需余量。${volta ? '' : '可缩小窗口或'}<button type="button" class="b sm ghost" data-adjust-pin>调整锁页上限</button>` : required || hint}</p>`);
            const advice = s.prefill_advice;
            if (helperOn && advice && caps.prefill_cuts) {
                const choice = advice.candidates?.[0], measured = advice.prompt_ms;
                const duration = ms => !fmt.finite(ms) ? '—' : ms >= 1000 ? fmt.sec(ms) + ' s' : fmt.num(ms) + ' ms';
                parts.push(html`<div class="opt-block"><div class="row between"><span class="lab">长文预填 · 切点对比</span>
                        <span class="small muted">${fmt.num(advice.input_tokens)} token · ${fmt.num(advice.window)} 行窗口</span></div>
                    <div class="opt-bars"><span>实测 · ${nxOpt.cutLabel(advice.original)}</span><div class="bar"><i style="width:100%"></i></div><b>${duration(measured)}</b>
                        ${choice ? html`<span>预计 · ${nxOpt.cutLabel(choice.cuts)}</span><div class="bar"><i style="width:${fmt.pct(choice.estimated_prompt_ms, measured)}%"></i></div><b>${duration(choice.estimated_prompt_ms)}</b>` : ''}</div>
                    <div class="row between"><span class="note" style="margin:0">${choice ? '预计预填少用 ' + duration(choice.estimated_saving_ms) : '收益在回算误差内，建议保留原分段。'}</span>
                        <span class="row" style="flex:none"><button type="button" class="b sm ghost" data-opt="cuts" ${attr('disabled', busy)}>测算依据</button>
                        ${choice ? html`<button type="button" class="b sm pri" data-opt="cut-suggest" ${attr('disabled', busy)}>${active(s) ? '填入下次部署' : '预览建议'}</button>` : ''}</span></div></div>`);
            }
        }

        // Replica groups
        if (replicas || (n >= 2 && id === nxOpt.QWEN && caps.replica_option)) {
            const rIssue = nxOpt.replicaIssue(c), triple = v.replica_count === 3;
            parts.push(html`<div class="divider"></div>
                <label class="f"><span>副本分组</span><select id="dp-replicas" ${attr('disabled', busy || (!replicas && !!rIssue))}>
                    ${nxOpt.REPLICAS.map(([value, label, kind]) => html`<option value="${value}" ${attr('hidden', (kind === 'pair' && n !== 2) ||
                        (kind === 'triple' && !(triple && value === v.replica_lanes + ':3') && (!caps.triple_replica_option || n < 3)))}>${label}</option>`)}</select></label>
                <p class="note">${rIssue || (triple ? '首卡 A 组，中间 B 组，末卡 C 组仅接一路。' : '首卡 A 组，其余 B 组。') + '每组常驻 40 层，均分 CPU、内存和锁页额度。各路上下文独立。'}</p>`);
        }

        // Kept settings and automatic changes, before the next quote
        const notes = [];
        if (!ok && !busy && custom) {
            const drops = [wide && ['drop-wide','仅关闭大窗口'], v.cpu_experts && ['drop-cpu', c.codec_policy === 'elastic' ? '关闭 CPU 协助并预览默认分配' : '仅关闭 CPU 协助并预览'],
                v.ahead && ['drop-ahead','仅关闭提前验证并预览'], v.rt_chain && ['drop-chain','切回 RT 单步并预览'], v.duet && ['drop-duet','仅关闭双流交错并预览'],
                v.batch_verify && ['drop-verify','仅关闭联合验证并预览'], !fixed && ['retry-engine','跟随目标并重新预览']].filter(Boolean);
            notes.push(html`<div class="keep-note">${ic('settings')}<div><span>保留设置 · ${nxOpt.summary(c)}。预览时将重新核验。</span>
                <div class="chips" style="margin-top:8px">${drops.map(([op, label]) => html`<button type="button" data-opt="${op}" ${attr('disabled', !!issue && op !== 'drop-wide')}>${label}</button>`)}</div></div></div>`);
        }
        const refused = !ok && s.task?.action === 'plan' && s.task.status === 'error';
        if (refused && manual && s.codec_baseline) notes.push(html`<p class="note warn">「${nxOpt.title(c.codec_policy)}」未通过，同预算的默认方案可以通过。
            <button type="button" class="b sm ghost" data-opt="retry-baseline" ${attr('disabled', busy)}>切回默认并重新预览</button></p>`);
        else if (!ok && !planning && manual && !fixed) notes.push(html`<p class="note">配置指定「${nxOpt.title(c.codec_policy)}」，需重新预览。
            <button type="button" class="b sm ghost" data-opt="default-policy" ${attr('disabled', busy)}>改回默认分配</button></p>`);
        if (!ok && note) notes.push(html`<p class="note warn">${note}</p>`);
        if (!ok && policyReset) notes.push(html`<p class="note">原驻留策略已恢复为默认分配。重新预览后可再选策略。</p>`);
        if (kvReset) notes.push(html`<p class="note">权重或显卡已变，历史精度已恢复 FP32。可在容量上限的高级项中重新选择。</p>`);
        if (!ok && (c.kv_format || 'f32') !== 'f32') notes.push(html`<p class="note warn">${nxOpt.kvIssue(c, id, caps) || '已允许自适应 KV，历史精度可能影响回答。预览可查看各层分配。'}
            <button type="button" class="b sm ghost" data-opt="reset-kv">改回 FP32</button></p>`);
        parts.push(...notes);
        return parts;
    }

    function roomHint(s, c) {
        if (active(s)) return '';
        const over = c.gpus.flatMap(g => {
            const d = s.devices.find(x => x.gpu === g.gpu);
            if (!d) return [];
            const room = gpuRoom(d, c.reserve_mib);
            return g.vram_mib > room ? [{gpu:g.gpu, room, short:g.vram_mib - room}] : [];
        });
        if (!over.length) return '';
        return html`<p class="note warn">扣除每卡预留后，${over.map(g => `GPU ${g.gpu} 差 ${fmt.num(g.short)} MiB`).join('，')}。
            ${over.some(g => !g.room) ? '请释放显存后重新探测，或更换显卡。' :
                html`<button type="button" class="b sm" data-fit-vram ${attr('disabled', nx.busy())}>按可用显存收紧</button>`}</p>`;
    }

    function planPanel(s, c) {
        const plan = s.plan, ok = current(s), running = !nxFacts.canStart(s), caps = s.capabilities;
        const lastPlan = s.task?.action === 'plan' ? s.task : null;
        const changed = !clean(s), busy = nx.busy() || nxLaunch.status.busy;
        const diff = running && ok ? nxLaunch.change(s) : [];
        const reload = s.service.status === 'unloaded' && !diff.length;
        const blocked = nxLaunch.blocked(s);
        const same = running && ok && !diff.length && !reload;
        const label = !running ? '启动服务' : reload ? '重新装载' : same ? '已应用' : '确认切换';
        const issue = nxOpt.problem(s, c);
        let tone, text;
        if (nxOpt.inventoryIssue(s)) { tone = 'warn'; text = nxOpt.inventoryIssue(s); }
        else if (!c.weights) { tone = 'warn'; text = '请先填写本机权重路径。'; }
        else if (planning || (lastPlan?.status === 'running')) { tone = 'busy'; text = lastPlan?.message || '正在核算各卡容量…'; }
        else if (lastError || (lastPlan?.status === 'error' && !plan)) { tone = 'err'; text = lastError || lastPlan.message; }
        else if (issue && !ok) { tone = 'warn'; text = [issue, review].filter(Boolean).join(' '); }
        else if (review) { tone = 'warn'; text = review; }
        else if (ok) { tone = 'ok'; text = running ? '方案与当前设置一致。' : '方案与当前设置一致，可以启动。'; }
        else if (changed && plan) { tone = 'warn'; text = '设置已修改，请重新预览。'; }
        else { tone = ''; text = '确认设置后预览预算，引擎会核算每张卡的实际占用。'; }
        const limits = c.gpus.reduce((n, g) => n + g.vram_mib * 2**20, 0);
        const missing = c.gpus.some(g => !s.devices.some(d => d.gpu === g.gpu));
        const failed = tone === 'err' && /feasible|budget|alloc|memory|capacity|fit|pinned|预算|显存|内存|容量|锁页/i.test(text);
        const replicas = c.inference?.replica_lanes, id = idOf(s, c);
        const duet = ok && nxOpt.duetFacts(plan);
        const facts = ok ? [
            ...(duet || [['单路上下文', fmt.num(plan.context_per_lane ?? c.context) + ' token'],
                ['并发', (plan.replicas ? plan.replicas.map(r => r.parallel).join(' + ') : fmt.num(plan.parallel ?? c.parallel)) + ' 路']]),
            plan.kv_pool_tokens > 0 && ['共享 KV 池', fmt.num(plan.parallel ?? c.parallel) + ' 路共用 ' + fmt.num(plan.kv_pool_tokens) + ' token'],
            plan.kv_pool_bytes > 0 && ['KV 池占用', fmt.mem(plan.kv_pool_bytes)],
            plan.prefill_window && ['预填窗口', (plan.replicas ? plan.replicas.map(p => fmt.num(p.prefill_window)).join(' / ') : fmt.num(plan.prefill_window)) + ' 行'],
            id === nxOpt.QWEN && fmt.finite(plan.mtp_max) && ['MTP', nxOpt.mtpLabel(plan)],
            plan.expert_cache_slots && ['专家缓存槽', fmt.num(plan.expert_cache_slots)],
            plan.projection_cache_bytes > 0 && ['投影缓存', fmt.mem(plan.projection_cache_bytes)],
            plan.mapped_expert_bytes > 0 && ['映射专家', fmt.mem(plan.mapped_expert_bytes)],
            !replicas && plan.document_slots > 0 && ['回改快照', `${plan.document_slots} 份 · 主存 ${fmt.mem(plan.document_bytes)}`],
            plan.state_and_work_bytes > 0 && ['状态与工作区', fmt.mem(plan.state_and_work_bytes)],
            fmt.finite(plan.peak_pinned_bytes ?? plan.pinned_bytes) && ['锁页峰值', fmt.mem(plan.peak_pinned_bytes ?? plan.pinned_bytes)],
            ['每卡预留', fmt.mem(c.reserve_mib * 2**20)],
            ['计算档', nxOpt.tier(plan.matmul)],
            ['历史精度', (plan.kv_format || c.kv_format || 'f32').toUpperCase()],
        ].filter(Boolean) : [];
        const manual = c.codec_policy && c.codec_policy !== 'baseline';
        const tuned = ok && ((!manual && !nxOpt.custom(c)) || caps.bunny_v2) && s.bunny?.trial;
        const strategy = replicas ? nxOpt.summary(c) : tuned ? '已应用调优策略' : L.goals[c.goal] || c.goal;
        const handoff = ok && caps.bunny_handoff;
        return html`<div class="ph"><span class="pi">PLAN</span><h2>预算方案</h2><span class="en">SCHEDULE</span>
                <div class="tools"><span class="lab">PRTS · ${ok ? 'LOCKED' : 'DRAFT'}</span></div></div>
            <div class="plan-state" data-tone="${tone}">${tone === 'busy' ? html`<i class="spin"></i>` : ''}<span>${text}</span></div>
            ${ok ? html`
                <div class="row between"><span class="lab">${[nxOpt.name(plan.model_id) || fmt.base(c.weights), nxOpt.weightLabel(plan)].filter(Boolean).join(' · ')}</span>
                    <span class="tag">${strategy}</span></div>
                <div class="row" id="dp-vram-summary" style="align-items:flex-end;gap:14px;margin-top:10px">
                    <span class="num xl">${fmt.gib(plan.vram_bytes)}<small>GiB</small></span>
                    <span class="small muted" style="padding-bottom:10px">计划显存<br>${!replicas && c.gpus.length === 1 &&
                        plan.effective_vram_bytes > 0 && plan.effective_vram_bytes + 2**20 < limits
                        ? `可用 ${fmt.gib(plan.effective_vram_bytes)} / 限额 ${fmt.gib(limits)} GiB`
                        : `限额合计 ${fmt.gib(limits)} GiB`}</span></div>
                ${layerMap(plan, s)}
                <div class="lab" style="margin-top:18px">设备拓扑 · TOPOLOGY</div>
                <div class="dp-topo">${topology(s, c, plan)}</div>
                <div class="divider"></div>
                <dl class="kv">${facts.map(([k, v]) => html`<dt>${k}</dt><dd>${v}</dd>`)}</dl>
                ${nxOpt.storage(s, c)}
                ${s.codec_baseline ? nxOpt.comparison(s) : ''}
                ${nxOpt.priced(c) ? nxOpt.cost(s, prior?.key === key(s.config) ? prior.plan : null) : ''}
                ${s.command ? html`<details class="fold" style="margin-top:8px"><summary>等效命令行 · 驱动和系统缓存另计</summary>
                    <div class="cmd">${s.command}</div><div class="row" style="margin-top:8px"><button type="button" class="b sm" data-copy="${s.command}">${ic('copy')} 复制（含本机路径）</button></div></details>` : ''}
                ${handoff || caps.bunny_v2 ? html`<a class="opt-link" href="#tuning">${ic('tuning')}<span><b>自动调优</b><small>${handoff ?
                    '保留原配置，按同精度基线试验' : tuned ? '查看已应用方案与实测记录' : nxTuning.firstQuick(s) ?
                    '快速实测约 2–3 分钟 · 候选手动应用' : '同预算对照 · 两份独立复测 · 手动应用'}</small></span>${ic('arrow')}</a>` : ''}
            ` : html`<div class="row" style="align-items:flex-end;gap:14px;margin:6px 0 4px">
                    <span class="num xl" style="opacity:.35">${fmt.gib(limits)}<small>GiB</small></span>
                    <span class="small muted" style="padding-bottom:10px">显存限额合计<br>${c.gpus.length} 张显卡 · ${c.cores} 核 · ${fmt.mibGiB(c.ram_mib)} GiB 内存</span></div>
                ${c.gpus.length ? html`<div class="dp-topo" data-draft>${topology(s, c, null)}</div>` : ''}
                ${c.inference?.cuts && c.inference.cuts.length + 1 === c.gpus.length ? html`<div class="lab" style="margin-top:14px">预填顺序 · 待核算</div>
                    <div class="layers">${[...c.inference.cuts, 40].map((end, i, ends) => html`<div class="gc${i % 4}" style="width:${(end - (ends[i - 1] || 0)) / 40 * 100}%">L${ends[i - 1] || 0}–${end - 1}</div>`)}</div>
                    <p class="note">主卡保留全层，负责生成。各卡能否容纳新分段，以预算预览为准。</p>` : ''}
                ${missing ? html`<p class="note warn">已选显卡中有设备未探测到。</p>` : ''}
                <div class="row" style="margin-top:12px;flex-wrap:wrap">
                    ${failed && (c.parallel > 1 || c.context > shorter(c)) ? html`<button type="button" class="b sm" id="dp-reduce">${[c.parallel > 1 && '改用单路', c.context > shorter(c) && '上下文缩至 ' + fmt.num(shorter(c))].filter(Boolean).join(' · ')}</button>` : ''}
                    ${failed && /pinned|锁页/i.test(text) ? html`<button type="button" class="b sm" data-adjust-pin>调整锁页上限</button>` : ''}
                    ${missing ? html`<button type="button" class="b sm" data-opt="drop-missing">移除未探测到的设备</button>` : ''}</div>`}
            ${running ? html`<div class="plan-state" data-tone="${blocked ? 'warn' : ''}" style="margin:16px 0 0"><span>${blocked ||
                (same ? '当前服务已使用此方案。' : !ok ? '预览不会中断现有服务。' : reload ? '重新装载将保留 API 地址。' : '切换会重启服务并清空当前会话。')}</span>
                <a class="b sm" href="#runtime">管理</a></div>` : ''}
            ${diff.length ? html`<details class="fold" open><summary>与当前服务的差异 · ${diff.length} 项</summary>
                <ul class="launch-diff">${diff.map(row => html`<li>${row}</li>`)}</ul></details>` : ''}
            <div class="plan-dock"><div class="plan-actions">
                <button type="button" class="b ${ok ? '' : 'pri'}" id="dp-quote" ${attr('disabled', busy || !!issue)} title="${issue || '仅核算分配方案，保留当前服务'}">${ic('settings')} ${ok ? '重新预览' : '预览预算'}</button>
                <button type="button" class="b ${ok && !same ? 'pri' : ''}" id="dp-start" ${attr('disabled', !ok || same || !!blocked || busy || !caps.server || !!issue)}>${ic('play')} ${label}</button>
            </div>
            <div class="row between" style="margin-top:10px">
                <button type="button" class="b sm ghost" id="dp-undo" ${attr('disabled', !changed)}>撤销修改</button>
                <span class="lab">Ctrl + Enter</span>
                <button type="button" class="b sm ghost" id="dp-save" ${attr('disabled', !ok || busy)}>${ic('library')} 保存配置</button></div></div>`;
    }

    function render(s) {
        if (!root || !s) return;
        const c = base(s);
        const caps = s.capabilities, busy = nx.busy() || nxLaunch.status.busy;
        const id = idOf(s, c), v = nxOpt.get(c), replicas = !!v.replica_lanes;
        const flash = id === nxOpt.FLASH, bonsai = String(id).startsWith('ternary-bonsai-');
        const iq3 = nxOpt.isIQ3XXS(s,c), singleOnly = flash || iq3;
        write(root.querySelector('#dp-pick'), html`${s.download ? html`<button type="button" class="b sm" id="dp-download">${ic('down')} ${nxDownload.label(s.download)}
                <small class="ng-tip">${nxDownload.sizes(s.download)}</small></button>` : ''}
            ${caps.pick_weights ? html`<button type="button" class="b sm" data-pick="file">${ic('file')} 选择文件<small class="ng-tip">本机已有 .gguf 文件</small></button>
            <button type="button" class="b sm" data-pick="directory">${ic('folder')} 选择目录<small class="ng-tip">多个分片放在同一目录</small></button>` : ''}
            ${iq3 ? html`<span class="tag" data-tone="warn">UD-IQ3_XXS · 实验</span>` :
                id ? html`<span class="tag" data-tone="${nxOpt.experimental(id) ? 'warn' : 'ok'}">${nxOpt.name(id)}</span>` : ''}
            <span class="spacer"></span><span class="small faint ellipsis">${fmt.base(c.weights)}</span>`);
        write('dp-offers', caps.recommend && (!id || id === nxOpt.QWEN || id === nxOpt.FLASH) ? html`
            <div class="row between" style="margin-top:14px">
                <button type="button" class="b sm" id="dp-recommend" ${attr('disabled', busy || !!nxOpt.inventoryIssue(s) || !c.weights || !c.gpus.length)}>
                    ${ic('deploy')} ${c.gpus.length > 1 ? '比较推荐方案' : '比较三档推荐'}</button>
                <span class="small muted">${nxOpt.inventoryIssue(s) || (!c.weights ? '请先选择模型权重' : !c.gpus.length ? '请先选择显卡' :
                    flash ? 'Flash Next · 严格单路 · 由引擎核算预算' : iq3 ? 'IQ3 · 单卡单路 · 支持 Boost 和 MTP' : '均衡 · 速度优先 · 节省资源')}</span>
            </div>` : '');
        write(root.querySelector('#dp-goal'), replicas ? html`<button type="button" aria-pressed="true" disabled>多副本 · 手动</button>` :
            caps.goals.map(g => html`<button type="button" data-goal="${g}" aria-pressed="${c.goal === g}" ${attr('disabled', busy)}>${L.goals[g] || g}</button>`));
        write(root.querySelector('#dp-goal-help'), replicas ? '副本分组决定各路分工' :
            v.wide_cache && v.batch_verify && c.parallel > 1 ? (c.goal === 'decode' ? '优先让正在写的请求连续生成，后到请求可能等待更久' :
                '合并后到的请求，减少整体等待。想让首路更早写完，可选「连续生成」') : L.goalHelp[c.goal] || '');
        nxFacts.visibility('dp-filter', s);
        write(root.querySelector('#dp-devices'), devices(s, c));
        write('dp-room', roomHint(s,c));
        const pin = nxOpt.pinIssue(s,c);
        write('dp-pin-note', pin ? html`<p class="note warn">${pin}
            <button type="button" class="b sm" data-adjust-pin>调整锁页上限</button></p>` : '');
        $('dp-hardware').hidden = !caps.calibrate || flash;
        if (caps.calibrate) write('dp-hardware', hardwarePanel(s,c));
        write('dp-stages', v.stage_cuts ? html`<div class="keep-note"><div>
            <b>${nxOpt.summary(c)}</b>
            <div class="row" style="margin-top:8px"><span>${gpuOrder(c.gpus.map(g => g.gpu))}</span>
                <button type="button" class="b sm" data-opt="stage-auto" ${attr('disabled', busy)}>恢复自动分层</button>
            </div></div></div>` : '');
        write(root.querySelector('#dp-host'), `${s.host.physical_cores ?? '—'} 核 · 可用 ${fmt.gib(s.host.available_bytes)} GiB`);
        const kvs = caps.kv_formats || ['f32'], kvReason = nxOpt.kvIssue(c, id, caps), adaptive = c.kv_format === 'adaptive';
        root.querySelector('#dp-kv-wrap').hidden = kvs.length < 2 && !adaptive;
        write(root.querySelector('#dp-kv'), [...new Set(['f32', ...kvs, ...(adaptive ? ['adaptive'] : [])])].map(k => html`<option value="${k}" ${attr('disabled', k === 'adaptive' && !!kvReason && !adaptive)}>${
            k === 'f32' ? 'FP32 · 默认' : '允许自适应 KV · 实验'}</option>`));
        write(root.querySelector('#dp-kv-note'), kvs.length < 2 && !adaptive ? '' : (kvReason || (flash ? 'Flash 单流 Graph 可用，双流交错保留 FP32。' : id ?
            'Qwen4 限单卡单路独立 KV，上下文须大于 2,048。' : '预览时核对模型支持。')) + (bonsai ? '' : '自适应允许引擎按层使用 FP16 或 INT8，可能改变回答。切换计算档不会修改此选择。'));
        const poolHidden = replicas || ((singleOnly || bonsai) && !c.kv_pool_tokens);
        root.querySelector('#dp-kv_pool_tokens').closest('label').hidden = root.querySelector('#dp-pool-hint').hidden = poolHidden;
        write(root.querySelector('#dp-adv-label'), (replicas ? nxOpt.summary(c) + ' · ' : '') + (adaptive ? '已允许自适应 KV' : '历史精度 · FP32') +
            (poolHidden ? '' : c.kv_pool_tokens > 0 ? ` · ${fmt.num(c.parallel)} 路共用 ${fmt.num(c.kv_pool_tokens)} token` : '、共享池') + '、输出、锁页、预留与端口');
        root.querySelector('#dp-cores').max = s.host.physical_cores || 256;
        root.querySelectorAll('#dp-presets [data-preset]').forEach(b => {
            const [, goal, context, parallel] = PRESETS[b.dataset.preset];
            b.setAttribute('aria-pressed', c.goal === goal && c.context === context && c.parallel === parallel && !c.kv_pool_tokens);
            b.hidden = singleOnly && parallel > 1;
        });
        root.querySelector('#dp-presets [data-cap]').disabled = !c.gpus.some(g => g.vram_mib > 8192);
        const preset = voltaBudget(s,c);
        write('dp-v100', preset ? html`<div class="dp-direct">
            <div><b>${preset.name}</b><span id="dp-v100-cost">显存 ${fmt.mibGiB(preset.config.gpus[0].vram_mib)} GiB · ${preset.config.cores} 核 ·
                内存 ${fmt.mibGiB(preset.config.ram_mib)} GiB（含锁页 ${fmt.mem(preset.config.pinned_mib * 2**20)}）</span></div>
            <button class="b sm" type="button" id="dp-v100-compare" aria-describedby="dp-v100-cost" ${attr('disabled', busy)}>试算单路建议</button>
        </div>` : '');
        const opts = optionsPanel(s, c);
        write(root.querySelector('#dp-opts-tag'), nxOpt.custom(c) || nxOpt.mixed(c) || (c.codec_policy && c.codec_policy !== 'baseline') ? '已手选' : '跟随目标');
        write(root.querySelector('#dp-opts'), opts);
        fill(c);
        write(root.querySelector('#dp-plan'), planPanel(s, c));
        root.querySelectorAll('#dp-form input, #dp-form select').forEach(node => {
            if (node.id === 'dp-helper' || node.id === 'dp-replicas' || node.dataset.grant) return;
            node.disabled = (busy && !node.matches(':focus')) || (node.id === 'dp-parallel' && (replicas || (singleOnly && c.parallel === 1))) ||
                (node.id === 'dp-helper-window' && nxOpt.volta(c, s.devices) && v.window === 4096);
        });
        root.querySelector('#dp-form').inert = nxLaunch.status.busy;
        root.querySelector('#dp-context').max = nxOpt.contextMax(s,c);
        const diag = s.diagnostics.filter(d => d.level !== 'info' && d.code !== s.task?.code && !['no_gpu'].includes(d.code) &&
            !(s.plan?.prefill_helper && ['helper_context','helper_experiment'].includes(d.code)) && !s.task?.result?.notes?.includes(d.message));
        write(root.querySelector('#dp-diag'), diag.map(d => html`<div class="ban" data-tone="${d.level === 'error' ? 'err' : 'warn'}">${ic('alert')}<div>${d.message}</div></div>`));
        if (nx.view === 'deploy') { nxGuide.render(s); nxQuick.render(s); }
    }

    return {mount, render, observe, apply, validForm, picked, quote, preview, compute, calibrate, calibrationIssue, measured, readings, hardwareFor,
        needsMeasurement, guideRecommendation, gpuRoom,
        start, current, launchable, clean, key, draftKey, setupKey, inventoryKey, base, commands:s => !s ? [] : [
        {label:'预览预算', hint:'PLAN', keys:'plan preview budget', run:() => { nxQuick.show('pro'); setTimeout(quote); }, off:nx.busy() || !!nxOpt.inventoryIssue(s)},
        {label:'启动服务', hint:'START', keys:'start launch', run:start, off:!launchable(s) || nx.busy()},
        {label:'打开配置库', hint:'LIBRARY', keys:'library preset config import export 导入 导出', run:() => { nxQuick.show('pro'); setTimeout(library); }},
        {label:'模型与实验性功能', hint:'MODELS', keys:'model catalog experimental 模型', run:() => nxOpt.modelsDialog(s, base(s))},
        {label:'选择压缩与驻留策略', hint:'POLICY', keys:'policy codec residency 驻留 策略', run:() => { nxQuick.show('pro'); setTimeout(() => option('policy')); },
            off:!current(s) || nx.busy() || nxOpt.available(s).length < 2},
    ]};
})();
nx.register('deploy', nxDeploy);
