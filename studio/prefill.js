'use strict';

// The primary keeps the whole model. Each helper holds a contiguous copy of its own segment.
const prefill = (() => {
    const model = 'qwen4-35b-a3b';
    const windows = [128,256,512,1024,2048,4096];
    const enabled = config => !!config.inference?.prefill_helper;
    const sm70 = (devices,gpu) => devices.some(d => d.gpu === gpu && d.sm === 70);
    const volta = (config,devices) => config.gpus.slice(1).some(g => sm70(devices,g.gpu));
    const needsPhase = (config,devices) => enabled(config) && (inference.mixed(config) || volta(config,devices));
    function cutIssue(config, devices, ends) {
        const v = config.inference;
        ends ??= v.cuts || [v.split];
        const card = config.gpus.slice(1).find((g,i) => ends[i] > 20 && sm70(devices,g.gpu));
        return card ? `高性能档下，GPU ${card.gpu}（SM 70）的结束切点不得超过 20。请调整切点或改用自动分段。` : '';
    }
    const pilot = count => count === 3 ? '三卡实验' : count === 4 ? '四卡实验' : '';
    function badge(plan) {
        const count = plan?.prefill_helper?.following?.length;
        return count ? html`<span class="pilot">${pilot(2+count)}</span>` : '';
    }
    const {helpers} = hardware;

    // Qwen4 uses two pinned 8192-float rows per window position at each handoff (qwen_plan.hpp).
    const bridge = (count,window) => window ? (count-1) * 2 * window * 8192 * 4 : 0;

    function options(value) {
        if (!value.prefill_helper) return {};
        const {split = null,window = null} = value;
        return value.cuts ? {prefill_helper:true,split,window,cuts:value.cuts} : {prefill_helper:true,split,window};
    }
    function portable(value) {
        if (value.prefill_helper != null && typeof value.prefill_helper !== 'boolean') throw Error();
        const v = options(value);
        if (v.prefill_helper && (value.model_id !== model ||
            (v.cuts && (v.split != null || !cutEditor.valid(v.cuts))) ||
            (v.split != null && (!Number.isInteger(v.split) || v.split < 2 || v.split > 39)) ||
            (v.window != null && (!Number.isInteger(v.window) || v.window < 128 || v.window > 4096)))) throw Error();
        return v;
    }

    function editor() {
        return html`<div id="helper-settings" hidden>
            <div class="row">
                <label class="toggle"><input id="prefill-helper" type="checkbox" aria-describedby="helper-note">
                    长文分段预填 <span class="pilot" id="helper-flag"></span></label>
                <div id="helper-fields">
                    <label>预填窗口<select id="helper-window" aria-label="预填窗口行数"></select></label>
                    <label id="helper-cut">副卡层数<input type="number" inputmode="numeric" min="2" max="39"
                        placeholder="自动" id="helper-split" title="2–39 层，留空按预算分配"></label>
                    <button id="helper-cuts" type="button" class="link" data-segment="edit" aria-haspopup="dialog" hidden></button>
                </div>
            </div>
            <p id="helper-note"></p>
        </div>`;
    }

    function read(config) {
        const {mtp = 'engine',lookup = null,cuts} = config.inference || {};
        const base = {model_id:model,mtp,lookup};
        if (!el('prefill-helper').checked) {
            config.inference = mtp === 'engine' && lookup == null ? {} : base;
            return;
        }
        const field = el('helper-split');
        const math = config.inference?.matmul;
        const split = config.gpus.length === 2 && field.value ? field.valueAsNumber : null;
        config.inference = {...base,prefill_helper:true,window:Number(el('helper-window').value) || null,split};
        if (cuts) config.inference.cuts = cuts;
        if (math && config.inference.window === 4096) config.inference.matmul = math;
    }

    function constraint(config, devices) {
        const selected = config.gpus.map(g => devices.find(d => d.gpu === g.gpu));
        const cuts = config.inference?.cuts;
        if (cuts && selected.length !== cuts.length+1)
            return `这些切点需要 ${cuts.length+1} 张卡，请按顺序补选设备或改回自动分段。`;
        if (selected.length < 2) return '分段预填需要选择 2–4 张显卡。';
        const sm = selected[0]?.sm;
        if (!(sm >= 80) || selected.some(d => d?.sm !== sm && !(sm === 89 && d?.sm === 70)))
            return '请选择同架构的 SM 80 及以上显卡。SM 89 主卡也可搭配 SM 70 副卡。';
        if (config.cores < selected.length) return '每张卡至少配 1 核。请将 CPU 物理核调至 ' + selected.length + ' 或以上。';
        return enabled(config) && inference.mixed(config) ? cutIssue(config,devices) : '';
    }

    function render(config, state, id) {
        const on = enabled(config), n = config.gpus.length;
        const visible = on || (id === model && state.capabilities.prefill_helper && n >= 2);
        el('helper-settings').hidden = !visible;
        const box = el('prefill-helper'), window = el('helper-window'), split = el('helper-split');
        box.checked = on;
        const hasVolta = volta(config,state.devices);
        el('helper-fields').hidden = !on;
        window.disabled = !on || (hasVolta && config.inference.window === 4096);
        const cuts = config.inference?.cuts;
        split.disabled = el('helper-cut').hidden = !on || n !== 2 || !!cuts;
        const trigger = el('helper-cuts');
        const editable = n >= 3 && state.capabilities.prefill_cuts;
        trigger.hidden = !on || !(editable || cuts);
        trigger.disabled = app.busy();
        trigger.dataset.segment = editable ? 'edit' : 'auto';
        trigger.setAttribute('aria-haspopup',editable ? 'dialog' : 'false');
        put('helper-cuts',editable ? '切点 · ' + cutEditor.label(cuts) : '恢复自动分段');
        if (!visible) return;
        const required = constraint(config,state.devices);
        box.disabled = !on && !!required;
        put('helper-flag',pilot(n));
        const opts = options(config.inference || {});
        const values = opts.window && !windows.includes(opts.window) ? [...windows,opts.window] : windows;
        write('helper-window', html`<option value="">自动</option>${values.map(w => html`<option value="${w}">${number(w)}</option>`)}`);
        window.value = opts.window || '';
        if (split !== document.activeElement) split.value = opts.split ?? '';
        const approved = !on && state.plan?.prefill_helper && state.bunny.trial;
        const staging = bridge(n, opts.window);
        const hint = on ? '主卡需常驻 40 层。' + (hasVolta ? 'SM 70 副卡需分阶段驻留，高性能限前 20 层。' : '') +
                (staging ? '跨卡中转用 ' + memory(staging) + ' 锁页。' : '每次跨卡交接用两块锁页中转区。') +
                (n > 2 ? '交换角色后重新分段。' : '手选期间暂停 Bunny。') :
            hasVolta ? '含 SM 70 副卡。勾选后使用分阶段驻留，窗口固定为 4,096 行。' :
            approved ? 'Bunny 已启用辅助预填。勾选后改用手动设置。' :
            '副卡分担首次长文，生成留在主卡。选择角色可交换顺序。';
        const tight = on && !required && staging && staging >= config.pinned_mib * 2**20;
        write('helper-note',tight ? html`<span class="warning">跨卡中转需 ${memory(staging)} 锁页，装载还需余量。</span>
            ${hasVolta ? '' : '可缩小窗口或'}<button type="button" class="link" data-pinned>调整锁页上限</button>` : required || hint);
    }

    function describe(plan,config,place) {
        const h = plan.prefill_helper, aux = helpers(h), primary = plan.stages[0];
        const head = aux.at(-1).end, full = primary.end;
        const suffix = full ? layerRange(head,full) : '从第 ' + head + ' 层起';
        const bytes = aux.reduce((sum,stage) => sum+stage.bytes,0);
        const busy = h.while_decoding_minimum ?? h.minimum_tokens;
        const tooShort = (plan.context_per_lane ?? config?.context) <= busy;
        return html`<div class="prefill-flow">
            <div class="row"><h3>长文分段预填 ${badge(plan)}</h3>
                <small>辅助卡合计 ${memory(bytes)}</small></div>
            <p>全新纯文本达到 <strong>${number(h.minimum_tokens)} token</strong> 可借卡。${busy < h.minimum_tokens ? html`已有请求生成时降至 <strong>${number(busy)} token</strong>。` : ''}</p>
            ${tooShort ? html`<p class="warning">上下文无法容纳门槛输入和输出。请缩小预填窗口或增加上下文。</p>` : ''}
            <div class="placements">
                ${aux.map((s,i) => place(s,`副卡 ${i+1} · ${layerRange(s.begin,s.end)}`,'orange'))}
                ${place(primary,'主卡收尾 · '+suffix,'cyan')}
            </div>
            <p><strong>GPU ${primary.gpu} 保留${full ? ' 0–'+(full-1)+' 层' : '全层'}，独立生成。</strong>
                短问、命中历史或辅助卡忙时只用主卡。</p>
        </div>`;
    }

    function reserves(plan,approved = false, compact = false) {
        const h = plan.prefill_helper;
        const items = [['每路状态',plan.per_lane_bytes],['共享 KV 池',plan.kv_pool_bytes],
            ['投影缓存',plan.projection_cache_bytes]].filter(([,bytes]) => bytes > 0);
        const load = typeof h.parallel_load === 'boolean' ? '主卡与副本' + (h.parallel_load ? '并行' : '依次') + '装载' : '';
        const body = html`${items.length ? html`<div class="storage-metrics">${items.map(([name,n]) => html`<div>
                <small>${name}</small><strong>${memory(n)}</strong></div>`)}</div>` : ''}
            <p>各路共用一组预填副本，一次只供一条请求使用。以上用量已计入计划显存。
                ${approved ? html`<a href="#bunny">管理 Bunny 方案 ${icon('arrow')}</a>` : ''}</p>`;
        if (compact) return html`<details class="helper-budget"><summary>预填与缓存${load ? ' · ' + load : ''}</summary>${body}</details>`;
        return html`<div class="row"><h3>预填与缓存</h3>
            <small>${load}</small></div>${body}`;
    }

    function timing(record,plan) {
        const h = plan?.prefill_helper;
        if (!h || !hasNumber(record.handoff_bytes)) return '';
        if (!record.handoff_bytes) return html`<dt>本次预填</dt><dd>未记录跨卡交接</dd>`;
        const times = record.helper_stages_ms, stages = helpers(h);
        if (times?.length !== stages.length || !hasNumber(record.suffix_stage_ms)) return '';
        const parts = stages.map((stage,i) => 'GPU ' + stage.gpu + ' · ' + decimal(times[i],1) + ' ms');
        parts.push('GPU ' + plan.stages[0].gpu + ' · ' + decimal(record.suffix_stage_ms,1) + ' ms');
        const wire = record.handoff_wire_bytes;
        return html`<dt>分段预填（有重叠）</dt><dd>${parts.join(' → ')}</dd>
            ${record.prefill_step ? html`<dt>流水分段</dt><dd>${number(record.prefill_step)} 行 · 保留原尾段</dd>` : ''}
            ${wire ? html`<dt>状态交接</dt><dd>${memory(record.handoff_bytes)} → ${memory(wire)} · ${decimal(record.handoff_ms,1)} ms</dd>` : ''}`;
    }
    return {enabled,volta,needsPhase,cutIssue,badge,bridge,options,portable,editor,read,constraint,render,describe,reserves,timing};
})();
