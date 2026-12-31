'use strict';

const el = id => document.getElementById(id);
const put = (id, value) => { if (el(id).textContent !== value) el(id).textContent = value; };
const hasNumber = Number.isFinite;
const number = n => hasNumber(n) ? Math.round(n).toLocaleString('zh-CN') : '—';
const decimal = (n, digits = 2) => hasNumber(n) ? n.toFixed(digits) : '—';
const gib = n => hasNumber(n) ? decimal(n / 2**30) : '—';
const mib = n => hasNumber(n) ? number(n / 2**20) : '—';
function memory(n) {
    if (!hasNumber(n)) return '—';
    if (n >= 2**30) return gib(n) + ' GiB';
    if (!n || n >= 2**20) return Number(decimal(n / 2**20)) + ' MiB';
    return n >= 1024 ? Number(decimal(n / 1024)) + ' KiB' : number(n) + ' B';
}
const usedOf = (n, total) => n >= 2**30 && total >= 2**30 ? gib(n) + ' / ' + memory(total) : memory(n) + ' / ' + memory(total);
const seconds = ms => hasNumber(ms) ? decimal(ms / 1000) : '—';
const pct = (n, total) => total > 0 && hasNumber(n) ? Math.min(100, Math.max(0, n / total * 100)) : 0;
const basename = path => path?.split(/[\\/]/).filter(Boolean).pop() || '未选择权重';
const gpuName = d => d?.name?.replace(/^NVIDIA (GeForce )?/, '') || `GPU ${d?.gpu ?? '—'}`;
const goals = {balanced:'均衡', ttft:'尽快响应', prefill:'长文预填', decode:'连续生成', throughput:'多路吞吐', complete:'尽快完成'};
const serviceNames = {stopped:'已停服', loading:'装载中', ok:'服务运行中', draining:'排空中', unloaded:'已卸载', unloading:'卸载中', error:'服务异常'};

// All values from the local API and imported reports are plain text, even inside nested templates.
const markup = Symbol('markup');
function escaped(value) {
    if (Array.isArray(value)) return value.map(escaped).join('');
    if (value?.[markup] != null) return value[markup];
    return String(value ?? '').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
        .replaceAll('"','&quot;').replaceAll("'",'&#39;');
}
function html(strings, ...values) {
    return {[markup]: strings.reduce((s, part, i) => s + part + escaped(values[i]), '')};
}
function write(id, content) {
    const node = el(id), text = escaped(content);
    if (node.rendered === text) return;
    const focus = node.contains(document.activeElement) && document.activeElement.id;
    node.innerHTML = text;
    node.rendered = text;
    if (focus) el(focus)?.focus({preventScroll:true});
}
const icon = name => html`<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`;
const disabled = value => value ? 'disabled' : '';
const selected = value => value ? 'selected' : '';
const checked = value => value ? 'checked' : '';
const unit = (n, label) => html`<b>${n}</b> <small>${label}</small>`;
const stat = (label, n, suffix) => html`<div class="metric"><span>${label}</span><div>${unit(n, suffix)}</div></div>`;
const meter = (n, total, tone = 'cyan') => html`<div class="meter ${tone}" aria-hidden="true"><i style="width:${pct(n,total)}%"></i></div>`;
const titlebar = (title, subtitle, tools) => html`<div class="titlebar"><div><h1>${title}</h1><p>${subtitle}</p></div><div class="actions">${tools}</div></div>`;

function notice(message) {
    write('notice', message ? html`<div class="banner danger">${icon('alert')}<div>${message}</div>
        <button class="square" data-dismiss aria-label="关闭提示">${icon('close')}</button></div>` : '');
}
function modal(title, body, label, callback) {
    const dialog = el('modal');
    put('dialog-title', title);
    write('dialog-body', body);
    write('dialog-actions', label ? html`<button id="dismiss">取消</button><button class="primary" id="accept">${label}</button>` : '');
    if (label) {
        el('dismiss').onclick = () => dialog.close();
        el('accept').onclick = () => { dialog.close(); callback(); };
    }
    dialog.showModal();
    dialog.scrollTop = 0;
}
el('dialog-close').onclick = () => el('modal').close();

function contextLabel(config) {
    const limit = number(config.context), lanes = number(config.parallel);
    return config.kv_pool_tokens > 0 ?
        `单路上限 ${limit} token · ${lanes} 路共用 ${number(config.kv_pool_tokens)} token` :
        `${limit} token × ${lanes} 路`;
}
const replicaParallel = first => first < 4 ? 4 : 8;
function replicaLabel({replicas,replica_lanes:n,replica_count}) {
    const lanes = replicas?.map(p => p.parallel) ?? (replica_count === 3 ? [n,7-n,1] : [n,replicaParallel(n)-n]);
    return `${lanes.length === 3 ? '三' : '双'}副本 · ${lanes.join(' + ')} 路`;
}
const laneLabel = plan => plan.replicas ? replicaLabel(plan) :
    plan.flash_duet ? '双流交错' : plan.flash_duet === false ? '已退回单路' : number(plan.parallel) + ' 路';
function contextFacts(plan, config = {}) {
    const context = plan.context_per_lane ?? config.context, parallel = plan.parallel ?? config.parallel;
    if (plan.flash_duet) {
        // The widest prompt was quoted with two output slots. A short
        // prompt can spend the remaining workspace on a longer answer.
        const input = plan.flash_duet_peer_prompt, peak = plan.flash_duet_peer_tokens;
        const joint = Math.min(input + 2, peak);
        return html`<dt>主路上下文</dt><dd>${number(context)} token</dd>
            <dt>第二路输入</dt><dd>最多 ${number(input)} token</dd>
            <dt>输入＋预留输出</dt><dd>建议不超过 ${number(joint)} token</dd>
            ${joint < peak ? html`<dt>极短输入时</dt><dd>合计上限 ${number(peak)} token</dd>` : ''}
            <dt>空间不足时</dt><dd>两路共用断点空间，后到请求排队</dd>
            ${plan.flash_duet_splits ? html`<dt>双流交接</dt><dd>主路 ${plan.flash_duet_splits[0]} 层 · 第二路 ${plan.flash_duet_splits[1]} 层</dd>` : ''}`;
    }
    const pool = plan.kv_pool_tokens ?? config.kv_pool_tokens;
    return pool > 0 ? html`<dt>单路上限</dt><dd>${number(context)} token</dd>
        <dt>共享 KV 池</dt><dd>${number(parallel)} 路共用 ${number(pool)} token</dd>` :
        html`<dt>每路上下文</dt><dd>${contextLabel({context,parallel})}</dd>`;
}
const layerRange = (begin,end) => begin + (end === begin+1 ? '' : '–' + (end-1)) + ' 层';

function describePlan(plan, config, devices) {
    function place(stage,role,tone) {
        const device = devices.find(d => d.gpu === stage.gpu);
        const limit = config?.gpus?.find(g => g.gpu === stage.gpu)?.vram_mib;
        const total = limit ? limit * 2**20 : plan.vram_bytes;
        const ratio = total ? decimal(stage.bytes / total * 100, 1) + '%' : '—';
        const detail = limit && ratio === '100.0%' && total > stage.bytes ? '限额余 ' + memory(total - stage.bytes) :
            (limit ? '占显存限额 ' : '占计划总量 ') + ratio;
        return html`<div class="placement ${tone}">
            <div class="row"><strong>${icon('chip')} ${device ? 'GPU ' + stage.gpu + ' · ' : ''}${gpuName(device || stage)}</strong><span>${role}</span></div>
            ${meter(stage.bytes,total,tone)}
            <div class="row fine"><span>${limit ? usedOf(stage.bytes,total) : memory(stage.bytes)}</span>
                <span>${detail}</span></div>
        </div>`;
    }
    if (plan.prefill_helper) return prefill.describe(plan,config,place);
    const input = hardware.prefillStages(plan);
    return html`<div class="placements">${(plan.stages || []).map((stage,index) => {
        const role = hasNumber(stage.begin) && hasNumber(stage.end) ? '第 ' + layerRange(stage.begin,stage.end) : '预填与生成';
        if (plan.replicas) return place(stage,`${'ABC'[stage.replica]} 组 · ${role}`,stage.replica ? 'orange' : 'cyan');
        const part = input !== plan.stages && input[index];
        const label = part ? `长文预填 ${layerRange(part.begin,part.end)} · 生成 ${layerRange(stage.begin,stage.end)}` : role;
        return place(stage,label,index ? 'orange' : 'cyan');
    })}</div>`;
}


function compactTokens(tokens) {
    return tokens > 0 && tokens % 1024 === 0 ? number(tokens/1024) + 'K' : number(tokens);
}
function compactGiB(mib) {
    return hasNumber(mib) ? Number(decimal(mib / 1024)) : '—';
}
async function copyText(button, text, title) {
    try {
        await navigator.clipboard.writeText(text);
        const content = button.innerHTML;
        button.disabled = true;
        button.textContent = '已复制';
        setTimeout(() => { button.innerHTML = content; button.disabled = false; },1500);
    } catch {
        modal(title,html`<p>选中下方内容复制。</p><textarea readonly id="copy-text" rows="5" aria-label="${title}">${text}</textarea>`);
        el('copy-text').select();
    }
}
