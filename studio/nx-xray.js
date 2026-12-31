'use strict';

// Request receipts: every counter the engine reports for one completion, and a frozen
// X-RAY of the account's recent slice. Navigation never polls; new completions do not move it.
const nxXray = (() => {
    const efforts = {low:'低', high:'高', xhigh:'极高'};
    const labels = {fp32:'FP32', f16:'FP16', f16x2:'FP16 ×2', i8:'INT8', i8x2:'INT8 ×2', i8x3:'INT8 ×3', i8x4:'INT8 ×4',
        flash_iq:'IQ · 门控 / 上投影', q8_digits:'Q8 · K256', q8_block32:'Q8 · K32'};
    const tones = ['var(--accent)', 'var(--signal)', 'var(--warn)', 'var(--ok)', 'var(--ink2)', 'var(--err)', 'var(--line2)'];
    const {num, dec, mem, pct, sec} = fmt;
    const sum = values => values.reduce((a, b) => a + (b || 0), 0);
    const ratio = (a, b) => b ? dec(pct(a, b), 1) + '%' : '—';
    function share(count, total) {
        if (count === total) return '100%';
        const value = pct(count, total);
        return value >= 99.95 ? '>99.9%' : dec(value, 1) + '%';
    }
    const ms = v => v < 1000 ? num(v) + ' ms' : sec(v) + ' s';

    function verification(r) {
        const {proposed:n, accepted, verified_rows:rows, verified_batches:batches, flash_ahead:ahead} = r;
        if (!n || !fmt.finite(accepted)) return '';
        const pair = ahead?.enabled && ahead.attempts > 0;
        const times = [['排队', r.queue_ms], ['预填', r.prompt_ms], ['生成', r.decode_ms]];
        const total = sum(times.map(([, v]) => v));
        return html`<div class="xr-verify">
            <div class="metrics">
                <div><span class="lab">草稿采纳</span><span class="num md">${dec(pct(accepted, n), 1)}<small>%</small></span></div>
                <div><span class="lab">验证批次</span><span class="num md">${num(batches)}</span></div>
                <div><span class="lab">每批验证</span><span class="num md">${batches ? dec(rows / batches) : '—'}<small>行</small></span></div>
                <div><span class="lab">${pair ? '提前验证复用' : '实际起草'}</span><span class="num md">${pair ? dec(pct(ahead.reused, ahead.attempts), 1) : num(r.drafted)}<small>${pair ? '%' : '步'}</small></span></div>
            </div>
            <div class="bar tall" title="采纳 ${num(accepted)} / 提议 ${num(n)} token"><i class="acc" style="width:${pct(accepted, n)}%"></i></div>
            ${total > 0 ? html`<div class="xr-rail">${times.map(([name, v], i) => html`<i class="t${i}" style="width:${pct(v, total)}%" title="${name} ${dec(v, 1)} ms"></i>`)}</div>
                <div class="xr-tags">${times.map(([name, v], i) => html`<span class="t${i}">${name} ${ms(v)}</span>`)}</div>` : ''}
        </div>`;
    }
    function documentPrefix(r) {
        const marks = r.flash_prefix || {}, doc = r.document_prefix || {};
        if (!(doc.restored_tokens || doc.retained_tokens || doc.relay_bytes || marks.cuts || marks.saved_bytes || marks.restored_bytes)) return '';
        const common = r.history_common_tokens, hit = r.cached_tokens, pending = r.input_tokens - hit, gap = common - hit;
        const tags = [doc.restored_tokens > 0 ? `从第 ${num(doc.restored_tokens)} 个 token 恢复` : doc.retained_tokens > 0 ? `保留至第 ${num(doc.retained_tokens)} 个 token` : '',
            doc.relay_bytes > 0 && `辅助卡回传 ${mem(doc.relay_bytes)}`, marks.cuts > 0 && `新增 ${num(marks.cuts)} 个断点`,
            marks.saved_bytes > 0 && `写入 ${mem(marks.saved_bytes)}`, marks.restored_bytes > 0 && `读回 ${mem(marks.restored_bytes)}`].filter(Boolean);
        return html`<div class="opt-block"><div class="row between"><span class="lab">同文改问</span><span class="small muted">${tags.join(' · ')}</span></div>
            ${hit > 0 ? html`<p class="note">复用 <b>${num(hit)}</b> token${pending > 0 ? html`，本次还需预填约 <b>${num(pending)}</b> token` : ''}。</p>` : ''}
            ${gap > 0 ? html`<p class="note">开头 ${num(common)} 个 token 相同，${hit > 0 ? `其中 ${num(gap)} 个在最近断点后，仍需重算。` : '未命中可用断点，这部分也需重算。'}</p>` : ''}</div>`;
    }
    function precisionRows(r, config) {
        if (!config || !nxOpt.mixed(config)) return [];
        const expert = r.prefill_expert_rows, dense = r.prefill_dense_rows;
        if (nxOpt.flashBoost(config)) {
            if (!fmt.finite(expert?.flash_iq)) return [['Flash 混合预填', '引擎未报告分项']];
            const total = expert.flash_iq + expert.fp32;
            if (!total) return [['混合预填', '本次没有预填行']];
            return [['IQ 门控与上投影', `${num(expert.flash_iq)} / ${num(total)} 行`], ['其中 IQ 下投影', num(r.flash_iq_down_rows) + ' 行'], ['全 FP32 专家路径', num(expert.fp32) + ' 行'],
                ...[['q8_digits','K256 定点'], ['q8_block32','K32 定点'], ['fp32','FP32']].filter(([k]) => dense?.[k]).map(([k, label]) => ['主干投影 · ' + label, num(dense[k]) + ' 行'])];
        }
        if (!fmt.finite(expert?.i8x3) || !fmt.finite(dense?.f16)) return [['混合预填', '引擎未报告分项']];
        const total = sum(Object.values(expert)), projections = sum(Object.values(dense));
        if (!total && !projections) return [['混合预填', '本次没有预填行']];
        const fraction = (part, whole) => whole ? num(part) + ' / ' + num(whole) + ' 行' : '无记录';
        return [expert.i8x2 && ['两段补偿 · 各层合计', fraction(expert.i8x2, total)], ['三段补偿 · 各层合计', fraction(expert.i8x3, total)],
            ...[['q8_block32','分块 Q8 · 32 列'], ['q8_digits','整行 Q8'], ['f16x2','双段 FP16'], ['f16','FP16'], ['fp32','FP32']].filter(([k]) => dense[k])
                .map(([k, label]) => ['输出投影 · ' + label, fraction(dense[k], projections)]),
            total && expert.fp32 === total && ['专家计算', '本次预填使用 FP32']].filter(Boolean);
    }
    function demandRows(bins) {
        if (!Array.isArray(bins) || bins.length !== 5) return [];
        const total = sum(bins);
        return total ? [['冷专家需求', `${mem(total)} · ${dec(pct(bins[0] + bins[1], total), 1)}% 只用 1–4 行`]] : [];
    }
    function cpuRows(r, plan) {
        if (!plan?.cpu_gate_slots) return [];
        if (![r.cpu_picks, r.cpu_gate_batches, r.cpu_gate_late].every(fmt.finite)) return [['CPU 协助', '引擎未报告计数']];
        const prefill = r.expert_cpu_rows || 0, pair = plan.codec_policy === 'elastic' && plan.parallel === 2 && plan.batch_decode;
        if (!r.cpu_gate_batches && !prefill && !r.expert_cpu_single && !(pair && r.cpu_picks)) return [['CPU 协助', '本次未派发任务']];
        return [pair && ['CPU 专家路由', `共 ${num(r.cpu_picks)} 次，含预填和生成`], prefill && ['CPU 预填', `${num(r.expert_cpu_prefill)} 组冷专家 · ${num(prefill)} 次路由`],
            r.expert_cpu_single && ['CPU 单词元', num(r.expert_cpu_single) + ' 次路由'], r.expert_cpu_wire_bytes && [pair ? '预填协作传输' : '协作传输', mem(r.expert_cpu_wire_bytes) + ' · 不含权重'],
            r.cpu_gate_batches && ['CPU 解码', `派发 ${num(r.cpu_gate_batches)} 批`], r.cpu_gate_batches && ['专家投影', `采用 ${num(r.cpu_picks - prefill)} 对 · GPU 补算 ${num(r.cpu_gate_late)} 对`],
            r.expert_down_hits > 0 && ['下投影复用', num(r.expert_down_hits) + ' 次']].filter(Boolean);
    }
    function counts(r, s) {
        const plan = s.service.plan, config = s.service.config, ck = r.flash_checkpoint, ahead = r.flash_ahead;
        return [
            ['输入 / 命中 / 输出', `${num(r.input_tokens)} / ${num(r.cached_tokens)} / ${num(r.output_tokens)}`],
            r.reasoning_tokens > 0 && ['其中思考' + (efforts[r.reasoning_effort] ? ' · ' + efforts[r.reasoning_effort] : ''), `${num(r.reasoning_tokens)} token · ${share(r.reasoning_tokens, r.output_tokens)}`],
            ['排队 / 模型首 token', `${num(r.queue_ms)} / ${num(r.model_first_ms)} ms`],
            ['预填 / 生成', `${num(r.prompt_ms)} / ${num(r.decode_ms)} ms`],
            r.ple_read_ms > 0 && ['预填读表 · PLE', dec(r.ple_read_ms, 1) + ' ms · 可与计算重叠'],
            plan?.flash_duet && fmt.finite(r.pipelined_tokens) && ['其中交错生成', num(r.pipelined_tokens) + ' token'],
            r.handoff_bytes > 0 && ['跨卡交接', `${num(r.handoff_bytes / 2**20)} MiB · ${dec(r.handoff_ms)} ms`],
            r.relay_tokens > 0 && ['跨卡预填', `${num(r.relay_tokens)} token · ${num(r.prefill_step)} 行分块 · ${sec(r.relay_ms)} s`],
            ...nxOpt.timing(r, plan), ...precisionRows(r, config), ...cpuRows(r, plan), ...demandRows(r.expert_demand_bytes),
            r.expert_h2d_bytes > 0 && ['本次专家上传', mem(r.expert_h2d_bytes)],
            r.expert_h2d_bytes > 0 && fmt.finite(r.expert_prefill_bytes) && ['其中预填', `${mem(r.expert_prefill_bytes)} · ${dec(pct(r.expert_prefill_bytes, r.expert_h2d_bytes), 1)}%`],
            r.expert_prefetch_bytes > 0 && ['提前上传', mem(r.expert_prefetch_bytes) + ' · 已计入上传'],
            r.expert_host_hit_bytes > 0 && ['主存专家复用', mem(r.expert_host_hit_bytes) + ' · 免读文件，已计入上传'],
            r.expert_panel_bytes > 0 && ['整层面板累计', mem(r.expert_panel_bytes) + ' · Q6 逻辑量，实际上传计入提前上传'],
            r.expert_panel_bytes > 0 && ['其中显存复用', `${mem(r.expert_panel_reuse_bytes)} · ${share(r.expert_panel_reuse_bytes, r.expert_panel_bytes)}`],
            r.expert_panel_bytes > 0 && ['原位转回热槽', mem(r.expert_promoted_bytes) + ' · 按近期路由保留'],
            r.expert_shadow_bytes > 0 && ['临借槽命中', mem(r.expert_shadow_bytes) + ' · 免主机读取'],
            r.proposed > 0 && ['采纳 / 提议', `${num(r.accepted)} / ${num(r.proposed)} token`],
            r.flash_triple?.batches && ['RT 三行验证', `${num(r.flash_triple.batches)} 轮 · 首词命中 ${num(r.flash_triple.first)} · 两词全中 ${num(r.flash_triple.both)}`],
            ahead?.enabled && ['提前验证', `尝试 ${num(ahead.attempts)} 次 · 复用 ${num(ahead.reused)} 次`],
            ahead?.enabled && ['预判额外开销', `草稿 ${num(ahead.drafted)} 步 · 未复用 ${num(ahead.wasted_layers)} 层`],
            plan?.batch_verify && fmt.finite(r.joint_batches) && ['其中联合验证', `${num(r.joint_batches)} 批 · 采纳 ${num(r.joint_accepted)} / ${num(r.joint_proposed)} token`],
            r.lookup_proposed > 0 && ['其中原文查找', `${num(r.lookup_accepted)} / ${num(r.lookup_proposed)} token · ${num(r.lookup_batches)} 批`],
            r.repaired > 0 && ['状态修复', num(r.repaired) + ' token'],
            r.replayed > 0 && ['回放重算', num(r.replayed) + ' token'],
            ck && ['预填 / 解码让位', `${num(ck.prefill_pauses)} / ${num(ck.decode_pauses)} 次`],
            ck && ['断点写入 / 读回', `${mem(ck.saved_bytes)} / ${mem(ck.restored_bytes)}`],
            ck && ['最长等待', dec(ck.max_wait_ms, 1) + ' ms'],
        ].filter(Boolean);
    }

    function receiptBody(r, s) {
        const replica = s.service.plan?.replicas?.[r.replica];
        return html`<div class="row between" style="margin-bottom:12px"><span class="row" style="gap:8px"><code>${r.id}</code><span class="tag">${L.endings[r.reason] || r.reason || '—'}</span>
                ${replica ? html`<span class="tag acc">副本 ${'ABC'[r.replica]}</span>` : ''}${s.prefill_advice?.request_id === r.id ? html`<span class="tag" data-tone="ok">分段实测</span>` : ''}</span>
                <button type="button" class="b sm" data-xray="${r.id}">执行剖面 · X-RAY ${ic('arrow')}</button></div>
            <div class="metrics" style="margin-bottom:14px">
                <div><span class="lab">${r.reasoning_tokens > 0 ? '首段（含思考）' : '首个片段'}</span><span class="num md">${fmt.finite(r.first_visible_ms) ? num(r.first_visible_ms) : '—'}<small>ms</small></span></div>
                <div><span class="lab">预填</span><span class="num md">${dec(r.prefill_tps, 1)}<small>tok/s</small></span></div>
                <div><span class="lab">生成</span><span class="num md">${dec(r.decode_tps, 1)}<small>tok/s</small></span></div>
                <div><span class="lab">总耗时</span><span class="num md">${sec(r.total_ms)}<small>s</small></span></div></div>
            ${verification(r)}
            ${documentPrefix(r)}
            <details class="fold" open><summary>全部计数 · 输入 ${num(r.input_tokens)} · 输出 ${num(r.output_tokens)}</summary>
                <dl class="kv">${counts(r, s).map(([k, v]) => html`<dt>${k}</dt><dd>${v}</dd>`)}</dl></details>`;
    }
    function detail(r) {
        const s = nx.state;
        if (!r || !s) return;
        nx.modal({title:'请求详情', sec:'RECEIPT · ' + fmt.short(r.id), wide:true, body:receiptBody(r, s)});
        $('nx-modal-body').onclick = event => {
            const id = event.target.closest('[data-xray]')?.dataset.xray;
            if (id) xray(s.recent.includes(r) ? s.recent : [r], id);
        };
    }

    // ---------- X-RAY ----------
    let records = null, index = 0, depth = 1, bin = 0;
    function path(name, rows) {
        const parts = Object.entries(rows || {}).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
        const total = sum(parts.map(([, v]) => v));
        if (!total) return '';
        return html`<div class="xr-matrix"><div class="row between"><b>${name}</b><span class="mono small">${num(total)} 行</span></div>
            <div class="xr-strip">${parts.map(([, v], i) => html`<i style="width:${pct(v, total)}%;background:${tones[i]}"></i>`)}</div>
            ${parts.map(([key, v], i) => html`<div class="xr-legend"><i style="background:${tones[i]}"></i><span>${labels[key] || key}</span><b>${num(v)}</b><em>${ratio(v, total)}</em></div>`)}</div>`;
    }
    function prefillPart(r) {
        const chunks = r.prefill_chunks || [], stages = r.prefill_stage_ms || [], added = r.input_tokens - r.cached_tokens;
        return html`<section class="xr-sec"><div class="ph"><span class="pi">01</span><h2>预填路径</h2><span class="en">MATRIX</span></div>
            <div class="row between small"><span>新读 <b class="mono">${num(added)}</b></span><span>复用 <b class="mono">${num(r.cached_tokens)}</b></span></div>
            <div class="bar" style="margin:6px 0 12px"><i class="acc" style="width:${pct(added, r.input_tokens)}%"></i></div>
            ${chunks.length ? html`<div class="chips xr-chunks" aria-label="实际预填分块，顺序排列">${chunks.map(([n, c]) => html`<span>${num(n)}${c > 1 ? html`<b> ×${num(c)}</b>` : ''}</span>`)}</div>` : ''}
            ${path('主干投影', r.prefill_dense_rows)}${path('路由专家', r.prefill_expert_rows)}
            <dl class="kv" style="margin-top:10px">${r.flash_iq_down_rows > 0 ? html`<dt>其中 IQ 下投影</dt><dd>${num(r.flash_iq_down_rows)} 行</dd>` : ''}
                ${r.ple_read_ms > 0 ? html`<dt>分层嵌入读表</dt><dd>${dec(r.ple_read_ms, 1)} ms</dd>` : ''}
                ${stages.length > 1 ? html`<dt>分段耗时</dt><dd>${stages.map(n => dec(n, 1)).join(' / ')} ms</dd>` : ''}</dl>
            <p class="note">${added > 0 ? '按各层上报的计算行数分组。读表与分段计算可能重叠。' : '本次没有新增预填。'}</p></section>`;
    }
    function bins(r) {
        const group = (r.draft_confidence || []).filter(b => b.depth === depth);
        return Array.from({length:10}, (_, i) => group.find(b => b.decile === i) || {issued:0, verified:0, accepted:0});
    }
    function columns(r) {
        const list = bins(r), top = Math.max(1, ...list.map(b => b.issued));
        return html`<div class="xr-cols" role="slider" tabindex="0" aria-label="置信度区间，方向键切换" aria-valuemin="0" aria-valuemax="9" aria-valuenow="${bin}">
            ${list.map((b, i) => html`<button type="button" class="xr-col" data-bin="${i}" aria-pressed="${i === bin}" tabindex="-1">
                <span class="xr-stack" style="height:${pct(b.issued, top)}%">
                    <i class="u" style="flex:${b.issued - b.verified}"></i><i class="r" style="flex:${b.verified - b.accepted}"></i><i class="a" style="flex:${b.accepted}"></i></span>
                <small>${b.issued ? num(b.issued) : ''}</small><em>${i * 10}%</em></button>`)}</div>
            ${(() => { const b = list[bin]; return html`<div class="xr-view"><b>${bin * 10}–${bin * 10 + 10}%</b><span>采纳 <b>${num(b.accepted)}</b></span>
                <span>拒绝 <b>${num(b.verified - b.accepted)}</b></span><span>未验证 <b>${num(b.issued - b.verified)}</b></span><b>${ratio(b.accepted, b.verified)}</b></div>`; })()}`;
    }
    function draftPart(r) {
        const levels = [...new Set((r.draft_confidence || []).map(b => b.depth))];
        return html`<section class="xr-sec"><div class="ph"><span class="pi">02</span><h2>草稿置信度</h2><span class="en">DRAFT</span>
                <div class="tools"><span class="seg xr-depth">${levels.map(d => html`<button type="button" data-depth="${d}" aria-pressed="${d === depth}" aria-label="第 ${d} 个草稿位置">D${d}</button>`)}</span></div></div>
            ${levels.length ? html`<div class="xr-key small"><span>提议数 · 按前缀置信度分箱</span><span><i class="a"></i>采纳</span><span><i class="r"></i>拒绝</span><span><i class="u"></i>未验证</span></div>
                <div id="xr-graph">${columns(r)}</div>` : html`<div class="empty" style="padding:24px 0">${r.drafted ? '本次没有置信度分箱记录。' : '本次未执行原生草稿预测。'}</div>`}
            ${r.draft_cost?.length ? html`<div class="scroll-x"><table class="tbl" style="margin-top:12px"><thead><tr><th>起草宽度</th><th class="r">批次</th><th class="r">跳过延伸</th><th class="r">采纳 / 验证</th><th class="r">每批耗时</th></tr></thead>
                <tbody>${r.draft_cost.map(c => html`<tr><td>${c.depth} 步</td><td class="r">${num(c.batches)}</td><td class="r">${num(c.skipped)}</td>
                    <td class="r">${num(c.accepted)} / ${num(c.verified)}</td><td class="r">${c.batches ? dec(c.elapsed_ms / c.batches) + ' ms' : '—'}</td></tr>`)}</tbody></table></div>
                <p class="note">按实际起草宽度计整批时间。上图按草稿位置统计，采纳率以已验证为分母。${r.screened_rows ? `词表预筛覆盖 ${num(r.screened_rows)} / ${num(r.verified_rows)} 行验证。` : ''}</p>` : ''}</section>`;
    }
    function paintXray() {
        const r = records[index];
        const stats = [['输入', num(r.input_tokens), 'tok'], ['预填', dec(r.prefill_tps, 1), 'tok/s'], ['首段', num(r.first_visible_ms), 'ms'],
            ['输出', num(r.output_tokens), 'tok'], ['生成', dec(r.decode_tps, 1), 'tok/s'], ['草稿采纳', ratio(r.accepted, r.proposed), '']];
        const clocks = [['排队', r.queue_ms], ['预填', r.prompt_ms], ['生成', r.decode_ms]], width = sum(clocks.map(([, v]) => v));
        const pad = n => String(n).padStart(2, '0');
        write('nx-modal-sec', 'X-RAY · ' + fmt.short(r.id));
        write('nx-modal-body', html`<div class="row between xr-head">
                <span class="row" style="gap:6px"><button type="button" class="b sm" id="xr-older" aria-label="上一条，较早" ${attr('disabled', index === records.length - 1)}>←</button>
                    <b class="mono">${pad(records.length - index)} / ${pad(records.length)}</b>
                    <button type="button" class="b sm" id="xr-newer" aria-label="下一条，较新" ${attr('disabled', !index)}>→</button>
                    <code class="small">${r.id}</code></span><span class="tag">${L.endings[r.reason] || r.reason || '—'}</span></div>
            <div class="xr-top"><div><span class="lab">总耗时</span><span class="num xl">${sec(r.total_ms)}<small>s</small></span></div>
                <div class="metrics">${stats.map(([k, v, u]) => html`<div><span class="lab">${k}</span><span class="num md">${v}<small>${u}</small></span></div>`)}</div></div>
            ${width > 0 ? html`<div class="xr-rail">${clocks.map(([k, v], i) => html`<i class="t${i}" style="width:${pct(v, width)}%" title="${k}"></i>`)}</div>
                <div class="xr-tags">${clocks.map(([k, v], i) => html`<span class="t${i}">${k} ${dec(v, 1)} ms</span>`)}</div>` : ''}
            <div class="xr-grid">${prefillPart(r)}${draftPart(r)}</div>`);
    }
    function pickDepth(r) {
        const conf = r.draft_confidence || [];
        if (!conf.length) return;
        if (!conf.some(b => b.depth === depth)) depth = conf[0].depth;
        const group = conf.filter(b => b.depth === depth);
        bin = group.reduce((p, b) => p.issued > b.issued ? p : b).decile;
    }
    function xray(recent, id) {
        if (!recent?.length) return;
        records = recent.slice();
        index = Math.max(0, records.findIndex(r => r.id === id));
        depth = 1;
        pickDepth(records[index]);
        nx.modal({title:'执行剖面', sec:'X-RAY', wide:true, body:''});
        $('nx-modal').style.width = 'min(96vw, 1120px)';
        paintXray();
        const body = $('nx-modal-body');
        body.onclick = event => {
            const b = event.target.closest('button');
            if (!b) return;
            if (b.id === 'xr-older' || b.id === 'xr-newer') {
                index += b.id === 'xr-older' ? 1 : -1;
                pickDepth(records[index]);
                paintXray();
                $(b.id)?.focus({preventScroll:true});
            }
            if (b.dataset.depth) { depth = Number(b.dataset.depth); pickDepth(records[index]); paintXray(); }
            if (b.dataset.bin) { bin = Number(b.dataset.bin); write('xr-graph', columns(records[index])); }
        };
        body.onkeydown = event => {
            if (!event.target.closest('.xr-cols')) return;
            const next = {ArrowLeft:bin - 1, ArrowDown:bin - 1, ArrowRight:bin + 1, ArrowUp:bin + 1, Home:0, End:9}[event.key];
            if (next == null) return;
            event.preventDefault();
            bin = Math.max(0, Math.min(9, next));
            write('xr-graph', columns(records[index]));
            body.querySelector('.xr-cols')?.focus();
        };
    }
    return {detail, xray, verification, share};
})();
