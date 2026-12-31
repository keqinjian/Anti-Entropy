'use strict';

nx.register('archive', (() => {
    const PHASES = [['inspect','通读'], ['review','审阅'], ['patch','补丁'], ['small','小改'], ['medium','中改']];
    const COLORS = ['var(--ink)', 'var(--accent)', 'var(--signal)', 'var(--ink2)', 'var(--line2)'];
    const sets = typeof replaySets === 'undefined' ? [] : replaySets;
    const flow = typeof observedFlow === 'undefined' ? null : observedFlow;
    let root, pick = 0, cold = false;

    function lanes(set) {
        const total = r => (cold ? r.metrics.startup_and_task_ms : r.metrics.total_ms);
        const max = Math.max(...set.rows.map(total));
        const best = Math.min(...set.rows.map(total));
        return set.rows.map((r, i) => {
            const startup = cold ? (r.metrics.startup_and_task_ms - r.metrics.total_ms) : 0;
            const parts = PHASES.map(([k]) => r.requests[k]?.total_ms || 0);
            return html`<div class="arch-row" ${attr('data-best', total(r) === best)}>
                <div class="who"><b>${set.labels[i]}</b><div class="lab" style="margin-top:4px">${(set.devices[i] || []).join(' + ')}</div></div>
                <div class="lane">${cold ? html`<i style="width:${startup / max * 100}%;background:repeating-linear-gradient(-45deg,var(--line2) 0 3px,transparent 3px 6px)" title="启动 ${fmt.sec(startup)} s"></i>` : ''}
                    ${parts.map((ms, j) => html`<i style="width:${ms / max * 100}%;background:${COLORS[j]}" title="${PHASES[j][1]} · ${fmt.sec(ms)} s"></i>`)}</div>
                <div class="num sm" style="text-align:right">${fmt.sec(total(r))}<small>s</small></div>
            </div>`;
        });
    }
    function table(set) {
        return html`<div class="scroll-x" style="margin-top:14px"><table class="tbl"><thead><tr><th>配置</th><th class="r">首字 s</th><th class="r">新增预填 tok/s</th>
            <th class="r">生成 tok/s</th><th class="r">任务 s</th><th class="r">启动 s</th><th class="r">显存 GiB</th><th class="r">通过</th></tr></thead>
            <tbody>${set.rows.map((r, i) => html`<tr><td class="t"><b>${set.labels[i]}</b></td><td class="r">${fmt.sec(r.metrics.ttft_ms)}</td>
                <td class="r">${fmt.num(r.metrics.fresh_prefill_tps)}</td><td class="r">${fmt.dec(r.metrics.decode_tps, 1)}</td>
                <td class="r">${fmt.sec(r.metrics.total_ms)}</td><td class="r">${fmt.dec(r.startup_s, 1)}</td>
                <td class="r">${fmt.gib(r.plan?.vram_bytes)}</td><td class="r">${r.metrics.passed ?? '—'} / 5</td></tr>`)}</tbody></table></div>`;
    }

    function flowChart() {
        if (!flow) return '';
        const W = 760, H = 180, pad = 28;
        let t = 0;
        const rows = flow.samples.map(([dt, delta, writing, reading]) => {
            const row = {start:t, dt, rate:dt > 0 ? delta / dt * 1000 : 0, writing, reading};
            t += dt;
            return row;
        });
        const max = Math.max(1, ...rows.map(r => r.rate)), sorted = rows.map(r => r.rate).sort((a, b) => a - b);
        const hot = sorted[Math.floor(sorted.length * .9)] || max;
        const x = ms => pad + ms / t * (W - pad * 2), y = v => H - 22 - v / max * (H - 40);
        const peak = rows.reduce((a, b) => (b.rate > a.rate ? b : a), rows[0]);
        const written = rows.filter(r => r.writing).reduce((n, r) => n + r.rate * r.dt / 1000, 0);
        const busy = rows.filter(r => r.writing).reduce((n, r) => n + r.dt, 0);
        return html`<div class="ph"><span class="pi">02</span><h2>吞吐实录</h2><span class="en">THROUGHPUT LOG</span>
                <div class="tools"><span class="lab">${modelName(flow.model)} · ${fmt.tokens(flow.context)} · ${flow.lanes} 路</span></div></div>
            <div class="metrics" style="margin-bottom:14px">
                <div><span class="lab">平均生成</span><span class="num md">${fmt.dec(busy ? written / busy * 1000 : 0, 1)}<small>tok/s</small></span></div>
                <div><span class="lab">峰值采样</span><span class="num md">${fmt.dec(peak.rate, 1)}<small>tok/s</small></span></div>
                <div><span class="lab">记录时长</span><span class="num md">${fmt.sec(t)}<small>s</small></span></div>
                <div><span class="lab">显卡</span><span class="small" style="display:block;margin-top:8px">${flow.cards.map(c => `${fmt.gpu(c)} L${c.begin}–${c.end - 1}`).join(' / ')}</span></div></div>
            <svg class="flow" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="逐段生成速度">
                <line class="axis" x1="${pad}" x2="${W - pad}" y1="${H - 22}" y2="${H - 22}"/>
                ${[0.5, 1].map(f => html`<line class="axis" stroke-dasharray="2 4" x1="${pad}" x2="${W - pad}" y1="${y(max * f)}" y2="${y(max * f)}"/>
                    <text x="${W - pad + 4}" y="${y(max * f) + 3}">${Math.round(max * f)}</text>`)}
                <g class="bars">${rows.map(r => html`<rect class="${r.rate >= hot && r.rate > 0 ? 'hot' : ''}" x="${x(r.start) + .5}" width="${Math.max(1, x(r.start + r.dt) - x(r.start) - 1)}"
                    y="${y(r.rate)}" height="${Math.max(r.rate > 0 ? 1 : 0, H - 22 - y(r.rate))}"><title>${fmt.dec(r.rate, 1)} tok/s</title></rect>`)}
                    ${rows.filter(r => r.reading).map(r => html`<rect x="${x(r.start)}" width="${Math.max(1, x(r.start + r.dt) - x(r.start))}" y="${H - 18}" height="4" style="fill:var(--signal)"><title>预填</title></rect>`)}</g>
                <text x="${pad}" y="${H - 4}">0 s</text><text x="${W - pad}" y="${H - 4}" text-anchor="end">${fmt.sec(t)} s</text>
            </svg>
            <div class="legend" style="margin-top:8px"><span><i style="background:var(--ink)"></i>生成速度</span><span><i style="background:var(--accent)"></i>前 10% 采样</span>
                <span><i style="background:var(--signal)"></i>预填中</span></div>`;
    }

    function head() {
        const set = sets[pick];
        const totals = set ? set.rows.map(r => (cold ? r.metrics.startup_and_task_ms : r.metrics.total_ms)) : [];
        const best = Math.min(...totals), base = totals[0];
        return html`<span class="deco-word" aria-hidden="true">MEASURED</span>
            <div class="ar-copy"><div class="row"><span class="tag acc">FIELD RECORD</span><span class="lab">开发机 · 真实工单 · 逐请求计时</span></div>
                <h2>实测档案</h2>
                <p>同一份长文工单，从单卡到多卡逐级提速，每一个数字都来自真机计时。<br>本机的成绩，在「运行」页实时生成。</p></div>
            ${set ? html`<div class="ar-stats">
                <div><span class="lab">最快完成 · ${set.labels[totals.indexOf(best)]}</span><span class="num xl">${fmt.sec(best)}<small>s</small></span></div>
                <div><span class="lab">相对${set.labels[0]}</span><span class="num xl">${fmt.dec(base / best, 2)}<small>×</small></span></div></div>` : ''}`;
    }

    function mount(node) {
        root = node;
        root.innerHTML = esc(html`<div class="g"><section class="p dark c12 ar-head" id="ar-head"></section>
            <section class="p c12" id="ar-replay"></section><section class="p c12" id="ar-flow"></section></div>`);
        root.addEventListener('click', event => {
            const b = event.target.closest('button');
            if (b?.dataset.set) { pick = Number(b.dataset.set); render(); }
            if (b?.id === 'ar-cold') { cold = !cold; render(); }
        });
    }
    function render() {
        if (!root) return;
        const set = sets[pick];
        write(root.querySelector('#ar-head'), head());
        write(root.querySelector('#ar-replay'), set ? html`<div class="ph"><span class="pi">01</span><h2>同题会话对照</h2><span class="en">SESSION REPLAY</span>
                <div class="tools"><button class="b sm ${cold ? 'ink' : 'ghost'}" id="ar-cold" aria-pressed="${cold}">计入启动</button></div></div>
            ${sets.length > 1 ? html`<div class="seg" style="margin-bottom:14px">${sets.map((x, i) => html`<button data-set="${i}" aria-pressed="${i === pick}">${x.title}</button>`)}</div>` :
                html`<p class="lab" style="margin-bottom:10px">${set.title}</p>`}
            <div class="legend" style="margin-bottom:6px">${PHASES.map(([, n], i) => html`<span><i style="background:${COLORS[i]}"></i>${n}</span>`)}
                ${cold ? html`<span><i style="background:repeating-linear-gradient(-45deg,var(--line2) 0 2px,transparent 2px 4px)"></i>启动</span>` : ''}</div>
            ${lanes(set)}${table(set)}
            <p class="note">五个请求依次读取同一份长文并追问；条长为耗时，最短者高亮。后续请求命中前文缓存，所以远快于首个通读。</p>` :
            html`<div class="empty">没有随附的会话记录。</div>`);
        root.querySelector('#ar-flow').hidden = !flow;
        write(root.querySelector('#ar-flow'), flowChart());
    }
    return {mount, render};
})());
