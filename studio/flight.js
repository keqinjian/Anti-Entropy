'use strict';

// A single clock for completed requests in this account. Keep gaps to scale.
// “First” is the first client-visible piece, not the first internal model token.
const flight = (() => {
    let table = false;

    function list(rows, selected) {
        return html`<div class="history-head"><span>请求 ID</span><span>输入 / 输出</span><span>耗时</span></div>
            <div class="scroll-list">${rows.map(r => html`<button id="record-${r.id}" data-id="${r.id}" aria-pressed="${r === selected}">
                <span title="${r.id}">${r.id}</span><span>${number(r.input_tokens)} / ${number(r.output_tokens)}</span>
                <span>${seconds(r.total_ms)} s</span></button>`)}</div>`;
    }

    function track(rows, selected, endings) {
        const starts = rows.map(r => r.end_at_ms-r.total_ms);
        const origin = Math.min(...starts);
        const elapsed = Math.max(...rows.map(r => r.end_at_ms)) - origin;
        const output = rows.reduce((sum,r) => sum+r.output_tokens, 0);
        // Start instants are sufficient to find the maximum half-open overlap.
        const peak = Math.max(...starts.map(t => rows.filter((r,i) => starts[i]<=t && r.end_at_ms>t).length));
        const title = '从第一笔到达到最后一笔结束，包含排队和中途空闲。仅统计下方已结束的请求。';
        function span(from, to, kind) {
            if (to <= from) return '';
            return html`<i class="${kind}" style="left:${pct(from-origin,elapsed)}%;width:${pct(to-from,elapsed)}%"></i>`;
        }
        function lane(r,i) {
            const id = r.id.split('_').pop();
            const start = starts[i], end = r.end_at_ms;
            const queued = Math.min(end, start+(r.queue_ms || 0));
            const first = hasNumber(r.first_visible_ms) ? Math.min(end,Math.max(queued,start+r.first_visible_ms)) : end;
            const when = hasNumber(r.first_visible_ms) ? '首段 '+number(r.first_visible_ms)+' ms' : '未发出内容';
            const info = `${r.id} · ${endings[r.reason] || r.reason} · +${seconds(start-origin)} s 到达 · 排队 ${number(r.queue_ms)} ms · ${when} · 共 ${seconds(r.total_ms)} s`;
            return html`<button class="flight-row" id="record-${r.id}" data-id="${r.id}" title="${info}" aria-label="${info}" aria-pressed="${r===selected}">
                <b>#${id.slice(-5)}</b><span class="flight-scale" aria-hidden="true">
                    ${span(start,queued,'fq')}${span(queued,first,'ff')}${span(first,end,'fo')}
                </span><span>${number(r.output_tokens)}</span><span>${seconds(r.total_ms)}</span></button>`;
        }
        return html`<div class="flight" title="${title}">
            <header><span title="同时在途的请求数量，含排队">在途峰值 <b>${peak}</b></span><span>总输出 <b>${number(output)}</b></span>
                <span>全程 <b>${decimal(1000*output/elapsed,1)}</b> tok/s</span></header>
            <div class="flight-scroll"><div class="flight-row flight-axis"><span>ID</span>
                <span><b>0</b><b>+${seconds(elapsed)} s</b></span><span>输出</span><span>用时 s</span>
            </div>${rows.map(lane)}</div>
            <footer><span class="fq">排队</span><span class="ff">等待首段</span><span class="fo">首段后</span><small>全程含空闲</small></footer>
        </div>`;
    }

    function render(rows, selected, endings) {
        const available = rows.length >= 2 && rows.every(r => hasNumber(r.end_at_ms) &&
            hasNumber(r.total_ms) && r.total_ms>0 && hasNumber(r.output_tokens));
        el('request-view').hidden = !available;
        put('request-view',table ? '查看时序' : '查看列表');
        const prev = el('request-list').querySelector('.flight-scroll,.scroll-list');
        const top = prev?.scrollTop;
        // New completions are prepended. Keep the same request at the reading position.
        const anchor = top && prev.querySelector('[data-id]');
        const offset = anchor && anchor.getBoundingClientRect().top - prev.getBoundingClientRect().top;
        const content = !selected ? html`<p class="empty">完成后可在这里查看首字、预填和生成计时。</p>` :
            available && !table ? track(rows,selected,endings) : list(rows,selected);
        write('request-list',content);
        if (top && !prev.isConnected) {
            const box = el('request-list').querySelector('.flight-scroll,.scroll-list');
            const row = anchor && el(anchor.id);
            if (box) box.scrollTop = row ? row.getBoundingClientRect().top - box.getBoundingClientRect().top - offset : top;
        }
    }
    return { render, toggle() { table=!table; } };
})();
