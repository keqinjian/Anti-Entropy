'use strict';

// A frozen slice of this account's recent completions. Navigation never polls
// the inference process and a new completion cannot move the selection.
const requestScope = (() => {
    const dialog = el('xray');
    const labels = {fp32:'FP32', f16:'FP16', f16x2:'FP16 ×2', i8:'INT8', i8x2:'INT8 ×2',
        i8x3:'INT8 ×3', i8x4:'INT8 ×4', flash_iq:'IQ · 门控 / 上投影', q8_digits:'Q8 · K256', q8_block32:'Q8 · K32'};
    const colors = ['#dcff28','#67dfee','#ffa066','#ceb7ff','#c5cfce','#f4d76e','#63a9fa'];
    const sum = values => values.reduce((a,b)=>a+b,0);
    const ratio = (a,b) => b ? decimal(pct(a,b),1)+'%' : '—';
    const pad = n => String(n).padStart(2,'0');
    let records, index, reasons, bins, depth, versions;

    function path(name,rows) {
        const parts = Object.entries(rows || {}).filter(([,v])=>v>0).sort((a,b)=>b[1]-a[1]);
        const total = sum(parts.map(([,v])=>v));
        if (!total) return '';
        return html`<div class="xr-matrix">
            <div class="xr-pair"><strong>${name}</strong><span>${number(total)} 行</span></div>
            <div class="xr-strip">${parts.map(([,v],i)=>html`<i style="width:${pct(v,total)}%;background:${colors[i]}"></i>`)}</div>
            ${parts.map(([key,v],i)=>html`<div class="xr-legend" style="--color:${colors[i]}">
                <b>${labels[key] || key}</b><em>${number(v)}</em><span>${ratio(v,total)}</span></div>`)}
        </div>`;
    }
    function prefill(r) {
        const chunks = r.prefill_chunks || [];
        const stages = r.prefill_stage_ms || [];
        const added = r.input_tokens-r.cached_tokens;
        return html`<section class="xr-mats">
            <h3><i>01</i> 预填路径 <small>MATRIX</small></h3>
            <div class="xr-cache"><div>新读 <b>${number(added)}</b></div><div>复用 <b>${number(r.cached_tokens)}</b></div></div>
            <div class="xr-line"><i style="width:${pct(added,r.input_tokens)}%"></i></div>
            ${chunks.length ? html`<div class="xr-blocks" tabindex="0" aria-label="实际预填分块，顺序排列">
                ${chunks.map(([n,c])=>html`<span>${number(n)}${c>1?html`<b> ×${number(c)}</b>`:''}</span>`)}
            </div>` : ''}
            ${path('主干投影',r.prefill_dense_rows)}
            ${path('路由专家',r.prefill_expert_rows)}
            ${r.flash_iq_down_rows>0 ? html`<div class="xr-pair"><span>其中 IQ 下投影</span>${number(r.flash_iq_down_rows)} 行</div>` : ''}
            ${r.ple_read_ms>0 ? html`<div class="xr-pair"><span>分层嵌入读表</span>${decimal(r.ple_read_ms,1)} ms</div>` : ''}
            ${stages.length>1 ? html`<div class="xr-pair"><span>分段耗时</span>${stages.map(n=>decimal(n,1)).join(' / ')} ms</div>` : ''}
            <p>${added>0 ? '按各层上报的计算行数分组。读表与分段计算可能重叠。' : '本次没有新增预填。'}</p>
        </section>`;
    }

    // A single oblique bar per confidence band. Height measures attempts,
    // not a percentage. Keep the axis linear even for one large last bin.
    function columns() {
        const max = Math.max(1,...bins.map(b=>b.issued));
        const top = Math.ceil(max/4)*4;
        return html`<svg viewBox="0 0 632 230" aria-hidden="true">
            <defs>
                <linearGradient x1="0" y1="0" x2="0" y2="1" id="xr-light">
                    <stop offset="0" stop-color="#f0ff34"/><stop offset="1" stop-color="#9fc30a"/>
                </linearGradient>
            </defs>
            <g font-size="11" fill="#94a7a0" stroke-width="1" font-family="var(--mono)">
                ${[0,1,2,3,4].map(i=>html`<g transform="translate(0 ${191-37*i})">
                    <text x="33" y="-9" text-anchor="end">${number(i*top/4)}</text>
                    <path d="M44 0 l24 -14 H611" stroke="#3a4946" fill="none" stroke-dasharray="${i?'2 4':'0'}"/>
                </g>`)}
                ${bins.map((b,i)=>{
                    const x = 50+54*i;
                    const parts = [[b.accepted,'url(#xr-light)','#f0ff7c','#657e09'],
                        [b.verified-b.accepted,'#ff8744','#ffc27c','#ac4c1c'],
                        [b.issued-b.verified,'#70827e','#aabcb3','#3d514e']];
                    let y=191;
                    return html`<g class="xr-bin" data-bin="${i}" transform="translate(${x} 0)">
                        <rect class="xr-hit" x="-4" width="54" height="228"/>
                        <path d="M0 191 h34 l17 -10 h-34z" fill="#263433"/>
                        <path d="M17 181 v-148" stroke="#273735" stroke-dasharray="2 5"/>
                        ${parts.map(([v,face,cap,side])=>{
                            if (!v) return '';
                            const h=v/top*148;
                            y-=h;
                            return html`<g transform="translate(0 ${y})">
                                <path d="M0 0h34l17 -10h-34z" fill="${cap}"/>
                                <rect width="34" height="${h}" fill="${face}"/>
                                <path d="M34 0 l17 -10 v${h} l-17 10z" fill="${side}"/>
                            </g>`;
                        })}
                        ${b.issued ? html`<text x="23" y="${y-17}" fill="#eff8e8" font-size="13" text-anchor="middle">${number(b.issued)}</text>` : ''}
                        <text x="16" y="214" text-anchor="middle" font-size="13">${10*i}%</text>
                    </g>`;
                })}
                <text x="611" y="214" text-anchor="end" font-size="13">100%</text>
            </g>
        </svg>`;
    }

    function details(i) {
        const b = bins[i], graph=el('xr-graph');
        for (const bin of graph.querySelectorAll('[data-bin]')) bin.classList.toggle('active',+bin.dataset.bin===i);
        const band = i*10+'–'+(i+1)*10+'%';
        graph.setAttribute('aria-valuenow',i);
        graph.setAttribute('aria-valuetext',band+'，已核验 '+b.verified+'，采纳 '+b.accepted+'，未核验 '+(b.issued-b.verified));
        write('xr-view',html`<b>${band}</b><span>采纳 <strong>${number(b.accepted)}</strong></span>
            <span>拒绝 <strong>${number(b.verified-b.accepted)}</strong></span>
            <span>未验证 <strong>${number(b.issued-b.verified)}</strong></span>
            <b>${ratio(b.accepted,b.verified)}</b>`);
    }
    function choose(level) {
        depth=level;
        const counts=records[index].draft_confidence;
        const group=counts.filter(b=>b.depth===level);
        const at=group.reduce((p,b)=>p.issued>b.issued?p:b);
        bins=Array.from({length:10},(_,i)=>group.find(b=>b.decile===i)||{issued:0,verified:0,accepted:0});
        for (const key of dialog.querySelectorAll('[data-depth]')) key.setAttribute('aria-pressed',+key.dataset.depth===level);
        write('xr-graph',columns());
        details(at.decile);
    }
    function draft(r) {
        const levels=[...new Set(r.draft_confidence?.map(b=>b.depth))];
        return html`<section class="xr-bins">
            <h3><i>02</i> 草稿置信度 <small>DRAFT</small>
                <span>${levels.map(d=>html`<button data-depth="${d}" aria-label="第 ${d} 个草稿位置">D${d}</button>`)}</span></h3>
            ${levels.length ? html`<div class="xr-key"><span>提议数 · 按前缀置信度分箱</span>
                <span>采纳</span><span>拒绝</span><span>未验证</span></div>
                <div id="xr-graph" role="slider" tabindex="0" aria-label="置信度区间，方向键切换"
                     aria-valuemin="0" aria-valuemax="9"></div>
                <div id="xr-view"></div>` : html`<div class="xr-absent">${r.drafted?'本次没有置信度分箱记录。':'本次未执行原生草稿预测。'}</div>`}
            ${r.draft_cost?.length ? html`<div class="xr-cost">
                <div><span>起草宽度</span><span>批次</span><span>跳过延伸</span><span>采纳 / 验证</span><span>每批耗时</span></div>
                ${r.draft_cost.map(c=>html`<div><span>${c.depth} 步</span><span>${number(c.batches)}</span>
                    <span>${number(c.skipped)}</span><span>${number(c.accepted)} / ${number(c.verified)}</span>
                    <span>${c.batches?decimal(c.elapsed_ms/c.batches)+' ms':'—'}</span></div>`)}
                </div><p>按实际起草宽度计整批时间。上图按草稿位置统计，采纳率以已验证为分母。${r.screened_rows ? html`词表预筛覆盖 ${number(r.screened_rows)} / ${number(r.verified_rows)} 行验证。` : ''}</p>` : ''}
        </section>`;
    }
    function render(next) {
        index=next;
        const r=records[index];
        const stats=[['输入',number(r.input_tokens),'tok'],['预填',decimal(r.prefill_tps,1),'tok/s'],
            ['首段',number(r.first_visible_ms),'ms'],['输出',number(r.output_tokens),'tok'],
            ['生成',decimal(r.decode_tps,1),'tok/s'],['草稿采纳',ratio(r.accepted,r.proposed),'']];
        const clocks=[['排队',r.queue_ms],['预填',r.prompt_ms],['生成',r.decode_ms]];
        const width=sum(clocks.map(([,v])=>v||0));
        write('xray',html`<div class="xr-head">
            <button id="xr-older" aria-label="上一条，较早" ${disabled(index===records.length-1)}>←</button>
            <b>${pad(records.length-index)} / ${pad(records.length)}</b>
            <button id="xr-newer" aria-label="下一条，较新" ${disabled(!index)}>→</button>
            <code>${r.id}</code>
            <span>${reasons[r.reason]||r.reason}</span>
            <button id="xr-close" autofocus aria-label="关闭执行剖面">${icon('close')}</button></div>
            ${versions ? html`<div class="xr-versions">
                <b>历史实测</b>
                ${versions.map((v,i)=>html`<button data-version="${i}" aria-pressed="${v.records===records}">${v.label}</button>`)}
                <span>引擎耗时 · 各方案按自身历史继续</span>
            </div>` : ''}
            <div class="xr-top">
                <div><h2 id="xray-title">执行剖面 <i>X-RAY</i></h2>
                     <div class="xr-seconds">${seconds(r.total_ms)}<small>s</small></div></div>
                <div class="xr-kpi">${stats.map(([name,n,s])=>html`<div><small>${name}</small>
                    <b>${n}</b><em>${s}</em></div>`)}</div>
            </div>
            <div class="xr-clock">
                <div class="xr-rail">${clocks.map(([,v])=>html`<i style="width:${pct(v,width)}%"></i>`)}</div>
                <div class="xr-tags">${clocks.map(([k,v])=>html`<span>${k} ${decimal(v,1)} ms</span>`)}</div>
            </div>
            <div class="xr-grid">${prefill(r)}${draft(r)}</div>`);
        if (r.draft_confidence?.length) choose(r.draft_confidence.some(b=>b.depth===depth) ? depth : r.draft_confidence[0].depth);
        dialog.scrollTop=0;
    }

    dialog.onclick=e=>{
        const btn=e.target.closest('button');
        if (btn?.id==='xr-close') dialog.close();
        else if (btn?.dataset.depth) choose(+btn.dataset.depth);
        else if (btn?.hasAttribute('data-version')) {
            const i=+btn.dataset.version;
            records=versions[i].records;
            render(index);
            dialog.querySelector(`[data-version="${i}"]`).focus({preventScroll:true});
        }
        else if (btn?.id==='xr-older' || btn?.id==='xr-newer') {
            render(index+(btn.id==='xr-older'?1:-1));
            el(el(btn.id).disabled?'xr-close':btn.id).focus({preventScroll:true});
        }
    };
    dialog.onpointerover=e=>{
        const col=e.target.closest('[data-bin]');
        if (col && !col.classList.contains('active')) details(+col.dataset.bin);
    };
    dialog.onkeydown=e=>{
        if (e.target.id!=='xr-graph') return;
        const value=+e.target.getAttribute('aria-valuenow');
        const wanted={ArrowLeft:value-1, ArrowDown:value-1, ArrowRight:value+1, ArrowUp:value+1, Home:0, End:9}[e.key];
        if (hasNumber(wanted)) {
            e.preventDefault();
            details(Math.max(0,Math.min(9,wanted)));
        }
    };
    dialog.onclose=()=>{ records=versions=bins=null; write('xray',''); };
    function open(recent,id,endings,plans=null) {
        if (!recent.length) return;
        versions=plans;
        records=recent;
        reasons=endings;
        depth=1;
        render(Math.max(0,recent.findIndex(r=>r.id===id)));
        dialog.showModal();
    }
    function compare(plans,current,id) {
        open(plans[current].records,id,{},plans);
    }
    return {open:(recent,id,endings)=>open(recent.slice(),id,endings),compare};
})();
