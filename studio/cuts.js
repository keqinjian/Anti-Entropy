'use strict';

// A cut is the first layer on the next card. Timings and estimates come from the local manager.
const cutEditor = (() => {
    const valid = cuts => Array.isArray(cuts) && [2,3].includes(cuts.length) &&
        cuts.every((n,i) => Number.isInteger(n) && n >= 2 && n < 40 && (!i || n > cuts[i-1]));
    const label = cuts => cuts?.length ? cuts.join(' / ') : '自动';
    const same = (a,b) => label(a) === label(b);
    function planned(plan) {
        const head = plan?.prefill_helper;
        return head?.following?.length ? [head.layers,...head.following.map(s => s.end)] : null;
    }
    function candidate(advice,cuts) {
        return advice?.candidates.find(c => same(c.cuts,cuts));
    }
    const duration = ms => !hasNumber(ms) ? '—' : ms >= 1000 ? seconds(ms) + ' s' : number(ms) + ' ms';

    function card(context, runtime) {
        const {advice,earlier,previous,ready,active,failed} = context;
        if (!advice && !previous) return '';
        const choice = previous ? candidate(advice,previous.next) : advice.candidates[0];
        const measured = advice?.prompt_ms, busy = app.busy();
        const title = !previous ? '长文预填 · 切点对比' : ready ? '分段预算已核算' : failed ? '分段未通过' : '下次部署 · 分段草稿';
        const delta = context.plan?.vram_bytes - previous?.vram;
        const cost = delta ? '计划显存' + (delta > 0 ? '多用 ' : '少用 ') + memory(Math.abs(delta)) : '容量已核算';
        const note = previous ? (ready ? cost + '。用相同长文复测耗时。' :
            active ? '现有服务未变。停服释放显存后再预览。' : '请先预览容量，再决定是否启动。') :
            choice ? '预计预填少用 ' + duration(choice.estimated_saving_ms) : '收益在回算误差内，建议保留原分段。';
        const action = (kind,name,css='') => html`<button type="button" data-segment="${kind}" class="${css}"
            ${disabled(busy)}>${name}</button>`;
        return html`<section class="panel cut-offer" aria-label="长文预填分段建议">
            <div class="row"><h3>${title}</h3>
                ${advice ? html`<small>${number(advice.input_tokens)} token · ${number(advice.window)} 行窗口</small>` : ''}
            </div>
            ${advice && (choice || !previous) ? html`<div class="cut-bars">
                <div><span>实测 · ${label(advice.original)}</span>${meter(measured,measured)}<b>${duration(measured)}</b></div>
                ${choice ? html`<div><span>预计 · ${label(choice.cuts)}</span>
                    ${meter(choice.estimated_prompt_ms,measured)}<b>${duration(choice.estimated_prompt_ms)}</b></div>` : ''}
            </div>` : html`<p class="cut-change">切点从 ${label(previous.original)} 改为 ${label(previous.next)}</p>`}
            ${earlier ? html`<p class="cut-outcome">同长度对照 · 上次预计 ${duration(earlier.estimated_prompt_ms)}，
                实测${measured >= earlier.estimated_prompt_ms ? '多用' : '少用'} ${duration(Math.abs(measured-earlier.estimated_prompt_ms))}。</p>` : ''}
            <div class="row"><p>${note}</p>
                <div class="actions">
                    ${previous ? action('undo',ready && !active ? '还原并预览' : '还原分段','link') : ''}
                    ${runtime && previous && active ? html`<a href="#deploy">查看部署页 ${icon('arrow')}</a>` :
                        action('edit',advice ? '测算依据' : '修改切点','link')}
                    ${!previous && choice ? action('suggest',active ? '填入下次部署' : '预览建议') :
                        previous && !active && !ready ? action('preview','预览预算') : ''}
                </div>
            </div>
        </section>`;
    }

    const order = config => [...config.gpus.slice(1),config.gpus[0]].map(d => d.gpu);
    function route(gpus,cuts) {
        if (!valid(cuts) || cuts.length+1 !== gpus.length) return '';
        const ends = [...cuts,40];
        const parts = gpus.map((gpu,i) => ({gpu,begin:ends[i-1] || 0,end:ends[i]}));
        return html`<div class="cut-track" aria-hidden="true">
            ${parts.map(p => html`<i style="flex:${p.end-p.begin}"></i>`)}
        </div><div class="cut-legend">${parts.map(p => html`<span>GPU ${p.gpu} · ${layerRange(p.begin,p.end)}</span>`)}</div>`;
    }
    function preview(config) {
        const cuts = config.inference?.cuts;
        if (!cuts || cuts.length+1 !== config.gpus.length) return '';
        return html`<div class="divider"><h3>预填顺序 · 待核算</h3>
            ${route(order(config),cuts)}
            <p>主卡保留全层，负责生成。各卡能否容纳新分段，以预算预览为准。</p>
        </div>`;
    }
    function evidence(advice,gpus,estimate) {
        const actual = [...advice.helper_stages_ms,advice.suffix_stage_ms];
        const rows = gpus.map((gpu,i) => ['GPU ' + gpu,actual[i],estimate?.stage_ms?.[i]]);
        rows.push(['跨卡交接',advice.handoff_ms,estimate?.handoff_ms],
            ['整段预填',advice.prompt_ms,estimate?.estimated_prompt_ms]);
        return html`<table class="compare-grid cut-times">
            <thead><tr><th scope="col">执行顺序</th>
                <th scope="col">实测 · ${label(advice.original)}</th>
                ${estimate ? html`<th scope="col">预计 · ${label(estimate.cuts)}</th>` : ''}
            </tr></thead>
            <tbody>${rows.map(([name,t,p]) => html`<tr><th scope="row">${name}</th>
                <td>${duration(t)}</td>${estimate ? html`<td>${duration(p)}</td>` : ''}</tr>`)}</tbody>
        </table>
        <p>各段用时有重叠。回算原分配的误差为 ${duration(advice.model_error_ms)}。${estimate ?
            '预计预填少用 ' + duration(estimate.estimated_saving_ms) + '，含跨卡交接。' : '仅显示这次长文的实测。'}</p>`;
    }

    function open(context, commit) {
        const {config,plan,advice,active} = context;
        const gpus = order(config);

        const current = config.inference.cuts, automatic = planned(plan);
        const compare = advice?.candidates || [];
        const window = advice?.window || plan?.prefill_window || config.inference.window;
        const staging = prefill.bridge(gpus.length,window);
        let choice;
        modal('长文分段 · 调整切点',html`<div id="cut-editor">
            <p>${advice ? '最近一次跨卡预填 ' + number(advice.input_tokens) + ' token · ' : ''}
                ${window ? number(window) + ' 行窗口' : '自动窗口'} · 锁页上限 ${number(config.pinned_mib)} MiB</p>
            <div class="actions quick-settings" id="cut-options">
                <button data-option="-1">自动分段</button>
                ${compare.map((option,i) => html`<button data-option="${i}">建议 ${i+1} · ${label(option.cuts)}</button>`)}
            </div>
            <p>切点是下一张卡接手的起始层。按顺序填写 2–39 的递增整数。</p>
            <div class="fields cut-fields">${gpus.slice(1).map((gpu,i) => html`<label>
                GPU ${gpus[i]} → GPU ${gpu}<input type="number" min="2" max="39" inputmode="numeric"
                    id="cut-${i}" placeholder="自动" aria-label="GPU ${gpu} 接手的起始层">
            </label>`)}</div>
            <div id="cut-map"></div><p id="cut-warning" role="alert" class="warning"></p>
            <div id="cut-evidence"></div>
            <p>每次交接用两块锁页中转区${staging ? '，共 ' + memory(staging) : '，窗口越大占用越多'}。${plan?.peak_pinned_bytes ?
                '含装载的计划峰值 ' + memory(plan.peak_pinned_bytes) + '。' : ''}</p>
            ${active ? html`<p>只填写部署草稿，正在运行的服务继续使用原分配。</p>` : ''}
        </div>`,context.canPlan ? '预览所选分段' : '填入部署草稿',()=>commit(choice));
        const fields = gpus.slice(1).map((_,i)=>el('cut-'+i));
        const group = el('cut-options');
        function update(cuts) {
            choice = cuts;
            const invalid = cuts && !valid(cuts) ? '每个切点都要填写，后一个切点须更大。' :
                inference.mixed(config) ? prefill.cutIssue(config,app.state.devices,cuts || []) : '';
            const estimate = candidate(advice,cuts);
            el('accept').disabled = !!invalid || same(cuts,current);
            put('cut-warning',invalid);
            for (const b of group.children) {
                const index = Number(b.dataset.option);
                b.setAttribute('aria-pressed',index === -1 ? !cuts : compare[index] === estimate);
            }
            write('cut-map',invalid ? '' : route(gpus,cuts || (!current && automatic)));
            write('cut-evidence',advice ? evidence(advice,gpus,estimate) : '');
        }
        function select(cuts) {
            fields.forEach((f,i) => { f.value = cuts?.[i] ?? (!current && automatic ? automatic[i] : ''); });
            update(cuts);
        }
        group.onclick = event => {
            const option = event.target.closest('[data-option]');
            if (option) select(compare[Number(option.dataset.option)]?.cuts);
        };
        for (const input of fields) input.oninput = () => update(fields.map(f=>f.valueAsNumber));
        select(current || compare[0]?.cuts);
    }

    return {valid,label,same,planned,preview,card,open};
})();
