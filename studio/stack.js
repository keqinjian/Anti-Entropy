'use strict';

// The isometric projection is shared across all four GPU slots. Device labels
// and layer ranges come from the current plan, never from the artwork.
const stackPortrait = (() => {
    const repeat = (count, draw) => Array.from({length:count}, (_, i) => draw(i));
    const plane = 'matrix(.92 .38 -.92 .38 446 0)';
    const outline = 'M11 0H220L240 20V226L226 240H16L0 224V11Z';
    const leads = repeat(4, i => html`<g transform="rotate(${i * 90} 120 120)">
        <path d="M64 17h112M72 22h96M40 26h52l12 12h29l13-13h48" fill="none" stroke="currentColor"/>
        <path d="M82 35h75" stroke="currentColor" stroke-width="6" stroke-dasharray="1.5 2.3"/>
        ${repeat(7, j => html`<path transform="translate(${j*4} 0)" d="M110 62V40M54 19v13l22 22v12M29 34v17l19 19v19"
            stroke="currentColor" stroke-width=".85" fill="none"/>`)}
        <circle cx="19" cy="19" r="5" fill="#151716" stroke="#dadfdc"/>
        <path d="M16 19h6m-3-3v6" stroke="#f4f5e6" stroke-width=".8"/>
        <rect x="75" y="48" width="90" height="11" fill="currentColor"/>
        <path d="M80 53h80" stroke="#85887f" stroke-width="6" stroke-dasharray=".6 4"/>
    </g>`);
    const frame = html`<defs>
        <pattern id="press-dots" width="13" height="13" patternUnits="userSpaceOnUse">
            <circle cx="1" cy="1" r=".75" fill="#747975"/>
        </pattern>
        <pattern id="press-screen" width="3" height="3" patternUnits="userSpaceOnUse">
            <circle cx="1" cy="1" r=".72" fill="#171a18"/>
        </pattern>
        <pattern id="press-hatch" width="5" height="5" patternUnits="userSpaceOnUse">
            <path d="M0 5L5 0" stroke="#101210" stroke-width="1.7"/>
        </pattern>
        <linearGradient id="press-aluminium" x1="0" x2="1" y1="0" y2=".75">
            <stop stop-color="#969d9c"/><stop offset=".31" stop-color="#fafcf5"/>
            <stop offset=".74" stop-color="#cacfc9"/><stop offset="1" stop-color="#737a79"/>
        </linearGradient>
        <g id="press-top">
            <path d="${outline}" fill="url(#press-aluminium)" stroke="#fff" stroke-width="1.5"/>
            <path d="${outline}" fill="url(#press-screen)" opacity=".42"/>
            <path d="M13 8H216L232 24V222L222 232H20L8 220V13Z" stroke="#222" stroke-width="1.5" fill="none"/>
            <g color="#272b28">${leads}</g>
            <path d="M66 66h108v108H66z" fill="#1a1b1a" stroke="#0a0a0a" stroke-width="10" stroke-dasharray="1.6 1.1"/>
            <path d="M69 69h102v102H69z" stroke="#eef2df" stroke-width=".8" fill="none"/>
            <path d="M73 87V73h14m65 0h15v14m0 66v14h-15m-65 0H73v-14" fill="none" stroke="#e5ff27" stroke-width="3"/>
            <use href="#brand" x="84" y="85" width="72" height="65" color="#e2ff21"/>
            <path d="M103 155h34" stroke="#e2ff21" stroke-dasharray="1.5 1.5" stroke-width="3"/>
            <path d="M186 12v60h42v-42l-18-18Z" fill="#151715"/>
            <path d="M192 25h12l17 17v13h-29Z" fill="#e2ff21"/>
            <path d="M192 25h12l17 17v13h-29Z" fill="url(#press-hatch)"/>
            <path d="M14 171h38l20 20v36H28l-14-14Z" fill="#262926"/>
            <path d="M24 186h19l17 17v13H35l-11-11Z" stroke="#eaf0e4" stroke-width="4" fill="none"/>
        </g>
        <g id="press-side">
            <path d="M-221 85-206 97-14 182H12L208 97L221 86V99L208 112L12 193H-14L-206 113L-221 100Z"
                fill="#181b1b" stroke="#8f938a" stroke-width=".8"/>
            <path d="M-220 86L-207 99L-15 179H12L209 97L220 86V99L209 110L12 191H-15L-207 111L-220 99Z"
                stroke="#d5d8cb" stroke-width=".7" fill="#333635"/>
            <g transform="matrix(.92 .38 0 1 -204 103)">
                <path d="M2 3h196" stroke="#868e88" stroke-dasharray="1 3" stroke-width="7"/>
                <path d="M13 3h14m9 0h3M134 3h48" stroke="#111" stroke-width="5"/>
                <path d="M14 3h10m111 0h19" stroke="#f1f5e9" stroke-width="1.5"/>
            </g>
            <path d="M25 181l164-68" stroke="#0c0e0c" stroke-width="7" stroke-dasharray="2 1"/>
            <path d="M25 184l162-67" stroke="currentColor" stroke-width="1.5"/>
        </g>
        <g id="press-base">
            <path d="${outline}" fill="#252925" stroke="#cdd3c9" stroke-width="2"/>
            <g color="#ced4c5">${leads}</g>
            <rect x="69" y="69" width="102" height="102" fill="#161815" stroke="#d6dbc9"/>
            <path d="M90 120h60m-30-30v60" stroke="#e2ff21" stroke-width="2"/>
        </g>
        <g id="press-layer">
            <path d="${outline}" fill="#141715" stroke="currentColor" stroke-width="2"/>
            <path d="${outline}" fill="currentColor" opacity=".17"/>
            <path d="M18 13H214L227 26V221L221 227H24L13 216V18Z" stroke="currentColor" stroke-width="1.5" fill="none"/>
            ${repeat(4,i => html`<g transform="rotate(${i*90} 120 120)">
                <path d="M33 22h178" stroke="currentColor" stroke-width="6" stroke-dasharray="1 2"/>
                <path d="M29 33h172m-6 6H39" stroke="currentColor" opacity=".8"/>
                <circle cx="22" cy="22" r="3" stroke="currentColor" fill="#151715"/>
            </g>`)}
            ${repeat(4, j => repeat(4, k => html`<g transform="translate(${48+j*37} ${48+k*37})">
                <rect width="32" height="32" fill="currentColor"/>
                <rect x="5" y="5" width="22" height="22" fill="url(#press-hatch)"/>
            </g>`))}
        </g>
        <g id="press-guide">
            <rect width="736" height="500" fill="url(#press-dots)" opacity=".38"/>
            <g stroke="#a3a8a0" fill="none" stroke-width=".7">
                <circle cx="446" cy="249" r="241" opacity=".25"/>
                <circle cx="446" cy="249" r="227" stroke-dasharray="2 8" opacity=".65"/>
                <path d="M-8 493 753 178M-10 193l762 314M446 0v500M224 110v294M667 110v294" opacity=".29" stroke-dasharray="3 4"/>
                <path d="M207 119h34m-17-17v34m426 271h34m-17-17v34M427 249h38m-19-19v38" opacity=".8"/>
            </g>
            <path d="M711 95v310" stroke="#bec3b9" stroke-dasharray="1 6" stroke-width="5" opacity=".85"/>
            <path d="M706 95v310" stroke="#dce2d3" stroke-dasharray="1 34" stroke-width="13"/>
            <path d="M705 56h12m-6-6v12M705 445h12m-6-6v12" stroke="#f1f4e7"/>
        </g>
    </defs>`;


    const colors = ['#e2ff21','#f7f9f2','#ff7849','#92e3d1'];
    function board(cards) {
        const level = (i, count) => 159 + (i - (count - 1)/2) * 34;
        const positions = cards.length ? cards : [{percent:0,color:'#999f98'}];
        const plate = (name,y) => html`<g class="press-part" style="--shift:${(157-y)*.72}px">
            <use href="#press-side" x="446" y="${y}" color="#b0b5ae"/>
            <g transform="translate(0 ${y})"><use href="#press-${name}" transform="${plane}"/></g>
        </g>`;
        return html`<svg class="press-graphic" viewBox="0 0 736 500" aria-hidden="true" focusable="false">
            <use href="#press-guide"/>
            <g fill="none" stroke="#a4ad9b" stroke-width="1" stroke-dasharray="5 5">
                <path d="M446 22v442M225 131v263M667 131v263M280 158v248M612 158v248"/>
            </g>
            ${plate('base',264)}
            ${positions.map(({color,percent,gpu},i) => {
                const y = level(i,positions.length);
                return html`<g class="press-part press-slot" data-board="${gpu}" color="${color}" style="--shift:${(157-y)*.55}px">
                    <g transform="translate(0 ${y})">
                        <use href="#press-side" x="446"/>
                        <use href="#press-layer" transform="${plane}"/>
                        <path d="M241 193l190 79h28l195-81" stroke="currentColor" stroke-width="2" fill="none"/>
                        <path d="M241 193l190 79h28l195-81" stroke="currentColor" opacity=".24" stroke-width="13" fill="none"/>
                        <g transform="matrix(.92 .38 0 1 240 190)">
                            <path d="M0 6h209" stroke="#141714" stroke-width="10"/>
                            <path d="M0 6h${2.09*percent}" stroke="currentColor" stroke-width="8" stroke-dasharray="3 1"/>
                        </g>
                        <g transform="matrix(.92 -.38 0 1 459 275)">
                            <rect y="-4" width="210" height="11" fill="currentColor"/>
                            <path d="M13 1h45m68 0h70" stroke="#151715" stroke-width="7" stroke-dasharray="1.5 2.5"/>
                        </g>
                    </g>
                </g>`;
            }).reverse()}
            ${plate('top',49)}
            <g class="press-lines" fill="none">
                ${cards.map(({color},i) => html`<path d="M193 ${(cards.length===4 ? 194 : 213)+i*36}h21L249 ${level(i,cards.length)+109}"
                    stroke="${color}" stroke-width="1"/>`)}
                <path d="M509 100l71-37h44" stroke="#f2f5ee"/><circle cx="509" cy="100" r="3" fill="#161716" stroke="#e2ff21"/>
                <path d="M550 431l53 27h48" stroke="#aaa"/><circle cx="550" cy="431" r="2.5" fill="#e2ff21"/>
            </g>
            <text x="624" y="58" text-anchor="end" fill="#eceeea" font-size="11">AE / CORE</text>
            <text x="658" y="461" fill="#c8cbc3" font-size="11">I/O</text>
        </svg>`;
    }

    // Directory names are hints for the poster only. The planner remains
    // the sole authority for enabling model-specific controls.
    function identity(config, model) {
        if (model) return models.name(model);
        if (!config.weights) return '本机模型';
        const path = config.weights.toLowerCase().split(/[\\/]/).reverse();
        for (const part of path) {
            if (/qwen[. _-]?4(?:$|[^0-9])/.test(part)) return 'Qwen4';
            if (/flash[. _-]?next/.test(part)) return 'Flash Next';
            if (part.includes('bonsai')) return 'Bonsai';
        }
        return '本机模型';
    }

    function handoff(plan, cards) {
        if (!plan?.flash_prefill_split || plan.stages.length !== 2) return '';
        const [a,b] = plan.stages;
        const cut = hardware.prefillStages(plan)[0].end;
        const colors = [a,b].map(s => cards.find(c => c.gpu === s.gpu).color);
        return html`<div class="press-cross" style="--front:${colors[0]};--rear:${colors[1]};--cols:${b.end}">
            <div class="press-cross-key">
                <strong>双卡分工</strong>
                <span>第 ${layerRange(cut,a.end)}双驻留</span>
                <em id="press-read">第 ${cut} 层 · 预填 GPU ${b.gpu} / 生成 GPU ${a.gpu}</em>
            </div>
            <div class="press-cross-body">
                <span>长文预填<br>单路生成</span>
                <div style="--index:${cut}">
                    <i style="--n:${cut}"></i><i style="--n:${a.end}"></i>
                    <input id="press-scan" type="range" min="0" max="${b.end-1}" value="${cut}"
                        data-front="${a.gpu}" data-rear="${b.gpu}" data-cold="${cut}" data-hot="${a.end}"
                        aria-label="查看每一层在两阶段的执行卡" aria-describedby="press-read">
                </div>
                <span>${cut} + ${b.end-cut}<br>${a.end} + ${b.end-a.end}</span>
            </div>
        </div>`;
    }

    function render(config, devices, plan, model, phase) {
        const stages = plan ? hardware.stages(plan) : [];
        const cards = config.gpus.map(({gpu,vram_mib},i) => {
            const device = devices.find(d => d.gpu === gpu);
            const stage = stages.find(s => s.gpu === gpu);
            const bytes = vram_mib * 2**20;
            const percent = plan ? pct(stage?.bytes,bytes) : pct(bytes,device?.vram_bytes);
            const layers = hasNumber(stage?.begin) && hasNumber(stage?.end) ? layerRange(stage.begin,stage.end) : null;
            return {gpu,device,layers,percent,color:colors[i]};
        });
        const amount = plan ? plan.vram_bytes : config.gpus.reduce((n,g) => n + g.vram_mib,0) * 2**20;
        const label = identity(config,model);
        const modelName = label.match(/^(Qwen4|Flash Next|Bonsai) (.+)$/);
        const section = modelName?.[1] ?? label;
        const detail = modelName?.[2] ?? (config.weights ? '本地 GGUF' : '等待选择权重');
        const layers = Math.max(0,...stages.map(s => s.end || 0));
        return html`<section class="press-poster" aria-label="设备分配与模型预算">
            <div class="press-stage">
                ${board(cards)}
                <div class="press-caption">
                    <div class="press-id"><i></i> ${'AE / ' + (plan ? 'PLAN' : 'DRAFT')} <span>${phase}</span></div>
                    <strong class="${section.length>8 ? 'compact' : ''}" title="${label}">${section}</strong>
                    <div class="press-kind">${detail}${layers ? html` <span>· ${layers} 层</span>` : ''}</div>
                </div>
                <div class="press-links">
                    ${cards.map(({gpu,device,color,layers,percent}) => html`<button type="button" data-board="${gpu}"
                        id="poster-gpu-${gpu}" style="--wire:${color}" ${disabled(!device)} title="调整 GPU ${gpu} 的显存上限 · ${plan ? '计划占限额' : '限额占设备容量'} ${decimal(percent,1)}%">
                        <span>GPU ${gpu} <b>${layers || (device ? decimal(percent,0)+'%' : '离线')}</b></span>
                        <strong>${device ? gpuName(device) : '未探测到'}</strong>
                    </button>`)}
                </div>
                <div class="press-vram">
                    <small>${plan ? '计划显存' : '显存上限合计'} <span>/ VRAM</span></small>
                    <div><b>${amount ? (amount>=2**30 ? gib(amount) : mib(amount)) : '—'}</b> ${amount&&amount<2**30?'MiB':'GiB'}</div>
                </div>
            </div>
            ${handoff(plan,cards)}
            <div class="press-resources">
                ${[['cores','物理核上限',number(config.cores),'核'],['ram_mib','内存上限',compactGiB(config.ram_mib),'GiB'],
                   ['context','单路上下文',compactTokens(plan?.context_per_lane ?? config.context),''],
                   ['parallel',plan?.flash_duet ? '双流交错' : '并发',number(plan?.parallel ?? config.parallel),'路']].map(([id,name,n,suffix]) =>
                   html`<button type="button" id="press-${id}" data-resource="${id}" ${disabled(el(id).disabled)}>
                       <span>${name}</span><strong>${n} <small>${suffix}</small></strong>
                   </button>`)}
            </div>
        </section>`;
    }
    let host, list;
    function highlight(gpu) {
        const on = !!gpu;
        if (host.dataset.active === gpu) return;
        host.dataset.active = gpu;
        for (const root of [host,list]) {
            root.querySelectorAll('[data-board]').forEach(row =>
                row.classList.toggle('board-active', on && row.dataset.board === gpu));
        }
    }
    function mount(id, listId) {
        host = el(id);
        list = el(listId);
        host.classList.add('press-sheet','arriving');
        write(id,html`<svg class="icons" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">${frame}</svg>
            <div id="press-art"></div>
            <button type="button" class="press-toggle" aria-label="合拢层板" aria-pressed="false">
                ${icon('deploy')} <span>合拢</span>
            </button>`);
        const collapse = host.querySelector('.press-toggle');
        collapse.onclick = () => {
            const compact = host.classList.toggle('packed');
            collapse.setAttribute('aria-pressed', compact);
            collapse.querySelector('span').textContent = compact ? '展开' : '合拢';
        };
        host.addEventListener('click', event => {
            const target = event.target.closest('[data-board],[data-resource]');
            if (!target) return;
            const field = el(target.dataset.resource || 'vram-' + target.dataset.board);
            if (!field || field.disabled) return;
            field.focus({preventScroll:true});
            field.select();
            field.scrollIntoView({block:'nearest'});
        });
        host.addEventListener('input', ({target}) => {
            if (target.id !== 'press-scan') return;
            const layer = target.valueAsNumber;
            const {front,rear,cold,hot} = target.dataset;
            const line = `第 ${layer} 层 · 预填 GPU ${layer < cold ? front : rear} / 生成 GPU ${layer < hot ? front : rear}`;
            target.parentElement.style.setProperty('--index',layer);
            target.setAttribute('aria-valuetext',line);
            put('press-read',line);
        });
        const rowAt = node => node?.closest('[data-board]')?.dataset.board || '';
        for (const root of [host,list]) {
            root.addEventListener('pointerover', event => highlight(rowAt(event.target)));
            root.addEventListener('pointerleave', () => highlight(rowAt(document.activeElement)));
            root.addEventListener('focusin', event => highlight(rowAt(event.target)));
            root.addEventListener('focusout', () => highlight(''));
        }
        setTimeout(() => host.classList.remove('arriving'), 750);
    }

    function update(config, devices, plan, model, phase) {
        const active = host.dataset.active;
        const art = el('press-art'), previous = art.rendered;
        write('press-art',render(config,devices,plan,model,phase));
        host.classList.toggle('scanning',phase === '核算中');
        if (previous !== art.rendered && active) {
            host.dataset.active = '';
            highlight(active);
        }
    }
    return {mount,update,identity};
})();
