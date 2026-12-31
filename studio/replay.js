'use strict';

const replay = (() => {
    const session = {inspect:'首次工具', review:'代码审查', patch:'补丁续问', small:'短审计', medium:'长审计'};
    const history = {review:'代码走读', follow:'回归测试', fill:'结构回填'};
    const prefillTasks = {cold:'冷态审查', service:'服务审查', warm:'热态复测', clients:'客户端', execution:'执行引擎',
        'lookup/checkpoint':'查找断点', 'tool/refill':'工具回填'};
    const precision = {strict:'严格',guarded:'Boost',progressive:'混合',staged:'混合','flash-iq':'Boost'};
    const packaged = typeof releaseEvidence === 'undefined' ? [] : releaseEvidence.map(set => {
        const names = set.kind === 'history' ? history : prefillTasks;
        const title = names === history ? 'Flash · 三轮长文' : 'Qwen4 · 七项预填';
        const rows = set.rows.map(r => ({...r, metrics:measure(r.requests, names, r.startup_s)}));
        const labels = rows.map(r => r.version + ' ' + precision[r.matmul]);
        return {title, names, labels, rows, initial:1};
    });
    const examples = [...packaged, ...replaySets];
    let group = examples[0], local, active = group?.initial ?? (group?.rows.length || 1) - 1, reference = 0;
    let names = group?.names || session, keys = Object.keys(names);
    let step = keys[0], cold = false, zoom = false;
    const cost = r => r.metrics[cold ? 'startup_and_task_ms' : 'total_ms'];
    const startup = r => r.metrics.startup_and_task_ms - r.metrics.total_ms;
    const remainder = r => r.metrics.total_ms - keys.reduce((sum, key) => sum + r.requests[key].total_ms, 0);
    const after = r => r.first_ms === null ? null : r.total_ms - r.first_ms;
    const duration = ms => Math.abs(ms) < 1000 ? decimal(ms, 1) + ' ms' : seconds(ms) + ' s';
    const delta = ms => html`<span class="rp-delta ${ms > 0 ? 'rp-more' : ''}">${ms > 0 ? '+' : ms < 0 ? '−' : ''}${duration(Math.abs(ms))}</span>`;

    function selectByKey(event) {
        const items = [...event.currentTarget.querySelectorAll('button')];
        const i = items.indexOf(event.target);
        const next = {Home:0, End:items.length - 1, ArrowLeft:i-1, ArrowRight:i+1, ArrowUp:i-1, ArrowDown:i+1}[event.key];
        if (i < 0 || next == null) return;
        event.preventDefault();
        const target = items[(next + items.length) % items.length];
        target.focus();
        target.click();
    }

    function selectReports(set) {
        group = set;
        names = set.names || session;
        keys = Object.keys(names);
        active = set.initial ?? set.rows.length - 1;
        reference = 0;
        step = keys[0];
        zoom = false;
        draw();
    }

    function inspect() {
        const views = group.rows.map((row,i) => ({
            label:group.labels[i],
            records:keys.map(key => {
                const r = row.requests[key];
                return {...r.engine, id:names[key], reason:r.ok ? '通过' : '未通过'};
            }).reverse()
        }));
        requestScope.compare(views,active,names[step]);
    }

    function synchronize(demo=false) {
        if (demo) {
            const flash=packaged.find(set=>set.names===history);
            if (flash) {
                selectReports(flash);
                active=flash.rows.length-1;
                draw();
            }
        }
        if (!group) return;
        const base=group.rows[reference];
        chronograph(group.title, group.rows.map((r,i)=>({
            title:group.labels[i], total:cost(r), startup:cold ? startup(r) : 0,
            note:i===reference ? '对照' : differences(r,base)?.text,
            turns:keys.map(k=>({name:names[k], ...r.requests[k]})),
        })), (i,j)=>{
            active=i;
            step=keys[j];
            draw();
            el('rp-inspect') ? inspect() : el('steps').scrollIntoView({block:'center'});
        });
    }

    function init() {
        write('replay', html`${titlebar('实测回放', html`<span id="source"></span>`, html`
            <label class="reference">任务<select id="scenario"></select></label>
            <label class="reference">对照<select id="reference"></select></label>
            <label class="toggle"><input type="checkbox" id="cold">计入启动</label>
            ${typeof observedFlow==='undefined' ? '' : html`<button id="rp-flow" type="button" aria-haspopup="dialog">吞吐实录</button>`}
            <button id="open" title="导入观测台导出的吞吐曲线、一份会话报告或两份同题实验报告">${icon('upload')} 导入报告</button>
            <input id="file" type="file" multiple accept=".json,application/json" hidden>`)}
            <section id="rp-empty" class="panel" hidden>
                <h2>没有可回放的任务</h2><p>导入五步会话、七项预填或三轮历史实验报告，在浏览器内查看请求耗时与设备分工。</p>
            </section>
            <div id="rp-session">
                <section class="rp-console" aria-label="方案用时对比">
                    <div id="rp-summary"></div>
                    <div class="rp-chart">
                        <div class="rp-top">
                            <div class="rp-lens"><h2 id="rp-chart-title"></h2><button id="rp-zoom"></button>
                                <button id="rp-clock" type="button" aria-haspopup="dialog">◴ 同步回放</button></div>
                            <div class="rp-key"><span id="rp-start">启动</span><span>等待首响应</span><span>后续执行</span><span id="rp-gap">计时差额</span></div>
                        </div>
                        <div class="rp-scope">
                            <div id="rp-options" role="group" aria-label="切换会话方案"></div>
                            <div id="rp-plot"></div>
                        </div>
                        <div class="rp-caption" id="rp-caption"></div>
                        <div id="rp-engine"></div>
                    </div>
                    <div id="rp-rates"></div>
                </section>
                <section class="rp-trace" aria-label="分步诊断">
                    <div class="row"><h2>请求拆解</h2><small id="rp-hint"></small></div>
                    <div id="steps" role="group" aria-label="选择请求"></div>
                    <div class="rp-lower">
                        <div id="rp-detail" aria-live="polite"></div>
                        <div id="rp-config"></div>
                    </div>
                </section>
            </div>
            <footer><span>报告只在浏览器内读取 · 同时选择两份同题预填或历史报告可对照</span><span>实测耗时与计划用量均为历史记录</span></footer>`);
        el('scenario').onchange = () => selectReports(examples[Number(el('scenario').value)] || local);
        el('rp-options').onkeydown = el('steps').onkeydown = selectByKey;
        el('rp-session').onclick = event => {
            if (event.target.closest('#rp-inspect')) return inspect();
            const plan = event.target.closest('[data-plan]'), request = event.target.closest('[data-step]');
            if (!plan && !request) return;
            if (plan) active = Number(plan.dataset.plan);
            if (request?.dataset.step) step = request.dataset.step;
            draw();
        };
        el('rp-zoom').onclick = () => { zoom = !zoom; draw(); };
        el('rp-clock').onclick = () => synchronize();
        if (el('rp-flow')) el('rp-flow').onclick = () => flowMonitor.review(observedFlow);
        el('rp-plot').onpointermove = event => {
            const part = event.target.closest('[data-readout]'), tip = el('rp-tip');
            tip.hidden = !part || event.pointerType !== 'mouse';
            if (tip.hidden) return;
            put('rp-tip', part.dataset.readout);
            const rect = event.currentTarget.getBoundingClientRect();
            tip.style.left = Math.min(event.clientX - rect.left, rect.width - tip.offsetWidth) + 'px';
            tip.style.top = event.clientY - rect.top - tip.offsetHeight - 12 + 'px';
        };
        el('rp-plot').onpointerleave = () => { el('rp-tip').hidden = true; };
        el('reference').onchange = () => { reference = Number(el('reference').value); draw(); };
        el('cold').onchange = () => { cold = el('cold').checked; draw(); };
        el('open').onclick = () => el('file').click();
        el('file').onchange = importReport;
        draw();
    }

    // The bundled reports have durations, not start offsets. Append the unallocated
    // wall-clock time only once instead of distributing it among the five requests.
    function intervals(report) {
        const list = [];
        let t = 0;
        function add(kind, name, ms, key) {
            if (ms <= 0) return;
            list.push({kind, key, start:t, end:t+ms, title:(key ? names[key] + ' · ' : '') + name + ' ' + duration(ms)});
            t += ms;
        }
        if (cold && !zoom) add('start', '启动', startup(report));
        for (const key of zoom ? [step] : keys) {
            const r = report.requests[key];
            if (r.first_ms === null) add('gap', '探针总耗时', r.total_ms, key);
            else {
                add('first', '首响应', r.first_ms, key);
                add('after', '后续执行', after(r), key);
            }
        }
        if (!zoom) add('gap', '计时差额', remainder(report));
        return list;
    }

    function plot(rows, titles) {
        const span = r => zoom ? r.requests[step].total_ms : cost(r);
        const maximum = Math.max(1, ...rows.map(span)), millis = maximum < 1000;
        el('rp-start').hidden = !cold || zoom;
        const probe = rows.some(r => (zoom ? [step] : keys).some(k => r.requests[k].first_ms === null));
        el('rp-gap').hidden = names === session ? zoom : !probe;
        put('rp-gap', probe ? '探针未拆分' : '计时差额');
        put('rp-chart-title', zoom ? names[step] : '会话分解');
        put('rp-zoom', zoom ? '− 返回全程' : '+ 放大 ' + names[step]);
        put('rp-caption', zoom ? '单步独立计时' : names === session ? '按请求顺序累加，斜纹为会话与五步计时之差。' :
            names === prefillTasks ? '七项任务独立计时，按执行顺序累加。' : '三轮请求耗时之和，不含轮间间隔。');
        write('rp-options', rows.map((r,i) => html`<button id="plan-${i}" data-plan="${i}" aria-pressed="${i === active}">
            <span>${titles[i]}</span><b>${millis ? decimal(span(r),1) : seconds(span(r))} <small>${millis ? 'ms' : 's'}</small></b>
        </button>`));
        const scale = 10**Math.floor(Math.log10(maximum / 5));
        const tick = Math.ceil(maximum / (5 * scale)) * scale;
        const times = Array.from({length:6}, (_,i) => i * tick);
        const x = ms => +decimal(200 * ms / tick);
        const tracks = rows.map(intervals), height = rows.length * 84;
        const facets = tracks.map((parts, i) => {
            const y = 46 + i*84;
            const start = x(parts.find(p => p.key === step)?.start);
            const end = x(parts.findLast(p => p.key === step)?.end);
            return html`<g transform="translate(0 ${y})" class="rp-tape ${i === active ? 'rp-on' : ''}" data-plan="${i}">
                <path d="M0 13H1000l20 -20" stroke="#768387" stroke-dasharray="2 4" fill="none"/>
                ${parts.map(({kind,key,start:a,end:b,title}) => {
                    const l = x(a), r = x(b), w = r-l;
                    const face = `M${l} 0H${r}l20 -19H${l+20}Z`;
                    return html`<g data-step="${key || ''}" class="rp-${kind}" data-readout="${titles[i]} · ${title}">
                        <path d="M${l} 0H${r}V13H${l}Z" opacity=".46"/>
                        <path d="${face}"/>
                        <path d="${face}" fill="url(#rp-ticks)"/>
                        <path d="M${l} 0H${r}" stroke="#fff" stroke-opacity=".75"/>
                        ${w > 2 ? html`<path d="M${l} 13V0l20 -19" stroke="#080d0e" stroke-width="1.5" fill="none"/>` : ''}
                    </g>`;
                })}
                <path d="M${x(span(rows[i]))} 0l20 -19v13l-20 19Z" fill="#86959a"/>
                ${hasNumber(start) && hasNumber(end) ? html`<g class="rp-pin" fill="none" stroke="currentColor" stroke-width="1.5">
                    <path d="M${start} 18v5H${end}v-5M${start+20} -22v-5H${end+20}v5"/>
                    <path d="M${end} 23v-10M${end+20} -27v8"/>
                    <circle cx="${end}" cy="23" r="3" fill="currentColor"/>
                </g>` : ''}
            </g>`;
        });
        write('rp-plot', html`<div class="rp-axis">${times.map(ms => html`<span>${millis ? Number(decimal(ms))+'ms' : Number(decimal(ms/1000,3))+'s'}</span>`)}</div>
            <svg aria-hidden="true" viewBox="0 0 1020 ${height}" preserveAspectRatio="none">
                <defs>
                    <pattern id="rp-ticks" patternUnits="userSpaceOnUse" width="9" height="40" patternTransform="skewX(-46)">
                        <path d="M0 0V40" stroke="#091716" stroke-width="2" opacity=".55"/>
                        <path d="M2 0V40" stroke="#fff" opacity=".36"/>
                    </pattern>
                    <pattern id="rp-hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(35)">
                        <path d="M0 0V7" stroke="white" stroke-width="4"/>
                    </pattern>
                </defs>
                ${times.map((ms, i) => html`<path d="M${x(ms)} 0V${height}" stroke="${i === 0 ? '#738183' : '#354044'}" stroke-dasharray="3 3"/>`)}
                ${tracks.slice(1).map((parts, i) => {
                    const previous = tracks[i];
                    const lines = parts.filter(p => p.key && (p.kind === 'after' || p.key === step)).map(part => {
                        const match = previous.find(p => p.kind === part.kind && p.key === part.key);
                        if (!match) return '';
                        const a = x(match.end);
                        const b = x(part.end) + 20;
                        return `M${a} 0c0 29 ${b-a} 23 ${b-a} 52`;
                    });
                    return html`<path transform="translate(0 ${59+i*84})" d="${lines.join('')}" fill="none" stroke="#a7cbc9" opacity=".43"/>`;
                })}
                ${facets}
            </svg><span id="rp-tip" hidden></span>`);
    }

    function differences(r, base) {
        if (!base || names === session) return;
        let inputs = 0, outputs = 0, grades = 0, verification = false;
        const labels = {};
        for (const k of keys) {
            const a = r.requests[k], b = base.requests[k];
            const input = a.inputClass !== b.inputClass, output = a.outputClass !== b.outputClass;
            const grade = a.gradeClass !== b.gradeClass;
            if (input) inputs++;
            if (output) outputs++;
            if (grade) grades++;
            const content = input ? (output ? '输入输出变' : '输入变') : output ? '输出变' : '同输出';
            labels[k] = grade ? '判定变' : !a.ok ? '未通过' : content;
            if (['verified_batches','verified_rows','proposed','accepted'].some(f => a.engine[f] !== b.engine[f])) verification = true;
        }
        const changes = [];
        if (inputs) changes.push(inputs + ' 项输入变化');
        if (outputs) changes.push(outputs + ' 项输出变化');
        if (grades) changes.push(grades + ' 项判定变化');
        if (r.profile !== base.profile) changes.push('运行配置变化');
        if (r.metrics.passed !== keys.length || base.metrics.passed !== keys.length) changes.push('含未通过项');
        return {labels, comparable:!changes.length, text:changes.join(' · ') || (verification ? '同输入同输出 · 验证计数变化' : '同输入同输出')};
    }

    function headline(r, base, title, comparison) {
        const {matmul, metrics:m} = r;
        const diff = base && cost(r) - cost(base);
        let note = group.rows.length > 1 ? '当前为对照方案。切换方案查看差值。' :
            names === session ? '单独查看导入的五步会话。' : '选择下方任务，查看预填和生成耗时。';
        const descriptive = comparison && !comparison.comparable;
        if (descriptive) note = comparison.text;
        else if (base) {
            const changes = keys.flatMap(k => r.requests[k].first_ms === null || base.requests[k].first_ms === null ?
                [[names[k] + '总耗时',r.requests[k].total_ms - base.requests[k].total_ms]] : [
                [names[k] + '首响应', r.requests[k].first_ms - base.requests[k].first_ms],
                [names[k] + '后续执行', after(r.requests[k]) - after(base.requests[k])]
            ]);
            if (cold) changes.push(['服务启动', startup(r) - startup(base)]);
            changes.push(['计时差额', remainder(r) - remainder(base)]);
            const [name, ms] = changes.sort((a,b) => Math.abs(b[1]) - Math.abs(a[1]))[0];
            note = html`<span>最大变化 · ${name} ${delta(ms)}</span>`;
        }
        write('rp-summary', html`<div class="rp-kicker">${cold ? 'COLD START' : 'SESSION'} / ${title}</div>
            <div class="rp-total">${seconds(cost(r))}<small>s</small></div>
            <div class="rp-grade">${m.passed < keys.length ? icon('alert') : icon('check')} ${m.passed} / ${keys.length} 通过
                <span>${cold ? '含启动 ' + seconds(startup(r)) + ' s' : el('cold').disabled ? '缺启动计时' : '模型就绪后计时'}</span></div>
            <div class="rp-find">${descriptive ? html`<strong>时长差 ${delta(diff)}</strong>` : base ? html`<strong class="${diff > 0 ? 'rp-more' : ''}">
                ${diff > 0 ? '多用' : '节省'} ${duration(Math.abs(diff))} <small>${decimal(100*Math.abs(diff)/cost(base),1)}%</small>
            </strong>` : ''}${note}</div>
            <div class="rp-version">${names === session && group !== local ? 'Qwen4 35B A3B · UD-Q6_K_XL · ' : ''}
                ${matmul === 'strict' ? '严格档' : matmul}${names === session ? '' : ' · 窗口 ' + number(r.plan.prefill_window) + ' 行'}</div>`);
        write('rp-rates', [
            ['首次响应', seconds(m.ttft_ms), 's'], ['初次预填', number(m.fresh_prefill_tps), 'tok/s'],
            [names === prefillTasks ? '热态预填' : '增量预填', number(m.prefill_tps), 'tok/s'],
            [names === prefillTasks ? '热态生成' : '持续生成', decimal(m.decode_tps,1), 'tok/s'],
            names === session ? ['计时差额', decimal(remainder(r),1), 'ms'] : ['累计输出',number(m.sampled_tokens),'token']
        ].map(([label,value,unit]) => html`<div><span>${label}</span><b>${value}</b> <small>${unit}</small></div>`));
    }

    function trace(report, base, titles, comparison) {
        el('steps').dataset.count = keys.length;
        put('rp-hint', base ? '差值为所选方案减去' + titles[reference] + ' · 方向键切换步骤' : '选择步骤查看首响应与后续计时');
        write('steps', keys.map((key,i) => {
            const r = report.requests[key];
            return html`<button id="step-${key.replace('/','-')}" data-step="${key}" aria-pressed="${step === key}">
                <span><i>0${i+1}</i>${names[key]}${r.ok ? '' : icon('alert')}
                    ${comparison ? html`<small class="rp-change">${comparison.labels[key]}</small>` : ''}</span>
                <b>${duration(r.total_ms)}</b>
                ${base ? delta(r.total_ms - base.requests[key].total_ms) : ''}
            </button>`;
        }));
        const r = report.requests[step], b = base?.requests[step], e = r.engine;
        if (group === local || names !== session) {
            const details = [
                ['请求起点',r.start_ms], ['排队',e.queue_ms], ['预填',e.prompt_ms], ['生成',e.decode_ms],
                ['跨卡交接',e.handoff_ms], ['最大输出间隔',r.max_gap_ms]
            ].filter(([,ms]) => hasNumber(ms));
            write('rp-engine', details.length ? html`<h3>${names[step]} · 报告计时</h3>
                ${details.map(([name,ms]) => html`<span>${name}<b>${duration(ms)}</b></span>`)}
                ${packaged.includes(group) && e.prefill_expert_rows ?
                    html`<button id="rp-inspect" aria-haspopup="dialog">执行剖面 <b>X-RAY ↗</b></button>` : ''}` : '');
        } else write('rp-engine', '');
        const longest = Math.max(r.total_ms,b?.total_ms || 0);
        function breakdown(req, name) {
            return html`<div class="rp-split">
                <span>${name}</span><b>${number(req.total_ms)} ms</b>
                <div><i style="width:${pct(req.first_ms,longest)}%"></i><i style="width:${pct(after(req),longest)}%"></i></div>
            </div>`;
        }
        const facts = [
            ['等待首响应',r.first_ms,b?.first_ms],['后续执行',after(r),b && after(b)],
            ['输入',e.input_tokens,b?.engine.input_tokens],['缓存命中',e.cached_tokens,b?.engine.cached_tokens],
            ['新增输入',e.input_tokens-e.cached_tokens,b && b.engine.input_tokens-b.engine.cached_tokens],
            ['输出',e.output_tokens,b?.engine.output_tokens]
        ];
        for (const [field,label,unit] of [['proposed','提议','token'],['accepted','接受','token'],
            ['verified_batches','验证批次','批'],['verified_rows','验证行数','行'],['flash_iq_rows','IQ 门控与上投影','行'],
            ['flash_iq_down_rows','IQ 下投影','行'],['qsa_interval_rows','QSA 筛选','行'],['screened_rows','词表预筛','行']]) {
            const recordedIQ = field.startsWith('flash_iq') && (report.matmul === 'flash-iq' || base?.matmul === 'flash-iq');
            if (e[field] > 0 || b?.engine[field] > 0 || (recordedIQ && (valid(e[field]) || valid(b?.engine[field]))))
                facts.push([label,e[field],b?.engine[field],unit]);
        }
        write('rp-detail', html`<div class="row"><h3><span>0${keys.indexOf(step)+1} /</span> ${names[step]}</h3>
            <span class="${r.ok ? 'cyan' : 'error'}">${r.ok ? '通过' : '未通过'} ${icon(r.ok ? 'check' : 'alert')}</span></div>
            ${breakdown(r,titles[active])}${b ? breakdown(b,titles[reference]) : ''}
            <div class="rp-context">${r.first_ms === null ? '探针未记录首响应' : '首响应占用 ' + decimal(pct(r.first_ms,r.total_ms),1) + '%'} · 输入缓存命中 ${decimal(pct(e.cached_tokens,e.input_tokens),1)}%</div>
            <table><thead><tr><th>请求明细</th><th>${titles[active]}</th>${b ? html`<th>${titles[reference]}</th><th>差值</th>` : ''}</tr></thead>
            <tbody>${facts.map(([label,a,c,unit],i) => html`<tr>
                <th>${label}<small> ${unit || (i < 2 ? 'ms' : 'token')}</small></th>
                <td>${i < 2 ? decimal(a) : number(a)}</td>
                ${b ? html`<td>${i < 2 ? decimal(c) : number(c)}</td>
                    <td>${a == null || c == null ? '—' : i < 2 ? delta(a-c) : (a > c ? '+' : '') + number(a-c)}</td>` : ''}
            </tr>`)}</tbody></table>`);
    }

    function placement(plan, base) {
        const devices = group.devices ? group.devices[active].map((name,gpu) => ({gpu,name})) : group.rows[active].devices;
        const extra = plan.vram_bytes - (base?.vram_bytes || 0);
        write('rp-config', html`<div class="rp-allocation">
            <h3>设备分工</h3>
            <div>${hardware.replay(plan)}</div>
            <span>计划显存</span>
            <strong>${gib(plan.vram_bytes)} <small>GiB</small></strong>
            ${base ? html`<span>较对照 ${extra > 0 ? '+' : ''}${gib(extra)} GiB</span>` : ''}
        </div>
        <div>${describePlan(plan, null, devices)}
            <div class="rp-placement">
                <span>预填窗口 <b>${number(plan.prefill_window)} 行</b></span>
                <span>投影缓存 <b>${gib(plan.projection_cache_bytes)} GiB</b></span>
                <span>${plan.kv_pool_tokens > 0 ? '共享 KV 池 ' + compactTokens(plan.kv_pool_tokens) + ' · ' : ''}${number(plan.parallel)} 路容量</span>
            </div>
        </div>`);
    }

    function draw() {
        const empty = !group;
        el('rp-empty').hidden = !empty;
        el('rp-session').hidden = empty;
        el('scenario').parentElement.hidden = empty;
        el('cold').parentElement.hidden = empty;
        el('reference').parentElement.hidden = empty || group.rows.length < 2;
        if (empty) return;
        const sets = local ? [...examples, local] : examples;
        const missing = group.rows.some(r => !hasNumber(r.metrics.startup_and_task_ms));
        el('cold').disabled = missing;
        el('cold').parentElement.title = missing ? '有报告未记录启动耗时，只比较请求总计。' : '';
        if (missing) cold = el('cold').checked = false;
        write('scenario', sets.map((set,i) =>
            html`<option value="${i}">${set.title}</option>`));
        el('scenario').value = sets.indexOf(group);
        const {rows, labels:titles} = group;
        const report = rows[active], base = active !== reference ? rows[reference] : null;
        write('reference', titles.map((label,i) =>
            html`<option value="${i}" ${selected(i === reference)}>${label}</option>`));
        const comparison = differences(report, base);
        const mode = row => row.matmul === 'strict' ? '严格' : row.matmul;
        const origin = group === local ? '本地导入' : names === history ? 'Qwen3.8 Flash Next Q8G · 实验性' : 'Qwen4 35B A3B';
        const context = base && names !== session ? titles[reference] + ' → ' + titles[active] : titles[active];
        put('source', names !== session ?
            [origin,context,group === local && (base && mode(base) !== mode(report) ? mode(base) + ' → ' + mode(report) : mode(report)),
                comparison?.comparable ? comparison.text : ''].filter(Boolean).join(' · ') :
            group === local ? '本地导入 · 来源未经验证 · 工单 ' + report.case :
            `历史工单 ${report.case} · 首次输入 ${number(report.requests.inspect.engine.input_tokens)}，累计输出 ${number(report.metrics.sampled_tokens)} token`);
        headline(report, base, titles[active], comparison);
        plot(rows, titles);
        trace(report, base, titles, comparison);
        placement(report.plan, base?.plan);
    }

    const valid = (...items) => items.every(n => hasNumber(n) && n >= 0);
    const numeric = (src, keys) => Object.fromEntries(keys.filter(k => valid(src[k])).map(k => [k, src[k]]));
    const engineFields = ['input_tokens','cached_tokens','output_tokens','prompt_ms','decode_ms','queue_ms','handoff_ms',
        'verified_rows','verified_batches','proposed','accepted','flash_iq_down_rows','qsa_interval_rows'];
    function planFields(p) {
        if (!Number.isInteger(p.parallel) || !valid(p.vram_bytes,p.prefill_window,p.projection_cache_bytes) ||
            !p.vram_bytes || !Array.isArray(p.stages) || !p.stages.length) throw Error();
        const stage = s => {
            if (!valid(s.gpu,s.bytes)) throw Error();
            return numeric(s, ['gpu','bytes','begin','end']);
        };
        const plan = numeric(p, ['vram_bytes','parallel','prefill_window','projection_cache_bytes','kv_pool_tokens','context_per_lane']);
        plan.stages = p.stages.map(stage);
        const h = p.prefill_helper;
        if (h) {
            if (!valid(h.minimum_tokens,h.layers) || h.following?.length > 2) throw Error();
            const following = (h.following || []).map(stage);
            if (following.some(s => !(s.begin < s.end))) throw Error();
            plan.prefill_helper = {...stage(h), ...numeric(h,['minimum_tokens','layers','while_decoding_minimum']), following};
        }
        return plan;
    }
    function equipment(raw) {
        const plan = planFields(raw.plan);
        const mode = raw.format ? raw.matmul : raw.plan.matmul;
        const matmul = ['strict','guarded','progressive','staged','flash-iq'].includes(mode) ? mode : '';
        const devices = [];
        const model = /^(?:NVIDIA (?:GeForce )?)?(?:RTX \d{4}(?: Ti)?(?: SUPER)?|(?:Tesla )?V100S?(?:-(?:PCIE|PCIe|SXM[23]|DGXS))?-(?:16|32)GB)$/;
        for (const d of Array.isArray(raw.devices) ? raw.devices : []) {
            if (valid(d?.gpu) && typeof d.name === 'string' && model.test(d.name)) devices.push({gpu:d.gpu, name:d.name});
        }
        return {plan, matmul, devices};
    }

    function requestFields(r, independent = false, probe = false) {
        const e = r.engine, missing = probe && r.first_ms === null;
        if (typeof r.ok !== 'boolean' || !valid(r.total_ms,e.input_tokens,e.cached_tokens,e.output_tokens) ||
            e.cached_tokens > e.input_tokens || (!missing && (!valid(r.first_ms) || r.first_ms > r.total_ms))) throw Error();
        const engine = numeric(e,engineFields);
        if (valid(e.prefill_expert_rows?.flash_iq)) engine.flash_iq_rows = e.prefill_expert_rows.flash_iq;
        return {ok:r.ok, total_ms:r.total_ms, first_ms:r.first_ms, engine,
            ...numeric(r, independent ? ['max_gap_ms'] : ['start_ms','max_gap_ms'])};
    }

    // Keep only the timing, token and allocation columns used by this view.
    // In prefill_workloads every start_ms has its own origin.
    function experiment(raw, tasks) {
        const independent = tasks === prefillTasks, records = independent ? raw.requests : raw.records;
        const fields = Object.keys(tasks), requests = {};
        if (raw.format || (raw.startup_s != null && !valid(raw.startup_s)) || !raw.summary || raw.ledger === false || raw.drained === false ||
            Object.keys(records).join('|') !== fields.join('|')) throw Error();
        for (const key of fields) {
            const r = records[key], e = r.engine, probe = !independent && !!raw.fixed_history && key !== 'fill';
            if (r.name !== key || r.error || !r.id || r.id !== e.id || r.finish !== e.reason ||
                !r.total_ms || !valid(e.prompt_ms) || !e.prompt_ms || !e.output_tokens ||
                (e.output_tokens > 1 && (!valid(e.decode_ms) || !e.decode_ms)) ||
                !(r.new_tokens > 0 && r.new_tokens + e.cached_tokens === e.input_tokens) ||
                (probe && (!r.cache_probe || e.output_tokens !== 1))) throw Error();
            requests[key] = requestFields(r, independent, probe);
        }
        if (new Set(Object.values(records).map(r => r.id)).size !== fields.length) throw Error();
        const metrics = measure(requests, tasks, raw.startup_s);
        const reported = raw.summary[independent ? 'wall_ms' : 'total_ms'];
        if (!valid(reported) || Math.abs(metrics.total_ms - reported) > .03) throw Error();
        return {requests, metrics, ...equipment(raw)};
    }

    function measure(requests, tasks, startupSeconds) {
        const independent = tasks === prefillTasks;
        const rows = Object.values(requests), follow = rows.slice(1), first = rows[0];
        const sum = (list, f) => list.reduce((n,r) => n + f(r.engine), 0);
        const speed = list => 1000 * sum(list, e => e.input_tokens - e.cached_tokens) / sum(list, e => e.prompt_ms);
        // prefill_workloads excludes the cold request from both warm rates.
        const decoding = independent ? follow.filter(r => r.engine.output_tokens > 1) : rows;
        const decode = sum(decoding, e => e.decode_ms || 0);
        const total = rows.reduce((n,r) => n + r.total_ms, 0);
        return {total_ms:total, startup_and_task_ms:hasNumber(startupSeconds) ? total + startupSeconds*1000 : null,
            passed:rows.filter(r => r.ok).length,
            sampled_tokens:sum(rows, e => e.output_tokens), ttft_ms:first.first_ms, fresh_prefill_tps:speed([first]),
            prefill_tps:speed(follow), decode_tps:decode ? 1000 * sum(decoding, e => e.output_tokens - 1) / decode : null};
    }

    // Match the task first. Timing remains descriptive when a free conversation
    // diverges after its first answer, or an optimization changes the output.
    function pairExperiments(a, b, tasks, rows) {
        const same = (u,v,fields) => fields.every(k => JSON.stringify(u[k]) === JSON.stringify(v[k]));
        const source = tasks === prefillTasks ? 'requests' : 'records';
        const config = tasks === prefillTasks ? 'options' : 'config';
        if (![a,b].every(r => r.exe?.sha256 && r.weights?.length && r.devices?.length && r[config]) ||
            !same(a,b,['weights','devices']) || a.plan.model_id !== b.plan.model_id ||
            (tasks === history && (!a.material || !same(a,b,['material','fixed_history'])))) return false;
        const samePlan = same(a.plan,b.plan,['matmul','parallel','prefill_window','context_per_lane','mtp_max',
            'adaptive_mtp','lookup_max','prefix_cache','codec_policy']);
        const stages = raw => raw.plan.stages.map(s => s.gpu).join();
        rows[0].profile = 0;
        rows[1].profile = samePlan && same(a,b,[config]) && stages(a) === stages(b) ? 0 : 1;
        for (const k of Object.keys(tasks)) {
            const r = a[source][k], s = b[source][k];
            const digests = [r.input_sha256,r.output_sha256,s.input_sha256,s.output_sha256];
            if (!digests.every(d => /^[a-f0-9]{64}$/i.test(d)) || !same(r,s,['sampling'])) return false;
            const input = r.input_sha256 === s.input_sha256;
            if (!input && (tasks === prefillTasks || k === 'review')) return false;
            const output = same(r,s,['output_sha256','finish']) && r.engine.output_tokens === s.engine.output_tokens;
            Object.assign(rows[0].requests[k], {inputClass:0, outputClass:0, gradeClass:0});
            Object.assign(rows[1].requests[k], {inputClass:input ? 0 : 1, outputClass:output ? 0 : 1,
                gradeClass:same(r,s,['ok','grade']) ? 0 : 1});
        }
        return true;
    }

    function sessionReport(r) {
        const {metrics:m, case:id, matmul} = r;
        if (!Number.isInteger(id) || typeof matmul !== 'string' || Object.keys(r.requests).length !== 5 ||
            !valid(m.total_ms,m.startup_and_task_ms,m.fresh_prefill_tps,m.prefill_tps,m.decode_tps,m.ttft_ms) ||
            !Number.isInteger(m.passed) || m.passed < 0 || m.passed > 5 || m.startup_and_task_ms < m.total_ms) throw Error();
        const requests = {};
        let total = 0;
        for (const k of Object.keys(session)) {
            requests[k] = requestFields(r.requests[k]);
            total += requests[k].total_ms;
        }
        if (m.total_ms + .03 < total) throw Error();
        const metrics = numeric(m,['total_ms','startup_and_task_ms','fresh_prefill_tps','prefill_tps','decode_tps','ttft_ms','passed']);
        return {case:id, ...equipment(r), metrics, requests};
    }

    async function importReport() {
        const files = Array.from(el('file').files);
        if (!files.length) return;
        el('file').value = '';
        if (files.length > 2) return notice('一次可导入一份报告，或两份同题预填或历史报告。');
        try {
            const reports = await Promise.all(files.map(async file => JSON.parse(await file.text())));
            const [a,b] = reports;
            if (a.format===flowTrace.format) {
                if (b) return notice('请单独导入一份吞吐曲线。');
                notice('');
                return flowMonitor.review(a);
            }
            const tasks = a.format === 'ae.session.v1' ? session : a.records ? history : prefillTasks;
            if (tasks === session) {
                if (reports.length > 1) return notice('五步会话请单独导入。双份对照支持预填或历史报告。');
                local = {title:'本地会话', names:session, rows:[sessionReport(a)], labels:['本地会话']};
            } else {
                const rows = reports.map(r => experiment(r, tasks));
                if (b && !pairExperiments(a,b,tasks,rows)) return notice('两份报告的任务、设备或权重不同，或缺少配对信息。请分别导入。');
                const title = tasks === prefillTasks ? '七项预填' : a.fixed_history ? '固定历史' : '三轮历史';
                local = {title, names:tasks, rows, labels:b ? ['报告 A','报告 B'] : [title]};
            }
            notice('');
            selectReports(local);
        } catch {
            notice('请选择完整的吞吐曲线、session_bench、prefill_workloads 或 flash_history 报告。');
        }
    }
    // Playback only changes on a local action, independent of service polling.
    return {synchronize, render() { if (!el('rp-session')) init(); }};
})();
