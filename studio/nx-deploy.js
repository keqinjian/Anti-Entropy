'use strict';

const nxDeploy = (() => {
    const FIELDS = ['cores','ram_mib','context','parallel','max_tokens','kv_pool_tokens','pinned_mib','reserve_mib','port'];
    const LABELS = {cores:'CPU 物理核', ram_mib:'内存上限 · MiB', context:'单路上下文 · token', parallel:'并发路数',
        max_tokens:'输出上限 · token', kv_pool_tokens:'共享 KV 池 · token', pinned_mib:'锁页内存 · MiB', reserve_mib:'每卡预留 · MiB', port:'端口 · 0 自动'};
    const PRESETS = [['日常 8K','balanced',8192,1], ['长文 32K','prefill',32768,1], ['并发四路','throughput',8192,4]];
    let root, draft = null, planning = null, lastError = '', review = '';

    const key = c => c && JSON.stringify([c.weights, c.goal, c.kv_format ?? 'f32', c.codec_policy || 'baseline',
        JSON.stringify(c.inference || {}), ...FIELDS.map(k => c[k] ?? 0), c.gpus.map(g => [g.gpu, g.vram_mib])]);
    const base = s => draft || s.config;
    const clean = s => !review && key(base(s)) === key(s.config);
    const current = s => Boolean(s.plan && !planning && clean(s));
    const ceiling = (d, reserve) => Math.max(1, Math.floor((d.free_bytes ?? d.vram_bytes) / 2**20) - (reserve || 0));
    const maxMib = d => Math.floor(d.vram_bytes / 2**20);

    function edit(change) {
        if (!draft) draft = structuredClone(nx.state.config);
        change(draft);
        lastError = '';
        render(nx.state);
    }
    function reset() {
        draft = null;
        lastError = review = '';
        render(nx.state);
    }
    function picked(weights) {
        if (weights == null || weights === base(nx.state).weights) return;
        review = '权重已更换，请重新预览。';
        edit(c => {
            if (Object.keys(c.inference || {}).length || c.codec_policy !== 'baseline' || c.kv_format !== 'f32')
                review = '权重已更换，推理与驻留设置已恢复默认，历史精度已恢复 FP32。请重新预览。';
            Object.assign(c, {weights, inference:{}, codec_policy:'baseline', kv_format:'f32'});
        });
    }

    function mount(node) {
        root = node;
        const field = name => html`<label class="f"><span>${LABELS[name]}</span>
            <input type="number" id="dp-${name}" data-field="${name}" inputmode="numeric" required
                min="${['pinned_mib','reserve_mib','port','kv_pool_tokens'].includes(name) ? 0 : 1}" max="${name === 'parallel' ? 8 : name === 'port' ? 65535 : 2147483647}"></label>`;
        root.innerHTML = esc(html`<div id="dp-diag"></div><form class="g" id="dp-form" autocomplete="off" novalidate>
            <div class="c7 stack">
                <section class="p">
                    <div class="ph"><span class="pi">01</span><h2>权重与目标</h2><span class="en">MODEL / OBJECTIVE</span>
                        <div class="tools"><button type="button" class="b sm ghost" id="dp-library">${ic('library')} 配置库</button></div></div>
                    <label class="f"><span>本机 GGUF 文件或分片目录</span>
                        <input id="dp-weights" class="mono" required spellcheck="false" placeholder="粘贴路径，或从下方选择 / 从配置库载入" dir="auto"></label>
                    <div class="row" style="margin-top:10px" id="dp-pick"></div>
                    <div class="divider"></div>
                    <div class="row between" style="margin-bottom:8px"><span class="lab">优化目标</span><span class="small muted" id="dp-goal-help"></span></div>
                    <div class="seg" id="dp-goal" role="group" aria-label="优化目标"></div>
                    <div id="dp-offers"></div>
                </section>
                <section class="p">
                    <div class="ph"><span class="pi">02</span><h2>显卡与显存上限</h2><span class="en">DEVICE GRANTS</span>
                        <div class="tools"><button type="button" class="b sm ghost" id="dp-probe">${ic('refresh')} 重新探测</button></div></div>
                    <p class="note" style="margin:-6px 0 4px">勾选参与的显卡，第一张为主卡。上限按 MiB 计，竖线为探测时扣除预留后的可用量。</p>
                    <div id="dp-devices"></div>
                </section>
                <section class="p">
                    <div class="ph"><span class="pi">03</span><h2>容量上限</h2><span class="en">CAPACITY</span>
                        <div class="tools"><span class="lab" id="dp-host"></span></div></div>
                    <div class="chips" id="dp-presets" style="margin-bottom:14px">
                        ${PRESETS.map(([name], i) => html`<button type="button" data-preset="${i}">${name}</button>`)}
                        <button type="button" data-cap="8192" title="将已选显卡的上限各自收紧到 8 GiB 以内">每卡 ≤ 8 GiB</button>
                    </div>
                    <div class="fields">${['cores','ram_mib','context','parallel'].map(field)}</div>
                    <details class="fold" id="dp-adv" style="margin-top:8px"><summary>输出、共享 KV 池、内存预留、历史精度与端口</summary>
                        <div class="fields">${['max_tokens','kv_pool_tokens','pinned_mib','reserve_mib','port'].map(field)}
                            <label class="f" id="dp-kv-wrap"><span>历史精度</span><select id="dp-kv"></select></label></div>
                        <p class="note">上下文包含输入和输出。共享 KV 池填 0 关闭，多路时可填写总额度。锁页内存计入内存上限。</p>
                    </details>
                    <div id="dp-keep"></div>
                </section>
            </div>
            <div class="c5 sticky"><section class="p dark" id="dp-plan"></section></div>
        </form>`);

        const form = root.querySelector('#dp-form');
        form.addEventListener('input', event => {
            const t = event.target;
            if (t.id === 'dp-weights') return picked(t.value.trim().replace(/^"(.+)"$/, '$1'));
            if (t.dataset.field) edit(c => { c[t.dataset.field] = t.valueAsNumber; });
            if (t.dataset.vram) {
                const gpu = Number(t.dataset.vram), value = t.valueAsNumber;
                if (!Number.isFinite(value)) return;
                edit(c => { c.gpus.find(g => g.gpu === gpu).vram_mib = value; });
                const twin = root.querySelector(`[data-vram="${gpu}"]:not(#${t.id})`);
                if (twin) twin.value = value;
            }
            if (t.id === 'dp-kv') edit(c => { c.kv_format = t.value; });
        });
        form.addEventListener('change', event => {
            const t = event.target;
            if (!t.dataset.grant) return;
            const gpu = Number(t.dataset.grant), d = nx.state.devices.find(x => x.gpu === gpu);
            edit(c => {
                if (t.checked) c.gpus.push({gpu, vram_mib:ceiling(d, c.reserve_mib)});
                else c.gpus = c.gpus.filter(g => g.gpu !== gpu);
            });
        });
        form.addEventListener('click', event => {
            const b = event.target.closest('button');
            if (!b) return;
            if (b.dataset.goal) edit(c => { c.goal = b.dataset.goal; });
            if (b.dataset.preset) {
                const [, goal, context, parallel] = PRESETS[b.dataset.preset];
                edit(c => Object.assign(c, {goal, context, parallel, kv_pool_tokens:0}));
            }
            if (b.dataset.cap) edit(c => c.gpus.forEach(g => { g.vram_mib = Math.min(g.vram_mib, Number(b.dataset.cap)); }));
            if (b.dataset.move) {
                const [gpu, step] = b.dataset.move.split(':').map(Number);
                edit(c => {
                    const i = c.gpus.findIndex(g => g.gpu === gpu), j = i + step;
                    if (i < 0 || j < 0 || j >= c.gpus.length) return;
                    [c.gpus[i], c.gpus[j]] = [c.gpus[j], c.gpus[i]];
                });
            }
            if (b.dataset.pick) nx.act('pick_weights', {kind:b.dataset.pick}, task => {
                if (task.status === 'done') picked(task.result?.weights);
            });
            if (b.id === 'dp-download') nxDownload.open();
            if (b.id === 'dp-recommend') recommend();
            if (b.id === 'dp-probe') nx.act('refresh');
            if (b.id === 'dp-library') library();
            if (b.id === 'dp-quote') quote();
            if (b.id === 'dp-start') start();
            if (b.id === 'dp-undo') reset();
            if (b.id === 'dp-fit') edit(c => c.gpus.forEach(g => {
                const d = nx.state.devices.find(x => x.gpu === g.gpu);
                if (Number.isFinite(d?.free_bytes)) g.vram_mib = Math.min(g.vram_mib, ceiling(d, c.reserve_mib));
            }));
            if (b.id === 'dp-reduce') edit(c => { c.parallel = 1; c.kv_pool_tokens = 0; c.context = Math.max(2048, Math.floor(c.context / 2)); });
            if (b.id === 'dp-save') save();
        });
        form.addEventListener('submit', event => { event.preventDefault(); quote(); });
        form.addEventListener('keydown', event => {
            if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) { event.preventDefault(); current(nx.state) ? start() : quote(); }
        });
    }

    function validForm() {
        const form = root.querySelector('#dp-form');
        if (!form.checkValidity()) {
            const bad = form.querySelector(':invalid');
            if (bad?.closest('details')) bad.closest('details').open = true;
            form.reportValidity();
            return false;
        }
        return true;
    }
    function offerCard({kind,title,reason,ok,config:c,plan,error}) {
        const heading = html`<div class="ph"><span class="pi">${kind.toUpperCase()}</span><h2>${title}</h2></div>`;
        if (!ok) return html`<section class="p">${heading}<span class="tag" data-tone="warn">未通过</span>
            <p class="note">${error?.message || reason}</p></section>`;
        const grants = c.gpus.map(g => fmt.mibGiB(g.vram_mib)).join(' + ');
        return html`<section class="p" style="display:flex;flex-direction:column">${heading}
            <dl class="kv">
                <dt>显存上限</dt><dd>${grants} GiB</dd>
                <dt>计划显存</dt><dd>${fmt.mem(plan.vram_bytes)}</dd>
                <dt>CPU</dt><dd>${c.cores} 核</dd>
                <dt>内存上限</dt><dd>${fmt.mibGiB(c.ram_mib)} GiB</dd>
                <dt>其中锁页</dt><dd>${fmt.mem(c.pinned_mib * 2**20)}</dd>
                <dt>上下文</dt><dd>${fmt.tokens(c.context)}</dd>
            </dl>
            <p class="note" style="flex:1;margin-bottom:14px">${reason}</p>
            <button type="button" class="b ${kind === 'balanced' ? 'pri' : ''}" data-offer="${kind}">填入${title} ${ic('arrow')}</button>
        </section>`;
    }
    function recommend() {
        if (nx.busy() || !validForm()) return;
        const config = structuredClone(base(nx.state));
        const unchanged = () => nx.state && key(base(nx.state)) === key(config);
        const retry = () => nx.notice('部署设置已变化，请按新设置重新比较。');
        nx.act('recommend', {config}, task => {
            if (task.status !== 'done' || nx.view !== 'deploy') return;
            if (!unchanged()) return retry();
            const rows = task.result.recommendations;
            const dialog = nx.modal({title:'Qwen4 · 三档推荐', sec:'PRTS', wide:true, body:html`
                <div class="fields" style="grid-template-columns:repeat(auto-fit,minmax(min(100%,218px),1fr))">${rows.map(offerCard)}</div>
                <p class="note">三档均按单路、严格计算和 FP32 历史核算。填入会替换表单里的高级设置，重新预览后才能启动。</p>`,
                actions:[{label:'保留原设置'}]});
            $('nx-modal-body').onclick = event => {
                const kind = event.target.closest('[data-offer]')?.dataset.offer;
                const row = rows.find(o => o.kind === kind && o.ok);
                if (!row) return;
                dialog.close();
                if (!unchanged()) return retry();
                draft = structuredClone(row.config);
                review = `已填入「${row.title}」，请预览预算。`;
                lastError = '';
                render(nx.state);
                $('dp-quote').focus();
            };
        });
    }
    function quote() {
        const s = nx.state;
        if (!s || nx.busy() || !validForm()) return;
        const config = structuredClone(base(s));
        planning = key(config);
        lastError = '';
        nx.act('plan', {config}, task => {
            const edited = draft && key(draft) !== planning;
            planning = null;
            if (edited) return;
            if (task.status === 'done') return reset();
            lastError = task.message || '预览未通过。';
            render(nx.state);
        }).then(id => { if (!id) { planning = null; render(nx.state); } });
        render(s);
    }
    function start() {
        const s = nx.state;
        if (!current(s) || !nxFacts.canStart(s) || nx.busy()) return;
        const go = () => nx.act('start', {config:s.config}, task => { if (task.status === 'done' && nx.view === 'deploy') location.hash = 'runtime'; });
        const model = s.plan.model_id;
        if (model && model !== 'qwen4-35b-a3b')
            nx.confirm('启动实验性模型', `${modelName(model)} 的硬件兼容性、精度和多轮对话仍在验证。此次启动沿用已预览的配置。`, '继续启动', go);
        else go();
    }
    function save() {
        const s = nx.state;
        nx.modal({title:'保存到配置库', sec:'LIBRARY', body:html`<label class="f"><span>配置名称</span><input id="dp-save-name" maxlength="64" placeholder="例如：4090 长文 32K"></label>
            <p class="note">把这套验证过的预算存档。下次一键载入，重新预览就能启动。</p>`,
            actions:[{label:'取消'}, {label:'保存', cls:'pri', run:() => {
                const name = $('dp-save-name').value.trim();
                if (name) nx.act('save_config', {name, config:nx.state.config});
            }}]});
        $('dp-save-name').focus();
    }
    function library() {
        const s = nx.state;
        const list = s.presets;
        nx.modal({title:'配置库', sec:'LIBRARY', wide:true, body:list.length ? html`<table class="tbl"><thead><tr><th>名称</th><th>模型</th><th>目标</th>
            <th class="r">上下文 × 路</th><th>显卡</th><th></th></tr></thead><tbody>${list.map(p => html`<tr>
            <td class="t"><b>${p.name}</b></td><td class="t">${modelName(p.model_id) || '—'}</td><td class="t">${L.goals[p.goal] || p.goal}</td>
            <td class="r">${fmt.tokens(p.context)} × ${p.parallel}</td><td class="t small">${p.devices.map(d => fmt.gpu(d) + ' ' + fmt.mibGiB(d.vram_mib) + 'G').join(' + ')}</td>
            <td class="r"><button class="b sm" data-load="${p.name}">载入</button> <button class="b sm dan" data-del="${p.name}">删除</button></td></tr>`)}</tbody></table>
            <p class="note">载入会填好部署表单，运行中的服务照常工作；重新预览后即可按新配置启动。</p>` :
            html`<div class="empty">${ic('library')}还没有保存的配置。预览通过后可在右侧保存。</div>`});
        $('nx-modal-body').onclick = event => {
            const b = event.target.closest('button');
            if (b?.dataset.load) { $('nx-modal').close(); nx.act('load_config', {name:b.dataset.load}, task => { if (task.status === 'done') reset(); }); }
            if (b?.dataset.del) nx.confirm('删除配置', `删除「${b.dataset.del}」？运行中的服务照常工作。`, '删除', () => nx.act('delete_config', {name:b.dataset.del}), 'dan');
        };
    }

    function devices(s, c) {
        // Structure only. Live values are filled separately so dragging a slider survives polling.
        const rows = [...c.gpus.map(g => s.devices.find(d => d.gpu === g.gpu)).filter(Boolean),
            ...s.devices.filter(d => !c.gpus.some(g => g.gpu === d.gpu))];
        if (!rows.length) return html`<div class="empty">${ic('alert')}未发现 CUDA 设备。</div>`;
        return rows.map(d => {
            const i = c.gpus.findIndex(g => g.gpu === d.gpu), on = i >= 0;
            const free = d.free_bytes != null ? ceiling(d, c.reserve_mib) : null;
            return html`<div class="dev" ${attr('data-off', !on)}>
                <input type="checkbox" data-grant="${d.gpu}" ${attr('checked', on)} aria-label="使用 GPU ${d.gpu}">
                <div class="who"><span class="role ${i === 0 ? 'primary' : ''}">${i === 0 ? '主卡' : on ? '#' + (i + 1) : 'GPU ' + d.gpu}</span>
                    <b>${fmt.gpu(d)}</b><small>GPU ${d.gpu} · ${fmt.finite(d.free_bytes) ? '空闲 ' + fmt.gib(d.free_bytes) + ' / ' : ''}${fmt.gib(d.vram_bytes)} GiB</small></div>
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
        const set = (node, value) => { if (node && node !== focus && String(node.value) !== String(value)) node.value = value; };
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
            ${layered ? html`<div class="scale"><span>L0</span><span>L${Math.round(total / 2)}</span><span>L${total}</span></div>` : ''}
            ${plan.prefill_helper ? html`<p class="note">辅助预填：GPU ${plan.prefill_helper.gpu} · ${plan.prefill_helper.layers} 层 · ${fmt.mem(plan.prefill_helper.bytes)}
                ${(plan.prefill_helper.following || []).map(f => html` · GPU ${f.gpu} L${f.begin}–${f.end - 1}`)}</p>` : ''}`;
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

    function planPanel(s, c) {
        const plan = s.plan, ok = current(s), running = !nxFacts.canStart(s);
        const lastPlan = s.task?.action === 'plan' ? s.task : null;
        const changed = !clean(s);
        let tone, text;
        if (!c.weights) { tone = 'warn'; text = '请先填写本机权重路径。'; }
        else if (planning || (lastPlan?.status === 'running')) { tone = 'busy'; text = lastPlan?.message || '正在核算各卡容量…'; }
        else if (lastError || (lastPlan?.status === 'error' && !plan)) { tone = 'err'; text = lastError || lastPlan.message; }
        else if (review) { tone = 'warn'; text = review; }
        else if (ok) { tone = 'ok'; text = running ? '方案与当前设置一致。' : '方案与当前设置一致，可以启动。'; }
        else if (changed && plan) { tone = 'warn'; text = '设置已修改，请重新预览。'; }
        else { tone = ''; text = '确认设置后预览预算，引擎会核算每张卡的实际占用。'; }
        const limits = c.gpus.reduce((n, g) => n + g.vram_mib * 2**20, 0);
        const facts = ok ? [
            ['单路上下文', fmt.num(plan.context_per_lane ?? c.context) + ' token'],
            ['并发', (plan.replicas ? plan.replicas.map(r => r.parallel).join(' + ') : fmt.num(plan.parallel ?? c.parallel)) + ' 路'],
            plan.kv_pool_tokens > 0 && ['共享 KV 池', fmt.num(plan.kv_pool_tokens) + ' token'],
            plan.kv_pool_bytes > 0 && ['KV 池占用', fmt.mem(plan.kv_pool_bytes)],
            plan.prefill_window && ['预填窗口', fmt.num(plan.prefill_window) + ' 行'],
            plan.expert_cache_slots && ['专家缓存槽', fmt.num(plan.expert_cache_slots)],
            plan.projection_cache_bytes > 0 && ['投影缓存', fmt.mem(plan.projection_cache_bytes)],
            plan.mapped_expert_bytes > 0 && ['映射专家', fmt.mem(plan.mapped_expert_bytes)],
            plan.state_and_work_bytes > 0 && ['状态与工作区', fmt.mem(plan.state_and_work_bytes)],
            fmt.finite(plan.pinned_bytes) && ['锁页内存', fmt.mem(plan.pinned_bytes)],
            ['计算档', plan.matmul || 'strict'],
            ['历史精度', (plan.kv_format || c.kv_format || 'f32').toUpperCase()],
        ].filter(Boolean) : [];
        return html`<div class="ph"><span class="pi">PLAN</span><h2>预算方案</h2><span class="en">SCHEDULE</span>
                <div class="tools"><span class="lab">PRTS · ${ok ? 'LOCKED' : 'DRAFT'}</span></div></div>
            <div class="plan-state" data-tone="${tone}">${tone === 'busy' ? html`<i class="spin"></i>` : ''}<span>${text}</span></div>
            ${ok ? html`
                <div class="row between"><span class="lab">${modelName(plan.model_id) || fmt.base(c.weights)}</span>
                    <span class="tag">${L.goals[c.goal] || c.goal}</span></div>
                <div class="row" style="align-items:flex-end;gap:14px;margin-top:10px">
                    <span class="num xl">${fmt.gib(plan.vram_bytes)}<small>GiB</small></span>
                    <span class="small muted" style="padding-bottom:10px">计划显存<br>限额合计 ${fmt.gib(limits)} GiB</span></div>
                ${layerMap(plan, s)}
                <div class="lab" style="margin-top:18px">设备拓扑 · TOPOLOGY</div>
                <div class="dp-topo">${topology(s, c, plan)}</div>
                <div class="divider"></div>
                <dl class="kv">${facts.map(([k, v]) => html`<dt>${k}</dt><dd>${v}</dd>`)}</dl>
                ${s.command ? html`<details class="fold" style="margin-top:8px"><summary>等效命令行</summary>
                    <div class="cmd">${s.command}</div><div class="row" style="margin-top:8px"><button type="button" class="b sm" data-copy="${s.command}">${ic('copy')} 复制（含本机路径）</button></div></details>` : ''}
            ` : html`<div class="row" style="align-items:flex-end;gap:14px;margin:6px 0 4px">
                    <span class="num xl" style="opacity:.35">${fmt.gib(limits)}<small>GiB</small></span>
                    <span class="small muted" style="padding-bottom:10px">显存限额合计<br>${c.gpus.length} 张显卡 · ${c.cores} 核 · ${fmt.mibGiB(c.ram_mib)} GiB 内存</span></div>
                ${c.gpus.length ? html`<div class="dp-topo" data-draft>${topology(s, c, null)}</div>` : ''}
                ${tone === 'err' ? html`<div class="row" style="margin-top:12px"><button type="button" class="b sm" id="dp-fit">按空闲显存收紧</button>
                    <button type="button" class="b sm" id="dp-reduce">减半上下文并改为单路</button></div>` : ''}`}
            ${running ? html`<div class="plan-state" data-tone="warn" style="margin:16px 0 0"><span>服务正在运行（${L.service[s.service.status]}）。停止当前服务，即可切换到新方案。</span>
                <a class="b sm" href="#runtime">管理</a></div>` : ''}
            <div class="plan-actions">
                <button type="button" class="b ${ok ? '' : 'pri'}" id="dp-quote" ${attr('disabled', nx.busy() || !c.weights || !c.gpus.length)}>${ic('settings')} ${ok ? '重新预览' : '预览预算'}</button>
                <button type="button" class="b ${ok ? 'pri' : ''}" id="dp-start" ${attr('disabled', !ok || running || nx.busy() || !s.capabilities.server)}>${ic('play')} 启动服务</button>
            </div>
            <div class="row between" style="margin-top:10px">
                <button type="button" class="b sm ghost" id="dp-undo" ${attr('disabled', !changed)}>撤销修改</button>
                <span class="lab">Ctrl + Enter</span>
                <button type="button" class="b sm ghost" id="dp-save" ${attr('disabled', !ok || nx.busy())}>${ic('library')} 保存配置</button></div>`;
    }

    function render(s) {
        if (!root || !s) return;
        const c = base(s);
        const caps = s.capabilities;
        const model = c.weights === s.config.weights && caps.model_id;
        write(root.querySelector('#dp-pick'), html`${s.download ? html`<button type="button" class="b sm" id="dp-download">${ic('down')} 下载 Qwen4</button>` : ''}
            ${caps.pick_weights ? html`<button type="button" class="b sm" data-pick="file">${ic('file')} 选择文件</button>
            <button type="button" class="b sm" data-pick="directory">${ic('folder')} 选择目录</button>` : ''}
            ${model ? html`<span class="tag" data-tone="ok">${modelName(model)}</span>` : ''}
            <span class="spacer"></span><span class="small faint ellipsis">${fmt.base(c.weights)}</span>`);
        write('dp-offers', caps.recommend && (!model || model === 'qwen4-35b-a3b') ? html`
            <div class="row between" style="margin-top:14px">
                <button type="button" class="b sm" id="dp-recommend" ${attr('disabled', nx.busy() || !c.weights || !c.gpus.length)}>
                    ${ic('deploy')} 比较三档推荐</button>
                <span class="small muted">${!c.weights ? '请先选择 Qwen4 权重' : !c.gpus.length ? '请先选择显卡' : '均衡 · 速度优先 · 节省资源'}</span>
            </div>` : '');
        write(root.querySelector('#dp-goal'), caps.goals.map(g => html`<button type="button" data-goal="${g}" aria-pressed="${c.goal === g}">${L.goals[g] || g}</button>`));
        write(root.querySelector('#dp-goal-help'), L.goalHelp[c.goal] || '');
        write(root.querySelector('#dp-devices'), devices(s, c));
        write(root.querySelector('#dp-host'), `${s.host.physical_cores ?? '—'} 核 · 可用 ${fmt.gib(s.host.available_bytes)} GiB`);
        const kvs = caps.kv_formats || ['f32'];
        root.querySelector('#dp-kv-wrap').hidden = kvs.length < 2 && (c.kv_format || 'f32') === 'f32';
        write(root.querySelector('#dp-kv'), kvs.map(k => html`<option value="${k}">${k === 'f32' ? 'FP32 · 默认' : '自适应 KV · 实验'}</option>`));
        root.querySelector('#dp-cores').max = s.host.physical_cores || 256;
        const extra = Object.keys(c.inference || {}).filter(k => k !== 'model_id').length + (c.codec_policy && c.codec_policy !== 'baseline' ? 1 : 0);
        write(root.querySelector('#dp-keep'), extra ? html`<div class="keep-note">${ic('settings')}<span>已沿用 ${extra} 项高级推理设置（计算档、草稿、副本等），预览时一并提交。</span></div>` : '');
        root.querySelectorAll('#dp-presets [data-preset]').forEach(b => {
            const [, goal, context, parallel] = PRESETS[b.dataset.preset];
            b.setAttribute('aria-pressed', c.goal === goal && c.context === context && c.parallel === parallel);
        });
        fill(c);
        write(root.querySelector('#dp-plan'), planPanel(s, c));
        root.querySelectorAll('#dp-form input, #dp-form select').forEach(n => { n.disabled = nx.busy() && !n.matches(':focus'); });
        const diag = s.diagnostics.filter(d => ['server_missing','no_gpu','engine_missing','precision_reset','preset','scope_changed'].includes(d.code));
        write(root.querySelector('#dp-diag'), diag.map(d => html`<div class="ban" data-tone="${d.level === 'error' ? 'err' : 'warn'}">${ic('alert')}<div>${d.message}</div></div>`));
    }

    return {mount, render, picked, quote, start, current, clean, key, commands:s => !s ? [] : [
        {label:'预览预算', hint:'PLAN', keys:'plan preview budget', run:() => { location.hash = 'deploy'; setTimeout(quote); }, off:nx.busy()},
        {label:'启动服务', hint:'START', keys:'start launch', run:start, off:!current(s) || !nxFacts.canStart(s) || nx.busy()},
        {label:'打开配置库', hint:'LIBRARY', keys:'library preset config', run:() => { location.hash = 'deploy'; setTimeout(library); }},
    ]};
})();
nx.register('deploy', nxDeploy);
