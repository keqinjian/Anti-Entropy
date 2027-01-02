'use strict';

// Shared drawing helpers for the NX views.
const nxDraw = (() => {
    const polar = (cx, cy, r, deg) => {
        const a = (deg - 90) * Math.PI / 180;
        return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
    };
    function arc(cx, cy, r, from, to) {
        if (to - from >= 359.99) to = from + 359.99;
        const [x1, y1] = polar(cx, cy, r, from), [x2, y2] = polar(cx, cy, r, to);
        return `M${x1.toFixed(2)} ${y1.toFixed(2)}A${r} ${r} 0 ${to - from > 180 ? 1 : 0} 1 ${x2.toFixed(2)} ${y2.toFixed(2)}`;
    }
    function ticks(cx, cy, r1, r2, count, from = 0, to = 360, majorEvery = 0) {
        let out = '';
        for (let i = 0; i <= count - (to - from >= 360 ? 1 : 0); i++) {
            const deg = from + (to - from) * i / count, major = majorEvery && i % majorEvery === 0;
            const [x1, y1] = polar(cx, cy, major ? r1 + 4 : r1, deg), [x2, y2] = polar(cx, cy, r2, deg);
            out += `<line class="g-tick${major ? ' major' : ''}" x1="${x1.toFixed(2)}" y1="${y1.toFixed(2)}" x2="${x2.toFixed(2)}" y2="${y2.toFixed(2)}"/>`;
        }
        return {[MARKUP]: out};
    }
    function spark(values, w = 300, h = 64, floor = 1) {
        if (values.length < 2) return '';
        const max = Math.max(floor, ...values), step = w / (values.length - 1);
        const pts = values.map((v, i) => [i * step, h - 4 - (v / max) * (h - 10)]);
        const line = pts.map(([x, y], i) => (i ? 'L' : 'M') + x.toFixed(1) + ' ' + y.toFixed(1)).join('');
        return html`<svg class="spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true">
            <path class="a" d="${line}L${w} ${h}L0 ${h}Z"/><path class="l" d="${line}"/></svg>`;
    }
    return {polar, arc, ticks, spark};
})();

// Facts derived from state that several views share.
const nxFacts = (() => {
    // Keep the displayed resource grants and layer plan from the same deployment.
    const loaded = s => !!s.service.config && !['stopped','unloaded'].includes(s.service.status);
    const liveConfig = s => loaded(s) ? s.service.config : nxDeploy.base(s);
    const livePlan = s => loaded(s) ? s.service.plan : nxDeploy.current(s) ? s.plan : null;
    const stageBytes = (plan, gpu) => {
        if (!plan) return 0;
        const helper = plan.prefill_helper ? [plan.prefill_helper, ...(plan.prefill_helper.following || [])] : [];
        return [...(plan.stages || []), ...helper].filter(x => x.gpu === gpu).reduce((n, x) => n + (x.bytes || 0), 0);
    };
    const canStart = s => s.service.status === 'stopped' || (s.service.status === 'error' && !s.service.config);
    const modelOf = s => modelName(s.service.plan?.model_id || s.plan?.model_id || s.capabilities.model_id);
    // Fan speed in the hardware plates: busy while loading or serving requests, idle while online.
    function fan(s, gpu) {
        const st = s.service.status, plan = s.service.plan || s.plan;
        const placed = gpu == null || !plan || stageBytes(plan, gpu) > 0;
        if (st === 'loading') return placed ? 'busy' : '';
        if (st === 'ok' || st === 'draining') return placed && (s.requests?.length || s.service.active) ? 'busy' : placed ? 'idle' : '';
        return '';
    }
    // Rig boards for the selected cards: lit strip = plan share of the limit, or limit share of the card.
    const boards = s => {
        const plan = livePlan(s);
        return liveConfig(s).gpus.map(g => {
            const device = s.devices.find(d => d.gpu === g.gpu), lim = g.vram_mib * 2**20;
            return {device, label:`GPU ${g.gpu}`, fill:plan ? fmt.pct(stageBytes(plan, g.gpu), lim) : fmt.pct(lim, device?.vram_bytes)};
        });
    };
    // Driver inventory is informational. Only CUDA devices are selectable.
    function visibility(id, s) {
        const node = $(id), adapters = s.capabilities.adapters || [];
        if (s.capabilities.inventory_error) {
            node.hidden = false;
            write(node, html`<div><b>上次探测 · ${s.devices.length} 张显卡</b>
                <p>${s.capabilities.inventory_error}</p></div>`);
            return;
        }
        const filter = s.diagnostics.find(d => d.code === 'gpu_filter');
        const visible = new Set(s.devices.map(d => d.pci?.toLowerCase()));
        const missing = adapters.filter(d => !visible.has(d.pci));
        node.hidden = !filter && !missing.length;
        if (node.hidden) return;
        const local = filter && s.capabilities.desktop, running = !!s.service.config || s.service.status !== 'stopped';
        const info = local ? running ? '先停止模型服务，再切换显卡范围。' : '本次启动受 CUDA_VISIBLE_DEVICES 限制。'
            : filter?.message || '驱动与 CUDA 设备列表不同。请核对驱动、引擎支持的架构和设备模式。';
        write(node, html`<div><b>${adapters.length ? '驱动识别 ' + adapters.length + ' 张 · ' : ''}CUDA 可见 ${s.devices.length} 张</b>
            <p>${info}</p>
            ${missing.length ? html`<details><summary>查看其余 ${missing.length} 张显卡</summary>
                ${missing.map(d => html`<div>${fmt.gpu(d)} <code>PCI ${d.pci}</code></div>`)}
            </details>` : ''}</div>
            ${local ? html`<button class="b sm" type="button" data-show-gpus ${attr('disabled',running || nx.busy() || nxLaunch.status.busy)}>显示全部显卡 ${ic('arrow')}</button>` : ''}`);
    }
    document.addEventListener('click', event => {
        if (!event.target.closest('[data-show-gpus]')) return;
        nx.confirm('本次显示全部显卡？',
            '工作台将重新探测设备，保留已选显卡并清除旧的执行计划。显卡编号可能变化，启动模型前请重新预览。系统环境变量保持原样。',
            '重新探测', () => nx.act('refresh', {show_all:true}, task => {
                if (task.status === 'done') nx.notice(`CUDA 已识别 ${nx.state.devices.length} 张显卡，请确认分配。`, 'ok');
            }));
    });
    return {liveConfig, livePlan, stageBytes, canStart, modelOf, fan, boards, visibility};
})();

nx.register('overview', (() => {
    let root;
    function mount(node) {
        root = node;
        root.innerHTML = esc(html`<div class="g">
            <section class="p c12 ov-hero" id="ov-hero"></section>
            <a class="c12" id="ov-optimization" href="#tuning"></a>
            <div class="c8" id="ov-bay"><div class="ph"><span class="pi">02</span><h2>显卡模块</h2><span class="en">DEVICE BAY</span><span id="ov-count"></span>
                <div class="tools"><button class="b sm" id="ov-probe">${ic('refresh')} 重新探测</button><button class="b sm" data-ov="budget">调整分配 ${ic('arrow')}</button></div></div>
                <div id="ov-filter" class="gpu-filter" hidden></div>
                <div class="gpus" id="ov-gpus"></div></div>
            <section class="p c4" id="ov-host"></section>
            <section class="p c8" id="ov-recent"></section>
            <section class="p c4" id="ov-diag"></section>
        </div>`);
        const visible = new IntersectionObserver(entries => {
            for (const entry of entries) entry.target.toggleAttribute('data-offscreen', !entry.isIntersecting);
        });
        for (const id of ['ov-hero','ov-bay']) visible.observe($(id));
        root.addEventListener('click', event => {
            const b = event.target.closest('[data-ov]');
            if (b?.dataset.ov === 'download') nxDownload.openFixed();
            if (b?.dataset.ov === 'api') nxApi.open();
            if (b?.dataset.ov === 'budget') nxQuick.show('custom');
            if (b?.dataset.ov === 'switch') nxModels.open();
            if (event.target.closest('#ov-probe')) nx.act('refresh');
            const row = event.target.closest('tr[data-id]');
            if (row) nxXray.detail(nx.state?.recent.find(r => r.id === row.dataset.id));
        });
    }

    function dial(s) {
        const total = s.devices.reduce((n, d) => n + d.vram_bytes, 0) || 1;
        const grants = nxFacts.liveConfig(s).gpus;
        const limit = grants.reduce((n, g) => n + g.vram_mib * 2**20, 0);
        const plan = nxFacts.livePlan(s);
        let at = 0;
        const segs = grants.map((g, i) => {
            const span = Math.max(2, g.vram_mib * 2**20 / total * 360);
            const seg = html`<path d="${nxDraw.arc(100, 100, 78, at + 1, at + span - 1)}" fill="none" stroke="${nxHw.COLORS[i % 4]}" stroke-width="12"/>`;
            at += span;
            return seg;
        });
        const used = plan ? Math.min(359.9, (plan.vram_bytes || 0) / Math.max(limit, 1) * 360) : 0;
        return html`<div class="dial">
            <svg viewBox="0 0 200 200" aria-hidden="true">
                <g class="dial-ring">${nxDraw.ticks(100, 100, 95, 91, 72, 0, 360, 6)}</g>
                <circle cx="100" cy="100" r="78" fill="none" stroke="var(--line)" stroke-width="12"/>
                ${segs}
                <circle cx="100" cy="100" r="62" fill="none" stroke="var(--line)" stroke-width="1"/>
                ${used ? html`<path d="${nxDraw.arc(100, 100, 62, 0, used)}" fill="none" stroke="var(--ink)" stroke-width="3"/>` : ''}
            </svg>
            <div class="core"><span class="lab">显存限额</span><span class="num md">${fmt.gib(limit)}<small>GiB</small></span>
                <div class="lab" style="margin-top:6px">${plan ? '计划 ' + fmt.gib(plan.vram_bytes) + ' GiB' : grants.length + ' 张已选'}</div></div>
        </div>`;
    }

    function hero(s) {
        const svc = s.service, st = svc.status, plan = nxFacts.livePlan(s);
        const weights = nxFacts.liveConfig(s).weights, model = nxFacts.modelOf(s);
        let title, text, actions;
        if (st === 'ok' || st === 'draining') {
            title = st === 'ok' ? '服务运行中' : '正在排空请求';
            text = html`<span class="model"><b>${svc.model || model}</b> · ${svc.active} 运行 · ${svc.queued} 排队</span>`;
            actions = st === 'draining' ? html`<a class="b pri" href="#runtime">管理接单</a>` :
                html`<a class="b pri" href="#runtime">${ic('send')} 开始对话</a><button class="b" data-ov="switch">切换模型</button>
                    <button class="b" data-ov="api" aria-haspopup="dialog">API 接入</button>`;
        } else if (st === 'loading' || st === 'unloading') {
            title = st === 'loading' ? '正在装载模型' : '正在释放资源';
            text = html`<span class="model">${model || fmt.base(svc.config?.weights)}</span>`;
            actions = html`<a class="b" href="#runtime">查看进度 ${ic('arrow')}</a>`;
        } else if (st === 'unloaded') {
            title = '模型已卸载';
            text = svc.restart_required ? '新部署方案待应用。可在部署页核对并切换。' : 'API 地址保留，可重新装载原方案。';
            actions = html`<a class="b pri" href="#runtime">${svc.restart_required ? '管理服务' : '重新装载原方案'}</a>`;
        } else if (st === 'error' && svc.config) {
            title = '服务异常';
            text = html`<span class="model err">${s.diagnostics.find(d => d.level === 'error')?.message || '请查看诊断。'}</span>`;
            actions = html`<a class="b" href="#runtime">处理服务</a>`;
        }
        root.querySelector('#ov-hero').classList.toggle('online', st === 'ok');
        const last = (s.recent || [])[0];
        const kpi = [['运行', svc.active ?? 0, ''], ['排队', svc.queued ?? 0, ''],
            ['最近生成', last && fmt.finite(last.decode_tps) ? fmt.dec(last.decode_tps, 1) : '—', 'tok/s'],
            ['最近首段', last && fmt.finite(last.first_visible_ms) ? fmt.num(last.first_visible_ms) : '—', 'ms']];
        const boards = nxFacts.boards(s);
        return html`<span class="deco-word" aria-hidden="true">INFERENCE</span>
            <div class="ov-copy">
                <div class="state-en"><span class="tag ${st === 'ok' ? 'acc' : 'solid'}" data-tone="${L.serviceTone[st]}">${L.serviceEn[st] || st}</span>
                    <span class="lab">${nxOpt.weightLabel(plan) || 'AE / CORE'} · ${nxOpt.mixed(nxFacts.liveConfig(s)) ? 'BOOST' : 'STRICT'}</span></div>
                <h2>${st === 'ok' ? svc.model || model || title : title}</h2>${st === 'ok' ?
                    html`<span class="model">服务运行中 · ${svc.active} 个请求 · ${svc.queued} 排队</span>` : text}
                ${svc.config && (!nxDeploy.clean(s) || svc.restart_required) ? html`<p class="note warn">${st === 'unloaded' ?
                    '下方显示待部署的配置。' : '部署页有新配置，下方仍显示运行中的资源分配。'}</p>` : ''}
                ${svc.port ? html`<div class="endpoint"><code>http://127.0.0.1:${svc.port}/v1</code>
                    <button data-copy="http://127.0.0.1:${svc.port}/v1" title="复制 API 地址" aria-label="复制 API 地址">${ic('copy')}</button></div>` : ''}
                ${weights && !svc.port ? html`<p class="mono small faint ellipsis" style="margin-top:12px" title="${weights}">${weights}</p>` : ''}
                <div class="actions">${actions}</div>
                <div class="kpis">${kpi.map(([k, v, u]) => html`<div><span class="lab">${k}</span><b>${v}${u ? html`<small>${u}</small>` : ''}</b></div>`)}</div>
            </div>
            <div class="ov-rig">${boards.length ? nxHw.stack(boards, {state:nxFacts.fan(s)}) : ''}</div>
            ${dial(s)}<span class="serial">AE-0.1 · 逆熵 · NX</span>`;
    }

    function host(s, config) {
        const h = s.host, cores = h.physical_cores || 0, budget = config.cores;
        const d = s.download;
        return html`<div class="ph"><span class="pi">03</span><h2>主机</h2><span class="en">HOST</span></div>
            <div class="host-top"><div class="host-art">${nxHw.chip(cores, budget)}</div>
                <div class="host-big"><div><span class="lab">调度核 / 物理核</span><span class="num md">${budget}<small>/ ${cores || '—'}</small></span></div>
                    <div><span class="lab">内存</span><span class="num md">${fmt.gib(h.ram_bytes).replace(/\.00$/, '')}<small>GiB</small></span></div></div></div>
            <div class="host-row"><span class="lab">内存</span><div class="bar" title="深色：已被占用 · 红线：本次部署的内存上限">
                <i style="width:${fmt.pct(h.ram_bytes - h.available_bytes, h.ram_bytes)}%"></i>
                <b style="left:${fmt.pct(config.ram_mib * 2**20, h.ram_bytes)}%"></b></div>
                <span>可用 ${fmt.gib(h.available_bytes)} / ${fmt.gib(h.ram_bytes)} GiB</span></div>
            <div class="host-row"><span class="lab">CUDA</span><span class="mono small">${h.cuda || '—'}</span><span></span></div>
            <div class="host-row"><span class="lab">引擎</span><span class="mono small ellipsis" title="${s.capabilities.engine}">${s.capabilities.engine || '未发现'}</span><span></span></div>
            <div class="host-row"><span class="lab">配置库</span><span class="small">${s.presets.length ? s.presets.length + ' 个已保存部署' : '暂无'}</span><span></span></div>
            ${d && ['running','pausing','paused','error'].includes(d.status) ? html`<div class="host-row"><span class="lab">${nxDownload.shortLabel(d)} 下载</span>
                ${d.retained_known !== false && fmt.finite(d.done) && d.total > 0 ?
                    html`<div class="bar"><i class="acc" style="width:${fmt.pct(d.done, d.total)}%"></i></div>` : html`<span class="small muted">进度待核对</span>`}
                <button class="b sm" data-ov="download">${nxDownload.fixedLabel(d)}${d.retained_known !== false && fmt.finite(d.done) && d.total > 0 ?
                    ' · ' + fmt.dec(fmt.pct(d.done, d.total), 1) + '%' : ''}</button></div>` : ''}
            <p class="note">内存上限 ${fmt.mibGiB(config.ram_mib)} GiB · 分配 ${budget} 个物理核</p>`;
    }

    let lastDevices = '';
    function renderDevices(s, config, plan) {
        nxFacts.visibility('ov-filter', s);
        const group = $('ov-gpus');
        const grants = config.gpus;
        const entries = s.devices.map(d => {
            const index = grants.findIndex(g => g.gpu === d.gpu);
            return {d, index, limit:(grants[index]?.vram_mib || 0) * 2**20,
                planned:nxFacts.stageBytes(plan, d.gpu), fan:index < 0 ? '' : nxFacts.fan(s, d.gpu)};
        });
        const signature = JSON.stringify(entries);
        if (lastDevices === signature) return;
        lastDevices = signature;
        const count = entries.length, selected = entries.filter(e => e.index >= 0).length;
        group.dataset.count = count;
        group.classList.toggle('dense', count >= 5);
        write('ov-count', `${selected} / ${count} 已选`);
        write(group, gpus(entries));
    }
    function gpus(entries) {
        if (!entries.length) return html`<div class="p empty">${ic('alert')}未发现 CUDA 设备。请核对驱动与 CUDA_VISIBLE_DEVICES 后重新探测。</div>`;
        return entries.map(({d, index, limit, planned, fan}) => {
            const used = fmt.finite(d.free_bytes) ? d.vram_bytes - d.free_bytes : 0;
            const role = index === 0 ? 'primary' : index > 0 ? 'helper' : 'off';
            const art = nxHw.face(d, {fill:planned ? fmt.pct(planned, d.vram_bytes) : fmt.pct(limit, d.vram_bytes),
                state:fan, color:index >= 0 ? nxHw.COLORS[index % 4] : 'var(--ink3)'});
            return html`<article class="gpu" data-role="${role}">
                <div class="gpu-art">${art}</div><div class="gpu-info">
                <div class="head"><span class="ord">GPU ${String(d.gpu).padStart(2,'0')}</span>
                    <span class="role ${role === 'primary' ? 'primary' : ''}">${role === 'primary' ? '主卡' : role === 'helper' ? `辅卡 ${index}` : '未选'}</span>
                    <span class="spacer"></span><span class="barcode" style="width:46px;height:12px"></span></div>
                <div class="name">${fmt.gpu(d)}</div>
                <div class="spec" title="PCI ${d.pci || '—'}">${fmt.gib(d.vram_bytes)} GiB · SM ${d.sm ? (d.sm / 10).toFixed(1) : '—'}
                    <span> · PCI ${d.pci?.replace(/^0+:/, '') || '—'}</span></div>
                <div class="vbar" title="斜纹为已用显存，灰色为限额，彩色为本次计划">
                    <i class="used" style="width:${fmt.pct(used, d.vram_bytes)}%"></i>
                    ${limit ? html`<i class="limit" style="width:${fmt.pct(limit, d.vram_bytes)}%"></i>` : ''}
                    ${planned ? html`<i class="plan gc gc${Math.max(0, index) % 4}" style="width:${fmt.pct(planned, d.vram_bytes)}%"></i>` : ''}</div>
                <div class="legend"><span>${limit ? '限额 ' + fmt.gib(limit) + ' GiB' : '未分配'}</span>
                    <span>${planned ? '计划 ' + fmt.gib(planned) : fmt.finite(d.free_bytes) ? '空闲 ' + fmt.gib(d.free_bytes) : '空闲未测'}${planned || fmt.finite(d.free_bytes) ? ' GiB' : ''}</span></div>
                </div><span class="pins" aria-hidden="true"></span>
            </article>`;
        });
    }

    function recent(s) {
        const rows = (s.recent || []).slice(0, 8);
        return html`<div class="ph"><span class="pi">04</span><h2>最近请求</h2><span class="en">REQUEST LEDGER</span>
            <div class="tools"><span class="lab">运行 ${s.service.active} · 排队 ${s.service.queued}</span></div></div>
            ${rows.length ? html`<div class="scroll-x"><table class="tbl"><thead><tr><th>请求</th><th class="r">输入</th><th class="r">命中</th>
                <th class="r">输出</th><th class="r">首段 ms</th><th class="r">预填 tok/s</th><th class="r">生成 tok/s</th><th>结束</th></tr></thead>
                <tbody>${rows.map(r => html`<tr data-id="${r.id}"><td><button class="b sm ghost" aria-label="查看请求 ${r.id}">${fmt.short(r.id)}</button></td><td class="r">${fmt.num(r.input_tokens)}</td>
                    <td class="r">${fmt.num(r.cached_tokens)}</td><td class="r">${fmt.num(r.output_tokens)}</td><td class="r">${fmt.num(r.first_visible_ms)}</td>
                    <td class="r">${fmt.dec(r.prefill_tps, 1)}</td><td class="r">${fmt.dec(r.decode_tps, 1)}</td>
                    <td class="t">${L.endings[r.reason] || r.reason || '—'}</td></tr>`)}</tbody></table></div>` :
            html`<div class="empty">${ic('runtime')}服务上线后，每一笔请求的计时都记在这里。</div>`}`;
    }

    function diag(s) {
        const t = s.task;
        return html`<div class="ph"><span class="pi">05</span><h2>诊断</h2><span class="en">STATUS</span></div>
            ${s.diagnostics.length ? s.diagnostics.slice(0, 5).map(d => html`<div class="diag ${d.level}"><b>${d.code}</b>${d.message}</div>`) :
                html`<div class="diag ok"><b>ALL CLEAR</b>各子系统运转正常。</div>`}
            ${t ? html`<div class="divider"></div><div class="row between"><span class="lab">最近任务</span><span class="tag" data-tone="${t.status === 'error' ? 'err' : t.status === 'running' ? 'busy' : 'ok'}">${t.status}</span></div>
                <p class="small" style="margin-top:6px"><b>${L.actions[t.action] || t.action}</b> · ${t.message}</p>` : ''}`;
    }

    function render(s) {
        const auto = nxFacts.canStart(s) && nxQuick.target(s);
        const config = auto ? auto.display : nxFacts.liveConfig(s);
        const plan = auto && !auto.checked ? null : nxFacts.livePlan(s);
        write('ov-hero', auto ? '' : hero(s));
        const tuning = nxTuning.summary(s);
        write('ov-optimization', html`<span class="tag" data-tone="${tuning.tone}">自动调优</span>
            <b>${tuning.title}</b><small>${tuning.detail}</small>${ic('arrow')}`);
        write('ov-host', host(s, config));
        renderDevices(s, config, plan);
        write(root.querySelector('#ov-recent'), recent(s));
        write(root.querySelector('#ov-diag'), diag(s));
        root.querySelector('#ov-probe').disabled = nx.busy();
    }
    return {mount, render};
})());
