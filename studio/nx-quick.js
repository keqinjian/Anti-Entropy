'use strict';

// All three surfaces share one checked plan. Selecting a file in automatic
// mode is deliberately provisional until the user asks to replace a draft.
const nxQuick = (() => {
    const root = $('nx-quick'), main = $('nx-main'), slot = 'ae.studio.draft.1';
    const modes = {auto:'自动部署', custom:'指定资源', pro:'专业配置'};
    let mode = 'auto', choice, restored = false, lastSaved, dismissed;
    const professional = () => nx.view === 'deploy' && mode === 'pro';
    const signature = nxDeploy.draftKey;
    function restore(s) {
        if (restored || window.nxDemo?.active) return;
        restored = true;
        try {
            const saved = JSON.parse(sessionStorage.getItem(slot));
            if (saved?.base !== signature(s)) return;
            mode = saved.mode === 'custom' ? 'custom' : 'pro';
            nxDeploy.apply(saved.draft);
        } catch { /* session storage may be disabled */ }
    }
    function remember(s) {
        if (!restored) return;
        const value = nxDeploy.clean(s) ? '' : JSON.stringify({base:signature(s), draft:nxDeploy.base(s), mode});
        if (value === lastSaved) return;
        lastSaved = value;
        try {
            if (value) sessionStorage.setItem(slot, value);
            else sessionStorage.removeItem(slot);
        } catch { /* deployment remains available without storage */ }
    }
    function show(next) {
        mode = next;
        dismissed = nxLaunch.status;
        if (mode !== 'auto') useChoice();
        if (nx.view !== 'deploy') location.hash = 'deploy';
        else nx.paint();
    }
    function pick(weights, item) {
        if (!weights || !nx.state) return;
        dismissed = nxLaunch.status;
        if (nx.view === 'deploy' && (mode !== 'auto' || main.dataset.setup)) {
            nxDeploy.picked(weights);
        } else {
            choice = {weights, variant:item?.variant, model_id:item?.model_id};
            if (nx.view !== 'overview' || !nxFacts.canStart(nx.state)) show('auto');
        }
        nx.paint();
    }
    const lock = () => nx.busy() || nxLaunch.status.busy;
    const button = (action, label, icon, style = 'sm', off = false) => html`<button type="button" id="nq-${action}"
        class="b ${style}" data-q="${action}" ${attr('disabled', off || lock())}>${icon ? ic(icon) : ''}${label}</button>`;
    function select(s, weights) {
        return html`<div class="row nq-files">
            ${button('library', weights ? '切换模型' : '模型库', 'library', weights ? 'sm' : 'pri')}
            ${s.capabilities.pick_weights ? button('file','本机文件','file') : ''}
            ${s.download ? button('download',nxDownload.label(s.download),'down') : ''}
        </div>`;
    }
    function target(s) {
        const weights = choice?.weights || nxDeploy.base(s).weights;
        const item = nxModels.lookup(s, weights);
        const checked = weights === s.config.weights && nxDeploy.current(s);
        const variant = choice?.variant || item?.variant || (checked && s.plan.variant);
        const config = nxLaunch.defaults(s, weights, variant, choice?.model_id || item?.model_id || (checked && s.plan.model_id));
        return {weights, item, config, display:checked ? s.config : config, checked};
    }
    function feedback() {
        const t = nxLaunch.status;
        return t === dismissed || !t.message ? '' : html`<div class="nq-status ${t.error ? 'warn' : ''}" role="status">
            ${t.busy ? html`<i class="spin"></i>` : ''}${t.message}</div>`;
    }
    function actions(s, custom) {
        const {weights, item, display, checked:approved} = target(s);
        if (!weights) return '';
        const c = custom ? nxDeploy.base(s) : display;
        const error = item?.issue || nxOpt.problem(s,c);
        const block = nxLaunch.blocked(s);
        const unchanged = approved && s.service.status === 'ok' && !nxLaunch.change(s).length;
        const title = !nxFacts.canStart(s) ? '核对并切换' : approved ? '启动已预览方案' : custom ? '按指定资源启动' : '一键启动';
        return html`<div class="row nq-cta">${unchanged ? html`<a class="b pri" href="#runtime">${ic('send')} 继续对话</a>` :
            button(approved ? 'start' : 'launch', title, 'play', 'pri', !!(block || error))}
            ${button('preview', custom ? '预览分配' : '预览自动方案', null, 'ghost sm', !!error)}
            ${!custom ? button('custom','指定资源','deploy','ghost sm') : ''}
        </div>${error || block ? html`<p class="small warn">${error || block}</p>` : ''}`;
    }
    function automatic(s) {
        const {weights, item, display:c, checked:verified} = target(s);
        const stale = nxOpt.inventoryIssue(s);
        const cards = c.gpus.map(g => {
            const d = s.devices.find(d => d.gpu === g.gpu);
            if (d) return {device:d, label:'GPU '+g.gpu, fill:fmt.pct(g.vram_mib * 2**20,d.vram_bytes)};
        }).filter(Boolean);
        const label = nxOpt.weightLabel(verified ? s.plan : item);
        const title = verified || item?.model_id ? nxOpt.name(verified ? s.plan.model_id : item.model_id) :
            weights ? item?.name || '已选本机权重' : '选择要运行的模型';
        const subtitle = item ? [label || item.name, item.parts + ' 片', item.bytes && fmt.mem(item.bytes)].filter(Boolean).join('　/　') : fmt.base(weights);
        return html`<section class="p nq-hero">
            <div class="nq-body">
                <div class="nq-kicker"><i class="tape"></i> ${verified ? '方案就绪 / READY' : '自动部署 / AUTO'}</div>
                <h2 title="${title}">${title}</h2>
                <div class="nq-description" title="${weights}">${weights ? subtitle :
                    '选择已有 GGUF，或准备模型权重。Studio 会检查分片、预览预算并启动本机服务。'}</div>
                ${select(s,weights)}
                <div class="nq-metrics">
                    <span>${stale ? '上次探测 · 预计选卡' : verified ? '已选显卡' : '预计使用'}<b>${cards.map(b => fmt.gpu(b.device)).join(' + ') || '未检测到显卡'}</b></span>
                    <span>CPU 上限<b>${c.cores} 核</b></span>
                    <span>内存上限<b>${fmt.mem(c.ram_mib*2**20)}</b></span>
                    ${weights ? html`<span>上下文 / 输出<b>${fmt.tokens(c.context)} / ${fmt.tokens(c.max_tokens)}</b></span>` : ''}
                    ${verified ? html`<span>计算档<b>${nxOpt.tier(c.inference?.matmul)}</b></span>` : ''}
                </div>
                ${weights ? actions(s,false) : button('custom','先指定资源','deploy','sm ghost')}
                ${feedback()}
            </div>
            <div class="nq-graphic">${cards.length ? nxHw.stack(cards) : ''}<span>${s.devices.length} GPU ${stale ? '上次探测' : '可见'}　/　${cards.length} 已选 · 显存限额</span></div>
        </section>`;
    }
    function render(s) {
        const home = nx.view === 'overview', deploy = nx.view === 'deploy';
        const active = s && !main.dataset.setup && (deploy || (home && nxFacts.canStart(s)));
        root.hidden = !active;
        const previousDock = $('nq-dock');
        if (previousDock && !(active && deploy && mode === 'custom')) write(previousDock, '');
        if (s) {
            remember(s);
            if (choice && (s.config.weights === choice.weights || nxLaunch.status.phase === 'done' && nxLaunch.status !== dismissed)) choice = null;
        }
        if (!active) {
            if (nxLaunch.status.phase === 'done') dismissed = nxLaunch.status;
            delete main.dataset.quick;
            return;
        }
        const surface = main.dataset.quick = home ? 'auto' : mode;
        const c = nxDeploy.base(s);
        const dirty = !nxDeploy.clean(s);
        write(root, html`${deploy ? html`<div class="row between nq-bar">
            <div class="seg" role="group" aria-label="部署方式">${Object.entries(modes).map(([id,title]) =>
                html`<button type="button" data-mode="${id}" aria-pressed="${id === mode}" ${attr('disabled',lock())}>${title}</button>`)}
            </div>${surface === 'pro' ? button('library','模型库','library') :
                html`<span class="small muted">${surface === 'auto' ? '按本机可用资源推荐' : '自行限定显卡、内存与上下文'}</span>`}
        </div>` : ''}
        ${dirty && surface !== 'pro' ? html`<div class="nq-draft row"><span>有未预览的设置 · 本标签页保留</span>
            ${button('pro','查看设置','arrow','sm ghost')}${button('reset','撤销改动',null,'sm ghost')}</div>` : ''}
        ${surface === 'auto' ? automatic(s) : surface === 'custom' ? html`<div class="p nq-picker row between">
            <b title="${c.weights}"><span class="pi">01</span>　${fmt.base(c.weights) || '选择模型'}</b>${select(s,c.weights)}</div>` : ''}`);
        if (surface === 'custom') {
            if (!$('nq-dock')) {
                const dock = document.createElement('div');
                dock.id = 'nq-dock';
                $('v-deploy').append(dock);
            }
            write('nq-dock', html`<div>${feedback()}<span class="small">${c.gpus.length} 张显卡 · ${fmt.tokens(c.context)} 上下文 · ${c.parallel} 路</span></div>
                <div>${actions(s,true) || '请先在上方选择模型'}</div>`);
        }
    }
    async function handle(e) {
        const b = e.target.closest('[data-q],[data-mode]');
        if (!b || !(root.contains(b) || b.closest('#nq-dock')) || !nx.state || lock()) return;
        const action = b.dataset.q;
        if (['start','launch','preview'].includes(action) && nxOpt.inventoryIssue(nx.state))
            return nx.notice(nxOpt.inventoryIssue(nx.state));
        if (b.dataset.mode) return show(b.dataset.mode);
        if (action in modes) return show(action);
        if (action === 'library') return nxModels.open();
        if (action === 'download') return nxDownload.open();
        if (action === 'file') return nx.act('pick_weights',{kind:'file'}, task => pick(task.result?.weights));
        if (action === 'reset') {
            nxDeploy.apply(null);
            nx.paint();
        }
        if (action === 'start') return nxLaunch.start();
        if (action === 'launch' || action === 'preview') {
            const custom = main.dataset.quick === 'custom', preview = action === 'preview';
            if (custom && !nxDeploy.validForm()) return;
            await nxLaunch.run(custom ? nxDeploy.base(nx.state) : target(nx.state).config,
                {mode:custom ? 'custom' : 'auto', preview});
            if (preview && nxLaunch.status.phase === 'done' && ['overview','deploy'].includes(nx.view)) show('pro');
        }
    }
    main.addEventListener('click', handle);
    function useChoice() {
        if (!choice) return;
        const {weights} = choice;
        choice = null;
        nxDeploy.picked(weights);
    }
    return {pick, show, render, restore, professional, target, useChoice};
})();
