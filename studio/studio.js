'use strict';

const app = (() => {
    const api = '/api/studio/v1/';
    const file = location.protocol === 'file:';
    const views = {overview, deploy, runtime, bunny, replay};
    const names = {overview:'总览', deploy:'部署模型', runtime:'运行与请求', bunny:'自动调优', replay:'实测回放'};
    const actions = {plan:'预算预览', recommend:'比较三档', start:'启动服务', stop:'停止服务', load:'装载模型', unload:'卸载模型',
        refresh:'探测设备', drain:'排空请求', resume:'恢复接单', trial_plan:'预览试验', trial:'运行试验',
        activate:'应用策略', rollback:'撤回策略', learning:'本地学习', chat:'发送请求', cancel:'取消任务', save_config:'保存配置',
        load_config:'加载配置', import_config:'导入偏好', delete_config:'删除配置', pick_weights:'选择权重'};
    let state, timer, poll, posting, dismissed, issue, connectedAt, lastAction;
    let view = 'overview';
    const busy = () => Boolean(posting || state?.task?.status === 'running');

    function route() {
        const page = location.hash.slice(1);
        if (page === 'main') { history.replaceState(null,'', '#' + view); return; }
        view = Object.hasOwn(views, page) ? page : file && ['clock','flow'].includes(page) ? 'replay' : 'overview';
        document.title = names[view] + ' · 逆熵 Studio';
        document.querySelectorAll('nav a').forEach(a => {
            if (a.hash === '#' + view) a.setAttribute('aria-current', 'page');
            else a.removeAttribute('aria-current');
        });
        notice('');
        paint();
        if (file && page==='clock') {
            history.replaceState(null,'','#replay');
            replay.synchronize(true);
        }
        if (file && page==='flow' && typeof observedFlow!=='undefined') {
            history.replaceState(null,'','#replay');
            flowMonitor.review(observedFlow);
        }
        if (page) {
            el('main').focus({preventScroll:true});
            window.scrollTo(0, 0);
        }
    }

    function onboarding() {
        return html`<div class="guide">
            <div><b>1</b><span>从已构建的源码目录运行下方命令。使用安装版时运行 bin\\ae-studio.ps1 -Open。</span></div>
            <code>python -B tools/studio_server.py --open</code>
            <div><b>2</b><span>在首页下载 Qwen4，或选择本机权重，再预览预算。也可用终端输出的一次性链接进入。</span></div>
            <div><b>3</b><span>启动模型，进入「运行与请求」发送第一条消息。</span></div>
        </div>`;
    }
    function diagnostics() {
        if (!state) {
            modal('连接本机管理端', html`<p>${issue || '从本地文件打开时，可以直接回放历史实测。'}</p>${onboarding()}`);
            return;
        }
        const {capabilities, task, diagnostics} = state;
        modal('本机连接与诊断', html`<dl class="facts">
            <dt>管理端</dt><dd>${location.origin}</dd><dt>最近同步</dt><dd>${connectedAt.toLocaleTimeString()}</dd>
            <dt>引擎</dt><dd>${capabilities.engine || '未发现'}</dd><dt>服务</dt><dd>${serviceNames[state.service.status] || state.service.status}</dd>
            <dt>Bunny 19C</dt><dd>${capabilities.bunny ? '可用' : '未启用'}</dd></dl>
            ${diagnostics.map(d => html`<p class="diag ${d.level}"><b>${d.code}</b>　${d.message}</p>`)}
            ${task ? html`<h3>最近任务 · ${actions[task.action]}</h3><p class="mono">${task.id}</p>
                <ol class="events">${task.events?.map(event => html`<li>${event.message}</li>`)}</ol>
                <p>${task.message}</p>` : ''}`);
    }
    function help() {
        modal('使用 Studio', html`${!state ? onboarding() : html`<p>选择设备和预算，先预览分配，再决定是否启动。启动后可在「运行与请求」排空、卸载或停止服务。</p>
            <p>在「自动调优」比较本机试验。只有通过验证的候选才能应用，之后可撤回。</p>`}
            <p>「实测回放」使用内置历史数据或导入的 ae.session.v1 报告。文件只在此页解析。</p>
            <h3>键盘操作</h3><dl class="facts"><dt>切换工作区</dt><dd><kbd>Alt</kbd> + <kbd>0</kbd> – <kbd>4</kbd></dd>
            <dt>部署页配置库</dt><dd><kbd>Alt</kbd> + <kbd>L</kbd></dd>
            <dt>发送请求</dt><dd><kbd>Ctrl</kbd> + <kbd>Enter</kbd></dd><dt>关闭弹窗</dt><dd><kbd>Esc</kbd></dd>
            <dt>打开帮助</dt><dd><kbd>?</kbd></dd></dl>`);
    }

    function taskBar() {
        const task = state?.task;
        if (posting) return html`<div class="banner"><i class="spin"></i>正在提交 · ${actions[posting]}</div>`;
        if (!task || task.id === dismissed ||
            (task.action === 'chat' && (task.status !== 'error' || task.code === 'cancelled')) ||
            (['pick_weights','plan'].includes(task.action) && task.status === 'done')) return '';
        const running = task.status === 'running', failed = task.status === 'error';
        const message = failed || running ? task.message || task.events?.at(-1)?.message : task.result?.notes?.join(' ');
        return html`<div class="banner ${failed ? 'danger' : ''}">
            ${running ? html`<i class="spin"></i>` : icon(failed ? 'alert' : 'check')}
            <div><b>${actions[task.action]} · ${running ? '进行中' : failed ? (task.code === 'cancelled' ? '已取消' : '失败') : '完成'}</b>
            ${message ? html`<span>　${message}</span>` : ''}</div>
            ${running && task.action === 'trial' ? html`<button id="cancel-trial" data-cancel="${task.id}">取消试验</button>` : ''}
            <button class="link" data-diag>详情</button>
            ${running ? '' : html`<button class="square" data-clear-task aria-label="收起任务">${icon('close')}</button>`}
        </div>`;
    }

    function paint() {
        const diag = state?.diagnostics.find(d => d.level === 'error' && d.code !== 'cancelled');
        const status = state?.service.status;
        put('link-state', state ? (diag ? '查看本机诊断' : '本机已连接') :
            file ? '离线模式' : issue ? '连接中断' : '正在连接');
        el('connection').dataset.tone = state ? (diag || status === 'error' ? 'danger' : 'cyan') : 'muted';
        el('refresh').hidden = file;
        el('connection').title = state ? (serviceNames[status] || status) + ' · 同步于 ' + connectedAt.toLocaleTimeString() : '连接说明';
        const offline = !state && view !== 'replay';
        for (const id of Object.keys(views)) el(id).hidden = offline || id !== view;
        el('offline').hidden = !offline;
        write('task-bar', taskBar());
        qwenDownload.render(state?.download);
        loading.render(state,view);
        flowMonitor.refresh(view==='runtime' ? state : null);
        if (offline) {
            write('offline', !issue && !file ? html`<p class="empty">正在读取本机状态…</p>` :
                html`<section class="panel connect"><div class="index">${icon('link')}　${file?'离线浏览':'本机连接'}</div>
                <h1>${file ? '启动本机工作台' : '暂时无法读取本机状态'}</h1>
                <p>${issue || '当前直接打开了网页文件。可以离线查看实测数据，使用本机模型请先启动 Studio。'}</p>
                ${onboarding()}<div class="actions">
                ${file ? '' : html`<button class="primary" data-retry>重新连接</button>`}
                <button data-capacity aria-haspopup="dialog">下载前评估</button>
                <a class="button" href="#replay">查看实测回放 ${icon('arrow')}</a></div></section>`);
        } else views[view].render(state);
    }

    async function request(endpoint, options) {
        const response = await fetch(api + endpoint, {cache:'no-store', ...options});
        if ([401,403].includes(response.status)) throw Error('请在最初打开 Studio 的浏览器中访问，或重启管理端获取新的专用链接。');
        const data = await response.json().catch(() => null);
        if (!response.ok || !data) throw Error(data?.error?.message || `管理端未响应预期数据（HTTP ${response.status}）。`);
        return data;
    }
    async function download(mode, parent, source, variant) {
        const data = await request('download', {
            method:'POST', headers:{'Content-Type':'application/json', 'X-Studio-CSRF':state.csrf},
            body:JSON.stringify({mode,parent,source,variant}), signal:AbortSignal.timeout(15000)
        });
        if (mode !== 'inspect' && state) {
            poll?.abort();
            poll = null;
            state.download = data;
            paint();
            schedule();
        }
        return data;
    }
    function schedule() {
        clearTimeout(timer);
        if (!file && (state || connectedAt)) {
            const active = busy() || state?.requests.length || qwenDownload.active(state?.download);
            timer = setTimeout(sync, !state || document.hidden ? 5000 : active ? 500 : 2400);
        }
    }
    async function sync() {
        if (file || poll || posting) return;
        const controller = new AbortController();
        poll = controller;
        const timeout = setTimeout(() => controller.abort(), 10000);
        try {
            const next = await request('state', {signal:controller.signal});
            if (controller !== poll) return;
            if (next.version !== 1 || !next.capabilities || !next.service) throw Error('管理接口版本不匹配，请使用随附的 Studio。');
            state = next;
            runtime.observe(next);
            if (lastAction && next.task?.id === lastAction.task_id && next.task.action === 'pick_weights' && next.task.status !== 'running') {
                if (lastAction.onPick) lastAction.onPick(next.task);
                else if (next.task.result?.weights) deploy.picked(next.task.result.weights);
            }
            issue = '';
            connectedAt = new Date();
        } catch (error) {
            if (controller !== poll) return;
            if (state) el('modal').close();
            state = null;
            issue = error.name === 'AbortError' ? '管理端响应超时。' : error.name === 'TypeError' ? '请检查本机管理端是否仍在运行。' : error.message;
        } finally {
            clearTimeout(timeout);
            if (controller === poll) poll = null;
        }
        schedule();
        paint();
        if (lastAction && state?.task?.id === lastAction.task_id && state.task.status !== 'running') {
            lastAction = null;
            if (view === 'runtime' && state.task.action === 'chat') return;
            if (state.task.status === 'done' && state.task.action === 'start' && view === 'deploy') location.hash = 'runtime';
            const small = matchMedia('(max-width: 950px)').matches;
            if (state.task.status === 'error' || state.task.result?.notes || (!small && view === 'deploy' && state.task.action === 'plan')) {
                window.scrollTo(0,0);
            } else if (small) {
                const target = {plan:state.plan?.prefill_helper ? 'forecast' :
                    state.codec_baseline || inference.priced(state.config) ? 'next-step' : 'forecast',
                    trial_plan:'experiment',trial:'evidence',activate:'policy',rollback:'policy'}[state.task.action];
                if (target) el(target)?.scrollIntoView({block:'start'});
            }
        }
    }
    async function act(action, args = {}, onPick) {
        if (!state || posting || (busy() && action !== 'cancel')) return;
        posting = action;
        poll?.abort();
        poll = null;
        notice('');
        paint();
        try {
            lastAction = await request('action', {
                method:'POST', headers:{'Content-Type':'application/json', 'X-Studio-CSRF':state.csrf},
                body:JSON.stringify({action, ...args}), signal:AbortSignal.timeout(15000)
            });
            if (action === 'chat') runtime.sent(lastAction.task_id,args.text);
            if (onPick) lastAction.onPick = onPick;
        } catch (error) {
            const message = error.name === 'TimeoutError' ? '提交超时，请刷新任务状态后再操作。' : error.message;
            if (onPick) onPick({status:'error',message});
            else notice(message);
        } finally {
            posting = null;
            await sync();
        }
    }

    document.querySelector('.skip').onclick = event => {
        event.preventDefault();
        el('main').focus();
    };
    const palettes = [
        ['default', '逆熵 · 荧光黄'],
        ['paper', '纸白 · 朱砂', 'light'], ['ice', '墨夜 · 冰蓝', 'dark'],
        ['cobalt', '雾白 · 群青', 'light'], ['plum', '暮色 · 紫罗兰', 'dark'],
        ['wine', '霜灰 · 酒红', 'light'], ['amber', '炭黑 · 琥珀', 'dark']
    ];
    const paletteByMode = {light:'default', dark:'default'};
    let mode = 'dark';
    try {
        if (localStorage.getItem('ae-studio-theme') === 'light') mode = 'light';
        for (const key of Object.keys(paletteByMode)) {
            const saved = localStorage.getItem('ae-studio-palette-' + key);
            if (palettes.some(([id,,kind]) => id === saved && kind === key)) paletteByMode[key] = saved;
        }
    } catch { /* File preview may have storage disabled. */ }
    function theme(next, id = paletteByMode[next]) {
        const dark = next === 'dark';
        const root = document.documentElement;
        const changed = mode !== next || paletteByMode[next] !== id;
        mode = next;
        paletteByMode[mode] = id;
        root.dataset.theme = mode;
        if (id === 'default') delete root.dataset.palette;
        else root.dataset.palette = id;
        const button = el('theme');
        button.title = dark ? '切换浅色模式' : '切换深色模式';
        button.setAttribute('aria-label',button.title);
        write('theme',icon(dark ? 'sun' : 'moon'));
        if (!changed) return;
        if (el('ov-field')) drawOrbit(el('ov-field'));
        try {
            localStorage.setItem('ae-studio-theme', mode);
            localStorage.setItem('ae-studio-palette-' + mode, id);
        } catch { /* This page only. */ }
    }
    theme(mode);
    el('theme').hidden = el('palette').hidden = false;
    el('theme').onclick = () => theme(mode === 'dark' ? 'light' : 'dark');
    el('palette').onclick = () => {
        modal('工作台配色', html`<div id="palette-options">${palettes.map(([id, name, kind]) => html`
            <button data-palette="${id}" data-mode="${kind || mode}" aria-pressed="${id === paletteByMode[mode]}">
                ${name} ${id === paletteByMode[mode] ? icon('check') : ''}
            </button>`)}
        </div><p>浅色和深色分别记住上次选择。</p>`);
        const options = el('palette-options');
        options.querySelector('[aria-pressed=true]').focus();
        options.onclick = event => {
            const choice = event.target.closest('button');
            if (!choice) return;
            theme(choice.dataset.mode, choice.dataset.palette);
            el('modal').close();
        };
    };
    el('connection').onclick = diagnostics;
    el('help').onclick = help;
    el('refresh').onclick = sync;
    window.addEventListener('hashchange', route);
    document.addEventListener('visibilitychange', () => { if (!document.hidden) sync(); });
    document.addEventListener('click', event => {
        const button = event.target.closest('button');
        if (!button) return;
        if (button.hasAttribute('data-dismiss')) notice('');
        if (button.hasAttribute('data-diag')) diagnostics();
        if (button.hasAttribute('data-retry')) sync();
        if (button.hasAttribute('data-capacity')) models.open(state?.config,state);
        if (button.hasAttribute('data-qwen')) qwenDownload.open(button.dataset.qwen || undefined);
        if (button.hasAttribute('data-clear-task')) {
            dismissed = state?.task?.id;
            write('task-bar','');
        }
        if (button.dataset.segment) deploy.cutAction(button.dataset.segment);
        if (button.dataset.cancel) act('cancel', {id:button.dataset.cancel});
    });
    document.addEventListener('keydown', event => {
        if (document.querySelector('dialog[open]') || event.isComposing) return;
        if (event.altKey && /^[0-4]$/.test(event.key)) {
            event.preventDefault();
            location.hash = Object.keys(views)[Number(event.key)];
        }
        if (event.altKey && event.code === 'KeyL' && view === 'deploy' && state) {
            event.preventDefault();
            el('open-library')?.click();
        }
        if (event.key === '?' && !event.target.matches('input, textarea, select')) help();
    });
    return {start:() => { route(); sync(); }, get state() { return state; }, act, busy, paint, download};
})();
app.start();
