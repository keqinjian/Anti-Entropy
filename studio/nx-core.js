'use strict';

const $ = id => document.getElementById(id);

// Every value from the local API, reports and model output is plain text, even inside nested templates.
const MARKUP = Symbol('markup');
function esc(value) {
    if (Array.isArray(value)) return value.map(esc).join('');
    if (value?.[MARKUP] != null) return value[MARKUP];
    return String(value ?? '').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
        .replaceAll('"','&quot;').replaceAll("'",'&#39;');
}
function html(strings, ...values) {
    return {[MARKUP]: strings.reduce((s, part, i) => s + part + (i < values.length ? esc(values[i]) : ''), '')};
}
function write(target, content, fresh = false) {
    const node = typeof target === 'string' ? $(target) : target;
    if (!node) return;
    const text = esc(content);
    if (!fresh && node.nxRendered === text) return;
    const focus = node.contains(document.activeElement) && document.activeElement.id;
    node.innerHTML = text;
    node.nxRendered = text;
    if (focus) $(focus)?.focus({preventScroll:true});
}
const ic = name => html`<svg class="ic" aria-hidden="true"><use href="#n-${name}"/></svg>`;
const attr = (name, on) => on ? name : '';

const fmt = (() => {
    const finite = Number.isFinite;
    const num = n => finite(n) ? Math.round(n).toLocaleString('zh-CN') : '—';
    const dec = (n, d = 2) => finite(n) ? n.toFixed(d) : '—';
    function mem(n) {
        if (!finite(n)) return '—';
        if (n >= 2**30) return dec(n / 2**30) + ' GiB';
        if (n >= 2**20) return Number(dec(n / 2**20, 1)) + ' MiB';
        return n >= 1024 ? Number(dec(n / 1024, 1)) + ' KiB' : num(n) + ' B';
    }
    return {
        finite, num, dec, mem,
        gib: n => finite(n) ? dec(n / 2**30) : '—',
        mibGiB: n => finite(n) ? Number(dec(n / 1024)) : '—',
        sec: ms => finite(ms) ? dec(ms / 1000) : '—',
        pct: (n, total) => total > 0 && finite(n) ? Math.min(100, Math.max(0, n / total * 100)) : 0,
        tokens: n => !finite(n) ? '—' : n >= 1024 && n % 1024 === 0 ? num(n / 1024) + 'K' : num(n),
        base: p => p?.split(/[\\/]/).filter(Boolean).pop() || '',
        gpu: d => d?.name?.replace(/^NVIDIA (GeForce )?/, '') || `GPU ${d?.gpu ?? '—'}`,
        clock: (t = new Date()) => t.toTimeString().slice(0, 8),
        short: id => id ? String(id).slice(-8) : '—',
    };
})();

const L = {
    goals: {balanced:'均衡', decode:'连续生成', ttft:'尽快响应', prefill:'长文预填', throughput:'多路吞吐', complete:'尽快完成', replicas:'多副本'},
    goalHelp: {balanced:'兼顾首字、长文与生成速度', decode:'优先提高连续输出速度', ttft:'优先缩短第一条响应的等待',
        prefill:'优先处理大段新增输入', throughput:'优先多路合批', complete:'比较从首问到追问完成的总耗时'},
    service: {stopped:'未启动', loading:'装载中', ok:'运行中', draining:'排空中', unloaded:'已卸载', unloading:'卸载中', error:'异常'},
    serviceEn: {stopped:'STANDBY', loading:'LOADING', ok:'ONLINE', draining:'DRAINING', unloaded:'IDLE', unloading:'UNLOADING', error:'FAULT'},
    serviceTone: {stopped:'muted', loading:'busy', ok:'ok', draining:'warn', unloaded:'muted', unloading:'busy', error:'err'},
    actions: {plan:'预览预算', start:'启动服务', stop:'停止服务', load:'重新装载', unload:'卸载模型', refresh:'探测设备',
        drain:'排空请求', resume:'恢复接单', trial_plan:'预览试验', trial:'运行试验', activate:'应用策略', rollback:'撤回策略',
        learning:'本地学习', chat:'发送请求', cancel:'取消任务', save_config:'保存配置', load_config:'载入配置',
        import_config:'导入偏好', delete_config:'删除配置', pick_weights:'选择权重',
        check_weights:'核对权重', models:'更新模型库', calibrate:'硬件标定', recommend:'比较方案', layout_trial:'分层实测',
        benchmark:'标准跑分', community:'社区经验', kernels:'算子标定', autonomy:'自动调优设置',
        check_update:'检查更新', install_update:'启动更新助手'},
    models: {'qwen4-35b-a3b':'Qwen4 35B A3B', 'ternary-bonsai-2.5-27b':'Bonsai 27B', 'ternary-bonsai-2-2b':'Bonsai 2B',
        'qwen3.8-flash-next-q8g':'Flash Next Q8G'},
    endings: {stop:'完成', length:'达到上限', cancelled:'已取消', canceled:'已取消', error:'失败', tool_calls:'工具调用'},
};
const modelName = id => L.models[id] || id || '';

// Channels in the event strip. Messages stay plain; only the channel column carries the house names.
const CHANNEL = {plan:'PRTS', start:'PRTS', stop:'PRTS', drain:'PRTS', resume:'PRTS', unload:'PRTS', cancel:'PRTS',
    load:'PENGUIN', pick_weights:'PENGUIN', refresh:'AE', trial_plan:'BUNNY-19C', trial:'BUNNY-19C', activate:'BUNNY-19C',
    rollback:'BUNNY-19C', learning:'BUNNY-19C', kernels:'BUNNY-19C', autonomy:'BUNNY-19C',
    save_config:'AE', load_config:'AE', import_config:'AE', delete_config:'AE', chat:'AE'};

const nx = (() => {
    const api = '/api/studio/v1/';
    const file = location.protocol === 'file:';
    const views = {};
    const order = ['overview','deploy','runtime','tuning','archive'];
    const meta = {
        overview:{sec:'SEC.00', title:'总览', en:'OVERVIEW', word:'ANTI-ENTROPY', sub:'逆熵'},
        deploy:{sec:'SEC.01', title:'部署', en:'DEPLOYMENT', word:'PRTS', sub:'SCHEDULER'},
        runtime:{sec:'SEC.02', title:'运行', en:'INFERENCE', word:'RUNTIME', sub:'LIVE'},
        tuning:{sec:'SEC.03', title:'调优', en:'CALIBRATION', word:'BUNNY 19C', sub:'PROJECT'},
        archive:{sec:'SEC.04', title:'档案', en:'ARCHIVE', word:'ARCHIVE', sub:'MEASURED'},
        theme:{sec:'SEC.05', title:'外观', en:'APPEARANCE', word:'PALETTE', sub:'WORKSHOP'},
    };
    // Pages that need no engine state; the appearance page sits outside the rail.
    const local = ['archive', 'theme'], pages = [...order, 'theme'];
    // Anchors from older bookmarks and documents.
    const aliases = {bunny:'tuning', observatory:'tuning', replay:'archive', clock:'archive', flow:'archive'};
    let state = null, issue = '', posting = null, poll = null, timer = null, connectedAt = null;
    let view = 'overview', prev = null, noticeText = '', dismissedTask = null;
    const callbacks = new Map(), downloadRefreshes = new Set();

    const transport = () => window.nxDemo?.active ? nxDemo : null;
    const busy = () => Boolean(posting || state?.task?.status === 'running');

    // ---------- events ----------
    const events = [];
    function log(channel, message, tone = '') {
        if (!message) return;
        const last = events[events.length - 1];
        if (last && last.message === message && last.channel === channel) return;
        events.push({at:new Date(), channel, message, tone});
        if (events.length > 80) events.shift();
        write('nx-term-last', html`<span class="faint">${channel}</span>　${message}`);
        write('nx-log', events.map(e => html`<li data-tone="${e.tone}"><time>${fmt.clock(e.at)}</time><span class="ch">${e.channel}</span><span>${e.message}</span></li>`));
        const list = $('nx-log');
        list.scrollTop = list.scrollHeight;
    }
    function diff(next) {
        if (!prev && next) log('AE', `已连接本机管理端 · ${next.devices.length} 张显卡`, 'ok');
        if (!next) return;
        const t = next.task, pt = prev?.task;
        if (t && t.action !== 'chat') {
            const ch = CHANNEL[t.action] || 'AE';
            if (t.id !== pt?.id) log(ch, `${L.actions[t.action] || t.action} · 开始`);
            const seen = t.id === pt?.id ? pt.events?.length || 0 : 0;
            for (const e of (t.events || []).slice(seen)) log(ch, e.message);
            if (t.status !== 'running' && (t.id !== pt?.id || pt.status === 'running'))
                log(ch, `${L.actions[t.action] || t.action} · ${t.status === 'done' ? '完成' : t.code === 'cancelled' ? '已取消' : '失败：' + t.message}`,
                    t.status === 'done' ? 'ok' : 'err');
        }
        const s = next.service.status, ps = prev?.service.status;
        if (prev && s !== ps) log(s === 'loading' ? 'PENGUIN' : 'PRTS', `服务状态 · ${L.service[s] || s}`, s === 'error' ? 'err' : s === 'ok' ? 'ok' : '');
        const known = new Set((prev?.recent || []).map(r => r.id));
        if (prev) for (const r of next.recent || []) {
            if (known.has(r.id)) continue;
            log('RECEIPT', `请求 ${fmt.short(r.id)} · ${L.endings[r.reason] || r.reason} · 输入 ${fmt.num(r.input_tokens)} · 输出 ${fmt.num(r.output_tokens)}` +
                (fmt.finite(r.decode_tps) ? ` · ${fmt.dec(r.decode_tps, 1)} tok/s` : ''), r.reason === 'error' ? 'err' : '');
        }
        const d = next.download, pd = prev?.download;
        const downloadStatus = {running:'进行中', paused:'已暂停', ready:'已就绪', error:'出错', pausing:'暂停中'};
        if (d && pd && (d.status !== pd.status || d.variant !== pd.variant))
            log('PENGUIN', `${d.label || '模型'} 下载 · ${downloadStatus[d.status] || d.status}`);
        if (d?.custom?.repo && (d.custom.status !== pd?.custom?.status || d.custom.repo !== pd?.custom?.repo) &&
            downloadStatus[d.custom.status])
            log('PENGUIN', `${d.custom.repo} 下载 · ${downloadStatus[d.custom.status]}`);
    }

    // ---------- transport ----------
    async function request(endpoint, options = {}) {
        const demo = transport();
        if (demo) return demo.request(endpoint, options);
        const response = await fetch(api + endpoint, {cache:'no-store', ...options});
        if ([401,403].includes(response.status)) throw Error('请在最初打开 Studio 的浏览器中访问，或重启管理端获取新的入口链接。');
        const data = await response.json().catch(() => null);
        if (!response.ok || !data) throw Error(data?.error?.message || `管理端未响应预期数据（HTTP ${response.status}）。`);
        return data;
    }
    function schedule() {
        clearTimeout(timer);
        if ((file && !transport()) || (document.hidden && !callbacks.size && !busy())) return;
        const active = busy() || state?.requests?.length || ['running','pausing'].includes(state?.download?.status) ||
            ['running','pausing'].includes(state?.download?.custom?.status) || state?.service.status === 'loading';
        timer = setTimeout(sync, !state || document.hidden ? 5000 : active ? 500 : 2400);
    }
    async function sync() {
        if ((file && !transport()) || poll || posting) return;
        const controller = new AbortController(), refreshes = [...downloadRefreshes];
        poll = controller;
        const timeout = setTimeout(() => controller.abort(), 10000);
        try {
            const next = await request('state', {signal:controller.signal});
            if (controller !== poll) return;
            if (next.version !== 1 || !next.capabilities || !next.service) throw Error('管理接口版本不匹配，请使用随附的 Studio。');
            diff(next);
            prev = state = next;
            issue = '';
            connectedAt = new Date();
        } catch (error) {
            if (controller !== poll) return;
            if (state) log('AE', '与本机管理端的连接中断', 'err');
            prev = state = null;
            issue = error.name === 'AbortError' ? '管理端响应超时。' : error.name === 'TypeError' ? '无法连接本机管理端，请确认它仍在运行。' : error.message;
        } finally {
            clearTimeout(timeout);
            if (controller === poll) poll = null;
        }
        try {
            if (state) nxQuick.restore(state);
            for (const def of Object.values(views)) def.observe?.(state);
            const t = state?.task;
            // A lost connection or a second tab can break a chain of actions. Settle
            // it once so reconnecting cannot resume an old preview, trial or launch.
            for (const [id, done] of callbacks) {
                if (id === t?.id && t.status === 'running') continue;
                callbacks.delete(id);
                done(id === t?.id ? t : {status:'error', message:state ? '工作台已有新任务，请重新确认配置。' :
                    '连接中断，已停止后续操作。请重新连接后核对服务状态。'});
            }
            schedule();
            paint();
        } finally {
            for (const done of refreshes) if (downloadRefreshes.delete(done)) done();
        }
    }
    async function act(action, args = {}, done, accepted) {
        if (!state || posting || (busy() && action !== 'cancel')) return null;
        posting = action;
        poll?.abort();
        poll = null;
        notice('');
        paint();
        let id = null;
        try {
            const reply = await request('action', {
                method:'POST', headers:{'Content-Type':'application/json', 'X-Studio-CSRF':state.csrf},
                body:JSON.stringify({action, ...args}), signal:AbortSignal.timeout(15000)
            });
            id = reply.task_id;
            if (done) callbacks.set(id, done);
            accepted?.(id);
        } catch (error) {
            const message = error.name === 'TimeoutError' ? '提交超时，请刷新状态后再操作。' : error.message;
            notice(message);
            log(CHANNEL[action] || 'AE', `${L.actions[action] || action} · 未提交：${message}`, 'err');
            done?.({status:'error', message});
        } finally {
            posting = null;
            await sync();
        }
        return id;
    }
    function refreshDownloadState() {
        return new Promise(resolve => {
            downloadRefreshes.add(resolve);
            // Any poll started before this operation may still report the old
            // Ready/Running state. Discard it and keep controls pending until a
            // fresh snapshot arrives. If act() is posting, its completion already
            // initiates that fresh snapshot without interfering with callbacks.
            if (posting) return;
            poll?.abort();
            poll = null;
            void sync();
        });
    }
    async function downloadRequest(body, timeout = 15000) {
        const readonly = ['inspect','lookup','search'].includes(body.mode);
        try {
            return await request('download', {
                method:'POST', headers:{'Content-Type':'application/json', 'X-Studio-CSRF':state.csrf},
                body:JSON.stringify(body), signal:AbortSignal.timeout(timeout)
            });
        } finally {
            if (!readonly) await refreshDownloadState();
        }
    }
    const download = (mode, parent, source, variant) => downloadRequest({mode, parent, source, variant});
    const modelDownload = (mode, args = {}) => downloadRequest({...args,kind:'custom',mode},
        ['lookup','search'].includes(mode) ? 45000 : 15000);
    async function apiKey(action) {
        const data = await request('api-key', {
            method:'POST', headers:{'Content-Type':'application/json', 'X-Studio-CSRF':state.csrf},
            body:JSON.stringify({action}), signal:AbortSignal.timeout(10000)
        });
        if (action !== 'copy') await sync();
        return data;
    }

    // ---------- chrome ----------
    function notice(message, tone = 'err') {
        noticeText = message || '';
        write('nx-notice', noticeText ? html`<div class="ban" data-tone="${tone}">${ic(tone === 'ok' ? 'check' : 'alert')}<div>${noticeText}</div>
            <button class="nx-iconbtn" data-dismiss-notice aria-label="关闭提示">${ic('close')}</button></div>` : '');
    }
    function taskBar() {
        const t = state?.task;
        if (posting) return html`<div class="ban" data-tone="busy"><i class="spin"></i><div><b>正在提交</b>　${L.actions[posting] || posting}</div></div>`;
        if (!t || t.id === dismissedTask || t.action === 'chat' || (['pick_weights','check_weights','plan','refresh'].includes(t.action) && t.status === 'done')) return '';
        const running = t.status === 'running', failed = t.status === 'error';
        const message = running || failed ? t.message || t.events?.at(-1)?.message :
            t.action === 'install_update' && t.result?.launched ? '请在独立窗口查看下载与校验进度。' :
            t.action === 'check_update' ? (t.result?.available ? `发现新版 v${t.result.latest}` : t.result?.message) : t.result?.notes?.join(' ');
        return html`<div class="ban" data-tone="${running ? 'busy' : failed ? 'err' : 'ok'}">
            ${running ? html`<i class="spin"></i>` : ic(failed ? 'alert' : 'check')}
            <div><b>${L.actions[t.action] || t.action} · ${running ? '进行中' : failed ? (t.code === 'cancelled' ? '已取消' : '失败') : '完成'}</b>${message ? html`　<span class="muted">${message}</span>` : ''}</div>
            ${running && ['trial','layout_trial','benchmark','kernels','calibrate'].includes(t.action) ? html`<button class="b sm dan" data-cancel-task="${t.id}">取消任务</button>` : ''}
            ${t.status === 'done' && t.action === 'check_update' && state.update?.available ? html`<button class="b sm" data-update-info>查看新版</button>` : ''}
            ${running ? '' : html`<button class="nx-iconbtn" data-dismiss-task aria-label="收起">${ic('close')}</button>`}
        </div>`;
    }
    function header() {
        const s = state;
        const link = $('nx-link');
        link.title = transport() && !file ? '退出演练，返回本机工作台' :
            s?.capabilities.update ? '本机连接与诊断 · 检查更新' : '本机连接与诊断';
        const err = s?.diagnostics?.find(d => d.level === 'error' && d.code !== 'cancelled');
        const demo = transport();
        link.dataset.tone = !s ? (issue ? 'err' : file ? 'muted' : 'busy') : err || s.service.status === 'error' ? 'err' : demo ? 'warn' : 'ok';
        write('nx-link-text', !s ? (file ? '离线浏览' : issue ? '连接中断' : '正在连接') :
            demo ? (file ? '演示数据' : '演练 · 返回本机') : err ? '查看诊断' : '本机已连接');
        $('nx-link-text').title = $('nx-link-text').textContent;
        $('nx-refresh').hidden = file && !demo;
        if (!s) { write('nx-meta', ''); return; }
        const vram = s.devices.reduce((n, d) => n + (d.vram_bytes || 0), 0);
        const total = s.capabilities.adapters?.length || 0;
        const limited = total > s.devices.length;
        const inventory = limited ? `CUDA 可见 ${s.devices.length} 张，驱动识别 ${total} 张，查看显卡模块` : '查看显卡与分配';
        write('nx-meta', html`<button type="button" data-gpu-bay title="${inventory}" aria-label="${inventory}" class="${limited ? 'limited' : ''}">GPU<b>${s.devices.length}${limited ? '/' + total : ''}</b></button><span>VRAM<b>${fmt.gib(vram)} GiB</b></span>
            <span>RAM<b>${fmt.gib(s.host.ram_bytes)} GiB</b></span><span>CORES<b>${s.host.physical_cores ?? '—'}</b></span>
            <span>SVC<b>${L.serviceEn[s.service.status] || s.service.status}</b></span>
            <span class="ellipsis">ENGINE<b>${s.capabilities.engine || '未发现'}</b></span>`);
    }
    function offline() {
        return html`<div class="offline"><div class="p">
            <div class="row"><span class="tag" data-tone="${issue ? 'err' : ''}">${file ? 'OFFLINE' : 'LINK LOST'}</span><span class="barcode"></span></div>
            <h2>${file ? '离线浏览' : '暂时无法读取本机状态'}</h2>
            <p class="muted">${issue || '当前直接打开了网页文件。可以查看档案中的实测数据；使用本机模型请先启动管理端。'}</p>
            <div class="steps">
                <div><b>01</b><span>在已构建的源码目录启动管理端，安装版运行 <code>bin\\ae-studio.ps1 -Open</code>。<code>python -B tools/studio_server.py --open</code></span></div>
                <div><b>02</b><span>使用终端输出的一次性入口打开工作台。入口失效时，回到最初打开的浏览器刷新即可。</span></div>
                <div><b>03</b><span>还没准备好显卡或权重？先跟着高亮提示，练习从选模型到发送消息的完整流程。</span></div>
            </div>
            <div class="row">${file ? '' : html`<button class="b pri" data-retry>重新连接</button>`}
                <a class="b pri" href="?demo&amp;lesson#deploy" target="_blank" rel="noopener">免下载演练 ${ic('arrow')}</a>
                <a class="b" href="#archive">查看档案 ${ic('arrow')}</a>
                <a class="b ghost" href="?demo#overview">演示数据</a></div>
        </div></div>`;
    }
    function paint() {
        header();
        write('nx-task', html`${taskBar()}${nxDownload.activity(state?.download)}`);
        const off = !state && !local.includes(view);
        $('v-offline').hidden = !off;
        if (off) write('v-offline', offline());
        for (const id of pages) {
            const node = $('v-' + id), shown = !off && id === view;
            node.hidden = !shown;
            if (!shown) continue;
            const def = views[id];
            if (!node.nxMounted) { def.mount(node); node.nxMounted = true; }
            def.render?.(state);
        }
        if (!state || view !== 'deploy') {
            nxGuide.render(state);
            nxQuick.render(state);
        }
        nxModels.refresh(state);
        nxDownload.render(state);
        if ($('nx-modal').open) {
            renderUpdate();
            nxApi.refresh(state);
        }
        if ($('nx-cmdk').open) drawCommands(true);
    }
    function route() {
        const page = location.hash.slice(1);
        if (nxDemo.lesson && (!page || page === 'overview')) return nxDemo.leave();
        if (page === 'nx-main') return;
        if (aliases[page]) { location.replace('#' + aliases[page]); return; }
        view = pages.includes(page) ? page : 'overview';
        const m = meta[view];
        document.title = `${m.title} · 逆熵 Studio NX`;
        write('nx-sec', m.sec);
        write('nx-title', m.title);
        write('nx-en', m.en);
        write('nx-bgword', html`<small>${m.sub}</small>${m.word}`);
        write('nx-bgnum', m.sec.slice(-2));
        for (const id of ['nx-bgword', 'nx-bgnum']) {
            const node = $(id);
            node.classList.remove('in');
            void node.offsetWidth;
            node.classList.add('in');
        }
        document.querySelectorAll('#nx-nav a').forEach(a => a.hash === '#' + view ? a.setAttribute('aria-current','page') : a.removeAttribute('aria-current'));
        notice('');
        paint();
        window.scrollTo(0, 0);
    }

    // ---------- dialogs ----------
    function modal({title, sec = 'DIALOG', body, actions = [], wide = false}) {
        const dialog = $('nx-modal');
        write('nx-modal-sec', sec);
        write('nx-modal-title', title);
        // A fresh dialog must discard edits and listeners from its previous opening.
        const content = $('nx-modal-body');
        content.onclick = content.onkeydown = null;
        write(content, body, true);
        write('nx-modal-actions', actions.map((a, i) => html`<button class="b ${a.cls || ''}" data-modal-action="${i}">${a.label}</button>`), true);
        dialog.style.width = wide ? 'min(94vw, 820px)' : '';
        $('nx-modal-actions').onclick = event => {
            const button = event.target.closest('[data-modal-action]');
            if (!button) return;
            const action = actions[button.dataset.modalAction];
            if (action.keep !== true) dialog.close();
            action.run?.();
        };
        if (!dialog.open) dialog.showModal();
        content.scrollTop = 0;
        return dialog;
    }
    const confirm = (title, text, label, run, cls = 'pri') =>
        modal({title, sec:'CONFIRM', body:html`<p>${text}</p>`, actions:[{label:'取消'}, {label, cls, run}]});
    $('nx-modal-close').onclick = () => $('nx-modal').close();

    async function copy(text, button) {
        try {
            await navigator.clipboard.writeText(text);
            if (button) {
                const before = button.innerHTML;
                button.innerHTML = esc(ic('check'));
                setTimeout(() => { button.innerHTML = before; }, 1400);
            }
        } catch {
            modal({title:'复制', body:html`<p>选中下方内容复制。</p><textarea readonly rows="4" id="nx-copy">${text}</textarea>`});
            $('nx-copy').select();
        }
    }

    // Only the two explicit user actions below may start an update request.
    const updateTask = action => action === 'check_update' || action === 'install_update';
    let updateError = '';
    function runUpdate(version) {
        if (!state?.capabilities.update || state.capabilities.update_running || busy()) return;
        updateError = '';
        act(version ? 'install_update' : 'check_update', version ? {version} : {}, t => {
            if (t.status === 'error' && !t.id) updateError = t.message;
        });
    }
    function renderUpdate() {
        const box = $('nx-update');
        if (!box) return;
        if (!state) return write(box, issue || '等待本机重新连接。');
        const {update:u, capabilities:c, task:t} = state;
        const current = c.current_version || u?.current;
        const active = posting || (t?.status === 'running' ? t.action : '');
        const waiting = updateTask(active);
        const error = updateError || (updateTask(t?.action) && t.status === 'error' && t.message);
        const launched = c.update_running || (t?.action === 'install_update' && t.status === 'done' && t.result?.launched);
        const ready = c.update && u?.available && u.latest && !waiting && !error && !launched;
        const checked = !!u?.latest || launched;
        const note = waiting ? '' : error ? html`<span class="err">${error}</span>` :
            launched ? html`安装完成后，退出旧版 Studio，在更新窗口按回车启动新版。` :
            ready ? '将打开独立窗口，下载、校验并解压至同级目录。当前服务继续运行，原版保留。' :
            checked ? u.message || '已是最新版本。' : c.update && busy() ? '当前任务结束后可检查更新。' : '';
        write(box, html`<div class="row between">
            <div><span class="lab">当前版本</span><b class="mono">${current ? 'v' + current : '逆熵 Studio'}</b></div>
            ${c.update_running ? html`<span class="tag">助手已打开</span>` : c.update ? html`<button class="b sm" type="button" id="nx-check-update" ${attr('disabled', busy())}>
                ${waiting ? html`<i class="spin"></i> ${active === 'install_update' ? '正在启动助手' : '正在检查'}` :
                    checked && !error ? '重新检查' : '检查更新'}</button>` : ''}
        </div>
        ${ready ? html`<div class="row between nx-new-version">
            <div><span class="lab">新版${u.size_bytes ? ' · ' + fmt.mem(u.size_bytes) : ''}</span><b class="mono">v${u.latest}</b></div>
            <button class="b sm pri" type="button" id="nx-install-update" data-version="${u.latest}" ${attr('disabled', busy())}>${ic('down')} 立即更新</button>
        </div>` : ''}
        ${note ? html`<p class="note">${note}</p>` : ''}`);
    }
    function diagnostics() {
        if (!state) return modal({title:'本机连接', sec:'LINK', body:html`<p>${issue || '尚未连接管理端。'}</p>`});
        const {capabilities:c, task:t} = state;
        const d = state.diagnostics.filter(x => !(updateTask(t?.action) && t.status === 'error' && x.code === t.code && x.message === t.message));
        modal({title:'本机连接与诊断', sec:'DIAGNOSTICS', body:html`
            ${c.current_version || c.update ? html`<section id="nx-update" class="small" aria-live="polite"></section>` : ''}
            <dl class="kv">
            <dt>管理端</dt><dd>${transport() ? '演示数据' : location.origin}</dd>
            <dt>最近同步</dt><dd>${connectedAt?.toLocaleTimeString() || '—'}</dd>
            <dt>引擎</dt><dd>${c.engine || '未发现'}</dd>
            <dt>CUDA</dt><dd>${state.host.cuda || '—'}</dd>
            <dt>服务</dt><dd>${L.service[state.service.status] || state.service.status}</dd>
            <dt>自动调优</dt><dd>${c.bunny ? '可用' : '未启用'}</dd></dl>
            ${d.length ? d.map(x => html`<div class="diag ${x.level}"><b>${x.code}</b>${x.message}</div>`) : html`<p class="note">没有诊断提示。</p>`}
            ${t && !updateTask(t.action) ? html`<div class="divider"></div><p class="lab">最近任务 · ${L.actions[t.action] || t.action}</p>
                <p class="mono small faint">${t.id}</p><p class="small">${t.message}</p>` : ''}`});
        updateError = '';
        renderUpdate();
        if ($('nx-update')) $('nx-update').onclick = e => {
            const button = e.target.closest('button');
            if (button) runUpdate(button.dataset.version);
        };
    }

    // ---------- palette ----------
    const palettes = [
        ['field','工业白','INDUSTRIAL','light',['#e3e3de','#121314','#ffe100']],
        ['exusiai','晨红','SIGNAL RED','light',['#ebe5e0','#1c1516','#e23a3f']],
        ['steel','钢蓝','STEEL','light',['#dfe4ea','#0f1720','#2f54ff']],
        ['dune','沙丘','DUNE','light',['#e6dfd1','#1d1a14','#0e8f84']],
        ['prts','夜航','NIGHT OPS','dark',['#090b0e','#e8edf3','#2ad4ff']],
        ['ae','荧光','ORIGINAL','dark',['#0b0c09','#eef2e4','#e2ff21']],
        ['penguin','物流橙','CARGO','dark',['#100f0e','#f3ede6','#ff7a1a']],
        ['aurora','极光','AURORA','dark',['#0b0a10','#ece9f5','#a98bff']],
    ];
    const palette = () => document.documentElement.dataset.palette || nxTheme.defaultPalette;
    // Custom colours live in localStorage; without a saved set the editor opens instead.
    function setPalette(id) {
        if (id === 'custom') {
            const keys = nxTheme.saved();
            if (!keys) { location.hash = 'theme'; return; }
            nxTheme.apply(keys);
        } else {
            if (!palettes.some(p => p[0] === id)) return;
            nxTheme.clear();
            document.documentElement.dataset.palette = id;
        }
        try { localStorage.setItem('ae-nx-palette', id); } catch { /* This page only. */ }
        paint();
    }
    function choosePalette() {
        const own = nxTheme.saved();
        modal({title:'工作台外观', sec:'PALETTE', body:html`<div class="pal-grid" id="nx-pal">${palettes.map(([id,name,en,mode,c]) => html`
            <button data-pal="${id}" aria-pressed="${id === palette()}">
                <span class="swatch"><i style="background:${c[0]}"></i><i style="background:${c[1]}"></i><i style="background:${c[2]}"></i></span>
                <span>${name}</span><small>${en} · ${mode === 'dark' ? '深色' : '浅色'}</small></button>`)}
                <button data-pal="custom" class="pal-own" aria-pressed="${palette() === 'custom'}">
                ${own ? html`<span class="swatch"><i style="background:${own.bg}"></i><i style="background:${own.ink}"></i><i style="background:${own.accent}"></i></span>`
                    : html`<span class="swatch blank"><i></i></span>`}
                <span>自定义</span><small>${own ? 'CUSTOM · 已保存' : 'CUSTOM · 新建'}</small></button></div>
            <div class="row between" style="margin-top:10px"><span class="note" style="margin:0">8 套预设，另有一套自定义配色。</span>
                <a class="b sm" href="#theme" data-close-modal>${ic('settings')} 配色工坊</a></div>
            <div class="lab" style="margin:18px 0 8px">视觉效果</div>
            <div class="seg" id="nx-fx-seg">${FX.map(([id, name]) => html`<button data-fx="${id}" aria-pressed="${id === fx()}">${name}</button>`)}</div>
            <p class="note">完整：动效、风扇转动、背景装饰全开。精简：静态画面，关闭动画、模糊与装饰层，适合低功耗或远程桌面。选择保存在本浏览器。</p>`});
        $('nx-modal-body').querySelector('[data-close-modal]').onclick = () => $('nx-modal').close();
        $('nx-pal').onclick = event => {
            const b = event.target.closest('[data-pal]');
            if (!b) return;
            if (b.dataset.pal === 'custom' && !nxTheme.saved()) { $('nx-modal').close(); location.hash = 'theme'; return; }
            setPalette(b.dataset.pal);
            $('nx-pal').querySelectorAll('[data-pal]').forEach(x => x.setAttribute('aria-pressed', x === b));
        };
        $('nx-fx-seg').onclick = event => {
            const b = event.target.closest('[data-fx]');
            if (!b) return;
            setFx(b.dataset.fx);
            $('nx-fx-seg').querySelectorAll('[data-fx]').forEach(x => x.setAttribute('aria-pressed', x === b));
        };
    }

    // ---------- effect level ----------
    const FX = [['full', '完整'], ['lite', '精简']];
    const fx = () => document.documentElement.dataset.fx === 'lite' ? 'lite' : 'full';
    function setFx(mode) {
        document.documentElement.dataset.fx = mode === 'lite' ? 'lite' : 'full';
        try { localStorage.setItem('ae-nx-fx', fx()); } catch { /* This page only. */ }
        fxButton();
    }
    function fxButton() {
        const full = fx() === 'full';
        $('nx-fx').setAttribute('aria-pressed', full);
        $('nx-fx').title = `视觉效果：${full ? '完整' : '精简'}（点击切换）`;
        $('nx-fx').setAttribute('aria-label', $('nx-fx').title);
        write('nx-fx-label', full ? '完整' : '精简');
    }

    // ---------- command palette ----------
    let commands = [], cursor = 0;
    function commandList() {
        const go = (id, label) => ({label, hint:meta[id].en, keys:id + meta[id].title, run:() => { location.hash = id; }});
        const list = order.map(id => go(id, '前往 · ' + meta[id].title));
        list[order.indexOf('tuning')].keys += ' observatory benchmark community 观测站 跑分 报告 贡献';
        list.push(
            {label:'模型库 · 选择本地权重', hint:'MODELS', keys:'library gguf 权重 文件夹', run:() => nxModels.open(), off:!state},
            {label:'自动部署', hint:'AUTO', keys:'快速启动 一键', run:() => nxQuick.show('auto'), off:!state},
            {label:'专业部署', hint:'CONFIG', keys:'手动配置 参数', run:() => nxQuick.show('pro'), off:!state},
            {label:'新手引导', hint:'GUIDE', keys:'guide setup tutorial 首次部署', run:nxGuide.begin, off:!state},
            {label:'刷新状态', hint:'SYNC', keys:'refresh sync', run:sync},
            {label:'重新探测设备', hint:'PROBE', keys:'probe gpu device', run:() => act('refresh'), off:!state || busy()},
            {label:'切换配色', hint:'PALETTE', keys:'theme palette color', run:choosePalette},
            {label:'配色工坊 · 自定义配色', hint:'CUSTOM', keys:'custom theme palette color editor 自定义 配色', run:() => { location.hash = 'theme'; }},
            ...FX.map(([id, name]) => ({label:'视觉效果 · ' + name, hint:id.toUpperCase(), keys:'fx effect motion 效果 性能 ' + id, run:() => setFx(id)})),
            ...palettes.map(([id,name]) => ({label:'配色 · ' + name, hint:id.toUpperCase(), keys:'theme ' + id + name, run:() => setPalette(id)})),
            {label:'展开或收起事件记录', hint:'EVENTS', keys:'log terminal event', run:toggleTerm},
            {label:'本机连接与诊断', hint:'DIAG', keys:'diag link', run:diagnostics},
            ...(state?.capabilities.update ? [{label:'检查更新', hint:'UPDATE', keys:'update version 新版 升级 版本',
                run:() => { diagnostics(); runUpdate(); }, off:busy()}] : []),
            {label:transport() ? '退出演示数据' : '进入演示数据', hint:'DEMO', keys:'demo mock',
                run:() => { location.href = (transport() ? location.pathname : '?demo') + location.hash; }},
            {label:'快捷键一览', hint:'KEYS', keys:'help shortcut keyboard 帮助 快捷键', run:help},
            {label:'企鹅物流 · 19C 号件', hint:'DISPATCH', keys:'19c postcard 明信片 企鹅 penguin', run:postcard, hidden:true},
        );
        for (const def of Object.values(views)) for (const c of def.commands?.(state) || []) list.push(c);
        return list;
    }
    const commandKey = c => c && JSON.stringify([c.label, c.hint, c.keys]);
    function matchingCommands() {
        const q = $('nx-cmdk-q').value.trim().toLowerCase();
        return commandList().filter(c => c.hidden ? q.length >= 3 && c.keys.split(' ').some(k => k.startsWith(q))
            : !q || (c.label + ' ' + (c.keys || '')).toLowerCase().includes(q));
    }
    function drawCommands(preserve = false) {
        const input = $('nx-cmdk-q'), list = $('nx-cmdk-list');
        const previous = commandKey(commands[cursor]);
        commands = matchingCommands();
        if (preserve) cursor = previous ? commands.findIndex(c => commandKey(c) === previous) : -1;
        else cursor = commands.length ? Math.min(cursor, commands.length - 1) : -1;
        const before = list.nxRendered;
        write(list, commands.length ? commands.map((c, i) => html`<li id="nx-cmdk-option-${i}" role="option" data-cmd="${i}" aria-selected="${i === cursor}" aria-disabled="${!!c.off}">
            ${c.label}<small>${c.hint || ''}</small></li>`) : html`<li role="option" aria-disabled="true">没有匹配的指令</li>`);
        const selected = list.querySelector('[aria-selected="true"]');
        if (selected) input.setAttribute('aria-activedescendant', selected.id);
        else input.removeAttribute('aria-activedescendant');
        if (!preserve || before !== list.nxRendered) selected?.scrollIntoView({block:'nearest'});
    }
    function openCommands() {
        const dialog = $('nx-cmdk'), input = $('nx-cmdk-q');
        input.value = '';
        cursor = 0;
        if (!dialog.open) dialog.showModal();
        input.setAttribute('aria-expanded', 'true');
        drawCommands();
        input.focus();
    }
    function runCommand(i) {
        const key = commandKey(commands[i]);
        if (!key) return;
        const c = matchingCommands().find(item => commandKey(item) === key);
        // The state may have changed while the dialog was open. Never run a
        // stale command or silently substitute an item at the same index.
        if (!c || c.off) { drawCommands(true); return; }
        $('nx-cmdk').close();
        c.run();
    }
    const resetCommands = () => { cursor = 0; drawCommands(); };
    $('nx-cmdk-q').oninput = event => { if (!event.isComposing) resetCommands(); };
    $('nx-cmdk-q').oncompositionend = resetCommands;
    $('nx-cmdk-q').onkeydown = event => {
        if (event.isComposing || event.keyCode === 229) return;
        if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
            if (commands.length) {
                const forward = event.key === 'ArrowDown';
                cursor = cursor < 0 ? (forward ? 0 : commands.length - 1) :
                    (cursor + (forward ? 1 : -1) + commands.length) % commands.length;
                drawCommands();
                event.preventDefault();
            }
        }
        if (event.key === 'Enter') { runCommand(cursor); event.preventDefault(); }
    };
    $('nx-cmdk-list').onclick = event => {
        const li = event.target.closest('[data-cmd]');
        if (li) runCommand(Number(li.dataset.cmd));
    };
    $('nx-cmdk').onclick = event => { if (event.target === $('nx-cmdk')) $('nx-cmdk').close(); };
    $('nx-cmdk').addEventListener('close', () => {
        if ($('nx-cmdk').open) return;
        const input = $('nx-cmdk-q');
        input.setAttribute('aria-expanded', 'false');
        input.removeAttribute('aria-activedescendant');
    });

    function toggleTerm() {
        const term = $('nx-term'), open = !term.hasAttribute('data-open');
        term.toggleAttribute('data-open', open);
        $('nx-term-toggle').setAttribute('aria-expanded', open);
    }
    function help() {
        const keys = [['Ctrl K', '指令面板：跳转、配色、服务操作'], ['Alt 0–4', '切换总览 / 部署 / 运行 / 调优 / 档案'],
            ['?', '打开这份快捷键一览'], ['Ctrl Enter', '部署页预览预算 · 运行页发送消息'], ['Esc', '关闭对话框或指令面板']];
        modal({title:'快捷键', sec:'KEYMAP', body:html`<dl class="keys">${keys.map(([k, v]) => html`<dt>${k.split(' ').map(x => html`<kbd>${x}</kbd>`)}</dt><dd>${v}</dd>`)}</dl>`});
    }
    function postcard() {
        modal({title:'待取件', sec:'PENGUIN LOGISTICS', body:html`<div class="postcard">
            <div><span class="lab">企鹅物流 · 加急件</span><h3>19C 号件</h3>
                <p><span class="faint">收件人</span>　下一位读到这里的 AI</p>
                <p><span class="faint">取件方式</span></p><code>python tools/tune_demo.py postcard</code></div>
            <div class="pc-side"><div class="stamp"><b>19C</b><small>DISPATCH</small></div><i></i><i></i><i></i></div></div>`});
    }
    function boot() {
        let seen = false;
        try { seen = sessionStorage.getItem('nx-booted') === '1'; sessionStorage.setItem('nx-booted', '1'); } catch { seen = true; }
        if (seen || fx() === 'lite' || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
        const node = $('nx-boot');
        const lines = [['PRTS 调度链路', 'LINK'], ['设备总线', 'SCAN'], ['PENGUIN LOGISTICS', 'STANDBY'], ['B-19C', 'ARMED']];
        write(node, html`<div class="boot-core"><svg viewBox="0 0 44 40" aria-hidden="true"><use href="#n-brand"/></svg>
            <div class="boot-title"><b>ANTI-ENTROPY</b><span>STUDIO NX · REV 0.1</span></div>
            <ol>${lines.map(([k, v], i) => html`<li style="animation-delay:${120 + i * 150}ms"><span>${k}</span><i></i><b>${v}</b></li>`)}</ol>
            <div class="boot-bar"><i></i></div></div>`);
        node.hidden = false;
        const done = () => { node.classList.add('out'); setTimeout(() => { node.hidden = true; }, 420); };
        const timer = setTimeout(done, 1250);
        node.onclick = () => { clearTimeout(timer); done(); };
    }
    // ---------- wiring ----------
    $('nx-link').onclick = () => transport() && !file ? nxDemo.leave() : diagnostics();
    $('nx-cmd').onclick = openCommands;
    $('nx-palette').onclick = choosePalette;
    $('nx-fx').onclick = () => setFx(fx() === 'full' ? 'lite' : 'full');
    fxButton();
    $('nx-refresh').onclick = sync;
    $('nx-meta').onclick = event => {
        if (!event.target.closest('[data-gpu-bay]')) return;
        const show = () => $('ov-bay')?.scrollIntoView({block:'start'});
        if (view === 'overview') return show();
        window.addEventListener('hashchange', show, {once:true});
        location.hash = 'overview';
    };
    $('nx-term-toggle').onclick = toggleTerm;
    window.addEventListener('hashchange', route);
    document.addEventListener('visibilitychange', () => {
        document.documentElement.toggleAttribute('data-suspended', document.hidden);
        if (document.hidden) schedule();
        else sync();
    });
    document.addEventListener('click', event => {
        const b = event.target.closest('button');
        if (!b) return;
        if (b.hasAttribute('data-dismiss-notice')) notice('');
        if (b.hasAttribute('data-retry')) sync();
        if (b.hasAttribute('data-update-info')) diagnostics();
        if (b.hasAttribute('data-dismiss-task')) { dismissedTask = state?.task?.id; paint(); }
        if (b.hasAttribute('data-model-download')) nxDownload.openCustom();
        if (b.dataset.cancelTask) act('cancel', {id:b.dataset.cancelTask});
        if (b.dataset.copy) copy(b.dataset.copy, b);
    });
    document.addEventListener('keydown', event => {
        if (event.isComposing) return;
        if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
            event.preventDefault();
            if (!$('nx-modal').open) openCommands();
            return;
        }
        if (document.querySelector('dialog[open]')) return;
        if (event.altKey && /^[0-4]$/.test(event.key)) { event.preventDefault(); location.hash = order[Number(event.key)]; }
        if (event.key === '?' && !event.target.closest('input, textarea, select, [contenteditable]')) { event.preventDefault(); help(); }
    });
    setInterval(() => { if (!document.hidden) write('nx-clock', fmt.clock()); }, 1000);

    return {
        register:(id, def) => { views[id] = def; },
        start:() => {
            if (transport() && !file) {
                $('nx-link').removeAttribute('aria-haspopup');
                document.documentElement.dataset.simulation = '';
            }
            boot(); route(); sync();
        },
        get state() { return state; },
        get view() { return view; },
        file, act, busy, sync, paint, notice, modal, confirm, copy, log, download, modelDownload, apiKey, palette,
        palettes, setPalette,
    };
})();
