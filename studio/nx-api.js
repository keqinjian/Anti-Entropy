'use strict';

// Render only public connection metadata. A managed key travels directly to the clipboard.
const nxApi = (() => {
    const tabs = ['接入 DSH', '思考等级', '验证请求', '其他客户端'];
    let step, confirm, pending = false, watching;
    const button = (action, label, disabled = false, cls = '') =>
        html`<button class="b sm ${cls}" data-key-action="${action}" ${attr('disabled', pending || disabled)}>${label}</button>`;
    const copy = (value, label) => value ? html`<button class="b sm" data-copy="${value}" aria-label="${label}">${ic('copy')} ${label}</button>` : '';

    function credential(mode, stopped) {
        if (window.nxDemo?.active) return html`<span>演示数据 · 请在本机服务中创建密钥</span>`;
        if (mode === 'external') return html`<span>使用启动 Studio 时设置的 <code>AE_API_KEY</code></span>`;
        if (mode === 'temporary') return html`<span>临时 · 创建后保存在本机，${stopped ? '下次启动使用' : '立即生效'}</span>
            ${button('create', nx.busy() ? '任务中' : '创建密钥', nx.busy(), 'pri')}`;
        const unavailable = mode === 'unavailable';
        return html`<span class="${unavailable ? 'err' : ''}">${unavailable ? '无法读取，需重置或撤销' : '本机保存 · 重启后沿用'}</span>
            <div class="row">${button('manage','管理', false, 'ghost')}
            ${unavailable ? '' : button('copy', html`${ic('copy')} 复制密钥`)}</div>`;
    }
    function manage(stopped) {
        if (!confirm) return '';
        const blocked = !stopped || nx.busy();
        if (blocked) return html`<div>请先结束工作台任务并「停止服务」。仅卸载模型会保留原密钥。</div>`;
        if (confirm === 'manage') return html`<div class="row">更改密钥后需同步更新客户端。
            ${button('rotate','重置密钥')}${button('revoke','撤销密钥', false, 'dan')}</div>`;
        const rotate = confirm === 'rotate';
        return html`<div class="row"><span>${rotate ? '旧密钥将失效，需重新复制新密钥。' : '删除本机密钥，下次启动改用临时凭据。'}</span>
            ${button('cancel','取消')}${button('commit', rotate ? '确认重置' : '确认撤销', false, 'dan')}</div>`;
    }
    function guide(s, url, model) {
        const svc = s.service, caps = svc.capabilities || {};
        const levels = caps.reasoning_efforts || [];
        const context = caps.context_length || svc.config?.context;
        const limit = caps.max_tokens || svc.config?.max_tokens;
        if (step === 0) return html`
            <p>打开 DeepSeek Harness 的「设置 → 模型 → 添加模型提供商 → 自定义模型 API」。</p>
            <p>Provider ID 可填 <code>anti-entropy</code>。协议选 <b>OpenAI Chat Completions</b>，填入上方地址和密钥。</p>
            <p>点「获取可用模型」，勾选模型后「更新列表」。也可以手填上方模型 ID。接着按「02 思考等级」配置各档。</p>
            ${context && context < 8192 ? html`<p class="note warn">DSH 会预留上下文，建议在部署时设为至少 8192 token。</p>` : ''}`;
        if (step === 1) {
            if (!levels.length) return '启动模型后，按服务实际支持的思考等级配置。';
            const map = Object.fromEntries(levels.map(level => [level, level]));
            return html`<p>展开 DSH 的「模型选项」，开启「推理等级」。将默认行调整为以下各档，左右两栏填相同的值，然后保存。</p>
                <div class="row api-levels">${levels.map(level => html`<code>${level} → ${level}</code>`)}</div>
                <p class="note">关闭思考也要填 <code>off</code>，右栏留空会省略参数。${(caps.model_id || model || '').includes('flash-next') ? 'Flash Next 的 high 和 xhigh 使用相同指令。' : ''}</p>
                <details class="fold"><summary>手动编辑 DSH 配置</summary>
                在 <code>cordis.patch.yml</code> 对应的模型条目下合并此字段，按所在层级缩进。
                ${copy('reasoningEfforts: ' + JSON.stringify(map), '复制 YAML 字段')}</details>`;
        }
        if (step === 2) {
            const incoming = (s.recent || []).filter(r => !watching?.seen.has(r.id));
            const record = incoming[0];
            const seen = record && svc.incarnation === watching?.service;
            return html`<p>在 DSH 新建聊天，选择刚保存的模型与思考等级，发一条短消息。这里会显示进入本步后，本机服务最近完成的一笔请求。</p>
                <div class="api-receipt" role="status">${seen
                    ? html`${incoming.length > 1 ? incoming.length + ' 笔新请求 · 最新 ' : ''}${fmt.short(record.id)} · <b>${L.endings[record.reason] || record.reason}</b> 等级 ${record.reasoning_effort || '—'} · 思考 ${fmt.num(record.reasoning_tokens)} · 输出 ${fmt.num(record.output_tokens)} token`
                    : svc.status !== 'ok' ? '请先启动服务并恢复接单。' : s.requests?.length ? '正在生成…' : '等待新请求…'}</div>
                <p class="note">这里汇总所有客户端，请按请求 ID 核对。没有记录时请检查端口和密钥。</p>`;
        }
        const values = {base_url:url, model};
        return html`<p>选择 OpenAI 兼容提供商。Base URL 和模型 ID 见上方，API Key 单独填写。</p>
            <p><code>POST /v1/chat/completions</code> 使用 <code>reasoning_effort</code>。<br>
            <code>POST /v1/responses</code> 使用 <code>reasoning.effort</code>。</p>
            <div class="row">${url && model ? copy(JSON.stringify(values, null, 2), '复制连接参数') : ''}
                ${context ? html`<span class="muted">上下文 ${fmt.num(context)} · 默认输出上限 ${fmt.num(limit)} token</span>` : ''}</div>`;
    }
    function refresh(s) {
        if (!$('api-client')) return;
        $('api-steps').hidden = !s;
        if (!s) {
            write('api-result', '');
            return write('api-connection', '连接中断，正在等待本机工作台。');
        }
        const svc = s.service, mode = s.capabilities.api_key;
        const stopped = svc.status === 'stopped' || (svc.status === 'error' && !svc.config);
        const url = svc.port && !stopped ? `http://127.0.0.1:${svc.port}/v1` : '';
        const model = !stopped && svc.model;
        if (mode !== 'managed' && mode !== 'unavailable') confirm = '';
        if (step === 2 && watching?.service !== svc.incarnation) observe(s);
        write('api-connection', html`<div class="row between">
            <span class="tag" data-tone="${L.serviceTone[svc.status]}"><i class="led"></i>${L.service[svc.status] || svc.status}</span>
            <span class="small muted">${stopped ? '可提前准备密钥，启动后复制地址与模型 ID。' :
                svc.config?.port ? '固定端口 · 仅本机' : '自动端口重启后可能变化，可在「部署」中固定。'}</span></div>
            <div class="api-fields">
                <div><b>API 地址</b><code>${url || '等待服务启动'}</code>${copy(url,'复制地址')}</div>
                <div><b>模型 ID</b><code>${model || '等待模型就绪'}</code>${copy(model,'复制模型')}</div>
                <div><b>API Key</b>${credential(mode, stopped)}</div>
            </div>${manage(stopped)}`);
        write('api-steps', html`<div class="seg" role="group" aria-label="接入指南">${tabs.map((name,i) => html`<button data-guide="${i}" aria-pressed="${i === step}">${i < 3 ? `0${i+1}　` : ''}${name}</button>`)}</div>
            <section class="api-guide">${guide(s, url, model)}</section>`);
    }
    function observe(s) {
        watching = {seen:new Set(s.recent?.map(r => r.id)), service:s.service.incarnation};
    }
    async function changeKey(action) {
        if (pending || !nx.state) return;
        if (action === 'commit') action = confirm;
        else if (['manage','cancel','rotate','revoke'].includes(action)) {
            confirm = action === 'cancel' || action === confirm ? '' : action;
            return refresh(nx.state);
        }
        const result = $('api-result');
        pending = true;
        confirm = '';
        write(result, '处理中…');
        refresh(nx.state);
        try {
            const reply = await nx.apiKey(action);
            if (action === 'copy') {
                if (!result.isConnected || !$('nx-modal').open) return;
                try { await navigator.clipboard.writeText(reply.key); }
                catch { throw Error('无法复制密钥，请允许此页面写入剪贴板后重试。'); }
            }
            write(result, html`<span class="ok">${{create:'已创建，请复制密钥到客户端。', copy:'密钥已复制。', rotate:'已重置，请更新客户端密钥。', revoke:'已撤销本机密钥。'}[action]}</span>`);
        } catch (error) {
            write(result, html`<span class="err">${error.message}</span>`);
        } finally {
            pending = false;
            refresh(nx.state);
        }
    }
    function open() {
        step = 0; confirm = ''; watching = null;
        nx.modal({title:'API 接入与密钥', sec:'CLIENT', wide:true, body:html`
            <div id="api-client"><div id="api-connection"></div><div id="api-result" class="small" role="status"></div>
                <div id="api-steps"></div></div>`, actions:[{label:'完成'}]});
        $('api-client').onclick = event => {
            const b = event.target.closest('button');
            if (!b || !nx.state) return;
            write('api-result', '');
            if (b.dataset.keyAction) return changeKey(b.dataset.keyAction);
            if (b.dataset.guide != null) {
                step = Number(b.dataset.guide);
                if (step === 2) observe(nx.state);
                refresh(nx.state);
                $('api-client').querySelector('[aria-pressed=true]').focus({preventScroll:true});
            }
        };
        refresh(nx.state);
    }
    return {open, refresh};
})();
