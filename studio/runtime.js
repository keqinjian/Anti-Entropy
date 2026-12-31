'use strict';

const runtime = (() => {
    const phases = {queued:'排队', paused:'已暂停', waiting_kv:'等待 KV', cancelling:'正在取消'};
    const endings = {stop:'完成', length:'达到上限', cancelled:'已取消', canceled:'已取消', error:'失败', tool_calls:'工具调用'};
    const messages = [];
    const efforts = {off:'关闭', low:'低', high:'高', xhigh:'极高'};
    const budgets = {off:512, low:2048, high:4096, xhigh:8192};
    const greedy = {temperature:0, top_k:0, top_p:1, seed:42};
    const encoder = new TextEncoder(), actionLimit = 2 * 1024 * 1024;
    let selectedId, serviceKey, exchange, limitEdited, sampling, pinned;
    let documentNotice = '';

    function changeDocument(text, size) {
        documentNotice = text ? (pinned ? '材料已更换。' : '') : '材料已移除。';
        if (exchange || messages.length) documentNotice += '旧话题已清空。';
        clearTopic();
        pinned = text ? {text, prefix:`材料：\n${text}\n\n问题：\n`, size} : null;
        app.paint();
        el('prompt').focus();
    }

    function configureDocument() {
        modal(pinned ? '查看或更换材料' : '固定材料',html`<form id="document-form" autocomplete="off">
            <div class="row">
                <button type="button" id="pick-document">${icon('upload')} 选择 UTF-8 文件</button>
                <input id="document-file" type="file" hidden accept="text/*,.txt,.md,.markdown,.json,.csv,.py,.js,.ts,.jsx,.tsx,.cpp,.h,.hpp,.c,.cs,.rs,.go,.java,.sql,.yaml,.toml,.log">
                <small id="document-size"></small>
            </div>
            <textarea id="document-text" rows="9" aria-label="材料正文" spellcheck="false" autocapitalize="off"
                placeholder="粘贴文本、Markdown 或代码，也可以选择本机文件"></textarea>
            <p id="document-status" role="status"></p>
            <div class="actions">
                <button type="button" id="cancel-document">取消</button>
                <button type="submit" class="primary" id="apply-document">${pinned ? '更换并开始新话题' : '固定材料'}</button>
            </div>
        </form>`);
        const dialog = el('modal'), form = el('document-form'), fileInput = el('document-file');
        const area = el('document-text'), apply = el('apply-document');
        const hint = '只随提问发送正文。刷新或卸载后清除。' + (exchange ? '固定后会清空旧话题。' : '');
        let size;
        function inspect(error = '') {
            const text = area.value;
            size = encoder.encode(text).byteLength;
            if (!error && size >= actionLimit) error = '完整请求最多 2 MiB，请缩短材料。';
            if (!error && text.includes('\0')) error = '请选择 UTF-8 文本文件。';
            put('document-size',size ? memory(size) : '完整请求 ≤ 2 MiB');
            put('document-status',error || hint);
            el('document-status').classList.toggle('warning',!!error);
            apply.disabled = !!error || !text.trim() || text === pinned?.text;
        }
        fileInput.value = '';
        area.readOnly = false;
        area.value = pinned?.text || '';
        area.oninput = () => inspect();
        el('pick-document').onclick = () => fileInput.click();
        fileInput.onchange = async () => {
            const file = fileInput.files[0];
            if (!file) return;
            if (file.size >= actionLimit) {
                area.readOnly = false;
                fileInput.value = '';
                inspect('文件过大，完整请求最多 2 MiB。');
                return;
            }
            apply.disabled = area.readOnly = true;
            let text;
            try {
                text = new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer());
            } catch { text = ''; }
            if (!dialog.open || !form.isConnected || fileInput.files[0] !== file) return;
            fileInput.value = '';
            area.readOnly = false;
            if (!text?.trim() || text.includes('\0')) { inspect('请选用非空的 UTF-8 文本文件。'); return; }
            area.value = text;
            inspect();
        };
        dialog.addEventListener('close',() => {
            if (form.isConnected && !dialog.open) write('dialog-body','');
        },{once:true});
        el('cancel-document').onclick = () => dialog.close();
        form.onsubmit = event => {
            event.preventDefault();
            if (apply.disabled) return;
            dialog.close();
            changeDocument(area.value,size);
        };
        inspect();
        area.focus();
    }

    function configureSampling() {
        const plan = app.state.service.plan;
        const rt = plan?.flash_draft_bytes > 0;
        modal('采样设置',html`<form id="sampling-form" autocomplete="off">
            <div class="fields draft-fields">
                <label>温度<input id="temperature" name="temperature" type="number" min="0" max="2" step="any" inputmode="decimal" required>
                    <small>0–2，越高越随机</small></label>
                <label>Top K<input id="top-k" name="top_k" type="number" min="0" max="4294967295" inputmode="numeric" required>
                    <small>保留前 K 个，0 不限</small></label>
                <label>Top P<input id="top-p" name="top_p" type="number" min="0" max="1" step="any" inputmode="decimal" required>
                    <small>累计概率，0 &lt; P ≤ 1</small></label>
                <label>随机种子<input id="seed" name="seed" type="number" min="0" max="4294967295" inputmode="numeric" required>
                    <small>0–4,294,967,295</small></label>
            </div>
            <p id="sampling-mode" role="status"></p>
            <div class="actions">
                <button type="button" id="reset-sampling" class="link">${icon('replay')} 恢复贪心</button>
                <button type="button" id="cancel-sampling">取消</button>
                <button type="submit" id="apply-sampling" class="primary">应用</button>
            </div>
        </form>`);
        const form = el('sampling-form'), fields = form.elements;
        for (const [key,value] of Object.entries(sampling || greedy)) fields[key].value = value;
        function update() {
            fields.top_p.setCustomValidity(fields.top_p.valueAsNumber === 0 ? 'Top P 必须大于 0。' : '');
            const invalid = form.querySelector('input:invalid');
            el('apply-sampling').disabled = !!invalid;
            el('sampling-mode').classList.toggle('warning',!!invalid);
            if (invalid) {
                put('sampling-mode', invalid === fields.temperature ? '温度需在 0 到 2 之间。' :
                    invalid === fields.top_p ? 'Top P 需大于 0 且不超过 1。' : 'Top K 和种子需为 0 到 4,294,967,295 的整数。');
                return;
            }
            if (rt && plan.mtp_max === 2) {
                const greedy = !fields.temperature.valueAsNumber || fields.top_k.valueAsNumber === 1;
                const mode = greedy ? '贪心生成。' : '主模型按概率采样。';
                if (plan.flash_ahead)
                    return put('sampling-mode',mode + '单流可提前验证，满足条件时 RT 最多预测两个词元。');
                return put('sampling-mode',mode + (greedy ? 'RT 最多预测两个词元，由主模型做三行验证。' : 'RT 仅预测一个词元。'));
            }
            put('sampling-mode', fields.temperature.valueAsNumber === 0 ? '温度为 0，按最高概率贪心生成。' :
                fields.top_k.valueAsNumber === 1 ? 'Top K 只保留一个候选，仍为贪心生成。' :
                rt ? '主模型按概率采样，Flash RT 草稿只做预测。' : '按概率采样。可更换种子尝试不同回答。');
        }
        function apply(next) {
            sampling = next;
            el('modal').close();
            app.paint();
        }
        form.oninput = update;
        form.onsubmit = event => {
            event.preventDefault();
            const next = Object.fromEntries(Object.keys(greedy).map(key => [key,fields[key].valueAsNumber]));
            apply(Object.keys(greedy).some(key => next[key] !== greedy[key]) ? next : null);
        };
        el('reset-sampling').onclick = () => apply(null);
        el('cancel-sampling').onclick = () => el('modal').close();
        update();
        fields.temperature.focus();
    }

    function resetMode(id, labels, supported) {
        const options = Object.entries(labels).filter(([key],i) => i === 0 || supported?.includes(key));
        write(id,options.map(([key,label]) => html`<option value="${key}">${label}</option>`));
        el(id).selectedIndex = 0;
        el(id).parentElement.hidden = options.length === 1;
    }

    function clearTopic() {
        answerReader.clear();
        messages.length = 0;
        if (el('prompt').value === exchange?.question) el('prompt').value = '';
        exchange = null;
    }

    // Never adopt a task discovered by polling. The ID comes from this tab's own POST.
    function sent(id, input) {
        documentNotice = '';
        const question = pinned && !messages.length ? input.slice(pinned.prefix.length) : input;
        exchange = {id,input,question,effort:el('reasoning-effort').value,format:el('response-format').value};
    }
    function complete(task) {
        return task?.status === 'done' && task.result?.finish_reason === 'stop' && !!task.result.text?.trim();
    }
    function remember() {
        if (!complete(exchange?.task)) return;
        messages.push({role:'user',content:exchange.input},{role:'assistant',content:exchange.task.result.text});
        if (el('prompt').value === exchange.question) el('prompt').value = '';
    }

    // Observe service changes and the one pending reply even while another page is visible.
    function observe(state) {
        const {service:s,task}=state;
        telemetry.sample(state);
        if (!el('chat')) return;
        // A failed health probe omits the model and incarnation even if it is still loaded.
        const key = [s.model,s.port,s.incarnation,s.plan?.matmul].join(':');
        if (key !== serviceKey && !(s.status === 'error' && s.config)) {
            serviceKey = key;
            if (el('modal').open && (el('sampling-form') || el('document-form'))) el('modal').close();
            pinned = null;
            documentNotice = '';
            sampling = null;
            selectedId = null;
            clearTopic();
            el('continue-chat').checked = false;
            el('prompt').value = '';
            const cap = s.capabilities;
            resetMode('reasoning-effort',efforts,cap?.reasoning_efforts);
            resetMode('response-format',{text:'文本',json_object:'JSON 对象',json_array:'JSON 数组'},cap?.response_formats);
            const limit = el('token-limit');
            limit.max = Math.min(s.config?.max_tokens ?? 128,cap?.max_tokens ?? Infinity);
            limit.value = Math.min(budgets.off,limit.max);
            limitEdited = false;
        }
        if (!exchange || (exchange.task && exchange.task.status !== 'running')) return;
        if (task?.action !== 'chat' || task.id !== exchange.id) {
            exchange.task = {status:'error',message:'未取得本轮完整回复。'};
            return;
        }
        exchange.task = task;
        if (el('continue-chat').checked) remember();
    }

    function init() {
        write('runtime', html`${titlebar('运行与请求', '只管理由此工作台启动的本机服务。', html`<a class="button" href="#deploy">${icon('deploy')} 部署设置</a>`)}
            <div id="service"></div>
            <section class="panel" id="throughput" aria-label="账号实时吞吐与最近一次计时" hidden></section>
            <div id="rt-route"></div>
            <div id="runtime-body" class="columns">
                <div class="stack">
                <section class="panel chat">
                    <div class="row"><h2>发送请求</h2>
                        <div class="actions" id="topic-tools" hidden>
                            <label class="toggle"><input type="checkbox" id="continue-chat" autocomplete="off"
                                aria-describedby="topic-hint">沿用上文</label>
                            <button class="link" id="new-topic" title="清空本页上文，保持多轮模式。引擎缓存不变。">新话题</button>
                        </div>
                    </div>
                    <form id="chat" autocomplete="off">
                        <div class="actions" id="document-bar">
                            <button type="button" class="link" id="pin-document" aria-haspopup="dialog">${icon('upload')} <span id="document-label">固定材料</span></button>
                            <small id="document-info" role="status"></small>
                            <button type="button" class="link" id="remove-document" title="移除材料并清空本页话题" hidden>移除</button>
                        </div>
                        <textarea id="prompt" name="text" aria-label="请求消息" rows="3" required placeholder="输入要发送给本机模型的消息"></textarea>
                        <div class="row" id="send-options">
                            <label class="amount" hidden>思考 <select id="reasoning-effort" aria-describedby="send-limit"></select></label>
                            <label class="amount" hidden>格式 <select id="response-format" aria-describedby="send-limit"></select></label>
                            <button type="button" id="sampling" aria-haspopup="dialog" aria-describedby="sampling-info">${icon('settings')} 采样</button>
                            <div class="row">
                                <label class="amount">输出上限 <input type="number" id="token-limit" min="1" inputmode="numeric" required></label>
                                <button id="send" class="primary" type="submit" title="Ctrl + Enter 发送">${icon('send')} 发送</button>
                            </div>
                        </div>
                        <p id="send-hint"><span id="topic-count">单轮文本</span> · <span id="send-limit" aria-live="polite"></span></p>
                        <p id="sampling-info"></p>
                        <p id="topic-hint"></p>
                    </form>
                    ${answerReader.panel}
                    <div id="turn-usage" class="storage-metrics" aria-label="本轮服务端用量，单位 token" hidden></div>
                </section>
                <div id="runtime-cut-card" hidden></div>
                <div id="service-budget"></div>
                </div>
                <div class="stack">
                    <section class="panel queue">
                        <div class="row"><h2>进行中的请求</h2><small id="queue-count"></small></div>
                        <div id="active-requests"><p class="queue-idle" id="queue-idle">${icon('check')} 当前没有进行中的请求</p></div>
                    </section>
                    <section class="panel history">
                        <div class="row"><h2>最近请求</h2><small>本账号 · 最多 32 条</small><button id="request-view" class="link" hidden></button></div>
                        <div id="request-list"></div><div id="request-detail"></div>
                    </section>
                </div>
            </div>`);
        telemetry.mount();
        el('service').onclick = event => {
            if (event.target.closest('#watch')) return flowMonitor.open();
            const copy = event.target.closest('[data-service-copy]');
            if (copy) return copyText(copy,copy.dataset.serviceCopy,'复制本机 API 地址');
            if (event.target.closest('#api-info')) {
                const external = app.state.capabilities.api_key === 'external';
                const {port,model} = app.state.service;
                modal('接入本机 API', html`<dl class="facts">
                    <dt>API 地址</dt><dd><code>http://127.0.0.1:${port}/v1</code></dd>
                    <dt>模型 ID</dt><dd><code>${model || '等待服务就绪'}</code></dd>
                    <dt>对话接口</dt><dd><code>POST /v1/chat/completions</code></dd>
                    </dl><p>本页只发送文本，不上传图片或调用工具。其他客户端可按模型能力接入。</p>
                    ${app.state.service.plan?.batch_verify ? html`<p>本页一次发送一笔。多个 API 请求同时生成时，引擎可联合验证各路候选。可在请求详情查看实际批次。</p>` : ''}
                    <p>${external ? '请在客户端使用启动 Studio 前提供的凭据。' :
                        '本次使用临时凭据。需要外部接入时，在终端设置 AE_API_KEY，并用 Install.cmd -UseApiKey 重启 Studio。'}</p>`);
                return;
            }
            const action = event.target.closest('[data-service]')?.dataset.service;
            if (!action) return;
            if (action === 'stop') {
                const {status,active,queued,counting} = app.state.service;
                const warning = status === 'unloaded' ? '模型已卸载。停止后将关闭本机 API 地址。' :
                    active || queued || counting ? '停止接单，等在途请求完成后释放模型并关闭本机 API。排空超时可稍后重试。' :
                    '释放模型并关闭本机 API。若要保留地址，可选择「卸载模型」。';
                const key = serviceKey;
                modal('停止本机服务？', html`<p>${warning}</p>`, '停止服务', () => {
                    if (key !== serviceKey) return notice('服务已变化，请核对当前模型后再停止。');
                    app.act('stop');
                });
            } else app.act(action);
        };
        el('continue-chat').onchange = event => {
            if (event.target.checked) remember();
            else clearTopic();
            app.paint();
        };
        el('new-topic').onclick = () => {
            clearTopic();
            app.paint();
            el('prompt').focus();
        };
        el('pin-document').onclick = configureDocument;
        answerReader.mount();
        el('answer-actions').onclick = event => {
            const button = event.target.closest('#copy-answer');
            if (button) copyText(button, el('response').textContent,'复制模型回复');
        };
        el('remove-document').onclick = () => changeDocument(null);
        el('sampling').onclick = configureSampling;
        el('token-limit').oninput = () => { limitEdited = true; };
        el('reasoning-effort').onchange = event => {
            const limit = el('token-limit');
            if (!limitEdited) limit.value = Math.min(budgets[event.target.value],limit.max);
            app.paint();
        };
        el('response-format').onchange = app.paint;
        el('chat').onsubmit = event => {
            event.preventDefault();
            if (el('send').disabled) return;
            const question = el('prompt').value;
            if (!question.trim()) { el('prompt').focus(); return; }
            const text = pinned && !messages.length ? pinned.prefix + question : question;
            const data = {text,max_tokens:el('token-limit').valueAsNumber,...sampling};
            const effort = el('reasoning-effort').value, format = el('response-format').value;
            if (effort !== 'off') data.reasoning_effort = effort;
            if (format !== 'text') data.response_format = format;
            if (app.state.service.incarnation) data.incarnation = app.state.service.incarnation;
            if (el('continue-chat').checked && messages.length) data.history = messages;
            if (encoder.encode(JSON.stringify({action:'chat',...data})).byteLength > actionLimit) {
                notice('完整请求超过 2 MiB，请缩短材料或问题，或开始新话题。');
                return;
            }
            app.act('chat',data);
        };
        el('prompt').onkeydown = event => {
            if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && !event.isComposing) {
                event.preventDefault();
                el('chat').requestSubmit();
            }
        };
        el('request-detail').onclick = e => {
            if (e.target.closest('#inspect-run')) requestScope.open(app.state.recent,el('request-detail').dataset.id,endings);
        };
        el('request-view').onclick = () => {
            flight.toggle();
            history(app.state.recent);
        };
        el('request-list').onclick = event => {
            const row = event.target.closest('[data-id]');
            if (row) {
                selectedId = row.dataset.id;
                history(app.state.recent);
            }
        };
    }

    function service(state) {
        const {service:s} = state, status = s.status;
        const running = status === 'ok', draining = status === 'draining', unloaded = status === 'unloaded';
        const noProcess = status === 'stopped' || (status === 'error' && !s.config);
        const pending = s.active || s.queued || s.counting || state.requests.length;
        const control = (action,name,css = '',locked = false) => html`<button class="${css}" data-service="${action}" id="ctl-${action}" ${disabled(app.busy() || locked)}>${name}</button>`;
        const info = {
            ok:state.task?.action === 'chat' && state.task.status === 'running' ? '等待本轮回复完成，或取消请求后再卸载。' :
                pending ? '先排空请求再卸载，避免中断生成。' : '排空会暂停接单。卸载释放模型并保留 API 地址，停止服务会关闭地址。',
            draining: pending ? '暂停接收新请求，等候在途请求结束。' : '已排空，可以卸载模型或恢复接单。',
            unloaded:s.restart_required ? '方案已变更。请停止服务，再从部署页重新启动。' : '模型已释放，本机 API 地址保留。重新装载沿用本进程配置。',
            loading:'正在装载模型。', unloading:'正在释放模型资源。',
            error:state.diagnostics.find(d => d.level === 'error')?.message || '暂时无法取得服务状态，请查看本机诊断。'
        };
        const review = deploy.cutCard(state,true);
        el('runtime').classList.toggle('rt-online',!noProcess);
        el('runtime-body').hidden = noProcess || status === 'error';
        el('throughput').hidden = !running && !draining;
        telemetry.render(state,el('throughput').hidden);
        el('runtime-cut-card').hidden = !review || noProcess;
        write('runtime-cut-card',noProcess ? '' : review);
        write('service', noProcess ? telemetry.standby(state,review) :
            html`<section class="panel instance">
                <div class="service-meta">
                    <div><div class="index">${serviceNames[status] || status}${['qwen4-35b-a3b','qwen3.8-flash-next-q8g'].includes(s.plan?.model_id) ?
                        (inference.mixed(s.config) ? ' · 高性能 · 实验' : ' · 日用 · 严格') : ''}</div>
                        <h2>${s.model || models.name(s.plan?.model_id)} ${prefill.badge(s.plan)}</h2></div>
                    ${s.port ? html`<div class="endpoint"><code>http://127.0.0.1:${s.port}/v1</code>
                        <button class="square" data-service-copy="http://127.0.0.1:${s.port}/v1" title="复制 API 地址" aria-label="复制 API 地址">${icon('copy')}</button>
                        <button id="api-info" class="link" aria-haspopup="dialog">${state.capabilities.api_key === 'external' ?
                            '客户端接入' : '临时凭据 · 接入说明'} ${icon('help')}</button></div>` : ''}
                </div>
                <div class="actions">
                    ${['ok','draining'].includes(status) ? html`<button id="watch" aria-haspopup="dialog" title="吞吐曲面与会话状态">观测台 ${icon('read-wide')}</button>` : ''}
                    ${loading.available(state) ? html`<button id="load-details" aria-haspopup="dialog" title="查看模型装载分段与时间">${hasNumber(s.load_trace.serving_ms)?'装载 '+seconds(s.load_trace.serving_ms)+' s':'装载进度'}</button>` : ''}
                    <a href="#deploy" class="button" title="部署设置" aria-label="部署设置">${icon('deploy')}</a>
                    ${running ? control('drain','排空请求') : ''}
                    ${draining ? control('resume','恢复接单') : ''}
                    ${running || draining ? control('unload','卸载模型','',pending) : ''}
                    ${unloaded ? control('load','重新装载','primary',s.restart_required) : ''}
                    ${control('stop','停止服务','danger')}
                </div>
                <p>${info[status]}</p>
            </section>`);
        if (status === 'error' && s.config) return;
        write('service-budget', !el('runtime-body').hidden && s.plan && !unloaded ? html`
            <details class="panel" ${s.plan.flash_duet === false ? 'open' : ''}>
                <summary>服务启动计划 · ${laneLabel(s.plan)} · 计划显存 ${memory(s.plan.vram_bytes)}</summary>
                <dl class="facts plan-facts">${contextFacts(s.plan,s.config)}</dl>
                ${describePlan(s.plan, s.config, state.devices)}${storagePolicy.render(s.plan,null,s.config)}
            </details>` : '');
    }

    // Keep each cancel button mounted while its counters and neighbours change.
    const jobs = new Map();
    function queue(requests) {
        el('queue-idle').hidden = !!requests.length;
        const ids = new Set(requests.map(r => r.id));
        for (const [id,job] of jobs) {
            if (ids.has(id)) continue;
            job.remove();
            jobs.delete(id);
        }
        for (const r of requests) {
            let job = jobs.get(r.id);
            if (!job) {
                job = document.createElement('div');
                job.className = 'job';
                job.id = 'job-' + r.id;
                el('active-requests').append(job);
                jobs.set(r.id,job);
                write(job.id,html`<div class="row"><strong><i></i><span></span></strong>
                    <button class="link" data-cancel="${r.id}" id="cancel-${r.id}">取消请求</button></div>
                    <div class="row rt-job"><code>${r.id}</code><b><span></span> <small></small></b></div>
                    ${meter(0,1)}<p></p>`);
            }
            const generating = r.output_tokens > 0;
            const phase = phases[r.status] || (r.status === 'running' ? generating ? '生成' : '预填' : r.status);
            const done = generating ? r.output_tokens : r.prefilled_tokens;
            const total = generating ? r.max_tokens : r.input_tokens - r.cached_tokens;
            job.dataset.phase = generating ? 'write' : 'read';
            job.querySelector('button').disabled = r.status === 'cancelling';
            job.querySelector('strong span').textContent = `${phase} · ${seconds(r.elapsed_ms)} 秒`;
            job.querySelector('b span').textContent = generating ? decimal(r.decode_tps,1) : number(r.cached_tokens);
            job.querySelector('small').textContent = generating ? 'tok/s' : '缓存命中';
            job.querySelector('.meter i').style.width = pct(done,total) + '%';
            job.querySelector('p').textContent = `${generating ? '已输出' : '新增预填'} ${number(done)} / ${number(total)} token${generating?' · 输出上限':''}`;
        }
    }

    function documentPrefix(r) {
        const marks = r.flash_prefix || {}, doc = r.document_prefix || {};
        if (!(doc.restored_tokens || doc.retained_tokens || doc.relay_bytes ||
            marks.cuts || marks.saved_bytes || marks.restored_bytes)) return '';
        const common = r.history_common_tokens, hit = r.cached_tokens;
        const pending = r.input_tokens - hit, gap = common - hit;
        return html`<section class="document-prefix">
            <div class="row"><strong>同文改问</strong>
                ${doc.restored_tokens > 0 ? html`<small>从第 ${number(doc.restored_tokens)} 个 token 恢复</small>` :
                doc.retained_tokens > 0 ? html`<small>保留至第 ${number(doc.retained_tokens)} 个 token</small>` : ''}
                ${doc.relay_bytes > 0 ? html`<small>辅助卡回传 ${memory(doc.relay_bytes)}</small>` : ''}
                ${marks.cuts > 0 ? html`<small>新增 ${number(marks.cuts)} 个断点</small>` : ''}
                ${marks.saved_bytes > 0 ? html`<small>写入 ${memory(marks.saved_bytes)}</small>` : ''}
                ${marks.restored_bytes > 0 ? html`<small>读回 ${memory(marks.restored_bytes)}</small>` : ''}
            </div>
            ${hit > 0 ? html`<p>复用 <b>${number(hit)}</b> token${pending > 0 ?
                html`，本次还需预填约 <b>${number(pending)}</b> token` : ''}。</p>` : ''}
            ${gap > 0 ? html`<p>开头 ${number(common)} 个 token 相同，${hit > 0 ?
                `其中 ${number(gap)} 个在最近断点后，仍需重算。` : '未命中可用断点，这部分也需重算。'}</p>` : ''}
        </section>`;
    }

    function precisionRows(r) {
        if (!inference.mixed(app.state.service.config)) return '';
        const expert = r.prefill_expert_rows, dense = r.prefill_dense_rows;
        if (inference.flashBoost(app.state.service.config)) {
            if (!hasNumber(expert?.flash_iq)) return html`<dt>Flash 混合预填</dt><dd>引擎未报告分项</dd>`;
            const total=expert.flash_iq+expert.fp32;
            if (!total) return html`<dt>混合预填</dt><dd>本次没有预填行</dd>`;
            return html`<dt title="以各层实际派发的 token 行数累计，非专家条数">IQ 门控与上投影</dt>
                <dd>${number(expert.flash_iq)} / ${number(total)} 行</dd>
                <dt>其中 IQ 下投影</dt><dd>${number(r.flash_iq_down_rows)} 行</dd>
                <dt>全 FP32 专家路径</dt><dd>${number(expert.fp32)} 行</dd>
                ${[['q8_digits','K256 定点'],['q8_block32','K32 定点'],['fp32','FP32']]
                    .filter(([key])=>dense?.[key]).map(([key,label])=>html`<dt title="按实际矩阵行累计，含注意力输入与输出投影，不含草稿与解码">主干投影 · ${label}</dt><dd>${number(dense[key])} 行</dd>`)}`;
        }
        if (!hasNumber(expert?.i8x3) || !hasNumber(dense?.f16))
            return html`<dt>混合预填</dt><dd>引擎未报告分项</dd>`;
        const count = rows => Object.values(rows).reduce((n,v) => n + v,0);
        const total = count(expert), projections = count(dense);
        if (!total && !projections) return html`<dt>混合预填</dt><dd>本次没有预填行</dd>`;
        const fraction = (part, whole) => whole ? number(part) + ' / ' + number(whole) + ' 行' : '无记录';
        return html`${expert.i8x2 ? html`<dt>两段补偿 · 各层合计</dt><dd>${fraction(expert.i8x2,total)}</dd>` : ''}
            <dt>三段补偿 · 各层合计</dt><dd>${fraction(expert.i8x3,total)}</dd>
            ${[['q8_block32','分块 Q8 · 32 列'],['q8_digits','整行 Q8'],['f16x2','双段 FP16'],['f16','FP16'],['fp32','FP32']]
                .filter(([key])=>dense[key]).map(([key,label])=>html`<dt title="各层注意力输出投影按实际路径累计，每行只计一次">输出投影 · ${label}</dt><dd>${fraction(dense[key],projections)}</dd>`)}
            ${total && expert.fp32 === total ? html`<dt>专家计算</dt><dd>本次预填使用 FP32</dd>` : ''}`;
    }

    function demandRows(bins) {
        if (!Array.isArray(bins) || bins.length !== 5) return '';
        const total = bins.reduce((sum, n) => sum + n, 0);
        if (!total) return '';
        const title = ['1–2','3–4','5–8','9–16','17+'].map((label, i) => label + ' 行 · ' + memory(bins[i])).join('\n');
        return html`<dt title="预填窗口在主缓存缺失的原码，含就地计算和后续可回收的权重">冷专家需求</dt>
            <dd title="${title}">${memory(total)} · ${decimal(pct(bins[0]+bins[1],total),1)}% 只用 1–4 行</dd>`;
    }

    function cpuRows(r) {
        const plan = app.state.service.plan;
        if (!plan?.cpu_gate_slots) return '';
        if (![r.cpu_picks,r.cpu_gate_batches,r.cpu_gate_late].every(hasNumber))
            return html`<dt>CPU 协助</dt><dd>引擎未报告计数</dd>`;
        const prefill = r.expert_cpu_rows || 0;
        const pair = plan.codec_policy === 'elastic' && plan.parallel === 2 && plan.batch_decode;
        if (!r.cpu_gate_batches && !prefill && !r.expert_cpu_single && !(pair && r.cpu_picks))
            return html`<dt>CPU 协助</dt><dd>本次未派发任务</dd>`;
        return html`${pair ? html`<dt title="合批时按请求行数分摊">CPU 专家路由</dt><dd>共 ${number(r.cpu_picks)} 次，含预填和生成</dd>` : ''}
            ${prefill ? html`<dt>CPU 预填</dt><dd>${number(r.expert_cpu_prefill)} 组冷专家 · ${number(prefill)} 次路由</dd>` : ''}
            ${r.expert_cpu_single ? html`<dt>CPU 单词元</dt><dd>${number(r.expert_cpu_single)} 次路由</dd>` : ''}
            ${r.expert_cpu_wire_bytes ? html`
            <dt title="输入、门控和上投影、激活与结果的双向逻辑量">${pair ? '预填协作传输' : '协作传输'}</dt><dd>${memory(r.expert_cpu_wire_bytes)} · 不含权重</dd>` : ''}
            ${r.cpu_gate_batches ? html`<dt>CPU 解码</dt><dd>派发 ${number(r.cpu_gate_batches)} 批</dd>
            <dt title="每个专家的门控和上投影合计一对">专家投影</dt><dd>采用 ${number(r.cpu_picks - prefill)} 对 · GPU 补算 ${number(r.cpu_gate_late)} 对</dd>` : ''}
            ${r.expert_down_hits > 0 ? html`<dt title="复用解码时暂存的下投影，少从主存读取一次权重">下投影复用</dt><dd>${number(r.expert_down_hits)} 次</dd>` : ''}`;
    }

    function history(recent) {
        const detail = el('request-detail');
        const opened = detail.querySelector('details[open]');
        const keep = opened || detail.contains(document.activeElement);
        const id = selectedId || (keep && detail.dataset.id);
        const r = recent.find(row => row.id === id) || recent[0];
        if (selectedId && selectedId !== r?.id) selectedId = null;
        const same = detail.dataset.id === r?.id;
        detail.dataset.id = r?.id || '';
        flight.render(recent,r,endings);
        write('request-detail', r ? html`<button id="inspect-run">
                <span>执行剖面</span><span>X-RAY &nbsp;↗</span></button>
            <p><code>${r.id}</code> · ${endings[r.reason] || r.reason}
                ${app.state.service.plan?.replicas?.[r.replica] ? html`<span class="measured-tag">副本 ${'ABC'[r.replica]}</span>` : ''}
                ${app.state.prefill_advice?.request_id === r.id ? html`<span class="measured-tag">分段实测</span>` : ''}</p>
            <div class="storage-metrics request-speed">
                <div title="引擎发出首段内容，可能是思考或工具调用"><small>${r.reasoning_tokens > 0 ? '首段（含思考）' : '首个片段'}</small><strong>${hasNumber(r.first_visible_ms) ? number(r.first_visible_ms)+' ms' : '—'}</strong></div>
                <div><small>预填 · tok/s</small><strong>${decimal(r.prefill_tps,1)}</strong></div>
                <div><small>生成 · tok/s</small><strong>${decimal(r.decode_tps,1)}</strong></div>
            </div>
            ${telemetry.verification(r)}
            ${documentPrefix(r)}
            <details class="xr-facts">
            <summary>全部计数 <small>输入 ${number(r.input_tokens)} · 输出 ${number(r.output_tokens)}</small></summary>
            <dl class="facts">
                <dt>输入 / 命中 / 输出</dt><dd>${number(r.input_tokens)} / ${number(r.cached_tokens)} / ${number(r.output_tokens)}</dd>
                ${r.reasoning_tokens > 0 ? html`<dt>其中思考${efforts[r.reasoning_effort] ? ' · ' + efforts[r.reasoning_effort] : ''}</dt>
                    <dd>${number(r.reasoning_tokens)} token · ${share(r.reasoning_tokens,r.output_tokens)}</dd>` : ''}
                <dt>排队 / 模型首 token</dt><dd>${number(r.queue_ms)} / ${number(r.model_first_ms)} ms</dd>
                <dt>预填 / 生成</dt><dd>${number(r.prompt_ms)} / ${number(r.decode_ms)} ms</dd>
                ${r.ple_read_ms > 0 ? html`<dt title="读表与显卡计算可能重叠，已包含在预填时间中">预填读表 · PLE</dt>
                    <dd>${decimal(r.ple_read_ms,1)} ms · 可与计算重叠</dd>` : ''}
                ${app.state.service.plan?.flash_duet && hasNumber(r.pipelined_tokens) ?
                    html`<dt>其中交错生成</dt><dd>${number(r.pipelined_tokens)} token</dd>` : ''}
                ${r.handoff_bytes > 0 ? html`<dt>跨卡交接</dt><dd>${mib(r.handoff_bytes)} MiB · ${decimal(r.handoff_ms)} ms</dd>` : ''}
                ${r.relay_tokens > 0 ? html`<dt title="只计跨卡流水线覆盖的输入，尾块可能留在主卡">跨卡预填</dt>
                    <dd>${number(r.relay_tokens)} token · ${number(r.prefill_step)} 行分块 · ${seconds(r.relay_ms)} s</dd>` : ''}
                ${prefill.timing(r,app.state.service.plan)}
                ${precisionRows(r)}
                ${cpuRows(r)}
                ${demandRows(r.expert_demand_bytes)}
                ${r.expert_h2d_bytes > 0 ? html`<dt>本次专家上传</dt><dd>${memory(r.expert_h2d_bytes)}</dd>
                    ${hasNumber(r.expert_prefill_bytes) ? html`<dt>其中预填</dt><dd>${memory(r.expert_prefill_bytes)} · ${decimal(pct(r.expert_prefill_bytes,r.expert_h2d_bytes),1)}%</dd>` : ''}` : ''}
                ${r.expert_prefetch_bytes > 0 ? html`<dt>提前上传</dt><dd>${memory(r.expert_prefetch_bytes)} · 已计入上传</dd>` : ''}
                ${r.expert_host_hit_bytes > 0 ? html`<dt>主存专家复用</dt><dd>${memory(r.expert_host_hit_bytes)} · 免读文件，已计入上传</dd>` : ''}
                ${r.expert_panel_bytes > 0 ? html`<dt>整层面板累计</dt><dd>${memory(r.expert_panel_bytes)} · Q6 逻辑量，实际上传计入提前上传</dd>
                    <dt>其中显存复用</dt><dd>${memory(r.expert_panel_reuse_bytes)} · ${share(r.expert_panel_reuse_bytes,r.expert_panel_bytes)}</dd>
                    <dt>原位转回热槽</dt><dd>${memory(r.expert_promoted_bytes)} · 按近期路由保留</dd>` : ''}
                ${r.expert_shadow_bytes > 0 ? html`<dt>临借槽命中</dt><dd>${memory(r.expert_shadow_bytes)} · 免主机读取</dd>` : ''}
                ${r.proposed > 0 ? html`<dt>采纳 / 提议</dt><dd>${number(r.accepted)} / ${number(r.proposed)} token</dd>` : ''}
                ${r.flash_triple?.batches ? html`<dt title="仅统计有两次提议的轮次，首词命中包含两词全中">RT 三行验证</dt>
                    <dd>${number(r.flash_triple.batches)} 轮 · 首词命中 ${number(r.flash_triple.first)} · 两词全中 ${number(r.flash_triple.both)}</dd>` : ''}
                ${r.flash_ahead?.enabled ? html`<dt>提前验证</dt>
                    <dd>尝试 ${number(r.flash_ahead.attempts)} 次 · 复用 ${number(r.flash_ahead.reused)} 次</dd>
                    <dt title="仅统计尝试提前计算时多做的工作，不计入正式提议或用户输出">预判额外开销</dt>
                    <dd>草稿 ${number(r.flash_ahead.drafted)} 步 · 未复用 ${number(r.flash_ahead.wasted_layers)} 层</dd>` : ''}
                ${app.state.service.plan?.batch_verify && hasNumber(r.joint_batches) ? html`<dt>其中联合验证</dt>
                    <dd>${number(r.joint_batches)} 批 · 采纳 ${number(r.joint_accepted)} / ${number(r.joint_proposed)} token</dd>` : ''}
                ${r.lookup_proposed > 0 ? html`<dt>其中原文查找</dt><dd>${number(r.lookup_accepted)} / ${number(r.lookup_proposed)} token · ${number(r.lookup_batches)} 批</dd>` : ''}
                ${r.repaired > 0 ? html`<dt>状态修复</dt><dd>${number(r.repaired)} token</dd>` : ''}
                ${r.replayed > 0 ? html`<dt>回放重算</dt><dd>${number(r.replayed)} token</dd>` : ''}
                ${r.flash_checkpoint ? html`<dt>预填 / 解码让位</dt>
                    <dd>${number(r.flash_checkpoint.prefill_pauses)} / ${number(r.flash_checkpoint.decode_pauses)} 次</dd>
                    <dt>断点写入 / 读回</dt><dd>${memory(r.flash_checkpoint.saved_bytes)} / ${memory(r.flash_checkpoint.restored_bytes)}</dd>
                    <dt>最长等待</dt><dd>${decimal(r.flash_checkpoint.max_wait_ms,1)} ms</dd>` : ''}
            </dl></details>` : '');
        if (same && opened && !opened.isConnected) detail.querySelector('details').open = true;
    }

    function share(count,total) {
        const value = pct(count,total);
        if (count === total) return '100%';
        return value >= 99.95 ? '>99.9%' : decimal(value,1)+'%';
    }

    function usage(result,recent) {
        const row = result?.request_id && recent.find(r => r.id === result.request_id);
        const input = result?.usage?.prompt_tokens ?? row?.input_tokens;
        const cached = result?.usage?.prompt_tokens_details?.cached_tokens ?? row?.cached_tokens;
        const output = result?.usage?.completion_tokens ?? row?.output_tokens;
        const reasoning = result?.usage?.completion_tokens_details?.reasoning_tokens ?? row?.reasoning_tokens;
        const fresh = hasNumber(input) && hasNumber(cached) ? input-cached : null;
        el('turn-usage').hidden = !hasNumber(input) && !hasNumber(output);
        const freshLabel = row?.flash_prefix?.restored_bytes || row?.document_prefix?.restored_tokens ? '需预填' : '新增';
        const fields = [['input','输入',input],['cached','缓存命中',cached],['fresh',freshLabel,fresh],['output','输出',output]];
        write('turn-usage',el('turn-usage').hidden ? '' : fields.map(([key,label,value]) => html`<div>
            <small>${label}</small><strong data-token="${key}">${number(value)}</strong></div>`));
        const rate = hasNumber(row?.decode_tps) ? ` · 生成 ${decimal(row.decode_tps,1)} tok/s` : '';
        return rate + (reasoning > 0 && output > 0 ?
            ` · 思考占输出 ${number(reasoning)} / ${number(output)} token（${share(reasoning,output)}）` : '');
    }

    function answerStatus(answer,active) {
        if (!answer) return '';
        if (answer.status === 'error') return answer.code === 'cancelled' ? '已取消' : answer.message;
        const result = answer.result;
        if (answer.status === 'running') {
            if (phases[active?.status]) return phases[active.status];
            if (!result?.request_id) return '等待服务接收';
            if (!active) return '等待服务回复';
            if (!active.output_tokens) return '正在预填';
            const rate = hasNumber(active.decode_tps) ? ` · ${decimal(active.decode_tps,1)} tok/s` : '';
            return `${result.thinking ? '思考中' : '生成中'} · ${number(active.output_tokens)} / ${number(active.max_tokens)} token${rate}`;
        }
        const reason = result?.finish_reason;
        if (reason === 'length') {
            if (exchange.format !== 'text') return '达到上限，JSON 可能不完整，请增加输出额度';
            return '达到上限，请增加输出额度' + (exchange.effort !== 'off' ? '或调低思考档' : '');
        }
        return endings[reason] || reason || '';
    }

    function render(state) {
        if (!el('chat')) { init(); observe(state); }
        service(state);
        if (el('runtime-body').hidden) return;
        const s = state.service, answer = exchange?.task;
        const locked = app.busy() || s.status !== 'ok';
        const follow = el('continue-chat').checked;
        const full = messages.length > 64;
        el('prompt').disabled = el('token-limit').disabled = !['ok','draining'].includes(s.status);
        el('pin-document').disabled = el('remove-document').disabled = locked;
        el('remove-document').hidden = !pinned;
        el('document-bar').classList.toggle('pinned',!!pinned);
        put('document-label',pinned ? '更换材料' : '固定材料');
        put('document-info',pinned ? '已固定 · ' + memory(pinned.size) : '粘贴或选文件，反复改问');
        el('topic-tools').hidden = !s.incarnation;
        el('continue-chat').disabled = locked;
        el('new-topic').disabled = locked || (!messages.length && !answer);
        const effort = el('reasoning-effort'), format = el('response-format');
        const thinking = effort.value !== 'off', json = format.value !== 'text';
        const compatible = s.capabilities?.json_with_reasoning;
        effort.disabled = locked || (json && !compatible);
        format.disabled = locked || (thinking && !compatible);
        const greedyOnly = s.plan?.flash_draft_bytes > 0 && !s.plan.flash_rt_sampling;
        el('sampling').disabled = locked || greedyOnly;
        el('sampling').classList.toggle('configured',!!sampling);
        const mode = sampling && (!sampling.temperature || sampling.top_k === 1) ? '贪心 · ' : '';
        put('sampling-info',greedyOnly ? '此版本的 Flash RT 仅支持贪心。关闭 RT 草稿后可调整采样。' : sampling ?
            `${mode}温度 ${sampling.temperature} · Top K ${sampling.top_k} · Top P ${sampling.top_p} · 种子 ${sampling.seed}` : '');
        el('send').disabled = locked || full;
        put('topic-count',follow ? '已保留 ' + messages.length/2 + ' 轮' : json ? '单轮 JSON' : '单轮文本');
        const budget = '上限含思考与正文。';
        const hint = json ? (thinking ? budget : '') + (format.value === 'json_array' ? '顶层为数组。' : '顶层为对象。') +
            (!compatible && effort.options.length > 1 ? '切回文本可开启思考。' : '') :
            thinking ? budget + (!compatible && format.options.length > 1 ? 'JSON 需先关闭思考。' : '') :
            'Ctrl + Enter 发送';
        const blocked = s.status === 'draining' ? '恢复接单后即可发送。' :
            s.status === 'unloaded' && s.restart_required ? '请停止服务并重新部署。' : '装载完成后即可发送。';
        put('send-limit',s.status !== 'ok' ? blocked : `最多 ${number(+el('token-limit').max)} token · ${hint}`);
        const topicHint = pinned ? (follow ? '材料只附在首问。新话题保留材料。' : '每次独立附上材料，直接换问题即可。') :
            follow ? '续问附上本页完整问答。新话题只清上文，缓存由引擎管理。取消勾选、刷新或卸载后恢复单轮。' :
            s.incarnation && complete(answer) ? '勾选「沿用上文」可接着本轮提问。' : '';
        put('topic-hint',full ? '一次最多附带 32 轮上文，请开始新话题。' :
            documentNotice + topicHint);
        const result = answer?.result;
        const generating = answer?.status === 'running';
        const active = generating && state.requests.find(r => r.id === result?.request_id);
        const text = result?.thinking ? '思考结束后显示正文。' : result?.text ||
            (generating ? '等待首字…' : answer ? '未收到正文。' : '回复会显示在这里。');
        answerReader.render(exchange?.id,text,exchange?.format,generating,!!result?.text && !result.thinking);
        const counts = usage(generating ? null : result,state.recent);
        const omitted = follow && answer && !generating && !complete(answer);
        const first = hasNumber(result?.first_answer_ms) ? ` · 正文首字 ${number(result.first_answer_ms)} ms` : '';
        put('answer-info',answerStatus(answer,active) + (omitted ? ' · 未加入上文' : '') + first + counts);
        write('answer-actions', generating && result?.request_id ?
            html`<button class="link" id="stop-answer" data-cancel="${result.request_id}" ${disabled(active?.status === 'cancelling')}>停止生成</button>` :
            !generating && result?.text ? html`<button class="link" id="copy-answer">${icon('copy')} 复制回复</button>` : '');
        const counting = s.counting ? ` · 统计输入 ${number(s.counting)}` : '';
        put('queue-count', `运行 ${number(s.active)} · 排队 ${number(s.queued)}` + counting);
        queue(state.requests);
        history(state.recent);
    }
    return {render,sent,observe};
})();
