'use strict';

function codeBlock(language, text) {
    return html`<div class="rt-code"><div class="row between"><span>${language}</span>
        <button type="button" class="b sm ghost" data-copy-code>${ic('copy')} 复制代码</button></div>
        <pre data-lang="${language}"><code>${text}</code></pre></div>`;
}

// Plain-text Markdown subset. Every fragment is escaped before any tag is added.
function nxMarkdown(text) {
    // Literal stars in code must survive the following emphasis pass.
    const inline = s => esc(s).replace(/`([^`\n]+)`/g, (_, code) => '<code>' + code.replaceAll('*', '&#42;') + '</code>')
        .replace(/\*\*([^*\n]+)\*\*/g, '<b>$1</b>');
    const lines = String(text || '').replace(/\r\n?/g, '\n').split('\n');
    let out = '', para = [], list = null, quote = [];
    const flush = () => {
        if (para.length) out += '<p>' + para.map(inline).join('<br>') + '</p>';
        if (list) out += `<${list.tag}>` + list.items.map(i => '<li>' + inline(i) + '</li>').join('') + `</${list.tag}>`;
        if (quote.length) out += '<blockquote>' + quote.map(inline).join('<br>') + '</blockquote>';
        para = []; list = null; quote = [];
    };
    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        const fence = line.match(/^\s*(`{3,})\s*([\w+#.-]*)/);
        if (fence) {
            flush();
            const body = [];
            while (++i < lines.length) {
                const close = lines[i].match(/^\s*(`{3,})\s*$/);
                if (close && close[1].length >= fence[1].length) break;
                body.push(lines[i]);
            }
            out += esc(codeBlock(fence[2] || 'text', body.join('\n')));
            continue;
        }
        const head = line.match(/^(#{1,6})\s+(.*)/), ul = line.match(/^\s*[-*+]\s+(.*)/), ol = line.match(/^\s*\d+[.)]\s+(.*)/), bq = line.match(/^>\s?(.*)/);
        if (!line.trim()) { flush(); continue; }
        if (head) { flush(); out += `<${head[1].length <= 2 ? 'h3' : 'h4'}>${inline(head[2])}</${head[1].length <= 2 ? 'h3' : 'h4'}>`; continue; }
        if (ul || ol) {
            const tag = ul ? 'ul' : 'ol';
            if (para.length || quote.length || (list && list.tag !== tag)) flush();
            list ??= {tag, items:[]};
            list.items.push((ul || ol)[1]);
            continue;
        }
        if (bq) { if (para.length || list) flush(); quote.push(bq[1]); continue; }
        if (list && /^\s{2,}/.test(line)) { list.items[list.items.length - 1] += ' ' + line.trim(); continue; }
        if (list || quote.length) flush();
        para.push(line);
    }
    flush();
    return {[MARKUP]: out};
}

nx.register('runtime', (() => {
    const efforts = {off:'关闭', low:'低', high:'高', xhigh:'极高'};
    const budgets = {off:2048, low:2048, high:4096, xhigh:8192};
    const formats = {text:'文本', json_object:'JSON 对象', json_array:'JSON 数组'};
    const greedy = {temperature:0, top_k:0, top_p:1, seed:42};
    const phases = {queued:'排队', paused:'已暂停', waiting_kv:'等待 KV', cancelling:'正在取消'};
    const MILESTONES = [30, 60, 100, 150, 200, 250];
    const encoder = new TextEncoder(), LIMIT = 2 * 1024 * 1024;
    const MAX_TURNS = 32;
    let root, serviceKey = null, sampling = null, pinned = null, limitEdited = false, follow = true;
    let items = [], history = [], exchange = null, editing = null, seen = null, receiptTimer = 0;
    const samples = [];
    const nodes = new Map(), jobs = new Map();

    const complete = t => t?.status === 'done' && t.result?.finish_reason === 'stop' && !!t.result.text?.trim();
    const online = s => ['ok','draining'].includes(s.service.status);
    const noProcess = s => s.service.status === 'stopped' || (s.service.status === 'error' && !s.service.config);

    // ---------- conversation ----------
    const hasTopic = () => items.at(-1)?.type === 'turn';
    function clearTopic(label) {
        history = [];
        if (!hasTopic()) return;
        items.forEach(i => { i.past = true; });
        items.push({type:'sep', label});
    }
    // Each request keeps its own prefix. Replaying a turn never feeds its old answer back to the model.
    function remember(turn) {
        if (!turn.round || !complete(turn.task)) return;
        const next = [...turn.prefix, turn];
        for (const old of history) if (!next.includes(old)) old.past = true;
        // Failed and truncated retries can also refer to a branch we just retired.
        for (const item of items) if (item.prefix?.at(-1)?.past) item.past = true;
        for (const item of next) item.ctx = true;
        history = next;
    }
    function finishEdit() {
        const area = $('rt-prompt');
        const saved = editing;
        area.value = saved?.draft || '';
        editing = null;
        autosize(area);
        if (saved) {
            area.setSelectionRange(saved.start, saved.end, saved.direction);
            area.scrollTop = saved.scrollTop;
        }
    }
    function send(source = editing?.turn, more = false) {
        const s = nx.state, area = root.querySelector('#rt-prompt');
        if (!s || nx.busy() || exchange?.task.status === 'running' || s.service.status !== 'ok' || source?.past) return;
        const prefix = more ? [...source.prefix, source] : source?.prefix || history;
        if (prefix.length > MAX_TURNS) return nx.notice('最多附带 32 轮上文，请开始新话题。');
        const typed = !source || !!editing;
        const question = more ? '从上次中断处继续作答，不要重复已经输出的内容。' : typed ? area.value : source.question;
        if (!question.trim()) { area.focus(); return; }
        const limit = root.querySelector('#rt-limit');
        if (!limit.checkValidity()) { limit.reportValidity(); return; }
        const effort = root.querySelector('#rt-effort').value, format = root.querySelector('#rt-format').value;
        if (more && format !== 'text') return nx.notice('请切回文本格式后再续写。');
        const material = !!pinned && !prefix.length;
        const input = material ? pinned.prefix + question : question;
        const data = {text:input, max_tokens:limit.valueAsNumber, ...sampling};
        if (effort !== 'off') data.reasoning_effort = effort;
        if (format !== 'text') data.response_format = format;
        if (s.service.incarnation) data.incarnation = s.service.incarnation;
        if (prefix.length) data.history = prefix.flatMap(t => [
            {role:'user', content:t.input}, {role:'assistant', content:t.task.result.text}
        ]);
        if (encoder.encode(JSON.stringify({action:'chat', ...data})).byteLength > LIMIT) {
            nx.notice('完整请求超过 2 MiB，请缩短材料或问题，或开始新话题。');
            return;
        }
        const turn = {type:'turn', id:null, question, input, effort, format, prefix, material, at:new Date(),
            task:{status:'running', result:null}, round:follow ? prefix.length + 1 : 0,
            action:more ? '续写' : editing ? '编辑重发' : source ? '重新生成' : ''};
        items.push(turn);
        exchange = turn;
        if (typed) finishEdit();
        // Attach the ID before the first state read, even if the reply is already complete.
        nx.act('chat', data, null, id => { turn.id = id; }).then(id => {
            if (id || exchange !== turn) return;
            turn.task = {status:'error', message:'请求未提交。'};
            if (!source && !area.value) { area.value = question; autosize(area); }
            render(nx.state);
        });
        const box = root.querySelector('#rt-thread');
        box.scrollTop = box.scrollHeight;
    }

    function turnStatus(turn, s) {
        const t = turn.task, result = t?.result;
        if (t.status === 'error') return html`<span class="err">${t.code === 'cancelled' ? '已取消' : t.message}</span>`;
        const active = s.requests.find(r => r.id === result?.request_id);
        if (t.status === 'running') {
            if (phases[active?.status]) return phases[active.status];
            if (!result?.request_id) return '等待服务接收';
            if (!active) return '等待服务回复';
            if (!active.output_tokens) return html`正在预填 · ${fmt.num(active.prefilled_tokens)} / ${fmt.num(active.input_tokens - active.cached_tokens)} token`;
            return html`${result.thinking ? '思考中' : '生成中'} · <b>${fmt.num(active.output_tokens)}</b> / ${fmt.num(active.max_tokens)} token
                ${fmt.finite(active.decode_tps) ? html` · <b>${fmt.dec(active.decode_tps, 1)}</b> tok/s` : ''}`;
        }
        const row = s.recent.find(r => r.id === result?.request_id);
        const u = result?.usage, reason = result?.finish_reason;
        const end = reason === 'length' ? (turn.format !== 'text' ? '达到上限，JSON 可能不完整' : '达到上限，可提高输出上限' + (turn.effort !== 'off' ? '或调低思考档' : '')) :
            L.endings[reason] || reason || '完成';
        const input = u?.prompt_tokens ?? row?.input_tokens, cached = u?.prompt_tokens_details?.cached_tokens ?? row?.cached_tokens;
        const output = u?.completion_tokens ?? row?.output_tokens, thinking = u?.completion_tokens_details?.reasoning_tokens ?? row?.reasoning_tokens;
        return html`${end}${fmt.finite(result?.first_answer_ms) ? html` · 首字 <b>${fmt.num(result.first_answer_ms)}</b> ms` : ''}
            ${fmt.finite(input) ? html` · 输入 ${fmt.num(input)}${cached ? html`（命中 ${fmt.num(cached)}）` : ''}` : ''}
            ${fmt.finite(output) ? html` · 输出 ${fmt.num(output)}${thinking > 0 ? html`（思考 ${fmt.num(thinking)}）` : ''}` : ''}
            ${fmt.finite(row?.decode_tps) ? html` · <b>${fmt.dec(row.decode_tps, 1)}</b> tok/s` : ''}
            ${turn.round && !turn.ctx ? ' · 未加入上文' : ''}`;
    }
    function answer(turn) {
        const r = turn.task.result, running = turn.task.status === 'running';
        if (running && r?.thinking && !r.text) return html`<div class="thinking"><i class="spin"></i>思考中，结束后显示正文</div>`;
        if (!r?.text && r?.finish_reason === 'length') return html`<p class="faint">正文生成前已用完本轮输出额度。</p>`;
        if (!r?.text) return running ? html`<div class="thinking"><i class="spin"></i>等待首字…</div>` : html`<p class="faint">未收到正文。</p>`;
        if (turn.format !== 'text') {
            let body = r.text;
            if (!running) try { body = JSON.stringify(JSON.parse(r.text), null, 2); } catch { /* Show the raw reply. */ }
            return html`${codeBlock('json', body)}${running ? html`<span class="caret"></span>` : ''}`;
        }
        return html`${nxMarkdown(r.text)}${running ? html`<span class="caret"></span>` : ''}`;
    }
    function itemMarkup(item, i, s) {
        if (item.type === 'sep') return html`<div class="msg sep">— ${item.label || '新话题'} · 之前的问答不再随请求发送 —</div>`;
        const running = item.task.status === 'running', r = item.task.result;
        const model = s.service.model || modelName(s.service.plan?.model_id) || 'MODEL';
        const replay = !running && !item.past;
        const resume = replay && item.task.status === 'done' && item.format === 'text' &&
            r?.finish_reason === 'length' && r.text?.trim() && !item.ctx;
        return html`<div class="msg user"><div class="who">YOU · ${fmt.clock(item.at)}
                ${item.round ? html`<span class="tag">多轮 · 第 ${item.round} 轮</span>` : html`<span class="tag">单轮</span>`}
                ${item.action ? html`<span class="tag">${item.action}</span>` : ''}
                ${item.past ? html`<span class="tag">已移出上文</span>` : ''}
                ${item.material ? html`<span class="tag">附材料</span>` : ''}
                ${item.effort !== 'off' ? html`<span class="tag">思考 · ${efforts[item.effort]}</span>` : ''}
                ${item.format !== 'text' ? html`<span class="tag">${formats[item.format]}</span>` : ''}</div>
                <div class="body">${item.question}</div></div>
            <div class="msg bot"><div class="who">${model}${r?.request_id ? ' · ' + fmt.short(r.request_id) : ''}</div>
                <div class="body md">${answer(item)}</div>
                <div class="row between"><div class="status">${turnStatus(item, s)}</div>
                    <div class="row" style="gap:4px">${running && r?.request_id ? html`<button class="b sm ghost" data-stop="${r.request_id}">${ic('stop')} 停止生成</button>` : ''}
                    ${!running && r?.text ? html`<button class="b sm ghost" data-copy-turn="${i}">${ic('copy')} 复制</button>` : ''}
                    ${replay ? html`<button class="b sm ghost" data-retry-turn="${i}">编辑重发</button>
                        <button class="b sm ghost" data-regenerate="${i}" title="按当前参数和原问题之前的上文重新生成，成功后替换本轮及后续上文">${ic('refresh')} 重新生成</button>` : ''}
                    ${resume && s.service.incarnation ? html`<button class="b sm" data-continue="${i}" title="把本轮问题和未完正文一起发给模型">${item.round ? '续写' : '附本轮续写'}</button>` : ''}</div></div></div>`;
    }
    function thread(s) {
        const box = root.querySelector('#rt-thread');
        if (!items.length) {
            nodes.clear();
            write(box, html`<div class="empty"><div class="waybill">PRTS · ${online(s) ? 'CHANNEL OPEN' : 'STANDBY'}</div>
                ${online(s) ? html`<button class="b ghost" id="rt-compose">${ic('send')} 向本机模型提问</button>` : '服务就绪后即可发送请求。'}</div>`);
            return;
        }
        if (!nodes.size) write(box, '');
        const near = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
        const locked = nx.busy() || s.service.status !== 'ok' || !!editing;
        const lockReplay = node => node.querySelectorAll('[data-retry-turn], [data-regenerate], [data-continue]')
            .forEach(b => b.disabled = locked);
        items.forEach((item, i) => {
            let node = nodes.get(item);
            if (!node) {
                node = document.createElement('div');
                node.className = 'turn';
                box.append(node);
                nodes.set(item, node);
            }
            // Keep finished Markdown and its receipt intact as the live ledger rotates.
            if (node.settled && node.past === item.past && node.ctx === item.ctx) return;
            node.style.opacity = item.past ? .55 : '';
            write(node, itemMarkup(item, i, s));
            // A newly rendered completion must inherit the current lock, even
            // when the service has stayed draining throughout the request.
            lockReplay(node);
            node.past = item.past;
            node.ctx = item.ctx;
            node.settled = item.type === 'sep' || item.task.status === 'error' ||
                (item.task.status === 'done' && (!item.task.result?.request_id ||
                    s.recent.some(r => r.id === item.task.result.request_id)));
        });
        if (box.replayLocked !== locked) {
            box.replayLocked = locked;
            lockReplay(box);
        }
        if (near) box.scrollTop = box.scrollHeight;
    }

    // ---------- dialogs ----------
    function configureSampling() {
        const plan = nx.state.service.plan, rt = plan?.flash_draft_bytes > 0;
        const v = sampling || greedy;
        nx.modal({title:'采样设置', sec:'SAMPLING', body:html`<form id="rt-sampling-form" class="fields" autocomplete="off">
                <label class="f"><span>温度 · 0–2</span><input name="temperature" type="number" min="0" max="2" step="any" required value="${v.temperature}"></label>
                <label class="f"><span>Top K · 0 不限</span><input name="top_k" type="number" min="0" max="4294967295" required value="${v.top_k}"></label>
                <label class="f"><span>Top P · 0 &lt; P ≤ 1</span><input name="top_p" type="number" min="0" max="1" step="any" required value="${v.top_p}"></label>
                <label class="f"><span>随机种子</span><input name="seed" type="number" min="0" max="4294967295" required value="${v.seed}"></label>
            </form><p class="note" id="rt-sampling-mode"></p>`,
            actions:[{label:'恢复贪心', cls:'ghost', run:() => { sampling = null; render(nx.state); }}, {label:'取消'},
                {label:'应用', cls:'pri', keep:true, run:() => {
                    const form = $('rt-sampling-form');
                    if (!form.reportValidity()) return;
                    const next = Object.fromEntries(Object.keys(greedy).map(k => [k, form.elements[k].valueAsNumber]));
                    sampling = Object.keys(greedy).some(k => next[k] !== greedy[k]) ? next : null;
                    $('nx-modal').close();
                    render(nx.state);
                }}]});
        const form = $('rt-sampling-form');
        const update = () => {
            const f = form.elements;
            f.top_p.setCustomValidity(f.top_p.valueAsNumber === 0 ? 'Top P 必须大于 0。' : '');
            const g = !f.temperature.valueAsNumber || f.top_k.valueAsNumber === 1;
            write('rt-sampling-mode', form.querySelector(':invalid') ? '请检查取值范围。' :
                g ? '温度为 0 或 Top K 为 1 时按最高概率贪心生成。' : rt ? '主模型按概率采样，Flash RT 草稿只做预测。' : '按概率采样。更换种子可尝试不同回答。');
        };
        form.oninput = update;
        form.onkeydown = event => {
            if (event.key !== 'Enter' || event.isComposing) return;
            event.preventDefault();
            $('nx-modal-actions').lastElementChild.click();
        };
        update();
        form.elements.temperature.focus();
    }
    function configureMaterial() {
        nx.modal({title:pinned ? '查看或更换材料' : '固定材料', sec:'MATERIAL', wide:true, body:html`
            <div class="row"><button type="button" class="b sm" id="rt-doc-pick">${ic('file')} 选择 UTF-8 文件</button>
                <input type="file" id="rt-doc-file" hidden accept="text/*,.txt,.md,.markdown,.json,.csv,.py,.js,.ts,.jsx,.tsx,.cpp,.h,.hpp,.c,.cs,.rs,.go,.java,.sql,.yaml,.toml,.log">
                <span class="spacer"></span><span class="lab" id="rt-doc-size"></span></div>
            <textarea id="rt-doc-text" rows="12" spellcheck="false" style="margin-top:10px" placeholder="粘贴文本、Markdown 或代码，也可以选择本机文件">${pinned?.text || ''}</textarea>
            <p class="note" id="rt-doc-status">材料随首问一次送达。更换材料即开启新话题，刷新或卸载后清空。</p>`,
            actions:[{label:'取消'}, {label:pinned ? '更换并开始新话题' : '固定材料', cls:'pri', keep:true, run:() => {
                const text = $('rt-doc-text').value;
                if (!text.trim() || encoder.encode(text).byteLength >= LIMIT || text.includes('\0')) return;
                $('nx-modal').close();
                setMaterial(text);
            }}]});
        const area = $('rt-doc-text'), file = $('rt-doc-file'), apply = $('nx-modal-actions').lastElementChild;
        let revision = 0;
        const inspect = (error = '') => {
            const size = encoder.encode(area.value).byteLength;
            if (!error && size >= LIMIT) error = '完整请求最多 2 MiB，请缩短材料。';
            if (!error && area.value.includes('\0')) error = '材料含空字符，请改用纯文本。';
            write('rt-doc-size', size ? fmt.mem(size) : '≤ 2 MiB');
            apply.disabled = Boolean(error || !area.value.trim());
            write('rt-doc-status', error ? html`<span class="err">${error}</span>` :
                (follow ? '材料随首问发送，追问时包含在上文中。' : '单轮模式每次都会附上材料。') + '更换材料将开启新话题。');
        };
        area.oninput = () => { ++revision; inspect(); };
        $('rt-doc-pick').onclick = () => file.click();
        file.onchange = async () => {
            const f = file.files[0];
            if (!f) return;
            file.value = '';
            const reading = ++revision;
            if (f.size >= LIMIT) return inspect('文件过大，完整请求最多 2 MiB。');
            apply.disabled = true;
            let text = '';
            try { text = new TextDecoder('utf-8', {fatal:true}).decode(await f.arrayBuffer()); } catch { /* Reported below. */ }
            if (reading !== revision || !area.isConnected) return;
            if (!text.trim() || text.includes('\0')) return inspect('请选用非空的 UTF-8 文本文件。');
            area.value = text;
            inspect();
        };
        inspect();
        area.focus();
    }
    function setMaterial(text) {
        clearTopic(text ? '更换材料' : '移除材料');
        pinned = text ? {text, prefix:`材料：\n${text}\n\n问题：\n`, size:encoder.encode(text).byteLength} : null;
        render(nx.state);
        root.querySelector('#rt-prompt').focus();
    }
    function stopService() {
        if (!nx.state || nx.busy() || noProcess(nx.state)) return;
        const svc = nx.state.service, key = serviceKey;
        const text = svc.status === 'unloaded' ? '模型已卸载。停止后将关闭本机 API 地址。' + draftWarning() :
            (svc.active || svc.queued || svc.counting ? '停止接单，等在途请求完成后释放模型并关闭本机 API。排空超时可稍后重试。' :
            '释放模型并关闭本机 API。若要保留地址，可选择「卸载模型」。') +
            (items.length || pinned ? '当前对话和固定材料会清空。' : '') + draftWarning();
        nx.confirm('停止服务', text, '停止服务', () => {
            if (key !== serviceKey) return nx.notice('服务已变化，请核对当前模型后再停止。');
            nx.act('stop', {incarnation:svc.incarnation});
        }, 'dan');
    }
    function loadService(s) {
        if (!s || nx.busy()) return;
        const issue = nxOpt.inventoryIssue(s), key = serviceKey;
        if (issue) return nx.notice(issue);
        const run = () => {
            const current = nx.state, stale = nxOpt.inventoryIssue(current);
            if (stale) return nx.notice(stale);
            if (key !== serviceKey || current?.service.status !== 'unloaded' || current.service.restart_required)
                return nx.notice('服务已变化，请重新核对。');
            nx.act('load', {incarnation:current.service.incarnation});
        };
        if (nxDeploy.clean(s)) run();
        else nx.confirm('重新装载原方案', '部署页还有未预览的修改。本次将沿用卸载前的方案，草稿仍会保留。', '装载原方案', run);
    }
    // Read-only view of the plan the running process was started with.
    function budget(s) {
        const svc = s.service, plan = svc.plan, c = svc.config;
        if (!plan || !c || svc.status === 'unloaded') return '';
        const lanes = plan.replicas ? nxOpt.replicaLabel(c.inference || {}) : plan.flash_duet === true ? '双流交错' : plan.flash_duet === false ? '已退回单路' : fmt.num(plan.parallel ?? c.parallel) + ' 路';
        const view = {...s, plan, config:c, codec_baseline:null};
        const status = nxOpt.status(view);
        const facts = nxOpt.duetFacts(plan) || [plan.kv_pool_tokens > 0 ? ['共享 KV 池', `${fmt.num(plan.parallel)} 路共用 ${fmt.num(plan.kv_pool_tokens)} token`] :
            ['上下文', `${fmt.num(plan.context_per_lane ?? c.context)} token × ${fmt.num(plan.parallel ?? c.parallel)} 路`]];
        const stages = (plan.stages || []).map(x => {
            const grant = c.gpus.find(g => g.gpu === x.gpu), d = s.devices.find(v => v.gpu === x.gpu), limit = (grant?.vram_mib || 0) * 2**20;
            return {x, d, limit, order:c.gpus.findIndex(g => g.gpu === x.gpu)};
        });
        return html`<details class="fold" id="rt-budget-fold" ${attr('open', plan.flash_duet === false)}>
            <summary>服务启动计划 · ${lanes} · 计划显存 ${fmt.gib(plan.vram_bytes)} GiB</summary>
            <dl class="kv">${facts.map(([k, v]) => html`<dt>${k}</dt><dd>${v}</dd>`)}
                ${status ? html`<dt>${status.label}</dt><dd>${status.text}</dd>` : ''}
                <dt>计算档</dt><dd>${nxOpt.tier(plan.matmul)}</dd></dl>
            <div class="rt-place">${stages.map(({x, d, limit, order}) => html`<div>
                <div class="row between small"><span>GPU ${x.gpu} · ${fmt.gpu(d)}${fmt.finite(x.begin) ? ` · L${x.begin}–${x.end - 1}` : ''}${fmt.finite(x.replica) ? ' · ' + 'ABC'[x.replica] : ''}</span>
                    <span class="mono">${fmt.gib(x.bytes)} / ${fmt.gib(limit)} GiB</span></div>
                <div class="bar"><i class="gc gc${Math.max(0, order) % 4}" style="width:${fmt.pct(x.bytes, limit)}%"></i></div></div>`)}</div>
            ${nxOpt.storage(view, c)}</details>`;
    }

    // ---------- gauge ----------
    // Three feathers fan out from each side of the halo; unlit they read as plain tick strokes.
    function wings() {
        const out = [], c = [160, 128], p = (r, a) => nxDraw.polar(...c, r, a).map(v => v.toFixed(1)).join(' ');
        [-1, 1].forEach(side => [0, 1, 2].forEach(k => {
            const tip = side * (46 + k * 21), reach = [86, 84, 80][k], root = side * 104;
            const feather = (r0, r1, da) =>
                `M${p(r0, root)}Q${p(r1 + 3, (root + tip) / 2 + da)} ${p(r1, tip + da)}`;
            out.push({index:k * 2 + (side > 0 ? 1 : 0), d:feather(62, reach, 0) + feather(62, reach - 7, side * 6)});
        }));
        return out.sort((a, b) => a.index - b.index);
    }
    const WINGS = wings();
    function gaugeSvg() {
        const labels = [0, 50, 100, 150, 200, 250, 300].map(v => {
            const [x, y] = nxDraw.polar(160, 128, 122, -120 + v / 300 * 240);
            return html`<text x="${x.toFixed(1)}" y="${(y + 3).toFixed(1)}" text-anchor="middle">${v}</text>`;
        });
        return html`<svg viewBox="0 0 320 210" aria-hidden="true">
            <path class="g-track" d="${nxDraw.arc(160, 128, 92, -120, 120)}"/>
            <path class="g-fill" id="rt-g-fill" pathLength="100" stroke-dasharray="0 100" d="${nxDraw.arc(160, 128, 92, -120, 120)}"/>
            ${nxDraw.ticks(160, 128, 108, 102, 30, -120, 120, 5)}
            <g class="g-labels">${labels}</g>
            <circle class="halo" cx="160" cy="128" r="58"/>
            ${WINGS.map(w => html`<g class="wing" data-wing="${w.index}"><path d="${w.d}"/></g>`)}
            <path class="g-needle" id="rt-g-mark" d="M160 30v12"/>
        </svg>`;
    }
    function gauge(s) {
        const box = root.querySelector('#rt-gauge');
        const live = s.requests.filter(r => r.output_tokens > 0 && fmt.finite(r.decode_tps));
        const last = s.recent.find(r => fmt.finite(r.decode_tps));
        const value = live.length ? live.reduce((n, r) => n + r.decode_tps, 0) : last?.decode_tps ?? 0;
        const lit = MILESTONES.filter(m => value >= m).length;
        box.classList.toggle('full', lit === 6);
        box.classList.toggle('idle', !live.length);
        box.querySelector('#rt-g-fill').setAttribute('stroke-dasharray', `${Math.min(100, value / 300 * 100).toFixed(2)} 100`);
        const [mx, my] = nxDraw.polar(160, 128, 92, -120 + Math.min(1, value / 300) * 240);
        const [ox, oy] = nxDraw.polar(160, 128, 80, -120 + Math.min(1, value / 300) * 240);
        box.querySelector('#rt-g-mark').setAttribute('d', `M${ox.toFixed(1)} ${oy.toFixed(1)}L${mx.toFixed(1)} ${my.toFixed(1)}`);
        box.querySelectorAll('.wing').forEach(w => w.classList.toggle('on', Number(w.dataset.wing) < lit));
        write(box.querySelector('.read'), html`<span class="num xl">${value ? fmt.dec(value, value >= 100 ? 0 : 1) : '—'}</span>
            <span class="lab">${live.length ? `TOK/S · ${live.length} 路生成` : last ? 'TOK/S · 上次请求' : 'TOK/S · 待机'}</span>`);
        write(root.querySelector('#rt-spark'), samples.length > 5 ? html`<div class="lab" style="margin:4px 0 2px">最近 ${samples.length} 次采样</div>
            ${nxDraw.spark(samples.map(x => x.v), 300, 48, 300)}` : '');
        const r = last;
        write(root.querySelector('#rt-gfacts'), html`<div><span class="lab">首字</span><b>${fmt.num(r?.first_visible_ms)}<small> ms</small></b></div>
            <div><span class="lab">预填</span><b>${fmt.dec(r?.prefill_tps, 0)}<small> tok/s</small></b></div>
            <div><span class="lab">命中</span><b>${fmt.num(r?.cached_tokens)}<small> tok</small></b></div>`);
    }
    function receipt(r) {
        const lit = MILESTONES.filter(m => r.decode_tps >= m).length;
        if (!lit || !root) return;
        const now = new Date();
        const pie = lit === 6 && ((now.getMonth() === 11 && now.getDate() === 24) || Math.random() < 1 / 512);
        const node = root.querySelector('#rt-receipt');
        write(node, html`EXUSIAI<br>DELIVERY COMPLETE<em>${pie ? 'Apple Pie!' : `${lit} / 6 · ${fmt.dec(r.decode_tps, 1)} TOK/S`}</em>`);
        node.classList.add('show');
        clearTimeout(receiptTimer);
        receiptTimer = setTimeout(() => node.classList.remove('show'), pie ? 6000 : 3600);
    }

    // ---------- service ----------
    function control(action, label, cls = '', locked = false) {
        return html`<button class="b sm ${cls}" data-svc="${action}" ${attr('disabled', nx.busy() || locked)}>${label}</button>`;
    }
    function service(s) {
        const svc = s.service, st = svc.status;
        const pending = svc.active || svc.queued || svc.counting || s.requests.length;
        const chatting = s.task?.action === 'chat' && s.task.status === 'running';
        const inventory = nxOpt.inventoryIssue(s);
        const info = {
            ok:chatting ? '本轮回复完成或取消后才能卸载。' : pending ? '先排空请求再卸载，避免中断生成。' : '排空会暂停接单。卸载释放模型并保留 API 地址，停止会关闭地址。',
            draining:pending ? '暂停接收新请求，等候在途请求结束。' : '已排空，可以卸载模型或恢复接单。',
            unloaded:inventory || (svc.restart_required ? '方案已变更，请停止服务后从部署页重新启动。' :
                '模型已释放，API 地址保留。重新装载沿用本进程配置。'),
            loading:'正在装载模型。', unloading:'正在释放模型资源。',
            error:s.diagnostics.find(d => d.level === 'error')?.message || '暂时无法取得服务状态，请查看诊断。',
        };
        const plan = svc.plan, tier = plan && [nxOpt.QWEN, nxOpt.FLASH].includes(plan.model_id) ?
            nxOpt.tier(plan.matmul || svc.config?.inference?.matmul) : '';
        const pilot = plan?.prefill_helper?.following?.length ? nxOpt.pilot(2 + plan.prefill_helper.following.length) : '';
        const mood = st === 'loading' || st === 'unloading' ? 'load' : nxFacts.fan(s) || (st === 'error' ? 'err' : 'off');
        return html`<div class="svc-art">${nxHw.emblem(mood)}</div>
            <div class="state"><span class="tag ${st === 'ok' ? 'acc' : 'solid'}" data-tone="${L.serviceTone[st]}">${L.serviceEn[st] || st}</span>
                <b>${L.service[st] || st}</b></div>
            <div class="meta"><h2 class="ellipsis">${svc.model || modelName(svc.plan?.model_id) || fmt.base(svc.config?.weights) || '—'}
                ${tier ? html`<span class="tag" style="vertical-align:3px" data-tone="${tier.includes('实验') || plan.variant === 'iq3_xxs' ? 'warn' : ''}">${[nxOpt.weightLabel(plan), tier].filter(Boolean).join(' · ')}</span>` : ''}
                ${pilot ? html`<span class="tag" data-tone="warn" style="vertical-align:3px">${pilot}</span>` : ''}</h2>
                <div class="row" style="margin-top:6px">${svc.port ? html`<div class="endpoint" style="margin:0"><code>http://127.0.0.1:${svc.port}/v1</code>
                    <button data-copy="http://127.0.0.1:${svc.port}/v1" title="复制 API 地址" aria-label="复制 API 地址">${ic('copy')}</button></div>` : ''}
                    <button class="b sm" id="rt-api" data-api-open aria-haspopup="dialog">API 接入 · DSH</button>
                    <span class="small muted rt-info">${info[st] || ''}</span>
                    ${s.optimization?.armed ? html`<a href="#tuning" class="small warn">${s.optimization.mode === 'reload' ?
                        '已预约 · 空闲 90 秒后重载实测' : '已预约 · 卸载后实测'} ${ic('arrow')}</a>` : ''}</div></div>
            <div class="controls">
                ${fmt.finite(svc.load_trace?.serving_ms) ? html`<span class="lab" style="align-self:center;margin-right:6px">装载 ${fmt.sec(svc.load_trace.serving_ms)} s</span>` : ''}
                ${st === 'ok' ? control('drain', '排空请求') : ''}
                ${st === 'draining' ? control('resume', '恢复接单', 'pri') : ''}
                ${st === 'ok' || st === 'draining' ? control('unload', '卸载模型', '', pending || chatting) : ''}
                ${st === 'unloaded' ? control('load', '重新装载', 'pri', svc.restart_required || !!inventory) : ''}
                ${control('stop', '停止服务', 'dan')}
                <a class="b sm ghost" href="#deploy">${ic('deploy')} 部署设置</a>
            </div>`;
    }
    function loadBox(s) {
        const t = s.service.load_trace, rows = t?.segments || [];
        const total = rows.reduce((n, r) => n + r.end - r.begin, 0);
        const filled = r => { const b = r.byte_marks?.at(-1); return b ? Math.floor((r.end - r.begin) * b[0] / b[1]) : r.marks.at(-1)[0]; };
        const bytes = rows.map(r => r.byte_marks?.at(-1)).filter(Boolean);
        const done = rows.reduce((n, r) => n + filled(r), 0);
        const percent = bytes.length && bytes.length === rows.length ? Math.floor(100 * bytes.reduce((n, b) => n + b[0], 0) / bytes.reduce((n, b) => n + b[1], 0)) :
            total ? Math.floor(100 * done / total) : 0;
        const phase = fmt.finite(t?.ready_ms) ? '连接服务' : total && done >= total ? '初始化运行时' : total ? '提交分层权重' : '准备设备与权重';
        return html`<div class="ph"><span class="pi">LD</span><h2>模型装载</h2><span class="en">LOADER</span>
                <div class="tools"><span class="num sm">${fmt.sec(t?.elapsed_ms)}<small>s</small></span></div></div>
            <div class="load-box">
                <div class="row between"><span>${phase}</span><span class="num md">${percent}<small>%</small></span></div>
                ${rows.map((r, i) => html`<div><div class="row between lab" style="margin-bottom:6px"><span>GPU ${String(r.gpu).padStart(2,'0')} · L${r.begin}–${r.end - 1}</span>
                    <span>${filled(r)} / ${r.end - r.begin}</span></div>
                    <div class="crates gc gc${i % 4}">${Array.from({length:r.end - r.begin}, (_, j) => html`<i class="${j < filled(r) ? 'on' : ''}"></i>`)}</div></div>`)}
                ${!rows.length ? html`<div class="bar"><i class="acc" style="width:8%"></i></div>` : ''}
                <div class="row between"><span class="waybill">PENGUIN LOGISTICS · WAYBILL ${String(s.service.incarnation || 0).padStart(4, '0')}-19C</span>
                    <span class="waybill">${total ? total + ' STAGES' : 'STANDBY'}</span></div>
            </div>`;
    }
    function standby(s) {
        const ready = nxDeploy.launchable(s);
        return html`<span class="deco-word" aria-hidden="true">STANDBY</span>
            <div class="sb-copy"><div class="ph"><span class="pi">02</span><h2>${ready ? '整装待发' : '服务待命'}</h2><span class="en">STANDBY</span></div>
            <p class="muted">${s.service.status === 'error' ? s.diagnostics.find(d => d.level === 'error')?.message || '上次启动失败。' :
                ready ? '部署方案已锁定，一键即可上线。' : '在部署页选定权重、显卡与上限，预览预算后即可上线。'}</p>
            <div class="row" style="margin-top:16px">${ready ? html`<button class="b pri" data-rt-start ${attr('disabled',nx.busy())}>${ic('play')} 启动服务</button>` : ''}
                <a class="b ${ready ? '' : 'pri'}" href="#deploy">${ic('deploy')} 部署设置</a>
                <button class="b" data-api-open aria-haspopup="dialog">API 接入 · 密钥</button></div>
            ${ready ? html`<div class="kpis">${[['模型', nxFacts.modelOf(s) || '—', ''], ['计划显存', fmt.gib(s.plan.vram_bytes), 'GiB'],
                ['单路上下文', fmt.tokens(s.plan.context_per_lane ?? s.config.context), 'token'], ['并发', fmt.num(s.plan.parallel ?? s.config.parallel), '路']]
                .map(([k, v, u]) => html`<div><span class="lab">${k}</span><b>${v}${u ? html`<small>${u}</small>` : ''}</b></div>`)}</div>` : ''}</div>
            <div class="sb-art">${nxHw.emblem(s.service.status === 'error' ? 'err' : ready ? 'ready' : 'off')}</div>`;
    }

    // ---------- jobs ----------
    function queue(s) {
        const list = root.querySelector('#rt-jobs');
        const ids = new Set(s.requests.map(r => r.id));
        for (const [id, job] of jobs) if (!ids.has(id)) { job.remove(); jobs.delete(id); }
        root.querySelector('#rt-jobs-idle').hidden = s.requests.length > 0;
        for (const r of s.requests) {
            let job = jobs.get(r.id);
            if (!job) {
                job = document.createElement('div');
                job.className = 'job';
                job.innerHTML = esc(html`<div class="row between"><span class="ph-name"></span><button class="b sm ghost" data-cancel="${r.id}">取消</button></div>
                    <div class="row between"><code class="faint">${fmt.short(r.id)}</code><span><b></b> <small></small></span></div>
                    <div class="bar"><i class="acc"></i></div><span class="lab"></span>`);
                list.append(job);
                jobs.set(r.id, job);
            }
            const writing = r.output_tokens > 0;
            const done = writing ? r.output_tokens : r.prefilled_tokens, total = writing ? r.max_tokens : r.input_tokens - r.cached_tokens;
            job.querySelector('.ph-name').textContent = `${phases[r.status] || (r.status === 'running' ? writing ? '生成' : '预填' : r.status)} · ${fmt.sec(r.elapsed_ms)} s`;
            job.querySelector('b').textContent = writing ? fmt.dec(r.decode_tps, 1) : fmt.num(r.cached_tokens);
            job.querySelector('small').textContent = writing ? 'tok/s' : '命中';
            job.querySelector('.bar i').style.width = fmt.pct(done, total) + '%';
            job.querySelector('.lab').textContent = `${writing ? '已输出' : '新增预填'} ${fmt.num(done)} / ${fmt.num(total)} token`;
            job.querySelector('button').disabled = r.status === 'cancelling';
        }
    }

    // ---------- lifecycle ----------
    function autosize(area) {
        area.style.height = 'auto';
        area.style.height = Math.min(260, Math.max(58, area.scrollHeight + 2)) + 'px';
    }
    function draftWarning() {
        if (editing) return editing.draft ? '编辑中的内容会清空，原草稿保留在本页。' : '编辑中的草稿保留在本页。';
        return $('rt-prompt')?.value.trim() ? '未发送的草稿保留在本页。' : '';
    }
    function setView(monitor) {
        root.dataset.monitor = monitor ? 'on' : 'off';
        $('rt-view-chat').setAttribute('aria-pressed', !monitor);
        $('rt-view-monitor').setAttribute('aria-pressed', monitor);
        render(nx.state);
        if (!monitor) $('rt-prompt').focus({preventScroll:true});
        $('rt-switch').scrollIntoView({block:'nearest'});
    }
    function mount(node) {
        root = node;
        root.innerHTML = esc(html`<div class="g">
            <section class="p c12 svc" id="rt-svc"></section>
            <section class="p c12" id="rt-load" hidden></section>
            <section class="p c12 sb" id="rt-standby" hidden></section>
            <div class="c12 row between" id="rt-switch">
                <div class="row" role="group" aria-label="运行视图">
                    <button class="b sm" id="rt-view-chat" aria-pressed="true" aria-controls="rt-main">对话优先</button>
                    <button class="b sm" id="rt-view-monitor" aria-pressed="false" aria-controls="rt-side">运行监控</button>
                </div>
                <div class="lab" id="rt-pulse"></div>
            </div>
            <div class="c8" id="rt-main">
                <section class="p chat">
                    <div class="ph"><span class="pi">01</span><h2>对话</h2><span class="en">CHANNEL</span>
                        <div class="tools" id="rt-topic"></div></div>
                    <div class="thread" id="rt-thread" aria-live="polite"></div>
                    <form class="composer" id="rt-form" autocomplete="off">
                        <div class="row between" id="rt-edit" hidden></div>
                        <div class="rt-entry">
                            <textarea id="rt-prompt" rows="2" aria-label="请求消息" placeholder="输入消息，Ctrl + Enter 发送"></textarea>
                            <span id="rt-send-box"></span>
                        </div>
                        <div class="opts">
                            <div class="material" id="rt-material"></div>
                            <label class="inline" id="rt-effort-wrap">思考 <select id="rt-effort"></select></label>
                            <label class="inline" id="rt-format-wrap">格式 <select id="rt-format"></select></label>
                            <button type="button" class="b sm ghost" id="rt-sampling">${ic('settings')} <span id="rt-sampling-label">采样 · 贪心</span></button>
                            <label class="inline">输出上限 <input type="number" id="rt-limit" min="1" required></label>
                        </div>
                        <div class="hint" id="rt-hint"></div>
                    </form>
                </section>
                <section class="p" id="rt-budget" hidden></section>
            </div>
            <div class="c4 stack" id="rt-side">
                <section class="p dark" style="position:relative">
                    <div class="ph"><span class="pi">02</span><h2>生成速度</h2><span class="en">DECODE</span></div>
                    <div class="gauge" id="rt-gauge">${gaugeSvg()}<div class="read"></div></div>
                    <div class="receipt" id="rt-receipt" aria-hidden="true"></div>
                    <div id="rt-spark"></div>
                    <div class="gfacts" id="rt-gfacts"></div>
                </section>
                <section class="p">
                    <div class="ph"><span class="pi">03</span><h2>进行中</h2><span class="en">QUEUE</span><div class="tools"><span class="lab" id="rt-count"></span></div></div>
                    <div id="rt-jobs"></div><div class="empty" id="rt-jobs-idle" style="padding:14px 0">通道空闲，随时接单。</div>
                </section>
                <section class="p">
                    <div class="ph"><span class="pi">04</span><h2>最近请求</h2><span class="en">LEDGER</span><div class="tools"><span class="lab">本账号 · 最多 32 条</span></div></div>
                    <div id="rt-recent"></div>
                </section>
            </div>
        </div>`);

        const area = root.querySelector('#rt-prompt');
        root.dataset.monitor = 'off';
        window.addEventListener('beforeunload', event => {
            if (!draftWarning() && !($('nx-modal').open && $('rt-doc-text')?.value.trim())) return;
            event.preventDefault();
            event.returnValue = true;
        });
        area.addEventListener('input', () => autosize(area));
        area.addEventListener('keydown', event => {
            if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && !event.isComposing) { event.preventDefault(); send(); }
        });
        root.querySelector('#rt-form').addEventListener('submit', event => { event.preventDefault(); send(); });
        root.querySelector('#rt-limit').addEventListener('input', () => { limitEdited = true; updateHint(nx.state); });
        root.querySelector('#rt-effort').addEventListener('change', event => {
            const limit = root.querySelector('#rt-limit');
            if (!limitEdited) limit.value = Math.min(budgets[event.target.value], Number(limit.max) || Infinity);
            render(nx.state);
        });
        root.querySelector('#rt-format').addEventListener('change', () => render(nx.state));
        root.addEventListener('change', event => {
            if (event.target.id !== 'rt-follow') return;
            follow = event.target.checked;
            clearTopic(follow ? '连续对话' : '单轮模式');
            render(nx.state);
        });
        root.addEventListener('click', event => {
            const b = event.target.closest('button');
            if (!b) return;
            const s = nx.state;
            if (b.dataset.svc) {
                const a = b.dataset.svc;
                if (a === 'stop') stopService();
                else if (a === 'unload') nx.confirm('卸载模型', '释放模型占用的显存和内存，API 地址保留。当前对话和固定材料会清空。' + draftWarning(), '卸载',
                    () => nx.act('unload', {incarnation:s.service.incarnation}));
                else if (a === 'load') loadService(s);
                else nx.act(a);
            }
            if (b.hasAttribute('data-rt-start')) nxDeploy.start();
            if (b.dataset.stop || b.dataset.cancel) nx.act('cancel', {id:b.dataset.stop || b.dataset.cancel});
            if (b.dataset.copyTurn) nx.copy(items[b.dataset.copyTurn].task.result.text, b);
            if (b.hasAttribute('data-copy-code')) nx.copy(b.closest('.rt-code').querySelector('pre').textContent, b);
            if (b.id === 'rt-view-chat' || b.id === 'rt-view-monitor') setView(b.id === 'rt-view-monitor');
            if (b.id === 'rt-compose') area.focus();
            if (b.dataset.regenerate) send(items[b.dataset.regenerate]);
            if (b.dataset.continue) send(items[b.dataset.continue], true);
            if (b.dataset.retryTurn) {
                editing = {turn:items[b.dataset.retryTurn], draft:area.value,
                    start:area.selectionStart, end:area.selectionEnd, direction:area.selectionDirection,
                    scrollTop:area.scrollTop};
                area.value = editing.turn.question;
                autosize(area);
                render(s);
                area.focus();
            }
            if (b.id === 'rt-edit-cancel') { finishEdit(); render(s); area.focus(); }
            if (b.id === 'rt-new') { clearTopic('新话题'); render(s); area.focus(); }
            if (b.id === 'rt-sampling') configureSampling();
            if (b.id === 'rt-doc') configureMaterial();
            if (b.id === 'rt-doc-remove') setMaterial(null);
            if (b.id === 'rt-send') send();
            if (b.dataset.recent) nxXray.detail(s.recent.find(r => r.id === b.dataset.recent));
            if (b.hasAttribute('data-api-open')) nxApi.open();
            if (b.id === 'rt-plan-check') nx.act('plan', {config:s.config});
        });
    }

    function resetFor(s) {
        const svc = s.service, cap = svc.capabilities;
        if ($('nx-modal').open && ($('rt-sampling-form') || $('rt-doc-text'))) $('nx-modal').close();
        items = []; history = []; exchange = null; pinned = null; sampling = null; follow = !!svc.incarnation; limitEdited = false;
        nodes.clear();
        samples.length = 0;
        seen = null;
        clearTimeout(receiptTimer);
        if (!root) return;
        root.querySelector('#rt-receipt').classList.remove('show');
        write(root.querySelector('#rt-thread'), '');
        if (editing?.draft) finishEdit();
        editing = null;
        const pick = (id, labels, supported) => {
            const opts = Object.entries(labels).filter(([k], i) => i === 0 || supported?.includes(k));
            write(root.querySelector('#' + id), opts.map(([k, v]) => html`<option value="${k}">${v}</option>`));
            root.querySelector('#' + id).selectedIndex = 0;
            root.querySelector(`#${id}-wrap`).hidden = opts.length < 2;
        };
        pick('rt-effort', efforts, cap?.reasoning_efforts);
        pick('rt-format', formats, cap?.response_formats);
        const limit = root.querySelector('#rt-limit');
        limit.max = Math.min(svc.config?.max_tokens ?? 128, cap?.max_tokens ?? Infinity);
        limit.value = Math.min(budgets.off, Number(limit.max));
    }

    function observe(s) {
        if (!s) return;
        const svc = s.service;
        const key = [svc.model, svc.port, svc.incarnation, svc.plan?.matmul].join(':');
        if (key !== serviceKey && !(svc.status === 'error' && svc.config)) {
            serviceKey = key;
            resetFor(s);
            if (root) root.dataset.ready = '';
        }
        // Never adopt a chat discovered by polling: only the ID returned to this tab's POST counts.
        if (exchange?.id && exchange.task.status === 'running') {
            if (s.task?.action === 'chat' && s.task.id === exchange.id) {
                exchange.task = s.task;
                if (s.task.status !== 'running') {
                    remember(exchange);
                    if (s.task.status === 'done' && s.task.result?.text) nxGuide.answered(s);
                }
            } else exchange.task = {status:'error', message:'未取得本轮完整回复。'};
        }
        const live = s.requests.filter(r => r.output_tokens > 0 && fmt.finite(r.decode_tps));
        if (live.length) {
            samples.push({at:Date.now(), v:live.reduce((n, r) => n + r.decode_tps, 0)});
            if (samples.length > 120) samples.shift();
        }
        const ids = new Set(s.recent.map(r => r.id));
        if (seen) for (const r of s.recent) if (!seen.has(r.id) && fmt.finite(r.decode_tps)) { receipt(r); break; }
        seen = ids;
    }

    function updateHint(s) {
        const svc = s.service, st = svc.status, limit = $('rt-limit');
        const prefix = editing?.turn.prefix || history;
        if (st !== 'ok') return write('rt-hint', st === 'draining' ? '恢复接单后即可发送。' :
            st === 'unloaded' ? (svc.restart_required ? '请停止服务并重新部署。' : '重新装载后即可发送。') : '装载完成后即可发送。');
        if (prefix.length > MAX_TURNS) return write('rt-hint', '一次最多附带 32 轮上文，请开始新话题。');
        const context = svc.capabilities?.context_length ?? svc.plan?.context_per_lane ?? svc.config?.context;
        const thinking = $('rt-effort').value !== 'off', json = $('rt-format').value !== 'text';
        const modeHint = svc.capabilities?.json_with_reasoning || $('rt-effort').options.length < 2 || $('rt-format').options.length < 2 ? '' :
            json ? '切回文本格式可开启思考。' : thinking ? '关闭思考可选 JSON 格式。' : '';
        const input = context - limit.valueAsNumber, last = prefix.at(-1)?.task.result.usage?.prompt_tokens;
        const tight = last >= input;
        write('rt-hint', html`<span>${prefix.length ? `携带 ${prefix.length} 轮上文` : follow ? '新对话' : '单轮 · 不带上文'}</span>
            <span>上下文 ${fmt.num(context)} token</span>
            ${limit.validity.valid ? html`<span title="上下文扣除本轮输出预留，输入包括材料、历史、问题和对话模板">输入预算 ${fmt.num(input)}</span>` : ''}
            <span>输出上限可设至 ${fmt.num(Number(limit.max))}${thinking ? '，含思考与正文' : ''}</span>
            ${tight ? html`<span class="warn">上一轮输入已占 ${fmt.num(last)} token，建议减少输出预留或开始新话题。</span>` : ''}${modeHint}`);
    }
    function render(s) {
        if (!root || !s) return;
        if (root.dataset.ready === undefined) { serviceKey = null; observe(s); root.dataset.ready = ''; }
        const svc = s.service, st = svc.status, idle = noProcess(s);
        const monitor = root.dataset.monitor === 'on';
        root.querySelector('#rt-svc').hidden = idle;
        root.querySelector('#rt-standby').hidden = !idle;
        root.querySelector('#rt-load').hidden = !(st === 'loading' && svc.load_trace);
        $('rt-switch').hidden = $('rt-main').hidden = idle || st === 'error';
        $('rt-side').hidden = !monitor || $('rt-main').hidden;
        if (idle) { write(root.querySelector('#rt-standby'), standby(s)); return; }
        write(root.querySelector('#rt-svc'), service(s));
        if (st === 'loading' && svc.load_trace) write(root.querySelector('#rt-load'), loadBox(s));
        if (st === 'error') return;

        const locked = nx.busy() || st !== 'ok';
        const chatting = exchange?.task.status === 'running';
        const effort = root.querySelector('#rt-effort'), format = root.querySelector('#rt-format');
        const thinking = effort.value !== 'off', json = format.value !== 'text', compatible = svc.capabilities?.json_with_reasoning;
        effort.disabled = locked || (json && !compatible);
        format.disabled = locked || (thinking && !compatible);
        const greedyOnly = svc.plan?.flash_draft_bytes > 0 && !svc.plan.flash_rt_sampling;
        const samplingBtn = root.querySelector('#rt-sampling');
        samplingBtn.disabled = locked || greedyOnly;
        samplingBtn.setAttribute('aria-pressed', !!sampling);
        root.querySelector('#rt-sampling-label').textContent = greedyOnly ? '采样 · 仅贪心' : sampling ?
            `采样 · T ${sampling.temperature} · K ${sampling.top_k} · P ${sampling.top_p}` : '采样 · 贪心';
        root.querySelector('#rt-prompt').disabled = !online(s);
        root.querySelector('#rt-limit').disabled = locked;
        const full = (editing?.turn.prefix || history).length > MAX_TURNS;
        const fixed = locked || chatting || !!editing;
        write('rt-topic', html`<label class="check" title="切换模式会开始新话题，不再附带之前的问答">
            <input type="checkbox" id="rt-follow" ${attr('checked', follow)} ${attr('disabled', fixed || !svc.incarnation)}>
            <span class="${follow ? 'current' : ''}">连续对话</span><span class="${!follow ? 'current' : ''}">单轮</span></label>
            <button class="b sm ghost" id="rt-new" ${attr('disabled', fixed || !hasTopic())}>新话题</button>`);
        $('rt-edit').hidden = !editing;
        if (editing) write('rt-edit', html`<span>编辑重发${editing.turn.round ? ` · 成功后替换第 ${editing.turn.round} 轮及后续上文` : ''}</span>
            <button type="button" class="b sm" id="rt-edit-cancel">取消编辑</button>`);
        write('rt-material', html`<button type="button" class="b sm ghost" id="rt-doc" ${attr('disabled', fixed)}>${ic('attach')} ${pinned ? '材料 · ' + fmt.mem(pinned.size) : '固定材料'}</button>
            ${pinned ? html`<button type="button" class="b sm ghost" id="rt-doc-remove" ${attr('disabled', fixed)}>移除</button>` : ''}`);
        root.querySelector('#rt-material').classList.toggle('on', !!pinned);
        const activeId = exchange?.task.result?.request_id;
        write(root.querySelector('#rt-send-box'), chatting && activeId ?
            html`<button type="button" class="b dan" data-stop="${activeId}">${ic('stop')} 停止生成</button>` :
            html`<button type="button" class="b pri" id="rt-send" ${attr('disabled', locked || full || chatting)}>${ic('send')} ${editing ? '重发' : '发送'}</button>`);
        updateHint(s);

        thread(s);
        write('rt-pulse', `运行 ${svc.active ?? 0} · 排队 ${svc.queued ?? 0}`);
        if (!monitor) return;
        gauge(s);
        write(root.querySelector('#rt-count'), `运行 ${svc.active} · 排队 ${svc.queued}${svc.counting ? ' · 统计输入 ' + svc.counting : ''}`);
        queue(s);
        const wasOpen = root.querySelector('#rt-budget-fold')?.open;
        const markup = budget(s), budgetBox = root.querySelector('#rt-budget');
        budgetBox.hidden = !markup;
        write(budgetBox, markup);
        if (wasOpen) root.querySelector('#rt-budget-fold')?.setAttribute('open', '');
        const recent = s.recent;
        write(root.querySelector('#rt-recent'), recent.length ? html`<div class="rt-ledger"><table class="tbl"><thead><tr><th>请求</th><th class="r">输入→输出</th><th class="r">tok/s</th><th>结束</th></tr></thead><tbody>${recent.map(r => html`<tr>
            <td><button class="b sm ghost" data-recent="${r.id}" style="padding:2px 6px">${fmt.short(r.id)}</button></td>
            <td class="r">${fmt.num(r.input_tokens)}→${fmt.num(r.output_tokens)}</td><td class="r">${fmt.dec(r.decode_tps, 1)}</td>
            <td class="t">${L.endings[r.reason] || r.reason || '—'}</td></tr>`)}</tbody></table></div>` : html`<div class="empty" style="padding:14px 0">暂无记录。</div>`);
    }

    return {mount, render, observe, commands:s => !s ? [] : [
        {label:'API 接入与密钥', hint:'API', keys:'dsh deepseek harness openai client key 客户端 思考等级', run:nxApi.open},
        {label:'发送请求', hint:'CHAT', keys:'chat send prompt', run:() => { location.hash = 'runtime'; setTimeout(() => root?.querySelector('#rt-prompt')?.focus(), 60); }, off:!online(s)},
        {label:'新话题', hint:'TOPIC', keys:'new topic clear', run:() => { clearTopic('新话题'); render(nx.state); }, off:nx.busy() || !!editing || !hasTopic()},
        {label:'排空请求', hint:'DRAIN', keys:'drain', run:() => nx.act('drain'), off:s.service.status !== 'ok' || nx.busy()},
        {label:'停止服务', hint:'STOP', keys:'stop service', run:stopService, off:noProcess(s) || nx.busy()},
    ]};
})());
