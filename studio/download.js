'use strict';

const qwenDownload = (() => {
    let pending = false, lastCheck = 0, delay, previous, notify = false, variant;
    const active = d => ['running','pausing'].includes(d?.status);
    const FLASH = 'qwen3.8-flash-next-q8g', QWEN = 'qwen4-35b-a3b';
    const model = d => d?.model_id || (d?.variant === 'flash_q8g_iq3_s' ? FLASH : QWEN);
    const family = d => model(d) === FLASH ? 'Flash Next' : 'Qwen4';
    const options = d => !d ? [] : d.variants?.length ? d.variants : [d];
    const supports = (d,id) => options(d).some(v => model(v) === id);
    const selected = d => options(d).find(v => v.variant === variant) || d;
    const label = d => ({ready:'使用已下载的 ' + family(d),running:'查看下载',pausing:'查看下载',paused:'继续下载',error:'检查下载'}[d?.status] ||
        (supports(d,FLASH) ? '准备模型权重' : '一键下载 Qwen4'));
    const parent = () => el('weight-parent').value.trim().replace(/^"(.+)"$/, '$1');
    function trustedLink(raw) {
        try {
            const url = new URL(raw);
            if (url.protocol === 'https:' && ['huggingface.co','modelscope.cn'].includes(url.hostname) &&
                !url.username && !url.password && !url.port) return url.href;
        } catch { /* invalid metadata */ }
        return null;
    }
    const modelPage = (d, source) => model(d) === FLASH ? trustedLink(d.model_url) : source === 'modelscope' ?
        'https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF' :
        'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/' +
            encodeURIComponent(d.revisions?.huggingface || '85a51187d937d87d799be9a10fa30732ee31432c') +
            '/' + encodeURIComponent(d.quantization || 'UD-Q6_K_XL');
    const summary = d => d.status==='pausing' ? '正在暂停，保留进度…' :
        active(d) ? `${d.phase}　${decimal(pct(d.done,d.total),1)}% · ${usedOf(d.done,d.total)}${d.bytes_s ? " · "+decimal(d.bytes_s/2**20,1)+" MiB/s" : ""}` :
        d.status==='ready' ? '两片权重已通过 SHA-256 校验' :
        d.status==='paused' ? '已暂停。' + (d.sources && Object.keys(d.sources).length>1 ? '可切换下载源，' : '') +
            '在原目录继续下载即可保留进度。' : d.error || '';

    function readiness(hint) {
        const {devices,host} = app.state;
        const card = devices.filter(d => d.sm >= 70).sort((a,b) => b.vram_bytes-a.vram_bytes)[0];
        const ram = hasNumber(host.available_bytes) ? '可用内存 ' + memory(host.available_bytes) :
            hasNumber(host.ram_bytes) ? '总内存 ' + memory(host.ram_bytes) : '可用内存未知';
        const vram = card && (hasNumber(card.free_bytes) ? '空闲显存 ' + usedOf(card.free_bytes,card.vram_bytes) :
            '总显存 ' + memory(card.vram_bytes));
        return html`<p class="diag"><b>本机配置</b> · ${ram}
            ${card ? html`<br>${devices.length>1 ? '最大单卡 · ' : ''}${gpuName(card)} · ${vram}` : ''}
            ${hint?.message ? html`<br><span class="${hint.status==='warning' ? 'warm' : ''}">${hint.message}</span>` : ''}</p>`;
    }
    function use() {
        const d = selected(app.state.download);
        if (d.status !== 'ready' || app.busy()) return;
        notify = false;
        el('modal').close();
        deploy.render(app.state);
        deploy.picked(d.folder, model(d));
        location.hash='deploy';
    }
    function check() {
        const token = ++lastCheck;
        clearTimeout(delay);
        el('weight-start').disabled = true;
        put('weight-room','正在检查目录…');
        delay = setTimeout(async () => {
            if (!el('weight-parent') || token !== lastCheck) return;
            try {
                const chosen = variant;
                const info = await app.download('inspect',parent(),undefined,chosen);
                if (!app.state || !el('weight-parent') || token !== lastCheck) return;
                const short = info.required > info.free;
                write('weight-hardware',readiness(info.readiness || info.flash || info.qwen4));
                put('weight-folder',info.folder);
                put('weight-room',`磁盘可用 ${memory(info.free)} · 还需下载 ${memory(info.required)}${short ? '，请换到空间足够的盘。' : ''}`);
                put('weight-start',info.required===0 ? '校验已有权重' : info.required < info.total ? '继续下载' : '开始下载');
                el('weight-start').disabled = short;
            } catch (err) {
                if (el('weight-room') && token === lastCheck) {
                    put('weight-folder','');
                    put('weight-room',err.message);
                }
            }
        },250);
    }
    async function change(mode) {
        if (pending) return;
        const form = el('weight-download');
        put('weight-error','');
        pending = true;
        form.querySelectorAll('button,input,select').forEach(b=>b.disabled=true);
        try {
            const source = mode==='start' && selected(app.state.download).sources ? el('weight-source').value : undefined;
            await app.download(mode,parent(),source,variant);
        } catch (err) {
            if (el('weight-download')===form) put('weight-error',err.message);
            else notice(err.message);
        } finally {
            pending = false;
            if (el('weight-download')===form) {
                form.dataset.phase='';
                render(app.state?.download);
            }
        }
    }
    function choose(d) {
        variant = d.variant;
        const sources = Object.entries(d.sources || {huggingface:'Hugging Face'});
        const source = el('weight-source');
        write('weight-source', sources.map(([key,name])=>html`<option value="${key}">${name}</option>`));
        source.value = d.source || sources[0][0];
        el('weight-variant').value = variant || '';
        el('weight-parent').value = d.parent;
        const description = model(d) === FLASH ?
            '第三方实验模型 · Q8G IQ3_S。两片共 ' + memory(d.total) + '（含主权重和 PLE）。建议先用严格单路预览，不包含可选 RT 草稿。' +
            '许可：' + (d.license_name || '请查看发布者许可') + '，开始下载前请核对来源与许可条件，并保留许可声明。' :
            'Unsloth · ' + (d.label || 'UD-Q6_K_XL') + ' · 两片 GGUF 共 ' + memory(d.total) +
            (d.variant === 'iq3_xxs' ? '，实验性单卡单路。' : '，已含 Q8_0 嵌入表。');
        put('weight-about', description);
        source.onchange = () => {
            const origin = el('weight-license'), exact = el('weight-license-exact');
            const url = modelPage(d, source.value), license = trustedLink(d.license_url);
            origin.hidden = !url;
            if (url) origin.href = url; else origin.removeAttribute('href');
            exact.hidden = !license;
            if (license) exact.href = license; else exact.removeAttribute('href');
        };
        source.onchange();
        el('weight-download').dataset.phase = '';
        put('weight-error','');
    }
    function open(preferredModel) {
        const d=app.state?.download;
        if (!d) return;
        const variants=options(d);
        modal(supports(d,FLASH) ? '模型权重准备' : 'Qwen4 35B A3B',html`<section id="weight-download">
            <label>模型与量化版本<select id="weight-variant">
                ${variants.map(v => html`<option value="${v.variant || ''}">${family(v)} · ${v.label || 'UD-Q6_K_XL'} · ${memory(v.total)}</option>`)}
            </select></label>
            <p id="weight-about"></p>
            <div id="weight-hardware" aria-live="polite">${readiness()}</div>
            <p class="row hint" id="weight-origin">
                <span class="reference">下载源<select id="weight-source" aria-label="下载源">
                </select></span>
                <a id="weight-license" target="_blank" rel="noopener noreferrer">查看模型 ↗</a>
                <a id="weight-license-exact" target="_blank" rel="noopener noreferrer" hidden>查看许可 ↗</a>
            </p>
            <label>保存到<input id="weight-parent" spellcheck="false" value="${d.parent}"></label>
            <div id="weight-folder" class="mono"></div>
            <div id="weight-room"></div>
            <p id="weight-progress"></p>
            <progress id="weight-meter" aria-label="权重准备进度" hidden></progress>
            <div id="weight-error" role="alert"></div>
            <div class="actions">
                ${app.state.capabilities.pick_weights ? html`<button id="weight-browse">${icon('folder')} 换目录</button>` : ''}
                <button id="weight-pause" hidden>暂停</button>
                <button id="weight-start" class="primary" disabled>开始下载</button>
                <button id="weight-use" class="primary" hidden>配置部署 ${icon('arrow')}</button>
            </div>
        </section>`);
        const input=el('weight-parent');
        choose(active(d) ? d : preferredModel ? variants.find(v=>model(v)===preferredModel) || d :
            ['paused','error','ready'].includes(d.status) ? d : variants.find(v=>v.variant==='q6_k_xl') || variants[0]);
        el('weight-variant').onchange = () => {
            if (pending || active(app.state.download)) return;
            const v = options(app.state.download).find(x=>x.variant===el('weight-variant').value);
            if (v) { choose(v); render(app.state.download); }
        };
        input.oninput=()=>{put('weight-error',''); render(app.state.download);};
        if (el('weight-browse')) el('weight-browse').onclick=()=>app.act('pick_weights',{kind:'directory'},task=>{
            if (el('weight-parent')!==input) return;
            if (task.result?.weights) { input.value=task.result.weights; input.oninput(); }
            if (task.status==='error') put('weight-error',task.message);
        });
        el('weight-start').onclick=()=>change('start');
        el('weight-pause').onclick=()=>change('pause');
        el('weight-use').onclick=use;
        render(d);
    }
    function render(d) {
        const downloading=active(d);
        if (d && previous !== d.status) {
            notify = d.status==='error' || (d.status==='ready' && ['running','pausing'].includes(previous));
            previous = d.status;
        }
        write('download-bar',downloading || (d && notify) ? html`<div class="banner"><div>${family(d)} · ${summary(d)}</div>
            <button data-qwen>${label(d)}</button></div>` : '');
        const form=el('weight-download');
        if (!d || !form || !el('modal').open || pending) return;
        notify = false;
        if (downloading && variant !== d.variant) choose(d);
        d = selected(d);
        const running = active(d), source=el('weight-source');
        if (running) {
            el('weight-parent').value=d.parent;
            if (d.source && source.value!==d.source) {
                source.value=d.source;
                source.onchange();
            }
        }
        const meter=el('weight-meter');
        meter.hidden=!running;
        if (running) { meter.max=d.total; meter.value=d.done; }
        const same=parent()===d.parent, ready=same && d.status==='ready';
        put('weight-progress',same ? summary(d) : '');
        el('weight-use').disabled=app.busy();
        if (el('weight-browse')) el('weight-browse').disabled=running || app.busy();
        const key=JSON.stringify([variant,d.status,parent()]);
        if (form.dataset.phase===key) return;
        form.dataset.phase=key;
        ++lastCheck;
        el('weight-parent').disabled=running;
        source.disabled=running || source.options.length===1;
        el('weight-variant').disabled=running || el('weight-variant').options.length===1;
        el('weight-origin').hidden=ready;
        el('weight-hardware').hidden=running || ready;
        el('weight-start').hidden=running || ready;
        el('weight-pause').hidden=!running;
        el('weight-pause').disabled=d.status==='pausing';
        el('weight-use').hidden=!ready;
        if (running || ready) {
            put('weight-folder',d.folder);
            const preview = app.state.capabilities.recommend ? '可「比较三档」或手动「预览预算」' : '点「预览预算」';
            put('weight-room',running ? '关闭弹窗后继续下载，请保持工作台进程运行。' :
                `点「配置部署」自动填入权重目录。选好显卡后，${preview}，通过后再点「启动服务」。`);
        } else check();
    }
    return {open,render,active,label,supports};
})();
