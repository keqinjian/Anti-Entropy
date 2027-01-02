'use strict';

const nxDownload = (() => {
    const pages = {
        huggingface:'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF',
        modelscope:'https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF',
    };
    const QWEN = 'qwen4-35b-a3b', FLASH = 'qwen3.8-flash-next-q8g';
    const model = d => d?.model_id || (d?.variant === 'flash_q8g_iq3_s' ? FLASH : QWEN);
    const family = d => model(d) === FLASH ? 'Flash Next' : 'Qwen4';
    const shortLabel = d => model(d) === FLASH ? 'Flash Next' : d?.variant === 'iq3_xxs' ? 'IQ3' : 'Q6';
    const label = d => ({running:'查看下载', pausing:'查看下载', paused:'继续下载', error:'检查下载',
        ready:'使用已下载的 ' + family(d)}[d?.status] || (supports(d, FLASH) ? '准备模型权重' : '一键下载 Qwen4'));
    const parent = () => $('dl-parent').value.trim().replace(/^"(.+)"$/, '$1');
    const visible = () => $('nx-modal').open && $('dl-parent');
    const active = d => d.status === 'running' || d.status === 'pausing';
    const options = d => !d ? [] : d.variants?.length ? d.variants : [d];
    const supports = (d,id) => options(d).some(v => model(v) === id);
    const sizes = (d,id = QWEN) => options(d).filter(v => model(v) === id).map(v => shortLabel(v) + ' ' + fmt.mem(v.total)).join(' / ');
    // These links are public weight metadata, not arbitrary URLs from the local API.
    function trustedLink(raw) {
        try {
            const url = new URL(raw);
            if (url.protocol === 'https:' && ['huggingface.co','modelscope.cn'].includes(url.hostname) &&
                !url.username && !url.password && !url.port) return url.href;
        } catch { /* invalid metadata */ }
        return null;
    }
    const selected = d => d.variants?.find(v => v.variant === variant) || d;
    let timer, revision = 0, phase, pending = false, enough = false, variant;

    function budget(s) {
        // Mirror the recommender's single-card choice, including manual limits.
        const c = nxDeploy.base(s), grants = new Map(c.gpus.map(g => [g.gpu, g.vram_mib]));
        const mode = model(selected(s.download)) === FLASH ? 'flash_boost' : 'qwen_boost';
        const cards = s.devices.filter(d => nxOpt.deviceCaps(d)[mode] && (!grants.size || grants.has(d.gpu)));
        const limit = d => Math.min(nxDeploy.gpuRoom(d,c.reserve_mib), grants.get(d.gpu) ?? Infinity);
        const card = cards.sort((a,b) => limit(b) - limit(a))[0];
        const {available_bytes, ram_bytes} = s.host;
        return {card, vram:card && limit(card) * 2**20, selected:grants.size,
            ram:Math.min(available_bytes ?? ram_bytes, c.ram_mib * 2**20)};
    }
    function hardware(s) {
        const {card,vram,ram,selected} = budget(s);
        const metric = (title, bytes) => html`<div><span class="lab">${title}</span>
            <b class="num sm">${fmt.gib(bytes)}<small>GiB</small></b></div>`;
        return html`<div class="metrics">
            ${metric(selected > 1 ? '所选单卡最高上限' : '单卡显存上限', vram)}
            ${metric('可用内存上限', ram)}
        </div>
        ${card ? html`<p class="note">GPU ${card.gpu} · ${fmt.gpu(card)} · 总显存 ${fmt.mem(card.vram_bytes)} · 已扣预留${fmt.finite(card.free_bytes) ? '' : '，待探测空闲显存'}</p>` : ''}`;
    }
    function advice(s, fallback) {
        const {card,vram,ram,selected:grants} = budget(s);
        if (!card) return grants ? {status:'warning', message:'所选显卡缺少此模型的推荐配置。请重新探测或手动预览。'} : fallback;
        if (!vram) return {status:'warning', message:'扣除预留后已无可用显存。请先释放显存或更换显卡。'};
        if (!s.download.variants || model(selected(s.download)) === FLASH) return fallback;
        // The server's general advice uses installed capacity. Use the same
        // 24/30 GiB reference points here with the user's actual allowance.
        if (variant === 'iq3_xxs') {
            if (vram + 64 * 2**20 < 24 * 2**30) return {message:'部分专家可能放在主存。建议从单路 8K 起步，比较「速度优先」与「节省资源」的主存占用和 MTP。'};
        } else if (vram < 30 * 2**30) {
            if (grants > 1) return {message:'Q6 可组合所选显卡。下载后先预览各卡用量，IQ3_XXS 仅使用单卡。'};
            if (ram < 32 * 2**30) return {message:'Q6 单卡可能需分层加载。主存有限时可选更小的 IQ3_XXS，先保留小额锁页。'};
            return {message:'优先精度可选 Q6，预览时比较主存直读方案。想减少专家搬运可试更小的 IQ3_XXS。'};
        }
        return fallback;
    }
    function select(source) {
        const d = selected(nx.state.download);
        const group = $('dl-source');
        group.dataset.value = source;
        for (const button of group.children) button.setAttribute('aria-pressed', button.dataset.source === source);
        const commit = d.revisions?.huggingface || (d.source === 'huggingface' && d.revision);
        const flash = model(d) === FLASH;
        const url = trustedLink(d.model_url) || (flash ? null : source === 'huggingface' && commit && d.quantization ?
            pages.huggingface + '/tree/' + encodeURIComponent(commit) + '/' + encodeURIComponent(d.quantization) :
            pages[source] || pages.huggingface);
        const origin = $('dl-license'), license = $('dl-license-exact');
        origin.hidden = !url;
        if (url) origin.href = url;
        else origin.removeAttribute('href');
        const exact = trustedLink(d.license_url);
        license.hidden = !exact;
        if (exact) license.href = exact;
        else license.removeAttribute('href');
    }
    function inspect(id) {
        const input = $('dl-parent');
        const current = () => visible() && id === revision && $('dl-parent') === input;
        write('dl-folder', '');
        write('dl-room', '正在检查保存目录…');
        timer = setTimeout(async () => {
            if (!current()) return;
            try {
                const info = await nx.download('inspect', parent(), undefined, variant);
                if (!current()) return;
                const {free, required, total, folder} = info;
                enough = required <= free;
                const hint = nxOpt.inventoryIssue(nx.state) ? null : advice(nx.state, info.readiness || info.flash || info.qwen4);
                write('dl-hint', hint?.message ? html`<p class="note"><span class="${hint.status === 'warning' ? 'warn' : ''}">${hint.message}</span></p>` : '');
                write('dl-folder', folder);
                write('dl-room', html`磁盘可用 ${fmt.mem(free)} · 还需下载 ${fmt.mem(required)}
                    ${enough ? '' : html`<b class="err">空间不足，请换目录。</b>`}`);
                write('dl-start', required === 0 ? '校验已有权重' : required < total ? '继续下载' : '开始下载');
                $('dl-start').disabled = !enough || pending;
            } catch (e) {
                if (current()) write('dl-room', html`<span class="err">${e.message}</span>`);
            }
        }, 250);
    }
    async function change(mode) {
        if (pending || !nx.state || (mode === 'start' && !enough)) return;
        const input = $('dl-parent');
        const source = mode === 'start' && selected(nx.state.download).sources ? $('dl-source').dataset.value : undefined;
        pending = true;
        write('dl-error', '');
        render(nx.state);
        try {
            await nx.download(mode, parent(), source, variant);
        } catch (e) {
            if (visible() && $('dl-parent') === input) write('dl-error', e.message);
            else nx.notice(e.message);
        } finally {
            pending = false;
            render(nx.state);
        }
    }
    function progress(d) {
        const percent = fmt.dec(fmt.pct(d.done, d.total), 1);
        return html`<div class="row between"><b>${d.status === 'pausing' ? '正在暂停，保留进度…' : d.phase}</b>
            <span class="mono">${percent}%</span></div>
            <div class="bar tall ticks" style="margin:8px 0" role="progressbar" aria-label="权重准备进度" aria-valuenow="${percent}">
                <i class="acc" style="width:${percent}%"></i></div>
            <div class="row between small mono"><span>${fmt.mem(d.done)} / ${fmt.mem(d.total)}</span>
                ${d.bytes_s ? fmt.dec(d.bytes_s / 2**20, 1) + ' MiB/s' : ''}</div>
            <p class="note">可关闭弹窗继续下载。请保持工作台运行。${Object.keys(d.sources || {}).length > 1 ? '切换下载源前先暂停。' : ''}</p>`;
    }
    function render(s) {
        if (!visible() || !s?.download) return;
        if (active(s.download) && variant !== s.download.variant) choose(s.download);
        const d = selected(s.download), running = active(d);
        if (running) {
            $('dl-parent').value = d.parent;
            if (d.source && d.source !== $('dl-source').dataset.value) select(d.source);
        }
        const path = parent(), same = path === d.parent, ready = same && d.status === 'ready';
        const key = JSON.stringify([variant, d.status, d.parent, path]);
        if (phase !== key) {
            phase = key;
            enough = false;
            ++revision;
            clearTimeout(timer);
            write('dl-hint', '');
            if (running || ready) {
                write('dl-folder', d.folder);
                write('dl-room', '');
            } else inspect(revision);
        }
        const locked = running || pending;
        for (const button of document.querySelectorAll('#dl-source button, #dl-variants button')) button.disabled = locked;
        $('dl-parent').disabled = locked;
        if ($('dl-browse')) $('dl-browse').disabled = locked || nx.busy();
        const stale = nxOpt.inventoryIssue(s);
        $('dl-hardware').hidden = running || ready || !!stale;
        $('dl-inventory-note').hidden = running || ready || !stale;
        if (stale) write('dl-hint', '');
        else if (!running && !ready) write('dl-hardware-metrics', hardware(s));
        $('dl-origin').hidden = ready;
        $('dl-start').hidden = running || ready;
        $('dl-start').disabled = !enough || pending;
        $('dl-pause').hidden = !running;
        $('dl-pause').disabled = pending || d.status === 'pausing';
        $('dl-use').hidden = !ready;
        $('dl-use').disabled = pending || nx.busy();
        const status = $('dl-status');
        write(status, running ? progress(d) :
            ready ? html`<b class="ok">${ic('check')} ${family(d)} 权重已通过 SHA-256 校验</b>
                <p class="note">点「配置部署」填入权重目录。选好显卡后预览预算，通过后再启动服务。</p>` :
            same && d.status === 'paused' ? (Object.keys(d.sources || {}).length > 1 ?
                '已暂停。可切换下载源，在原目录继续下载。' : '已暂停。在原目录继续下载即可保留进度。') :
            same && d.error ? html`<span class="err">${d.error}</span>` : '');
        status.hidden = !status.textContent;
    }
    function choose(d, saved) {
        const sources = Object.entries(d.sources || {huggingface:'Hugging Face'});
        variant = d.variant;
        $('dl-parent').value = saved?.path ?? d.parent;
        for (const button of $('dl-variants').children)
            button.setAttribute('aria-pressed', button.dataset.variant === variant);
        write('dl-error', '');
        write('dl-model-title', family(d));
        write('dl-repository', d.repository || 'Unsloth · 两片 GGUF');
        write('dl-about', model(d) === FLASH ?
            '第三方实验模型 · Q8G IQ3_S。两片共 ' + fmt.mem(d.total) + '，包含主权重与 PLE。' +
            '建议先按严格单路预览。可选 RT Q4_0 草稿不包含在此下载中。' :
            variant === 'iq3_xxs' ?
            '实验档 · 显存有限时可选，量化精度较低。单卡单路，支持 Boost 和 MTP。' :
            '首选 · 精度较高，支持多卡与本机调优。已含 Q8_0 嵌入表。');
        write('dl-license-note', model(d) === FLASH ? html`<p class="note warn">许可：${d.license_name || '请查看发布者许可'}。开始下载前请核对来源、用途与许可条件，并保留许可声明。此为第三方修改版，效果与官方模型可能不同。</p>` : '');
        write('dl-hint','');
        write('dl-source', sources.map(([key,name]) => html`<button data-source="${key}">${name}</button>`));
        select(saved?.source || d.source || sources[0][0]);
    }
    function open(preferredModel) {
        const s = nx.state, d = s?.download;
        if (!d) return;
        const variants = options(d);
        nx.modal({title:supports(d, FLASH) ? '模型权重准备' : 'Qwen4 35B A3B', sec:'PENGUIN', body:html`<div class="stack" style="overflow-wrap:anywhere">
            <div><div class="row between" style="margin-bottom:6px"><span class="lab">模型与量化版本</span>
                <span class="small muted" id="dl-model-title"></span></div>
                <div class="seg" id="dl-variants" role="group" aria-label="模型与量化版本">${variants.map(v =>
                    html`<button data-variant="${v.variant}">${supports(d, FLASH) ? family(v) + ' · ' : ''}${v.label || 'UD-Q6_K_XL'} <small>${fmt.mem(v.total)}</small></button>`)}</div>
                <p class="small muted" id="dl-repository"></p>
                <p class="note" id="dl-about" aria-live="polite"></p>
                <div id="dl-license-note"></div>
            </div>
            <div id="dl-hardware"><div id="dl-hardware-metrics"></div><div id="dl-hint" aria-live="polite"></div></div>
            <p class="note warn" id="dl-inventory-note" role="status" hidden>上次设备探测已失效，容量建议暂不可用；仍可下载权重。请在部署前重新探测。</p>
            <div id="dl-origin">
                <div class="row between" style="margin-bottom:6px"><span class="lab">下载源</span>
                    <div class="row">
                        <a id="dl-license" class="small" target="_blank" rel="noopener noreferrer">查看模型 ↗</a>
                        <a id="dl-license-exact" class="small" target="_blank" rel="noopener noreferrer" hidden>查看许可 ↗</a>
                    </div></div>
                <div class="seg" role="group" aria-label="下载源" id="dl-source"></div>
            </div>
            <div><div class="row between" style="margin-bottom:6px"><label for="dl-parent" class="lab">保存到</label>
                ${s.capabilities.pick_weights ? html`<button id="dl-browse" class="b sm ghost">${ic('folder')} 换目录</button>` : ''}</div>
                <input id="dl-parent" class="mono" spellcheck="false" dir="auto">
                <div class="mono small faint" id="dl-folder" style="margin-top:6px"></div>
                <div class="small" id="dl-room" aria-live="polite"></div>
            </div>
            <div id="dl-status" class="small" hidden></div>
            <div><div class="err small" id="dl-error" role="alert"></div>
                <div class="row"><span class="spacer"></span>
                    <button class="b" id="dl-pause" hidden>暂停</button>
                    <button class="b pri" id="dl-start" disabled>开始下载</button>
                    <button class="b pri" id="dl-use" hidden>配置部署 ${ic('arrow')}</button>
                </div></div>
        </div>`});
        phase = null;
        const input = $('dl-parent'), edits = new Map();
        choose(active(d) ? d : preferredModel ? (variants.find(v => model(v) === preferredModel) || d) :
            ['paused','error','ready'].includes(d.status) ? d : variants.find(v => v.variant === 'q6_k_xl') || variants[0]);
        $('dl-variants').onclick = e => {
            const id = e.target.closest('[data-variant]')?.dataset.variant;
            if (!id || id === variant || pending || active(nx.state.download)) return;
            const next = options(nx.state.download).find(v => v.variant === id);
            if (!next) return;
            edits.set(variant, {path:input.value, source:$('dl-source').dataset.value});
            choose(next, edits.get(id));
            render(nx.state);
        };
        $('dl-source').onclick = e => {
            const button = e.target.closest('[data-source]');
            if (button) select(button.dataset.source);
        };
        input.oninput = () => { write('dl-error', ''); render(nx.state); };
        if ($('dl-browse')) $('dl-browse').onclick = () => {
            const id = revision;
            nx.act('pick_weights', {kind:'directory'}, task => {
                if (!visible() || revision !== id || input.disabled) return;
                if (task.result?.weights) { input.value = task.result.weights; input.oninput(); }
                if (task.status === 'error') write('dl-error', task.message);
            });
        };
        $('dl-start').onclick = () => change('start');
        $('dl-pause').onclick = () => change('pause');
        $('dl-use').onclick = () => {
            const next = selected(nx.state.download);
            if (next.status !== 'ready' || parent() !== next.parent || nx.busy()) return;
            $('nx-modal').close();
            if ($('nx-main').dataset.setup || nxQuick.professional()) {
                nxDeploy.picked(next.folder);
                location.hash = 'deploy';
            } else nxQuick.pick(next.folder, next);
        };
        render(s);
    }
    return {open, render, label, sizes, shortLabel, supports};
})();
