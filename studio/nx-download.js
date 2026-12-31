'use strict';

const nxDownload = (() => {
    const pages = {
        huggingface:'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL',
        modelscope:'https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF',
    };
    const label = d => ({running:'查看下载', pausing:'查看下载', paused:'继续下载', error:'检查下载',
        ready:'使用已下载的 Qwen4'}[d?.status] || '一键下载 Qwen4');
    const parent = () => $('dl-parent').value.trim().replace(/^"(.+)"$/, '$1');
    const visible = () => $('nx-modal').open && $('dl-parent');
    let timer, revision = 0, phase, pending = false, enough = false;

    function hardware(s) {
        const card = s.devices.filter(d => d.sm >= 70).sort((a,b) => b.vram_bytes - a.vram_bytes)[0];
        const {available_bytes:ram, ram_bytes:total} = s.host;
        const metric = (title, bytes) => html`<div><span class="lab">${title}</span>
            <b class="num sm">${fmt.gib(bytes)}<small>GiB</small></b></div>`;
        return html`<div class="metrics">
            ${metric('两片 GGUF', s.download.total)}
            ${metric(fmt.finite(card?.free_bytes) ? '单卡空闲显存' : '单卡总显存', card?.free_bytes ?? card?.vram_bytes)}
            ${metric(fmt.finite(ram) ? '可用内存' : '总内存', ram ?? total)}
        </div>
        ${card ? html`<p class="note">${s.devices.length > 1 ? '最大单卡 · ' : ''}${fmt.gpu(card)} · 总显存 ${fmt.mem(card.vram_bytes)}</p>` : ''}`;
    }
    function select(source) {
        const group = $('dl-source');
        group.dataset.value = source;
        for (const button of group.children) button.setAttribute('aria-pressed', button.dataset.source === source);
        $('dl-license').href = pages[source] || pages.huggingface;
    }
    function inspect(id) {
        const current = () => visible() && id === revision;
        write('dl-folder', '');
        write('dl-room', '正在检查保存目录…');
        timer = setTimeout(async () => {
            if (!current()) return;
            try {
                const info = await nx.download('inspect', parent());
                if (!current()) return;
                const {free, required, total, folder, qwen4} = info;
                enough = required <= free;
                write('dl-hint', qwen4?.message ? html`<p class="note"><span class="${qwen4.status === 'warning' ? 'warn' : ''}">${qwen4.message}</span></p>` : '');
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
        if (pending || !nx.state) return;
        const input = $('dl-parent');
        const source = mode === 'start' && nx.state.download.sources ? $('dl-source').dataset.value : undefined;
        pending = true;
        write('dl-error', '');
        render(nx.state);
        try {
            await nx.download(mode, parent(), source);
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
            <p class="note">可关闭弹窗继续下载。请保持工作台运行，切换下载源前先暂停。</p>`;
    }
    function render(s) {
        if (!visible() || !s?.download) return;
        const d = s.download, running = ['running','pausing'].includes(d.status);
        if (running) {
            $('dl-parent').value = d.parent;
            if (d.source && d.source !== $('dl-source').dataset.value) select(d.source);
        }
        const path = parent(), same = path === d.parent, ready = same && d.status === 'ready';
        const key = JSON.stringify([d.status, d.parent, path]);
        if (phase !== key) {
            phase = key;
            enough = false;
            ++revision;
            clearTimeout(timer);
            if (running || ready) {
                write('dl-folder', d.folder);
                write('dl-room', '');
            } else inspect(revision);
        }
        const locked = running || pending;
        for (const button of $('dl-source').children) button.disabled = locked;
        $('dl-parent').disabled = locked;
        if ($('dl-browse')) $('dl-browse').disabled = locked || nx.busy();
        $('dl-hardware').hidden = running || ready;
        $('dl-origin').hidden = ready;
        $('dl-start').hidden = running || ready;
        $('dl-start').disabled = !enough || pending;
        $('dl-pause').hidden = !running;
        $('dl-pause').disabled = pending || d.status === 'pausing';
        $('dl-use').hidden = !ready;
        $('dl-use').disabled = pending || nx.busy();
        const status = $('dl-status');
        write(status, running ? progress(d) :
            ready ? html`<b class="ok">${ic('check')} 两片权重已通过 SHA-256 校验</b>
                <p class="note">点「配置部署」填入权重目录。选好显卡后预览预算，通过后再启动服务。</p>` :
            same && d.status === 'paused' ? '已暂停。可切换下载源，在原目录继续下载。' :
            same && d.error ? html`<span class="err">${d.error}</span>` : '');
        status.hidden = !status.textContent;
    }
    function open() {
        const s = nx.state, d = s?.download;
        if (!d) return;
        const sources = Object.entries(d.sources || {huggingface:'Hugging Face'});
        nx.modal({title:'Qwen4 35B A3B', sec:'PENGUIN', body:html`<div class="stack" style="overflow-wrap:anywhere">
            <div class="row between"><span class="tag solid">UD-Q6_K_XL</span>
                <span class="small muted">Unsloth · 两片 GGUF · 含 Q8_0 嵌入表</span></div>
            <div id="dl-hardware">${hardware(s)}<div id="dl-hint" aria-live="polite"></div></div>
            <div id="dl-origin">
                <div class="row between" style="margin-bottom:6px"><span class="lab">下载源</span>
                    <a id="dl-license" class="small" target="_blank" rel="noopener noreferrer">查看模型与许可 ↗</a></div>
                <div class="seg" role="group" aria-label="下载源" id="dl-source">
                    ${sources.map(([key,name]) => html`<button data-source="${key}">${name}</button>`)}
                </div>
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
        const input = $('dl-parent');
        input.value = d.parent;
        write('dl-error', '');
        select(d.source || sources[0][0]);
        $('dl-source').onclick = e => {
            const button = e.target.closest('[data-source]');
            if (button) select(button.dataset.source);
        };
        input.oninput = () => { write('dl-error', ''); render(nx.state); };
        if ($('dl-browse')) $('dl-browse').onclick = () => nx.act('pick_weights', {kind:'directory'}, task => {
            if (!visible() || $('dl-parent') !== input || input.disabled) return;
            if (task.result?.weights) { input.value = task.result.weights; input.oninput(); }
            if (task.status === 'error') write('dl-error', task.message);
        });
        $('dl-start').onclick = () => change('start');
        $('dl-pause').onclick = () => change('pause');
        $('dl-use').onclick = () => {
            const next = nx.state?.download;
            if (next?.status !== 'ready' || parent() !== next.parent || nx.busy()) return;
            $('nx-modal').close();
            nxDeploy.picked(next.folder);
            location.hash = 'deploy';
        };
        render(s);
    }
    return {open, render, label};
})();
