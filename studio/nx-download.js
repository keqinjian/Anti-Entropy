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
    const sourceNames = {auto:'自动测速', huggingface:'Hugging Face', modelscope:'ModelScope'};
    const sourceName = key => sourceNames[key] || key || '';
    const fixedLabel = d => ({running:'查看下载', pausing:'查看下载', paused:'继续下载',
        error:'检查下载', ready:'使用已下载的 ' + family(d)}[d?.status] || (supports(d, FLASH) ? '准备模型权重' : '一键下载 Qwen4'));
    const label = d => active(d?.custom) ? '查看模型下载' : fixedLabel(d);
    const parent = () => $('dl-parent').value.trim().replace(/^"(.+)"$/, '$1');
    const visible = () => $('nx-modal').open && $('dl-parent');
    const active = d => d?.status === 'running' || d?.status === 'pausing';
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
    function handoffFocus(origin, target) {
        if (!origin || !target || target.closest('[hidden]')) return;
        const current = document.activeElement;
        if (current === origin ? origin.disabled || origin.closest('[hidden]') :
            !$('nx-modal').contains(current)) target.focus();
    }
    let timer, revision = 0, phase, pending = false, enough = false, variant, retained, previewRequired,
        previewHint, offline = false;

    function budget(s) {
        // Mirror the recommender's single-card choice, including manual limits.
        const c = nxDeploy.base(s) || {}, grants = new Map((c.gpus || []).map(g => [g.gpu, g.vram_mib]));
        const mode = model(selected(s.download)) === FLASH ? 'flash_boost' : 'qwen_boost';
        const known = n => fmt.finite(n) && n >= 0;
        const cards = (s.devices || []).filter(d => nxOpt.deviceCaps(d)[mode] && (!grants.size || grants.has(d.gpu)));
        const limits = cards.map(card => {
            const room = known(card.vram_bytes) ? nxDeploy.gpuRoom(card,c.reserve_mib) : null, grant = grants.get(card.gpu);
            return {card, limit:known(room) && (!grants.size || known(grant)) ? Math.min(room, grants.size ? grant : Infinity) : null};
        });
        const best = limits.filter(x=>x.limit !== null).sort((a,b)=>b.limit-a.limit)[0];
        const {available_bytes, ram_bytes} = s.host || {};
        const hostRam = known(available_bytes) ? available_bytes : ram_bytes;
        return {card:best?.card || cards[0], vram:best && best.limit * 2**20, selected:grants.size,
            ram:known(hostRam) && known(c.ram_mib) ? Math.min(hostRam, c.ram_mib * 2**20) : undefined,
            ramProbeMissing:!known(available_bytes)};
    }
    function hardware(b) {
        const {card,vram,ram,selected,ramProbeMissing} = b;
        const metric = (title, bytes) => html`<div><span class="lab">${title}</span>
            <b class="num sm">${fmt.finite(bytes) ? html`${fmt.gib(bytes)}<small>GiB</small>` : '—'}</b></div>`;
        return html`<div class="metrics">
            ${metric(selected > 1 ? '所选单卡最高上限' : '单卡显存上限', vram)}
            ${metric('可用内存上限', ram)}
        </div>
        ${card ? html`<p class="note">GPU ${card.gpu} · ${fmt.gpu(card)} · 总显存 ${fmt.mem(card.vram_bytes)}${fmt.finite(vram) ? ' · 已扣预留' : ' · 预算待核对'}${fmt.finite(card.free_bytes) ? '' : '，待探测空闲显存'}</p>` : ''}
        ${ramProbeMissing && fmt.finite(ram) ? html`<p class="note">主存空闲量待探测，以上仅为容量与配置上限。</p>` : ''}`;
    }
    function telemetryKey(s,b) {
        // A server readiness hint describes the inventory at inspection time.
        // Avoid reissuing a disk/metadata request for every changing free byte.
        return JSON.stringify([variant,b.card?.gpu,b.vram,b.ram,b.selected,s.host?.available_bytes,
            (s.devices || []).map(d=>[d.gpu,d.vram_bytes,d.sm,nxOpt.deviceCaps(d)])]);
    }
    function advice(s, fallback, b) {
        const {card,vram,ram,selected:grants} = b, flash = model(selected(s.download)) === FLASH;
        if (!card) {
            const note = grants ? '所选显卡缺少此模型的推荐配置。请重新选卡或手动预览。' :
                '当前显卡缺少此模型的推荐配置。请检查设备或手动预览。';
            return {status:'warning', message:note + (flash ? ' Flash Next 支持纯 CPU 命令行推理；Studio 自动部署需兼容显卡。' : '')};
        }
        if (!fmt.finite(vram)) return {status:'warning', message:'单卡显存容量或预算待核对。请重新探测后预览。'};
        if (!vram) return {status:'warning', message:'扣除预留后已无可用显存。请先释放显存或更换显卡。'};
        const general = {message:'当前设备与资源上限仅供参考，实际容量由原生引擎预览核算。'};
        if (!s.download.variants || flash) return fallback || general;
        // The server's general advice uses installed capacity. Use the same
        // 24/30 GiB reference points here with the user's actual allowance.
        if (variant === 'iq3_xxs') {
            if (vram + 64 * 2**20 < 24 * 2**30) return {message:'部分专家可能放在主存。建议从单路 8K 起步，比较「速度优先」与「节省资源」的主存占用和 MTP。'};
        } else if (vram < 30 * 2**30) {
            if (grants > 1) return {message:'Q6 可组合所选显卡。下载后先预览各卡用量，IQ3_XXS 仅使用单卡。'};
            if (!fmt.finite(ram) || ram < 32 * 2**30) return {message:'Q6 单卡可能需分层加载。主存预算有限或待核对时可选更小的 IQ3_XXS，先保留小额锁页。'};
            return {message:'优先精度可选 Q6，预览时比较主存直读方案。想减少专家搬运可试更小的 IQ3_XXS。'};
        }
        return fallback || general;
    }
    function renderHardware(s) {
        const b = budget(s), key = telemetryKey(s,b);
        write('dl-hardware-metrics', hardware(b));
        const hint = advice(s,previewHint?.key === key ? previewHint.value : null,b);
        write('dl-hint', hint?.message ? html`<p class="note"><span class="${hint.status === 'warning' ? 'warn' : ''}">${hint.message}</span></p>` : '');
    }
    function select(source) {
        const d = selected(nx.state.download);
        const group = $('dl-source');
        group.dataset.value = source;
        for (const button of group.children) button.setAttribute('aria-pressed', button.dataset.source === source);
        const commit = d.revisions?.huggingface || (d.source === 'huggingface' && d.revision);
        const flash = model(d) === FLASH;
        const refSource = source === 'auto' ? 'huggingface' : source;
        const url = trustedLink(d.model_url) || (flash ? null : refSource === 'huggingface' && commit && d.quantization ?
            pages.huggingface + '/tree/' + encodeURIComponent(commit) + '/' + encodeURIComponent(d.quantization) :
            pages[refSource] || pages.huggingface);
        const origin = $('dl-license'), license = $('dl-license-exact');
        origin.hidden = !url;
        if (url) origin.href = url;
        else origin.removeAttribute('href');
        write('dl-source-note', source === 'auto' ? '仅在已确认与固定 SHA-256 一致的镜像间测速和故障切换。' :
            Object.keys(d.sources || {}).filter(k => k !== 'auto').length > 1 ? '手动指定来源；中断后可暂停并换源。' : '');
        const exact = trustedLink(d.license_url);
        license.hidden = !exact;
        if (exact) license.href = exact;
        else license.removeAttribute('href');
    }
    function inspect(id) {
        const input = $('dl-parent');
        const current = () => visible() && id === revision && $('dl-parent') === input;
        retained = previewRequired = previewHint = null;
        write('dl-folder', '');
        write('dl-room', '正在检查保存目录…');
        timer = setTimeout(async () => {
            if (!current()) return;
            try {
                const key = nxOpt.inventoryIssue(nx.state) ? null : telemetryKey(nx.state,budget(nx.state));
                const info = await nx.download('inspect', parent(), $('dl-source').dataset.value, variant);
                if (!current()) return;
                const {free, required, total, folder} = info;
                enough = fmt.finite(required) && fmt.finite(free) && required <= free;
                previewRequired = required;
                retained = Math.max(0, total - required);
                if (key && !nxOpt.inventoryIssue(nx.state)) previewHint = {key,value:info.readiness || info.flash || info.qwen4};
                write('dl-folder', folder);
                write('dl-room', html`磁盘可用 ${fmt.mem(free)} · 还需下载 ${fmt.mem(required)}
                    ${enough ? '' : html`<b class="err">空间不足，请换目录。</b>`}`);
                write('dl-start', required === 0 ? '校验已有权重' : required < total ? '继续下载' : '开始下载');
                render(nx.state);
            } catch (e) {
                if (current()) write('dl-room', html`<span class="err">${e.message}</span>`);
            }
        }, 250);
    }
    async function change(mode) {
        if (pending || !nx.state) return;
        const d = selected(nx.state.download), reverify = mode === 'reverify', start = mode === 'start' || reverify;
        const readyHere = d.status === 'ready' && parent() === d.parent;
        if (start && (active(nx.state.download.custom) || (reverify ? !readyHere : !enough))) return;
        const input = $('dl-parent'), control = $('dl-'+mode);
        const focused = document.activeElement === control ? control : null;
        const source = start && d.sources ? (reverify ? d.source : $('dl-source').dataset.value) : undefined;
        const operation = reverify || mode === 'start' && previewRequired === 0 ? 'verify' : mode;
        pending = true;
        write('dl-error', '');
        render(nx.state);
        try {
            await nx.download(operation, parent(), source, variant);
        } catch (e) {
            if (visible() && $('dl-parent') === input) write('dl-error', e.message);
            else nx.notice(e.message);
        } finally {
            pending = false;
            // A local-only check can fail with the same status and directory
            // as before. Refresh preflight anyway so the next action matches
            // today's bytes rather than the already-consumed zero-byte check.
            if (start && visible() && $('dl-parent') === input) phase = null;
            render(nx.state);
            if (visible() && $('dl-parent') === input && nx.state)
                handoffFocus(focused, $('dl-error').textContent ? $('dl-error') : $('dl-status').hidden ? input : $('dl-status'));
        }
    }
    function remaining(seconds) {
        if (!fmt.finite(seconds) || seconds < 0) return '';
        if (seconds < 60) return '不到 1 分钟';
        const minutes = Math.ceil(seconds / 60);
        return minutes >= 60 ? Math.floor(minutes / 60) + ' 小时 ' + minutes % 60 + ' 分钟' : minutes + ' 分钟';
    }
    function kind(d) {
        if (d.phase_kind) return d.phase_kind;
        if (d.phase?.includes('校验本地')) return 'verify';
        if (d.phase?.includes('下载并校验')) return 'download';
        return '';
    }
    function probeDetails(d) {
        const probes = Array.isArray(d.probes) ? d.probes.map(p=>[p.source,p]) : Object.entries(d.probes || {});
        if (!probes.length) return '';
        return html`<div class="dl-probes small">
            ${probes.map(([key, p]) => {
                const speed = typeof p === 'number' ? p : p?.bytes_s ?? p?.network_bytes_s;
                const status = {partial:'样本未完成',no_range:'不支持续传',mismatch:'文件范围不符',unavailable:'暂不可用'}[p?.status];
                return html`<span>${sourceName(key)} · ${fmt.finite(speed) && speed > 0 ?
                    fmt.mem(speed) + '/s' + (status ? '（'+status+'）' : '') : status || p?.error || p?.message || '未测得速度'}</span>`;
            })}
        </div>`;
    }
    function progress(d, custom = false) {
        const percent = fmt.dec(fmt.pct(d.done, d.total), 1), phaseKind = kind(d);
        const speed = d.network_bytes_s ?? d.bytes_s;
        const network = d.status === 'running' && phaseKind === 'download' && speed > 0;
        const eta = network && remaining(d.eta_seconds);
        const phase = d.status === 'pausing' ? '正在暂停，保留进度…' : d.phase ||
            ({probe:'正在测速', verify:'正在校验本地文件', connect:'正在连接', download:'正在下载', retry:'正在重新连接'}[phaseKind] || '正在准备');
        const fileName = d.current_file || d.file_name;
        const fileTotal = d.file_total ?? d.file_size;
        const filePct = fmt.finite(d.file_done) && fileTotal > 0 && fmt.dec(fmt.pct(d.file_done,fileTotal), 1);
        const hashed = d.file_hashed ?? d.file_verified;
        const hashProgress = fmt.finite(hashed) && hashed >= 0 && fmt.finite(fileTotal) && fileTotal > 0;
        const hashPercent = hashProgress && fmt.dec(fmt.pct(hashed,fileTotal),1);
        const verifyEta = d.status === 'running' && hashProgress && d.file_done === fileTotal && hashed < fileTotal && d.verify_bytes_s > 0 &&
            remaining((fileTotal-hashed)/d.verify_bytes_s);
        const allSaved = fmt.finite(d.done) && d.total > 0 && d.done >= d.total;
        const origin = d.active_source || (d.source !== 'auto' ? d.source : null);
        return html`<div class="dl-progress">
            <div class="row between"><b>${phase}</b><span class="mono">已保存 ${percent}%</span></div>
            <div class="bar tall ticks" style="margin:8px 0" role="progressbar" aria-label="总体传输及已保留进度" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${percent}">
                <i class="acc" style="width:${percent}%"></i></div>
            <div class="row between small mono"><span>已保存 ${fmt.mem(d.done)} / ${fmt.mem(d.total)}</span>
                <span>${network ? fmt.dec(speed / 2**20, 1) + ' MiB/s' : ''}</span></div>
            ${eta ? html`<p class="small">预计剩余 ${eta}</p>` : ''}
            ${allSaved ? html`<p class="small warn">${d.verified === d.total ? '所有文件已校验，等待最终确认。' : '数据已全部保存，仍需完成完整性校验与最终确认。'}</p>` : ''}
            ${origin ? html`<p class="small muted">${phaseKind === 'probe' && !d.probe_reason ? '测试来源' : '当前来源'}：${sourceName(origin)}${d.source === 'auto' ? ' · 自动模式' : ''}</p>` : ''}
            ${fileName || d.file_count && d.file_index > 0 ? html`<p class="small mono dl-file-name">
                ${d.file_count && d.file_index > 0 ? d.file_index + '/' + d.file_count + ' · ' : ''}${fileName}${filePct && phaseKind !== 'verify' ? ' · 已保存 '+filePct+'%' : ''}</p>` : ''}
            ${phaseKind === 'verify' ? html`<div class="small">
                <div class="row between"><b>本地文件校验</b><span class="mono">${hashProgress ? hashPercent+'%' : '—'}</span></div>
                ${hashProgress ? html`<div class="bar" role="progressbar" aria-label="当前文件校验读取进度" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${hashPercent}">
                    <i class="acc" style="width:${hashPercent}%"></i></div>` : ''}
                <p class="small muted">${fmt.finite(hashed) ? '已读取校验 '+fmt.mem(hashed) : '正在读取本地文件'}${hashProgress ? ' / '+fmt.mem(fileTotal) : ''}
                    ${d.verify_bytes_s > 0 ? ' · '+fmt.mem(d.verify_bytes_s)+'/s' : ''}，不计入网络速度。</p>
                ${verifyEta ? html`<p class="small muted">当前文件校验预计剩余 ${verifyEta}</p>` : ''}
            </div>` : ''}
            ${phaseKind === 'retry' ? html`<p class="small warn">${d.retry_reason || '连接中断，正在准备恢复'}
                ${fmt.finite(d.retry_in_seconds) ? ' · '+d.retry_in_seconds+' 秒后重试' : ''}
                ${d.attempt && d.max_attempts ? ' · '+d.attempt+'/'+d.max_attempts : ''}</p>` : ''}
            ${probeDetails(d)}
            ${d.probe_reason ? html`<p class="small muted">${d.probe_reason}</p>` : ''}
            <p class="note">可关闭弹窗继续下载。请保持工作台运行。${!custom && Object.keys(d.sources || {}).filter(k => k !== 'auto').length > 1 ? '手动换源前请先暂停。' : ''}</p>
        </div>`;
    }
    function savedProgress(d, bytes, custom = false) {
        return html`<b class="${d.status === 'error' ? 'err' : ''}">${d.status === 'error' ? d.error || '下载中断' : kind(d) === 'verify' ? '校验已暂停' : '已暂停'}</b>
            ${fmt.finite(bytes) ? html`<p class="small mono">本地已保留 ${fmt.mem(bytes)} / ${fmt.mem(d.total)}</p>
                <div class="bar" role="progressbar" aria-label="已保留进度" aria-valuenow="${fmt.dec(fmt.pct(bytes,d.total),1)}"><i class="acc" style="width:${fmt.pct(bytes,d.total)}%"></i></div>` :
                d.retained_known === false ? html`<p class="small warn">无法核对已保留大小，请检查目录。</p>` : ''}
            ${d.status === 'paused' && kind(d) === 'verify' ? html`<p class="note">继续时会重新读取本地文件进行校验；保存进度不代表已通过完整性校验。</p>` : ''}
            <p class="note">${custom ? '继续下载会使用此前确认的仓库版本、文件和下载源。' :
                '在原目录继续即可保留进度。' + (Object.keys(d.sources || {}).filter(k=>k !== 'auto').length > 1 ? '可选择其他已验证的同文件来源。' : '')}</p>`;
    }
    function render(s) {
        if (!customVisible() && !visible()) return;
        if (!s?.download) {
            if (!offline) {
                offline = true;
                phase = null;
                enough = false;
                previewRequired = null;
                ++revision;
                clearTimeout(timer);
                if (custom) { clearTimeout(custom.timer); ++custom.previewVersion; custom.info = null; }
                write(customVisible() ? 'mdl-error' : 'dl-error','管理端连接中断；重新连接后可继续操作。');
            }
            for (const node of document.querySelectorAll('#nx-modal-body button, #nx-modal-body input, #nx-modal-actions button')) node.disabled = true;
            return;
        }
        if (offline) {
            offline = false;
            // Enable only controls which do not have an outstanding busy state;
            // normal rendering below recalculates availability and disk checks.
            if (customVisible()) {
                write('mdl-error','');
                $('dl-recommended').disabled = $('dl-other').disabled = false;
                for (const button of $('mdl-search-results').children) button.disabled = false;
                if (custom.mode === 'new' && custom.lookup && custom.source) previewCustom(custom);
            } else {
                write('dl-error','');
                if ($('dl-other')) $('dl-other').disabled = $('dl-recommended').disabled = false;
            }
        }
        if (customVisible()) return renderCustom(s);
        if (active(s.download) && variant !== s.download.variant) choose(s.download);
        const d = selected(s.download), running = active(d);
        if (running) {
            $('dl-parent').value = d.parent;
            if (d.source && d.source !== $('dl-source').dataset.value) select(d.source);
        }
        const path = parent(), same = path === d.parent, ready = same && d.status === 'ready';
        const key = JSON.stringify([variant, d.status, d.parent, path, $('dl-source').dataset.value]);
        if (phase !== key) {
            phase = key;
            enough = false;
            previewRequired = null;
            ++revision;
            clearTimeout(timer);
            write('dl-hint', '');
            if (running || ready) {
                write('dl-folder', d.folder);
                write('dl-room', '');
            } else inspect(revision);
        }
        const customRunning = active(s.download.custom);
        const locked = running || pending;
        for (const button of document.querySelectorAll('#dl-source button, #dl-variants button')) button.disabled = locked;
        $('dl-parent').disabled = locked;
        if ($('dl-browse')) $('dl-browse').disabled = locked || nx.busy();
        const stale = nxOpt.inventoryIssue(s);
        $('dl-hardware').hidden = running || ready || !!stale;
        $('dl-inventory-note').hidden = running || ready || !stale;
        if (stale) {
            previewHint = null;
            write('dl-hint', '');
        } else if (!running && !ready) renderHardware(s);
        $('dl-origin').hidden = ready;
        $('dl-start').hidden = running || ready;
        $('dl-start').disabled = !enough || pending || customRunning;
        $('dl-pause').hidden = !running;
        $('dl-pause').disabled = pending || d.status === 'pausing';
        $('dl-reverify').hidden = !ready;
        $('dl-reverify').disabled = pending || customRunning;
        $('dl-use').hidden = !ready;
        $('dl-use').disabled = pending || nx.busy();
        const status = $('dl-status');
        write(status, customRunning ? html`<b>另一项模型下载正在进行。</b><p class="note">请先在自由下载中暂停或等待它完成。</p>` :
            running ? progress(d) :
            ready ? html`<b class="ok">${ic('check')} ${family(d)} 权重已通过 SHA-256 校验</b>
                <p class="note">点「配置部署」填入权重目录。选好显卡后预览预算，通过后再启动服务。</p>` :
            same && ['paused','error'].includes(d.status) ? savedProgress(d, retained ?? (d.retained_known === true ? d.done : null)) : '');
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
        if (d.auto_source && !sources.some(([k]) => k === 'auto')) sources.unshift(['auto',sourceNames.auto]);
        const keys = sources.map(([key]) => key);
        const defaultSource = d.status === 'idle' && keys.includes('auto') ? 'auto' : d.source;
        write('dl-source', sources.map(([key,name]) => html`<button data-source="${key}">${name}</button>`));
        select([saved?.source, defaultSource, keys[0]].find(s => keys.includes(s)));
    }
    function open(preferredModel, fixedOnly = false) {
        const s = nx.state, d = s?.download;
        if (!d) return;
        offline = false;
        if (!fixedOnly && !preferredModel && active(d.custom)) return openCustom();
        const variants = options(d);
        nx.modal({title:supports(d, FLASH) ? '模型权重准备' : 'Qwen4 35B A3B', sec:'PENGUIN', body:html`<div class="stack" style="overflow-wrap:anywhere">
            ${d.custom ? tabs(false) : ''}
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
                <p class="note" id="dl-source-note"></p>
            </div>
            <div><div class="row between" style="margin-bottom:6px"><label for="dl-parent" class="lab">保存到</label>
                ${s.capabilities.pick_weights ? html`<button id="dl-browse" class="b sm ghost">${ic('folder')} 换目录</button>` : ''}</div>
                <input id="dl-parent" class="mono" spellcheck="false" dir="auto">
                <div class="mono small faint" id="dl-folder" style="margin-top:6px"></div>
                <div class="small" id="dl-room" aria-live="polite"></div>
            </div>
            <div id="dl-status" class="small" tabindex="-1" hidden></div>
            <div><div class="err small" id="dl-error" role="alert" tabindex="-1"></div>
                <div class="row"><span class="spacer"></span>
                    <button class="b" id="dl-pause" hidden>暂停</button>
                    <button class="b pri" id="dl-start" disabled>开始下载</button>
                    <button class="b" id="dl-reverify" hidden>重新校验</button>
                    <button class="b pri" id="dl-use" hidden>配置部署 ${ic('arrow')}</button>
                </div></div>
        </div>`});
        phase = null;
        const input = $('dl-parent'), edits = new Map();
        choose(active(d) || fixedOnly ? d : preferredModel ? (variants.find(v => model(v) === preferredModel) || d) :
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
            if (button) { select(button.dataset.source); render(nx.state); }
        };
        if ($('dl-other')) $('dl-other').onclick = openCustom;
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
        $('dl-reverify').onclick = () => change('reverify');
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
    // Free-form downloads use a separate, frozen manifest. A downloaded file is not
    // evidence that the native engine can load it, and it never enters deployment here.
    const customVisible = () => $('nx-modal').open && $('mdl-repo');
    const tabs = custom => html`<div class="seg" role="group" aria-label="下载类型">
        <button type="button" id="dl-recommended" aria-pressed="${!custom}">推荐权重</button>
        <button type="button" id="dl-other" aria-pressed="${custom}">自由下载</button>
    </div>`;
    let custom;
    const sameDialog = c => custom === c && customVisible() && $('mdl-repo') === c.node;
    const knownSources = ['huggingface','modelscope'], maxSelection = 1024;
    const sha256 = f => {
        const digest = f?.sha256 || (f?.algorithm === 'sha256' ? f.digest : '');
        return typeof digest === 'string' && /^[0-9a-f]{64}$/i.test(digest) ? digest.toLowerCase() : null;
    };
    const hash = f => sha256(f) || f?.digest || '';
    const supportedFile = f => f && fmt.finite(f.size) && f.size >= 0 && (sha256(f) ||
        (f.algorithm === 'git-sha1' && typeof f.digest === 'string' && /^[0-9a-f]{40}$/i.test(f.digest)));
    function fileRows(c) {
        return c.entries.filter(e=>e.path.toLowerCase().includes($('mdl-filter').value.trim().toLowerCase()));
    }
    const filesAt = (c,k) => c.lookup?.sources?.[k]?.files || [];
    function chooseFiles(c, lookup) {
        const entries = new Map();
        for (const k of knownSources) for (const f of lookup.sources?.[k]?.files || []) {
            if (typeof f.path !== 'string') continue;
            if (!entries.has(f.path)) entries.set(f.path,{path:f.path});
            entries.get(f.path)[k] = f;
        }
        c.lookup = lookup;
        c.entries = [...entries.values()].sort((a,b) => a.path.localeCompare(b.path));
        c.paths = new Set();
        c.source = null;
        c.autoRejected = false;
    }
    function alignment(c) {
        const chosen = c.entries.filter(e => c.paths.has(e.path));
        const counts = Object.fromEntries(knownSources.map(k => [k,chosen.filter(e=>supportedFile(e[k])).length]));
        const totals = Object.fromEntries(knownSources.map(k => [k,chosen.reduce((n,e)=>n+(e[k]?.size || 0),0)]));
        let different = 0, unknown = 0;
        for (const e of chosen) {
            const a = e.huggingface, b = e.modelscope;
            if (!a || !b || a.size !== b.size || (sha256(a) && sha256(b) && sha256(a) !== sha256(b))) different++;
            else if (!sha256(a) || !sha256(b)) unknown++;
        }
        return {chosen, counts, totals, different, unknown,
            equal:chosen.length > 0 && !different && !unknown && !c.autoRejected};
    }
    function compactHash(value) {
        return value?.length > 20 ? value.slice(0,10)+'…'+value.slice(-8) : value;
    }
    function fileMetadata(entry) {
        const a = entry.huggingface, b = entry.modelscope;
        if (a && b && a.size === b.size && sha256(a) && sha256(a) === sha256(b))
            return html`<span class="ok">双站 SHA-256 一致${a.sha256_origin === 'computed_git_blob' || b.sha256_origin === 'computed_git_blob' ? '（含小文件实算）' : ''}</span> · ${fmt.mem(a.size)} · <span class="mono" title="${sha256(a)}">${compactHash(sha256(a))}</span>`;
        return knownSources.map(k=>{
            const f = entry[k], digest = hash(f);
            // Git blob IDs identify the pinned Git object, not its SHA-256 content hash.
            return html`<span>${k === 'huggingface' ? 'HF' : 'MS'}：${f ?
                html`${fmt.mem(f.size)} · ${digest ? html`<span class="mono" title="${sha256(f) ? 'SHA-256' : 'Git blob SHA-1'}: ${digest}">${sha256(f) ? '' : 'Git '}${compactHash(digest)}</span>` : '未提供可核验哈希'}` :
                '站点无此文件'}</span>`;
        });
    }
    function digestDetails(entry) {
        const digests = knownSources.filter(k=>hash(entry[k]));
        if (!digests.length) return '';
        return html`<details class="dl-hash-details">
            <summary aria-label="完整摘要：${entry.path}">完整摘要</summary>
            ${digests.map(k=>{
                const f = entry[k], digest = hash(f);
                return html`<div><span class="small muted">${sourceName(k)} · ${sha256(f) ? 'SHA-256' : 'Git blob SHA-1'}</span>
                    <button type="button" class="b sm ghost" data-copy="${digest}" aria-label="复制 ${sourceName(k)} 完整摘要">复制</button>
                    <code>${digest}</code></div>`;
            })}
        </details>`;
    }
    function completeShards(c) {
        // GGUF split names carry both their ordinal and expected count. Only
        // offer a complete group present in the catalog; never guess filenames.
        const groups = new Map();
        for (const e of c.entries) {
            const match = /^(.*)-(\d{5})-of-(\d{5})(\.gguf)$/i.exec(e.path);
            if (!match || !knownSources.some(k=>supportedFile(e[k]))) continue;
            const [_,stem,ordinal,total,ext] = match, count = +total, index = +ordinal;
            if (count < 2 || count > maxSelection || index < 1 || index > count) continue;
            const key = stem+'-of-'+total+ext;
            if (!groups.has(key)) groups.set(key,{count,files:[],selected:false});
            const group = groups.get(key);
            group.files.push(e.path);
            group.selected ||= c.paths.has(e.path);
        }
        return [...groups.values()].filter(g=>g.selected && g.files.length === g.count)
            .flatMap(g=>g.files.filter(path=>!c.paths.has(path)));
    }
    function addFiles(c, paths) {
        const combined = new Set([...c.paths,...paths]);
        if (combined.size > maxSelection) {
            write('mdl-file-error',`单次最多选择 ${maxSelection} 个文件；请缩小筛选范围或清空部分选择。`);
            drawFiles(c);
            return false;
        }
        if (combined.size === c.paths.size) return false;
        c.paths = combined;
        return true;
    }
    function drawFiles(c) {
        if (!sameDialog(c) || !c.lookup) return;
        const filtered = fileRows(c), shown = filtered.slice(0,100);
        const rows = shown.map((e,i)=>html`<div class="dl-catalog-file">
            <input id="mdl-file-${i}" type="checkbox" data-dl-file="${i}" ${attr('checked',c.paths.has(e.path))}
                ${attr('disabled',!knownSources.some(k=>supportedFile(e[k])))}>
            <div><label for="mdl-file-${i}"><b>${e.path}</b><span class="dl-file-info small muted">${fileMetadata(e)}</span></label>
                ${digestDetails(e)}</div>
        </div>`);
        write('mdl-files', rows.length ? rows : html`<p class="note">没有符合筛选条件的文件。</p>`);
        c.shown = shown;
        write('mdl-file-count', `已选 ${c.paths.size} 项 · 显示 ${shown.length}/${filtered.length}`);
        $('mdl-all').disabled = c.pending || !filtered.some(e=>knownSources.some(k=>supportedFile(e[k])));
        $('mdl-none').disabled = c.pending || !c.paths.size;
        const shards = completeShards(c);
        $('mdl-shards').hidden = !shards.length;
        $('mdl-shards').disabled = c.pending || !shards.length;
        $('mdl-shards').textContent = '补选 '+shards.length+' 个分片';
    }
    function drawSources(c) {
        if (!c.lookup) return;
        const a = alignment(c), n = a.chosen.length;
        const enabled = k => n > 0 && a.counts[k] === n;
        const hint = !n ? '请勾选需要下载的文件。' : a.equal ?
            '所选文件的路径、大小与 SHA-256 在两站完全一致，可自动测速和切换来源。' :
            `${a.different ? a.different + ' 项文件的哈希、大小不同或缺失。' : ''}${a.unknown ? a.unknown + ' 项缺少可比的 SHA-256。' : ''}${c.autoRejected ? '管理端未确认镜像完全一致。' : ''}请选择一个能够提供所有所选文件的来源；不会跨站混用。${!knownSources.some(enabled) ? '若两站均不满足，请调整所选文件。' : ''}`;
        const autoFocused = document.activeElement?.id === 'mdl-source-auto';
        write('mdl-alignment', html`<p class="note ${n ? (a.equal ? 'ok' : 'warn') : ''}">${hint}</p>`);
        write('mdl-sources', html`
            ${a.equal ? html`<button id="mdl-source-auto" type="button" data-model-source="auto" aria-pressed="${c.source === 'auto'}">${sourceNames.auto}</button>` : ''}
            ${knownSources.map(k => html`<button id="mdl-source-${k}" type="button" data-model-source="${k}" aria-pressed="${c.source === k}" ${attr('disabled',!enabled(k))}>
                ${sourceName(k)} <small>${a.counts[k]}/${n} 可核验</small></button>`)}
        `);
        // A rejected automatic comparison removes its focused button; take the
        // user to an available manual choice instead of losing the keyboard cursor.
        if (autoFocused && !a.equal)
            ($('mdl-sources').querySelector('button:not([disabled])') || $('mdl-filter')).focus({preventScroll:true});
        write('mdl-source-details', knownSources.map(k=>{
            const origin = c.lookup.sources?.[k];
            const repo = c.lookup.repo?.split('/').map(encodeURIComponent).join('/');
            const link = repo ? trustedLink((k === 'huggingface' ? 'https://huggingface.co/' : 'https://modelscope.cn/models/')+repo) : null;
            return html`<div><b>${sourceName(k)}</b> <span class="small muted">${filesAt(c,k).length} 个文件</span>
                ${link && !origin?.error ? html`<a class="small" href="${link}" target="_blank" rel="noopener noreferrer">查看仓库与许可 ↗</a>` : ''}
                ${origin?.revision ? html`<p class="mono small muted">${origin.revision}</p>` : ''}
                ${n && a.counts[k] ? html`<p class="small">所选文件大小 ${fmt.mem(a.totals[k])}</p>` : ''}
                ${origin?.error ? html`<p class="small err">${origin.error}</p>` : ''}</div>`;
        }));
    }
    const customParent = () => $('mdl-parent').value.trim().replace(/^"(.+)"$/, '$1');
    function planArgs(c) {
        return {lookup_id:c.lookup.lookup_id, paths:[...c.paths].sort(), source:c.source, parent:customParent()};
    }
    function previewCustom(c) {
        if (!sameDialog(c)) return;
        clearTimeout(c.timer);
        const version = ++c.previewVersion;
        c.info = null;
        write('mdl-folder','');
        write('mdl-preview','');
        $('mdl-start').disabled = true;
        if (!c.lookup || !c.paths.size || !c.source || !customParent()) return;
        write('mdl-preview','正在检查保存目录及所选文件…');
        const args = planArgs(c);
        c.timer = setTimeout(async ()=>{
            try {
                const data = await nx.modelDownload('inspect',args);
                if (!sameDialog(c) || c.previewVersion !== version || c.mode !== 'new') return;
                if (args.source === 'auto' && data.comparison?.status !== 'equal') {
                    c.autoRejected = true;
                    c.source = null;
                    drawSources(c);
                    write('mdl-preview',html`<span class="warn">${data.comparison?.reason || '无法确认两站文件一致。'} 请手动选择来源。</span>`);
                    return;
                }
                c.info = data;
                write('mdl-folder',data.folder);
                const enough = fmt.finite(data.required) && fmt.finite(data.free) && data.required <= data.free;
                write('mdl-preview',html`已选 ${fmt.mem(data.total)} · 还需下载 ${fmt.mem(data.required)} · 磁盘可用 ${fmt.mem(data.free)}
                    ${enough ? '' : html`<b class="err">空间不足或无法核对，请换目录。</b>`}`);
                $('mdl-start').textContent = data.required === 0 && !data.missing_empty ? '校验已有文件' : data.required < data.total ? '继续下载' : '开始下载';
                renderCustom(nx.state);
            } catch (e) {
                if (!sameDialog(c) || c.previewVersion !== version) return;
                write('mdl-preview',html`<span class="err">${e.message}</span>`);
            }
        },250);
    }
    function changeFiles(c) {
        if (!sameDialog(c)) return;
        c.autoRejected = false;
        write('mdl-file-error','');
        const a = alignment(c);
        // Different or incompletely identified selections always require a new
        // deliberate source choice, not a remembered mirror from another file set.
        c.source = a.equal ? (knownSources.includes(c.source) ? c.source : 'auto') : null;
        drawFiles(c);
        drawSources(c);
        previewCustom(c);
    }
    async function lookupCustom(c) {
        if (!sameDialog(c) || c.pending || !nx.state) return;
        const repo = c.node.value.trim();
        if (!repo) return;
        const fromResult = $('mdl-search-results').contains(document.activeElement);
        c.pending = true;
        c.lookup = null;
        c.info = null;
        c.source = null;
        c.paths = new Set();
        c.entries = [];
        clearTimeout(c.timer);
        ++c.previewVersion;
        write('mdl-error','');
        write('mdl-search-results','');
        const search = !repo.includes('/');
        write('mdl-lookup-status',search ? '正在查找两站公开模型…' : '正在查询两个站点的公开文件清单…');
        renderCustom(nx.state);
        try {
            const result = await nx.modelDownload(search ? 'search' : 'lookup', search ? {query:repo} : {repo});
            if (!sameDialog(c) || c.node.value.trim() !== repo) return;
            if (search) {
                c.results = (result.results || []).filter(r=>typeof r.repo === 'string');
                write('mdl-lookup-status',c.results.length ? '选择具体仓库，查询两个站点的文件与哈希。' : '未找到模型。也可直接填写完整仓库名。');
                write('mdl-search-results',c.results.map((r,i)=>html`<button class="b ghost" type="button" data-model-result="${i}">
                    <span>${r.repo}</span><span class="small muted">${(r.sources || []).map(sourceName).join(' · ')}</span></button>`));
                return;
            }
            if (!result.lookup_id) throw Error('管理端未返回有效的模型查询标识。');
            chooseFiles(c,result);
            write('mdl-lookup-status', c.entries.length ? '请选择所需文件，留意仓库许可。' : '未找到可下载的文件。');
            drawFiles(c);
            drawSources(c);
        } catch(e) {
            if (sameDialog(c)) write('mdl-lookup-status',html`<span class="err">${e.message}</span>`);
        } finally {
            c.pending = false;
            if (sameDialog(c)) {
                renderCustom(nx.state);
                // Selecting a result removes that focused button. Only hand
                // focus onward if the user has not moved to another control.
                if (fromResult && c.mode === 'new' && nx.state && !$('nx-modal').contains(document.activeElement))
                    (c.lookup && c.entries.length ? $('mdl-filter') : c.node).focus();
            }
        }
    }
    function newCustom(c, d) {
        if (!sameDialog(c) || active(d) || c.pending || !nx.state) return;
        const focused = document.activeElement === $('mdl-new') ? $('mdl-new') : null;
        c.mode = 'new';
        c.lookup = null;
        c.source = null;
        c.info = null;
        c.paths = new Set();
        c.entries = [];
        clearTimeout(c.timer);
        ++c.previewVersion;
        c.node.value = '';
        $('mdl-parent').value = d?.parent || nx.state.download.parent || '';
        $('mdl-filter').value = '';
        write('mdl-error','');
        write('mdl-lookup-status','');
        write('mdl-file-error','');
        write('mdl-search-results','');
        write('mdl-preview','');
        write('mdl-folder','');
        renderCustom(nx.state);
        handoffFocus(focused,c.node);
    }
    function renderCustom(s) {
        if (!customVisible() || !s?.download?.custom || !custom) return;
        const c = custom, d = s.download.custom, running = active(d), fixedRunning = active(s.download);
        if (running && c.mode === 'new') {
            c.mode = 'saved';
            clearTimeout(c.timer);
            ++c.previewVersion;
        }
        const saved = c.mode === 'saved', hasJob = !!d.repo && d.status !== 'idle';
        $('mdl-form').hidden = saved;
        $('mdl-job').hidden = !saved;
        $('mdl-catalog').hidden = !c.lookup;
        $('mdl-repo').disabled = c.pending;
        $('mdl-lookup').disabled = c.pending || !c.node.value.trim();
        $('mdl-lookup').textContent = c.node.value.includes('/') ? '查询文件' : '搜索模型';
        $('mdl-filter').disabled = c.pending;
        $('mdl-parent').disabled = c.pending;
        if ($('mdl-browse')) $('mdl-browse').disabled = c.pending || nx.busy();
        if (!saved && c.lookup) {
            const a = alignment(c), n = a.chosen.length;
            for (const button of $('mdl-sources').children) button.disabled = c.pending ||
                (button.dataset.modelSource === 'auto' ? !a.equal : !n || a.counts[button.dataset.modelSource] !== n);
            for (const input of $('mdl-files').querySelectorAll('input[data-dl-file]')) {
                const file = c.shown?.[Number(input.dataset.dlFile)];
                input.disabled = c.pending || !file || !knownSources.some(k=>supportedFile(file[k]));
            }
            $('mdl-all').disabled = c.pending || !fileRows(c).some(e=>knownSources.some(k=>supportedFile(e[k])));
            $('mdl-none').disabled = c.pending || !c.paths.size;
            $('mdl-shards').disabled = c.pending || $('mdl-shards').hidden;
        }
        $('mdl-start').disabled = c.pending || fixedRunning || !c.source || !c.info ||
            !fmt.finite(c.info.required) || !fmt.finite(c.info.free) || c.info.required > c.info.free;
        $('mdl-start').hidden = saved || !c.lookup;
        $('mdl-pause').hidden = !saved || !running;
        $('mdl-pause').disabled = c.pending || d.status === 'pausing';
        $('mdl-resume').hidden = !saved || !['paused','error'].includes(d.status);
        $('mdl-resume').disabled = c.pending || fixedRunning;
        $('mdl-reverify').hidden = !saved || d.status !== 'ready';
        $('mdl-reverify').disabled = c.pending || fixedRunning;
        $('mdl-new').hidden = !saved || running || !hasJob;
        $('mdl-new').disabled = c.pending;
        $('mdl-existing').hidden = saved || !hasJob;
        $('mdl-existing').disabled = c.pending;
        write('mdl-other-task',fixedRunning && (!saved || !running) ?
            html`<p class="note warn">推荐权重正在下载。可先查看文件清单；开始或恢复前请等待当前任务结束。</p>` : '');
        if (!saved) return;
        const status = running ? progress(d,true) :
            d.status === 'ready' ? html`<b class="ok">${ic('check')} 文件已保存并校验完成</b>
                <p class="note">这些文件来自用户选择的公开仓库，未经过逆熵兼容性检查；不会自动用于部署。</p>` :
            ['paused','error'].includes(d.status) ? savedProgress(d, d.retained_known === false ? null : d.retained ?? d.done, true) :
            html`<p class="note">正在刷新任务状态…</p>`;
        const jobFiles = Array.isArray(d.files) ? d.files : [];
        write('mdl-job-meta', html`<div>
            <span class="lab">当前任务</span><h3>${d.repo || '模型下载'}</h3>
            ${d.folder ? html`<p class="small mono dl-file-name">${d.folder} <button type="button" class="b sm ghost" data-copy="${d.folder}">复制目录</button></p>` : ''}
            <p class="small muted">${jobFiles.length ? jobFiles.length + ' 个文件 · ' : ''}${fmt.mem(d.total)}${d.source ? ' · '+sourceName(d.source) : ''}</p>
            ${jobFiles.length ? html`<details><summary class="small muted">已确认的文件与版本</summary>
                ${Object.entries(d.revisions || {}).map(([source,rev])=>html`<p class="small mono dl-file-name">${sourceName(source)} · ${rev}</p>`)}
                <ul class="dl-job-files">${jobFiles.slice(0,100).map(f=>html`<li>${typeof f === 'string' ? f : f.path}${fmt.finite(f.size) ? ' · '+fmt.mem(f.size) : ''}</li>`)}</ul>
                ${jobFiles.length > 100 ? html`<p class="small muted">另有 ${jobFiles.length - 100} 个已选择的文件。</p>` : ''}</details>` : ''}
        </div>`);
        write('mdl-job-status', status);
    }
    async function customAction(c, mode) {
        if (!sameDialog(c) || c.pending || !nx.state) return;
        const control = $('mdl-'+mode);
        if (!control || control.hidden || control.disabled) return;
        const focused = document.activeElement === control ? control : null;
        const args = mode === 'start' ? planArgs(c) : {job_id:nx.state.download.custom.job_id};
        const operation = mode === 'reverify' ? 'verify' : mode === 'start' && c.info.required === 0 && !c.info.missing_empty ? 'verify_selection' : mode;
        let recheck = false;
        c.pending = true;
        write('mdl-error','');
        renderCustom(nx.state);
        try {
            await nx.modelDownload(operation,args);
            if (sameDialog(c)) c.mode = 'saved';
        } catch(e) {
            recheck = operation === 'verify_selection';
            if (sameDialog(c)) write('mdl-error', e.message);
            else nx.notice(e.message);
        } finally {
            c.pending = false;
            if (sameDialog(c)) {
                if (recheck && c.mode === 'new' && nx.state) previewCustom(c);
                drawFiles(c); drawSources(c); renderCustom(nx.state);
                if (nx.state) handoffFocus(focused, $('mdl-error').textContent ? $('mdl-error') :
                    c.mode === 'saved' ? $('mdl-job-status') : $('mdl-preview'));
            }
        }
    }
    function openCustom() {
        const s = nx.state, d = s?.download?.custom;
        if (!d) return;
        offline = false;
        nx.modal({title:'自由下载模型',sec:'PENGUIN',wide:true,body:html`<div class="stack dl-custom">
            ${tabs(true)}
            <div id="mdl-job" class="stack" hidden><div id="mdl-job-meta"></div><div id="mdl-job-status" tabindex="-1"></div></div>
            <div id="mdl-form" class="stack">
                <div>
                    <label for="mdl-repo" class="lab">公开模型仓库</label>
                    <div class="row dl-repo-entry">
                        <input id="mdl-repo" class="mono" spellcheck="false" autocomplete="off" placeholder="模型名或 owner/repo" aria-describedby="mdl-lookup-status">
                        <button type="button" class="b pri" id="mdl-lookup" disabled>查询文件</button>
                    </div>
                    <p class="note">可搜索两站公开模型，也可直接填任一完整仓库名（owner/repo）。查询文件清单时可能读取小型配置文件以核对摘要，不执行仓库代码。</p>
                    <p class="small muted" id="mdl-lookup-status" role="status"></p>
                    <div id="mdl-search-results" class="dl-search-results"></div>
                </div>
                <div id="mdl-catalog" class="stack" hidden>
                    <div>
                        <div class="row between"><label for="mdl-filter" class="lab">选择文件</label><span id="mdl-file-count" class="mono small muted"></span></div>
                        <div class="row dl-filter">
                            <input id="mdl-filter" type="search" placeholder="筛选名称，例如 Q4 或 tokenizer">
                            <button class="b sm" id="mdl-all">选择筛选结果</button>
                            <button class="b sm ghost" id="mdl-none">清空</button>
                            <button class="b sm" id="mdl-shards" hidden>补选分片</button>
                        </div>
                        <div id="mdl-file-error" class="small err" role="alert"></div>
                        <div class="dl-file-list" id="mdl-files" aria-label="模型文件"></div>
                        <p class="note">多分片权重请选择对应的全部文件；不同量化版本通常不需一起下载。仅提供可核验的文件。</p>
                    </div>
                    <div>
                        <span class="lab">核对来源</span>
                        <div id="mdl-alignment" aria-live="polite"></div>
                        <div class="seg" role="group" aria-label="选择模型下载来源" id="mdl-sources"></div>
                        <div class="dl-origin-grid" id="mdl-source-details"></div>
                    </div>
                    <div>
                        <div class="row between"><label for="mdl-parent" class="lab">保存到</label>
                            ${s.capabilities.pick_weights ? html`<button class="b sm ghost" id="mdl-browse">${ic('folder')} 换目录</button>` : ''}</div>
                        <input id="mdl-parent" class="mono" spellcheck="false" dir="auto">
                        <p class="small mono dl-file-name muted" id="mdl-folder"></p>
                        <div class="small" id="mdl-preview" role="status" tabindex="-1"></div>
                    </div>
                </div>
            </div>
            <div id="mdl-other-task"></div>
            <div id="mdl-error" class="err small" role="alert" tabindex="-1"></div>
            <p class="note">尊重发布者许可与使用限制。自由下载不保证能在逆熵运行；只记录最近一项任务，新建时保留此前已下载的文件。</p>
        </div>`});
        write('nx-modal-actions',html`
            <button type="button" class="b ghost" id="mdl-existing" hidden>查看上次任务</button>
            <button type="button" class="b ghost" id="mdl-new" hidden>新建下载</button><span class="spacer"></span>
            <button type="button" class="b" id="mdl-pause" hidden>暂停</button>
            <button type="button" class="b pri" id="mdl-resume" hidden>继续下载</button>
            <button type="button" class="b" id="mdl-reverify" hidden>重新校验</button>
            <button type="button" class="b pri" id="mdl-start" hidden disabled>开始下载</button>`,true);
        const input = $('mdl-repo');
        const c = custom = {node:input, mode:d.repo && d.status !== 'idle' ? 'saved':'new',
            lookup:null, entries:[], paths:new Set(), source:null, pending:false, previewVersion:0};
        $('mdl-parent').value = d.parent || s.download.parent || '';
        $('dl-recommended').onclick = () => open(null, true);
        $('mdl-new').onclick = () => newCustom(c,nx.state?.download?.custom);
        $('mdl-existing').onclick = event => {
            const focused = document.activeElement === event.currentTarget ? event.currentTarget : null;
            c.mode='saved'; clearTimeout(c.timer); ++c.previewVersion; renderCustom(nx.state);
            handoffFocus(focused,$('mdl-job-status'));
        };
        input.oninput = () => {
            c.lookup = null; c.info = null; c.paths.clear(); c.source = null;
            clearTimeout(c.timer); ++c.previewVersion;
            write('mdl-lookup-status',''); write('mdl-search-results',''); write('mdl-error','');
            renderCustom(nx.state);
        };
        input.onkeydown = e => { if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); lookupCustom(c); } };
        $('mdl-lookup').onclick = () => lookupCustom(c);
        $('mdl-search-results').onclick = e => {
            const b = e.target.closest('[data-model-result]');
            const result = b && c.results?.[Number(b.dataset.modelResult)];
            if (!result || c.pending) return;
            input.value = result.repo;
            lookupCustom(c);
        };
        $('mdl-filter').oninput = () => drawFiles(c);
        $('mdl-files').onchange = e => {
            if (c.pending) return;
            const file = c.shown?.[Number(e.target.dataset.dlFile)];
            if (!file) return;
            if (e.target.checked && !addFiles(c,[file.path])) { e.target.checked = false; return; }
            if (!e.target.checked) c.paths.delete(file.path);
            changeFiles(c);
        };
        $('mdl-all').onclick = () => {
            if (c.pending) return;
            if (addFiles(c,fileRows(c).filter(e=>knownSources.some(k=>supportedFile(e[k]))).map(e=>e.path))) changeFiles(c);
        };
        $('mdl-shards').onclick = event => {
            const focused = document.activeElement === event.currentTarget;
            if (!c.pending && addFiles(c,completeShards(c))) {
                changeFiles(c);
                if (focused && $('mdl-shards').hidden) $('mdl-filter').focus();
            }
        };
        $('mdl-none').onclick = event => {
            if (c.pending) return;
            const focused = document.activeElement === event.currentTarget;
            c.paths.clear(); changeFiles(c);
            if (focused) $('mdl-filter').focus();
        };
        $('mdl-sources').onclick = e => {
            const button = e.target.closest('[data-model-source]');
            if (!button || button.disabled || c.pending) return;
            c.source = button.dataset.modelSource;
            drawSources(c);
            previewCustom(c);
        };
        $('mdl-parent').oninput = () => previewCustom(c);
        if ($('mdl-browse')) $('mdl-browse').onclick = () => {
            const version = c.previewVersion;
            nx.act('pick_weights',{kind:'directory'}, task => {
                if (!sameDialog(c) || c.pending || c.mode !== 'new' || c.previewVersion !== version) return;
                if (task.result?.weights) { $('mdl-parent').value=task.result.weights; previewCustom(c); }
                if (task.status === 'error') write('mdl-error',task.message);
            });
        };
        $('mdl-start').onclick = () => customAction(c,'start');
        $('mdl-resume').onclick = () => customAction(c,'resume');
        $('mdl-reverify').onclick = () => customAction(c,'reverify');
        $('mdl-pause').onclick = () => customAction(c,'pause');
        renderCustom(s);
    }
    function activity(d) {
        const job = d?.custom;
        if (!job?.repo || !['running','pausing','paused','error'].includes(job.status)) return '';
        const status = {running:kind(job) === 'verify' ? '校验中' : '进行中',pausing:'暂停中',paused:'已暂停',error:'待处理'}[job.status];
        return html`<div class="ban" data-tone="${job.status === 'error' ? 'err' : active(job) ? 'busy' : 'warn'}">
            ${ic('down')}<div><b>模型下载 · ${status}</b><span class="small muted">　${job.repo}</span></div>
            <button type="button" class="b sm" data-model-download>查看 · ${job.retained_known === false || !fmt.finite(job.done) || !(job.total > 0) ?
                '状态待核对' : '已保存 '+fmt.dec(fmt.pct(job.done,job.total),1)+'%'}</button>
        </div>`;
    }
    return {open, openFixed:() => open(null, true), openCustom, activity, render, label, fixedLabel, sizes, shortLabel, supports};
})();
