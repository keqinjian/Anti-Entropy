'use strict';

const nxModels = (() => {
    function items(s) {
        if (s?.models) return s.models.items;
        if (!s || !window.nxDemo?.active) return [];
        const weights = s.presets?.[0]?.config?.weights || s.config.weights;
        return weights ? [{name:fmt.base(weights).replace(/\.gguf$/i, ''), weights,
            folder:weights.slice(0, -fmt.base(weights).length - 1), parts:1, total:1,
            ready:true, model_id:'qwen4-35b-a3b', variant:'q6_k_xl', bytes:null}] : [];
    }

    const lookup = (s, weights) => weights && items(s).find(m => m.weights === weights || m.initial === weights ||
        (m.downloaded && m.folder === weights));

    function row(model, busy) {
        const {name, weights, folder, parts, total, ready, issue, downloaded, bytes} = model;
        const partsText = total === 1 && parts === 1 ? '单文件' : `${parts} / ${total} 片`;
        return html`<article class="ml-item" data-ready="${ready}">
            <div>
                <div class="row"><b>${name}</b>${model.model_id === nxOpt.FLASH ? html`<span class="tag" data-tone="warn">Flash Next · Q8G IQ3_S</span>` : ''}${downloaded ? html`<span class="tag" data-tone="ok">Studio 下载</span>` : ''}${ready && !model.model_id ? html`<span class="tag" data-tone="warn">待引擎预览</span>` : ''}</div>
                <div class="small muted">${partsText}${bytes ? ' · ' + fmt.mem(bytes) : ''} · ${folder}</div>
                ${issue ? html`<div class="warn small">${issue}</div>` : ''}
            </div>
            ${ready ? html`<button class="b sm" data-ml-pick="${weights}" ${attr('disabled', busy)}>选用 ${ic('arrow')}</button>` :
                html`<span class="tag" data-tone="warn">待修复</span>`}
        </article>`;
    }

    function refresh(s) {
        if (!$('ml-search') || !$('nx-modal').open) return;
        const {roots = [], scanning, issue} = s?.models || {};
        const busy = !s || nx.busy(), all = items(s);
        const query = $('ml-search').value.trim().toLowerCase();
        const matches = all.filter(m => [m.weights, m.name, m.model_id, m.variant, m.quantization, modelName(m.model_id)].some(v => String(v || '').toLowerCase().includes(query)));
        write('ml-status', !s ? '等待本机重新连接' : scanning ? html`<i class="spin"></i> 正在扫描目录` :
            `${all.filter(m => m.ready).length} 个可选 · 共 ${all.length} 个`);
        write('ml-items', matches.length ? matches.map(m => row(m, busy)) :
            !s || scanning ? '' : html`<div class="empty">${ic('folder')}${all.length ? '没有符合搜索条件的模型。' :
                '尚未找到 GGUF。添加模型目录，或准备已提供校验信息的模型权重。'}</div>`);
        if ($('ml-download')) $('ml-download').disabled = !s?.download;
        if (!$('ml-path')) return;
        write('ml-count', roots.length);
        write('ml-issue', issue);
        write('ml-roots', roots.map(({path, issue}) => html`<div class="ml-root">
            <div class="small">${path}${issue ? html`<div class="warn">${issue}</div>` : ''}</div>
            <button class="b sm ghost" data-ml-move="${path}" ${attr('disabled', busy)}>重新定位</button>
            <button class="b sm ghost" data-ml-remove="${path}" ${attr('disabled', busy)}>移除</button>
        </div>`));
        $('ml-scan').disabled = busy || scanning || !(roots.length || all.length ||
            s?.download?.variants?.some(v => v.status === 'ready'));
        $('ml-save').disabled = busy || !$('ml-path').value.trim();
        if ($('ml-browse')) $('ml-browse').disabled = busy;
    }

    function open(onPick = (weights, item) => nxQuick.pick(weights, item)) {
        const s = nx.state;
        if (!s) return;
        const dialog = nx.modal({sec:'GGUF', title:'本机模型库', wide:true, body:html`<div id="ml-library">
            <div class="row between">
                <span id="ml-status" role="status"></span>
                <div class="row">${s.models ? html`<button class="b sm" id="ml-scan">${ic('refresh')} 重新扫描</button>` : ''}
                    ${s.download ? html`<button class="b sm" id="ml-download">准备模型权重</button>` : ''}
                </div>
            </div>
            ${s.models ? html`<details class="ml-dirs" ${attr('open', !items(s).length || s.models.roots.some(r => r.issue))}>
                <summary>${ic('folder')} 管理模型目录 <span id="ml-count"></span></summary>
                <div id="ml-roots"></div>
                <form id="ml-edit">
                    <input id="ml-path" class="mono" spellcheck="false" aria-label="模型目录" placeholder="粘贴本机模型文件夹的完整路径">
                    ${s.capabilities.pick_weights ? html`<button type="button" class="b" id="ml-browse">浏览</button>` : ''}
                    <button class="b pri" id="ml-save">添加目录</button>
                    <button type="button" class="b ghost" id="ml-cancel" hidden>取消</button>
                </form>
                <div class="small muted">自动扫描子目录。移除或重新定位目录会更新列表，保留原文件。</div>
                <p class="note">Flash Next：主权重与匹配的 PLE 放在同一独立目录；可选 RT 草稿请另行保存。检测到缺片时先补齐，再重新扫描。</p>
                <div class="small err" id="ml-error" role="alert"></div>
            </details><div class="small warn" id="ml-issue"></div>` :
                html`<p class="small muted">${window.nxDemo?.active ? '演示模型 · 不访问本机文件' : '请更新 Studio 管理端以使用模型库。'}</p>`}
            <input type="search" id="ml-search" aria-label="搜索模型" placeholder="搜索名称、量化版本或路径">
            <div id="ml-items"></div>
        </div>`});
        const library = $('ml-library'), input = $('ml-path');
        const visible = () => dialog.open && library.isConnected;
        let previous = '';
        function edit(path = '') {
            previous = path;
            input.value = path;
            write('ml-save', path ? '更新目录' : '添加目录');
            $('ml-cancel').hidden = !path;
            write('ml-error', '');
            refresh(nx.state);
            if (path) input.select();
        }
        function update(mode, path, old) {
            write('ml-error', '');
            nx.act('models', {mode, path, previous:old}, task => {
                if (!visible()) return;
                if (task.status === 'error') {
                    library.querySelector('details').open = true;
                    write('ml-error', task.message);
                } else if (mode !== 'scan') {
                    if (mode !== 'remove' || previous === old) edit();
                    $('ml-search').value = '';
                }
            });
        }
        library.onclick = event => {
            const button = event.target.closest('button');
            if (!button || button.disabled) return;
            const {mlPick, mlMove, mlRemove} = button.dataset;
            if (mlPick) {
                const model = items(nx.state).find(m => m.weights === mlPick && m.ready);
                if (!model || nx.busy()) return;
                dialog.close();
                onPick(mlPick, model);
            }
            if (button.id === 'ml-download') nxDownload.open();
            if (button.id === 'ml-scan') update('scan');
            if (mlRemove) update('remove', undefined, mlRemove);
            if (mlMove) edit(mlMove);
            if (button.id === 'ml-cancel') edit();
            if (button.id === 'ml-browse') nx.act('pick_weights', {kind:'directory'}, task => {
                if (!visible()) return;
                if (task.status === 'error') write('ml-error', task.message);
                if (task.result?.weights) {
                    input.value = task.result.weights;
                    input.oninput();
                }
            });
        };
        if (input) {
            input.oninput = () => {
                write('ml-error', '');
                $('ml-save').disabled = !nx.state || nx.busy() || !input.value.trim();
            };
            $('ml-edit').onsubmit = event => {
                event.preventDefault();
                if (!$('ml-save').disabled) update(previous ? 'relocate' : 'add', input.value.trim().replace(/^"(.+)"$/, '$1'), previous);
            };
        }
        $('ml-search').oninput = () => refresh(nx.state);
        refresh(s);
    }

    return {items, lookup, open, refresh};
})();
