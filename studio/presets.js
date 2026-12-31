'use strict';

// Saved deployments include local paths. Only the versioned intent is portable.
const library = (() => {
    const format = 'ae.studio.intent.v1';
    const fields = ['ram_mib','pinned_mib','reserve_mib','cores','context','max_tokens','parallel','kv_pool_tokens'];
    function intent(data) {
        data = {kv_pool_tokens:0,kv_format:'f32',...data};
        if (data?.format !== format || typeof data.model_id !== 'string' || typeof data.goal !== 'string' ||
            !fields.every(k => Number.isInteger(data[k])) || !Array.isArray(data.vram_mib) ||
            !data.vram_mib.every(Number.isInteger)) throw Error();
        const {model_id,goal,vram_mib,codec_policy,kv_format,bonsai_mtp,bonsai_lookup} = data;
        if (!['f32','adaptive'].includes(kv_format)) throw Error();
        if (bonsai_mtp !== undefined && !['engine','auto','0','1','2','3','4'].includes(bonsai_mtp)) throw Error();
        if (bonsai_lookup != null && (!Number.isInteger(bonsai_lookup) || bonsai_lookup < 0 || bonsai_lookup > 31)) throw Error();
        if (codec_policy !== undefined && !storagePolicy.known(codec_policy)) throw Error();
        return {format,model_id,goal,codec_policy,kv_format,bonsai_mtp,bonsai_lookup,inference:inference.portable(data.inference),
            ...Object.fromEntries(fields.map(k => [k,data[k]])),vram_mib};
    }
    function download(preset) {
        const data = intent(preset.portable);
        const url = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)], {type:'application/json'}));
        const link = document.createElement('a');
        link.href = url;
        link.download = `ae-studio-${data.context}-${data.parallel}.json`;
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    const historyLabel = config => config.kv_format === 'adaptive' ? '允许自适应 KV' : 'FP32 历史';
    const nameOf = p => p.cpu_experts ? `${p.name} · ${inference.cpuSummary(p.portable.cores,p.cpu_experts,p.portable.inference?.mtp)}` :
        p.replica_lanes ? `${p.name} · ${replicaLabel(p)}` :
        p.rt_chain ? `${p.name} · RT ${p.rt_chain === 'auto' ? '自动' : '三行验证'}${p.ahead ? ' · 提前验证（实验）' : ''}` : p.name;
    function quick(presets, busy) {
        const select = el('quick-config');
        select.hidden = !presets?.length;
        select.disabled = busy;
        if (select.hidden) return write('quick-config','');
        const groups = [...new Set(presets.map(p => p.model_id))];
        write('quick-config', html`<option value="" selected disabled>加载配置 · ${presets.length}</option>
            ${groups.map(id => html`<optgroup label="${models.name(id)}">
                ${presets.filter(p => p.model_id === id).map(p => html`<option value="${p.name}">${nameOf(p)} · ${historyLabel(p.portable)}${inference.mixed(p.portable) ? ' · 保存时 Boost' : ''}</option>`)}
            </optgroup>`)}`);
    }
    function choose(name) {
        const load = () => app.act('load_config',{name});
        if (deploy.matches(app.state)) return load();
        modal('替换当前修改？',html`<p>加载「${name}」会替换表单中未预览的修改。正在运行的服务保持原配置。</p>`,
            '加载配置',load);
    }

    function open() {
        const {presets,plan,config} = app.state;
        const canSave = plan && deploy.matches(app.state);
        modal('部署配置库', html`<section id="library">
            <p>本机加载保留历史精度设置，计算档默认用日用档。匹配的 Boost 配置可确认恢复并预览。运行中的服务保持原配置。</p>
            <form id="save-config" autocomplete="off">
                <label>配置名称<input id="config-name" maxlength="48" required placeholder="例如：长文阅读" ${disabled(!canSave)}></label>
                <button class="primary" type="submit" ${disabled(!canSave)}>${canSave && inference.mixed(config) ? '保存 Boost 配置' : '保存当前配置'}</button>
            </form>
            ${canSave ? html`<p>将保存「${historyLabel(config)}」设置。</p>` : html`<p>当前配置还未通过预算预览。</p>`}
            ${presets.length ? html`<div class="filters">
                <label>${icon('search')}<input id="search-library" type="search" placeholder="搜索名称、显卡、用途或 64K" aria-label="搜索配置库"></label>
                <select id="model-filter" aria-label="按模型筛选配置">
                    <option value="">全部模型</option>
                    ${[...new Set(presets.map(p => p.model_id))].map(id => html`<option value="${id}">${models.name(id)}</option>`)}
                </select>
                <small id="match-count" role="status"></small>
            </div>` : ''}
            <div class="saved-list" id="saved-list">
                ${presets.length ? presets.map((p,i) => html`<div class="saved">
                    <strong>${p.name}</strong>
                    <p>${models.name(p.model_id)} · ${p.replica_lanes ? '日用严格' : goals[p.goal]} · ${contextLabel(p.portable)} · ${historyLabel(p.portable)}
                        ${p.portable.codec_policy && p.portable.codec_policy !== 'baseline' ? ' · ' + storagePolicy.title(p.portable.codec_policy) : ''}</p>
                    ${inference.custom(p.portable) || nameOf(p) !== p.name ? html`<p>${[nameOf(p).slice(p.name.length + 3),inference.custom(p.portable) ? inference.summary(p.portable) : ''].filter(Boolean).join(' · ')}</p>` : ''}
                    <p class="saved-devices">${icon('gpu')} ${p.devices.map(d => `${gpuName(d)} · ${compactGiB(d.vram_mib)} GiB`).join(' ＋ ')}</p>
                    <div class="actions">
                        <button data-load="${i}">加载配置</button>
                        <button data-export="${i}">导出偏好</button>
                        <button class="link" data-delete="${i}">删除</button>
                    </div>
                </div>`) : html`<p class="empty">暂无本机配置。</p>`}
                <p id="no-match" class="empty" hidden>没有匹配的配置。可尝试输入显卡型号或模型名称。</p>
            </div>
            <h3>迁移到其他设备</h3>
            <p>导出 JSON 只含模型、目标和配置偏好。导入后历史精度恢复 FP32，请重选权重、显卡和实验选项。多副本、CPU 协助与 RT 目录需在本机设置。</p>
            <button id="import-config">${icon('upload')} 导入偏好</button>
            <input type="file" id="intent-file" hidden accept=".json,application/json">
            <p class="warning" role="alert" id="library-error"></p>
        </section>`);
        const close = () => el('modal').close();
        const submit = (action,args) => { close(); app.act(action,args); };
        el('save-config').reset();
        put('library-error','');
        if (presets.length) {
            const input = el('search-library'), filter = el('model-filter');
            const rows = [...el('saved-list').querySelectorAll('.saved')];
            const index = rows.map((row,i) => [row.textContent,presets[i].model_id,compactTokens(presets[i].context)].join(' ').toLowerCase());
            function search() {
                const terms = input.value.trim().toLowerCase().split(/\s+/);
                let count = 0;
                rows.forEach((row,i) => {
                    row.hidden = (filter.value && presets[i].model_id !== filter.value) || !terms.every(t => index[i].includes(t));
                    if (!row.hidden) count++;
                });
                el('no-match').hidden = count > 0;
                el('saved-list').scrollTop = 0;
                put('match-count',count + ' / ' + presets.length + ' 份');
            }
            input.value = filter.value = '';
            input.oninput = filter.onchange = search;
            search();
            input.focus({preventScroll:true});
        }
        el('save-config').onsubmit = event => {
            event.preventDefault();
            const name = el('config-name').value.trim();
            if (!name) return put('library-error','请填写配置名称。');
            if (presets.some(p => p.name === name)) return put('library-error','本机已保存同名配置，请换一个名称。');
            submit('save_config',{name,config,remember_boost:inference.mixed(config)});
        };
        el('library').onclick = event => {
            const button = event.target.closest('button');
            if (!button) return;
            const {load,export:index,delete:remove} = button.dataset;
            if (load != null) { close(); choose(presets[load].name); }
            if (index != null) download(presets[index]);
            if (remove != null) {
                const name = presets[remove].name;
                close();
                modal('删除本机配置？',html`<p>只删除「${name}」这份配置，保留权重、策略和试验记录。</p>`,
                    '删除配置',() => app.act('delete_config',{name}));
            }
        };
        el('import-config').onclick = () => el('intent-file').click();
        el('intent-file').onchange = async event => {
            const file = event.target.files[0];
            if (!file) return;
            event.target.value = '';
            try {
                const preset = intent(JSON.parse(await file.text()));
                if (el('modal').open && el('library')) submit('import_config',{preset});
            } catch {
                put('library-error','无法识别偏好，请使用 Studio 导出的 ae.studio.intent.v1 JSON。');
            }
        };
    }
    return {open,quick,choose};
})();
