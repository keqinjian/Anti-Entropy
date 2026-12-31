'use strict';

// Inference options belong to a verified model. Only a fresh native plan can price them.
const inference = (() => {
    const qwen = 'qwen4-35b-a3b', bonsai = 'ternary-bonsai-2.5-27b', flash = 'qwen3.8-flash-next-q8g';
    const recipes = ['staged','guarded'];
    const flashIQ = 'flash-iq';
    const flashBoost = config => config?.inference?.matmul === flashIQ;
    const mixed = config => recipes.includes(config?.inference?.matmul) || flashBoost(config);
    const depths = ['engine','auto','0','1','2','3','4'];
    const model = state => state.plan?.model_id || state.capabilities.model_id;
    const rtLimit = state => state.capabilities.flash_rt_context_max || 16384;
    const toMiB = bytes => Math.ceil(bytes / 2**20);
    const measuredRoom = p => p.flash_checkpoint_bytes > 0 && p.flash_checkpoint_full_bytes > 0 && hasNumber(p.flash_checkpoint_tokens);

    function get(config) {
        if (config.inference) return config.inference;
        const {bonsai_mtp:mtp = 'engine',bonsai_lookup:lookup = null} = config;
        return mtp !== 'engine' || lookup != null ? {model_id:bonsai,mtp,lookup} : {};
    }
    const custom = config => !!get(config).model_id;
    function priced(config) {
        const v = get(config);
        return !!v.model_id && !v.cpu_experts && !v.replica_lanes && (!v.prefill_helper || v.mtp !== 'engine' || v.lookup != null);
    }
    const depthNames = {engine:'跟随目标',auto:'自动深度',0:'关闭'};
    const cpuSummary = (cores,budget,depth) => ['1','2','auto'].includes(depth) ?
        `CPU 仅预填 · ${cores - 1} 个工作线程 · 分流预算 ${budget}` :
        `CPU 协助 · ${cores} 核 · 解码每层最多 ${budget} 个专家`;
    function summary(config) {
        const v = get(config);
        if (!v.model_id) return '';
        if (v.replica_lanes) return replicaLabel(v);
        if (v.model_id === flash) return [flashBoost(config) && 'Flash Boost',v.graph && '启用 Graph',v.checkpoint_mib && '断点上限 ' + number(v.checkpoint_mib) + ' MiB',
            v.turn_cache && '加速追问',v.draft_dir && (v.rt_chain === 'auto' ? 'RT 自动' : v.rt_chain ? 'RT 双步' : 'RT 单步'),
            v.ahead && '提前验证（实验）',v.duet && '申请双流交错'].filter(Boolean).join(' · ');
        return [mixed(config) && '高性能 · 混合预填',v.prefill_helper && '分段预填',v.window && number(v.window) + ' 行窗口',v.split && '副卡 ' + v.split + ' 层',
            v.cuts && '切点 ' + cutEditor.label(v.cuts), v.wide_cache && '4,096 行大窗口 · 自动投影缓存',
            v.cpu_experts && cpuSummary(config.cores,v.cpu_experts,v.mtp),
            v.batch_verify && '联合验证',
            (v.mtp !== 'engine' || v.lookup != null) && `MTP ${depthNames[v.mtp] || v.mtp} · 原文查找 ${v.lookup ?? '跟随目标'}`].filter(Boolean).join(' · ');
    }
    function settings(config, value = {}) {
        if ('bonsai_mtp' in config && !('inference' in config)) {
            return {bonsai_mtp:value.mtp || 'engine',bonsai_lookup:value.lookup ?? null};
        }
        if (config.kv_format === 'adaptive' && config.inference?.model_id === flash && !value.model_id)
            return {inference:{model_id:flash,graph:true,checkpoint_mib:0,draft_dir:''},codec_policy:'baseline'};
        if (value.ahead) return {inference:value,codec_policy:'phase'};
        if (config.codec_policy === 'elastic' && config.inference?.cpu_experts && !value.cpu_experts)
            return {inference:value,codec_policy:'baseline'};
        if (config.inference?.ahead && !value.graph) return {inference:value,codec_policy:'baseline'};
        return {inference:value};
    }
    function draftSettings(config, value = {}) {
        if (recipes.includes(get(config).matmul)) value = {model_id:qwen,mtp:'engine',lookup:null,...value,matmul:get(config).matmul};
        if (prefill.enabled(config)) value = {...get(config),mtp:'engine',lookup:null,...value};
        return settings(config,value);
    }
    function key(config) {
        const v = get(config);
        return [v.model_id,v.matmul,v.mtp,v.lookup,v.graph,v.checkpoint_mib,v.draft_dir,!!v.turn_cache,v.rt_chain || false,!!v.ahead,!!v.duet,
            v.wide_cache,!!v.batch_verify,v.prefill_helper,v.split,v.window,v.cuts,v.cpu_experts,v.replica_lanes,v.replica_count];
    }
    function kvIssue(config, id, caps) {
        const v = get(config);
        id ||= v.model_id;
        if (id && id !== qwen && id !== flash) return '此模型只支持 FP32 历史。';
        // A local preset may be loaded before the first capability probe.
        if (!caps.kv_formats?.includes('adaptive') && (caps.model_id || config.kv_format !== 'adaptive'))
            return caps.model_id ? '当前引擎未提供自适应 KV，请使用 FP32。' : '先预览预算，核对模型与引擎支持。';
        if (config.parallel !== 1 || config.kv_pool_tokens || v.batch_verify || v.replica_lanes)
            return '自适应 KV 需要单路独立历史，请关闭共享池、联合验证和多副本。';
        if (id === flash) {
            if (v.duet) return 'Flash 双流交错使用 FP32 历史。请先在「图与断点」中关闭双流。';
            if (!v.graph) return 'Flash 自适应 KV 需要启用 CUDA Graph，并让专家全部常驻。';
        } else if (config.gpus.length !== 1 || config.context <= 2048 || v.prefill_helper) {
            return 'Qwen4 自适应 KV 需要单卡、上下文大于 2,048，且关闭分段预填。';
        }
        return '';
    }
    function portable(value) {
        if (value === undefined) return;
        if (!value || typeof value !== 'object' || Array.isArray(value)) throw Error();
        if (!Object.keys(value).length) return {};
        const {model_id,mtp = 'engine',lookup = null,graph,checkpoint_mib} = value;
        if (Object.hasOwn(value,'draft_dir')) throw Error();
        if (Object.hasOwn(value,'replica_lanes')) return {};
        const allowed = model_id === flash ? ['strict',flashIQ] : model_id === qwen ? ['strict',...recipes] : [];
        if (value.matmul !== undefined && (!allowed.includes(value.matmul) ||
            (value.prefill_helper && value.matmul !== 'strict' && (value.matmul !== 'staged' || value.window !== 4096)))) throw Error();
        for (const flag of [value.wide_cache,value.batch_verify]) {
            if (flag !== undefined && (typeof flag !== 'boolean' || model_id !== qwen || (flag && value.prefill_helper))) throw Error();
        }
        if (model_id === flash && typeof graph === 'boolean' && Number.isInteger(checkpoint_mib) && checkpoint_mib >= 0)
            return {model_id,graph,checkpoint_mib,...(value.turn_cache === true ? {turn_cache:true} : {}),
                ...(value.matmul === flashIQ ? {matmul:flashIQ} : {})};
        if (![qwen,bonsai].includes(model_id) || !depths.includes(mtp) ||
            (lookup !== null && (!Number.isInteger(lookup) || lookup < 0 || lookup > (model_id === qwen ? 30 : 31)))) throw Error();
        return {model_id,mtp,lookup,...(recipes.includes(value.matmul) ? {matmul:value.matmul} : {}),...prefill.portable(value),...(value.wide_cache ? {wide_cache:true} : {}),
            ...(value.batch_verify ? {batch_verify:true} : {})};
    }

    function precision(config, fast) {
        if (flashBoost(config) || (fast && app.state.capabilities.performance_mode === flashIQ)) {
            const v = {model_id:flash,graph:false,checkpoint_mib:0,draft_dir:'',...get(config)};
            if (fast) v.matmul = flashIQ;
            else delete v.matmul;
            return settings(config, v.matmul || v.graph || v.checkpoint_mib || v.draft_dir ? v : {});
        }
        const v = {model_id:qwen,mtp:'engine',lookup:null,...get(config)};
        if (fast) v.matmul = app.state.capabilities.performance_mode;
        else delete v.matmul;
        if (v.prefill_helper) return {inference:v,codec_policy:fast || prefill.volta(config,app.state.devices) ? 'phase' : 'baseline'};
        return settings(config, v.matmul || v.wide_cache || v.batch_verify || v.mtp !== 'engine' || v.lookup != null ? v : {});
    }

    function performanceIssue(config, state, id) {
        if (config.inference?.replica_lanes) return '多副本固定使用日用严格档，暂停 Bunny 和长文分段预填。';
        if (id === flash) {
            if (state.plan?.boost_matmul === flashIQ && state.capabilities.performance_mode === flashIQ) return '';
            const sms = config.gpus.map(g => state.devices.find(d => d.gpu === g.gpu)?.sm);
            if (sms.some(sm => sm < 70) || !sms.some(sm => sm >= 80))
                return 'Flash Boost 需要至少一张 SM 80 及以上显卡，其余显卡至少为 SM 70。';
            if (state.plan?.prefill_window < 512) return 'Flash Boost 至少需要 512 行预填窗口，请调整预算后预览。';
            if (state.plan?.flash_packed_experts === false) return '当前未采用常驻 IQ 专家布局。请核对分阶段驻留和 RT 设置。';
            return '本次预览未提供 Flash Boost，请使用日用档。';
        }
        if (id !== qwen) return '预览预算后可查看此模型支持的计算档。';
        if (!recipes.includes(state.capabilities.performance_mode)) return '当前配置不支持混合预填。';
        if (prefill.enabled(config)) {
            if (config.inference.window !== 4096) return '高性能档需将分段窗口设为 4,096 行并预览。';
            return prefill.constraint(config,state.devices) || prefill.cutIssue(config,state.devices);
        }
        if (config.gpus.length !== 1) return '多卡高性能档需先启用长文分段预填，选择 4,096 行窗口并预览。';
        if (config.codec_policy && config.codec_policy !== 'baseline') return '要使用高性能档，请先恢复默认分配。';
        return '';
    }

    function performanceHint(plan, sm) {
        if (sm < 80) return '当前显卡不支持三段整数计算，专家保留 FP32。';
        if (plan?.prefill_window < 1024) return '本次预填窗口不足 1,024 行，专家保留 FP32。';
        if (plan && plan.expert_cache_slots > 0)
            return '分批换入的 Q6_K 专家保留 FP32，常驻专家按布局与行数选择计算方式。';
        return '';
    }

    function adapt(config, previous, devices) {
        // A new budget needs a new quote. Keep explicit choices until the layout changes.
        const devicesChanged = config.gpus.length !== previous.gpus.length ||
            config.gpus.some((g,i) => g.gpu !== previous.gpus[i].gpu);
        const layoutChanged = devicesChanged || config.weights !== previous.weights ||
            config.parallel !== previous.parallel || !!config.kv_pool_tokens !== !!previous.kv_pool_tokens ||
            prefill.enabled(config) !== prefill.enabled(previous) || config.inference?.window !== previous.inference?.window;
        const note = adaptOptions(config,previous,devicesChanged,layoutChanged);
        const v = get(config);
        if (prefill.needsPhase(config,devices)) {
            v.window = 4096;
            config.codec_policy = 'phase';
        } else if (layoutChanged && config.codec_policy && !v.ahead && !flashBoost(config) &&
            !(v.rt_chain && config.codec_policy === 'phase')) {
            config.codec_policy = 'baseline';
        }
        return note;
    }

    function adaptOptions(config, previous, devicesChanged, layoutChanged) {
        const v = get(config);
        if (!v.model_id) return '';
        if ((previous.weights && config.weights !== previous.weights) || (v.model_id !== qwen && config.parallel !== 1)) {
            Object.assign(config,settings(config));
            return '已清除上一模型或单路专用的推理设置。';
        }
        if (v.replica_lanes && config.parallel !== replicaParallel(v.replica_lanes)) {
            config.inference = {};
            return '已切换并发路数，多副本已关闭。';
        }
        if (v.cpu_experts && (layoutChanged || config.cores < 4 ||
            (config.codec_policy === 'elastic' && config.context < 512))) {
            delete v.cpu_experts;
            if (config.codec_policy === 'elastic') config.codec_policy = 'baseline';
            const reason = config.cores < 4 ? 'CPU 协助至少需要 4 个物理核' :
                layoutChanged ? '设备或并发设置已变' : '双路动态缓存每路至少需要 512 个上下文位置';
            return reason + '，已关闭 CPU 协助，保留 MTP 和原文查找设置。';
        }
        const resetFlash = flashBoost(config) && (devicesChanged || config.codec_policy !== previous.codec_policy);
        if (resetFlash) delete v.matmul;
        if (mixed(config) && devicesChanged) {
            if (config.gpus.length !== 1) delete v.batch_verify;
            if (v.split != null && config.gpus.length !== 2) v.split = null;
            Object.assign(config,precision(config,false));
            return '显卡已变化，计算档已回到日用。请重新预览后选择高性能。';
        }
        if (v.split != null && config.gpus.length > 2) {
            v.split = null;
            return '已增加辅助卡，分段层数改为自动分配。';
        }
        if (v.batch_verify && (config.gpus.length > 1 || config.parallel === 1)) {
            delete v.batch_verify;
            return '联合验证需要单卡 2–8 路，已关闭联合验证并保留草稿与查找设置。';
        }
        // A loaded local profile keeps its directory until the engine has identified the model again.
        if (v.draft_dir && (config.gpus.length !== 2 ||
            (config.context > rtLimit(app.state) && (config.context !== previous.context || app.state.capabilities.flash_options)))) {
            delete v.matmul;
            v.draft_dir = '';
            delete v.duet;
            delete v.rt_chain;
            delete v.ahead;
            return `RT 需要双卡且上下文不超过 ${number(rtLimit(app.state))}。已移除草稿目录，保留图和断点预算。`;
        }
        if ((v.rt_chain || v.duet) && (v.draft_dir !== previous.inference?.draft_dir || devicesChanged)) {
            delete v.rt_chain;
            delete v.ahead;
            delete v.duet;
            return '草稿目录或显卡顺序已变，已切回单流 RT 单步。请重新预览。';
        }
        if (v.ahead && (config.cores < 2 || config.codec_policy !== 'phase')) {
            delete v.ahead;
            return '已关闭提前验证。此选项需要分阶段驻留和至少两个 CPU 核心。';
        }
        return resetFlash ? '显卡或驻留策略已变化，已恢复日用。重新预览后可选择 Flash Boost。' : '';
    }
    function limit(state) {
        const caps = state.capabilities;
        return caps.draft_lookup_max ?? (caps.bonsai_draft ? 31 : null);
    }

    function wideIssue(config) {
        if (config.gpus.length !== 1 || prefill.enabled(config)) return '大窗口仅支持单卡独立预填。';
        if (config.codec_policy && config.codec_policy !== 'baseline') return '使用大窗口需先恢复默认分配。';
        if (!['balanced','decode'].includes(config.goal) || config.context < 4096)
            return '大窗口可选均衡或连续生成，单路上下文至少 4,096 token。';
        return '';
    }
    function clearWide(config) {
        const v = get(config);
        if (v.mtp === 'engine' && v.lookup == null && !mixed(config)) config.inference = {};
        else delete v.wide_cache;
    }

    function configureDraft(state, quote) {
        const id = model(state), active = get(state.config);
        const max = limit(state), hasHead = state.capabilities.has_nextn;
        const options = hasHead === false ? ['engine','0'] : depths;
        const quick = hasHead !== false && max >= (id === qwen ? 15 : 31);
        const rewrite = Math.min(30, max);
        const single = id === qwen && state.config.gpus.length === 1 && !prefill.enabled(state.config);
        const issue = single && wideIssue(state.config);
        modal(models.name(id) + (single ? ' · 推理设置' : ' · 草稿与查找'),html`
            <p>MTP 预测后续 token，原文查找复用前文片段。两者都由主模型核验。</p>
            <div class="fields draft-fields">
                <label>MTP 深度<select id="draft-depth">${options.map(k => html`<option value="${k}">${depthNames[k] || k}</option>`)}</select></label>
                <label>原文查找 · 0–${max}<input type="number" min="0" max="${max}" id="draft-lookup" placeholder="跟随目标" inputmode="numeric"></label>
            </div>
            <div class="actions quick-settings">
                ${quick ? html`<button id="draft-quick">${id === qwen ? '代码改写 · 自动 + ' + rewrite : '单路生成 · 3 + 31'}</button>` : ''}
                <button id="follow-target">${single ? '两项跟随目标' : '跟随目标'}</button><button id="disable-draft">关闭两项</button>
            </div>
            <p>查找填 0 关闭，留空跟随目标。${hasHead === false ? '此权重没有可用草稿头，可单独使用原文查找。' :
                id === bonsai && hasHead == null ? '预览将核对权重中的草稿头。' : ''}${id === qwen && max >= 30 ? '大段沿用原文可选 30。改动密集时建议 7–15，减少单次等待。' : ''}</p>
            ${single ? html`<div id="wide-option">
                <label class="toggle"><input id="wide-cache" type="checkbox" aria-describedby="wide-info" ${disabled(issue)}>
                    <span>长文预填 · 4,096 行大窗口</span></label>
                <p id="wide-info">${issue || '使用 SGEMM，投影缓存按剩余显存规划。'}</p>
                ${state.capabilities.batch_verify_option ? html`
                    <label class="toggle"><input id="batch-verify" type="checkbox" aria-describedby="verify-info">
                        <span>多路联合验证</span></label>
                    <p id="verify-info">单卡 2–8 路可用。开启 MTP 或原文查找后，主模型同时核验多路候选。各路独立采样，需要额外显存。</p>` : ''}
            </div>` : ''}
            ${id === qwen ? html`<p>${prefill.enabled(state.config) ? '保留当前分段预填设置。' :
                '手选参数时暂停 Bunny，恢复默认后可再次使用。'}</p>` : ''}
            <p id="draft-hint" class="warning" role="alert"></p>`,
            '重新核算', () => quote(draftSettings(state.config,read())));
        const depth = el('draft-depth'), lookup = el('draft-lookup'), wide = el('wide-cache'), verify = el('batch-verify');
        function read() {
            const mtp = depth.value, n = lookup.value === '' ? null : lookup.valueAsNumber;
            if (!wide?.checked && mtp === 'engine' && n == null) return {};
            return {model_id:id,mtp,lookup:n,...(wide?.checked ? {wide_cache:true} : {}),
                ...(verify?.checked ? {batch_verify:true} : {})};
        }
        function validate() {
            if (verify) {
                const drafts = !['engine','0'].includes(depth.value) || lookup.valueAsNumber > 0;
                verify.disabled = state.config.parallel < 2 || state.config.parallel > 8 || !drafts;
                if (verify.disabled) verify.checked = false;
            }
            const next = read();
            const equal = (next.mtp ?? 'engine') === (active.mtp ?? 'engine') &&
                !!next.wide_cache === !!active.wide_cache && !!next.batch_verify === !!active.batch_verify &&
                (next.lookup ?? null) === (active.lookup ?? null);
            el('accept').disabled = !lookup.validity.valid || equal;
            lookup.setAttribute('aria-invalid', !lookup.validity.valid);
            put('draft-hint',lookup.validity.valid ? '' : `查找长度须为 0–${max} 的整数。`);
        }
        function set(mtp, n) {
            depth.value = options.includes(mtp) ? mtp : 'engine';
            lookup.value = n ?? '';
            validate();
        }
        if (quick) el('draft-quick').onclick = () => id === qwen ? set('auto',rewrite) : set('3',31);
        el('follow-target').onclick = () => set('engine',null);
        el('disable-draft').onclick = () => set('0',0);
        depth.onchange = lookup.oninput = validate;
        if (wide) {
            wide.checked = !!active.wide_cache;
            wide.onchange = validate;
        }
        if (verify) {
            verify.checked = !!active.batch_verify;
            verify.onchange = validate;
        }
        set(active.mtp,active.lookup);
    }

    function configureFlash(state, quote) {
        const config = state.config, active = get(config);
        const maximum = rtLimit(state);
        const paired = config.gpus.length === 2 && config.parallel === 1 && config.context <= maximum;
        const [front,rear] = config.gpus.map(g => state.devices.find(d => d.gpu === g.gpu)?.sm);
        const mixedPair = paired && front === 89 && rear === 70 && state.capabilities.flash_rt_fixed_pair;
        const adaptive = config.kv_format === 'adaptive';
        const canChain = paired && (mixedPair ? config.codec_policy === 'phase' :
            state.capabilities.flash_rt_max_proposals === 2 && state.plan?.flash_rt_max_proposals === 2);
        const extended = config.context > 16384 && maximum > 16384;
        const budgets = extended ? [640,3840] : [384,640];
        modal('Flash Next · 图与断点', html`<div id="flash-settings">
            ${flashBoost(config) ? html`<p>调整图与断点后，先按日用档核算，再选择 Flash Boost。</p>` : ''}
            <label class="toggle"><input type="checkbox" id="flash-graph">强制使用 CUDA Graph</label>
            <p>每层 512 个专家全部常驻。${adaptive ? '关闭 Graph 或启用双流交错前，请先把历史精度改回 FP32。' : '显存不足时请取消勾选。'}</p>
            <label class="checkpoint">主机断点上限 · MiB
                <input id="flash-checkpoint" type="number" required min="0" max="2147483647" inputmode="numeric"></label>
            <p>让其他请求在工具调用时先运行。两份历史共享断点额度，受剩余主存限制。填 0 关闭。</p>
            <div class="actions quick-settings">
                ${budgets.map(n => html`<button data-budget="${n}">${number(n)} MiB</button>`)}
                <button id="reset-flash">${adaptive ? '仅保留 Graph' : '跟随目标'}</button>
            </div>
            ${state.capabilities.flash_turn_option || active.turn_cache ? html`
                <label class="toggle"><input type="checkbox" id="turn-cache">加速长文追问 · 实验</label>
                <p>适合省略上一轮思考或反复改问。细分最后一窗，首次阅读可能略慢。沿用原精度，分块变化可能改变回答。</p>` : ''}
            <h3>可选 RT 草稿</h3>
            ${paired ? html`<div class="rt-path"><input id="rt-dir" aria-label="本机 Q4_0 草稿目录" autocomplete="off" spellcheck="false" placeholder="本机 Q4_0 草稿目录，留空关闭">
                ${state.capabilities.pick_weights ? html`<button id="rt-picker">选择目录</button>` : ''}
                <button id="clear-rt" class="link">清空</button></div>` : ''}
            <p id="rt-hint"></p>
            ${canChain || active.rt_chain ? html`
                <label>RT 预测深度<select id="rt-chain">
                    <option value="1">单步</option>${mixedPair ? '' : html`<option value="auto">自动 · 按可信度追加第二步</option>`}
                    <option value="2">双步 · 三行验证</option>
                </select></label>
                <p>${mixedPair ? '混合双卡支持单流固定双步。' : '自动适合单流长答。'}常规概率采样采用单步预测，开启提前验证后可用双步。所有候选都由主模型验证。</p>` :
                mixedPair ? html`<p>固定双步需先切换到分阶段驻留。</p>` : ''}
            ${canChain && state.capabilities.flash_ahead_option ? html`
                <label class="toggle"><input type="checkbox" id="flash-ahead">提前验证 · 实验</label>
                <p>首卡利用等待时间提前计算下一批，可能增加功耗。适合单流长答，支持贪心和概率采样。需要至少两个 CPU 核心、双卡全驻留和 RT 自动或双步，勾选后采用分阶段驻留。</p>` : ''}
            ${paired && state.capabilities.flash_duet_option ? html`
                <label class="toggle"><input type="checkbox" id="flash-duet">允许双流交错 · 实验</label>
                <p>双卡 RT、FP32 历史预览通过后可选。流式回答时可接入第二笔文本请求，需额外主存，首路可能短暂停顿。</p>
                ${state.capabilities.api_key === 'temporary' ? html`<p>当前使用临时凭据。接入另一客户端需设置
                    <code>AE_API_KEY</code> 并用 <code>Install.cmd -UseApiKey</code> 重启 Studio。</p>` : ''}` : ''}
            <p class="warning" id="flash-error" role="alert"></p>
        </div>`,'重新核算', () => quote(settings(config,read())));
        const turn = el('turn-cache'), duet = el('flash-duet'), chain = el('rt-chain'), ahead = el('flash-ahead');
        const graph = el('flash-graph'), checkpoint = el('flash-checkpoint'), dir = el('rt-dir'), picker = el('rt-picker');
        graph.disabled = adaptive;
        let picking = false;
        const depth = () => chain?.value === 'auto' ? 'auto' : chain?.value === '2';
        function read() {
            const mib = checkpoint.valueAsNumber, path = dir?.value.trim().replace(/^"(.+)"$/, '$1') || '';
            return graph.checked || mib || path || turn?.checked ? {model_id:flash,graph:graph.checked,
                checkpoint_mib:mib,draft_dir:path,...(turn?.checked ? {turn_cache:true} : {}),
                ...(depth() && path ? {rt_chain:depth()} : {}),
                ...(ahead?.checked && depth() && path ? {ahead:true} : {}),
                ...(duet?.checked && path ? {duet:true} : {})} : {};
        }
        function validate() {
            const next = read(), missing = [];
            if (config.gpus.length !== 2) missing.push('选择两张显卡');
            if (config.parallel !== 1) missing.push('使用单路');
            if (config.context > maximum) missing.push(`上下文调至 ${number(maximum)} 以内`);
            if (!graph.checked) missing.push('开启 CUDA Graph');
            if (!(checkpoint.valueAsNumber > 0)) missing.push('设置正数断点预算');
            const error = !checkpoint.validity.valid ? '断点预算须为非负整数。' :
                next.turn_cache && !(next.graph && next.checkpoint_mib) ? '加速追问需要开启 Graph 并设置正数断点预算。' :
                next.draft_dir && missing.length ? '请先满足 RT 条件，或清空目录。' : '';
            put('rt-hint',missing.length ? '启用 RT 还需' + missing.join('、') + '。' :
                `Q4_0 草稿额外占用显存。${state.capabilities.flash_rt_sampling ? '主模型按请求采样，草稿只做预测。' : '此版本需要贪心采样。'}本机 RT 最多 ${number(maximum)} token，${extended ?
                    '预填窗口由引擎分配' : '窗口最多 1,024 行'}。`);
            put('flash-error',error);
            if (dir) {
                dir.disabled = picking || (missing.length > 0 && !dir.value);
                el('clear-rt').disabled = picking || !dir.value;
                if (picker) picker.disabled = picking || missing.length > 0;
            }
            const verified = state.plan?.flash_draft_bytes > 0 && next.draft_dir && next.draft_dir === active.draft_dir;
            for (const option of [duet,chain]) {
                if (!option) continue;
                option.disabled = picking || !verified || !!error;
                if (!verified && option === chain) chain.value = '1';
                else if (!verified) option.checked = false;
            }
            if (duet) duet.disabled ||= adaptive || (mixedPair && !!depth());
            if (mixedPair && chain && duet?.checked) chain.disabled = true;
            if (ahead) {
                if (!verified || !depth() || duet?.checked) ahead.checked = false;
                ahead.disabled = chain.disabled || !depth() || !!duet?.checked || config.cores < 2;
                if (duet && ahead.checked) duet.disabled = true;
            }
            const equal = next.graph === active.graph && next.checkpoint_mib === active.checkpoint_mib &&
                !!next.turn_cache === !!active.turn_cache && !!duet?.checked === !!active.duet &&
                !!ahead?.checked === !!active.ahead &&
                depth() === (active.rt_chain || false) &&
                (next.draft_dir || '') === (active.draft_dir || '');
            el('accept').disabled = picking || equal || !!error;
        }
        function set(value) {
            graph.checked = !!value.graph;
            if (turn) turn.checked = !!value.turn_cache;
            if (duet) duet.checked = !!value.duet;
            if (ahead) ahead.checked = !!value.ahead;
            if (chain) chain.value = value.rt_chain === 'auto' ? 'auto' : value.rt_chain ? '2' : '1';
            checkpoint.value = value.checkpoint_mib ?? 0;
            if (dir) dir.value = value.draft_dir || '';
            validate();
        }
        el('flash-settings').oninput = validate;
        el('flash-settings').onclick = event => {
            const n = event.target.dataset.budget;
            if (n) { checkpoint.value = n; validate(); }
        };
        el('reset-flash').onclick = () => set({graph:adaptive});
        if (dir) el('clear-rt').onclick = () => { dir.value = ''; validate(); };
        if (picker) picker.onclick = () => {
            picking = true;
            validate();
            put('rt-hint','请在本机选择匹配的草稿目录。');
            app.act('pick_weights',{kind:'directory'}, task => {
                if (!el('modal').open || el('rt-picker') !== picker) return;
                picking = false;
                if (task?.result?.weights) dir.value = task.result.weights;
                validate();
                if (task?.status === 'error') put('flash-error',task.message);
            });
        };
        set(active);
    }

    function checkpointCapacity(plan) {
        const {flash_checkpoint_bytes:room,flash_checkpoint_full_bytes:full,flash_checkpoint_tokens:tokens,
            context_per_lane:context} = plan;
        if (!measuredRoom(plan) || !context) return '';
        const share = room >= 2*full ? '两份历史可以同时存满。' :
            room >= full ? '两份共享额度，第一份存满后还剩 ' + memory(room-full) + '。' :
            '两份历史共享额度，空间不足时会跳过让位或重算。';
        return html`<div class="checkpoint-coverage">
            <div class="row"><strong>单份可暂存</strong><span>${number(tokens)} / ${number(context)} token</span></div>
            ${meter(tokens,context)}
            <p><span title="${number(full)} B">一份完整历史需 ${number(toMiB(full))} MiB 断点额度。</span>${share}</p>
        </div>`;
    }

    function duetStatus(plan) {
        if (plan.flash_duet === false) {
            const reasons = {
                'requires two GPU stages':'需要两张显卡分段执行，首段至少有两层。',
                'requires all experts resident':'显存不足以常驻所有专家。',
                'requires the RT graph with MTP 1':'需要 RT 单步草稿和 CUDA Graph。',
                'requires the RT graph with MTP':'需要 RT 草稿和 CUDA Graph。',
                'requires two CPU cores':'请分配至少两个 CPU 核心。',
                'requires the turn cache':'请增加断点额度，为切换请求保留空间。',
                'insufficient host RAM for the second request':'主存预算不足以接入第二路。',
                'insufficient checkpoint or GPU scratch space':'断点额度或显卡临时空间不足。',
                'insufficient scratch space for the second prompt':'第二路输入的显卡临时空间不足。'
            };
            const reason = plan.flash_duet_reason;
            return html`<p class="warning">双流交错已退回单路。${reasons[reason] || reason || '引擎未报告原因。'}</p>`;
        }
        if (!plan.flash_duet) return '';
        return html`<p>双流交错共用 ${number(plan.runtime_submitters)} 个提交线程，额外主存 ${memory(plan.flash_duet_extra_bytes)} 已计入总量。
            第二路上限分别核算，实际取决于剩余空间。接入时主路可能暂停。</p>`;
    }

    function status(plan,state) {
        const id = plan.model_id || state?.capabilities.model_id;
        if (id === flash) return html`<div class="row draft-status">
            <small>Graph ${plan.graph ? '开启' : '关闭'} · 断点 ${memory(plan.flash_checkpoint_bytes)}
            ${plan.flash_turn_cache ? ' · 加速追问' : ''}
            ${plan.flash_draft_bytes > 0 ? (plan.adaptive_mtp ? ' · RT 自动（最多双步）' :
                plan.mtp_max === 2 ? (plan.flash_ahead ? ' · RT 三行验证' : ' · RT 三行验证（采样时单步）') : ' · RT 单步') : ''}
            ${plan.flash_ahead ? ' · 单流提前验证（实验）' : ''}</small>
            ${state?.capabilities.flash_options ? html`<button class="link" id="configure-flash" aria-haspopup="dialog" ${disabled(app.busy())}>图与断点 ${icon('arrow')}</button>` : ''}
        </div>${duetStatus(plan)}${checkpointCapacity(plan)}`;
        if (plan.cpu_gate_slots) return '';
        const allow = state && limit(state) && [qwen,bonsai].includes(id);
        if (!allow && !plan.mtp_max && !plan.lookup_max)
            return id === bonsai && (plan.parallel > 1 || plan.batch_decode) ? html`<p>使用单路且关闭合批后可配置草稿与查找。</p>` : '';
        const label = id === qwen && state?.config.gpus.length === 1 ?
            (state.capabilities.batch_verify_option ? '草稿、窗口与验证' : '草稿与窗口') : '草稿与查找';
        return html`<div class="row draft-status">
            <small>MTP ${plan.mtp_max ? (plan.adaptive_mtp ? '自动，最深 ' : '深度 ') + number(plan.mtp_max) : '关闭'}
                · 原文查找 ${plan.lookup_max || '关闭'}${plan.batch_verify ? ' · 联合验证' : ''}</small>
            ${allow ? html`<button class="link" id="configure-draft" aria-haspopup="dialog" ${disabled(app.busy())}>
                    ${label} ${icon('arrow')}</button>` : ''}
        </div>
        ${state?.config.inference?.wide_cache ? html`<p>大窗口 · ${plan.projection_cache_bytes > 0 ?
            '投影缓存 ' + memory(plan.projection_cache_bytes) : '未分配投影缓存'} · 仅支持默认分配</p>` : ''}`;
    }
    function cost(state, prior) {
        const plan = state.plan, value = get(state.config), rt = value.model_id === flash;
        const costs = rt ? [['启动预载','flash_preload_bytes'],['RT 额外显存','flash_draft_bytes'],
            ['断点内存','flash_checkpoint_bytes'],['双流额外主存','flash_duet_extra_bytes'],
            ['主机用量合计',p => p.host_weights + p.state_and_work_bytes]] :
            [['每路状态','per_lane_bytes'],['状态和工作区','state_and_work_bytes'],['计划显存','vram_bytes']];
        const previous = prior && prior.model_id === plan.model_id;
        const showWindow = rt ? flashBoost(state.config) : value.wide_cache || mixed(state.config);
        if (showWindow) costs.push(['预填窗口 · 行','prefill_window',number]);
        if ((!rt && showWindow) || plan.projection_cache_bytes || (previous && prior.projection_cache_bytes))
            costs.push(['投影缓存','projection_cache_bytes']);
        if (plan.hc_verify_bytes || (previous && prior.hc_verify_bytes))
            costs.push(['其中 · 验证面板','hc_verify_bytes']);
        if (plan.winner_bytes || (previous && prior.winner_bytes))
            costs.push(['其中 · 词表筛选','winner_bytes']);
        if (rt && measuredRoom(plan))
            costs.push(['单份可暂存 · token','flash_checkpoint_tokens',number]);
        if (plan.prefill_helper && plan.kv_pool_bytes) costs.push(['共享 KV 池','kv_pool_bytes']);
        if (plan.model_id === qwen && (plan.expert_cache_slots || prior?.expert_cache_slots))
            costs.push(['动态专家槽','expert_cache_slots',number]);
        const reserved = value.checkpoint_mib * 2**20;
        const minimum = rt && measuredRoom(plan) && plan.flash_checkpoint_full_bytes > plan.flash_checkpoint_bytes ?
            toMiB(plan.host_weights + plan.state_and_work_bytes - plan.flash_checkpoint_bytes + plan.flash_checkpoint_full_bytes) : 0;
        const item = (p,k) => typeof k === 'function' ? k(p) : p[k];
        const cell = (n,fmt = memory) => html`<td title="${hasNumber(n) ? number(n) + (fmt === memory ? ' B' : '') : ''}">${fmt(n)}</td>`;
        return html`<section class="panel policy-result" id="inference-cost">
            <div class="row"><h3>${rt ? '图与断点' : mixed(state.config) ? '高性能预填' : value.wide_cache ? '大窗口' : '草稿与查找'} · 用量</h3>
                <button class="link" id="reset-inference" ${disabled(app.busy())}>${mixed(state.config) ? '返回日用并预览' : '跟随目标并预览'}</button></div>
            <table class="compare-grid policy-cost">
                <thead><tr><th scope="col">核算项目</th>${previous ? html`<th scope="col">上次预览</th>` : ''}<th scope="col">当前</th></tr></thead>
                <tbody>${costs.filter(([,k]) => hasNumber(item(plan,k))).map(([label,k,fmt]) => html`<tr>
                    <th scope="row">${label}</th>${previous ? cell(item(prior,k),fmt) : ''}${cell(item(plan,k),fmt)}
                </tr>`)}</tbody>
            </table>
            ${rt ? html`<p>主机用量含权重、工作区和断点。预载和 RT 已计入显存。${plan.flash_checkpoint_bytes < reserved ?
                '申请上限 ' + memory(reserved) + '，引擎已按状态大小和可用内存缩减。' : ''}</p>
                ${minimum > state.config.ram_mib ? html`<p>按本次分配，存满一份历史至少需 ${number(minimum)} MiB 主机内存。</p>` : ''}` :
                mixed(state.config) ? html`<p>投影缓存已计入显存。运行后可在请求详情查看整数补偿和 FP16 投影的实际用量。</p>` :
                value.wide_cache ? html`<p>${plan.projection_cache_bytes > 0 ?
                    '投影缓存已计入计划显存。' : '仅大窗口生效，未分配投影缓存。'}实际耗时可在运行页对照。</p>` :
                html`<p>每路状态已计入工作区。产生草稿后，可在请求详情查看采纳量。</p>`}
        </section>`;
    }
    return {mixed,flashBoost,precision,performanceIssue,performanceHint,custom,priced,summary,cpuSummary,key,kvIssue,settings,draftSettings,portable,adapt,wideIssue,clearWide,configureDraft,configureFlash,status,cost};
})();
