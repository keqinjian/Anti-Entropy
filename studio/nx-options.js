'use strict';

// Engine options for the deployment page. Only a fresh native plan can price them; the engine re-checks every choice.
const nxOpt = (() => {
    const QWEN = 'qwen4-35b-a3b', BONSAI = 'ternary-bonsai-2.5-27b', FLASH = 'qwen3.8-flash-next-q8g';
    const RECIPES = ['staged','guarded'], FLASH_IQ = 'flash-iq';
    const DEPTHS = ['engine','auto','0','1','2','3','4'], WINDOWS = [128,256,512,1024,2048,4096];
    const {num, mem} = fmt;
    const usedOf = (a, b) => mem(a) + ' / ' + mem(b);
    const layerRange = (b, e) => b + (e === b + 1 ? '' : '–' + (e - 1)) + ' 层';
    const toMiB = b => Math.ceil(b / 2**20);
    const modelOf = s => s.plan?.model_id || s.capabilities.model_id;
    // Studio normalizes older probes. A missing device has no eligible paths.
    const unavailable = {qwen_boost:null, flash_boost:null, prefill_helpers:[]};
    const deviceCaps = card => card?.capabilities ?? unavailable;
    const qwenWeights = {iq3_xxs:'IQ3_XXS · 实验', q6_k_xl:'Q6_K_XL'};
    const modelWeights = {...qwenWeights, flash_q8g_iq3_s:'Q8G IQ3_S · 实验'};
    const weightLabel = plan => modelWeights[plan?.variant] || (plan?.model_id === FLASH ? 'Q8G · 实验' : '');
    const mtpLabel = p => p.mtp_max ? (p.adaptive_mtp ? '自动 · 最多 ' : '固定 ') + num(p.mtp_max) + ' 步' : '关闭';
    // Trust the native plan, validated headers or a verified download, never the file name.
    function weightVariant(s,c) {
        if (!c.weights) return;
        return (c.weights === s.config.weights && (s.plan?.variant || s.capabilities.variant)) ||
            nxGuide.checkedVariant(c) || nxModels.lookup(s,c.weights)?.variant || s.download?.variants?.find(v => v.status === 'ready' && v.folder === c.weights)?.variant;
    }
    function selectedModel(s, c = s.config) {
        if (!c.weights) return null;
        return (c.weights === s.config.weights && modelOf(s)) ||
            nxGuide.checkedModel(c) || nxModels.lookup(s,c.weights)?.model_id ||
            s.download?.variants?.find(v => v.status === 'ready' && v.folder === c.weights)?.model_id ||
            (weightVariant(s,c) === 'flash_q8g_iq3_s' ? FLASH : null);
    }
    const isIQ3XXS = (s, c = s.config) => weightVariant(s,c) === 'iq3_xxs';
    const rtLimit = s => s.capabilities.flash_rt_context_max || 16384;
    const experimental = id => !!id && id !== QWEN;
    const name = id => (modelName(id) || '本机模型') + (experimental(id) ? ' · 实验性' : '');
    const isBonsai = id => id?.startsWith('ternary-bonsai-');
    const gpuMax = (s,c) => isIQ3XXS(s,c) || isBonsai(selectedModel(s,c)) ? 1 : 4;
    const contextMax = (s,c) => {
        const id = selectedModel(s,c);
        return c.inference?.replica_lanes || [QWEN,FLASH].includes(id) || isBonsai(id) ? 262144 : 2147483647;
    };
    // A failed probe retains the last physical grants, but they cannot justify new work.
    const inventoryIssue = s => s?.capabilities?.inventory_error || '';
    const flashBoost = c => c?.inference?.matmul === FLASH_IQ;
    const mixed = c => RECIPES.includes(c?.inference?.matmul) || flashBoost(c);
    const tier = mode => mode === FLASH_IQ ? 'Flash Boost · 实验' : RECIPES.includes(mode) ? 'Boost · ' + mode : '日用 · 严格';
    const accept = () => $('nx-modal-actions').querySelector('.pri');

    function get(c) {
        if (c.inference) return c.inference;
        const {bonsai_mtp:mtp = 'engine', bonsai_lookup:lookup = null} = c;
        return mtp !== 'engine' || lookup != null ? {model_id:BONSAI, mtp, lookup} : {};
    }
    const custom = c => !!get(c).model_id;
    function priced(c) {
        const v = get(c);
        return !!v.model_id && !v.cpu_experts && !v.replica_lanes && (!v.prefill_helper || v.mtp !== 'engine' || v.lookup != null);
    }

    // ---------- replicas ----------
    const replicaParallel = first => first < 4 ? 4 : 8;
    function replicaLabel({replicas, replica_lanes:k, replica_count}) {
        const lanes = replicas?.map(p => p.parallel) ?? (replica_count === 3 ? [k, 7 - k, 1] : [k, replicaParallel(k) - k]);
        return `${lanes.length === 3 ? '三' : '双'}副本 · ${lanes.join(' + ')} 路`;
    }
    const REPLICAS = [['0','关闭'], ['2','双副本 · 2 + 2','pair'], ['3','双副本 · 3 + 1','pair'], ['6','双副本 · 6 + 2'],
        ['5','双副本 · 5 + 3'], ['5:3','三副本 · 5 + 2 + 1','triple'], ['4:3','三副本 · 4 + 3 + 1','triple']];
    function replicaIssue(c) {
        const count = c.inference?.replica_count || 2;
        if (c.inference?.replica_lanes && c.parallel === 4 && c.gpus.length !== 2) return '四路双副本需要两张显卡，每组独占一张。';
        if (c.gpus.length < count) return `请至少选择 ${count} 张显卡，每组独占一张或多张卡。`;
        if (!(c.context >= 4096 && c.context <= 262144)) return '每路上下文需在 4,096–262,144 之间。';
        if (!(c.cores >= count)) return `每组至少分配一个物理核，请选择 ${count} 核或更多。`;
        if (c.kv_pool_tokens) return '多副本使用独立上下文，请将共享 KV 池设为 0。';
        if ((custom(c) && !c.inference?.replica_lanes) || (c.codec_policy && c.codec_policy !== 'baseline'))
            return '请先关闭手选推理设置，恢复默认分配。';
        return '';
    }

    // ---------- segmented prefill (primary keeps the whole model, helpers hold contiguous copies) ----------
    const helperOn = c => !!c.inference?.prefill_helper;
    const sm70 = (devices, gpu) => devices.some(d => d.gpu === gpu && d.sm === 70);
    const volta = (c, devices) => c.gpus.slice(1).some(g => sm70(devices, g.gpu));
    const needsPhase = (c, devices) => helperOn(c) && (mixed(c) || volta(c, devices));
    function cutIssue(c, devices, ends) {
        const v = c.inference;
        ends ??= v.cuts || [v.split];
        const card = c.gpus.slice(1).find((g, i) => ends[i] > 20 && sm70(devices, g.gpu));
        return card ? `高性能档下，GPU ${card.gpu}（SM 70）的结束切点不得超过 20。请调整切点或改用自动分段。` : '';
    }
    const pilot = count => count === 3 ? '三卡实验' : count === 4 ? '四卡实验' : '';
    // Qwen4 uses two pinned 8192-float rows per window position at each handoff (qwen_plan.hpp).
    const bridge = (count, window) => window ? (count - 1) * 2 * window * 8192 * 4 : 0;
    const helpers = h => [{gpu:h.gpu, begin:0, end:h.layers, bytes:h.bytes}, ...(h.following || [])];
    function helperOptions(v) {
        if (!v.prefill_helper) return {};
        const {split = null, window = null} = v;
        return v.cuts ? {prefill_helper:true, split, window, cuts:v.cuts} : {prefill_helper:true, split, window};
    }
    function constraint(c, devices) {
        const selected = c.gpus.map(g => devices.find(d => d.gpu === g.gpu));
        const cuts = c.inference?.cuts;
        if (cuts && selected.length !== cuts.length + 1) return `这些切点需要 ${cuts.length + 1} 张卡，请按顺序补选设备或改回自动分段。`;
        if (selected.length < 2) return '分段预填需要选择 2–4 张显卡。';
        const allowed = deviceCaps(selected[0]).prefill_helpers;
        if (!allowed.length) return '主卡不支持分段预填，请调整显卡顺序。';
        if (selected.slice(1).some(d => !allowed.includes(d?.sm)))
            return '请为当前主卡选择 SM ' + allowed.join(' 或 SM ') + ' 的辅助卡。';
        if (c.cores < selected.length) return '每张卡至少配 1 核。请将 CPU 物理核调至 ' + selected.length + ' 或以上。';
        return helperOn(c) && mixed(c) ? cutIssue(c, devices) : '';
    }
    // A cut is the first layer on the next card.
    const increasingCuts = (cuts, minimum) => Array.isArray(cuts) && cuts.length >= minimum && cuts.length <= 3 &&
        cuts.every((x, i) => Number.isInteger(x) && x >= 2 && x < 40 && (!i || x > cuts[i - 1]));
    const cutsValid = cuts => increasingCuts(cuts, 2);
    function clearStageCuts(c) {
        const v = get(c);
        delete v.stage_cuts;
        if (Object.keys(v).every(k => ['model_id','mtp','lookup'].includes(k)) && (v.mtp ?? 'engine') === 'engine' && v.lookup == null)
            c.inference = {};
    }
    const cutLabel = cuts => cuts?.length ? cuts.join(' / ') : '自动';
    const sameCuts = (a, b) => cutLabel(a) === cutLabel(b);
    const plannedCuts = plan => plan?.prefill_helper?.following?.length ? [plan.prefill_helper.layers, ...plan.prefill_helper.following.map(x => x.end)] : null;
    const cutOrder = c => [...c.gpus.slice(1), c.gpus[0]].map(g => g.gpu);

    // ---------- inference options ----------
    const depthNames = {engine:'跟随目标', auto:'自动深度', 0:'关闭'};
    const cpuSummary = (cores, budget, depth) => ['1','2','auto'].includes(depth) ?
        `CPU 仅预填 · ${cores - 1} 个工作线程 · 分流预算 ${budget}` : `CPU 协助 · ${cores} 核 · 解码每层最多 ${budget} 个专家`;
    function summary(c) {
        const v = get(c), mtp = v.mtp ?? 'engine';
        if (!v.model_id) return '';
        if (v.replica_lanes) return replicaLabel(v);
        if (v.model_id === FLASH) return [flashBoost(c) && 'Flash Boost', v.graph && '启用 Graph', v.checkpoint_mib && '断点上限 ' + num(v.checkpoint_mib) + ' MiB',
            v.turn_cache && '加速追问', v.draft_dir && (v.rt_chain === 'auto' ? 'RT 自动' : v.rt_chain ? 'RT 双步' : 'RT 单步'),
            v.ahead && '提前验证（实验）', v.duet && '申请双流交错'].filter(Boolean).join(' · ');
        return [mixed(c) && 'Boost · 混合预填', v.prefill_helper && '分段预填', v.window && num(v.window) + ' 行窗口', v.split && '副卡 ' + v.split + ' 层',
            Array.isArray(v.stage_cuts) && '固定分层 · 切点 ' + cutLabel(v.stage_cuts),
            v.cuts && '切点 ' + cutLabel(v.cuts), v.wide_cache && '4,096 行大窗口 · 自动投影缓存',
            v.cpu_experts && cpuSummary(c.cores, v.cpu_experts, mtp), v.batch_verify && '联合验证',
            (mtp !== 'engine' || v.lookup != null) && `MTP ${depthNames[mtp] || mtp} · 原文查找 ${v.lookup ?? '跟随目标'}`].filter(Boolean).join(' · ');
    }
    function settings(c, value = {}) {
        if ('bonsai_mtp' in c && !('inference' in c)) return {bonsai_mtp:value.mtp || 'engine', bonsai_lookup:value.lookup ?? null};
        if (c.kv_format === 'adaptive' && c.inference?.model_id === FLASH && !value.model_id)
            return {inference:{model_id:FLASH, graph:true, checkpoint_mib:0, draft_dir:''}, codec_policy:'baseline'};
        if (value.ahead) return {inference:value, codec_policy:'phase'};
        if (c.codec_policy === 'elastic' && c.inference?.cpu_experts && !value.cpu_experts) return {inference:value, codec_policy:'baseline'};
        if (c.inference?.ahead && !value.graph) return {inference:value, codec_policy:'baseline'};
        return {inference:value};
    }
    function draftSettings(c, value) {
        if (value && c.inference?.stage_cuts) value = {model_id:QWEN, mtp:'engine', lookup:null, ...value, stage_cuts:c.inference.stage_cuts};
        if (RECIPES.includes(get(c).matmul)) value = {model_id:QWEN, mtp:'engine', lookup:null, ...value, matmul:get(c).matmul};
        if (helperOn(c)) value = {...get(c), mtp:'engine', lookup:null, ...value};
        return settings(c, value);
    }
    function kvIssue(c, id, caps) {
        const v = get(c);
        id ||= v.model_id;
        if (id && id !== QWEN && id !== FLASH) return '此模型只支持 FP32 历史。';
        // A local preset may be loaded before the first capability probe.
        if (!caps.kv_formats?.includes('adaptive') && (caps.model_id || c.kv_format !== 'adaptive'))
            return caps.model_id ? '当前引擎未提供自适应 KV，请使用 FP32。' : '先预览预算，核对模型与引擎支持。';
        if (c.parallel !== 1 || c.kv_pool_tokens || v.batch_verify || v.replica_lanes) return '自适应 KV 需要单路独立历史，请关闭共享池、联合验证和多副本。';
        if (id === FLASH) {
            if (v.duet) return 'Flash 双流交错使用 FP32 历史。请先在「图与断点」中关闭双流。';
            if (!v.graph) return 'Flash 自适应 KV 需要启用 CUDA Graph，并让专家全部常驻。';
        } else if (c.gpus.length !== 1 || c.context <= 2048 || v.prefill_helper) {
            return 'Qwen4 自适应 KV 需要单卡、上下文大于 2,048，且关闭分段预填。';
        }
        return '';
    }
    function precision(c, fast, s, mode = s.capabilities.performance_mode) {
        if (flashBoost(c) || (fast && mode === FLASH_IQ)) {
            const v = {model_id:FLASH, graph:false, checkpoint_mib:0, draft_dir:'', ...get(c)};
            if (fast) v.matmul = FLASH_IQ;
            else delete v.matmul;
            return settings(c, v.matmul || v.graph || v.checkpoint_mib || v.draft_dir ? v : {});
        }
        const v = {model_id:QWEN, mtp:'engine', lookup:null, ...get(c)};
        if (fast) v.matmul = mode;
        else delete v.matmul;
        if (v.prefill_helper) return {inference:v, codec_policy:fast || volta(c, s.devices) ? 'phase' : 'baseline'};
        return settings(c, v.matmul || v.cpu_experts || v.wide_cache || v.batch_verify || v.stage_cuts || v.mtp !== 'engine' || v.lookup != null ? v : {});
    }
    function performanceIssue(c, s, id) {
        if (c.inference?.replica_lanes) return '多副本固定使用日用严格档，暂停自动调优和长文分段预填。';
        const cards = c.gpus.map(g => deviceCaps(s.devices.find(d => d.gpu === g.gpu)));
        if (id === FLASH) {
            if (!cards.every(d => d.flash_boost) || !cards.some(d => d.flash_boost === 'primary'))
                return 'Flash Boost 需要至少一张支持主计算的显卡，所有选中显卡均需支持该档位。';
            if (s.plan?.boost_matmul === FLASH_IQ && s.capabilities.performance_mode === FLASH_IQ) return '';
            if (s.plan?.prefill_window < 512) return 'Flash Boost 至少需要 512 行预填窗口，请调整预算后预览。';
            if (s.plan?.flash_packed_experts === false) return '当前未采用常驻 IQ 专家布局。请核对分阶段驻留和 RT 设置。';
            return '本次预览未提供 Flash Boost，请使用日用档。';
        }
        if (id !== QWEN) return '预览预算后可查看此模型支持的计算档。';
        if (cards.some(d => !d.qwen_boost)) return '所选显卡不全支持 Boost，请使用严格档或调整选卡。';
        if (!RECIPES.includes(s.capabilities.performance_mode)) return '当前配置不支持混合预填。';
        if (helperOn(c)) {
            if (c.inference.window !== 4096) return '高性能档需将分段窗口设为 4,096 行并预览。';
            return constraint(c, s.devices) || cutIssue(c, s.devices);
        }
        if (s.capabilities.qwen_stream_boost && c.parallel === 1 && c.gpus.length <= 2 &&
            ['baseline','mapped','adaptive','elastic','phase'].includes(c.codec_policy)) return '';
        if (c.gpus.length !== 1) return '多卡 Boost 需双卡单路，或启用长文分段预填并选择 4,096 行窗口。';
        if (c.codec_policy && c.codec_policy !== 'baseline') return '要使用高性能档，请先恢复默认分配。';
        return '';
    }
    function performanceHint(mode, plan, sms) {
        const older = sms.some(sm => sm < 80), newer = sms.some(sm => sm >= 80);
        const method = older && newer ? '按卡选用双段 FP16 或整数' : older ? '采用双段 FP16' : '采用整数';
        const hint = mode === 'guarded' ? `guarded · 大块预填${method}补偿，短块保留 FP32。` :
            'staged · 前段保留 FP32，尾层投影可用 FP16。';
        if (plan?.prefill_window < 1024) return hint + `当前窗口 ${fmt.num(plan.prefill_window)} 行，混合计算收益受限。`;
        return hint + (plan?.expert_cache_slots > 0 ? '专家计算精度由驻留布局和输入行数决定。' : '');
    }
    // A new budget needs a new quote. Keep explicit choices until the layout changes.
    function adapt(c, previous, s) {
        const devicesChanged = c.gpus.length !== previous.gpus.length || c.gpus.some((g, i) => g.gpu !== previous.gpus[i].gpu);
        const layoutChanged = devicesChanged || c.weights !== previous.weights || c.parallel !== previous.parallel ||
            !!c.kv_pool_tokens !== !!previous.kv_pool_tokens || helperOn(c) !== helperOn(previous) || c.inference?.window !== previous.inference?.window;
        const note = adaptOptions(c, previous, s, devicesChanged, layoutChanged);
        const v = get(c);
        if (needsPhase(c, s.devices)) {
            v.window = 4096;
            c.codec_policy = 'phase';
        } else if (layoutChanged && c.codec_policy && !v.ahead && !flashBoost(c) && !(v.rt_chain && c.codec_policy === 'phase')) {
            c.codec_policy = 'baseline';
        }
        return note;
    }
    function adaptOptions(c, previous, s, devicesChanged, layoutChanged) {
        const v = get(c);
        if (!v.model_id) return '';
        if ((previous.weights && c.weights !== previous.weights) || (v.model_id !== QWEN && c.parallel !== 1)) {
            Object.assign(c, settings(c));
            return '已清除上一模型或单路专用的推理设置。';
        }
        if (v.replica_lanes && c.parallel !== replicaParallel(v.replica_lanes)) {
            c.inference = {};
            return '已切换并发路数，多副本已关闭。';
        }
        const resetBoost = mixed(c) && !flashBoost(c) && (devicesChanged ||
            (c.gpus.length === 2 && !helperOn(c) && c.parallel !== 1));
        if (resetBoost) delete v.matmul;
        if (v.stage_cuts && devicesChanged) {
            const cpu = v.cpu_experts;
            delete v.cpu_experts;
            clearStageCuts(c);
            return '显卡或顺序已变，已清除固定分层' + (cpu ? '和 CPU 协助' : '') + (resetBoost ? '，恢复严格计算' : '') + '。请重新预览。';
        }
        if (v.cpu_experts && (layoutChanged || c.cores < 4 || (c.codec_policy === 'elastic' && c.context < 512))) {
            delete v.cpu_experts;
            if (c.codec_policy === 'elastic') c.codec_policy = 'baseline';
            const reason = c.cores < 4 ? 'CPU 协助至少需要 4 个物理核' : layoutChanged ? '设备或并发设置已变' : '双路动态缓存每路至少需要 512 个上下文位置';
            return reason + '，已关闭 CPU 协助' + (resetBoost ? '并恢复严格计算' : '') + '，保留 MTP 和原文查找设置。';
        }
        const resetFlash = flashBoost(c) && (devicesChanged || c.codec_policy !== previous.codec_policy);
        if (resetFlash) delete v.matmul;
        if (resetBoost) {
            if (c.gpus.length !== 1) delete v.batch_verify;
            if (v.split != null && c.gpus.length !== 2) v.split = null;
            Object.assign(c, precision(c, false, s));
            return '显卡或并发已变化，已恢复严格计算。重新预览后可查看 Boost 支持。';
        }
        if (v.split != null && c.gpus.length > 2) {
            v.split = null;
            return '已增加辅助卡，分段层数改为自动分配。';
        }
        if (v.batch_verify && (c.gpus.length > 1 || c.parallel === 1)) {
            delete v.batch_verify;
            return '联合验证需要单卡 2–8 路，已关闭联合验证并保留草稿与查找设置。';
        }
        // A loaded local profile keeps its directory until the engine has identified the model again.
        if (v.draft_dir && (c.gpus.length !== 2 || (c.context > rtLimit(s) && (c.context !== previous.context || s.capabilities.flash_options)))) {
            delete v.matmul;
            v.draft_dir = '';
            delete v.duet;
            delete v.rt_chain;
            delete v.ahead;
            return `RT 需要双卡且上下文不超过 ${num(rtLimit(s))}。已移除草稿目录，保留图和断点预算。`;
        }
        if ((v.rt_chain || v.duet) && (v.draft_dir !== previous.inference?.draft_dir || devicesChanged)) {
            delete v.rt_chain;
            delete v.ahead;
            delete v.duet;
            return '草稿目录或显卡顺序已变，已切回单流 RT 单步。请重新预览。';
        }
        if (v.ahead && (c.cores < 2 || c.codec_policy !== 'phase')) {
            delete v.ahead;
            return '已关闭提前验证。此选项需要分阶段驻留和至少两个 CPU 核心。';
        }
        return resetFlash ? '显卡或驻留策略已变化，已恢复日用。重新预览后可选择 Flash Boost。' : '';
    }
    const limit = s => s.capabilities.draft_lookup_max ?? (s.capabilities.bonsai_draft ? 31 : null);
    function wideIssue(c) {
        if (c.gpus.length !== 1 || helperOn(c)) return '大窗口仅支持单卡独立预填。';
        if (c.codec_policy && c.codec_policy !== 'baseline' && !(c.codec_policy === 'phase' && c.parallel === 1))
            return '大窗口支持默认分配或单路分阶段驻留。';
        if (!['balanced','decode'].includes(c.goal) || c.context < 4096) return '大窗口可选均衡或连续生成，单路上下文至少 4,096 token。';
        return '';
    }
    function clearWide(c) {
        const v = get(c);
        if (v.mtp === 'engine' && v.lookup == null && !mixed(c)) c.inference = {};
        else delete v.wide_cache;
    }
    function pinIssue(s,c) {
        if (c.pinned_mib > c.ram_mib) return '锁页内存已超出总内存上限，请调低锁页内存。';
        if (c.pinned_mib === 0 && selectedModel(s,c) === FLASH)
            return 'Flash Next 的 GPU 专家搬运需要非零锁页额度。请在 RAM 上限内设置锁页内存，再由引擎核算实际最低值。';
        if (c.pinned_mib === 0 && (Object.hasOwn(qwenWeights,weightVariant(s,c)) || nxGuide.checkedModel(c) === QWEN ||
            (c.weights && c.weights === s.config.weights && modelOf(s) === QWEN)))
            return 'Qwen4 传输词嵌入需要锁页内存。请在内存上限内设置非零额度，可先用 128 MiB。';
        return '';
    }
    function gpuIssue(s,c) {
        const stale = inventoryIssue(s);
        if (stale) return stale;
        if (!c.gpus.length) return selectedModel(s,c) === FLASH ?
            'Studio 的 Flash 推荐需要显卡。无 NVIDIA CUDA 设备时可从命令行用 ae run <权重目录> --cpu 试用。' :
            gpuMax(s,c) === 1 ? '此模型需要选择一张显卡。' : '至少选择一张显卡，最多可选四张。';
        if (c.gpus.length > gpuMax(s,c)) {
            if (isIQ3XXS(s,c)) return 'IQ3 实验档请只选一张显卡，或比较推荐方案后填入单卡配置。';
            if (isBonsai(selectedModel(s,c))) return 'Bonsai 请只保留一张显卡，取消选择其余显卡后再预览。';
            return '最多可选四张显卡。';
        }
        for (const g of c.gpus) {
            const d = s.devices.find(d => d.gpu === g.gpu);
            if (!d) return '已选显卡不可用，请重新探测并选择设备。';
            if (!Number.isSafeInteger(g.vram_mib) || g.vram_mib < 1) return '请为 GPU ' + g.gpu + ' 填写有效的显存上限（MiB）。';
            if (g.vram_mib * 2**20 > d.vram_bytes) return 'GPU ' + g.gpu + ' 显存上限超过物理容量，请调低预算。';
        }
        return '';
    }
    function problem(s, c) {
        const caps = s.capabilities, id = selectedModel(s,c);
        if (!caps.engine) return '未检测到本机引擎。请用 --ae 指定安装的程序。';
        if (!caps.server) return '当前引擎未启用本地服务，无法预览或启动。';
        if (!c.weights?.trim()) return caps.pick_weights ? '请选择本机 GGUF 文件或分片目录。' : '请粘贴模型完整路径，或用 --weights 指定权重。';
        const resources = gpuIssue(s,c) || pinIssue(s,c);
        if (resources) return resources;
        if (c.parallel !== 1 && isIQ3XXS(s,c)) return 'IQ3 实验档需要单路运行，请将并发路数改为 1，或选择「日常 8K」。';
        if (id === FLASH && (c.parallel !== 1 && !(c.parallel === 2 && c.inference?.duet))) {
            return 'Flash Next 默认单路。双流须在预览通过后单独启用图与断点中的 RT 双流选项。';
        }
        if ((id === FLASH || isBonsai(id)) && c.kv_pool_tokens)
            return (id === FLASH ? 'Flash Next' : 'Bonsai') + ' 使用独立历史，请将共享 KV 池设为 0。';
        if (isBonsai(id) && c.parallel !== 1 && custom(c)) return 'Bonsai 草稿需要单路，请关闭手选推理或将并发路数改为 1。';
        if (c.inference && 'stage_cuts' in c.inference) {
            const v = c.inference;
            if (v.model_id !== QWEN || (id && id !== QWEN) || v.prefill_helper || v.split != null || v.window != null ||
                v.cuts != null || v.replica_lanes || v.wide_cache || v.batch_verify)
                return '固定分层适用于 Qwen4。请关闭分段预填、多副本和单卡专用设置。';
            if (mixed(c) && (!RECIPES.includes(v.matmul) || c.gpus.length !== 2 || c.parallel !== 1))
                return '固定分层的 Boost 需双卡单路，请调整并发或切回严格计算。';
            if (!increasingCuts(v.stage_cuts, 1) || v.stage_cuts.length + 1 !== c.gpus.length)
                return '固定分层切点应为 2–39 的递增整数，数量比显卡少一。请重新选择方案。';
        }
        if (c.kv_format === 'adaptive') {
            const issue = kvIssue(c, id, caps);
            if (issue) return issue;
        } else if ((c.kv_format || 'f32') !== 'f32') return '请选择 FP32 或自适应 KV。';
        if (c.inference?.replica_lanes) {
            const issue = replicaIssue(c);
            if (issue) return issue;
        }
        if (c.inference?.wide_cache) {
            const issue = wideIssue(c);
            if (issue) return issue;
        }
        if (helperOn(c)) {
            const issue = constraint(c, s.devices);
            if (issue) return issue;
            const split = c.inference.split;
            if (split != null && !(Number.isInteger(split) && split >= 2 && split <= 39)) return '副卡层数须为 2–39 的整数，留空自动分配。';
        }
        const cap = contextMax(s,c);
        if (c.context > cap) return `此模型每路上下文最多为 ${num(cap)} token。`;
        if (c.max_tokens >= c.context) return '输出上限须小于每路上下文，请调整「输出上限」。';
        const {kv_pool_tokens:pool, context, parallel} = c;
        if (pool && (parallel < 2 || context <= 2048)) return '共享 KV 池要求多路且每路上下文大于 2,048。填 0 可关闭。';
        const max = Math.ceil(context / 64) * 64 * parallel;
        if (pool && (pool % 64 || pool < context || pool > max)) return `共享 KV 池应在 ${num(context)}–${num(max)} 之间，取 64 的倍数。`;
        return '';
    }

    // ---------- compression and residency ----------
    const NAMES = {baseline:'默认分配', residency:'调整驻留', representation:'调整布局', joint:'联合分配', phase:'分阶段驻留',
        elastic:'动态专家缓存', mapped:'GPU 直取专家', adaptive:'自适应专家驻留', 'phase-fused':'分阶段驻留 · 实验计算'};
    const title = key => NAMES[key] || key;
    const known = key => typeof key === 'string' && Object.hasOwn(NAMES, key);
    const available = s => (s.capabilities.codec_policies || []).filter(known);
    function explanation(key, id) {
        const flash = id === FLASH;
        if (key === 'baseline') return id === QWEN ? '使用部署目标。推理参数均跟随目标时，恢复该预算已批准的调优策略。' : '使用引擎默认布局和驻留策略。';
        if (isBonsai(id)) return '交错排列 PTQ1_0 投影权重，保留嵌入和词表的原始布局。';
        if (key === 'elastic') return '预填时逐层复用压缩权重，生成时根据访问记录重新分配缓存。支持单卡和双卡，适合锁页额度较小的机器。';
        if (key === 'mapped') return 'GPU 直接读取锁页主存中的压缩专家。单路支持至多 2 个 MTP 或原文候选。单卡双路请开启共享 KV 池，关闭 MTP 和原文查找。';
        if (key === 'adaptive') return '分层预填达到 2,048 行时，借用一至两个面板装载整层专家，保留其余动态槽。生成时按近期路由留下常用专家，缺失时由 GPU 直取锁页主存。限单路，MTP 和原文查找各不超过 2。';
        if (key === 'phase-fused') return '同时启用 GPU 路由分桶、共享专家矩阵与 n-gram 计算。保留 FP32，但归约顺序不同，长文实测超出严格误差阈值，可能改变回答。';
        if (key === 'phase') return flash ? '显存不足时，按锁页和主存余额缓存常用压缩专家。全驻留时可复制交界层，长文首轮读完后移交状态。' :
            '按使用目标在常驻专家、动态槽和投影之间分配预算。偏重预填可能拖慢长输出。';
        if (key === 'residency') return flash ? '按复用情况替换专家缓存，保持原有投影布局。' : '用部分动态缓存固定专家层，减少运行时对原文件的依赖，可能延长启动。';
        if (key === 'representation') return flash ? '保持专家分配，用剩余显存缓存 FP32 投影。' : '最多分配 128 MiB 缓存投影，可能减少可动态替换的专家槽。';
        return flash ? '结合专家复用情况和剩余显存，调整替换策略并缓存投影。' : '一起核算常驻专家和投影缓存。投影上限 128 MiB，优先留足动态槽。';
    }
    function policySettings(c, devices, choice = 'baseline', cpu = 0, mtp = '0') {
        if (!cpu && c.codec_policy === 'elastic' && c.inference?.cpu_experts) return settings(c);
        const result = {codec_policy:choice};
        if (choice !== 'phase' && c.inference?.rt_chain && volta(c, devices)) result.inference = {...c.inference, ahead:false, rt_chain:false};
        else if (choice !== 'phase' && c.inference?.ahead) result.inference = {...c.inference, ahead:false};
        if (choice !== c.codec_policy && flashBoost(c)) {
            result.inference = {...(result.inference || c.inference)};
            delete result.inference.matmul;
        }
        if (cpu || c.inference?.cpu_experts) {
            // The baseline quote also drops only CPU assistance.
            if (!cpu) mtp = c.inference.mtp ?? '0';
            result.inference = {model_id:QWEN, mtp, lookup:0};
            if (mixed(c) && !flashBoost(c)) result.inference.matmul = c.inference.matmul;
            if (c.inference?.stage_cuts) result.inference.stage_cuts = c.inference.stage_cuts;
            if (cpu) result.inference.cpu_experts = cpu;
        }
        return result;
    }
    // Mapped weights are already included in pinned_bytes, but excluded from host_weights.
    const hostWeights = p => (p.host_weights || 0) + (p.mapped_expert_bytes || 0) + (p.mapped_embedding_bytes || 0);

    // ---------- dialogs ----------
    function draftDialog(s, quote) {
        const id = modelOf(s), active = get(s.config), head = s.capabilities.has_nextn;
        const iq3 = isIQ3XXS(s), direct = iq3 && s.config.codec_policy === 'mapped';
        const max = direct ? Math.min(2,limit(s)) : limit(s);
        const options = direct ? ['auto','0','1','2'] : head === false ? ['engine','0'] : DEPTHS;
        const quick = head !== false && max >= (id === QWEN ? 15 : 31), rewrite = Math.min(30, max);
        const single = id === QWEN && s.config.gpus.length === 1 && !helperOn(s.config) && !iq3;
        const issue = single && wideIssue(s.config);
        const verifyOption = single && s.capabilities.batch_verify_option;
        nx.modal({title:name(id) + (single ? ' · 推理设置' : ' · 草稿与查找'), sec:'DRAFT', body:html`
            <p class="note" style="margin-top:0">MTP 预测后续 token，原文查找复用前文片段。两者都由主模型核验。</p>
            <div class="fields">
                <label class="f"><span>MTP 深度</span><select id="op-depth">${options.map(k => html`<option value="${k}">${depthNames[k] || k}</option>`)}</select></label>
                <label class="f"><span>原文查找 · 0–${max}</span><input type="number" min="0" max="${max}" id="op-lookup" placeholder="${direct ? '关闭' : '跟随目标'}" inputmode="numeric"></label>
            </div>
            <div class="chips" style="margin-top:12px">
                ${quick ? html`<button type="button" id="op-quick">${id === QWEN ? '代码改写 · 自动 + ' + rewrite : '单路生成 · 3 + 31'}</button>` : ''}
                <button type="button" id="op-follow">${direct ? '自动 MTP · 关闭查找' : single ? '两项跟随目标' : '跟随目标'}</button><button type="button" id="op-off">关闭两项</button>
            </div>
            <p class="note">${direct ? 'IQ3 直读时，MTP 与原文查找各最多 2 步，查找留空即关闭。' : '查找填 0 关闭，留空跟随目标。'}${head === false ? '此权重没有可用草稿头，可单独使用原文查找。' :
                id === BONSAI && head == null ? '预览将核对权重中的草稿头。' : ''}${id === QWEN && max >= 30 ? '大段沿用原文可选 30。改动密集时建议 7–15，减少单次等待。' : ''}</p>
            ${single ? html`<div class="divider"></div>
                <label class="check"><input id="op-wide" type="checkbox" ${attr('disabled', issue)}> 长文预填 · 4,096 行大窗口</label>
                <p class="note">${issue || '使用 SGEMM，投影缓存按剩余显存规划。'}</p>
                ${verifyOption ? html`<label class="check"><input id="op-verify" type="checkbox"> 多路联合验证</label>
                    <p class="note">单卡 2–8 路可用。开启 MTP 或原文查找后，主模型同时核验多路候选。各路独立采样，需要额外显存。</p>` : ''}` : ''}
            ${id === QWEN ? html`<p class="note">${helperOn(s.config) ? '保留当前分段预填设置。' : '修改参数后需重新预览，可用的调优选项会随配置更新。'}</p>` : ''}
            <p class="note warn" id="op-hint" role="alert"></p>`,
            actions:[{label:'取消'}, {label:'重新核算', cls:'pri', run:() => quote(draftSettings(s.config, read()))}]});
        const depth = $('op-depth'), lookup = $('op-lookup'), wide = $('op-wide'), verify = $('op-verify');
        function read() {
            const mtp = depth.value, n = lookup.value === '' ? (direct ? 0 : null) : lookup.valueAsNumber;
            if (!wide?.checked && mtp === 'engine' && n == null) return {};
            return {model_id:id, mtp, lookup:n, ...(wide?.checked ? {wide_cache:true} : {}), ...(verify?.checked ? {batch_verify:true} : {})};
        }
        function validate() {
            if (verify) {
                const drafts = !['engine','0'].includes(depth.value) || lookup.valueAsNumber > 0;
                verify.disabled = s.config.parallel < 2 || s.config.parallel > 8 || !drafts;
                if (verify.disabled) verify.checked = false;
            }
            const next = read();
            const equal = (next.mtp ?? 'engine') === (active.mtp ?? 'engine') && !!next.wide_cache === !!active.wide_cache &&
                !!next.batch_verify === !!active.batch_verify && (next.lookup ?? null) === (active.lookup ?? null);
            accept().disabled = !lookup.validity.valid || equal;
            write('op-hint', lookup.validity.valid ? '' : `查找长度须为 0–${max} 的整数。`);
        }
        function set(mtp, n) {
            depth.value = options.includes(mtp) ? mtp : options[0];
            lookup.value = n ?? '';
            validate();
        }
        if (quick) $('op-quick').onclick = () => id === QWEN ? set('auto', rewrite) : set('3', 31);
        $('op-follow').onclick = () => direct ? set('auto', 0) : set('engine', null);
        $('op-off').onclick = () => set('0', 0);
        depth.onchange = lookup.oninput = validate;
        if (wide) { wide.checked = !!active.wide_cache; wide.onchange = validate; }
        if (verify) { verify.checked = !!active.batch_verify; verify.onchange = validate; }
        set(active.mtp, active.lookup);
    }

    function flashDialog(s, quote) {
        const c = s.config, active = get(c), caps = s.capabilities, maximum = rtLimit(s);
        const paired = c.gpus.length === 2 && c.parallel === 1 && c.context <= maximum;
        const mixedPair = paired && caps.flash_rt_fixed_pair;
        const adaptive = c.kv_format === 'adaptive';
        const canChain = paired && (mixedPair ? c.codec_policy === 'phase' : caps.flash_rt_max_proposals === 2 && s.plan?.flash_rt_max_proposals === 2);
        const extended = c.context > 16384 && maximum > 16384;
        const budgets = extended ? [640, 3840] : [384, 640];
        nx.modal({title:'Flash Next · 图与断点', sec:'FLASH', wide:true, body:html`<div id="op-flash">
            ${flashBoost(c) ? html`<p class="note" style="margin-top:0">调整图与断点后，先按日用档核算，再选择 Flash Boost。</p>` : ''}
            <label class="check"><input type="checkbox" id="op-graph"> 强制使用 CUDA Graph</label>
            <p class="note">每层 512 个专家全部常驻。${adaptive ? '关闭 Graph 或启用双流交错前，请先把历史精度改回 FP32。' : '显存不足时请取消勾选。'}</p>
            <label class="f"><span>主机断点上限 · MiB</span><input id="op-ckpt" type="number" required min="0" max="2147483647" inputmode="numeric"></label>
            <p class="note">让其他请求在工具调用时先运行。两份历史共享断点额度，受剩余主存限制。填 0 关闭。</p>
            <div class="chips">${budgets.map(x => html`<button type="button" data-budget="${x}">${num(x)} MiB</button>`)}
                <button type="button" id="op-flash-reset">${adaptive ? '仅保留 Graph' : '跟随目标'}</button></div>
            ${caps.flash_turn_option || active.turn_cache ? html`<div class="divider"></div>
                <label class="check"><input type="checkbox" id="op-turn"> 加速长文追问 · 实验</label>
                <p class="note">适合省略上一轮思考或反复改问。细分最后一窗，首次阅读可能略慢。沿用原精度，分块变化可能改变回答。</p>` : ''}
            <div class="divider"></div><div class="lab">可选 RT 草稿</div>
            ${paired ? html`<div class="row" style="margin-top:8px"><input id="op-rt" class="mono" style="flex:1" aria-label="本机 Q4_0 草稿目录" autocomplete="off" spellcheck="false" placeholder="本机 Q4_0 草稿目录，留空关闭">
                ${caps.pick_weights ? html`<button type="button" class="b sm" id="op-rt-pick">${ic('folder')} 选择目录</button>` : ''}
                <button type="button" class="b sm ghost" id="op-rt-clear">清空</button></div>` : ''}
            <p class="note" id="op-rt-hint"></p>
            ${canChain || active.rt_chain ? html`<label class="f"><span>RT 预测深度</span><select id="op-chain">
                    <option value="1">单步</option>${mixedPair ? '' : html`<option value="auto">自动 · 按可信度追加第二步</option>`}
                    <option value="2">双步 · 三行验证</option></select></label>
                <p class="note">${mixedPair ? '混合双卡支持单流固定双步。' : '自动适合单流长答。'}常规概率采样采用单步预测，开启提前验证后可用双步。所有候选都由主模型验证。</p>` :
                mixedPair ? html`<p class="note">固定双步需先切换到分阶段驻留。</p>` : ''}
            ${canChain && caps.flash_ahead_option ? html`<label class="check"><input type="checkbox" id="op-ahead"> 提前验证 · 实验</label>
                <p class="note">首卡利用等待时间提前计算下一批，可能增加功耗。适合单流长答，支持贪心和概率采样。需要至少两个 CPU 核心、双卡全驻留和 RT 自动或双步，勾选后采用分阶段驻留。</p>` : ''}
            ${paired && caps.flash_duet_option ? html`<label class="check"><input type="checkbox" id="op-duet"> 允许双流交错 · 实验</label>
                <p class="note">双卡 RT、FP32 历史预览通过后可选。流式回答时可接入第二笔文本请求，需额外主存，首路可能短暂停顿。</p>
                ${caps.api_key === 'temporary' ? html`<p class="note">可在「运行 → API 接入」创建本机密钥，供其他客户端使用。</p>` : ''}` : ''}
            <p class="note warn" id="op-flash-err" role="alert"></p></div>`,
            actions:[{label:'取消'}, {label:'重新核算', cls:'pri', run:() => quote(settings(c, read()))}]});
        const turn = $('op-turn'), duet = $('op-duet'), chain = $('op-chain'), ahead = $('op-ahead');
        const graph = $('op-graph'), checkpoint = $('op-ckpt'), dir = $('op-rt'), picker = $('op-rt-pick');
        graph.disabled = adaptive;
        let picking = false;
        const depth = () => chain?.value === 'auto' ? 'auto' : chain?.value === '2';
        function read() {
            const mib = checkpoint.valueAsNumber, path = dir?.value.trim().replace(/^"(.+)"$/, '$1') || '';
            return graph.checked || mib || path || turn?.checked ? {model_id:FLASH, graph:graph.checked, checkpoint_mib:mib, draft_dir:path,
                ...(turn?.checked ? {turn_cache:true} : {}), ...(depth() && path ? {rt_chain:depth()} : {}),
                ...(ahead?.checked && depth() && path ? {ahead:true} : {}), ...(duet?.checked && path ? {duet:true} : {})} : {};
        }
        function validate() {
            const next = read(), missing = [];
            if (c.gpus.length !== 2) missing.push('选择两张显卡');
            if (c.parallel !== 1) missing.push('使用单路');
            if (c.context > maximum) missing.push(`上下文调至 ${num(maximum)} 以内`);
            if (!graph.checked) missing.push('开启 CUDA Graph');
            if (!(checkpoint.valueAsNumber > 0)) missing.push('设置正数断点预算');
            const error = !checkpoint.validity.valid ? '断点预算须为非负整数。' :
                next.turn_cache && !(next.graph && next.checkpoint_mib) ? '加速追问需要开启 Graph 并设置正数断点预算。' :
                next.draft_dir && missing.length ? '请先满足 RT 条件，或清空目录。' : '';
            write('op-rt-hint', missing.length ? '启用 RT 还需' + missing.join('、') + '。' :
                `Q4_0 草稿额外占用显存。${caps.flash_rt_sampling ? '主模型按请求采样，草稿只做预测。' : '此版本需要贪心采样。'}本机 RT 最多 ${num(maximum)} token，${extended ? '预填窗口由引擎分配' : '窗口最多 1,024 行'}。`);
            write('op-flash-err', error);
            if (dir) {
                dir.disabled = picking || (missing.length > 0 && !dir.value);
                $('op-rt-clear').disabled = picking || !dir.value;
                if (picker) picker.disabled = picking || missing.length > 0;
            }
            const verified = s.plan?.flash_draft_bytes > 0 && next.draft_dir && next.draft_dir === active.draft_dir;
            for (const option of [duet, chain]) {
                if (!option) continue;
                option.disabled = picking || !verified || !!error;
                if (!verified && option === chain) chain.value = '1';
                else if (!verified) option.checked = false;
            }
            if (duet) duet.disabled ||= adaptive || (mixedPair && !!depth());
            if (mixedPair && chain && duet?.checked) chain.disabled = true;
            if (ahead) {
                if (!verified || !depth() || duet?.checked) ahead.checked = false;
                ahead.disabled = chain.disabled || !depth() || !!duet?.checked || c.cores < 2;
                if (duet && ahead.checked) duet.disabled = true;
            }
            const equal = next.graph === active.graph && next.checkpoint_mib === active.checkpoint_mib && !!next.turn_cache === !!active.turn_cache &&
                !!duet?.checked === !!active.duet && !!ahead?.checked === !!active.ahead && depth() === (active.rt_chain || false) &&
                (next.draft_dir || '') === (active.draft_dir || '');
            accept().disabled = picking || equal || !!error;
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
        $('op-flash').oninput = $('op-flash').onchange = validate;
        $('op-flash').onclick = event => {
            const x = event.target.closest('[data-budget]')?.dataset.budget;
            if (x) { checkpoint.value = x; validate(); }
        };
        $('op-flash-reset').onclick = () => set({graph:adaptive});
        if (dir) $('op-rt-clear').onclick = () => { dir.value = ''; validate(); };
        if (picker) picker.onclick = () => {
            picking = true;
            validate();
            write('op-rt-hint', '请在本机选择匹配的草稿目录。');
            nx.act('pick_weights', {kind:'directory'}, task => {
                if (!$('nx-modal').open || $('op-rt-pick') !== picker) return;
                picking = false;
                if (task?.result?.weights) dir.value = task.result.weights;
                validate();
                if (task?.status === 'error') write('op-flash-err', task.message);
            });
        };
        set(active);
    }

    function policyDialog(s, quote) {
        const current = s.config.codec_policy || 'baseline', id = modelOf(s), helper = s.plan?.prefill_helper;
        const iq3 = isIQ3XXS(s);
        const cpu = s.config.inference?.cpu_experts || 0, cores = s.config.cores, single = s.config.parallel === 1;
        const pair = s.config.parallel === 2 && available(s).includes('elastic');
        const assistKey = pair ? 'elastic' : 'mapped';
        const canAuto = single && id === QWEN && s.capabilities.qwen_stream_boost;
        const stored = s.config.inference?.mtp;
        const supported = canAuto ? ['auto','1','2'] : cpu && single ? ['1','2'] : [];
        const currentDepth = supported.includes(stored) ? stored : '0';
        const assist = s.capabilities.cpu_gate_option ? html`<div id="op-assist" class="opt-assist" hidden>
            <div class="fields">
                <label class="f"><span id="op-cpu-label">CPU 协助预算</span><select id="op-cpu" ${attr('disabled', cores < 4)}>
                    <option value="0">关闭</option>${[1,2,3,4].map(x => html`<option value="${x}">${x}</option>`)}</select></label>
                ${single ? html`<label class="f"><span>MTP 深度 · 单路可选</span><select id="op-cpu-mtp">
                    <option value="0">关闭</option>${canAuto ? html`<option value="auto">自动 · 最多 2 步</option>` : ''}
                    <option value="1">固定 1 步</option><option value="2">固定 2 步</option></select></label>` : ''}
            </div><p class="note" id="op-cpu-info" aria-live="polite"></p></div>` : '';
        let choice = current;
        nx.modal({title:'选择压缩与驻留策略', sec:'POLICY', wide:true, body:html`
            <p class="note" style="margin-top:0">${name(id)} · 原权重文件不变。预览时可核对显存用量和实际计算档位。</p>
            <div class="opt-policies" id="op-policies" role="group" aria-label="可用策略">
                ${available(s).map(key => html`<button type="button" data-policy="${key}" aria-pressed="${key === current}">
                    <b>${helper && key === 'phase' ? '按长度分段' : title(key)}${key === current ? ' · 当前' : ''}</b>
                    <small>${iq3 ? (key === 'mapped' ? 'GPU 直读主存中的 IQ3 专家。保留锁页上限，MTP 超过 2 步改为自动，原文查找超过 2 步则关闭。' :
                        '由引擎分配单卡专家缓存，按需上传未驻留的专家。') : helper ? key === 'phase' ? '8,192 词元起可借卡。首轮按长度选择 1,024、2,048 或 4,096 行分段，跨卡交接自动比较原码与无损压缩。' :
                        '使用固定窗口的长文分段，按原始布局交接。' : pair && key === 'elastic' ?
                        '单卡双路共享冷专家，CPU 协助预填和合批解码。关闭 MTP、原文查找和前缀缓存。' : explanation(key, id)}${key === 'mapped' && assist ? ' 可选 CPU 协助。' : ''}</small></button>
                    ${key === assistKey ? assist : ''}`)}
            </div>
            ${s.config.inference?.ahead ? html`<p class="note">切换到其他策略会关闭提前验证。</p>` : ''}
            ${s.config.inference?.rt_chain && volta(s.config, s.devices) ? html`<p class="note">这组混合双卡离开分阶段驻留时，RT 将恢复单步。</p>` : ''}
            ${flashBoost(s.config) ? html`<p class="note">更换驻留策略后会回到日用档，预览通过后可重新选择 Flash Boost。</p>` : ''}
            <p class="note">以当前预算重新核算。预览通过后用于下一次启动，不影响运行中的服务。</p>`,
            actions:[{label:'取消'}, {label:'重新核算', cls:'pri', run:() => {
                const next = policySettings(s.config, s.devices, choice, count(), depthSelect?.value);
                if (iq3 && choice === 'mapped') {
                    const v = get(s.config);
                    next.inference = {...v, model_id:QWEN, mtp:['0','1','2'].includes(v.mtp) ? v.mtp : 'auto',
                        lookup:v.lookup === 1 || v.lookup === 2 ? v.lookup : 0};
                }
                quote(next);
            }}]});
        const group = $('op-policies'), select = $('op-cpu'), depthSelect = $('op-cpu-mtp');
        const count = () => choice === assistKey && select ? Number(select.value) : 0;
        function hint() {
            if (cores < 4) return '需要至少 4 个物理核，请调整核数后重新预览。';
            if (pair) return '按 512 行预填，使用独立 KV。实际线程分工以预览为准。关闭 CPU 协助会恢复默认分配。';
            if (!count() && cpu) return `关闭 CPU 协助，MTP 保持${depthNames[currentDepth] || '固定 ' + currentDepth + ' 步'}，原文查找保持关闭。`;
            if (depthSelect && depthSelect.value !== '0') return (depthSelect.value === 'auto' ? '根据草稿接受情况自动调整深度。' : '') +
                `CPU 仅协助预填，使用 ${cores - 1} 个工作线程。GPU 负责解码和验证，原文查找关闭。`;
            return `MTP 和原文查找关闭，使用 ${cores - 2} 个工作线程协助解码的门控与上投影。` +
                (single ? '开启 MTP 后，CPU 只协助预填。' : '');
        }
        function update() {
            for (const b of group.querySelectorAll('[data-policy]')) b.setAttribute('aria-pressed', b.dataset.policy === choice);
            if (depthSelect) {
                depthSelect.disabled = !count();
                if (depthSelect.disabled) depthSelect.value = currentDepth;
            }
            if (select) {
                $('op-assist').hidden = choice !== assistKey;
                write('op-cpu-label', depthSelect && depthSelect.value !== '0' ? 'CPU 协助 · 预填分流预算' : 'CPU 协助 · 解码每层专家上限');
                write('op-cpu-info', hint());
            }
            accept().disabled = (pair && choice === assistKey && (!count() || cores < 4)) ||
                (choice === current && count() === cpu && (!depthSelect || depthSelect.value === currentDepth));
        }
        if (depthSelect) { depthSelect.value = currentDepth; depthSelect.onchange = update; }
        if (select) {
            select.value = String(cpu);
            select.onchange = () => { if (pair && select.value === '0') choice = 'baseline'; update(); };
        }
        update();
        group.onclick = event => {
            const b = event.target.closest('[data-policy]');
            if (!b) return;
            choice = b.dataset.policy;
            if (pair && choice === assistKey && select && select.value === '0') select.value = '4';
            update();
        };
    }

    const duration = ms => !fmt.finite(ms) ? '—' : ms >= 1000 ? fmt.sec(ms) + ' s' : num(ms) + ' ms';
    function cutRoute(gpus, cuts) {
        if (!cutsValid(cuts) || cuts.length + 1 !== gpus.length) return '';
        const ends = [...cuts, 40], parts = gpus.map((gpu, i) => ({gpu, begin:ends[i - 1] || 0, end:ends[i]}));
        return html`<div class="layers">${parts.map((p, i) => html`<div class="gc${i % 4}" style="width:${(p.end - p.begin) / 40 * 100}%">GPU ${p.gpu} · L${p.begin}–${p.end - 1}</div>`)}</div>`;
    }
    function cutEvidence(advice, gpus, estimate) {
        const actual = [...advice.helper_stages_ms, advice.suffix_stage_ms];
        const rows = gpus.map((gpu, i) => ['GPU ' + gpu, actual[i], estimate?.stage_ms?.[i]]);
        rows.push(['跨卡交接', advice.handoff_ms, estimate?.handoff_ms], ['整段预填', advice.prompt_ms, estimate?.estimated_prompt_ms]);
        return html`<table class="tbl"><thead><tr><th>执行顺序</th><th class="r">实测 · ${cutLabel(advice.original)}</th>
            ${estimate ? html`<th class="r">预计 · ${cutLabel(estimate.cuts)}</th>` : ''}</tr></thead>
            <tbody>${rows.map(([n, t, p]) => html`<tr><td class="t">${n}</td><td class="r">${duration(t)}</td>${estimate ? html`<td class="r">${duration(p)}</td>` : ''}</tr>`)}</tbody></table>
            <p class="note">各段用时有重叠。回算原分配的误差为 ${duration(advice.model_error_ms)}。${estimate ? '预计预填少用 ' + duration(estimate.estimated_saving_ms) + '，含跨卡交接。' : '仅显示这次长文的实测。'}</p>`;
    }
    function cutDialog(s, c, advice, canPlan, commit) {
        const gpus = cutOrder(c), current = c.inference.cuts, automatic = plannedCuts(s.plan);
        const compare = advice?.candidates || [];
        const window = advice?.window || s.plan?.prefill_window || c.inference.window;
        const staging = bridge(gpus.length, window);
        const active = !['stopped','unloaded'].includes(s.service.status);
        let choice;
        nx.modal({title:'长文分段 · 调整切点', sec:'CUTS', wide:true, body:html`
            <p class="note" style="margin-top:0">${advice ? '最近一次跨卡预填 ' + num(advice.input_tokens) + ' token · ' : ''}${window ? num(window) + ' 行窗口' : '自动窗口'} · 锁页上限 ${num(c.pinned_mib)} MiB</p>
            <div class="chips" id="op-cut-options"><button type="button" data-option="-1">自动分段</button>
                ${compare.map((o, i) => html`<button type="button" data-option="${i}">建议 ${i + 1} · ${cutLabel(o.cuts)}</button>`)}</div>
            <p class="note">切点是下一张卡接手的起始层。按顺序填写 2–39 的递增整数。</p>
            <div class="fields">${gpus.slice(1).map((gpu, i) => html`<label class="f"><span>GPU ${gpus[i]} → GPU ${gpu}</span>
                <input type="number" min="2" max="39" inputmode="numeric" id="op-cut-${i}" placeholder="自动" aria-label="GPU ${gpu} 接手的起始层"></label>`)}</div>
            <div id="op-cut-map"></div><p class="note warn" id="op-cut-warn" role="alert"></p><div id="op-cut-evidence"></div>
            <p class="note">每次交接用两块锁页中转区${staging ? '，共 ' + mem(staging) : '，窗口越大占用越多'}。${s.plan?.peak_pinned_bytes ? '含装载的计划峰值 ' + mem(s.plan.peak_pinned_bytes) + '。' : ''}</p>
            ${active ? html`<p class="note">只填写部署草稿，正在运行的服务继续使用原分配。</p>` : ''}`,
            actions:[{label:'取消'}, {label:canPlan ? '预览所选分段' : '填入部署草稿', cls:'pri', run:() => commit(choice)}]});
        const fields = gpus.slice(1).map((_, i) => $('op-cut-' + i)), group = $('op-cut-options');
        const candidate = cuts => compare.find(o => sameCuts(o.cuts, cuts));
        function update(cuts) {
            choice = cuts;
            const invalid = cuts && !cutsValid(cuts) ? '每个切点都要填写，后一个切点须更大。' : mixed(c) ? cutIssue(c, s.devices, cuts || []) : '';
            const estimate = candidate(cuts);
            accept().disabled = !!invalid || sameCuts(cuts, current);
            write('op-cut-warn', invalid);
            for (const b of group.children) {
                const i = Number(b.dataset.option);
                b.setAttribute('aria-pressed', i === -1 ? !cuts : compare[i] === estimate);
            }
            write('op-cut-map', invalid ? '' : cutRoute(gpus, cuts || (!current && automatic)));
            write('op-cut-evidence', advice ? cutEvidence(advice, gpus, estimate) : '');
        }
        function select(cuts) {
            fields.forEach((f, i) => { f.value = cuts?.[i] ?? (!current && automatic ? automatic[i] : ''); });
            update(cuts);
        }
        group.onclick = event => {
            const o = event.target.closest('[data-option]');
            if (o) select(compare[Number(o.dataset.option)]?.cuts);
        };
        for (const input of fields) input.oninput = () => update(fields.map(f => f.valueAsNumber));
        select(current || compare[0]?.cuts);
    }

    // Disk sizes refer to these specific GGUF releases. Reference budgets describe individual runs.
    const CATALOG = {
        [QWEN]:{disk:'两片 · 48.63 GiB', format:'UD-Q6_K_XL · 选择包含两片 GGUF 的目录。支持多卡与共享 KV 池。单卡单路、独立历史且上下文大于 2,048 时可试自适应 KV。',
            examples:[[8192, 32768, '4070 SUPER · 实测', '4 路 × 4,096，预填 1,024 行，关前缀缓存。按需调入专家，解码约 18–19 tok/s。'],
                [45056, 24576, '4090 48 GiB · 实测', '单路 32,768，预填 1,024 行，计划显存 30.27 GiB。']],
            note:'4090 48 GiB 的长文并发示例，内存限额 24 GiB。单路上限 256K，四路共用 256K 池，计划显存 41.81 GiB。'},
        [BONSAI]:{disk:'单文件 · 5.80 GiB', format:'Ternary Bonsai 2.5 · PTQ1_0-mtp。内置草稿头。单卡文本模型，代码修订可试自动草稿与原文查找。',
            examples:[[8192, null, '4070 SUPER 12 GiB · 实测', '单路 4,096，预填 128 行，开前缀缓存。自动草稿与原文查找计划占 6.70 GiB，关闭两者约 6.42 GiB。']],
            note:'容量模拟 · 同窗口与前缀，自动草稿与原文查找 7。空闲 12 GiB、限 8 GiB 时，最多 14,084 token。若只空闲 8 GiB，预留 1.5 GiB 后剩 6.5 GiB，最多 2,519 token。'},
        'ternary-bonsai-2-2b':{disk:'二选一 · 409 或 521 MiB', format:'Ternary Bonsai 2 · PTQ1_0 约 409 MiB，Q2_0 约 521 MiB。每次只选一个文件。单卡纯文本，无草稿。',
            examples:[[1024, null, '单卡 CUDA · 命令示例', 'PTQ1_0 单路 4,096，预填 128 行。仅 FP32 KV 缓存就需 96 MiB，另计权重、状态和工作区。']],
            note:'每路每 token 需要 24 KiB KV 缓存。上下文扩大到 256K 时，每一路仅缓存就要 6 GiB。'},
        [FLASH]:{disk:'主权重与 PLE · 78.09 GiB', format:'Qwen3.8 · rSalone GSQ-RCO Q8G IQ3_S。请将同一发布的主权重和匹配 PLE 放在独立目录。建议先以严格单路、FP32 历史预览部署。RT Q4_0 草稿是可选独立权重，首次部署不必准备。',
            examples:[[16384, 3072, 'V100 32 GiB · 实测', '单路 16,384，预填 2,048 行。计划显存 15.95 GiB，锁页 64 MiB，主机断点限额 640 MiB。']],
            note:'主机断点可让请求交错生成。两份历史共用断点额度，单份可暂存的长度见本机预览。工具调用由外部客户端处理。'},
    };
    function modelsDialog(s, c) {
        const grant = c.gpus[0], device = grant && s.devices.find(d => d.gpu === grant.gpu);
        const free = device?.free_bytes;
        const room = fmt.finite(free) ? Math.max(0, Math.floor(free / 2**20) - c.reserve_mib) : Infinity;
        const cap = device && Math.min(grant.vram_mib, room), ram = c.ram_mib;
        const bytes = x => mem(x * 2**20);
        const selected = selectedModel(s,c);
        nx.modal({title:'模型与实验性功能', sec:'MODELS', wide:true, body:html`
            <p class="note" style="margin-top:0">卡片标注 GGUF 磁盘大小。下方按单卡样例的限额对比，实际需求请用本机权重预览预算。</p>
            <div class="seg" id="op-models">${Object.keys(CATALOG).map(id => html`<button type="button" data-model="${id}">${modelName(id)}${experimental(id) ? html` <small class="faint">实验</small>` : ''}</button>`)}</div>
            <div id="op-model-detail" aria-live="polite" style="margin-top:14px"></div>
            <p class="note">DeepSeek V4.1 Flash 1214 需使用单独的实验程序，目前不接入 Studio。</p>`});
        function show(id) {
            const m = CATALOG[id];
            for (const b of $('op-models').children) b.setAttribute('aria-pressed', b.dataset.model === id);
            const iq3 = id === QWEN && s.download?.variants?.some(v => v.variant === 'iq3_xxs');
            write('op-model-detail', html`<div class="row between"><b>${name(id)}</b><span class="tag">${id === FLASH && nxDownload.supports(s.download, FLASH) ? nxDownload.sizes(s.download, FLASH) : iq3 ? nxDownload.sizes(s.download) : m.disk}</span></div>
                <p class="note">${m.format}</p>
                ${iq3 ? html`<p class="note">UD-IQ3_XXS · 实验性单卡方案。适合显存有限的设备，支持 Boost 和 MTP。下方实测使用 Q6。</p>` : ''}
                ${fmt.finite(cap) ? html`<p class="small">主卡 ${fmt.gpu(device)} · ${fmt.finite(free) ? '扣除预留后最多' : '限额'} ${bytes(cap)}${fmt.finite(ram) ? ' · 内存限额 ' + bytes(ram) : ''}</p>` : ''}
                ${m.examples.map(([vram, host, hw, text]) => {
                    const gaps = [];
                    if (cap < vram) gaps.push('主卡少 ' + bytes(vram - cap));
                    if (host && ram < host) gaps.push('内存少 ' + bytes(host - ram));
                    return html`<div class="opt-example"><div class="row between"><b>${hw}</b><span class="small muted">显存限 ${bytes(vram)}${host ? ' · 内存限 ' + bytes(host) : ''}</span></div>
                        <p class="note">${text}</p>${gaps.length ? html`<p class="note warn">相比样例限额，${gaps.join('，')}。</p>` : ''}</div>`;
                })}
                <p class="note">${m.note}</p>
                ${id === FLASH ? html`<p class="note">不启用自动 RT 下载。没有可用 NVIDIA 显卡时，可在命令行使用 <code>ae run &lt;权重目录&gt; --cpu</code>，先用 <code>--plan</code> 检查主存上限；不代表 Studio 已支持 CPU 部署。</p>` : ''}
                ${nxDownload.supports(s.download, id) ? html`<button type="button" class="b sm pri" id="op-model-download">${ic('down')} ${id === FLASH ? '准备 Flash Next 权重' : '准备 Qwen4 权重'}</button>` : ''}`);
            const dl = $('op-model-download');
            if (dl) dl.onclick = () => nxDownload.open(id);
        }
        $('op-models').onclick = event => {
            const b = event.target.closest('[data-model]');
            if (b) show(b.dataset.model);
        };
        show(Object.hasOwn(CATALOG, selected) ? selected : QWEN);
    }

    // ---------- plan details ----------
    function status(s) {
        const plan = s.plan, id = modelOf(s);
        if (id === FLASH) return {label:'图与断点', action:s.capabilities.flash_options && 'flash',
            text:[`Graph ${plan.graph ? '开启' : '关闭'}`, '断点 ' + mem(plan.flash_checkpoint_bytes), plan.flash_turn_cache && '加速追问',
                plan.flash_draft_bytes > 0 && (plan.adaptive_mtp ? 'RT 自动（最多双步）' : plan.mtp_max === 2 ? (plan.flash_ahead ? 'RT 三行验证' : 'RT 三行验证（采样时单步）') : 'RT 单步'),
                plan.flash_ahead && '单流提前验证（实验）'].filter(Boolean).join(' · ')};
        if (plan.cpu_gate_slots) return null;
        const allow = limit(s) && [QWEN, BONSAI].includes(id);
        if (!allow && !plan.mtp_max && !plan.lookup_max)
            return id === BONSAI && (plan.parallel > 1 || plan.batch_decode) ? {label:'草稿与查找', text:'使用单路且关闭合批后可配置草稿与查找。'} : null;
        const label = id === QWEN && s.config.gpus.length === 1 && !isIQ3XXS(s) ?
            (s.capabilities.batch_verify_option ? '草稿、窗口与验证' : '草稿与窗口') : '草稿与查找';
        return {label, action:allow && 'draft', text:`MTP ${mtpLabel(plan)} · 原文查找 ${plan.lookup_max || '关闭'}` +
            (plan.batch_verify ? ' · 联合验证' : '') + (s.config.inference?.wide_cache ? ` · 大窗口${plan.projection_cache_bytes > 0 ? '，投影缓存 ' + mem(plan.projection_cache_bytes) : ''}` : '')};
    }
    function duetStatus(plan) {
        if (plan.flash_duet === false) {
            const reasons = {'requires two GPU stages':'需要两张显卡分段执行，首段至少有两层。', 'requires all experts resident':'显存不足以常驻所有专家。',
                'requires the RT graph with MTP 1':'需要 RT 单步草稿和 CUDA Graph。', 'requires the RT graph with MTP':'需要 RT 草稿和 CUDA Graph。',
                'requires two CPU cores':'请分配至少两个 CPU 核心。', 'requires the turn cache':'请增加断点额度，为切换请求保留空间。',
                'insufficient host RAM for the second request':'主存预算不足以接入第二路。', 'insufficient checkpoint or GPU scratch space':'断点额度或显卡临时空间不足。',
                'insufficient scratch space for the second prompt':'第二路输入的显卡临时空间不足。'};
            return html`<p class="note warn">双流交错已退回单路。${reasons[plan.flash_duet_reason] || plan.flash_duet_reason || '引擎未报告原因。'}</p>`;
        }
        if (!plan.flash_duet) return '';
        return html`<p class="note">双流交错共用 ${num(plan.runtime_submitters)} 个提交线程，额外主存 ${mem(plan.flash_duet_extra_bytes)} 已计入总量。第二路上限分别核算，实际取决于剩余空间。接入时主路可能暂停。</p>`;
    }
    const measuredRoom = p => p.flash_checkpoint_bytes > 0 && p.flash_checkpoint_full_bytes > 0 && fmt.finite(p.flash_checkpoint_tokens);
    function checkpointCapacity(plan) {
        const {flash_checkpoint_bytes:room, flash_checkpoint_full_bytes:full, flash_checkpoint_tokens:tokens, context_per_lane:context} = plan;
        if (!measuredRoom(plan) || !context) return '';
        const share = room >= 2 * full ? '两份历史可以同时存满。' : room >= full ? '两份共享额度，第一份存满后还剩 ' + mem(room - full) + '。' : '两份历史共享额度，空间不足时会跳过让位或重算。';
        return html`<div class="opt-meter"><div class="row between"><span class="small">单份可暂存</span><span class="mono small">${num(tokens)} / ${num(context)} token</span></div>
            <div class="bar"><i style="width:${fmt.pct(tokens, context)}%"></i></div>
            <p class="note">一份完整历史需 ${num(toMiB(full))} MiB 断点额度。${share}</p></div>`;
    }
    // Shown instead of the plain context row when two streams share a Flash plan.
    function duetFacts(plan) {
        if (!plan.flash_duet) return null;
        const input = plan.flash_duet_peer_prompt, peak = plan.flash_duet_peer_tokens, joint = Math.min(input + 2, peak);
        return [['主路上下文', num(plan.context_per_lane) + ' token'], ['第二路输入', '最多 ' + num(input) + ' token'], ['输入＋预留输出', '建议不超过 ' + num(joint) + ' token'],
            joint < peak && ['极短输入时', '合计上限 ' + num(peak) + ' token'], ['空间不足时', '两路共用断点空间，后到请求排队'],
            plan.flash_duet_splits && ['双流交接', `主路 ${plan.flash_duet_splits[0]} 层 · 第二路 ${plan.flash_duet_splits[1]} 层`]].filter(Boolean);
    }
    function cpuDetails(plan) {
        const {cpu_gate_slots:budget, cpu_gate_workers:workers} = plan;
        if (!budget) return '';
        if (plan.codec_policy === 'elastic' && plan.batch_decode)
            return `双路合批解码 · CPU 计算 ${workers} 线程，搬运 ${plan.cpu_upload_workers || 0} 线程。解码每层最多协助 ${budget} 个专家。预填窗口 ${plan.prefill_window} 行，独立 KV。MTP、原文查找和前缀缓存已关闭。`;
        if (plan.model_id === FLASH) return `CPU 协助 · 基础工作线程 ${workers} 个。预填按读取负载借用读线程，动态分配冷专家。解码每层每步最多协助 ${budget} 个专家。`;
        if (plan.mtp_max) return `CPU 仅协助预填 · ${workers} 个工作线程，分流预算 ${budget}，不占动态专家槽。MTP ${plan.adaptive_mtp ? '自动，最多' : '固定'} ${plan.mtp_max} 步，原文查找关闭。GPU 负责解码和验证。`;
        return `CPU 协助 · ${workers} 核计算，2 核协调和提交。MTP 和原文查找关闭。动态槽含 ${budget} 个临时槽，余下 ${num(plan.expert_cache_slots - budget)} 个可复用。实际采用量见请求详情。`;
    }
    function kvLayout(plan, c) {
        const labels = {f32:'FP32', f16:'FP16', i8:'INT8', prefix8:'INT8 · 首窗 FP32', mixed:'混合精度'};
        const {kv_layers:layers, kv_fp16_layers:half, kv_i8_layers:i8, kv_bytes:used, kv_f32_bytes:full} = plan;
        const format = labels[plan.kv_format] || '布局未知';
        const grant = c?.kv_format || plan.bunny?.requested_kv_format;
        const compact = plan.kv_format && plan.kv_format !== 'f32';
        const saved = full > used && used > 0 ? full - used : 0;
        const known = layers > 0 && [layers, half, i8].every(fmt.finite);
        if (isBonsai(plan.model_id)) return html`<p class="note">历史 KV · ${format}</p>`;
        return html`<details class="fold"><summary>历史 KV · ${grant === 'adaptive' ? '允许自适应 · ' : ''}${format} · ${used > 0 ? mem(used) : '占用未知'}</summary>
            <dl class="kv">
                <dt>主干 KV 层</dt><dd>${known ? `FP32 × ${layers - half - i8} · FP16 × ${half} · INT8 × ${i8}` : '未知'}</dd>
                ${[['FP16', plan.kv_fp16_prefix_tokens], ['INT8', plan.kv_prefix_tokens]].filter(([, x]) => x > 0).map(([type, x]) => html`<dt>${type} 层</dt><dd>前 ${num(x)} token 保留 FP32</dd>`)}
                ${plan.kv_pool_bytes > 0 ? html`<dt>共享 KV 池</dt><dd>${mem(plan.kv_pool_bytes)}</dd>` : ''}
                ${saved ? html`<dt>同容量 FP32</dt><dd>${mem(full)} · 节省 ${mem(saved)}</dd>` : ''}
                <dt>专家显存 / 全驻留</dt><dd>${plan.expert_full_bytes > 0 ? usedOf(plan.expert_cache_bytes, plan.expert_full_bytes) : '未知'}</dd>
                ${(plan.stages || []).filter(x => fmt.finite(x.slots)).map(x => html`<dt>GPU ${x.gpu}</dt><dd>${plan.model_id === FLASH ? '每层专家槽' : '动态槽'} ${num(x.slots)}</dd>`)}
            </dl>
            ${compact ? html`<p class="note">历史精度降低可能改变回答。KV 节省的空间可供专家和工作区使用，实际耗时见运行页。</p>` :
                grant === 'adaptive' && plan.kv_format === 'f32' ? html`<p class="note">${plan.bunny?.format === 'bunny-service-v2' && !plan.bunny_recipe?.kv ?
                    '已应用的自动调优方案保留 FP32。' : '本次布局保留 FP32，未压缩历史。'}</p>` : ''}</details>`;
    }
    function helperFlow(plan, c) {
        const h = plan.prefill_helper, aux = helpers(h), primary = plan.stages[0];
        const head = aux.at(-1).end, full = primary.end;
        const bytes = aux.reduce((n, x) => n + x.bytes, 0);
        const busy = h.while_decoding_minimum ?? h.minimum_tokens;
        const count = h.following?.length;
        return html`<div class="opt-block"><div class="row between"><span class="lab">长文分段预填${count ? ' · ' + pilot(2 + count) : ''}</span><span class="small muted">辅助卡合计 ${mem(bytes)}</span></div>
            <p class="note">全新纯文本达到 <b>${num(h.minimum_tokens)} token</b> 可借卡。${busy < h.minimum_tokens ? html`已有请求生成时降至 <b>${num(busy)} token</b>。` : ''}</p>
            ${(plan.context_per_lane ?? c.context) <= busy ? html`<p class="note warn">上下文无法容纳门槛输入和输出。请缩小预填窗口或增加上下文。</p>` : ''}
            <dl class="kv">${aux.map((x, i) => html`<dt>副卡 ${i + 1} · GPU ${x.gpu}</dt><dd>${layerRange(x.begin, x.end)} · ${mem(x.bytes)}</dd>`)}
                <dt>主卡收尾 · GPU ${primary.gpu}</dt><dd>${full ? layerRange(head, full) : '从第 ' + head + ' 层起'}</dd></dl>
            <p class="note">GPU ${primary.gpu} 保留${full ? ' 0–' + (full - 1) + ' 层' : '全层'}，独立生成。短问、命中历史或辅助卡忙时只用主卡。</p>
            ${reserves(plan)}</div>`;
    }
    function reserves(plan) {
        const h = plan.prefill_helper;
        const items = [['每路状态', plan.per_lane_bytes], ['共享 KV 池', plan.kv_pool_bytes], ['投影缓存', plan.projection_cache_bytes]].filter(([, b]) => b > 0);
        const load = typeof h.parallel_load === 'boolean' ? '主卡与副本' + (h.parallel_load ? '并行' : '依次') + '装载' : '';
        return html`${items.length ? html`<div class="metrics opt-metrics">${items.map(([n, b]) => html`<div><span class="lab">${n}</span><b class="num sm">${mem(b)}</b></div>`)}</div>` : ''}
            <p class="note">各路共用一组预填副本，一次只供一条请求使用。以上用量已计入计划显存。${load ? load + '。' : ''}</p>`;
    }
    function storage(s, c) {
        const plan = s.plan;
        if (plan.replicas) return html`<div class="opt-block"><div class="lab">副本分配 · 每路独立 KV</div>
            ${plan.replicas.map(p => html`<dl class="kv"><dt>${'ABC'[p.replica]} 组 · ${p.parallel} 路</dt><dd>GPU ${p.stages.map(x => x.gpu).join(' + ')} · ${p.cores} 核</dd>
                <dt>每路上下文</dt><dd>${num(p.context_per_lane)} token · 预填 ${num(p.prefill_window)} 行</dd>
                <dt>历史 KV</dt><dd>${p.kv_format === 'f32' ? 'FP32' : '布局未知'} · ${p.kv_bytes > 0 ? mem(p.kv_bytes) : '占用未知'}</dd>
                <dt>内存 / 锁页上限</dt><dd>${mem(p.ram_limit_bytes)} / ${mem(p.pinned_limit_bytes)}</dd></dl>`)}
            <p class="note">每组常驻 40 层，仅多路组联合验证。MTP 自动调节，原文查找上限 ${plan.lookup_max}。</p></div>`;
        const kv = kvLayout(plan, c);
        if (plan.prefill_helper) return html`${helperFlow(plan, c)}${kv}`;
        const id = modelOf(s), key = plan.codec_policy || 'baseline', bonsai = isBonsai(id);
        const total = plan.stages?.at(-1)?.end, resident = plan.resident_expert_layers;
        const host = id === FLASH && plan.stages?.find(x => x.host_slots);
        const layers = fmt.finite(resident) && total ? `${resident} / ${total} 层专家常驻` : '';
        const slots = plan.expert_cache_slots > 0 ? (id === FLASH ? '每层至少 ' + num(plan.expert_cache_slots) + ' 个专家槽' : num(plan.expert_cache_slots) + ' 个动态槽') : '';
        const label = bonsai ? '三值权重常驻显存' : [layers, slots].filter(Boolean).join(' · ');
        const metrics = bonsai ? [['各路状态和工作区', plan.state_and_work_bytes], ['每路状态', plan.per_lane_bytes]] :
            [['主存权重', hostWeights(plan)], ['文件后备', plan.ssd_backing_bytes], ['每步专家上传上限', plan.max_expert_h2d_per_step]];
        if (id === FLASH && plan.ple_cache_bytes > 0) metrics.push(['压缩行缓存', plan.ple_cache_bytes]);
        if (id === FLASH && plan.mapped_expert_bytes > 0) metrics.push(['其中锁页专家', plan.mapped_expert_bytes]);
        const loans = id === QWEN ? (plan.stages || []).reduce((x, st) => x + (st.kv_loan_slots || 0) + (st.decode_extra_slots || 0), 0) : 0;
        const backup = s.codec_baseline?.ssd_backing_bytes;
        const notes = [
            c.inference?.stage_cuts && '固定分层 · 预填和生成顺序相同。' +
                plan.stages.map(x => 'GPU ' + x.gpu + ' · ' + layerRange(x.begin, x.end)).join(' → '),
            plan.flash_fused_fp32 && '已启用实验计算，长文可能产生不同回答。选择分阶段驻留可恢复标准计算。',
            cpuDetails(plan),
            plan.mapped_expert_bytes && plan.kv_pool_tokens && plan.parallel === 2 && `双路共享 ${num(plan.kv_pool_tokens)} 个 KV 位置。空闲尾页最多再容纳 ${num(plan.stages[0].kv_loan_slots)} 个专家。两条长任务可同时出字，优先整组完成时间时建议选单路。`,
            plan.adaptive_layers > 0 && `全机共 ${num(plan.adaptive_layers)} 个轮换面板。当次分层预填达到 2,048 行且槽位足够时，每个流式阶段借用一至两个面板。单面板在注意力和路由计算时装入专家，双面板可提前准备下一层。`,
            host ? `每个流式层在主存保留 ${num(host.host_slots)} 个压缩专家槽，其中 ${num(host.pinned_slots)} 个可直接上传。首次访问时填充，锁页已计入 RAM。` :
                plan.mapped_expert_bytes > 0 && `GPU 直取 ${mem(plan.mapped_expert_bytes)} 专家权重，已计入锁页额度。`,
            plan.mapped_embedding_bytes > 0 && `输入词表借用 ${mem(plan.mapped_embedding_bytes)} 锁页内存，显存留给专家缓存。输出投影仍在显卡上。`,
            plan.file_embedding_bytes > 0 && `输入词表按行从文件读取，使用 ${mem(plan.embedding_staging_bytes)} 暂存区，已计入锁页峰值。首次访问会受磁盘速度影响。`,
            loans > 0 && `生成时最多临借 ${num(loans)} 个专家槽，其中预填工作区提供 ${num(plan.decode_extra_slots || 0)} 个。其余随上下文增长归还。`,
            (plan.ssd_backing_bytes > 0 || backup > 0) && '文件后备是依赖原文件的权重大小。实际读取量随请求和缓存变化。',
        ].filter(Boolean);
        const shown = metrics.filter(([, b]) => fmt.finite(b));
        return html`${kv}<div class="opt-block"><div class="row between"><span class="lab">压缩与驻留</span><span class="tag">${title(key)}</span></div>
            ${label ? html`<p class="small" style="margin:8px 0 0">${label}</p>` : ''}
            ${shown.length ? html`<div class="metrics opt-metrics">${shown.map(([n, b]) => html`<div><span class="lab">${n}</span><b class="num sm">${mem(b)}</b></div>`)}</div>` : ''}
            ${notes.map(t => html`<p class="note">${t}</p>`)}
            ${id === FLASH ? html`${duetStatus(plan)}${checkpointCapacity(plan)}` : ''}
            ${plan.codec_decision ? html`<details class="fold"><summary>引擎选择依据</summary><p class="mono small">${plan.codec_decision}</p></details>` : ''}</div>`;
    }
    // Same budget, default layout versus the chosen policy.
    function comparison(s) {
        const plan = {...s.plan, host_weights:hostWeights(s.plan)}, base = {...s.codec_baseline, host_weights:hostWeights(s.codec_baseline)};
        const bonsai = isBonsai(plan.model_id), flash = plan.model_id === FLASH;
        const rows = [['计划显存','vram_bytes'], ['主干 KV','kv_bytes'], ['FP16 历史层','kv_fp16_layers',num], ['INT8 历史层','kv_i8_layers',num], ['专家显存','expert_cache_bytes']];
        if (!bonsai) rows.push(['常驻专家层','resident_expert_layers',num], [flash ? '每层槽数下限' : '动态专家槽','expert_cache_slots',num],
            ['主存权重','host_weights'], ['文件后备','ssd_backing_bytes'], ['投影缓存','projection_cache_bytes'], ['每步上传上限','max_expert_h2d_per_step']);
        if (plan.model_id === QWEN) rows.push(['全机轮换面板数','adaptive_layers',num], ['锁页专家','mapped_expert_bytes'], ['锁页输入词表','mapped_embedding_bytes'],
            ['文件输入词表','file_embedding_bytes'], ['输入暂存区','embedding_staging_bytes'], ['锁页峰值','peak_pinned_bytes'], ['预填区借槽','decode_extra_slots',num]);
        if (flash) rows.push(['RT 最大深度','mtp_max',num], ['压缩行缓存','ple_cache_bytes'], ['锁页专家','mapped_expert_bytes']);
        if (plan.cpu_gate_slots && !flash) rows.push([plan.codec_policy === 'elastic' ? 'CPU 每层专家上限' : plan.mtp_max ? 'CPU 预填分流预算' : 'CPU 临时槽（已计入）','cpu_gate_slots',num]);
        if (plan.expert_down_slots) rows.push(['解码借用 · 下投影','expert_down_slots',num]);
        const changes = rows.filter(([, k]) => fmt.finite(base[k]) && fmt.finite(plan[k]) && base[k] !== plan[k]);
        const manual = s.config.codec_policy !== 'baseline';
        const moved = hostWeights(base) + base.ssd_backing_bytes - hostWeights(plan) - plan.ssd_backing_bytes;
        return html`<div class="opt-block"><div class="row between"><span class="lab">同预算对照 · ${title(plan.codec_policy)}</span>
                ${manual ? html`<button type="button" class="b sm ghost" data-opt="restore-policy" ${attr('disabled', nx.busy())}>切回默认并预览</button>` :
                    html`<a class="b sm ghost" href="#tuning">管理调优策略 ${ic('arrow')}</a>`}</div>
            ${changes.length ? html`<div class="scroll-x"><table class="tbl"><thead><tr><th>核算项目</th><th class="r">默认</th><th class="r">当前</th><th class="r">差额</th></tr></thead>
                <tbody>${changes.map(([label, k, f = mem]) => {
                    const delta = plan[k] - base[k];
                    return html`<tr><td class="t">${label}</td><td class="r">${f(base[k])}</td><td class="r">${f(plan[k])}</td><td class="r">${delta > 0 ? '+' : '−'}${f(Math.abs(delta))}</td></tr>`;
                })}</tbody></table></div>` : html`<p class="note">与默认分配相比，已报告的显存、权重和传输预算相同。实际速度请通过请求验证。</p>`}
            ${plan.model_id === QWEN && plan.ssd_backing_bytes > 0 && plan.expert_cache_slots < base.expert_cache_slots ?
                html`<p class="note warn">仍有专家依赖原文件。动态槽比默认少 ${num(base.expert_cache_slots - plan.expert_cache_slots)} 个，长回答可能反复搬运权重。偏重持续生成时建议保留默认分配。</p>` : ''}
            ${plan.flash_prefill_split ? html`<p class="note">长文预填从第 ${plan.flash_prefill_split} 层起交给后卡，单路生成从第 ${plan.stages[0].end} 层起交接。两卡各存一份第 ${layerRange(plan.flash_prefill_split, plan.stages[0].end)}的权重。</p>` : ''}
            ${plan.flash_duet_splits ? html`<p class="note">两路同时生成时，主路在第 ${plan.flash_duet_splits[0]} 层后交接，第二路在第 ${plan.flash_duet_splits[1]} 层后交接。任一路结束后，另一条回到单路分工。</p>` : ''}
            ${plan.model_id === QWEN && moved > 0 && plan.resident_expert_layers > base.resident_expert_layers ?
                html`<p class="note">有 ${mem(moved)} 专家权重改为在启动时预载。启动可能更慢，运行时对原文件的依赖减少。</p>` : ''}</div>`;
    }
    function cost(s, prior) {
        const plan = s.plan, value = get(s.config), rt = value.model_id === FLASH;
        const costs = rt ? [['启动预载','flash_preload_bytes'], ['RT 额外显存','flash_draft_bytes'], ['断点内存','flash_checkpoint_bytes'],
            ['双流额外主存','flash_duet_extra_bytes'], ['主机用量合计', p => p.host_weights + p.state_and_work_bytes]] :
            [['每路状态','per_lane_bytes'], ['状态和工作区','state_and_work_bytes'], ['计划显存','vram_bytes']];
        const previous = prior && prior.model_id === plan.model_id;
        const showWindow = rt ? flashBoost(s.config) : value.wide_cache || mixed(s.config);
        if (showWindow) costs.push(['预填窗口 · 行','prefill_window',num]);
        if ((!rt && showWindow) || plan.projection_cache_bytes || (previous && prior.projection_cache_bytes)) costs.push(['投影缓存','projection_cache_bytes']);
        if (plan.hc_verify_bytes || (previous && prior.hc_verify_bytes)) costs.push(['其中 · 验证面板','hc_verify_bytes']);
        if (plan.winner_bytes || (previous && prior.winner_bytes)) costs.push(['其中 · 词表筛选','winner_bytes']);
        if (rt && measuredRoom(plan)) costs.push(['单份可暂存 · token','flash_checkpoint_tokens',num]);
        if (plan.prefill_helper && plan.kv_pool_bytes) costs.push(['共享 KV 池','kv_pool_bytes']);
        if (plan.model_id === QWEN && (plan.expert_cache_slots || prior?.expert_cache_slots)) costs.push(['动态专家槽','expert_cache_slots',num]);
        const reserved = value.checkpoint_mib * 2**20;
        const minimum = rt && measuredRoom(plan) && plan.flash_checkpoint_full_bytes > plan.flash_checkpoint_bytes ?
            toMiB(plan.host_weights + plan.state_and_work_bytes - plan.flash_checkpoint_bytes + plan.flash_checkpoint_full_bytes) : 0;
        const item = (p, k) => typeof k === 'function' ? k(p) : p[k];
        return html`<div class="opt-block"><div class="row between"><span class="lab">${rt ? '图与断点' : mixed(s.config) ? '高性能预填' : value.wide_cache ? '大窗口' : value.stage_cuts ? '固定分层' : '草稿与查找'} · 用量</span>
                <button type="button" class="b sm ghost" data-opt="reset-inference" ${attr('disabled', nx.busy())}>${mixed(s.config) ? '返回日用并预览' : '跟随目标并预览'}</button></div>
            <table class="tbl"><thead><tr><th>核算项目</th>${previous ? html`<th class="r">上次预览</th>` : ''}<th class="r">当前</th></tr></thead>
                <tbody>${costs.filter(([, k]) => fmt.finite(item(plan, k))).map(([label, k, f = mem]) => html`<tr><td class="t">${label}</td>
                    ${previous ? html`<td class="r">${f(item(prior, k))}</td>` : ''}<td class="r">${f(item(plan, k))}</td></tr>`)}</tbody></table>
            <p class="note">${rt ? `主机用量含权重、工作区和断点。预载和 RT 已计入显存。${plan.flash_checkpoint_bytes < reserved ? '申请上限 ' + mem(reserved) + '，引擎已按状态大小和可用内存缩减。' : ''}` +
                (minimum > s.config.ram_mib ? `按本次分配，存满一份历史至少需 ${num(minimum)} MiB 主机内存。` : '') :
                mixed(s.config) ? '投影缓存已计入显存。运行后可在请求详情查看整数补偿和 FP16 投影的实际用量。' :
                value.wide_cache ? (plan.projection_cache_bytes > 0 ? '投影缓存已计入计划显存。' : '仅大窗口生效，未分配投影缓存。') + '实际耗时可在运行页对照。' :
                '每路状态已计入工作区。产生草稿后，可在请求详情查看采纳量。'}</p></div>`;
    }
    // Segmented prefill timing for one finished request (runtime page).
    function timing(record, plan) {
        const h = plan?.prefill_helper;
        if (!h || !fmt.finite(record.handoff_bytes)) return [];
        if (!record.handoff_bytes) return [['本次预填', '未记录跨卡交接']];
        const times = record.helper_stages_ms, stages = helpers(h);
        if (times?.length !== stages.length || !fmt.finite(record.suffix_stage_ms)) return [];
        const parts = stages.map((x, i) => 'GPU ' + x.gpu + ' · ' + fmt.dec(times[i], 1) + ' ms');
        parts.push('GPU ' + plan.stages[0].gpu + ' · ' + fmt.dec(record.suffix_stage_ms, 1) + ' ms');
        const wire = record.handoff_wire_bytes;
        return [['分段预填（有重叠）', parts.join(' → ')], record.prefill_step && ['流水分段', num(record.prefill_step) + ' 行 · 保留原尾段'],
            wire && ['状态交接', `${mem(record.handoff_bytes)} → ${mem(wire)} · ${fmt.dec(record.handoff_ms, 1)} ms`]].filter(Boolean);
    }

    return {QWEN, FLASH, BONSAI, WINDOWS, REPLICAS, deviceCaps, selectedModel, get, custom, priced, mixed, flashBoost, tier, summary, cpuSummary, settings, draftSettings, kvIssue,
        precision, performanceIssue, performanceHint, adapt, wideIssue, clearWide, clearStageCuts, gpuMax, contextMax, inventoryIssue, gpuIssue, problem, replicaParallel, replicaLabel, replicaIssue,
        helperOn, volta, needsPhase, constraint, cutIssue, pilot, bridge, helperOptions, cutLabel, cutsValid, sameCuts, cutDialog,
        title, available, policySettings, name, experimental, modelOf, weightLabel, mtpLabel, isIQ3XXS, pinIssue, hostWeights, status, storage, comparison, cost, duetFacts, timing,
        draftDialog, flashDialog, policyDialog, modelsDialog};
})();
