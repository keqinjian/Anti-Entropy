'use strict';

const nxTuning = (() => {
    const names = {auto:'自动选择', default:'默认分配', v2:'原生均衡', wide:'宽预填窗口', 'wide-cache':'宽窗与投影缓存',
        compact:'紧凑窗口', 'no-draft':'关闭草稿', primary:'仅用主卡', 'primary-cache':'主卡与投影缓存',
        'prefill-helper':'副卡辅助预填', 'prefill-aligned':'同窗口辅助预填',
        'codec-residency':'调整驻留', 'codec-representation':'调整布局', 'codec-joint':'联合分配'};
    const axes = {window:'窗口', cache:'面板', lookup:'查找', mtp:'MTP', sgemm:'SGEMM', batch:'合批', slice:'分片', codec:'专家驻留',
        kv:'历史精度', split:'分层', cpu_experts:'CPU 协助', stream_owner:'冷专家设备'};
    const values = {off:'关闭', on:'开启', auto:'自动', cost:'按实耗', adaptive:'自适应', f32:'FP32'};
    const reasons = {eligible:'两次留出全部达标，输出一致。', output_changed:'候选改变了回答，按数值契约予以否决。',
        regressed:'留出中有单项速度比跌破 0.95，予以否决。', incomplete:'部分任务未跑完，收益待确认。', invalid_runs:'试验记录不完整。',
        workflow_first_missed:'首字等待超出设定时限。'};
    const goalNames = {balanced:'综合表现', complete:'两轮总耗时', ttft:'首响应时间', prefill:'增量预填', decode:'解码速度'};
    const profile = n => n?.startsWith('v2:') ? n.slice(3).split(',').map(f => {
        const [k, v] = f.split('=');
        if (k === 'stream_owner') return `冷专家走第 ${v} 张卡`;
        return (axes[k] || k) + ' ' + (k === 'codec' ? nxOpt.title(v) : values[v] || v);
    }).join(' · ') : names[n] || n || '—';
    const qualified = t => t?.decision.status === 'eligible' && !!t.decision.challenger && !t.aborted && !t.economy?.deferred;
    const canApply = (t, p) => qualified(t) && t.baseline.revision === p.revision && p.trial !== t.trial;
    const sameGrant = (t, c) => (t.requested_kv_format || 'f32') === (c.kv_format || 'f32');
    function outcome(t, p) {
        if (p.trial === t.trial) return ['已应用', 'ok'];
        if (t.aborted) return [t.aborted === 'cancelled' ? '已取消' : '中止', 'muted'];
        if (t.economy?.deferred) return ['暂缓', 'muted'];
        if (!qualified(t)) return [t.decision.status === 'output_changed' ? '回答变化' : '未达标', 'warn'];
        return canApply(t, p) ? ['达标 · 待决定', 'busy'] : ['历史合格', 'muted'];
    }
    let root, handoff, layoutResult;
    const form = {goal:null, candidate:'auto', seconds:300, runs:null, search:'active', recheck:'paired'};
    const idle = s => ['unloaded','stopped'].includes(s.service.status);
    const multi = s => s.config.gpus.length > 2;
    const demo = () => window.nxDemo?.active;
    const autoNames = {runtime:'随推理调整', idle:'卸载后实测', reload:'空闲时重载'};
    function advanced(s) {
        const o = s.optimization, panel = root.querySelector('#tn-advanced');
        panel.hidden = !o || !(s.plan || o.armed || o.selected) || (nxOpt.isIQ3XXS(s) && !o.armed);
        if (panel.hidden) return;
        const clean = nxDeploy.clean(s), busy = nx.busy(), stopped = s.service.status === 'stopped';
        const mode = o.armed ? o.mode : 'runtime';
        const next = [o.armed ? '已预约 · ' + autoNames[mode] : o.adaptive ? '自适应 MTP' : '跟随当前方案',
            o.selected && '已选本机算子'].filter(Boolean).join(' / ');
        write('tn-advanced-status', next);
        const automatic = o.auto || o.armed;
        const table = o.kernels || o.selected;
        const enabled = !busy && clean && stopped;
        const task = s.task?.action === 'kernels' ? s.task : null;
        const deep = task?.result?.deep;
        const selection = o.choices ? `已选 ${fmt.num(o.choices)} 项，标定用时 ${fmt.dec(o.elapsed_ms / 1000, 1)} 秒。` : '已读取本机选择表。';
        write('tn-advanced-body', html`
            <div>
                <div class="row between"><b>运行时调整</b><span class="lab">AUTO</span></div>
                <p class="note">${o.adaptive ? '当前方案根据实际接受情况调整草稿深度。' : '按当前方案和资源上限运行。'}
                    ${automatic ? '也可在本次 Studio 会话中预约一次实测，结果由你确认。' : '预览支持快速实测的方案后，可预约闲时调优。'}</p>
                ${automatic ? html`<div class="seg" role="group" aria-label="自动调优方式">
                    ${Object.entries(autoNames).map(([key,label]) => html`<button type="button" data-tn-auto="${key}"
                        aria-pressed="${mode === key}" ${attr('disabled',busy || (key !== 'runtime' && (!clean || !o.auto || (key === 'reload' && !o.reload))))}>
                        ${label}</button>`)}
                </div>
                <p class="note" role="status">${o.armed ? (mode === 'reload' ?
                    '连续空闲 90 秒后暂停 API、卸载并实测，再按原配置重载。' :
                    '由你卸载模型或停止服务后开始。') + '选择「随推理调整」可取消预约。' :
                    o.reload ? '卸载后实测由你决定开始时间。空闲重载会暂时中断 API。' : '当前引擎支持手动卸载后实测。'}</p>` : ''}
            </div>
            ${table ? html`<div>
                <div class="row between"><b>本机算子</b><span class="lab">KERNELS</span></div>
                <p class="note">${o.selected ? selection + '启动服务时生效。' :
                    '同一精度下比较不同算子，按这张显卡的实测结果选择。'}${!stopped ? '请先停止服务。' :
                    o.compiled ? '深度标定会调用本机编译工具。' : o.compile_issue || '深度标定需准备本机编译工具。'}</p>
                <div class="row">
                    <button type="button" data-tn-kernel="quick" class="b sm" ${attr('disabled',!enabled || !o.kernels)}>快速标定</button>
                    <button type="button" data-tn-kernel="deep" class="b sm" ${attr('disabled',!enabled || !o.kernels || !o.compiled)}>编译与深度标定</button>
                    ${o.selected ? html`<button type="button" data-tn-kernel="clear" class="b sm ghost" ${attr('disabled',!enabled || !o.kernels)}>移除算子表</button>` : ''}
                </div>
                ${task?.status === 'running' ? html`<p class="note" role="status">${task.events?.at(-1)?.message || '正在测量本机算子…'}</p>` : ''}
                ${deep?.reason ? html`<p class="note">${deep.reason}</p>` : ''}
                ${deep?.powershell ? html`<div class="row tn-command"><span class="small muted">编译候选需手动同题验证</span>
                    <button class="b sm" type="button" data-copy="${deep.powershell}">复制 PowerShell 命令</button></div>` : ''}
            </div>` : ''}
            ${o.message || !clean ? html`<p class="note">${!clean ? '请先预览新的部署设置。' : o.message}</p>` : ''}`);
    }
    function optimize(s, action, mode) {
        const send = () => {
            const now = nx.state;
            if (!now || nx.busy() || setupKey(now) !== setupKey(s) || now.bunny.revision !== s.bunny.revision ||
                now.service.incarnation !== s.service.incarnation || (!nxDeploy.clean(now) && mode !== 'runtime'))
                return nx.notice('部署或服务已变化，请核对后再试。');
            nx.act(action, {mode, config:now.config});
        };
        if (mode === 'runtime') return send();
        const messages = {
            idle:['预约卸载后实测','本次会话内，你下次卸载模型或停止服务后，按当前资源预算进行一次快速实测。候选由你手动应用。','预约一次'],
            reload:['允许空闲时重载一次','服务连续空闲 90 秒后将自动卸载，进行快速实测，再按原配置恢复。期间 API 不可用，前缀缓存会清空。仅本次 Studio 会话有效，候选由你手动应用。','允许重载一次'],
            quick:['快速标定本机算子','在所选显卡上对照同精度算子，最多 45 秒。生成的选择表会在下次启动服务时生效，可随时移除。','开始标定'],
            deep:['编译与深度标定','将调用本机编译工具并使用所选显卡，最多 15 分钟。完成后可复制命令，对编译候选进行同题验证。','编译并标定'],
            clear:['移除本机算子表','下次启动时恢复引擎内置的算子选择。已应用的调优策略保持不变。','移除']
        };
        nx.confirm(...messages[mode], send, mode === 'reload' || mode === 'clear' ? 'dan' : 'pri');
    }
    function hardwarePanel(s) {
        const clean = nxDeploy.clean(s);
        const h = clean && nxDeploy.measured(s.hardware, s.config) && s.hardware;
        const report = nxObservatory.hasHardware(s);
        if (!s.capabilities.calibrate && !h && !report) return '';
        const running = s.task?.action === 'calibrate' && s.task.status === 'running';
        const reason = clean ? nxDeploy.calibrationIssue(s, s.config) : '部署有未提交的修改，请到部署页标定新配置。';
        const cards = s.config.gpus.map(g => 'GPU ' + g.gpu).join(' → ');
        const manage = clean && !idle(s);
        return html`<div class="ph"><span class="pi">HW</span><h2>硬件标定${demo() || h?.demo ? ' · 模拟' : ''}</h2>
                ${clean && cards ? html`<span class="small muted">${cards}</span>` : ''}
                ${s.capabilities.calibrate ? html`<div class="tools"><button class="b sm" id="tn-calibrate"
                    ${attr('disabled', nx.busy() || reason)}>${ic('settings')} ${running ? '标定中…' : h ? '重新标定' : '标定所选显卡'}</button></div>` : ''}
            </div>
            ${h && !running ? html`<div class="obs-cards">${h.rows.map(r => html`<div>
                <b>${fmt.gpu(s.devices.find(d => d.gpu === r.gpu) || r)}</b>
                <span>${fmt.dec(r.device_gbps,1)} <small>GB/s</small></span>
                <span>${fmt.dec(r.fp32_tflops,1)} <small>TFLOPS</small></span>
            </div>`)}</div>` : ''}
            ${running ? html`<p class="note" role="status">${s.task.events?.at(-1)?.message || s.task.message || '正在测量显卡算力和传输带宽。'}</p>` :
                reason ? html`<p class="note">${reason} <a class="b sm" href="${manage ? '#runtime' : '#deploy'}">${manage ? '管理服务' : '调整部署'}</a></p>` :
                h ? '' : html`<p class="small muted">${demo() ? '演示数据，不会调用本机显卡。' :
                    s.hardware?.source === 'local' ? '上次标定与所选显卡或顺序不符，可按当前顺序重新测量。' :
                    '测量显卡算力与传输带宽，供推荐和调优选样使用。无需加载模型。'}</p>`}
            ${!running && h && !report && s.capabilities.hardware_report_reason ? html`<p class="small muted">${s.capabilities.hardware_report_reason}</p>` : ''}
            ${!running && (h || report) ? html`<div class="row between">
                ${h ? nxDeploy.readings(h) : ''}
                ${report ? html`<button id="obs-preview-hardware" class="b sm ghost">${h ? '贡献标定' : '上次标定报告'}</button>` : ''}
            </div>` : ''}`;
    }

    // The server supplies the compatible changes. Keep the original only for this card order and preview.
    const setupKey = (s, c = s.config) => JSON.stringify([nxDeploy.key(c), s.capabilities.engine,
        c.gpus.map(g => s.devices.find(d => d.gpu === g.gpu)?.pci)]);
    function targetConfig(s, restore) {
        if (!s || !idle(s) || !nxDeploy.clean(s) || multi(s) || !s.capabilities.server) return null;
        if (restore) return handoff?.key === setupKey(s) ? handoff.original : null;
        const patch = s.capabilities.bunny_handoff;
        if (!s.plan || !patch || s.capabilities.bunny || !s.bunny.scope) return null;
        return {...s.config, inference:patch.inference, codec_policy:patch.codec_policy, goal:patch.goal};
    }
    function switchSetup(s, restore) {
        const config = targetConfig(s, restore);
        if (!config || nx.busy()) return;
        const describe = c => [L.goals[c.goal], nxOpt.title(c.codec_policy), nxOpt.summary(c) || '推理跟随目标'].join(' · ');
        nx.confirm(restore ? '恢复原部署并预览' : '预览调优基线',
            `${describe(s.config)} → ${describe(config)}。保持资源上限与计算、历史精度。` +
            (restore ? '重新核算原部署预算。' : '收益将按新基线计算。本页可恢复原部署，预览后再决定是否实测。'),
            '确认预览', () => {
                const now = nx.state, next = targetConfig(now, restore);
                if (!next || nx.busy() || setupKey(s) !== setupKey(now) || nxDeploy.key(next) !== nxDeploy.key(config))
                    return nx.notice('部署已变化，请核对后重新选择。');
                if (!restore) handoff = {original:s.config, key:setupKey(s, config)};
                nxDeploy.preview(config);
            });
    }

    function issue(s, mode = 'full') {
        const c = s.config, caps = s.capabilities, p = s.bunny;
        if (!caps.server) return '本机引擎需要启用 HTTP 服务。';
        if (!s.devices.length) return '未检测到显卡。请在部署页重新探测设备。';
        if (!nxDeploy.clean(s)) return '部署页有新的修改，预览预算后即可开始。';
        if (nxOpt.isIQ3XXS(s,c)) return 'IQ3 实验档支持单卡部署。要进行自动调优，请选择 UD-Q6_K_XL。';
        if (multi(s)) return '三、四卡请选择 Qwen4 均衡推荐并预览。分层实测需要单路、严格计算、FP32 历史、至少 4K 上下文及 128 个输出位置。';
        if (!idle(s)) return '请先卸载模型或停止服务，再进行实测或切换策略。';
        if (!c.weights) return '请先在部署页选择模型、显卡和上限。';
        if (!c.gpus.length || c.gpus.some(g => !s.devices.some(d => d.gpu === g.gpu))) return '请在部署页重新选择可用显卡。';
        if (!s.plan || !p.scope) {
            if (s.task?.action === 'plan' && s.task.status === 'error') return '部署预览未通过。' + s.task.message;
            if (s.task?.status === 'done' && ['activate', 'rollback'].includes(s.task.action))
                return (s.task.action === 'activate' ? '已应用候选策略。' : '已撤回策略。') + '请重新预览部署预算，再启动服务。';
            return '请先预览部署预算。';
        }
        if (!caps.bunny && caps.bunny_handoff) return '当前手动配置不支持自动调优。可按同一资源预算预览调优基线。';
        if (c.kv_format === 'adaptive' && !caps.bunny_v2) return '这份部署无法用自适应 KV 调优，请改为 FP32 后重新预览。';
        if (!caps.bunny) {
            const model = s.plan.model_id;
            if (model?.startsWith('ternary-bonsai')) return 'Bonsai 支持单卡默认分配，草稿和原文查找需跟随目标。';
            if (model === nxOpt.FLASH) return 'Flash 支持单路流式专家或双卡 RT 调优，请检查草稿和分阶段驻留设置。';
            if (c.codec_policy !== 'baseline' || nxOpt.custom(c))
                return '当前手动设置无法调优。可在部署页改用默认分配，让草稿和原文查找跟随目标。';
            return '引擎未提供这份部署的调优选项，可保留原方案直接部署。';
        }
        // Applying an existing report does not schedule another set of prompts.
        if (mode === 'apply') return '';
        if (c.max_tokens < 2) return '每轮回答至少需要 2 个 token，请调整输出上限。';
        if (mode === 'quick') {
            if (!caps.quick || !caps.bunny_v2) return '当前引擎或部署方案不支持快速实测。';
            if (c.cores < 2) return '快速实测至少需要两个物理核。';
            if (!p.trial && (c.goal !== 'balanced' || (c.kv_format || 'f32') !== 'f32'))
                return '首次快速实测需要均衡目标和 FP32 历史精度。保留现有设置可用完整试验。';
            if (c.context < caps.quick_min_context) return `快速实测至少需要 ${fmt.num(caps.quick_min_context)} token 上下文。`;
        } else if (c.context < caps.trial_min_context) return `完整试验至少需要 ${fmt.num(caps.trial_min_context)} token 上下文。`;
        return '';
    }

    const quickLimit = q => `${q.seconds} 秒上限 · 最多 ${q.max_runs} 次`;
    const calibrationSource = t => ({
        cache:'复用本机标定', probe:'试验时实测' + (fmt.finite(t.probe_ms) ? ' · ' + fmt.num(t.probe_ms) + ' ms' : ''),
        fallback:'未使用标定数据'
    })[t.calibration_source];
    function quickSetup(s) {
        if (!s.capabilities.quick || nxOpt.isIQ3XXS(s)) return null;
        if (!issue(s, 'quick')) return s.config;
        const next = targetConfig(s, false);
        if (s.plan?.model_id === nxOpt.QWEN && next?.parallel === 1 && next.cores >= 2 &&
            next.max_tokens >= 2 && next.context >= s.capabilities.quick_min_context &&
            (next.kv_format || 'f32') === 'f32' && next.goal === 'balanced') return next;
        return null;
    }
    function firstQuick(s) {
        return s.plan?.model_id === nxOpt.QWEN && !s.optimization?.armed && !s.bunny?.revision && !s.bunny?.trials?.length && !!quickSetup(s);
    }
    function quickRun(s, fromGuide = false) {
        const next = quickSetup(s);
        if (nx.busy() || !next) return;
        const {config, bunny, capabilities} = s, switchBase = next !== config;
        const action = demo() ? '将使用模拟数据' : '将按当前预算在本机加载模型';
        const base = switchBase ? '将先按相同的显卡、预算和精度预览均衡基线。调优页可恢复手动设置。' :
            next.codec_policy && next.codec_policy !== 'baseline' ? `以当前的“${nxOpt.title(next.codec_policy)}”方案为基线。` : '';
        const cost = next.pinned_mib >= 1024 ? '锁页上限 ' + fmt.mem(next.pinned_mib * 2**20) + '。' : '';
        nx.confirm('快速实测', base + cost + `${action}，比较首问和追问的总耗时。${quickLimit(capabilities.quick)}。可随时取消，达标后由你决定是否应用。`,
            '开始实测', () => {
                const now = nx.state;
                if (!now || nx.busy()) return;
                if (bunny.scope !== now.bunny.scope || bunny.revision !== now.bunny.revision ||
                    setupKey(s) !== setupKey(now) || nxDeploy.key(next) !== nxDeploy.key(quickSetup(now)))
                    return nx.notice('部署或策略已变化，请核对后重新选择快速实测。');
                if (fromGuide) location.hash = 'tuning';
                if (!switchBase) return nx.act('trial', {config, quick:true});
                handoff = {original:config, key:setupKey(s,next)};
                nxDeploy.preview(next, task => {
                    if (task.status !== 'done') return;
                    const latest = nx.state;
                    if (setupKey(latest) !== handoff?.key || nx.busy() || issue(latest, 'quick'))
                        return nx.notice('请核对新的部署基线，再选择实测。');
                    nx.act('trial', {config:latest.config, quick:true});
                });
            });
    }
    function profilesFor(s) {
        const caps = s.capabilities;
        if (!s.plan || !caps.bunny || (caps.bunny_v2 && !caps.bunny_named)) return [];
        const pool = s.config.gpus.length === 2 ? caps.dual_profiles : caps.single_profiles;
        return (pool || caps.profiles || []).filter(x => x !== s.bunny.profile);
    }
    function params(s) {
        const v2 = s.capabilities.bunny_v2;
        const goals = s.capabilities.trial_goals || Object.keys(goalNames);
        const goal = goals.includes(form.goal) ? form.goal : goals[0];
        const runs = form.runs ?? (v2 ? 12 : 6);
        const candidate = profilesFor(s).includes(form.candidate) ? form.candidate : 'auto';
        const search = v2 && candidate === 'auto' ? form.search : null;
        return {config:s.config, goal, candidate, seconds:form.seconds, max_runs:runs, horizon:null, load_span:null,
            search, recheck:!!search && runs >= 8 && form.recheck === 'paired'};
    }
    function valid(s, q) {
        const plan = s.trial_plan;
        return Boolean(plan && !plan.quick && nxDeploy.key(plan.config) === nxDeploy.key(s.config) && sameGrant(plan, s.config) && plan.goal === q.goal &&
            plan.seconds === q.seconds && plan.max_runs === q.max_runs && (plan.search || null) === q.search && !!plan.recheck === q.recheck &&
            (plan.horizon ?? null) === q.horizon && (plan.load_span ?? null) === q.load_span &&
            (plan.candidate || 'auto') === q.candidate && plan.baseline?.revision === s.bunny.revision);
    }

    // Rollback remains available when the newly applied plan cannot be previewed.
    const locked = s => nx.busy() || !idle(s) || !nxDeploy.clean(s) || multi(s) || !s.bunny.scope || !s.capabilities.server;
    function policyPanel(s) {
        const p = s.bunny, d = p.demand;
        if (s.plan && s.capabilities.layout_trial) {
            const stages = s.plan.stages, fixed = s.config.inference?.stage_cuts;
            return html`<div class="ph"><span class="pi">MAP</span><h2>当前分层</h2>
                <div class="tools"><span class="plate">${fixed ? '固定' : '自动'}</span></div></div>
                ${stages.map(r => html`<div class="tn-layout"><div class="row between"><b>GPU ${r.gpu}</b>
                    <span class="mono">${r.begin}–${r.end-1} · ${r.end-r.begin} 层</span></div>
                    <div class="bar"><i style="width:${fmt.pct(r.end-r.begin,40)}%"></i></div></div>`)}
                <p class="note">层号从 0 开始。预览后可在部署页保存为本机配置。</p>`;
        }
        const current = d?.enabled && nxDeploy.clean(s) && p.live;
        return html`<span class="deco-word" aria-hidden="true">19C</span><div class="ph"><span class="pi">POL</span><h2>当前策略</h2><span class="en">POLICY</span>
                <div class="tools"><span class="plate">P-B19C</span></div></div>
            <div class="policy-core"><div class="rev"><small>REVISION</small>${p.scope ? String(p.revision).padStart(2, '0') : '--'}</div>
                <div><div class="lab">${nxDeploy.clean(s) ? '部署策略' : '上次部署策略'}</div>
                    <div style="font:700 19px/1.25 var(--f-disp);margin-top:6px">${p.scope ? profile(p.profile) : '等待确认部署预算'}</div></div></div>
            <div class="divider"></div>
            ${p.can_rollback ? html`<button class="b wide" id="tn-rollback" style="white-space:normal" ${attr('disabled', locked(s))}>撤回到 ${profile(p.previous?.profile)}</button>` :
                html`<p class="small muted">${s.capabilities.bunny ? '实测通过后手动应用，之后可以撤回。' : '自动调优以部署预览确认的模型和设备为准。'}</p>`}
            ${s.service.restart_required ? html`<p class="note warn">新策略已就位，停止旧进程后重新启动即可生效。</p>` : ''}
            ${current?.requests ? html`<p class="note">本次进程 · ${fmt.num(current.requests)} 次有效请求<br>
                平均首字 ${fmt.num(current.mean_first_ms)} ms · 解码 ${fmt.dec(current.decode_tps, 1)} tok/s</p>` : ''}
            ${s.capabilities.bunny_v2 && p.scope && d ? html`<details class="fold" id="tn-usage" ${attr('open', $('tn-usage')?.open)} style="margin-top:12px"><summary>本地学习 · ${d.enabled ? '已保存 ' + fmt.num(d.requests) + ' 次请求' : '已关闭'}</summary>
                ${d.requests ? html`<dl class="kv"><dt>追问占比</dt><dd>${fmt.dec(100 * d.follow_fraction, 0)}%</dd><dt>平均新增</dt><dd>${fmt.num(d.mean_fresh)} token</dd>
                    <dt>平均生成</dt><dd>${fmt.num(d.mean_steps)} 步</dd><dt>解码</dt><dd>${fmt.dec(d.decode_tps, 1)} tok/s</dd></dl>` : ''}
                ${current?.quote ? html`<p class="note">按本次进程估算，若每组省时 10%，约需 ${fmt.num(current.quote.tasks_at_ten_percent)} 组双轮对话收回试验耗时。</p>` : ''}
                <p class="note">正常卸载或停止时保存请求计数和耗时，不保存对话内容。停服后可切换。</p>
                <button class="b sm" id="tn-learning" style="margin-top:8px" ${attr('disabled', locked(s) || s.service.status !== 'stopped')}>${d.enabled ? '关闭并清除摘要' : '启用本地学习'}</button></details>` : ''}`;
    }

    function slots(runs, used) {
        return html`<div class="slots" aria-hidden="true">${Array.from({length:16}, (_, i) => {
            const role = used != null ? (i < used ? 'used' : '') : i < 2 ? 'screen' : runs >= 6 && i < 6 ? 'hold' : 'extra';
            return html`<i class="${i < runs ? role : 'off'}"></i>`;
        })}</div>`;
    }

    function layoutSetup(s) {
        const measured = nxDeploy.measured(s.hardware, s.config);
        const runs = layoutResult?.key === setupKey(s) && layoutResult.runs;
        const maximum = runs && Math.max(...runs.map(r => r.total_ms));
        const blocked = !idle(s) || !nxDeploy.clean(s) || nx.busy();
        const hint = !idle(s) ? '先卸载模型或停止服务。' : !nxDeploy.clean(s) ? '请先预览部署页的新设置。' :
            !measured ? '请先在上方标定所选显卡。' : '依次加载均衡分层、可用的新切点和能独立容纳整模的主卡。每组预热后审查两份相同代码。';
        return html`<div class="ph"><span class="pi">01</span><h2>分层实测</h2>
                <div class="tools"><a class="b sm ghost" href="#deploy">调整部署 ${ic('arrow')}</a></div></div>
            <p class="note">${hint}</p>
            <div class="row between"><button class="b pri" id="tn-layout" ${attr('disabled', blocked || !measured)}>
                ${ic('play')} ${runs ? '再次对照' : '同题实测'}</button><span class="small muted">每题至多 128 token · 不自动应用</span></div>
            ${runs ? html`<div class="divider"></div><div class="row between"><b>两题总耗时</b>
                <span class="small muted">越短越快 · 加载与预热另计</span></div>
                ${runs.map((r,i) => html`<div class="tn-layout">
                    <div class="row between"><b>${r.title}　<span class="mono">${r.layers.join(' / ')}</span></b>
                        ${i && r.matched ? html`<span class="small">${r.total_ms < runs[0].total_ms ? '节省' : '增加'} ${fmt.dec(Math.abs(r.total_ms/runs[0].total_ms-1)*100,1)}%</span>` : ''}
                        <strong class="mono">${fmt.dec(r.total_ms,0)} ms</strong></div>
                    <div class="bar"><i style="width:${fmt.pct(r.total_ms,maximum)}%"></i></div>
                    <div class="row between"><span class="small muted">预填 ${fmt.dec(r.prefill,0)} · 解码 ${fmt.dec(r.decode,1)} tok/s · 加载 ${fmt.sec(r.load_ms)} 秒</span>
                        ${!i ? html`<span class="tag">对照</span>` : !r.matched ? html`<span class="tag" data-tone="warn">输出变化</span>` :
                            html`<span class="tag" data-tone="ok">输出一致</span>`}
                        ${nxDeploy.key(r.config) === nxDeploy.key(s.config) ? html`<span class="small">当前预览</span>` :
                            html`<button class="b sm" data-layout-pick="${i}" ${attr('disabled', blocked)}>预览此方案</button>`}</div>
                </div>`)}
                <p class="note">层数按选卡顺序显示。逐题核对均衡分层的回答。结果保留在本页，输出变化的方案请结合自己的任务复核。</p>` : ''}`;
    }
    function runLayouts(s) {
        const config = structuredClone(s.config), key = setupKey(s);
        nx.confirm('开始分层实测', '依次对照均衡、标定或手选、可用的社区候选及主卡独立方案。最多启动 4 个临时服务，逐个加载并卸载。期间请暂停其它 GPU 任务。',
            '开始实测', () => nx.act('layout_trial', {config}, t => {
                if (t.status === 'done') layoutResult = {key, runs:t.result.runs};
            }));
    }
    function setup(s) {
        if (s.plan && s.capabilities.layout_trial) return layoutSetup(s);
        const problem = issue(s), q = params(s), ok = !problem && valid(s, q);
        const v2 = s.capabilities.bunny_v2, p = s.bunny, plan = s.trial_plan;
        const goals = s.capabilities.trial_goals || Object.keys(goalNames);
        const profiles = profilesFor(s);
        const busy = nx.busy();
        const quick = s.capabilities.quick, reason = quick && !quickSetup(s) && issue(s, 'quick');
        const recent = s.task?.quick && p.trials.find(t => t.trial === s.task.result?.trial && sameGrant(t, s.config));
        const offer = targetConfig(s, false), restore = targetConfig(s, true);
        const manage = !idle(s) && !multi(s) && nxDeploy.clean(s);
        const intro = html`<div class="ph"><span class="pi">01</span><h2>实机对照试验</h2><span class="en">CALIBRATION RUN</span>
                <div class="tools"><a class="b sm ghost" href="#deploy">${recent ? '继续部署' : '调整部署'} ${ic('arrow')}</a></div></div>
            ${restore ? html`<div class="ban">${ic('settings')}<div>按调优基线核算。原手动配置保留在本页。</div>
                <button class="b sm" id="tn-restore" ${attr('disabled', nx.busy())}>恢复原部署</button></div>` : ''}
            ${quick ? html`<div class="row between">
                <button class="b ${reason || recent || p.trial ? '' : 'pri'}" id="tn-quick" type="button" ${attr('disabled', nx.busy() || reason)}>
                    ${ic('play')} ${offer ? '按基线快速实测' : '快速实测'} · ${quickLimit(quick)}</button>
                ${recent && !reason ? html`<button class="b sm pri" id="tn-last">${outcome(recent, p)[0]} · 查看本次实测 ↓</button>` :
                    html`<span class="small muted">${reason && reason !== problem ? reason :
                        offer ? '保留手动设置，按同精度自动布局对照' : '自动选一个候选，比较两轮总耗时'}</span>`}
            </div><div class="divider"></div>` : ''}
            ${problem ? html`<div class="ban" data-tone="${offer ? 'muted' : 'warn'}">${ic(offer ? 'settings' : 'alert')}<div>${problem}</div>
                ${offer ? html`<button class="b sm" id="tn-handoff" ${attr('disabled', nx.busy())}>预览调优基线</button>` :
                    manage ? html`<a class="b sm" href="#runtime">管理服务</a>` : html`<a class="b sm" href="#deploy">前往部署</a>`}</div>` : ''}`;
        if (problem) return intro;
        return html`${intro}
            <div class="row between" style="margin-bottom:8px"><span class="lab">完整试验 · 优化目标</span><span class="small muted">${{balanced:'首响应、预填与解码速度比的几何平均', complete:'首问到追问完成的总耗时',
                ttft:'优先缩短首响应', prefill:'优先加快新增上下文处理', decode:'优先提高每秒输出'}[q.goal] || ''}</span></div>
            <div class="seg">${goals.map(g => html`<button type="button" data-tn-goal="${g}" aria-pressed="${q.goal === g}" ${attr('disabled', busy)}>${goalNames[g] || g}</button>`)}</div>
            <div class="fields" style="margin-top:14px">
                <label class="f"><span>候选</span><select id="tn-candidate" ${attr('disabled', busy)}>${['auto', ...profiles].map(n => html`<option value="${n}" ${attr('selected', n === q.candidate)}>${profile(n)}</option>`)}</select></label>
                <label class="f"><span>时间上限 · 秒</span><input type="number" id="tn-seconds" min="10" max="1800" required value="${q.seconds}" ${attr('disabled', busy)}></label>
                <label class="f"><span>最多运行次数</span><input type="number" id="tn-runs" min="2" max="16" required value="${q.max_runs}" ${attr('disabled', busy)}></label>
                ${q.search ? html`<label class="f"><span>试验顺序</span><select id="tn-search" ${attr('disabled', busy)}>
                    <option value="active" ${attr('selected', form.search === 'active')}>主动选择 · 适时停止</option>
                    <option value="fixed" ${attr('selected', form.search === 'fixed')}>固定顺序 · 每次重载</option></select></label>` : ''}
                ${q.search && q.max_runs >= 8 ? html`<label class="f"><span>留出验证</span><select id="tn-recheck" ${attr('disabled', busy)}>
                    <option value="paired" ${attr('selected', form.recheck === 'paired')}>临界时换序复核</option>
                    <option value="once" ${attr('selected', form.recheck === 'once')}>每份只测一组</option></select></label>` : ''}
            </div>
            <div class="row between" style="margin:14px 0 6px"><span class="lab">次数分配 · 选拔 / 留出 / 余量</span>
                <div class="chips">${[2, 6, 12, 16].map(n => html`<button type="button" data-tn-runs="${n}" aria-pressed="${q.max_runs === n}" ${attr('disabled', busy)}>${n} 次</button>`)}</div></div>
            ${slots(q.max_runs)}
            <p class="note">${q.max_runs < 6 ? '少于 6 次仅做选拔，不能应用候选。' : '选拔至少 2 次。胜出后换两份材料复测，共需 4 次。'}</p>
            ${ok ? html`<div class="divider"></div><dl class="kv">
                <dt>候选数</dt><dd>${Math.max(0, (plan.screening_order?.length || 1) - 1)}</dd>
                ${plan.calibration_source === 'cache' || plan.probe ? html`<dt>硬件标定</dt><dd>${plan.calibration_source === 'cache' ? '复用本机数据' : '试验开始后测量'}</dd>` : ''}
                ${(plan.screening_order || []).slice(0, 6).map((n, i) => html`<dt class="faint">${i ? '候选 ' + i : '基线'}</dt><dd>${profile(n)}${plan.plans?.[n]?.vram_bytes ? ' · ' + fmt.gib(plan.plans[n].vram_bytes) + ' GiB' : ''}</dd>`)}
                </dl>${plan.economy?.deferred ? html`<p class="note warn">按当前用量，收益还覆盖不了试验成本，已自动暂缓，等用量上来再出手。</p>` : ''}` : ''}
            <div class="plan-actions">
                <button type="button" class="b ${ok || (quick && !reason) ? '' : 'pri'}" id="tn-plan" ${attr('disabled', busy)}>${ic('settings')} 预览试验</button>
                <button type="button" class="b ${ok ? 'pri' : ''}" id="tn-run" ${attr('disabled', busy || !ok || !hasCandidate(plan))}>${ic('play')} 开始试验</button>
            </div>
            <p class="note">${ok ? '计时包含装载与复测。试验结束后手动应用合格候选。' : '完整试验可自选目标、候选和预算。先预览，点击「开始试验」后才会加载模型。'}</p>`;
    }

    const hasCandidate = plan => !plan?.economy?.deferred && plan?.screening_order?.length >= 2;
    function live(s) {
        const t = s.task;
        if (!['trial','layout_trial'].includes(t?.action) || t.status !== 'running') return '';
        return html`<div class="ph"><span class="pi">RUN</span><h2>${t.quick ? '快速实测中' : '试验进行中'}</h2><span class="en">LIVE</span>
                <div class="tools"><button class="b sm dan" data-cancel-task="${t.id}">取消试验</button></div></div>
            ${t.quick && s.capabilities.quick ? html`<p class="note">${quickLimit(s.capabilities.quick)}。取消后保留原策略。</p>` : ''}
            <ol class="tn-events">${(t.events || []).slice(-8).map(e => html`<li>${e.message}</li>`)}</ol>`;
    }

    function records(s) {
        const p = s.bunny, list = p.trials.filter(t => sameGrant(t, s.config));
        return html`<div class="ph"><span class="pi">02</span><h2>试验记录</h2><span class="en">FIELD REPORTS</span>
                <div class="tools"><span class="lab">${list.length} 份</span></div></div>
            ${list.length ? list.slice(0, 12).map(t => {
                const [label, tone] = outcome(t, p), d = t.decision;
                const cand = d.challenger || Object.keys(d.screening || {})[0];
                return html`<div class="trial"><div class="row between">
                        <div class="row"><span class="tag" data-tone="${tone}">${label}</span><b>${goalNames[t.goal] || t.goal}</b>
                            <span class="small muted">${cand ? profile(cand) : '无候选'}</span></div>
                        <div class="row"><span class="lab">${t.started_unix ? new Date(t.started_unix * 1000).toLocaleString() : ''}</span>
                            <button class="b sm ghost" data-tn-detail="${t.trial}">详情</button>
                            ${canApply(t, p) ? html`<button class="b sm pri" data-tn-apply="${t.trial}" ${attr('disabled', nx.busy() || !!issue(s, 'apply'))}>应用</button>` : ''}</div></div>
                    <div class="row small muted">${slots(t.max_runs, t.runs?.length || 0)}<span>${t.runs?.length || 0} / ${t.max_runs} 次 · ${fmt.dec(t.elapsed, 1)} / ${t.seconds} 秒</span></div>
                    <div class="small">${t.aborted === 'cancelled' ? '试验已取消，保留原策略。' : t.aborted === 'time' ? '已用完时间预算，保留原策略。' :
                        t.aborted ? '试验已中止，保留原策略。' : t.economy?.deferred ? '预计收益不足以抵消试验成本。' :
                        reasons[d.status] || (d.validation?.length === 2 ? '独立复测未达标，保留原策略。' :
                            d.challenger ? '候选在选拔中领先，尚未完成两份独立复测。' : '本轮没有候选稳定胜出。')}</div>
                </div>`;
            }) : html`<div class="empty">${ic('tuning')}这份配置还没有试验记录。</div>`}`;
    }

    function runLine(run) {
        if (!run) return '';
        const n = run.mtp_max;
        const depth = !fmt.finite(n) ? '未知' : !n ? '关闭' : run.mtp_cost ? '按成本自适应，最多 ' + n + ' 步' :
            run.adaptive_mtp === true ? '自适应，最多 ' + n + ' 步' : (run.adaptive_mtp === false ? '固定 ' : '最多 ') + n + ' 步';
        const lookup = fmt.finite(run.lookup_max) ? run.lookup_max || '关闭' : '未知';
        const time = fmt.finite(run.stats?.total_ms) ? fmt.dec(run.stats.total_ms, 1) + ' ms' : '';
        return html`<br><span class="small muted">${[time, run.matmul, 'MTP ' + depth, '原文查找 ' + lookup].filter(Boolean).join(' · ')}</span>`;
    }
    function detail(t) {
        const d = t.decision, p = nx.state.bunny;
        const screen = Object.entries(d.screening || {}), source = calibrationSource(t);
        const candidate = d.challenger || (screen.length === 1 ? screen[0][0] : null);
        const measured = name => runLine(t.runs?.find(r => r.case === 0 && r.profile === name));
        nx.modal({title:'试验详情', sec:'REPORT · ' + String(t.trial).slice(-6), wide:true, body:html`
            <div class="row"><span class="tag" data-tone="${outcome(t, p)[1]}">${outcome(t, p)[0]}</span><b>${goalNames[t.goal] || t.goal}</b></div>
            <dl class="kv" style="margin-top:14px"><dt>选拔基线</dt><dd>${profile(t.baseline?.profile)}${measured(t.baseline?.profile)}</dd>
                <dt>选拔候选</dt><dd>${profile(candidate)}${measured(candidate)}</dd>
                ${source ? html`<dt>硬件标定</dt><dd>${source}</dd>` : ''}
                <dt>运行</dt><dd>${t.runs?.length || 0} / ${t.max_runs} 次 · ${fmt.dec(t.elapsed, 1)} / ${t.seconds} 秒</dd>
                ${t.holdouts && !t.holdouts.failed_pairs ? html`<dt>留出平均</dt><dd>每组${t.holdouts.mean_saved_ms >= 0 ? '节省' : '增加'} ${fmt.dec(Math.abs(t.holdouts.mean_saved_ms), 1)} ms</dd>` : ''}
                <dt>策略版本</dt><dd>REV ${t.baseline?.revision}${p.trial === t.trial ? '（已应用）' : t.baseline?.revision !== p.revision ? '（基于旧版本，需重新试验）' : ''}</dd></dl>
            ${screen.length ? html`<div class="divider"></div><div class="lab" style="margin-bottom:8px">选拔记录</div>
                <table class="tbl"><thead><tr><th>候选</th><th class="r">速度比</th><th>判定</th></tr></thead><tbody>
                ${screen.map(([n, r]) => html`<tr><td class="t" style="white-space:normal;overflow-wrap:anywhere">${profile(n)}</td><td class="r">${fmt.finite(r.score) ? fmt.dec(r.score, 3) + '×' : '—'}</td>
                    <td class="t">${r.failures ? '未完成' : r.matched === false ? '回答变化' : r.regression ? '单项退化' :
                        n === d.challenger && d.validation?.length ? '进入复测' : r.score > 1 ? '选拔领先' : '未超过基线'}</td></tr>`)}</tbody></table>` : ''}
            ${(d.validation || []).length ? html`<div class="lab" style="margin:14px 0 8px">留出复测</div>
                ${d.validation.map((v, i) => html`<div class="row between small"><span>${['留出甲', '留出乙'][i] || '复测'}</span>
                    <span class="mono">${fmt.finite(v.score) ? fmt.dec(v.score, 3) + '×' : '—'} · ${v.matched ? '输出一致' : '输出不同'}</span></div>`)}` : ''}
            <p class="note">达标线：两次留出的目标速度比都 ≥ 1.03×、各项 ≥ 0.95×，并且输出一致。</p>`});
    }

    function mount(node) {
        root = node;
        root.innerHTML = esc(html`<div class="g">
            <div class="c8 stack"><section class="p flat" id="tn-hardware" hidden></section>
                <details class="p flat fold" id="tn-advanced" hidden>
                    <summary>进一步优化<span id="tn-advanced-status"></span></summary>
                    <div id="tn-advanced-body"></div>
                </details>
                <section class="p" id="tn-live" hidden></section><section class="p" id="tn-setup"></section><section class="p" id="tn-records"></section></div>
            <div class="c4 stack sticky"><section class="p flat" id="tn-benchmark" hidden></section>
                <section class="p dark" id="tn-policy"></section>
                <section class="p flat"><div class="ph"><span class="pi">i</span><h2>工作方式</h2><span class="en">PROTOCOL</span></div>
                    <ol class="tn-proto"><li><span><b>范围</b>Qwen4 和 Flash 支持单卡或双卡，Bonsai 支持单卡。Qwen4 三、四卡均衡方案可同题实测分层。</span></li>
                        <li><span><b>快速实测</b>自动选一个候选，以两轮总耗时为目标。</span></li>
                        <li><span><b>完整试验</b>自选目标、候选和时间预算，先预览再运行。</span></li>
                        <li><span><b>应用</b>两份独立复测都达标且输出一致，才可手动切换。</span></li></ol></section></div>
        </div>`);
        nxObservatory.mount(root);
        root.addEventListener('click', event => {
            const b = event.target.closest('button');
            if (!b || b.disabled) return;
            const s = nx.state;
            if (b.dataset.tnAuto && b.getAttribute('aria-pressed') !== 'true') optimize(s, 'autonomy', b.dataset.tnAuto);
            if (b.dataset.tnKernel) optimize(s, 'kernels', b.dataset.tnKernel);
            if (b.id === 'tn-calibrate' && nxDeploy.clean(s)) nxDeploy.calibrate();
            if (b.id === 'tn-layout') runLayouts(s);
            if (b.hasAttribute('data-layout-pick') && layoutResult?.key === setupKey(s)) {
                const setup = layoutResult.runs[Number(b.dataset.layoutPick)];
                nx.confirm('预览' + setup.title, '用此方案重新核算部署。预览完成后可在部署页检查切点和显存，再决定是否启动。', '预览', () => {
                    if (layoutResult?.key !== setupKey(nx.state)) return;
                    nxDeploy.preview(setup.config);
                    location.hash = 'deploy';
                });
            }
            if (b.id === 'tn-handoff' || b.id === 'tn-restore') switchSetup(s, b.id === 'tn-restore');
            if (b.dataset.tnGoal) { form.goal = b.dataset.tnGoal; render(s); }
            if (b.dataset.tnRuns) { form.runs = Number(b.dataset.tnRuns); render(s); }
            if (b.id === 'tn-quick') quickRun(s);
            if (b.id === 'tn-last') root.querySelector('#tn-records').scrollIntoView({block:'start'});
            if (b.id === 'tn-plan' || b.id === 'tn-run') {
                if (nx.busy() || issue(s) || !checkFields()) return;
                const q = params(s);
                if (b.id === 'tn-plan') nx.act('trial_plan', q);
                else if (valid(s, q) && hasCandidate(s.trial_plan)) nx.act('trial', q);
            }
            if (b.id === 'tn-rollback') change(s, 'rollback');
            if (b.dataset.tnApply) change(s, 'activate', b.dataset.tnApply);
            if (b.dataset.tnDetail) detail(s.bunny.trials.find(t => String(t.trial) === b.dataset.tnDetail));
            if (b.id === 'tn-learning') {
                const {scope, demand} = s.bunny;
                nx.confirm(demand.enabled ? '关闭本地学习' : '启用本地学习', demand.enabled ? '清除当前部署的请求摘要，保留历史试验和已应用策略。' :
                    '从下次启动开始汇总当前部署的请求，用于安排试验顺序。', '确认', () => nx.act('learning', {scope, enabled:!demand.enabled}));
            }
        });
        root.addEventListener('change', event => {
            const t = event.target;
            if (t.id === 'tn-candidate') form.candidate = t.value;
            if (t.id === 'tn-search') form.search = t.value;
            if (t.id === 'tn-recheck') form.recheck = t.value;
            if (t.id === 'tn-seconds' && t.checkValidity()) form.seconds = t.valueAsNumber;
            if (t.id === 'tn-runs' && t.checkValidity()) form.runs = t.valueAsNumber;
            render(nx.state);
        });
    }
    function checkFields() {
        for (const id of ['tn-seconds', 'tn-runs']) {
            const n = root.querySelector('#' + id);
            if (!n.checkValidity()) { n.reportValidity(); return false; }
        }
        return true;
    }
    function change(s, action, id) {
        const p = s.bunny, t = p.trials.find(x => String(x.trial) === String(id));
        const activate = action === 'activate';
        if (locked(s) || (activate ? !canApply(t, p) || !sameGrant(t, s.config) || issue(s, 'apply') : !p.can_rollback)) return;
        const target = activate ? t.decision.challenger : p.previous?.profile;
        nx.confirm(activate ? '应用候选策略' : '撤回当前策略',
            `${profile(p.profile)} → ${profile(target)}。确认后请重新预览部署预算，再启动模型。`,
            activate ? '应用' : '撤回', () => nx.act(action, {scope:p.scope, expect:p.revision, ...(activate ? {trial:t.trial} : {})}));
    }

    function render(s) {
        if (!root || !s) return;
        if (handoff && !nx.busy() && handoff.key !== setupKey(s)) handoff = null;
        const running = live(s), hardware = hardwarePanel(s);
        advanced(s);
        root.querySelector('#tn-hardware').hidden = !hardware || !!running;
        write(root.querySelector('#tn-hardware'), hardware);
        nxObservatory.render(s);
        root.querySelector('#tn-setup').hidden = !!running;
        if (!running) write(root.querySelector('#tn-setup'), setup(s));
        root.querySelector('#tn-live').hidden = !running;
        write(root.querySelector('#tn-live'), running);
        const history = root.querySelector('#tn-records');
        history.hidden = !!s.capabilities.layout_trial && !!s.plan;
        if (!history.hidden) write(history, records(s));
        write(root.querySelector('#tn-policy'), policyPanel(s));
    }
    return {mount, render, firstQuick, quickRun, commands:s => !s ? [] : [
        {label:'硬件标定与自动调优', hint:'BUNNY', keys:'trial tune calibrate', run:() => { location.hash = 'tuning'; }},
    ]};
})();
nx.register('tuning', nxTuning);
