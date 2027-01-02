'use strict';

const nxTuning = (() => {
    const names = {auto:'自动选择', default:'默认分配', v2:'原生均衡', wide:'宽预填窗口', 'wide-cache':'宽窗与投影缓存',
        compact:'紧凑窗口', 'no-draft':'关闭草稿', primary:'仅用主卡', 'primary-cache':'主卡与投影缓存',
        'prefill-helper':'副卡辅助预填', 'prefill-aligned':'同窗口辅助预填',
        'codec-residency':'调整驻留', 'codec-representation':'调整布局', 'codec-joint':'联合分配'};
    const axes = {window:'窗口', cache:'面板', lookup:'查找', mtp:'MTP', sgemm:'SGEMM', batch:'合批', slice:'分片', codec:'专家驻留',
        kv:'历史精度', split:'分层', cpu_experts:'CPU 协助', stream_owner:'冷专家设备'};
    const values = {off:'关闭', on:'开启', auto:'自动', cost:'按实耗', adaptive:'自适应', f32:'FP32'};
    const reasons = {eligible:'两组独立复测均达标，测试回答一致。', output_changed:'候选改变了测试回答，保留原方案。',
        regressed:'有单项速度比低于 0.95×，保留原方案。', incomplete:'任务未完成，无法确认收益。', invalid_runs:'试验记录未通过核验。',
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
        panel.hidden = !o || !(s.plan || o.armed || o.selected);
        if (panel.hidden) return;
        const clean = nxDeploy.clean(s), busy = nx.busy(), stopped = s.service.status === 'stopped';
        const mode = o.armed ? o.mode : 'runtime';
        const next = [o.armed ? '已预约 · ' + autoNames[mode] : o.adaptive ? '自适应 MTP' : '跟随当前方案',
            o.selected ? '已选本机算子' : o.kernels && '可标定算子'].filter(Boolean).join(' / ');
        write('tn-advanced-status', next);
        const automatic = o.auto || o.armed;
        const table = o.kernels || o.selected;
        const stale = nxOpt.inventoryIssue(s);
        const enabled = !busy && clean && stopped && !stale;
        const task = s.task?.action === 'kernels' ? s.task : null;
        const deep = task?.result?.deep;
        const selection = o.choices ? `已记录 ${fmt.num(o.choices)} 项，标定用时 ${fmt.dec(o.elapsed_ms / 1000, 1)} 秒。` : '已读取本机选择表。';
        write('tn-advanced-body', html`
            <div>
                <div class="row between"><b>运行时调整</b><span class="lab">AUTO</span></div>
                <p class="note">${o.adaptive ? '当前方案根据实际接受情况调整草稿深度。' : '按当前方案和资源上限运行。'}
                    ${automatic ? '也可在本次 Studio 会话中预约一次实测，结果由你确认。' : table ? '' : '预览支持快速实测的方案后，可预约闲时调优。'}</p>
                ${automatic ? html`<div class="seg" role="group" aria-label="自动调优方式">
                    ${Object.entries(autoNames).map(([key,label]) => html`<button type="button" data-tn-auto="${key}"
                        aria-pressed="${mode === key}" ${attr('disabled',busy || !!stale || (key !== 'runtime' && (!clean || !o.auto || (key === 'reload' && !o.reload))))}>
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
            ${stale || o.message || !clean ? html`<p class="note">${stale || (!clean ? '请先预览新的部署设置。' : o.message)}</p>` : ''}`);
    }
    function optimize(s, action, mode) {
        const send = () => {
            const now = nx.state;
            if (!now || nxOpt.inventoryIssue(now) || nx.busy() || setupKey(now) !== setupKey(s) || now.bunny.revision !== s.bunny.revision ||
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
    const setupKey = nxDeploy.setupKey;
    function targetConfig(s, restore) {
        if (!s || nxOpt.inventoryIssue(s) || !idle(s) || !nxDeploy.clean(s) || multi(s) || !s.capabilities.server) return null;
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
        if (nxOpt.inventoryIssue(s)) return nxOpt.inventoryIssue(s);
        if (!caps.server) return '本机引擎需要启用 HTTP 服务。';
        if (!s.devices.length) return '未检测到显卡。请在部署页重新探测设备。';
        if (!nxDeploy.clean(s)) return '部署页有新的修改，预览预算后即可开始。';
        if (nxOpt.isIQ3XXS(s,c)) return 'IQ3 实验档使用单卡内置方案。预览后可标定本机算子。';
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
    const reports = s => s.bunny.trials.filter(t => sameGrant(t, s.config));
    const runningTrial = t => ['trial','layout_trial'].includes(t?.action) && t.status === 'running';
    function measuredCost(t) {
        const h = t?.holdouts;
        if (!h || h.failed_pairs || t.aborted || t.economy?.deferred || !fmt.finite(h.mean_saved_ms) ||
            t.decision.validation?.length !== 2 || !t.decision.validation.every(v => v.matched) ||
            ['invalid_runs','incomplete'].includes(t.decision.status)) return null;
        return h;
    }
    function savings(t) {
        const h = measuredCost(t);
        if (!h) return '';
        const ms = h.mean_saved_ms;
        return ms === 0 ? '复测用时持平' : `每组${ms > 0 ? '节省' : '多用'} ${fmt.dec(Math.abs(ms),1)} ms`;
    }
    function trialReason(t) {
        if (t.aborted === 'cancelled') return '试验已取消，保留原策略。';
        if (t.aborted === 'time') return '已用完时间预算，保留原策略。';
        if (t.aborted) return '试验已中止，保留原策略。';
        if (t.economy?.deferred) return '预计收益不足以抵消试验成本。';
        const d = t.decision;
        return reasons[d.status] || (d.validation?.length === 2 ? '独立复测未达标，保留原策略。' :
            d.challenger ? '候选在选拔中领先，尚未完成两份独立复测。' : '本轮没有候选稳定胜出，保留原方案。');
    }
    function summary(s) {
        const status = (title, detail, tone = 'muted') => ({title, detail:demo() ? '模拟 · ' + detail : detail, tone});
        if (!s?.bunny) return status('等待连接', '连接本机引擎后查看调优状态');
        const {task, optimization:o, bunny:p} = s;
        if (runningTrial(task)) return status(task.action === 'layout_trial' ? '分层实测中' : '正在实测', '可查看进度或取消，原策略保留', 'busy');
        if (o?.armed) return status('已预约实测', autoNames[o.mode] + ' · 仅本次会话有效', 'busy');
        if (!nxDeploy.clean(s)) return status('待预览', '部署设置有变化，请先预览新预算');
        if (nxOpt.isIQ3XXS(s) && o?.kernels) return o.selected ?
            status('已选本机算子', 'IQ3 · 启动服务时生效', 'ok') :
            status('可标定算子', 'IQ3 · 比较专家权重布局和超连接计算');
        if (!s.plan && task?.status === 'done' && ['activate','rollback'].includes(task.action))
            return status(task.action === 'activate' ? '已应用策略' : '已撤回策略', '重新预览部署预算，再启动服务', 'ok');
        if (s.plan && s.capabilities.layout_trial) {
            if (!idle(s)) return status('分层实测', '卸载模型或停止服务后可对照不同分层');
            return nxDeploy.measured(s.hardware, s.config) ? status('可对照分层', '用相同题目比较不同显卡分工', 'ok') :
                status('待标定', '先测量所选显卡，再对照分层');
        }
        const list = reports(s), pending = list.find(t => canApply(t,p));
        if (pending) return status('待手动应用', (savings(pending) || '两组复测达标') + ' · 查看候选方案', 'busy');
        if (p.trial) return status('已应用策略', savings(list.find(t => t.trial === p.trial)) ||
            (p.can_rollback ? '已采用本机方案，可在调优页撤回' : '已采用本机方案'), 'ok');
        const last = list[0];
        if (last && last.baseline.revision === p.revision && !qualified(last)) {
            const [result,tone] = outcome(last,p);
            return status('上次实测 · ' + result, trialReason(last), tone);
        }
        if (quickSetup(s)) return status('可快速实测', quickLimit(s.capabilities.quick) + ' · 手动应用', 'ok');
        if (!issue(s)) return status('可完整试验', '自选目标和时间，先预览再实测', 'ok');
        if (targetConfig(s,false)) return status('待确认基线', '按现有资源与精度预览可调方案');
        if (!idle(s)) return status(o?.adaptive ? '运行时自适应' : '服务占用中', o?.auto ? '可预约卸载后实测' : '实测前先卸载模型或停止服务');
        return status(s.plan ? '暂不可测' : '待部署', issue(s).split('。')[0]);
    }
    const calibrationSource = t => ({
        cache:'复用本机标定', probe:'试验时实测' + (fmt.finite(t.probe_ms) ? ' · ' + fmt.num(t.probe_ms) + ' ms' : ''),
        fallback:'未使用标定数据'
    })[t.calibration_source];
    function quickSetup(s) {
        if (nxOpt.inventoryIssue(s) || !s.capabilities.quick || nxOpt.isIQ3XXS(s)) return null;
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
    const locked = s => !!nxOpt.inventoryIssue(s) || nx.busy() || !idle(s) || !nxDeploy.clean(s) || multi(s) || !s.bunny.scope || !s.capabilities.server;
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
        const blocked = !!nxOpt.inventoryIssue(s) || !idle(s) || !nxDeploy.clean(s) || nx.busy();
        const hint = nxOpt.inventoryIssue(s) || (!idle(s) ? '先卸载模型或停止服务。' : !nxDeploy.clean(s) ? '请先预览部署页的新设置。' :
            !measured ? '请先在下方标定所选显卡。' : '依次加载均衡分层、可用的新切点和能独立容纳整模的主卡。每组预热后审查两份相同代码。');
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
        const key = setupKey(s);
        nx.confirm('开始分层实测', '依次对照均衡、标定或手选、可用的社区候选及主卡独立方案。最多启动 4 个临时服务，逐个加载并卸载。期间请暂停其它 GPU 任务。',
            '开始实测', () => {
                const now = nx.state;
                if (!now || nxOpt.inventoryIssue(now) || key !== setupKey(now) || nx.busy() || !idle(now) ||
                    !nxDeploy.clean(now) || !nxDeploy.measured(now.hardware, now.config))
                    return nx.notice('部署或标定状态已变化，请重新确认分层实测。');
                nx.act('layout_trial', {config:now.config}, t => {
                    if (t.status === 'done') layoutResult = {key, runs:t.result.runs};
                });
            });
    }
    function budget(s) {
        if (!s.plan || !nxDeploy.clean(s)) return '';
        const c = s.config, adaptive = c.kv_format === 'adaptive', fast = nxOpt.mixed(c);
        const cards = c.gpus.map(g => 'GPU ' + g.gpu + ' · ' + fmt.mibGiB(g.vram_mib) + ' GiB').join(' / ');
        return html`<dl class="tn-budget">
                <div><dt>显存上限</dt><dd>${cards}</dd></div>
                <div><dt>主机上限</dt><dd>${c.cores} 核 · ${fmt.mibGiB(c.ram_mib)} GiB</dd></div>
                <div><dt>计算 / 历史精度</dt><dd>${nxOpt.tier(s.plan.matmul)} / ${adaptive ? '自适应 KV' : 'FP32'}</dd></div>
            </dl>
            ${fast || adaptive ? html`<p class="note">${fast ? 'Boost 改变计算精度。' : ''}${adaptive ? '自适应 KV 允许压缩历史以节省显存。' : ''}这些设置可能改变其他问题的回答。</p>` : ''}`;
    }
    function setup(s) {
        if (s.plan && s.capabilities.layout_trial) return layoutSetup(s);
        if (nxOpt.isIQ3XXS(s) && s.optimization?.kernels) {
            const clean = nxDeploy.clean(s), stopped = s.service.status === 'stopped';
            const hint = !clean ? '请先预览新的部署设置。' : !stopped ? '停止服务后可进行标定。' :
                '使用本机权重片段，逐位核对结果。下次启动时按实测选择。';
            return html`<div class="ph"><span class="pi">01</span><h2>本机算子</h2><span class="en">IQ3</span>
                <div class="tools"><a class="b sm ghost" href="#deploy">调整部署 ${ic('arrow')}</a></div></div>
                <div class="tn-lead"><h3>优化短批量验证</h3>
                    <p>每次验证 2 个或 3 个词元，比较超连接算子、专家和输入投影的权重布局。${hint}</p></div>
                ${budget(s)}
                <div class="row"><button class="b pri" data-tn-kernel="quick" ${attr('disabled',nx.busy() || !clean || !stopped)}>
                    快速标定</button><button class="b" id="tn-book">查看算子设置</button></div>`;
        }
        const problem = issue(s), q = params(s), ok = !problem && valid(s, q);
        const p = s.bunny, plan = s.trial_plan;
        const goals = s.capabilities.trial_goals || Object.keys(goalNames);
        const profiles = profilesFor(s);
        const busy = nx.busy();
        const quick = s.capabilities.quick, reason = quick && !quickSetup(s) && issue(s, 'quick');
        const recent = reports(s).find(t => t.trial === s.task?.result?.trial || canApply(t,p));
        const offer = targetConfig(s, false), restore = targetConfig(s, true);
        const manage = !idle(s) && !multi(s) && nxDeploy.clean(s);
        const ready = quick && !reason, o = s.optimization;
        const intro = html`<div class="ph"><span class="pi">01</span><h2>自动调优${demo() ? ' · 模拟' : ''}</h2><span class="en">AUTO TUNE</span>
                <div class="tools"><a class="b sm ghost" href="#deploy">${recent ? '继续部署' : '调整部署'} ${ic('arrow')}</a></div></div>
            <div class="tn-lead">
                <h3>${ready ? '测一测，首问和追问能省多久' : problem ? '准备本机对照试验' : '选择要优化的指标'}</h3>
                <p>${ready ? '自动选一个候选，让它与基线方案回答同一组问题。' : '对照不同方案的首字等待、长文处理和生成速度。'}两组复测都达标且回答一致，才可手动应用。</p>
            </div>
            ${restore ? html`<div class="ban">${ic('settings')}<div>按调优基线核算。原手动配置保留在本页。</div>
                <button class="b sm" id="tn-restore" ${attr('disabled', nx.busy())}>恢复原部署</button></div>` : ''}
            ${problem ? html`<div class="ban" data-tone="${offer ? 'muted' : 'warn'}">${ic(offer ? 'settings' : 'alert')}<div>${problem}</div>
                ${offer ? html`<button class="b sm" id="tn-handoff" ${attr('disabled', nx.busy())}>预览调优基线</button>` :
                    manage ? html`<a class="b sm pri" href="#runtime">管理服务</a>` : html`<a class="b sm pri" href="#deploy">前往部署</a>`}</div>` : ''}
            ${!problem || ready || manage ? budget(s) : ''}
            ${quick ? html`<div class="row tn-actions">
                <button class="b ${!ready || recent ? '' : 'pri'}" id="tn-quick" type="button" ${attr('disabled', busy || reason)}>
                    ${ic('play')} ${offer ? '按基线快速实测' : '快速实测'}</button>
                <span class="small muted">${quickLimit(quick)}</span>
                ${recent ? html`<button class="b sm pri" id="tn-last" data-report="${recent.trial}">${outcome(recent,p)[0]} · 查看结果 ↓</button>` : ''}
            </div>
            ${reason && reason !== problem ? html`<p class="note">${reason}</p>` : ''}` : ''}
            ${ready ? html`<p class="note">${demo() ? '模拟流程，不调用本机显卡。' : '会加载模型，占用所选显卡和主机内存，请暂停其他显卡任务。'}可随时取消，原策略保留。</p>` : ''}
            ${o?.armed || (o?.auto && nxDeploy.clean(s) && !nxOpt.isIQ3XXS(s)) ? html`<div class="row between tn-book">
                <span class="small">${o.armed ? '已预约 · ' + autoNames[o.mode] : '现在不方便？可预约本次会话内实测一次。'}</span>
                <button class="b sm" type="button" id="tn-book">${o.armed ? '查看或取消预约' : '预约实测'}</button>
            </div>` : ''}`;
        if (problem) return intro;
        return html`${intro}
            <details id="tn-full" class="fold" ${attr('open', !ready || $('tn-full')?.open)}>
            <summary>完整试验<span>自选目标、候选和时间预算</span></summary>
            <div class="row between" style="margin-bottom:8px"><span class="lab">优化目标</span><span class="small muted">${{balanced:'首响应、预填与解码速度比的几何平均', complete:'首问到追问完成的总耗时',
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
                </dl>${plan.economy?.deferred ? html`<p class="note warn">按当前用量，预计收益不足以抵消试验耗时，已暂缓。用量增加后可重新预览。</p>` : ''}` : ''}
            <div class="plan-actions">
                <button type="button" class="b ${ok || (quick && !reason) ? '' : 'pri'}" id="tn-plan" ${attr('disabled', busy)}>${ic('settings')} 预览试验</button>
                <button type="button" class="b ${ok ? 'pri' : ''}" id="tn-run" ${attr('disabled', busy || !ok || !hasCandidate(plan))}>${ic('play')} 开始试验</button>
            </div>
            <p class="note">${ok ? '计时包含装载与复测。试验结束后手动应用合格候选。' : '先预览，点击「开始试验」后才会加载模型。'}</p></details>`;
    }

    const hasCandidate = plan => !plan?.economy?.deferred && plan?.screening_order?.length >= 2;
    function live(s) {
        const t = s.task;
        if (!runningTrial(t)) return '';
        return html`<div class="ph"><span class="pi">RUN</span><h2>${t.quick ? '快速实测中' : '试验进行中'}</h2><span class="en">LIVE</span>
                <div class="tools"><button class="b sm dan" data-cancel-task="${t.id}">取消试验</button></div></div>
            ${t.quick && s.capabilities.quick ? html`<p class="note">${quickLimit(s.capabilities.quick)}。取消后保留原策略。</p>` : ''}
            <ol class="tn-events">${(t.events || []).slice(-8).map(e => html`<li>${e.message}</li>`)}</ol>`;
    }

    // The ledger averages repeated runs within each question before summing both holdouts.
    function comparison(t) {
        const h = measuredCost(t);
        if (!h) return '';
        const a = h.baseline, b = h.candidate, n = h.tasks;
        const full = n > 0 && a?.task_ms > 0 && b?.task_ms > 0;
        const worst = full && Math.max(a.task_ms, b.task_ms);
        const line = (label, row, cls) => html`<div class="tn-meter">
            <span>${label}</span><div class="bar tall ticks"><i class="${cls}" style="width:${fmt.pct(row.task_ms,worst)}%"></i></div>
            <span class="mono">${fmt.dec(row.task_ms/n,1)} ms</span></div>`;
        const base = t.runs.find(r => r.profile === t.baseline.profile);
        const next = t.runs.find(r => r.profile === t.decision.challenger);
        const kv = r => ({f32:'FP32',mixed:'混合精度',adaptive:'自适应'})[r.kv_format] || r.kv_format;
        const pair = (x,y) => x === y ? x : x + ' → ' + y;
        const facts = [
            base?.matmul && next?.matmul && '计算 ' + pair(base.matmul, next.matmul),
            base?.kv_format && next?.kv_format && '历史 ' + pair(kv(base), kv(next)),
            fmt.finite(base?.kv_bytes) && fmt.finite(next?.kv_bytes) && 'KV 容量 ' + pair(fmt.mem(base.kv_bytes), fmt.mem(next.kv_bytes)),
            full && fmt.finite(a.expert_decode_bytes) && fmt.finite(b.expert_decode_bytes) &&
                '每组解码搬运 ' + pair(fmt.mem(a.expert_decode_bytes/n),fmt.mem(b.expert_decode_bytes/n))
        ].filter(Boolean);
        return html`<div class="tn-compare">
            <div class="row between"><strong>${savings(t)}</strong><span class="small muted">两组复测均值 · 不含加载</span></div>
            ${full ? html`${line('基线',a,'')}${line('候选',b,'acc')}` : ''}
            ${facts.length ? html`<div class="small muted">${facts.join(' · ')}</div>` : ''}
            ${t.fp32_control_unavailable ? html`<div class="small warn">本次没有可用的 FP32 历史对照。</div>` : ''}
            ${qualified(t) && h.trial_payback_hot_tasks ? html`<div class="small">模型保持加载，按相同负载估算，约 ${fmt.num(h.trial_payback_hot_tasks)} 组对话可抵消本次试验耗时。</div>` : ''}
        </div>`;
    }
    function records(s) {
        const p = s.bunny, list = reports(s);
        return html`<div class="ph"><span class="pi">02</span><h2>试验记录${demo() ? ' · 模拟' : ''}</h2><span class="en">FIELD REPORTS</span>
                <div class="tools"><span class="lab">${list.length} 份</span></div></div>
            ${list.length ? list.slice(0, 12).map((t,i) => {
                const [label, tone] = outcome(t, p), d = t.decision;
                const names = Object.keys(d.screening || {});
                const cand = d.challenger || (names.length === 1 && names[0]);
                const apply = canApply(t,p), block = apply && issue(s,'apply');
                return html`<div class="trial" id="tn-report-${t.trial}"><div class="row between">
                        <div class="row"><span class="tag" data-tone="${tone}">${label}</span><b>${goalNames[t.goal] || t.goal}</b>
                            <span class="small muted">${cand ? profile(t.baseline.profile) + ' → ' + profile(cand) : names.length ? names.length + ' 个候选' : '无候选'}</span></div>
                        <div class="row"><span class="lab">${t.started_unix ? new Date(t.started_unix * 1000).toLocaleString() : ''}</span>
                            <button class="b sm ghost" data-tn-detail="${t.trial}">详情</button>
                            ${apply ? html`<button class="b sm pri" data-tn-apply="${t.trial}" ${attr('disabled', nx.busy() || block)}>应用</button>` : ''}</div></div>
                    ${!i || apply || p.trial === t.trial ? comparison(t) : savings(t)}
                    <div class="row small muted">${slots(t.max_runs, t.runs?.length || 0)}<span>${t.runs?.length || 0} / ${t.max_runs} 次 · ${fmt.dec(t.elapsed, 1)} / ${t.seconds} 秒${fmt.finite(t.load_ms) ? ' · 其中加载 ' + t.loads + ' 次，共 ' + fmt.sec(t.load_ms) + ' 秒' : ''}</span></div>
                    <div class="small">${trialReason(t)}</div>
                    ${block ? html`<div class="small warn">${block}</div>` : ''}
                </div>`;
            }) : html`<p class="note">这份配置还没有试验记录。完成复测后，可在这里对照用时、核对回答是否一致。</p>`}`;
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
            ${comparison(t)}
            <dl class="kv" style="margin-top:14px"><dt>选拔基线</dt><dd>${profile(t.baseline?.profile)}${measured(t.baseline?.profile)}</dd>
                <dt>选拔候选</dt><dd>${profile(candidate)}${measured(candidate)}</dd>
                ${source ? html`<dt>硬件标定</dt><dd>${source}</dd>` : ''}
                <dt>运行</dt><dd>${t.runs?.length || 0} / ${t.max_runs} 次 · ${fmt.dec(t.elapsed, 1)} / ${t.seconds} 秒</dd>
                <dt>策略版本</dt><dd>REV ${t.baseline?.revision}${p.trial === t.trial ? '（已应用）' : t.baseline?.revision !== p.revision ? '（基于旧版本，需重新试验）' : ''}</dd></dl>
            ${screen.length ? html`<div class="divider"></div><div class="lab" style="margin-bottom:8px">选拔记录</div>
                <table class="tbl"><thead><tr><th>候选</th><th class="r">速度比</th><th>判定</th></tr></thead><tbody>
                ${screen.map(([n, r]) => html`<tr><td class="t" style="white-space:normal;overflow-wrap:anywhere">${profile(n)}</td><td class="r">${fmt.finite(r.score) ? fmt.dec(r.score, 3) + '×' : '—'}</td>
                    <td class="t">${r.failures ? '未完成' : r.matched === false ? '回答变化' : r.regression ? '单项退化' :
                        n === d.challenger && d.validation?.length ? '进入复测' : r.score > 1 ? '选拔领先' : '未超过基线'}</td></tr>`)}</tbody></table>` : ''}
            ${d.validation?.length ? html`<div class="lab" style="margin:14px 0 8px">独立复测 · 速度比越高越好</div>
                ${d.validation.map((v, i) => html`<div class="row between small"><span>第 ${i+1} 组</span>
                    <span class="mono">${fmt.finite(v.score) && !v.failures ? fmt.dec(v.score, 3) + '×' : '—'} · ${v.failures ? '未完成' : v.matched ? '输出一致' : '输出不同'}</span></div>
                    <div class="small muted">${['ttft','prefill','decode'].filter(k => fmt.finite(v.ratios?.[k]))
                        .map(k => goalNames[k] + ' ' + fmt.dec(v.ratios[k],3) + '×').join(' · ')}</div>`)}` : ''}
            <p class="note">两组独立复测的目标速度比均须达到 1.03×，各项不得低于 0.95×，且输出一致。</p>`});
    }

    function mount(node) {
        root = node;
        root.innerHTML = esc(html`<div class="g">
            <div class="c8 stack">
                <section class="p" id="tn-live" hidden></section>
                <section class="p" id="tn-setup"></section>
                <details class="p flat fold" id="tn-advanced" hidden>
                    <summary>本机算子与运行时调整<span id="tn-advanced-status"></span></summary>
                    <div id="tn-advanced-body"></div>
                </details>
                <section class="p" id="tn-records"></section>
                <section class="p flat" id="tn-hardware" hidden></section>
            </div>
            <div class="c4 stack">
                <section class="p dark" id="tn-policy"></section>
                <section class="p flat" id="tn-protocol"><div class="ph"><span class="pi">i</span><h2>如何切换方案</h2><span class="en">PROTOCOL</span></div>
                    <ol class="tn-proto"><li><span><b>准备</b>预览部署预算，卸载模型或停止服务。</span></li>
                        <li><span><b>应用</b>在试验记录中选择达标方案，点「应用」确认。未确认时沿用原策略。</span></li>
                        <li><span><b>撤回</b>卸载或停服后，在「当前策略」中恢复上一版。</span></li>
                        <li><span><b>生效</b>应用或撤回后，停止仍在运行的旧服务，重新预览预算再启动。</span></li></ol></section>
                <section class="p flat" id="tn-benchmark" hidden></section>
            </div>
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
                    nxQuick.show('pro');
                });
            }
            if (b.id === 'tn-handoff' || b.id === 'tn-restore') switchSetup(s, b.id === 'tn-restore');
            if (b.dataset.tnGoal) { form.goal = b.dataset.tnGoal; render(s); }
            if (b.dataset.tnRuns) { form.runs = Number(b.dataset.tnRuns); render(s); }
            if (b.id === 'tn-quick') quickRun(s);
            if (b.id === 'tn-last') $('tn-report-' + b.dataset.report)?.scrollIntoView({block:'start'});
            if (b.id === 'tn-book') {
                const panel = $('tn-advanced');
                panel.open = true;
                panel.scrollIntoView({block:'start'});
                panel.querySelector('summary').focus({preventScroll:true});
            }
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
                    '从下次启动开始汇总当前部署的请求，用于安排试验顺序。', '确认', () => {
                        if (nxOpt.inventoryIssue(nx.state)) return nx.notice(nxOpt.inventoryIssue(nx.state));
                        nx.act('learning', {scope, enabled:!demand.enabled});
                    });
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
            `${profile(p.profile)} → ${profile(target)}。` + (activate ? '可在「当前策略」撤回。' : '') +
            '确认后请停止仍在运行的旧服务，重新预览部署预算，再启动模型。',
            activate ? '应用' : '撤回', () => {
                if (!nx.state || nxOpt.inventoryIssue(nx.state) || setupKey(nx.state) !== setupKey(s))
                    return nx.notice('部署已变化，请核对后再试。');
                nx.act(action, {scope:p.scope, expect:p.revision, ...(activate ? {trial:t.trial} : {})});
            });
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
        history.hidden = !!s.plan && (s.capabilities.layout_trial || nxOpt.isIQ3XXS(s));
        $('tn-protocol').hidden = history.hidden;
        if (!history.hidden) write(history, records(s));
        write(root.querySelector('#tn-policy'), policyPanel(s));
    }
    return {mount, render, summary, firstQuick, quickRun, commands:s => !s ? [] : [
        {label:'硬件标定与自动调优', hint:'BUNNY', keys:'trial tune calibrate', run:() => { location.hash = 'tuning'; }},
    ]};
})();
nx.register('tuning', nxTuning);
