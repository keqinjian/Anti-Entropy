'use strict';

nx.register('tuning', (() => {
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
        return k === 'stream_owner' ? `冷专家走第 ${v} 张卡` : (axes[k] || k) + ' ' + (values[v] || v);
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
    let root, form = {goal:null, candidate:'auto', seconds:300, runs:null, search:'active', recheck:'paired'};

    function issue(s, mode = 'full') {
        const c = s.config, caps = s.capabilities, p = s.bunny;
        if (!caps.server) return '本机引擎需要启用 HTTP 服务。';
        if (!s.devices.length) return '未检测到显卡。请在部署页重新探测设备。';
        if (!['unloaded','stopped'].includes(s.service.status)) return '试验需要独占显卡：卸载模型或停止服务后即可开始。';
        if (!nxDeploy.clean(s)) return '部署页有新的修改，预览预算后即可开始。';
        if (!c.weights) return '请先在部署页选择模型、显卡和上限。';
        if (!c.gpus.length || c.gpus.length > 2) return '自动调优支持一张或两张显卡。';
        if (!s.plan || !p.scope) {
            if (s.task?.action === 'plan' && s.task.status === 'error') return '部署预览未通过。' + s.task.message;
            if (s.task?.status === 'done' && ['activate', 'rollback'].includes(s.task.action))
                return (s.task.action === 'activate' ? '已应用候选策略。' : '已撤回策略。') + '请重新预览部署预算，再启动服务。';
            return '请先预览部署预算。';
        }
        if (c.kv_format === 'adaptive' && !caps.bunny_v2) return '这份部署无法用自适应 KV 调优，请改为 FP32 后重新预览。';
        if (!caps.bunny) return '引擎未提供这份部署的调优选项。';
        // Applying an existing report does not schedule another set of prompts.
        if (mode === 'apply') return '';
        if (c.max_tokens < 2) return '每轮回答至少需要 2 个 token，请调整输出上限。';
        if (mode === 'quick') {
            if (!caps.quick || !caps.bunny_v2) return '快速实测需要 Bunny v2。';
            if (c.cores < 2) return '快速实测至少需要两个物理核。';
            if (!p.trial && (c.goal !== 'balanced' || (c.kv_format || 'f32') !== 'f32'))
                return '首次快速实测需要均衡目标和 FP32 历史精度。保留现有设置可用完整试验。';
            if (c.context < caps.quick_min_context) return `快速实测至少需要 ${fmt.num(caps.quick_min_context)} token 上下文。`;
        } else if (c.context < caps.trial_min_context) return `完整试验至少需要 ${fmt.num(caps.trial_min_context)} token 上下文。`;
        return '';
    }

    const quickLimit = q => `${q.seconds} 秒上限 · 最多 ${q.max_runs} 次`;
    function quickRun(s) {
        if (nx.busy() || issue(s, 'quick')) return;
        const {config, bunny, capabilities} = s;
        nx.confirm('快速实测', `将按当前预算在本机加载模型，比较首问和追问的总耗时。${quickLimit(capabilities.quick)}。可随时取消，达标后由你决定是否应用。`,
            '开始实测', () => {
                const now = nx.state;
                if (!now || nx.busy()) return;
                if (bunny.scope !== now.bunny.scope || bunny.revision !== now.bunny.revision ||
                    nxDeploy.key(config) !== nxDeploy.key(now.config) || issue(now, 'quick'))
                    return nx.notice('部署或策略已变化，请核对后重新选择快速实测。');
                nx.act('trial', {config, quick:true});
            });
    }
    function params(s) {
        const v2 = s.capabilities.bunny_v2;
        const goals = s.capabilities.trial_goals || Object.keys(goalNames);
        const goal = goals.includes(form.goal) ? form.goal : goals[0];
        const runs = form.runs ?? (v2 ? 12 : 6);
        const search = v2 && form.candidate === 'auto' ? form.search : null;
        return {config:s.config, goal, candidate:form.candidate, seconds:form.seconds, max_runs:runs, horizon:null, load_span:null,
            search, recheck:!!search && runs >= 8 && form.recheck === 'paired'};
    }
    function valid(s, q) {
        const plan = s.trial_plan;
        return Boolean(plan && !plan.quick && nxDeploy.key(plan.config) === nxDeploy.key(s.config) && sameGrant(plan, s.config) && plan.goal === q.goal &&
            plan.seconds === q.seconds && plan.max_runs === q.max_runs && (plan.search || null) === q.search && !!plan.recheck === q.recheck &&
            (plan.candidate || 'auto') === q.candidate && plan.baseline?.revision === s.bunny.revision);
    }

    function policyPanel(s) {
        const p = s.bunny, idle = ['unloaded','stopped'].includes(s.service.status);
        const lock = nx.busy() || !idle || !nxDeploy.clean(s) || !p.scope || !s.capabilities.server;
        const d = p.demand;
        return html`<span class="deco-word" aria-hidden="true">19C</span><div class="ph"><span class="pi">POL</span><h2>当前策略</h2><span class="en">POLICY</span>
                <div class="tools"><span class="plate">P-B19C</span></div></div>
            <div class="policy-core"><div class="rev"><small>REVISION</small>${p.scope ? String(p.revision).padStart(2, '0') : '--'}</div>
                <div><div class="lab">${nxDeploy.clean(s) ? '部署策略' : '上次部署策略'}</div>
                    <div style="font:700 19px/1.25 var(--f-disp);margin-top:6px">${p.scope ? profile(p.profile) : '等待确认部署预算'}</div></div></div>
            <div class="divider"></div>
            ${p.can_rollback ? html`<button class="b wide" id="tn-rollback" ${attr('disabled', lock)}>撤回到 ${profile(p.previous?.profile)}</button>` :
                html`<p class="small muted">${p.scope ? '每一次应用都留有退路，随时一键撤回。试验目标与部署设置各自独立。' : '预算就绪后，用本机模型实跑两种策略，让数据说话。'}</p>`}
            ${s.service.restart_required ? html`<p class="note warn">新策略已就位，停止旧进程后重新启动即可生效。</p>` : ''}
            ${s.capabilities.bunny_v2 && p.scope && d ? html`<details class="fold" style="margin-top:12px"><summary>本地学习 · ${d.enabled ? '已保存 ' + fmt.num(d.requests) + ' 次请求' : '已关闭'}</summary>
                ${d.requests ? html`<dl class="kv"><dt>追问占比</dt><dd>${fmt.dec(100 * d.follow_fraction, 0)}%</dd><dt>平均新增</dt><dd>${fmt.num(d.mean_fresh)} token</dd>
                    <dt>平均生成</dt><dd>${fmt.num(d.mean_steps)} 步</dd><dt>解码</dt><dd>${fmt.dec(d.decode_tps, 1)} tok/s</dd></dl>` : ''}
                <p class="note">只记分类计数与耗时，对话内容一字不存。停止服务后可切换。</p>
                <button class="b sm" id="tn-learning" style="margin-top:8px" ${attr('disabled', nx.busy() || s.service.status !== 'stopped')}>${d.enabled ? '关闭并清除摘要' : '启用本地学习'}</button></details>` : ''}`;
    }

    function slots(runs, used) {
        return html`<div class="slots" aria-hidden="true">${Array.from({length:16}, (_, i) => {
            const role = used != null ? (i < used ? 'used' : '') : i < 2 ? 'screen' : runs >= 6 && i < 6 ? 'hold' : 'extra';
            return html`<i class="${i < runs ? role : 'off'}"></i>`;
        })}</div>`;
    }

    function setup(s, problem, q, ok) {
        const v2 = s.capabilities.bunny_v2, p = s.bunny, plan = s.trial_plan;
        const goals = s.capabilities.trial_goals || Object.keys(goalNames);
        const pool = s.config.gpus.length === 2 ? s.capabilities.dual_profiles : s.capabilities.single_profiles;
        const profiles = !s.plan || !s.capabilities.bunny || (v2 && !s.capabilities.bunny_named) ? [] : (pool || s.capabilities.profiles || []).filter(x => x !== p.profile);
        const running = s.task?.action === 'trial' && s.task.status === 'running';
        const lock = nx.busy() || !!problem;
        const quick = v2 && s.capabilities.quick, reason = quick && issue(s, 'quick');
        const recent = s.task?.quick && p.trials.find(t => t.trial === s.task.result?.trial && sameGrant(t, s.config));
        return html`<div class="ph"><span class="pi">01</span><h2>实机对照试验</h2><span class="en">CALIBRATION RUN</span>
                <div class="tools"><a class="b sm ghost" href="#deploy">调整部署 ${ic('arrow')}</a></div></div>
            ${quick && !running ? html`<div class="row between">
                <button class="b ${reason || ok ? '' : 'pri'}" id="tn-quick" type="button" ${attr('disabled', nx.busy() || reason)}>
                    ${ic('play')} 快速实测 · ${quickLimit(quick)}</button>
                ${recent && !reason ? html`<button class="b sm" id="tn-last">${outcome(recent, p)[0]} · 查看本次实测 ↓</button>` :
                    html`<span class="small muted">${reason && reason !== problem ? reason : '对比两轮总耗时 · 达标后手动应用'}</span>`}
            </div><div class="divider"></div>` : ''}
            ${problem && !running ? html`<div class="ban" data-tone="warn">${ic('alert')}<div>${problem}</div>
                ${!['unloaded','stopped'].includes(s.service.status) ? html`<a class="b sm" href="#runtime">管理服务</a>` : html`<a class="b sm" href="#deploy">前往部署</a>`}</div>` : ''}
            <div class="row between" style="margin-bottom:8px"><span class="lab">完整试验 · 优化目标</span><span class="small muted">${{balanced:'首响应、预填与解码速度比的几何平均', complete:'首问到追问完成的总耗时',
                ttft:'优先缩短首响应', prefill:'优先加快新增上下文处理', decode:'优先提高每秒输出'}[q.goal] || ''}</span></div>
            <div class="seg">${goals.map(g => html`<button type="button" data-tn-goal="${g}" aria-pressed="${q.goal === g}" ${attr('disabled', running)}>${goalNames[g] || g}</button>`)}</div>
            <div class="fields" style="margin-top:14px">
                <label class="f"><span>候选</span><select id="tn-candidate" ${attr('disabled', running)}>${['auto', ...profiles].map(n => html`<option value="${n}" ${attr('selected', n === q.candidate)}>${profile(n)}</option>`)}</select></label>
                <label class="f"><span>时间上限 · 秒</span><input type="number" id="tn-seconds" min="10" max="1800" required value="${q.seconds}" ${attr('disabled', running)}></label>
                <label class="f"><span>最多运行次数</span><input type="number" id="tn-runs" min="2" max="16" required value="${q.max_runs}" ${attr('disabled', running)}></label>
                ${q.search ? html`<label class="f"><span>试验顺序</span><select id="tn-search" ${attr('disabled', running)}>
                    <option value="active" ${attr('selected', form.search === 'active')}>主动选择 · 适时停止</option>
                    <option value="fixed" ${attr('selected', form.search === 'fixed')}>固定顺序 · 每次重载</option></select></label>` : ''}
                ${q.search && q.max_runs >= 8 ? html`<label class="f"><span>留出验证</span><select id="tn-recheck" ${attr('disabled', running)}>
                    <option value="paired" ${attr('selected', form.recheck === 'paired')}>临界时换序复核</option>
                    <option value="once" ${attr('selected', form.recheck === 'once')}>每份只测一组</option></select></label>` : ''}
            </div>
            <div class="row between" style="margin:14px 0 6px"><span class="lab">次数分配 · 选拔 / 留出 / 余量</span>
                <div class="chips">${[2, 6, 12, 16].map(n => html`<button type="button" data-tn-runs="${n}" aria-pressed="${q.max_runs === n}" ${attr('disabled', running)}>${n} 次</button>`)}</div></div>
            ${slots(q.max_runs)}
            <p class="note">${q.max_runs < 6 ? '快速选拔：摸清候选的潜力。6 次起进入留出复测，才具备切换资格。' : '前 2 次选拔候选，随后两份留出任务独立复测，余量用于换序复核。'}</p>
            ${ok ? html`<div class="divider"></div><dl class="kv">
                <dt>候选数</dt><dd>${Math.max(0, (plan.screening_order?.length || 1) - 1)}</dd>
                ${(plan.screening_order || []).slice(0, 6).map((n, i) => html`<dt class="faint">${i ? '候选 ' + i : '基线'}</dt><dd>${profile(n)}${plan.plans?.[n]?.vram_bytes ? ' · ' + fmt.gib(plan.plans[n].vram_bytes) + ' GiB' : ''}</dd>`)}
                </dl>${plan.economy?.deferred ? html`<p class="note warn">按当前用量，收益还覆盖不了试验成本，已自动暂缓，等用量上来再出手。</p>` : ''}` : ''}
            <div class="plan-actions">
                <button type="button" class="b ${ok || (quick && !reason) ? '' : 'pri'}" id="tn-plan" ${attr('disabled', lock || running)}>${ic('settings')} 预览试验</button>
                <button type="button" class="b ${ok ? 'pri' : ''}" id="tn-run" ${attr('disabled', lock || running || !ok || plan?.economy?.deferred || (plan?.screening_order?.length || 0) < 2)}>${ic('play')} 开始试验</button>
            </div>
            <p class="note">${running ? '试验进行中。随时可在顶部叫停，原方案原样保留。' : ok ? '计时覆盖装载与复测，结果出炉后由你拍板。' : '先离线核算容量，再上本机显卡实跑对照。'}</p>`;
    }

    function live(s) {
        const t = s.task;
        if (t?.action !== 'trial' || t.status !== 'running') return '';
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
            }) : html`<div class="empty">${ic('tuning')}第一份试验报告，等你来写。预算就绪后即可开跑。</div>`}`;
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
        const screen = Object.entries(d.screening || {});
        const candidate = d.challenger || (screen.length === 1 ? screen[0][0] : null);
        const measured = name => runLine(t.runs?.find(r => r.case === 0 && r.profile === name));
        nx.modal({title:'试验详情', sec:'REPORT · ' + String(t.trial).slice(-6), wide:true, body:html`
            <div class="row"><span class="tag" data-tone="${outcome(t, p)[1]}">${outcome(t, p)[0]}</span><b>${goalNames[t.goal] || t.goal}</b></div>
            <dl class="kv" style="margin-top:14px"><dt>选拔基线</dt><dd>${profile(t.baseline?.profile)}${measured(t.baseline?.profile)}</dd>
                <dt>选拔候选</dt><dd>${profile(candidate)}${measured(candidate)}</dd>
                <dt>运行</dt><dd>${t.runs?.length || 0} / ${t.max_runs} 次 · ${fmt.dec(t.elapsed, 1)} / ${t.seconds} 秒</dd>
                ${t.holdouts && !t.holdouts.failed_pairs ? html`<dt>留出平均</dt><dd>每组${t.holdouts.mean_saved_ms >= 0 ? '节省' : '增加'} ${fmt.dec(Math.abs(t.holdouts.mean_saved_ms), 1)} ms</dd>` : ''}
                <dt>策略版本</dt><dd>REV ${t.baseline?.revision}${p.trial === t.trial ? '（已应用）' : t.baseline?.revision !== p.revision ? '（基于旧版本，需重新试验）' : ''}</dd></dl>
            ${screen.length ? html`<div class="divider"></div><div class="lab" style="margin-bottom:8px">选拔记录</div>
                <table class="tbl"><thead><tr><th>候选</th><th class="r">速度比</th><th>判定</th></tr></thead><tbody>
                ${screen.map(([n, r]) => html`<tr><td class="t">${profile(n)}</td><td class="r">${fmt.finite(r.score) ? fmt.dec(r.score, 3) + '×' : '—'}</td>
                    <td class="t">${r.regression ? '单项退化' : r.matched === false ? '回答变化' : r.failures ? '未完成' : fmt.finite(r.score) && r.score > 1 ? '进入复测' : '未超过基线'}</td></tr>`)}</tbody></table>` : ''}
            ${(d.validation || []).length ? html`<div class="lab" style="margin:14px 0 8px">留出复测</div>
                ${d.validation.map((v, i) => html`<div class="row between small"><span>${['留出甲', '留出乙'][i] || '复测'}</span>
                    <span class="mono">${fmt.finite(v.score) ? fmt.dec(v.score, 3) + '×' : '—'} · ${v.matched ? '输出一致' : '输出不同'}</span></div>`)}` : ''}
            <p class="note">达标线：两次留出的目标速度比都 ≥ 1.03×、各项 ≥ 0.95×，并且输出一致。</p>`});
    }

    function mount(node) {
        root = node;
        root.innerHTML = esc(html`<div class="g">
            <div class="c8 stack"><section class="p" id="tn-live" hidden></section><section class="p" id="tn-setup"></section><section class="p" id="tn-records"></section></div>
            <div class="c4 stack sticky"><section class="p dark" id="tn-policy"></section>
                <section class="p flat"><div class="ph"><span class="pi">i</span><h2>工作方式</h2><span class="en">PROTOCOL</span></div>
                    <ol class="tn-proto"><li><span><b>预览</b>离线核算每个候选的显存与内存。</span></li>
                        <li><span><b>选拔</b>内置双轮对话，让候选与基线正面对决。</span></li>
                        <li><span><b>留出</b>两份独立任务交换先后复测，输出必须一致。</span></li>
                        <li><span><b>决定</b>达标即可一键应用，随时撤回。</span></li></ol></section></div>
        </div>`);
        root.addEventListener('click', event => {
            const b = event.target.closest('button');
            if (!b) return;
            const s = nx.state;
            if (b.dataset.tnGoal) { form.goal = b.dataset.tnGoal; render(s); }
            if (b.dataset.tnRuns) { form.runs = Number(b.dataset.tnRuns); render(s); }
            if (b.id === 'tn-quick') quickRun(s);
            if (b.id === 'tn-last') root.querySelector('#tn-records').scrollIntoView({block:'start'});
            if (b.id === 'tn-plan') { if (checkFields()) nx.act('trial_plan', params(s)); }
            if (b.id === 'tn-run') { if (checkFields()) nx.act('trial', params(s)); }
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
        if (activate ? !canApply(t, p) || !sameGrant(t, s.config) || issue(s, 'apply') : !p.can_rollback) return;
        const target = activate ? t.decision.challenger : p.previous?.profile;
        nx.confirm(activate ? '应用候选策略' : '撤回当前策略',
            `${profile(p.profile)} → ${profile(target)}。确认后请重新预览部署预算，再启动模型。`,
            activate ? '应用' : '撤回', () => nx.act(action, {scope:p.scope, expect:p.revision, ...(activate ? {trial:t.trial} : {})}));
    }

    function render(s) {
        if (!root || !s) return;
        const problem = issue(s), q = params(s), ok = !problem && valid(s, q);
        write(root.querySelector('#tn-setup'), setup(s, problem, q, ok));
        const running = live(s);
        root.querySelector('#tn-live').hidden = !running;
        write(root.querySelector('#tn-live'), running);
        write(root.querySelector('#tn-records'), records(s));
        write(root.querySelector('#tn-policy'), policyPanel(s));
    }
    return {mount, render, commands:s => !s ? [] : [
        {label:'预览调优试验', hint:'TRIAL', keys:'trial tune calibrate', run:() => { location.hash = 'tuning'; }, off:!!issue(s)},
    ]};
})());
