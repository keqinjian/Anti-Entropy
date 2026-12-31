'use strict';

const bunny = (() => {
    const names = {
        auto:'自动选择', default:'默认分配', v2:'原生均衡', wide:'宽预填窗口', 'wide-cache':'宽窗与投影缓存',
        compact:'紧凑窗口', 'no-draft':'关闭草稿', primary:'仅用主卡', 'primary-cache':'主卡与投影缓存',
        'prefill-helper':'副卡辅助预填', 'prefill-aligned':'同窗口辅助预填',
        'codec-residency':'调整驻留', 'codec-representation':'调整布局', 'codec-joint':'联合分配'
    };
    const reasons = {
        eligible:'两次留出验证均达到目标，输出匹配，各项速度比均未低于 0.95。',
        output_changed:'候选与基线的回答不一致。耗时仅供排查，不能应用。',
        regressed:'留出验证中有单项速度比低于 0.95，保留原方案。',
        incomplete:'有任务未完成，暂时无法确认收益。',
        invalid_runs:'试验记录不完整，无法用于切换。',
        workflow_first_missed:'首字等待超出设定时限。'
    };
    const axes = {window:'窗口', cache:'面板', lookup:'查找', mtp:'MTP', sgemm:'SGEMM',
        batch:'合批', slice:'分片', codec:'专家驻留', kv:'历史精度', split:'分层', cpu_experts:'CPU 协助', stream_owner:'冷专家设备'};
    const profile = name => name?.startsWith('v2:') ? name.slice(3).split(',').map(field => {
        const [key,value] = field.split('=');
        if (key === 'stream_owner') return '冷专家走第 ' + value + ' 张所选卡';
        return (axes[key] || key) + ' ' + ({off:'关闭',on:'开启',auto:'自动',cost:'按实耗调整',adaptive:'自适应',f32:'FP32'}[value] || value);
    }).join(' · ') : names[name] || name || '—';
    let trialId, inspecting, latest, handoff;

    const emblem = html`<svg class="bunny-emblem" viewBox="0 0 360 148" role="img" aria-label="Project Bunny 19C">
        <g transform="translate(80 77)" fill="none" stroke="#b9bcac">
            <circle r="67" opacity=".44" stroke-dasharray="1 5" stroke-width="5"/>
            <circle r="61" opacity=".32"/>
            <circle r="57" stroke="#e2ff21" stroke-width="2" stroke-dasharray="38 8 4 12 7 21" opacity=".68"/>
            <path d="M-76 0H76M0-64V64" stroke-dasharray="6 5" opacity=".4"/>
        </g>
        ${[1,-1].map(side => html`<g transform="translate(80 5) scale(${side} 1)" stroke-linejoin="round">
            <path d="M12 64 26 13 45 0 47 25 34 69Z" fill="#46575a" stroke="#ccddda"/>
            <path d="M27 15 44 2 41 14 23 50Z" fill="#dbe9de"/>
            <path d="M18 63 37 22 42 16 40 29 30 62Z" fill="#18262c" stroke="#0e1619" stroke-width="2"/>
            <path d="M24 55 39 25 30 52Z" fill="#e2ff21"/>
            <path d="M8 64 5 41 14 57 32 50 43 67 47 95 28 118 9 126H0V60Z" fill="#304548" stroke="#9bbab7"/>
            <path d="M2 64 30 54 40 68 25 65 16 75 2 78Z" fill="#dbe9e4"/>
            <path d="M32 75 46 69 51 91 43 105 33 101Z" fill="#52696c" stroke="#93b7b0"/>
            <path d="M40 81 47 79m-7 6 8-2m-7 6 7-2" stroke="#172225" stroke-width="2"/>
            <path d="M0 79 28 66 39 73 33 98 8 107H0Z" fill="#0c191b" stroke="#708889"/>
            <path d="M0 80 25 72 31 75 6 87H0Z" fill="#244546"/>
            <path d="M9 93 28 79 26 88 15 96Z" fill="#e2ff21" stroke="#d8ffac"/>
            <path d="M0 103 11 96 24 104 15 118H0Z" fill="#a3bab8" stroke="#213035"/>
            <path d="M0 104 9 100 15 105 6 114H0Z" fill="#d9e8df"/>
            <path d="M2 117 14 121 29 106 20 121 9 126H2Z" fill="#658486"/>
            <circle cx="32" cy="104" r="3" fill="#e2ff21" stroke="#152621"/>
        </g>`)}
        <path d="m74 109 6 6 6-6Z" fill="#142427"/>
        <g transform="translate(174 47) skewX(-9)" fill="#e2ff21" fill-rule="evenodd">
            <path d="M0 17 18 0H34V64H18V18L0 31Z"/>
            <path d="M44 12 56 0h32l10 11v42L87 64H48V51H81V39H54L44 29Zm16 2v12h21V14Z"/>
            <path d="M110 14 123 0h41v15h-37v34h37v15h-42l-12-13Z"/>
        </g>
        <text x="177" y="34" font-family="Consolas,monospace" font-size="13" letter-spacing="3.8" fill="#e0efe6">PROJECT BUNNY</text>
        <path d="M158 123h120m8 0h40" stroke="#888d7b" stroke-width="3" stroke-dasharray="2 2"/>
    </svg>`;

    const focus = {
        balanced:['综合表现','首响应、预填与解码的速度比取几何平均。','M3 24h30M8 20V9m10 11V4m10 16V9'],
        complete:['两轮总耗时','比较从首问到追问完成的总耗时，适合连续处理任务。','M2 7h20l-4-4m4 4-4 4m16 9H14l4-4m-4 4 4 4'],
        ttft:['首响应时间','想更快看到第一个词元时，优先缩短首响应。','M5 22V5m4 17V5m5 14h17l-5-5m5 5-5 5'],
        prefill:['增量预填速度','长文与代码审阅时，优先加快新增上下文的处理。','M3 6h29M3 13h29M3 20h16m6 0h7'],
        decode:['解码速度','长篇生成时，优先增加每秒输出的词元数。','M3 5l9 8-9 8m11-16 9 8-9 8m12-16 9 8-9 8']
    };
    const phaseName = ['选拔','留出甲','留出乙'];
    const running = task => task?.action === 'trial' && task.status === 'running';
    const qualified = trial => trial?.decision.status === 'eligible' && !!trial.decision.challenger &&
        !trial.aborted && !trial.economy?.deferred;
    const canApply = (trial, policy) => qualified(trial) && trial.baseline.revision === policy.revision &&
        policy.trial !== trial.trial;
    function outcome(trial, policy) {
        if (policy.trial === trial.trial) return '已应用';
        if (trial.aborted) return trial.aborted === 'cancelled' ? '试验已取消' : '试验中止';
        if (trial.economy?.deferred) return '暂缓调优';
        if (!qualified(trial)) return trial.decision.status === 'output_changed' ? '回答变化 · 未采用' : '未达标 · 保留基线';
        return canApply(trial,policy) ? '候选达标 · 待决定' : '历史合格候选';
    }
    const sameGrant = (report, config) => (report.requested_kv_format || 'f32') === (config.kv_format || 'f32');
    const kvGrant = config => config.kv_format === 'adaptive' ? '允许自适应 KV' : '仅允许 FP32 KV';
    const kvName = format => ({f32:'FP32',f16:'FP16',mixed:'分层混合',i8:'INT8',prefix8:'首窗保护 INT8'}[format] || format || '未知');
    function kvDetail(plan) {
        const {kv_format:format,kv_bytes:bytes,kv_layers:layers,kv_fp16_layers:half,kv_i8_layers:i8} = plan;
        const counts = [['FP32',layers-half-i8],['FP16',half],['INT8',i8]];
        const saved = plan.kv_f32_bytes - bytes;
        return ['KV ' + kvName(format), hasNumber(bytes) && memory(bytes),
            ...counts.filter(([,n]) => n > 0).map(([name,n]) => name + ' ' + n + ' 层'),
            saved > 0 && '比全 FP32 少占 ' + memory(saved)].filter(Boolean).join(' · ');
    }
    function controlNote(report) {
        if (report.fp32_control_unavailable) return html`<p class="warning">显存预算放不下全 FP32 KV 对照。以下耗时只比较可行布局，无法计算相对全 FP32 的提速。</p>`;
        if (report.requested_kv_format === 'adaptive') return html`<p class="hint">已允许自适应 KV。基线和候选可能采用不同的历史精度，回答可能变化。</p>`;
        return '';
    }

    function handoffNote(config, target) {
        const o = config.inference;
        const changes = o.wide_cache ? '解除固定 4,096 行宽窗与投影缓存，改由引擎分配' :
            target.inference.ahead ? (o.rt_chain === 'auto' ? '保留提前验证与 RT 自动深度' : '保留提前验证，将 RT 双步改为自动深度') :
            [o.ahead && '关闭提前验证',o.rt_chain && 'RT 改为单步基线',
             target.codec_policy !== config.codec_policy && '驻留改为默认'].filter(Boolean).join('，');
        const goal = target.goal !== config.goal ? `，部署目标由${goals[config.goal]}改为均衡` : '';
        return `${changes}${goal}。保留 ${o.matmul || '严格档'}、KV 授权和资源上限。按调优基线计算收益，原部署未参与对照。本页可恢复原设置。`;
    }
    function station(state, issue, canPlan, trial, offer, restore) {
        const {bunny:policy, config, devices, service, task} = state;
        const active = running(task), match = deploy.matches(state), named = state.capabilities.model_id || state.plan?.model_id;
        const loaded = !['unloaded','stopped'].includes(service.status);
        const ready = !el('trial').disabled;
        const status = active ? '实机对照中' : loaded ? serviceNames[service.status] : offer ? '待确认调优设置' :
            !config.weights ? '等待选择模型' : !match || !state.plan ? '等待部署预览' : issue ? '暂不可试验' :
            trial ? outcome(trial,policy) : ready ? '可以开始试验' : '准备试验';
        const presets = state.presets?.filter(p => p.devices?.length <= 2);
        return html`<div class="bn-mast">
                <h1>自动调优 <i>/</i> <span>${status}</span></h1>
                <strong title="${config.weights}">${config.weights ? stackPortrait.identity(config,named) : '等待选择权重'}</strong>
                <div class="bn-spec">${match ? state.plan ? '部署预览' : '待预览' : '上次配置'} · ${contextLabel(config)} · ${number(config.cores)} 核 · ${compactGiB(config.ram_mib)} GiB 内存
                    ${match && state.plan ? html`<br>计算 ${state.plan.matmul || '未知'} · ${kvGrant(config)} · 预览 KV ${kvName(state.plan.kv_format)}` : ''}</div>
            </div>
            <div class="bn-bus">
                <div class="row"><b>GPU / 显存预算</b><a href="#deploy">调整部署 ${icon('arrow')}</a></div>
                ${config.gpus.length ? config.gpus.map(g => html`<div class="bn-device">
                    <i>${g.gpu}</i><span>${gpuName(devices.find(d => d.gpu === g.gpu) || g)}</span>
                    <b>${compactGiB(g.vram_mib)} GiB</b>
                </div>`) : html`<p>选择一到两张显卡</p>`}
            </div>
            ${(issue || restore) && !active ? html`<div class="bn-block">
                <span>${icon('alert')} ${issue || handoffNote(handoff.original,config)}</span>
                <div class="actions">
                    ${!loaded && !offer && !restore && presets?.length ? html`<select id="bn-presets" aria-label="加载已保存的配置" ${disabled(app.busy())}>
                        <option value="" selected disabled>加载配置 · ${presets.length}</option>
                        ${presets.map(p => html`<option value="${p.name}">${p.name} · ${contextLabel(p)}</option>`)}
                    </select>` : ''}
                    ${restore && !loaded ? html`<button id="bn-restore" ${disabled(app.busy())}>恢复原部署并核算</button>` : ''}
                    ${offer ? html`<button id="bn-handoff" class="primary" ${disabled(app.busy())}>采用调优设置并预览 ${icon('arrow')}</button>` :
                        canPlan && !loaded ? html`<button id="bn-plan" class="primary" ${disabled(app.busy())}>预览部署预算 ${icon('arrow')}</button>` :
                        restore && !issue ? '' :
                        html`<a class="button primary" href="${loaded ? '#runtime' : '#deploy'}">${loaded ? '管理服务' : '前往部署'} ${icon('arrow')}</a>`}
                </div>
            </div>` : ''}`;
    }

    function init(state) {
        const plan = state.trial_plan;
        const options = state.capabilities.trial_goals || Object.keys(focus);
        write('bunny', html`<header class="bn-head">
                <div class="bn-logo">${emblem}</div>
                <div id="tuning-path" class="bn-path"></div>
            </header>
            <section id="bn-economy" aria-label="使用成本与回本测算">
                <fieldset id="lifetime">
                    <div class="bn-return-heading"><strong>回本测算</strong><button type="button" id="bn-reset">重置用量</button></div>
                    ${[['horizon','未来任务组数',plan?.horizon],['load-span','每次加载用几组',plan?.load_span]].map(([key,name,value]) =>
                        html`<div class="bn-dial">
                            <label for="${key}">${name}</label>
                            <input id="${key}" form="experiment" type="number" min="1" max="1000000" value="${value ?? ''}">
                            <input id="${key}-slider" type="range" min="0" max="600" aria-label="调整${name}">
                        </div>`)}
                    <small id="bn-forecast-source"></small>
                </fieldset>
                <div id="payback-preview"></div>
            </section>
            <div class="bn-grid" id="bunny-tools">
                <div class="bn-setup">
                    <form id="experiment">
                        <div class="bn-label"><h2>试验设置</h2><small id="trial-protocol"></small></div>
                        <fieldset id="bn-settings">
                            <select id="objective" aria-label="优化目标" hidden>
                                ${options.map(g => html`<option value="${g}" ${selected(g === (plan?.goal || 'complete'))}>${goals[g] || g}</option>`)}
                            </select>
                            <div class="bn-goals" role="group" aria-label="优化目标">
                                ${options.map(g => html`<button type="button" data-bn-goal="${g}" id="bn-${g}">
                                    <svg aria-hidden="true" viewBox="0 0 38 28"><path d="${focus[g]?.[2]}"/></svg>
                                    ${goals[g] || g}</button>`)}
                            </div>
                            <p id="bn-focus"></p>
                            <div class="bn-fields">
                                <label>时间上限 · 秒<input type="number" id="seconds" min="10" max="1800" value="${plan?.seconds || 300}" required></label>
                                <label>最多运行次数<input type="number" id="runs" min="2" max="16" value="${plan?.max_runs || (state.capabilities.bunny_v2 ? 12 : 6)}" required></label>
                            </div>
                            <div class="bn-presets" role="group" aria-label="快速设置运行次数">
                                ${[[2,'选拔'],[6,'复测'],[10,'扩展'],[16,'上限']].map(([count,label]) =>
                                    html`<button type="button" data-bn-runs="${count}">${count} 次 · ${label}</button>`)}
                            </div>
                            <div class="bn-fields">
                                <label>候选方案<select id="candidate"></select></label>
                                <label id="search-field">试验顺序<select id="search-mode">
                                    <option value="active">主动选择 · 适时停止</option>
                                    <option value="fixed" ${selected(plan?.search === 'fixed')}>固定顺序 · 每次重载</option>
                                </select></label>
                                <label id="recheck-field">留出验证<select id="recheck-mode">
                                    <option value="paired">临界时换序复核</option>
                                    <option value="once" ${selected(plan?.recheck === false)}>每份只测一组</option>
                                </select></label>
                            </div>
                        </fieldset>
                        <p id="experiment-note"></p>
                        <div class="actions bn-actions">
                            <button id="trial-plan" type="submit">预览试验</button>
                            <button id="trial" class="primary" type="button">${icon('play')} 开始试验</button>
                        </div>
                    </form>
                    <section id="policy"></section>
                </div>
                <div class="bn-results">
                    <div id="bn-tabs" role="group" aria-label="试验视图">
                        <button id="bn-design">试验预览</button><button id="bn-review">实测与决策</button>
                    </div>
                    <section id="trial-preview"></section>
                    <section id="evidence">
                        <div class="bn-label"><h2>实测与决策</h2>
                            <select id="trial-history" aria-label="查看历史试验"></select></div>
                        <div id="decision"></div>
                    </section>
                </div>
            </div>`);
        el('tuning-path').onclick = e => {
            if (e.target.closest('#bn-plan')) app.act('plan',{config:app.state.config});
            if (e.target.closest('#bn-handoff')) {
                const original = app.state.config;
                const config = {...original,...app.state.capabilities.bunny_handoff};
                handoff = {original,key:deploy.configKey(config)};
                app.act('plan',{config});
            }
            if (e.target.closest('#bn-restore')) app.act('plan',{config:handoff.original});
        };
        el('tuning-path').onchange = e => {
            if (e.target.id === 'bn-presets') {
                const name = e.target.value;
                e.target.value = '';
                library.choose(name);
            }
        };
        const inspect = value => {
            inspecting = value;
            render(app.state);
        };
        el('bn-design').onclick = () => inspect(false);
        el('bn-review').onclick = () => inspect(true);
        el('lifetime').oninput = ({target}) => {
            if (target.type === 'range') el(target.id.slice(0,-7)).value = Math.round(10 ** (target.valueAsNumber/100));
            render(app.state);
        };
        el('bn-reset').onclick = () => {
            el('horizon').value = el('load-span').value = '';
            render(app.state);
        };
        el('payback-preview').onclick = event => {
            const button = event.target.closest('button');
            if (!button) return;
            if (button.dataset.span) {
                el('load-span').value = button.dataset.span;
                render(app.state);
            } else if (button.dataset.review) {
                trialId = button.dataset.review;
                inspect(true);
                el('evidence').scrollIntoView({block:'start'});
            }
        };
        el('experiment').onclick = e => {
            const button = e.target.closest('[data-bn-runs],[data-bn-goal]');
            if (!button) return;
            if (button.dataset.bnRuns) el('runs').value = button.dataset.bnRuns;
            if (button.dataset.bnGoal) el('objective').value = button.dataset.bnGoal;
            inspect(false);
        };
        el('experiment').oninput = () => inspect(false);
        el('experiment').onsubmit = event => {
            event.preventDefault();
            if (el('trial-plan').disabled) return;
            inspecting = false;
            app.act('trial_plan', parameters());
        };
        el('trial').onclick = () => {
            if (!el('experiment').reportValidity()) return;
            trialId = null;
            app.act('trial', parameters());
        };
        el('trial-history').onchange = () => {
            trialId = el('trial-history').value;
            render(app.state);
        };
        el('policy').onclick = event => {
            if (event.target.closest('#rollback')) change('rollback');
            if (event.target.closest('#learning')) {
                const {scope, demand} = app.state.bunny;
                const title = demand.enabled ? '关闭并清除本地摘要' : '启用本地学习';
                modal(title, html`<p>${demand.enabled ? '清除当前部署的请求摘要，保留历史试验及已应用策略。' :
                    '从下次启动开始汇总当前部署的请求，以便安排试验顺序。'}</p>`,
                    title, () => app.act('learning', {scope, enabled:!demand.enabled}));
            }
        };
        el('decision').onclick = event => {
            const button = event.target.closest('#activate');
            if (button) change('activate',button.dataset.trial);
            const jump = event.target.closest('[data-bn-run]');
            if (jump) {
                const pair = el(jump.dataset.bnRun);
                pair.open = true;
                pair.querySelector('summary').focus({preventScroll:true});
                pair.scrollIntoView({block:'start'});
            }
        };
    }
    function parameters() {
        const search = app.state.capabilities.bunny_v2 && el('candidate').value === 'auto' ? el('search-mode').value : null;
        const economic = search === 'active' && el('runs').valueAsNumber >= 6;
        return {config:app.state.config, goal:el('objective').value, candidate:el('candidate').value,
            horizon:economic && el('horizon').value ? el('horizon').valueAsNumber : null,
            load_span:economic && el('load-span').value ? el('load-span').valueAsNumber : null,
            search, recheck:!!search && el('runs').valueAsNumber >= 8 && el('recheck-mode').value === 'paired',
            seconds:el('seconds').valueAsNumber, max_runs:el('runs').valueAsNumber};
    }
    function learning(demand, live, locked) {
        if (!demand) return '';
        return html`${live?.quote ? html`<p class="hint">本次进程 · ${number(live.requests)} 次有效请求。
            假设任务耗时减少 10%，按当前用量约需 ${number(live.quote.tasks_at_ten_percent)} 组双轮对话收回基础校准时间。</p>` : ''}
            <details class="bn-fold"><summary>本地学习 · ${demand.enabled ? '已保存 ' + number(demand.requests) + ' 次请求' : '已关闭'}</summary>
            ${demand.loads ? html`<p>加载 ${number(demand.loads)} 次 · 平均 ${seconds(demand.mean_load_ms)} s
                · 每次 ${decimal(demand.requests_per_load,1)} 个请求</p>
                <p>首单 / 后续请求 · 平均耗时 ${number(demand.first_request_ms)} / ${number(demand.steady_request_ms)} ms</p>` : ''}
            ${demand.requests ? html`<p>追问占 ${decimal(100*demand.follow_fraction,0)}% · 平均新增 ${number(demand.mean_fresh)} 词元
                · 平均生成 ${number(demand.mean_steps)} 步</p>
                <p>模型首字 ${decimal(demand.mean_first_ms,1)} ms · 解码 ${decimal(demand.decode_tps,1)} tok/s</p>` : ''}
            <p class="hint">正常卸载或停止时更新。仅保留本地分类计数和耗时，不保存对话内容。停止服务后可更改。</p>
            <button id="learning" ${disabled(locked)}>${demand.enabled ? '关闭并清除摘要' : '启用本地学习'}</button></details>`;
    }
    function economics(eco, horizon, eligible) {
        if (!eco) return '';
        const quote = eco.stages.find(s => s.stage === 'anchor') || eco.stages[0];
        const span = eco.span ? '每次加载 ' + decimal(eco.span,1) + ' 组' +
            (eco.source === 'observed' ? '（本机估算）' : '') : '按长期驻留';
        if (eco.deferred === 'screen') {
            const pilot = eco.stages.find(s => s.stage === 'screen');
            return html`<p class="hint">${span}。即使计入波动余量，未来 ${number(horizon)} 组仍不足以负担约 ${seconds(pilot.cost_ms)} s 的验证。</p>`;
        }
        if (eco.deferred) return html`<p class="warning">${span}。即使候选耗时为零，预计最多节省 ${seconds(quote.ceiling_ms)} s，
            低于剩余基线约 ${seconds(quote.remaining_base_ms)} s。${eco.deferred === 'daily' ? '本轮跳过模型加载。' : '本轮在基线后停止。'}</p>`;
        const m = eco.realized;
        if (m && eligible) return html`<p class="hint">试验原估 · ${span} · 平均每次启动差额 ${decimal(m.extra_load_ms,0)} ms。
            ${hasNumber(m.net_ms) ? html`<b class="${m.net_ms > 0 ? 'cyan' : 'warm'}">按 ${number(horizon)} 组和 ${number(m.loads)} 次加载，
                扣除校准后预计${m.net_ms > 0 ? '节省' : '多花'} ${seconds(Math.abs(m.net_ms))} s。</b>` :
                m.payback_loads ? '预计 ' + number(m.payback_loads) + ' 个加载周期回本。' :
                m.net_per_task_ms <= 0 ? '按当前加载频率预计难以回本。' : ''}</p>`;
        if (!quote) return '';
        return html`<p class="hint">${span}。假设每组省时 10%、加载成本相同，约需 ${number(quote.tasks_at_ten_percent)} 组抵消基础校准。
            ${horizon ? '按预计 ' + number(horizon) + ' 组计算，需省时 ' + decimal(100*quote.min_saving,1) + '%。' : ''}</p>`;
    }
    const fmtTime = (ms, signed=false) => {
        const a = Math.abs(ms);
        const [unit,value] = a < 1000 ? ['ms',a] : a < 600000 ? ['s',a/1000] :
            a < 3600000 ? ['min',a/60000] : ['h',a/3600000];
        const sign = signed && ms ? (ms > 0 ? '+' : '−') : '';
        return sign + value.toLocaleString('zh-CN',{maximumSignificantDigits:4}) + ' ' + unit;
    };
    const loadsAt = (n,span) => span ? Math.ceil(n/span) : Number(n > 0);
    const netAt = (m,n,span) => n*m.saved_ms - loadsAt(n,span)*m.extra_load_ms;
    function receipt(trial) {
        if (!qualified(trial)) return null;
        const m = trial.holdouts?.adoption || trial.economy?.realized;
        return m && [m.saved_ms,m.extra_load_ms,m.cost_ms].every(hasNumber) ? m : null;
    }

    // Sample at whole conversations. Always include the exact cursor and both ends.
    function trajectory(m, horizon, span, cost) {
        const step = 10 ** Math.floor(Math.log10(horizon));
        const end = Math.min(1000000, Math.max(6,step*[2,5,10,20].find(k => k*step >= 1.15*horizon)));
        const start = m ? 0 : Math.max(1, Math.floor(end/10));
        const count = Math.min(156,end-start);
        const points = [...new Set([horizon,...Array.from({length:count+1},(_,i) =>
            start + Math.round(i*(end-start)/count))])].sort((a,b) => a-b);
        const direct = points.map(n => m ? netAt(m,n,span) : cost/n);
        const repeat = m ? direct.map(v => v-cost) : [];
        const bounds = (m?.cases || []).map(c => points.map(n => netAt(c,n,span)));
        const all = [0,...direct,...repeat,...bounds.flat()];
        const low = Math.min(...all), high = Math.max(...all);
        const x = n => 600*(n-start)/(end-start);
        const y = v => 146 - 130*(v-low)/(high-low || 1);
        const line = values => values.map((v,i) => decimal(x(points[i]),1)+','+decimal(y(v),1)).join(' ');
        const at = points.indexOf(horizon), cx = x(horizon), cy = y(direct[at]);
        const label = m ? '累计净节时' : '回本所需的每组节时';
        const ticks = span && span < end ? Math.ceil((end/Math.max(1,span))/66)*span : end;
        return html`<div class="bn-trace">
            <div class="bn-trace-key"><b>${label}</b>
                ${m ? html`<span>直接采用</span><span>扣校准后</span>${bounds.length === 2 ? html`<span>两题范围</span>` : ''}` :
                    html`<span>按用满 ${number(cost/1000)} 秒</span>`}</div>
            <div class="bn-plot" role="img" aria-label="${label}，${number(horizon)} 组时 ${fmtTime(direct[at],!!m)}">
                <span class="bn-high">${fmtTime(high)}</span>
                <span class="bn-low">${low ? fmtTime(low,true) : '0'}</span>
                <div class="bn-sheet">
                    <svg viewBox="0 0 600 160" preserveAspectRatio="none" aria-hidden="true">
                        <defs>
                            <linearGradient id="bn-trail" x2="0%" y2="100%">
                                <stop stop-color="#e2ff21" stop-opacity=".46"/>
                                <stop offset="1" stop-color="#b5ed26" stop-opacity=".025"/>
                            </linearGradient>
                            <pattern id="bn-hatch" width="7" height="7" patternUnits="userSpaceOnUse">
                                <path d="M0 7L7 0" stroke="#54ffd8" stroke-opacity=".45"/>
                            </pattern>
                        </defs>
                        <path d="M0 16H600M0 48.5H600M0 81H600M0 113.5H600M0 146H600" stroke="#ffffff25" stroke-dasharray="2 3"/>
                        <path d="M0 5H600M0 155H600" stroke="#d1ddcb80" stroke-dasharray="1 7" stroke-width="5"/>
                        <path d="M0 16V146M150 16V146M300 16V146M450 16V146M600 16V146" stroke="#ffffff20"/>
                        <path d="M0 ${y(0)}H600" stroke="#adb6ad" stroke-width="1.2"/>
                        <polygon points="0,${y(0)} ${line(direct)} 600,${y(0)}" fill="url(#bn-trail)"/>
                        ${bounds.length === 2 ? html`<polygon points="${line(bounds[0])} ${line(bounds[1]).split(' ').reverse().join(' ')}"
                            fill="url(#bn-hatch)" stroke="#71ddcb" stroke-width=".9"/>` : ''}
                        ${m ? html`<polyline points="${line(repeat)}" stroke="#ff9866" stroke-dasharray="7 4" stroke-width="2"/>` : ''}
                        <polyline points="${line(direct)}" stroke="#ddff3040" stroke-width="8"/>
                        <polyline points="${line(direct)}" stroke="#e2ff21" stroke-width="2.6"/>
                        <path d="${Array.from({length:Math.floor(end/ticks)},(_,i) => (i+1)*ticks)
                            .filter(n => n >= start).map(n => 'M'+x(n)+' 153v6').join(' ')}" stroke="#fff" stroke-width="2"/>
                        <path d="M${cx} 5V155" stroke="#fff" stroke-dasharray="3 3"/>
                        ${m ? html`<path d="M${cx} ${y(repeat[at])}h-5v-5h10v10h-10v-5Z" fill="#ff9866" stroke="#161813"/>` : ''}
                    </svg>
                    <i style="left:${cx/6}%;top:${cy/1.6}%"></i>
                    <b style="left:${Math.max(23,Math.min(cx/6,77))}%">${number(horizon)} 组</b>
                    <small>${cx > 150 ? number(start) : ''}</small><small>${cx < 395 ? number(end) : ''}</small>
                </div>
            </div>
        </div>`;
    }
    function reprice(policy, params, current, plan) {
        const trial = current || policy.trials.find(t => t.goal === params.goal && sameGrant(t,params.config) && receipt(t) &&
            (params.candidate === 'auto' || params.candidate === t.decision.challenger) &&
            (t.baseline.revision === policy.revision || policy.trial === t.trial));
        const m = receipt(trial);
        const measured = policy.demand?.loads >= 2 && policy.demand.requests_per_load > 0 ?
            Math.max(1,policy.demand.requests_per_load/2) : null;
        const h = el('horizon'), s = el('load-span');
        const valid = h.validity.valid && s.validity.valid && (m || params.seconds > 0 && el('seconds').validity.valid);
        const linked = !current && params.search === 'active' && params.max_runs >= 6;
        const horizon = h.valueAsNumber || m?.horizon || trial?.horizon || 100;
        const span = s.valueAsNumber || measured || (linked && h.value ? null : m?.span || trial?.load_span || null);
        const auto = !h.value && !s.value;
        put('bn-forecast-source', !valid ? '请输入有效的秒数与 1 到 1,000,000 的整数用量。' :
            (linked && !auto ? '已填用量参与主动选样。' : '仅作测算，未改变试验预算。') +
            (!h.value ? '按 ' + number(horizon) + ' 组演算。' : '') +
            (!s.value ? measured ? '按本机加载记录。' : span ? '沿用试验间隔。' : '按常驻一次。' : ''));
        if (!valid) {
            write('payback-preview',html`<p class="bn-no-price">调整用量或时间上限后重新计算。</p>`);
            return;
        }
        for (const [field,n] of [[h,horizon],[s,span || horizon]]) {
            field.placeholder = field === s && !span ? '常驻' : String(Number(n.toFixed(2)));
            const range = el(field.id+'-slider');
            range.value = Math.round(100*Math.log10(n));
            range.setAttribute('aria-valuetext', (field === s && !span ? '常驻' : field.placeholder+' 组'));
            range.style.setProperty('--level',range.valueAsNumber/6+'%');
        }
        if (!m && (!plan || plan.economy?.deferred || plan.screening_order.length < 2)) {
            put('bn-forecast-source', linked ? '填入预计用量，预览时一并考虑调优成本。' : '每组包含首问和追问。');
            write('payback-preview',html`<p class="bn-no-price">${!plan ? '请先预览试验，再按时间上限估算回本条件。' :
                plan.economy?.deferred ? '按本次用量，预计节省的时间不足以抵消试验成本。' : '没有可对照的候选，暂不估算收益。'}</p>`);
            return;
        }
        const loads = loadsAt(horizon,span);
        const cost = m ? m.cost_ms : params.seconds*1000;
        const direct = m ? netAt(m,horizon,span) : cost/horizon;
        const net = direct-cost;
        const varies = m?.cases?.some(c => netAt(c,horizon,span) <= 0);
        const applied = trial?.trial === policy.trial && !!trial;
        const caption = !m ? '每组至少节省' : direct <= 0 ? '保留基线更合算' :
            varies ? '两题收益有分歧' : net < 0 ? '沿用合格方案更划算' : '计入校准仍可回本';
        write('payback-preview',html`
            ${trajectory(m,horizon,span,cost)}
            <div class="bn-yield" data-tone="${!m ? 'estimate' : direct <= 0 ? 'loss' : varies ? 'mixed' : 'gain'}">
                <div><strong>${caption}</strong><small>${number(loads)} 次加载</small></div>
                <b>${fmtTime(direct,!!m)}</b>
                ${m ? html`<p>直接采用净节时 · 扣校准后 <strong>${fmtTime(net,true)}</strong></p>
                    <div class="bn-samples">${m.cases?.map(c => html`<span>${phaseName[c.case]} <b>${fmtTime(netAt(c,horizon,span),true)}</b></span>`)
                        || '旧记录仅提供两题平均值'}</div>` :
                    html`<p>按 ${number(horizon)} 组分摊时间上限，假设启动耗时相同。</p>
                        <div class="bn-samples"><span>每次加载平均需省 <b>${fmtTime(cost/loads)}</b></span></div>`}
            </div>
            <div class="bn-return-foot">
                ${m ? html`<span><strong>${applied ? '已应用' : '合格候选'}</strong> · ${goals[trial.goal]} / ${profile(trial.decision.challenger)}</span>
                    <span>每组热省 ${fmtTime(m.saved_ms,true)} · 启动差 ${fmtTime(m.extra_load_ms,true)} · 实付校准 ${fmtTime(cost)}</span>
                    ${m.min_span && m.min_span <= 1000000 ?
                        html`<button type="button" data-span="${m.min_span}">两题均摊平启动差 · 试 ${number(m.min_span)} 组 / 次</button>` :
                        m.cases ? '两题未必都能靠复用回本' : ''}
                    <button type="button" data-review="${trial.trial}">查看留出 ${icon('arrow')}</button>` :
                    html`<span><strong>预算推算</strong> · 每组包含首问和追问。${trial ? '当前记录缺少合格的留出计时。' : '取得合格记录后，比较直接采用与重新校准。'}</span>
                    <span>更改用量只需本地计算，无需加载模型。</span>`}
            </div>`);
    }
    function draftCost(analysis) {
        if (!analysis) return '';
        const {pilot:p, forecast:f} = analysis;
        return html`<details class="bn-fold"><summary>草稿总成本 · 首题 ${number(p.steps)} 步</summary>
            <p>缩短 ${number(p.skipped)} 次 · 草稿循环 ${number(p.draft_batches)} → ${number(p.candidate_batches)}
            · 实际送验 ${number(p.verified_batches)} → ${number(p.candidate_verified_batches)}</p>
            <p>耗时变化 · 轮次 ${decimal(p.round_ms,1)} ms / 宽度 ${decimal(p.mix_ms,1)} ms / 其余 ${decimal(p.residual_ms,1)} ms</p>
            ${f ? html`<p>按留出基线预测动态草稿 · ${number(f.expected_batches)} 轮，${seconds(f.expected_ms)} s。
                ${analysis.observed ? '实测 ' + seconds(analysis.observed.candidate_ms) + ' s。' : ''}</p>` : ''}
        </details>`;
    }
    function projection(workload) {
        const best = Object.entries(workload?.predictions || {}).sort((a,b) => b[1].gain - a[1].gain)[0];
        if (!best) return '';
        return html`<p class="hint">按本地负载估算，${profile(best[0])} 的目标收益最高，预计 ${decimal(100*best[1].gain,1)}%。
            仅影响主动选样顺序，应用仍须通过独立实测。</p>`;
    }
    function change(action, id) {
        const {bunny:policy,config} = app.state;
        const {scope, revision, trials, previous} = policy;
        const trial = trials.find(t => t.trial === id);
        const activate = action === 'activate';
        if (activate ? !canApply(trial,policy) || !sameGrant(trial,config) : !policy.can_rollback) return;
        const target = activate ? trial.decision.challenger : previous?.profile;
        const title = activate ? '应用候选策略' : '撤回当前策略';
        const recipe = activate && trial.runs.find(r => r.profile === target);
        modal(title, html`<p>${profile(policy.profile)} → <strong>${profile(target)}</strong>。${!activate && !previous?.trial ? '恢复部署时的优化目标。' : ''}</p>
            <p>${kvGrant(config)}。${recipe?.kv_format ? kvDetail(recipe) : ''}</p>
            <p>确认后请重新预览部署预算，再启动模型。${app.state.service.status === 'unloaded' ? '旧进程已卸载模型，启动前请先停止服务。' : ''}</p>`,
            title, () => app.act(action, {scope, expect:revision, ...(activate ? {trial:trial.trial} : {})}));
    }

    function budgetStrip(limit, measured) {
        const full = limit >= 6;
        return html`<div class="bn-slots" aria-hidden="true">${Array.from({length:16}, (_,i) => {
            const role = measured != null ? (i < measured ? 'measured' : 'unused') :
                i < 2 ? 'screen' : full && i < 6 ? 'repeat' : 'extra';
            return html`<i class="${i < limit ? role : ''}"></i>`;
        })}</div>`;
    }

    function route(params) {
        const {max_runs:limit, goal, recheck, horizon, seconds:cap} = params;
        const full = limit >= 6;
        if (!Number.isInteger(limit) || limit < 2 || limit > 16) return html`<p>运行次数需为 2 至 16 之间的整数。</p>`;
        const spare = limit - (full ? 6 : 2);
        const stages = [['首问 + 追问','选拔'],['留出甲','候选先测'],['留出乙','基线先测']];
        return html`<div class="bn-label"><h2>次数分配</h2><small>每次一组双轮对话</small></div>
            <div class="bn-digit"><strong>${limit}<small> / 16</small></strong><span>最多运行次数</span>
                <span>${number(cap)} s 上限</span></div>
            ${budgetStrip(limit)}
            <div class="bn-key"><span>选拔至少 2 次</span><span>留出复测 ${full ? 4 : 0} 次</span><span>可调度 ${spare} 次</span></div>
            <div class="bn-map ${full ? '' : 'short'}">
                <div class="bn-route-label">${focus[goal]?.[0]}<small>${full ? '候选胜出后进入复测' : '本轮只做选拔'}</small></div>
                <svg viewBox="0 0 530 110" fill="none" aria-hidden="true">
                    <path d="M11 10h508M11 100h508" stroke="#898d80" stroke-dasharray="1 9" stroke-width="5"/>
                    <g stroke="#bbbfb2" stroke-width="1.5">
                        <path d="M10 34H87l21 21-21 21H10M91 55h33"/>
                        <path d="M124 55h75l21-21h47l21 21-21 21h-47l-21-21M288 55h91l21-21h47l21 21-21 21h-47l-21-21M468 55h52" class="bn-pass"/>
                    </g>
                    ${[85,265,445].map((x,i) => html`<g transform="translate(${x} 0)" class="${i ? 'bn-pass' : ''}">
                        ${[34,76].map((y,j) => html`<g transform="translate(0 ${y})">
                            <path d="M-27-14H21l6 6v22h-54Z" fill="${(j===1) !== (i===1) ? '#e2ff21' : '#f4f5ed'}"/>
                            <text x="0" y="5" fill="#141615" text-anchor="middle" font-size="15" font-weight="700">${(j===1) !== (i===1) ? '候选' : '基线'}</text>
                        </g>`)}
                        <path d="M49 49l6 6-6 6m9-12 6 6-6 6" stroke="#e2ff21" stroke-width="2"/>
                    </g>`)}
                </svg>
                <div class="bn-phases">${stages.map(([name,label],i) => html`<b class="${i ? 'bn-pass' : ''}">${name}<small>${label}</small></b>`)}</div>
            </div>
            <p class="hint">${!full ? '至少需要 6 次才能复测并申请切换。' :
                recheck ? '目标速度比在 1.01–1.05× 时，可为每份材料换序加测 2 次。次数不足会保留原策略。' :
                '两份材料分别复测。两次都达标，才可手动切换策略。'}</p>
            <div class="bn-threshold"><span><b>≥ 1.03×</b>目标速度比</span><span><b>≥ 0.95×</b>各项速度比</span>
                <span><b>输出一致</b>逐组核对</span></div>
            ${horizon > 0 && cap > 0 ? html`<p class="hint">若用满 ${number(cap)} 秒，未来 ${number(horizon)} 组平均每组需省下
                <b>${decimal(1000*cap/horizon,1)} ms</b> 才能回本（假设加载耗时不变）。</p>` : ''}`;
    }

    function monitor(task, plan) {
        const samples = [];
        for (const e of task.events) {
            if (e.profile) samples.push({...e});
            if (e.stats && samples.length) samples.at(-1).stats = e.stats;
        }
        const last = samples.at(-1), done = samples.filter(s => s.stats).length;
        return html`<div class="bn-label"><h2>正在实测</h2><button data-cancel="${task.id}">取消试验</button></div>
            <div class="bn-digit"><strong>${done}<small>${plan ? ' / ' + plan.max_runs : ''}</small></strong>
                <span>测量已完成</span><span>${plan ? goals[plan.goal] + ' · ' + plan.seconds + ' s 上限' : ''}</span></div>
            ${plan ? budgetStrip(plan.max_runs,done) : ''}
            <p class="bn-now" role="status">${last && !last.stats ? profile(last.profile) + ' · ' + last.message.split(' · ')[0] : task.events.at(-1)?.message || '准备试验'}</p>
            <p class="hint">取消试验会停止本次测量，已选用的策略保持不变。</p>
            ${samples.length ? html`<table class="compare-grid">
                <thead><tr><th>轮次 / 策略</th><th>首响应<br>ms</th><th>解码<br>tok/s</th><th>总耗时<br>ms</th></tr></thead>
                <tbody>${samples.reverse().map(s => html`<tr>
                    <th scope="row"><small>${s.message.split(' · ')[0]}</small><br>${profile(s.profile)}</th>
                    <td>${number(s.stats?.ttft_ms)}</td><td>${decimal(s.stats?.decode_tps,1)}</td><td>${number(s.stats?.total_ms)}</td>
                </tr>`)}</tbody></table>` : ''}
            <details class="bn-fold" id="bn-events" ${el('bn-events')?.open ? 'open' : ''}><summary id="bn-events-summary">运行日志 · ${task.events.length}</summary>
                ${task.events.map(e => html`<p>${new Date(e.at_ms).toLocaleTimeString()}　${e.message}</p>`)}
            </details>`;
    }

    function preview(state, valid, params, issue) {
        const plan = state.trial_plan, task = state.task;
        if (running(task)) return monitor(task,plan);
        if (issue) return html`<div class="bn-label"><h2>试验条件</h2><small>Project Bunny 19C</small></div>
            <p>预览一份可部署的配置，卸载模型或停止服务后，再比较当前策略与候选。</p>
            <p class="hint">自动调优会在本机加载模型，按指定时间和次数运行双轮对话。两份独立复测都达标后，由你决定是否应用。</p>`;
        if (!valid) return html`${plan ? html`<p class="bn-now">设置已变更，请重新预览。</p>` : ''}
            ${route(params)}`;
        const selection = plan.selection || {};
        if (plan.economy?.deferred) return html`<h2>建议暂缓校准</h2>${economics(plan.economy,plan.horizon)}`;
        const order = plan.screening_order;
        const names = plan.search === 'active' ? [...order,...Object.keys(plan.plans).filter(name => !order.includes(name))] : order;
        const base = plan.plans[plan.baseline.profile];
        return html`<div class="bn-label"><h2>试验预览</h2><small>${goals[plan.goal]} · ${plan.seconds} s 上限</small></div>
            <div class="bn-digit"><strong>${names.length}<small> 份</small></strong><span>${plan.search === 'active' ? '可供选择' : '计划对照'} · 含基线</span>
                <span>最多 ${plan.max_runs} 次</span></div>
            ${budgetStrip(plan.max_runs)}
            <div class="bn-key"><span>选拔</span><span>独立复测</span><span>可调度</span></div>
            ${controlNote(plan)}
            ${order.length < 2 ? html`<p class="warning">本轮没有可对照的候选，请查看下方未入选原因或调整试验设置。</p>` :
                html`<p class="hint">本轮预计对照 ${order.length-1} 个候选。${plan.max_runs < 6 ? '仅做选拔，不能应用。' : '胜出后预留 4 次独立复测。'}</p>`}
            ${base?.kv_format && state.plan.kv_format && base.kv_format !== state.plan.kv_format ?
                html`<p class="warning">部署预览的 KV 为 ${kvName(state.plan.kv_format)}，试验基线为 ${kvName(base.kv_format)}。节时按试验基线计算。</p>` : ''}
            ${hasNumber(selection.estimated_seconds) ? html`<p class="hint">参考同预算选拔记录，预计 ${decimal(selection.estimated_seconds,1)} 秒。
                ${selection.fits_time_budget === false ? '可能超过时间预算，建议减少候选。' : ''}</p>` : html`<p class="hint">本次预览未估算用时。到达时限会结束试验。</p>`}
            ${plan.search === 'active' ? html`<p class="hint">${plan.probe ? '先测所选显卡的计算与传输速度。' : ''}实测基线后按收益和耗时重排候选。相邻同配置可复用模型，各任务独立会话。</p>` : ''}
            ${economics(plan.economy,plan.horizon)}
            ${plan.search === 'active' ? projection(plan.workload) : ''}
            ${names.map(name => {
                const p = plan.plans[name];
                const diff = p?.vram_bytes - base?.vram_bytes;
                return html`<details class="bn-fold"><summary>${name === plan.baseline.profile ? '基线' : '候选'} · ${profile(name)}
                    ${p ? ' / KV ' + kvName(p.kv_format) + ' · ' + memory(p.vram_bytes) + ' · ' + number(p.prefill_window) + ' 行窗口' : ''}
                    ${diff ? html`<small>较基线 ${diff > 0 ? '+' : '−'}${memory(Math.abs(diff))}</small>` : ''}</summary>
                    ${p ? html`<p>计算 ${p.matmul || '未知'} · ${laneLabel(p)} · ${kvDetail(p)}</p>
                        <p>专家缓存 ${memory(p.expert_cache_bytes)} · 常驻专家 ${number(p.resident_expert_layers)} 层</p>
                        ${describePlan(p,state.config,state.devices)}` : ''}
                    ${p?.codec_policy && p.codec_policy !== 'baseline' ? storagePolicy.render(p) : ''}<p>${name}</p></details>`;
            })}
            ${Object.entries(plan.rejected || {}).map(([name,reason]) => html`<p class="diag warning">${profile(name)} 未入选 · ${reason}</p>`)}`;
    }

    function comparison(baseline, candidate, matched) {
        const a = baseline.stats, b = candidate.stats;
        const delta = a.total_ms - b.total_ms, longest = Math.max(a.total_ms,b.total_ms);
        const rows = [['总耗时 · ms','total_ms'],['首响应 · ms','ttft_ms'],['增量预填 · tok/s','prefill_tps'],['生成 · tok/s','decode_tps']];
        return html`<div class="bn-delta">
            <div class="row"><span>选拔 · 两轮总耗时${matched ? '' : '（未通过同答核对）'}</span><strong class="${!matched ? '' : delta < 0 ? 'warm' : 'cyan'}">
                ${delta === 0 ? '相同' : (delta > 0 ? '少等 ' : '多等 ') + number(Math.abs(delta)) + ' ms'}</strong></div>
            <div class="bn-pair">${[baseline,candidate].map(r => html`<span>${profile(r.profile)}</span>
                ${meter(r.stats.total_ms,longest)}<b>${seconds(r.stats.total_ms)} s</b>`)}</div>
            </div>
            <table class="compare-grid">
                <thead><tr><th scope="col">选拔实测</th><th scope="col">基线</th><th scope="col">候选</th><th scope="col">变化</th></tr></thead>
                <tbody>${rows.map(([label,key]) => {
                    const change = a[key] > 0 && hasNumber(b[key]) ? 100 * (b[key] / a[key] - 1) : null;
                    const better = key.endsWith('_ms') ? change < 0 : change > 0;
                    return html`<tr><th scope="row">${label}</th><td>${decimal(a[key],1)}</td><td>${decimal(b[key],1)}</td>
                        <td class="${!change ? '' : better ? 'cyan' : 'warm'}">${change === null ? '—' : (change > 0 ? '+' : '') + decimal(change,1) + '%'}</td></tr>`;
                })}</tbody>
            </table>
            ${hasNumber(baseline.startup_s) && hasNumber(candidate.startup_s) ?
                html`<p class="hint">启动另计，基线 ${decimal(baseline.startup_s)} 秒，候选 ${decimal(candidate.startup_s)} 秒。</p>` : ''}`;
    }
    function selectionLog(trial) {
        if (!trial.search) return '';
        const stops = {short_horizon:'预计用量偏少', unprofitable_validation:'验证开销偏高',
            diminishing_returns:'其余候选的预期收益偏低', exhausted:'候选已测完',
            repeated_window:'已跳过实测无收益的窗口组合',
            reserve_holdouts:'为独立复测留出时间', screening_limit:'达到选拔次数上限', payback:'预计难以收回试验成本'};
        const causes = {projection:'投影缓存',transfer:'权重传输',placement:'冷专家分工',window:'预填窗口',draft:'草稿长度',
            verifier:'验证开销',lookup:'上下文检索',batching:'批量调度',split:'多卡分层',history:'本机历史',exploration:'未测组合'};
        return html`<details class="bn-fold"><summary>${trial.search === 'active' ? '主动选择' : '固定顺序'}
            ${trial.loads ? ' · 加载 ' + trial.loads + ' 次 / ' + decimal(trial.load_ms/1000,1) + ' 秒' : ''}
            ${trial.stop_reason ? ' · ' + (stops[trial.stop_reason] || trial.stop_reason) : ''}</summary>
            ${trial.search === 'active' ? projection(trial.workload) : ''}
            ${Object.entries(trial.selection?.profiles || {}).filter(([,p]) => p.skip === 'repeated_window')
                .map(([name]) => html`<p>${profile(name)} · 本轮跳过。上次同题同答，分块和计算量相同，加载与请求均未提速。</p>`)}
            ${(trial.calibration || []).map((card,i) => html`<p>设备 ${i+1} · SM ${card.sm} · 显存 ${decimal(card.device_gbps,1)} GB/s
                ${card.copy_gbps ? ' · 锁页上传 / 映射读取 ' + decimal(card.copy_gbps,1) + ' / ' + decimal(card.mapped_gbps,1) + ' GB/s' : ''}</p>`)}
            ${trial.calibration?.[0]?.expert_gbps ? html`<p>CPU 原码计算 · 2 / 4 / 8 / 16 行 · ${trial.calibration[0].expert_gbps.map(n => decimal(n,1)).join(' / ')} GB/s</p>` : ''}
            ${(trial.experiments || []).filter(step => step.choose).map(({choose, estimates}) => {
                const e = estimates[choose], measured = trial.decision.screening?.[choose];
                const p = e.placement;
                return html`<p>${profile(choose)} · ${causes[e.reason] || e.reason}
                    · 预估 ${decimal(1+e.estimated_gain,3)}× · 选拔 ${measured?.matched ? decimal(measured.score,3) + '×' : '未通过核对'}
                    ${p ? html`<br>选拔任务 · 预填传输估算 ${decimal(p.reference_dma_ms,0)} ms · 预计节省 ${decimal(p.saved_ms,0)} ms
                        ${p.cpu_ceiling_bytes ? ' · CPU 可分担上限 ' + decimal(p.cpu_ceiling_bytes / 1048576,0) + ' MiB' : ''}` : ''}</p>`;
            })}
        </details>`;
    }

    const judgment = row => row.failures ? '测量未完成' : !row.matched ? '输出不符' : row.inactive_mtp_cost ? '草稿未缩短' :
        row.workflow_first_ms?.candidate?.missed ? '首字超时' : row.regression ? '单项退化' : '';
    // Keep the measured order and match only the two arms of the same case and repeat.
    function tracePairs(trial) {
        const d = trial.decision, runs = trial.runs, pairs = [];
        for (const [index,b] of runs.entries()) {
            if (b.profile === trial.baseline.profile || b.turns?.length !== 2) continue;
            const a = runs.find(r => r.profile === trial.baseline.profile && r.case === b.case && r.repeat === b.repeat);
            if (a?.turns?.length !== 2 || ![a,b].every(r => hasNumber(r.stats?.total_ms))) continue;
            const gate = b.case ? d.validation?.[b.case-1] : d.screening?.[b.profile];
            const check = gate?.samples?.[b.repeat || 0] || (!b.repeat ? gate : null);
            pairs.push({a,b,check,index,first:runs.indexOf(a)<index});
        }
        return pairs;
    }

    const timeMark = (x,y) => hasNumber(x) && hasNumber(y) && Math.abs(x-y)>=.005 ? (x>y ? 'gain' : 'loss') : '';
    const msDiff = (x,y) => hasNumber(x) && hasNumber(y) ?
        (timeMark(x,y) ? (y>x ? '+' : '−') : '') + decimal(Math.abs(y-x),2) : '—';
    const pairRow = (label,x,y,format=number) => html`<tr><th scope="row">${label}</th>
        <td>${format(x)}</td><td>${format(y)}</td></tr>`;
    const turnTitle = ['首问','追问'];
    function tiles(a,b) {
        const chunks = [a,b].map(t=>t.prefill_chunks);
        if (!chunks.every(c=>c?.length) || !(a.new_tokens>0 && b.new_tokens>0)) return '';
        const same = JSON.stringify(chunks[0]) === JSON.stringify(chunks[1]);
        const width = Math.max(a.new_tokens,b.new_tokens);
        const caption = rows => rows.map(([size,n])=>number(size)+(n>1?'×'+n:'')).join(' + ');
        return html`<div class="bn-tiles">
            ${chunks.map((rows,i)=>html`<div><b>${i?'B':'A'}</b>
                <div class="bn-blocks" aria-hidden="true">${rows.map(([size,n])=>html`<i
                    style="width:${100*size*n/width}%;--cut:${100/n}%"></i>`)}</div>
                ${!same ? html`<small>${caption(rows)}</small>` : ''}</div>`)}
            ${same ? html`<span>最大 ${number(Math.max(...chunks[0].map(([size])=>size)))} 行　·　${caption(chunks[0])}</span>` : ''}
        </div>`;
    }

    function traceTurn(a,b,i) {
        const times = [['预填','prompt_ms'],['PLE 读表','ple_read_ms'],['首响应','first_ms'],
            ['回答解码','decode_ms'],['全程','total_ms']];
        const timing = times.filter(([,k])=>hasNumber(a[k]) || hasNumber(b[k]));
        const total = msDiff(a.total_ms,b.total_ms);
        return html`<section class="bn-turn">
            <div class="bn-turn-head"><b>0${i+1}　${turnTitle[i]}</b>
                <strong data-diff="${timeMark(a.total_ms,b.total_ms)}">${total} ms</strong></div>
            ${a.prefill_step || b.prefill_step ? html`<div class="bn-step">${[a,b].map((t,j)=>html`<span>${j?'B':'A'} · 步长 <b>${number(t.prefill_step)}</b></span>`)}</div>` : ''}
            ${tiles(a,b)}
            <table class="bn-log">
                <thead><tr><th scope="col">词元</th><th scope="col">A 基线</th><th scope="col">B 候选</th><th scope="col">B − A</th></tr></thead>
                <tbody>${[['输入','input_tokens'],['命中缓存','cached_tokens'],['新增','new_tokens'],['输出','output_tokens']].map(([name,k])=>html`
                    <tr><th scope="row">${name}</th><td>${number(a[k])}</td><td>${number(b[k])}</td>
                    <td>${a[k] === b[k] && hasNumber(a[k]) ? '=' : number(b[k]-a[k])}</td></tr>`)}
                </tbody>
                <tbody><tr class="bn-axis"><th>耗时 · ms</th><th>A</th><th>B</th><th>B − A</th></tr>
                    ${timing.map(([name,k])=>html`<tr><th scope="row">${name}</th>
                        <td>${decimal(a[k])}</td><td>${decimal(b[k])}</td>
                        <td data-diff="${timeMark(a[k],b[k])}">${msDiff(a[k],b[k])}</td></tr>`)}
                </tbody>
            </table>
        </section>`;
    }

    function pathRows(a,b,i) {
        const rows = [];
        const add = (label,x,y,format) => {
            if (hasNumber(x) || hasNumber(y)) rows.push(pairRow(label,x,y,format));
        };
        const count = Math.max(a.prefill_stage_ms?.length || 0,b.prefill_stage_ms?.length || 0);
        for(let j=0;j<count;j++) add('预填阶段 '+(j+1)+' · ms',a.prefill_stage_ms?.[j],b.prefill_stage_ms?.[j],decimal);
        add('交接 · ms',a.handoff_ms,b.handoff_ms,decimal);
        if (a.handoff_wire_bytes || b.handoff_wire_bytes) add('交接传输量',a.handoff_wire_bytes,b.handoff_wire_bytes,memory);
        add('排队 · ms',a.queue_ms,b.queue_ms,decimal);
        add('PLE 行数',a.ple_rows,b.ple_rows);
        add('PLE 命中',a.ple_hits,b.ple_hits);
        for (const [label,key] of [['专家','prefill_expert_rows'],['稠密','prefill_dense_rows']]) {
            const x=a[key], y=b[key];
            for (const k of Object.keys({...x,...y})) if(x?.[k] || y?.[k]) add(label+' · '+k,x?.[k],y?.[k]);
        }
        if (a.flash_iq_down_rows || b.flash_iq_down_rows) add('IQ 下投影',a.flash_iq_down_rows,b.flash_iq_down_rows);
        if (!rows.length) return '';
        return html`<table class="bn-log"><thead><tr><th>${turnTitle[i]}</th><th>A 基线</th><th>B 候选</th></tr></thead>
            <tbody>${rows}</tbody></table>`;
    }

    function pairDetail({a,b,check,index,first},open,multiple) {
        const valid = hasNumber(check?.score) && !check.failures;
        const delta = msDiff(a.stats.total_ms,b.stats.total_ms);
        const title = phaseName[b.case] + (b.repeat ? ' · 换序' : '');
        const split = a.decode_split || b.decode_split;
        const path = a.turns.map((t,i)=>pathRows(t,b.turns[i],i)).filter(Boolean);
        const hasTiles = [a,b].every(r=>r.turns.every(t=>t.prefill_chunks?.length));
        const same = hasTiles && a.turns.every((t,i)=>JSON.stringify(t.prefill_chunks)===JSON.stringify(b.turns[i].prefill_chunks));
        const caps = a.window && b.window && a.window!==b.window;
        const paths = ['prefill_expert_rows','prefill_dense_rows'];
        const measured = [a,b].every(r=>r.turns.every(t=>paths.every(k=>Object.values(t[k] || {}).some(n=>n>0))));
        const sameRows = measured && a.turns.every((t,i)=>paths.every(k=>JSON.stringify(t[k])===JSON.stringify(b.turns[i][k])) &&
            t.flash_iq_down_rows===b.turns[i].flash_iq_down_rows);
        return html`<details class="bn-run" id="bn-run-${index}" ${open?'open':''}>
            <summary>
                <b>${title}</b><span>${multiple && !b.case ? profile(b.profile)+' · ' : ''}${first?'基线':'候选'}先测 · ${check ? judgment(check) || '同答' : '未判定'}</span>
                <strong>${valid ? decimal(check.score,3)+'×' : '—'}</strong>
                <em data-diff="${timeMark(a.stats.total_ms,b.stats.total_ms)}">${delta} ms</em>
            </summary>
            <div class="bn-run-base">${[a,b].map((r,i)=>html`<div>
                <span><b>${i?'B 候选':'A 基线'}</b> ${profile(r.profile)}</span>
                <strong>${decimal(r.stats.total_ms)} ms</strong>
                <span>${kvDetail(r)}</span>
                <span>窗口上限 ${number(r.window)} 行${split ? ' · 解码切点 '+number(r.decode_split) : ''}</span>
                <span>${r.reused ? '复用进程' : '加载 '+decimal(r.startup_s)+' s'}${hasNumber(r.warmup_ms)?' · 热身 '+number(r.warmup_ms)+' ms':''}</span>
            </div>`)}</div>
            <p class="bn-observed">${hasTiles ?
                (caps ? '窗口上限不同，' : '') + (same ? '首问与追问的实际分块均相同。' : '两组实际分块存在差异。') :
                '记录缺少实际分块，无法从窗口上限判断每块大小。'}
                ${measured ? '预填专家与稠密投影各路径的累计行数'+(sameRows?'相同。':'有差异，详见计算路径。') : ''}</p>
            <div class="bn-turns">${a.turns.map((t,i)=>traceTurn(t,b.turns[i],i))}</div>
            <p class="bn-method">全程为客户端实测，加载和热身另计。${hasTiles ? '步长是本轮调度值，色带按实际分块绘制。' : ''}各项计时有重叠，不能相加。</p>
            ${path.length ? html`<details class="bn-paths"><summary>${hasTiles?'分阶段耗时与计算路径':'交接与排队耗时'}</summary>
                ${a.prefill_split || b.prefill_split ? html`<p>预填切点　A ${number(a.prefill_split)} / B ${number(b.prefill_split)}</p>` : ''}
                <div class="bn-turns">${path}</div>
                ${measured ? html`<p>专家与稠密投影按跨层累计行数统计。PLE 行数和命中覆盖整次请求，读表时间只计预填。</p>` : ''}</details>` : ''}
        </details>`;
    }

    function tracePanel(pairs,candidate) {
        const focus = pairs.find(p=>p.b.case && p.check && judgment(p.check)) ||
            pairs.find(p=>p.b.profile===candidate) || pairs[0];
        const multiple = pairs.filter(p=>!p.b.case).length>1;
        const held = pairs.filter(p=>p.b.case && !p.b.repeat).map(p=>p.first?[p.a,p.b]:[p.b,p.a]);
        const coupled = held.length===2 && held.every(([x,y])=>x.reused===true && y.reused===false);
        return html`<section class="bn-runs">
            <div class="bn-legend"><b>逐轮对照</b><span>目标速度比 · 全程耗时差（候选 − 基线）</span></div>
            ${coupled ? html`<p class="bn-observed">两份留出均先复用进程、再启动新进程。${held.every(([x,y])=>x.turns[0].prompt_ms>y.turns[0].prompt_ms) ?
                '先测的一方首问预填都更慢。' : ''}仅凭原序无法区分测量顺序和进程复用的影响。</p>` : ''}
            ${pairs.map(pair=>pairDetail(pair,pair===focus,multiple))}
        </section>`;
    }

    // Every metric is a speed ratio, including latency (baseline / measured).
    // Keep the screening result next to held-out data so a reversal is visible.
    function gates(decision,pairs) {
        const rows=decision.validation;
        if (!rows?.length) return '';
        const labels={complete:'全程',ttft:'首字',first_prefill:'首轮预填',follow_ttft:'追问首字',
            prefill:'增量预填',decode:'生成',amortized:'含加载',workflow_first:'响应预算'};
        const runs=rows.map((r,i)=>[phaseName[i+1],r,i+1]);
        const first=decision.screening?.[decision.challenger];
        if (first) runs.unshift(['选拔',first,0]);
        const keys=Object.keys(labels).filter(k=>runs.some(([,r])=>hasNumber(r.ratios?.[k])));
        const cells=rows.flatMap((r,i)=>r.matched&&!r.failures ? keys.map(key=>({
            label:phaseName[i+1]+' · '+labels[key],value:r.ratios?.[key]
        })).filter(c=>hasNumber(c.value)) : []);
        const worst=cells.sort((a,b)=>a.value-b.value)[0];
        function jump(title,phase,repeat=0) {
            const pair = pairs.find(p=>p.b.case===phase && p.b.profile===decision.challenger && (p.b.repeat || 0)===repeat);
            return pair ? html`<button data-bn-run="bn-run-${pair.index}" type="button">${title} ↓</button>` : title;
        }
        function cell(value) {
            if(!hasNumber(value)) return html`<td>—</td>`;
            const delta=value-1;
            const tone=value<.95?'loss':value>=1.03?'gain':'near';
            return html`<td data-tone="${tone}"><span>${decimal(value,3)}×</span>
                <i aria-hidden="true" style="--shift:${Math.min(50,Math.abs(delta)*200)}%;--from:${delta<0?'auto':'50%'};--to:${delta<0?'50%':'auto'}"></i></td>`;
        }
        return html`<div class="bn-gates">
            <div class="bn-key"><b>独立复测</b><span>基线 1.00×</span><span>目标 ≥ 1.03×</span></div>
            <table class="bn-matrix">
                <thead><tr><th scope="col">速度比</th>${runs.map(([title,,phase])=>html`<th scope="col">${jump(title,phase)}</th>`)}</tr></thead>
                <tbody>
                    <tr class="bn-score"><th scope="row">目标</th>${runs.map(([,r])=>cell(r.failures?null:r.score))}</tr>
                    ${keys.map(k=>html`<tr><th scope="row">${labels[k]}</th>${runs.map(([,r])=>cell(r.ratios?.[k]))}</tr>`)}
                    <tr><th scope="row">结果</th>${runs.map(([,r,phase])=>html`<td class="bn-result" data-stop="${!!judgment(r)}">${judgment(r)|| (!phase?'入围':r.score>=1.03?'达标':'未达标')}</td>`)}</tr>
                </tbody>
            </table>
            ${worst && worst.value<.95 ? html`<div class="bn-weak"><b>最低项</b> ${worst.label}
                <strong>${decimal(worst.value,3)}×</strong><span>下限 0.95×</span></div>`:''}
            ${rows.map((r,i)=>r.samples?html`<small>${phaseName[i+1]} ${r.samples.map((s,j)=>
                jump((j?'换序 ':'原序 ')+(hasNumber(s.score)?decimal(s.score,3)+'×':'—'),i+1,j))}</small>`:'')}
        </div>`;
    }

    function evidence(trial, policy, blocked) {
        const d = trial.decision, base = trial.baseline.profile, screening = Object.entries(d.screening || {});
        const leader = screening.filter(([,r])=>!judgment(r) && hasNumber(r.score)).sort((a,b)=>b[1].score-a[1].score)[0];
        const candidate = d.challenger || leader?.[0] || screening[0]?.[0], eligible = qualified(trial);
        const pairs = tracePairs(trial);
        const applied = policy.trial === trial.trial, stale = trial.baseline.revision !== policy.revision;
        const orderSensitive = d.validation?.some(r => r.samples?.some(s => s.score < 1.03) &&
            r.samples.some(s => s.score >= 1.03));
        const changed = d.validation?.flatMap((r,i) => r.matched ? [] : [phaseName[i+1]]) || [];
        const reason = trial.economy?.deferred ? '预期节省不足，已停止试验。' :
            trial.aborted === 'cancelled' ? '试验已取消，保留原方案。' :
            trial.aborted === 'time' ? '已用完时间预算，试验未完成。可减少候选后重新预览。' :
            trial.aborted ? '试验中止，保留原方案。' + trial.aborted :
            d.status === 'output_changed' ? (changed.join('、') || '选拔') + '中，' + reasons.output_changed :
            hasNumber(d.baseline_case) ? phaseName[d.baseline_case] + '的基线未完成，请检查运行记录。' :
            trial.stop_reason === 'repeated_window' && !screening.length ?
                '本轮基线耗时与上次相差不超过 3%，已跳过无收益的窗口组合。可选“固定顺序”重新实测。' :
            reasons[d.status] || (d.paired_check?.status === 'incomplete' ?
            (d.paired_check.reason === 'run_budget' ? '剩余次数不足，无法完成换序复核。' : '换序复核未完成，请检查剩余时间。') :
            !d.challenger && leader && leader[1].score <= 1 ? `通过单项检查的候选中，最高速度比为 ${decimal(leader[1].score,3)}×。选拔须超过 1.00× 才进入留出复测。` :
            screening.some(([,r]) => r.regression) && !d.challenger ? '候选出现单项退化，保留原方案。' :
            d.challenger && trial.max_runs < 6 ? '本轮只做选拔。至少需要 6 次才能完成两份独立复测。' :
            d.challenger && (d.validation?.length || 0) < 2 ? '候选在选拔中更快，尚未完成两次独立复测。' :
            d.challenger ? '留出任务的目标速度比未全部达到 1.03×。' : '尚未找到稳定快于基线的候选。');
        const rows = (trial.runs || []).filter(r => r.case === 0);
        const baseline = rows.find(r => r.profile === base), other = rows.find(r => r.profile === candidate);
        const check = d.screening?.[candidate];
        const measured = baseline?.stats?.total_ms && other?.stats?.total_ms ?
            comparison(baseline,other,check?.matched && !check.failures) : '';
        return html`<div class="bn-verdict" data-pass="${eligible && (!stale || applied)}">
                <span>${outcome(trial,policy)}</span>
                <strong>${profile(eligible ? candidate : base)}</strong><p>${reason}</p>
            </div>
            ${candidate ? html`<p>基线 ${profile(base)} · KV ${kvName(baseline?.kv_format)}<br>
                候选 ${profile(candidate)} · KV ${kvName(other?.kv_format)}</p>` : ''}
            ${controlNote(trial)}
            <div class="bn-cost"><b>${goals[trial.goal]}</b><span>${decimal(trial.elapsed,1)} / ${trial.seconds} 秒</span>
                <span>${trial.runs.length} / ${trial.max_runs} 次</span></div>
            ${trial.holdouts && !trial.holdouts.failed_pairs ? html`<p class="hint">两份同答留出 · 平均每组${trial.holdouts.mean_saved_ms >= 0 ? '节省' : '增加'}
                <b>${decimal(Math.abs(trial.holdouts.mean_saved_ms),1)} ms</b>。
                ${eligible && trial.holdouts.startup_payback_tasks > 1 ? '一次加载后，约 ' + number(trial.holdouts.startup_payback_tasks) + ' 组抵消额外加载。' : ''}
                ${eligible && trial.holdouts.trial_payback_hot_tasks ? '按热请求估算，约 ' + number(trial.holdouts.trial_payback_hot_tasks) + ' 组收回本次校准时间。' : ''}</p>` : ''}
            ${economics(trial.economy,trial.horizon,eligible)}
            ${gates(d,pairs)}
            ${orderSensitive ? html`<p class="warning">同一份留出任务换序前后跨过了 1.03× 门槛。可对照两次的进程状态和耗时。</p>` : ''}
            ${eligible && stale && !applied ? html`<p class="warning">本次结果对应旧策略，不能直接应用。请按当前策略重新试验。</p>` : ''}
            ${canApply(trial,policy) ? html`<button id="activate" data-trial="${trial.trial}" class="primary full" ${disabled(blocked)}>应用候选策略 ${icon('arrow')}</button>` : ''}
            ${applied ? html`<a href="#deploy" class="button primary full">前往部署并重新核算 ${icon('arrow')}</a>` : ''}
            ${pairs.length ? tracePanel(pairs,candidate) : ''}
            ${measured && pairs.length ?
                html`<details class="bn-fold"><summary>选拔汇总 · 预填与生成速度</summary>${measured}</details>` : measured}
            ${screening.length ? html`<details class="bn-fold"><summary>选拔记录 · ${screening.length} 个候选</summary>
                ${screening.map(([name,r]) => html`<div class="row bn-screen"><span>${profile(name)}</span>
                    <b>${r.inactive_mtp_cost ? '未触发草稿缩短 · 不占复测名额 · ' + decimal(r.score,3) + '×' :
                        judgment(r) || '速度比 ' + decimal(r.score,3) + '×'}</b></div>`)}
                ${trial.runs.filter(r => r.history?.shortfall_tokens).map(r => html`
                    <p class="hint">${profile(r.profile)} · 历史少命中 ${number(r.history.shortfall_tokens)} 个词元。
                    ${hasNumber(r.history.reusable_missed_tokens) ? '其中公共前缀内少命中 ' + number(r.history.reusable_missed_tokens) + ' 个。' : ''}</p>`)}
            </details>` : ''}
            ${draftCost(trial.draft_analysis)}
            ${selectionLog(trial)}
            <p class="hint">两次留出均要求目标速度比 ≥ 1.03×，各项 ≥ 0.95×，输出一致。${d.paired_check?.status === 'complete' ? '复核任务取两组速度比的几何平均。' : ''}</p>`;
    }

    function trialIssue(state, matches, idle, offer) {
        const {config, capabilities:caps, task, plan, bunny:policy} = state;
        if (!caps.server) return '本机引擎需要启用 HTTP 服务。请检查工作台诊断。';
        if (!state.devices.length) return '未检测到显卡。请在部署页重新探测设备。';
        if (!idle) return state.service.status === 'error' ? '无法确认模型已卸载。请先检查并停止异常服务。' :
            '试验或切换策略前，请先卸载模型或停止服务。';
        if (!matches) return '部署页有未核算的修改，请先预览预算。';
        if (!config.weights) return '请先选择本地模型、显卡和资源上限，再预览部署预算。';
        if (!config.gpus.length || config.gpus.length > 2) return '自动调优支持一张或两张显卡，请在部署页调整设备。';
        if (!plan || !policy.scope) {
            if (task?.action === 'plan' && task.status === 'error') return '部署预览未通过。' + task.message;
            if (task?.status === 'done' && ['activate','rollback'].includes(task.action))
                return (task.action === 'rollback' ? '已撤回至' : '已应用') + profile(policy.profile) + '。请重新预览部署预算，再启动模型。';
            return '请先预览部署预算，检查这组模型和设备能否调优。';
        }
        if (offer) return handoffNote(config,offer);
        if (config.max_tokens < 2) return '每轮回答至少需要 2 个词元，请调整输出上限并重新预览。';
        if (config.context < caps.trial_min_context)
            return `内置材料和两轮输出至少需要 ${number(caps.trial_min_context)} 个词元。请增加上下文或减小输出上限，再重新预览。`;
        if (config.kv_format === 'adaptive' && !caps.bunny_v2)
            return '这份部署无法用自适应 KV 调优。可保留部署设置直接运行，或在部署页选择 FP32 后重新预览。';
        if (caps.bunny) return '';
        if (prefill.enabled(config)) return '请在部署页取消手动分段预填，让草稿与查找跟随目标后重新预览。';
        if (caps.flash_options) return 'Flash 支持单路流式专家或双卡 RT 调优。请关闭双流交错，使用匹配的草稿和分配设置后重新预览。';
        if (caps.model_id?.startsWith('ternary-bonsai')) return 'Bonsai 调优需要单卡、默认分配，草稿和查找跟随引擎。';
        if (config.codec_policy !== 'baseline' || inference.custom(config))
            return '请在部署页恢复默认分配和跟随目标的推理设置，再重新预览。';
        return '引擎未提供这份部署的自动调优选项。可直接部署，或更换模型与设备后重新预览。';
    }

    function render(state) {
        if (!el('experiment')) init(state);
        const policy = state.bunny, plan = state.trial_plan, gpuCount = state.config.gpus.length;
        const busy = app.busy();
        const v2 = state.capabilities.bunny_v2;
        const matches = deploy.matches(state);
        const idle = ['unloaded','stopped'].includes(state.service.status);
        const key = deploy.configKey(state.config);
        if (handoff && !busy && key !== handoff.key) handoff = null;
        const restore = matches && key === handoff?.key;
        const offer = matches && idle && state.plan && state.capabilities.bunny_handoff;
        const canPlan = !state.plan && matches && state.capabilities.server && state.devices.length &&
            state.config.weights && gpuCount && gpuCount <= 2 && !(state.task?.action === 'plan' && state.task.status === 'error');
        const issue = trialIssue(state,matches,idle,offer);
        const blocked = busy || !!issue;
        // A failed deployment preview must not strand a previously approved policy.
        const lockRollback = busy || !idle || !matches || !policy.scope || !state.capabilities.server;
        write('policy', html`<div class="bn-label"><h2>${matches ? '当前策略' : '上次部署策略'}</h2><small>${policy.scope ? 'REV. ' + policy.revision : '尚未核算'}</small></div>
            <h3>${policy.scope ? profile(policy.profile) : '等待确认部署预算'}</h3>
            ${policy.can_rollback ? html`<button id="rollback" class="full" ${disabled(lockRollback)}>撤回到${profile(policy.previous?.profile)}</button>` :
                html`<p>${policy.scope ? '试验目标独立于部署设置，应用新策略后可撤回。' : '预览通过后，可用本机模型对照两种策略。'}</p>`}
            ${state.service.restart_required ? html`<p class="warning">策略已变，<a href="#runtime">停止旧进程</a>后再启动。</p>` : ''}
            ${v2 && policy.scope ? learning(policy.demand,policy.live,blocked || state.service.status !== 'stopped') : ''}`);
        const pool = gpuCount === 2 ? state.capabilities.dual_profiles : state.capabilities.single_profiles;
        const profiles = !state.plan || !state.capabilities.bunny || (v2 && !state.capabilities.bunny_named) ? [] :
            (pool || state.capabilities.profiles || []).filter(p => p !== policy.profile);
        const choice = el('candidate').value || plan?.candidate;
        write('candidate', ['auto',...profiles].map(name => html`<option value="${name}" ${selected(name === choice)}>${profile(name)}</option>`));
        const params = parameters();
        el('search-field').hidden = !params.search;
        el('recheck-field').hidden = !params.search || params.max_runs < 8;
        put('trial-protocol', issue ? '等待满足试验条件' : v2 && state.config.inference?.ahead ? '保留提前验证 · RT 自动 · 分阶段驻留' :
            v2 && state.config.inference?.wide_cache ? '固定 4,096 行 · 自动投影缓存' :
            v2 && params.candidate === 'auto' ? '组合调优 · ' + kvGrant(state.config) : '预设调优');
        const valid = !issue && plan && deploy.configKey(plan.config) === key && sameGrant(plan,state.config) &&
            plan.goal === params.goal && plan.seconds === params.seconds && plan.max_runs === params.max_runs &&
            (plan.search || null) === params.search && !!plan.recheck === params.recheck &&
            (plan.horizon ?? null) === params.horizon && (plan.load_span ?? null) === params.load_span &&
            (plan.candidate || 'auto') === params.candidate && plan.baseline.revision === policy.revision;
        const active = running(state.task), trials = policy.trials.filter(t => sameGrant(t,state.config));
        if (latest !== trials[0]?.trial) {
            inspecting = state.task?.action !== 'trial_plan' || !valid;
            latest = trials[0]?.trial;
            trialId = null;
        }
        const current = trials.find(t => t.trial === trialId) || trials[0];
        const showResult = !!current && inspecting && !active;
        el('trial-plan').disabled = blocked;
        el('trial-plan').classList.toggle('primary', !valid || showResult);
        el('trial').disabled = blocked || showResult || !valid || !!plan.economy?.deferred || plan.screening_order.length < 2;
        const priceResult = receipt(current) && (policy.trial === current.trial || canApply(current,policy));
        const hideEstimate = active || !!issue || (showResult && !priceResult);
        el('bn-economy').hidden = hideEstimate;
        el('lifetime').disabled = hideEstimate;
        if (!hideEstimate) reprice(policy,params,showResult ? current : null,valid ? plan : null);
        el('bn-settings').disabled = active || !!issue;
        for (const b of el('experiment').querySelectorAll('[data-bn-goal],[data-bn-runs]')) {
            b.setAttribute('aria-pressed', b.dataset.bnGoal ? b.dataset.bnGoal === params.goal : Number(b.dataset.bnRuns) === params.max_runs);
        }
        put('bn-focus', focus[params.goal]?.[1] || '');
        put('experiment-note', active ? '试验进行中，取消后保留原方案。' : issue ? '请先满足上方试验条件。' :
            showResult ? '正在查看实测记录。要再次运行，请先查看试验预览。' :
            valid && plan.economy?.deferred ? '预计用量不足以回本，已暂缓试验。' :
            valid && plan.screening_order.length < 2 ? '没有可对照的候选，无法开始。' :
            params.max_runs < 6 ? '少于 6 次仅供选拔，不能申请切换。' :
            valid ? '计时包括加载和复测。试验结束后由你决定是否应用。' : '预览只核算容量，开始试验才会运行模型。');
        el('bn-tabs').hidden = !current || active;
        el('bn-design').setAttribute('aria-pressed', !showResult);
        el('bn-review').setAttribute('aria-pressed', showResult);
        el('evidence').hidden = !showResult;
        el('trial-preview').hidden = showResult;
        el('bunny-tools').classList.toggle('bn-priority', active || showResult);
        write('tuning-path', station(state,issue,canPlan,showResult ? current : null,offer,restore));
        if (showResult) {
            write('trial-history', trials.map(t => html`<option value="${t.trial}" ${selected(t.trial === current.trial)}>
                ${goals[t.goal] || t.goal} · ${outcome(t,policy)} · ${new Date(t.started_unix*1000).toLocaleString()}
            </option>`));
            write('decision',evidence(current,policy,blocked));
        } else write('trial-preview',preview(state,valid,params,issue));
    }
    return {render,profile};
})();
