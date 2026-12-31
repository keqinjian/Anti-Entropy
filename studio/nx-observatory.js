'use strict';

nx.register('observatory', (() => {
    const repository = 'https://github.com/keqinjian/Anti-Entropy-Observatory';
    const site = 'https://keqinjian.github.io/Anti-Entropy-Observatory/';
    const names = {hardware:'硬件标定', benchmark:'标准跑分'};
    const active = s => s?.capabilities.observatory && !window.nxDemo?.active;
    const idle = s => ['unloaded','stopped'].includes(s.service.status);
    const running = (s, action) => s.task?.status === 'running' && s.task.action === action;
    const cards = report => report.gpus.map(g => g.name).join(' + ');
    const localReport = (s, kind) => kind === 'hardware' && s.hardware?.source !== 'local' ? null : s.observations?.[kind];
    const open = url => window.open(url, '_blank', 'noopener,noreferrer');
    let root, previous;

    function header(s, c) {
        const entry = s.observations?.benchmark, m = entry?.metrics;
        const stats = m ? [
            ['预填',fmt.dec(m.prefill),'tok/s'], ['生成',fmt.dec(m.decode),'tok/s'],
            ['平均首字',fmt.dec(m.ttft_ms,1),'ms'], ['两题总耗时',fmt.sec(m.total_ms),'s']
        ] : [
            ['所选显卡',c.gpus.length,'张'], ['显存预算',fmt.mibGiB(c.gpus.reduce((n,g) => n + g.vram_mib,0)),'GiB'],
            ['CPU',c.cores,'核'], ['内存预算',fmt.mibGiB(c.ram_mib),'GiB']
        ];
        return html`<div class="obs-identity">
            <svg viewBox="0 0 80 80" aria-hidden="true" fill="none" stroke="currentColor">
                <circle cx="40" cy="40" r="31" stroke-dasharray="1 3.06" stroke-width="5"/>
                <path d="M2 40h21m34 0h21M40 2v21m0 34v21M15 65l50-50"/>
                <circle cx="40" cy="40" r="21"/><circle cx="40" cy="40" r="5" fill="currentColor"/>
                <path d="M40 9a31 31 0 0 1 31 31" stroke-width="3"/>
            </svg>
            <div><span class="lab">OBSERVATORY / LOCAL</span>
                <h2>${m ? '上次标准跑分' : '本机测量'} ${m ? html`<span class="tag acc">通过 ${m.passed} / 2</span>` : ''}</h2>
                <div class="small muted">${m ? cards(entry.report) : '结果保存在本机，分享由你决定。'}</div>
            </div></div>
            <div class="obs-stats">${stats.map(([label,value,unit]) => html`<div>
                <div class="lab">${label}</div><div class="num md">${value}<small>${unit}</small></div></div>`)}</div>`;
    }

    function progress(task) {
        return html`<div class="row between obs-progress">
            <span role="status"><i class="spin"></i> ${task.events?.at(-1)?.message || task.message || '正在准备…'}</span>
            ${task.action === 'benchmark' ? html`<button class="b sm dan" data-cancel-task="${task.id}">取消跑分</button>` : ''}
        </div>`;
    }
    function hardware(s,c) {
        const hw = nxDeploy.measured(s.hardware,c) && s.hardware;
        const issue = nxDeploy.calibrationIssue(s,c);
        return html`<div class="ph"><span class="pi">01</span><h2>硬件标定</h2><span class="en">HARDWARE</span>
            <div class="tools"><a class="b sm" href="#deploy">选择显卡 ${ic('arrow')}</a></div></div>
            <div class="row">${c.gpus.map(g => html`<span class="tag">GPU ${g.gpu} · ${fmt.gpu(s.devices.find(d => d.gpu === g.gpu))}</span>`)}</div>
            <p class="note">无需加载模型。测量每张卡的 FP32 算力、显存读取及主机传输带宽，供部署推荐和调优使用。</p>
            ${running(s,'calibrate') ? progress(s.task) : html`${hw ? nxDeploy.readings(hw) : ''}
                <div class="row obs-controls"><button class="b" id="obs-calibrate" ${attr('disabled',nx.busy() || issue)}>
                    ${ic('runtime')} ${hw ? '重新标定' : '标定所选显卡'}</button>
                    <span class="small muted">${issue || (hw ? '已匹配当前显卡顺序' : '短暂占用所选显卡')}</span></div>`}`;
    }

    function setupIssue(s) {
        if (!idle(s)) return '请先卸载模型或停止服务。';
        if (!nxDeploy.clean(s)) return '部署页有未预览的修改，请先预览或撤销。';
        if (s.capabilities.server === false) return '标准跑分需要带服务支持的引擎。';
        if (!s.config.weights || (nxOpt.modelOf(s) && nxOpt.modelOf(s) !== nxOpt.QWEN))
            return '请选择 Qwen4 35B A3B 官方两片权重。';
        if (s.config.cores < 2 || !s.config.gpus.length) return '请至少分配 2 个 CPU 物理核和 1 张显卡。';
        if (s.capabilities.calibrate === false && !(nxDeploy.measured(s.hardware,s.config) && s.hardware.cores === s.config.cores))
            return '请检查本机的 ae_calibrate 标定程序。';
        if (s.plan?.bunny_profile) return '请在调优页撤回已应用的策略，再预览标准配置。';
        return '';
    }
    function standard(c) {
        const v = c.inference;
        const keep = v?.stage_cuts?.length && v.model_id === nxOpt.QWEN && (v.mtp ?? 'engine') === 'engine' &&
            v.lookup == null && Object.keys(v).every(k => ['model_id','mtp','lookup','stage_cuts'].includes(k));
        return {...c, goal:'balanced', parallel:1, context:8192, max_tokens:512, kv_pool_tokens:0,
            kv_format:'f32', codec_policy:'baseline', inference:keep ? v : {}};
    }
    const canRestore = s => previous?.key === nxDeploy.key(s.config) && idle(s) && nxDeploy.clean(s);
    function prepare(s, restore) {
        const config = restore ? previous?.config : standard(s.config);
        const allowed = state => active(state) && !nx.busy() && (restore ? canRestore(state) : !setupIssue(state));
        if (!config || !allowed(s)) return;
        const before = nxDeploy.key(s.config), after = nxDeploy.key(config);
        const cuts = config.inference?.stage_cuts;
        const message = restore ? '用整备前的配置重新预览部署预算。' :
            '保留权重和硬件预算，切换到均衡、单路、8K 上下文、严格计算和 FP32 历史。关闭共享 KV 池，生成上限设为 512。' +
            (cuts ? '保留当前分层切点。' : '推理参数恢复默认。') + '预览后由你启动跑分。';
        nx.confirm(restore ? '恢复原配置' : '预览标准配置', message, '确认预览', () => {
            const now = nx.state;
            if (!allowed(now) || before !== nxDeploy.key(now.config)) return;
            if (!restore && before !== after) previous = {key:after, config:s.config};
            nxDeploy.preview(config);
        });
    }
    const ready = s => s.capabilities.benchmark && nxDeploy.current(s) && !setupIssue(s);
    function benchmark(s) {
        if (!ready(s) || nx.busy()) return;
        nx.confirm('开始标准跑分', '缺少标定时会自动测量。核验官方两片权重的 SHA-256 后，临时服务将占用所选显卡，预热并运行两道固定题，不读取你的对话。结果只保存在本机。', '开始跑分', () => {
            const now = nx.state;
            if (active(now) && !nx.busy() && ready(now) && nxDeploy.key(now.config) === nxDeploy.key(s.config))
                nx.act('benchmark', {config:now.config});
        });
    }
    function controls(s) {
        if (running(s,'benchmark')) return progress(s.task);
        const issue = setupIssue(s), canRun = ready(s);
        const target = !idle(s) ? '#runtime' : s.plan?.bunny_profile && nxDeploy.clean(s) ? '#tuning' : '#deploy';
        return html`<div class="row obs-controls">
            ${issue ? html`<a class="b" href="${target}">${target === '#runtime' ? '管理服务' : target === '#tuning' ? '查看调优' : '调整部署'} ${ic('arrow')}</a>
                <span class="small muted">${issue}</span>` :
                canRun ? html`<button class="b pri" id="obs-benchmark" ${attr('disabled',nx.busy())}>${ic('play')} 开始标准跑分</button>` :
                    html`<button class="b pri" id="obs-prepare" ${attr('disabled',nx.busy())}>${ic('settings')} 预览标准配置</button>
                        <span class="small muted">沿用当前硬件预算</span>`}
            ${canRestore(s) ? html`<button class="b sm" id="obs-restore" ${attr('disabled',nx.busy())}>恢复原配置</button>` : ''}
        </div>`;
    }
    function score(s) {
        const record = s.observations?.benchmark, cases = record?.report.benchmark.cases;
        const peak = cases && Math.max(...cases.map(c => c.total_ms));
        return html`<div class="ph"><span class="pi">02</span><h2>标准跑分</h2><span class="en">QWEN4-CODE-V1</span></div>
            <div class="row"><b>Qwen4 35B A3B</b><span class="tag">UD-Q6_K_XL</span><span class="tag">严格 · FP32 KV</span></div>
            <p class="note">核验官方两片权重的 SHA-256。按均衡、单路、8K 上下文预热后跑两道固定题，关闭思考，贪心生成，每题上限 128 tokens。缺少硬件标定时会自动补测。</p>
            ${controls(s)}
            ${cases ? html`<div class="obs-results"><span class="lab">上次跑分 · 每题总耗时</span>
                ${cases.map((c,i) => html`<div class="obs-case"><span>题 0${i + 1}</span>
                    <div class="bar ticks"><i class="${c.passed ? 'acc' : 'ghost'}" style="width:${fmt.pct(c.total_ms,peak)}%"></i></div>
                    <b>${fmt.sec(c.total_ms)} s</b><span class="tag" data-tone="${c.passed ? 'ok' : 'warn'}">${c.passed ? '通过' : '未通过'}</span></div>`)}
            </div>` : ''}`;
    }

    function reports(s) {
        return html`<div class="ph"><span class="pi">JSON</span><h2>本机报告</h2><span class="en">REPORTS</span></div>
            <p class="small muted">可逐项检查脱敏内容。Studio 不上传报告，公开贡献需手动提交 GitHub Issue。</p>
            ${Object.entries(names).map(([kind,name]) => {
                const item = localReport(s,kind);
                return html`<div class="obs-report">
                    <div><b>${name}</b> ${item ? html`<span class="lab">#${item.id.slice(0,12)}</span>` : ''}
                    <p class="small muted">${item ? cards(item.report) : kind === 'hardware' ? '等待本机标定' : '等待首次跑分'}</p></div>
                    ${item ? html`<button class="b sm" id="obs-preview-${kind}" aria-label="${name} · 预览与贡献">预览与贡献 ${ic('arrow')}</button>` : ''}
                </div>`;
            })}`;
    }

    // Show the same public snapshot that will be copied, even if a new measurement finishes.
    function fields(title, record, labels) {
        return html`<section class="obs-fields"><h3>${title}</h3><dl>${Object.entries(labels).map(([key,label]) => {
            const value = record[key];
            return html`<div><dt>${label}</dt><dd>${Array.isArray(value) ? value.join(' / ') :
                typeof value === 'boolean' ? value ? '通过' : '未通过' : value ?? '未测量'}</dd></div>`;
        })}</dl></section>`;
    }
    function contents(r) {
        const b = r.benchmark;
        return html`${fields('报告信息',r,{kind:'类别',format:'格式',engine:'引擎版本',platform:'系统',cores:'CPU 物理核'})}
            ${r.gpus.map((g,i) => fields('显卡 ' + (i+1),g,{name:'型号',sm:'SM',vram_mib:'显存 MiB（按 256 取整）',
                device_gbps:'显存读取 GB/s',fp32_tflops:'FP32 计算 TFLOPS',copy_gbps:'内存传到显卡 GB/s',mapped_gbps:'显卡直读内存 GB/s'}))}
            ${b ? html`${fields('跑分配置',b,{suite:'题组',model:'模型',weights:'权重版本',precision:'计算精度',kv:'KV 精度',
                context:'上下文',ram_mib:'内存预算 MiB',pinned_mib:'锁页内存 MiB',grants_mib:'各卡显存预算 MiB',layers:'各卡层数',
                window:'预填窗口',mtp:'MTP 上限',lookup:'查找上限',resident:'专家驻留层数'})}
                ${b.cases.map((c,i) => fields('题目 ' + (i+1),c,{passed:'答案核对',input_tokens:'输入 tokens',cached_tokens:'缓存命中 tokens',
                    output_tokens:'输出 tokens',prompt_ms:'预填 ms',decode_ms:'生成 ms',ttft_ms:'首字 ms',total_ms:'总耗时 ms'}))}` : ''}`;
    }

    function preview(kind) {
        const item = localReport(nx.state,kind);
        if (!item) return;
        const {report,raw,id} = item;
        nx.modal({title:names[kind] + ' · 预览与贡献', sec:'REPORT', wide:true, body:html`
            <div class="obs-preview stack">
                <p>下方列出了报告的全部字段。不含对话、文件路径、显卡序列号或设备地址。</p>
                ${contents(report)}
                <label class="obs-raw">原始 JSON
                    <textarea id="obs-raw" rows="5" readonly spellcheck="false">${raw}</textarea>
                </label>
                <div class="row">
                    <button class="b sm" id="obs-download">${ic('file')} 下载 JSON</button>
                    <button class="b sm" id="obs-copy">${ic('copy')} 复制 Issue 正文</button>
                    <span class="small muted" id="obs-copied" role="status"></span>
                </div>
                <textarea hidden id="obs-manual" aria-label="待复制的 Issue 正文" rows="4" readonly></textarea>
                <div class="obs-agreement">
                    <b>公开贡献 · 可选</b>
                    <p class="note">请复制正文，在 GitHub 新建页粘贴后自行提交。提交后，报告和你的 GitHub 账号都会公开显示。</p>
                    <label><input type="checkbox" id="obs-consent">
                        <span>我同意按观测站 MITNC-1.1 许可公开展示、再分发本报告，并将测量结果用于调优。</span></label>
                    <div class="row between">
                        <button class="b sm ghost" id="obs-license">查看许可 · MITNC-1.1 ↗</button>
                        <button class="b pri" id="obs-github" disabled>打开 GitHub ${ic('arrow')}</button>
                    </div>
                </div>
            </div>`});
        const consent = $('obs-consent'), github = $('obs-github');
        $('obs-license').onclick = () => open(repository + '/blob/main/LICENSE');
        consent.onchange = () => { github.disabled = !consent.checked; };
        github.onclick = () => {
            if (consent.checked) open(repository + '/issues/new?title=%5BObservation%5D%20' + kind);
        };
        $('obs-download').onclick = () => {
            const a = document.createElement('a');
            a.href = URL.createObjectURL(new Blob([raw],{type:'application/json'}));
            a.download = 'ae-' + kind + '-' + id.slice(0,12) + '.json';
            a.click();
            setTimeout(() => URL.revokeObjectURL(a.href), 1000);
        };
        $('obs-copy').onclick = async () => {
            const text = '```json\n' + raw + '\n```', status = $('obs-copied'), manual = $('obs-manual');
            try {
                await navigator.clipboard.writeText(text);
                status.textContent = '已复制，可直接粘贴。';
                manual.hidden = true;
            } catch {
                status.textContent = '请手动复制下方已选内容。';
                manual.value = text;
                manual.hidden = false;
                manual.focus();
                manual.select();
            }
        };
    }

    function community(s) {
        const c = s.community, on = c.enabled;
        return html`<div class="ph"><span class="pi">NET</span><h2>社区数据</h2>
            <div class="tools"><button class="b sm obs-switch" role="switch" aria-checked="${on}" id="obs-community"
                ${attr('disabled',nx.busy())}>${on ? '关闭社区数据' : '启用社区数据'}</button></div></div>
            ${on ? html`<div class="row"><span class="tag" data-tone="ok">已启用</span>
                    <span>缓存 ${fmt.num(c.count)} 条 · 匹配 ${fmt.num(c.matched)} 条</span></div>
                    <p class="note">${c.message}</p>` :
                html`<p class="small muted">默认关闭。启用时从观测站下载公开记录，在本机匹配相近配置。不会上传本机数据或自动刷新。</p>`}
            <div class="row obs-controls">
                ${on ? html`<button class="b sm" id="obs-refresh" ${attr('disabled',nx.busy())}>${ic('refresh')} 刷新社区数据</button>` : ''}
            </div>`;
    }
    function toggle(enabled) {
        const change = () => { if (active(nx.state) && !nx.busy()) nx.act('community',{enabled}); };
        if (!enabled) return change();
        nx.confirm('启用社区数据', '将从 keqinjian.github.io 下载一次公开记录，保存在本机供推荐和调优参考。不会发送你的报告。之后可手动刷新，关闭时清除本机缓存。', '启用并下载', change);
    }

    function mount(node) {
        root = node;
        root.innerHTML = esc(html`<div id="obs-view" class="stack">
            <section class="p dark obs-header" id="obs-header"></section>
            <div class="obs-panels">
                <div class="stack"><section class="p" id="obs-hardware"></section><section class="p" id="obs-score"></section></div>
                <div class="stack"><section class="p" id="obs-reports"></section>
                    <details class="p flat obs-preferences"><summary>社区数据设置</summary><div id="obs-catalog"></div></details>
                    <div class="row between"><a class="b sm ghost" href="#tuning">← 返回调优</a>
                        <button class="b sm" id="obs-site">浏览公开实测 ↗</button></div>
                </div>
            </div>
        </div><section class="p" id="obs-info" hidden></section>`);
        root.addEventListener('click', event => {
            const btn = event.target.closest('button'), s = nx.state;
            if (!btn || btn.disabled || !active(s)) return;
            switch (btn.id) {
                case 'obs-calibrate': return nxDeploy.calibrate();
                case 'obs-prepare': return prepare(s,false);
                case 'obs-restore': return prepare(s,true);
                case 'obs-benchmark': return benchmark(s);
                case 'obs-preview-hardware': return preview('hardware');
                case 'obs-preview-benchmark': return preview('benchmark');
                case 'obs-community': return toggle(!s.community.enabled);
                case 'obs-refresh': return nx.act('community',{enabled:true});
                case 'obs-site': return open(site);
            }
        });
    }
    function render(s) {
        if (!root || !s) return;
        const info = root.querySelector('#obs-info');
        info.hidden = !!active(s);
        root.querySelector('#obs-view').hidden = !active(s);
        if (!active(s)) return write(info,html`<div class="ph"><span class="pi">OBS</span><h2>观测站</h2>
            <span class="en">OBSERVATORY</span></div><p>${window.nxDemo?.active ? '演示模式只读，不运行测量或连接社区。' : '请升级本机管理端以启用观测站。'}</p>
            <p class="note">连接支持观测站的本机引擎后，可标定显卡、运行 Qwen4 标准跑分、检查脱敏报告，并自行决定是否公开贡献或下载社区数据。</p>`);
        if (previous && !nx.busy() && previous.key !== nxDeploy.key(s.config)) previous = null;
        const c = nxDeploy.base(s);
        write(root.querySelector('#obs-header'),header(s,c));
        write(root.querySelector('#obs-hardware'),hardware(s,c));
        write(root.querySelector('#obs-score'),score(s));
        write(root.querySelector('#obs-reports'),reports(s));
        write(root.querySelector('#obs-catalog'),community(s));
    }
    return {mount,render};
})());
