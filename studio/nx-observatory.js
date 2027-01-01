'use strict';

// Standard tests and optional sharing live alongside local tuning.
const nxObservatory = (() => {
    const repository = 'https://github.com/keqinjian/Anti-Entropy-Observatory';
    const site = 'https://keqinjian.github.io/Anti-Entropy-Observatory/';
    const names = {hardware:'硬件标定', benchmark:'标准跑分'};
    const active = s => s?.capabilities.observatory && !window.nxDemo?.active;
    const idle = s => ['unloaded','stopped'].includes(s.service.status);
    const running = (s, action) => s.task?.status === 'running' && s.task.action === action;
    const cards = report => report.gpus.map(g => g.name).join(' + ');
    const localReport = (s, kind) => kind === 'hardware' && s.hardware?.source !== 'local' ? null : s.observations?.[kind];
    const open = url => window.open(url, '_blank', 'noopener,noreferrer');
    const hasHardware = s => active(s) && !!localReport(s,'hardware');
    let previous;

    function progress(task) {
        return html`<div class="row between obs-progress">
            <span role="status"><i class="spin"></i> ${task.events?.at(-1)?.message || task.message || '正在准备…'}</span>
            ${task.action === 'benchmark' ? html`<button class="b sm dan" data-cancel-task="${task.id}">取消跑分</button>` : ''}
        </div>`;
    }

    function setupIssue(s) {
        if (s.capabilities.observatory_reason) return s.capabilities.observatory_reason;
        if (!idle(s)) return '请先卸载模型或停止服务。';
        if (!nxDeploy.clean(s)) return '部署页有未预览的修改，请先预览或撤销。';
        if (s.capabilities.server === false) return '标准跑分需要带服务支持的引擎。';
        if (nxOpt.isIQ3XXS(s)) return '标准跑分请使用 UD-Q6_K_XL。';
        if (!s.config.weights || (nxOpt.modelOf(s) && nxOpt.modelOf(s) !== nxOpt.QWEN))
            return '请选择 Qwen4 35B A3B 官方两片权重。';
        if (s.config.cores < 2 || !s.config.gpus.length) return '请至少分配 2 个 CPU 物理核和 1 张显卡。';
        if (s.capabilities.calibrate === false && !(nxDeploy.measured(s.hardware,s.config) && s.hardware.cores === s.config.cores))
            return '请检查本机的 ae_calibrate 标定程序。';
        if (s.plan?.bunny_profile) return '请先撤回已应用的策略，再预览标准配置。';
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
        const issue = setupIssue(s);
        if (issue) return html`<p class="small muted">${issue}
            ${s.capabilities.observatory_reason ? '' : !idle(s) ? html`<a href="#runtime">管理服务 ↗</a>` :
                s.plan?.bunny_profile && nxDeploy.clean(s) ? '' : html`<a href="#deploy">调整部署 ↗</a>`}</p>`;
        return ready(s) ? html`<button class="b sm" id="obs-benchmark" ${attr('disabled',nx.busy())}>${ic('play')} 开始测试</button>` :
            html`<button class="b sm" id="obs-prepare" ${attr('disabled',nx.busy())}>预览标准配置</button>`;
    }

    function score(s) {
        const item = localReport(s,'benchmark'), m = item?.metrics;
        return html`<div class="ph"><span class="pi">STD</span><h2>标准性能测试</h2></div>
            <div class="row between"><span class="small muted">Qwen4 · 单路 · 8K</span>${controls(s)}</div>
            ${canRestore(s) && !running(s,'benchmark') ? html`<button class="b sm" id="obs-restore" ${attr('disabled',nx.busy())}>恢复原配置</button>` : ''}
            ${m ? html`<div class="row between small muted"><span>上次 · ${cards(item.report)}</span>
                    <span class="tag" data-tone="${m.passed === 2 ? 'ok' : 'warn'}">通过 ${m.passed} / 2</span></div>
                <div class="obs-stats">${[['预填',m.prefill,'tok/s'],['生成',m.decode,'tok/s'],['平均首字',m.ttft_ms,'ms']].map(
                    ([label,value,unit]) => html`<div><span>${label}</span><b>${fmt.dec(value,1)}</b><small>${unit}</small></div>`)}</div>` : ''}
            <div class="row between obs-actions">
                <button class="b sm ghost" id="obs-details">${m ? '查看详情' : '测试说明'}</button>
                ${m ? html`<button class="b sm" id="obs-preview-benchmark">贡献实测</button>` : ''}
                <a class="b sm ghost" id="obs-site" href="${site}" target="_blank" rel="noopener noreferrer">${ic('observatory')} 社区对照 ↗</a>
            </div>`;
    }

    function details() {
        const item = localReport(nx.state,'benchmark');
        nx.modal({title:'标准性能测试', sec:'QWEN4-CODE-V1', body:html`<div class="obs-preview stack">
            <p>Qwen4 35B A3B · UD-Q6_K_XL。校验两片权重的 SHA-256，按均衡、单路、8K 上下文、严格计算和 FP32 KV 预热。关闭思考，贪心生成两道固定题，每题最多 128 tokens。</p>
            ${item ? html`<b>${cards(item.report)} · 两题共 ${fmt.sec(item.metrics.total_ms)} s</b>
                ${timings(item.report.benchmark)}
                <details class="fold"><summary>硬件和测试配置</summary>${contents(item.report)}</details>` : ''}
        </div>`});
    }

    // Show the same public snapshot that will be copied, even if a new measurement finishes.
    function fields(title, record, labels) {
        return html`<section class="obs-fields"><h3>${title}</h3><dl>${Object.entries(labels).map(([key,label]) => {
            const value = record[key];
            return html`<div><dt>${label}</dt><dd>${Array.isArray(value) ? value.join(' / ') :
                typeof value === 'boolean' ? value ? '通过' : '未通过' : value ?? '未测量'}</dd></div>`;
        })}</dl></section>`;
    }
    function timings(b) {
        return b.cases.map((c,i) => fields('题目 ' + (i+1),c,{passed:'答案核对',input_tokens:'输入 tokens',cached_tokens:'缓存命中 tokens',
            output_tokens:'输出 tokens',prompt_ms:'预填 ms',decode_ms:'生成 ms',ttft_ms:'首字 ms',total_ms:'总耗时 ms'}));
    }
    function contents(r) {
        const b = r.benchmark;
        return html`${fields('报告信息',r,{kind:'类别',format:'格式',engine:'引擎版本',platform:'系统',cores:'CPU 物理核'})}
            ${r.gpus.map((g,i) => fields('显卡 ' + (i+1),g,{name:'型号',sm:'SM',vram_mib:'显存 MiB（按 256 取整）',
                device_gbps:'显存读取 GB/s',fp32_tflops:'FP32 计算 TFLOPS',copy_gbps:'内存传到显卡 GB/s',mapped_gbps:'显卡直读内存 GB/s'}))}
            ${b ? fields('跑分配置',b,{suite:'题组',model:'模型',weights:'权重版本',precision:'计算精度',kv:'KV 精度',
                context:'上下文',ram_mib:'内存预算 MiB',pinned_mib:'锁页内存 MiB',grants_mib:'各卡显存预算 MiB',layers:'各卡层数',
                window:'预填窗口',mtp:'MTP 上限',lookup:'查找上限',resident:'专家驻留层数'}) : ''}`;
    }

    function preview(kind) {
        const item = localReport(nx.state,kind);
        if (!item) return;
        const {report,raw,id} = item;
        nx.modal({title:names[kind] + ' · 预览与贡献', sec:'REPORT', wide:true, body:html`
            <div class="obs-preview stack">
                <p>下方列出了报告的全部字段。不含对话、文件路径、显卡序列号或设备地址。</p>
                ${contents(report)}
                ${report.benchmark ? timings(report.benchmark) : ''}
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
        const c = s.community;
        return html`<p class="small muted">${c.enabled ? c.message : '下载公开记录，在本机匹配相近配置供自动调优参考。不会上传本机数据。'}</p>
            ${c.enabled ? html`<p class="small">缓存 ${fmt.num(c.count)} 条 · 匹配 ${fmt.num(c.matched)} 条</p>` : ''}
            <div class="row"><button class="b sm obs-switch" role="switch" aria-label="使用社区经验" aria-checked="${c.enabled}"
                id="obs-community" ${attr('disabled',nx.busy())}>${c.enabled ? '关闭' : '启用社区经验'}</button>
                ${c.enabled ? html`<button class="b sm" id="obs-refresh" ${attr('disabled',nx.busy())}>${ic('refresh')} 刷新</button>` : ''}
            </div>`;
    }
    function toggle(enabled) {
        const change = () => { if (active(nx.state) && !nx.busy()) nx.act('community',{enabled}); };
        if (!enabled) return change();
        nx.confirm('启用社区数据', '将从 keqinjian.github.io 下载一次公开记录，保存在本机供推荐和调优参考。不会发送你的报告。之后可手动刷新，关闭时清除本机缓存。', '启用并下载', change);
    }

    function mount(root) {
        write('tn-benchmark',html`<div id="obs-score"></div>
            <details class="fold obs-preferences"><summary>社区经验 <span id="obs-status"></span></summary>
                <div id="obs-catalog"></div>
            </details>`);
        root.addEventListener('click', event => {
            const btn = event.target.closest('button'), s = nx.state;
            if (!btn || btn.disabled || !active(s)) return;
            switch (btn.id) {
                case 'obs-details': return details();
                case 'obs-prepare': return prepare(s,false);
                case 'obs-restore': return prepare(s,true);
                case 'obs-benchmark': return benchmark(s);
                case 'obs-preview-hardware': return preview('hardware');
                case 'obs-preview-benchmark': return preview('benchmark');
                case 'obs-community': return toggle(!s.community.enabled);
                case 'obs-refresh': return nx.act('community',{enabled:true});
            }
        });
    }
    function render(s) {
        $('tn-benchmark').hidden = !active(s);
        if (!active(s)) return;
        if (previous && !nx.busy() && previous.key !== nxDeploy.key(s.config)) previous = null;
        write('obs-score',score(s));
        write('obs-status',s.community.enabled ? '已启用' : '已关闭');
        write('obs-catalog',community(s));
    }
    return {mount,render,hasHardware};
})();
