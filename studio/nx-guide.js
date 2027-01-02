'use strict';

// Keep one deployment draft. The guide reveals the same controls in smaller groups.
const nxGuide = (() => {
    const root = $('nx-guide'), help = $('nx-help'), main = $('nx-main');
    const steps = ['模型文件','选择显卡','配置预算','确认启动','首次对话'];
    const samples = ['用一句话介绍你自己。', '用一个生活中的例子解释什么是熵。', '写一个 Python 函数，合并两个有序列表。'];
    const cookie = 'ae_nx_guide_v1';
    const practice = !!nxDemo.lesson;
    let hidden = false, page = practice ? 1 : 0, report, selected, receipt, preferBoost = true;
    try { hidden = document.cookie.split('; ').includes(cookie + '=off'); } catch { /* local preview */ }
    if (practice) hidden = false;
    const lesson = nxLesson(practice, move);
    const rehearse = html`<a class="b pri" href="?demo&amp;lesson#deploy" target="_blank" rel="noopener">
        ${ic('arrow')} 免下载演练</a>`;

    function remember(off) {
        hidden = off;
        if (!nx.file && !window.nxDemo?.active)
            document.cookie = `${cookie}=off; Max-Age=${off ? 31536000 : 0}; Path=/; SameSite=Strict`;
    }
    function move(n) {
        page = n;
        const view = n === 5 ? 'runtime' : n ? 'deploy' : 'overview';
        if (view !== nx.view) location.hash = view;
        else nx.paint();
        requestAnimationFrame(() => {
            if (!$('nx-lesson').hidden) return;
            $('ng-title')?.focus({preventScroll:true});
            window.scrollTo(0, 0);
        });
    }
    function close() {
        if (practice) return nxDemo.leave();
        lesson.stop();
        remember(true);
        page = 0;
        if (main.dataset.setup) nxQuick.show('pro');
        else nx.paint();
        help.focus({preventScroll:true});
    }
    function startGuide() {
        const s = nx.state;
        if (!s) return;
        remember(false);
        lesson.start();
        if (!nxFacts.canStart(s)) return move(5);
        nxQuick.useChoice();
        move(page && page < 5 ? page : nxDeploy.current(s) ? 4 : 1);
    }
    function begin() {
        if (!nx.state) return;
        if (practice) return startGuide();
        nx.modal({title:'跟着做一次', sec:'新手引导 / FIRST RUN',
            body:html`<p>用示例模型和模拟显卡练习选卡、预览预算和对话。完成或退出演练后，工作台会重新读取本机设备。</p>
                ${rehearse}`,
            actions:[{label:'取消'}, {label:nxFacts.canStart(nx.state) ? '继续部署' : '引导我发消息', run:startGuide}]});
    }
    help.onclick = () => {
        if (root.hidden || nx.view === 'overview') return begin();
        startGuide();
    };

    const button = (id, text, primary = false, disabled = false) => html`<button type="button" class="b ${primary ? 'pri' : ''}"
        data-go="${id}" ${attr('disabled', disabled)}>${text}${primary ? ic('arrow') : ''}</button>`;
    const skip = label => html`<button type="button" class="b ghost sm" id="ng-skip" data-go="close">${label}${ic('close')}</button>`;
    const metric = (label,value) => html`<div><span>${label}</span><b>${value}</b></div>`;
    const total = c => fmt.mibGiB(c.gpus.reduce((sum,g) => sum + g.vram_mib, 0)) + ' GiB';
    const primary = (s,c) => fmt.gpu(s.devices.find(d => d.gpu === c.gpus[0]?.gpu) || c.gpus[0]);
    const ready = s => s.capabilities.engine && s.capabilities.server && s.devices.length;

    function welcome(s,c) {
        const resume = page && page < 5;
        return html`<div class="ng-invite">
            <div class="ng-mark"><i class="tape"></i>新手引导 <span> / FIRST RUN</span></div>
            ${rehearse}
            ${ready(s) ? button('weights', resume ? '继续 · ' + steps[page-1] : '引导我部署本机权重') : button('diagnostics','本机诊断')}
            ${skip('收起')}
        </div>`;
    }
    // Only a new, checked weight gets the first-run preference. A saved deployment,
    // a recommendation selected by the operator and manual settings keep their tier.
    const checkedWeight = c => report?.path === c.weights && report.status === 'ok' ? report : null;
    function fresh(s,c) {
        return report?.path === c.weights && report.status === 'ok' && report.model_id === nxOpt.QWEN &&
            c.weights !== s.config.weights && !report.demo && selected?.path !== c.weights &&
            !nxOpt.custom(c) && c.codec_policy === 'baseline' && (c.gpus.length === 1 || (c.gpus.length === 2 && c.parallel === 1));
    }
    function wizard(s,c) {
        const count = c.gpus.length, checked = report?.path === c.weights ? report : null;
        const valid = checked?.status === 'ok';
        const iq3 = nxOpt.isIQ3XXS(s,c);
        const flash = valid && report.model_id === nxOpt.FLASH;
        const recommended = valid && [nxOpt.QWEN, nxOpt.FLASH].includes(report.model_id) && $('dp-recommend');
        const measurement = nxDeploy.hardwareFor(s,c);
        const firstMeasure = nxDeploy.needsMeasurement(s,c);
        const budgetHint = measurement?.demo ? '这是模拟数据。选择推荐方案后，可以继续调整预算再预览。' :
            measurement ? '已测量这组显卡。比较推荐方案，看看各自的显存和内存用量。' :
            s.capabilities.calibrate ? '可先测量本机，让推荐参考显卡的实际速度。选好方案后还能调整预算。' :
            '第一次使用建议先比较推荐方案。选择后可以修改预算再预览。';
        const chosen = selected?.key === nxDeploy.key(c) ? selected.name : '';
        const first = page === 3 && fresh(s,c), readyPlan = page === 4 && nxDeploy.current(s);
        const quick = readyPlan && nxTuning.firstQuick(s);
        const tier = nxOpt.mixed(c) ? 'Boost · ' + c.inference.matmul : '严格计算';
        const switchTier = readyPlan && s.plan.model_id === nxOpt.QWEN &&
            (nxOpt.mixed(c) || !nxOpt.performanceIssue(c, s, nxOpt.QWEN));
        const titles = ['从哪里加载模型？','让哪些显卡参与？','为你的任务分配资源','最后核对一次'];
        const hints = [practice ? '使用示例文件完成演练。所有设备、速度和回复均为模拟数据。' :
            '已有 GGUF 就选文件或整个分片目录，也可以准备模型权重。Flash Next 需要匹配的主权重与 PLE。',
            iq3 ? 'IQ3 实验档使用单卡。选一张空闲显存充足的卡，给桌面和其他程序留些余量。' :
                '先选空闲显存充足的卡。多卡时可调整顺序，第一张为主卡。拖动滑块给桌面和其他程序留些余量。',
            flash ? 'Flash Next 建议先用日常单路，比较原生预算方案。可选 RT 草稿留待部署成功后配置。' : iq3 ? 'IQ3 先用「日常 8K」单路。比较推荐方案时，留意主存权重、锁页上限和 MTP。' : recommended ? budgetHint :
                '先用日常 8K 跑通一条对话。处理长文可增大上下文，多人使用可增加并发，两者都会增加内存开销。',
            quick ? '推荐先用两轮本机任务比较首问和追问速度，再由你选择是否应用。也可以直接启动。' :
                '计划显存是引擎预计使用的容量。确认后才会装载权重，装载完成即可发送消息。'];
        const stats = [valid && report.model_id ? nxOpt.name(report.model_id) : fmt.base(c.weights) || '待选择', count ? count + ' 张 · ' + total(c) : '未选择',
            chosen || fmt.tokens(c.context) + ' · ' + c.parallel + ' 路', nxDeploy.current(s) ? fmt.mem(s.plan.vram_bytes) : '待核算', '本机服务'];
        const previous = page > 1 ? button('back','上一步',false,nx.busy()) : '';
        const message = !valid && checked?.message;
        const stale = nxOpt.inventoryIssue(s);
        const problem = page === 1 ? message : stale || (page === 2 ? nxOpt.gpuIssue(s,c) : page === 3 ? nxOpt.problem(s,c) : '');
        const summary = page === 1 ? '核对分片、文件头与已支持的模型布局。' :
            page === 2 ? (count ? '主卡 · ' + primary(s,c) : '') : page === 3 ? (chosen ? '已填入 · ' + chosen : '预览后仍可调整') :
            tier + ' · ' + fmt.tokens(c.context) + ' 上下文 · ' + c.parallel + ' 路';
        const actions = [
            button('check', nx.busy() ? '正在处理…' : '检查权重并继续',true,nx.busy() || !c.weights),
            button('budget','配置预算',true,nx.busy() || !!problem),
            html`${recommended ? button('compare',firstMeasure ? '测量并推荐' : count > 1 ? '比较推荐方案' : '比较三档推荐',!chosen,nx.busy() || !!stale) : ''}
                ${button('preview', '预览预算',!recommended || chosen,nx.busy() || !!problem)}`,
            html`${button('start',quick ? '直接启动' : '启动服务',!quick,$('dp-start').disabled)}
                ${quick ? button('quick','快速实测 · 约 2–3 分钟',true,nx.busy() || !!stale) : ''}`
        ];
        write('ng-actions',html`<div role="status" class="${problem ? 'warn' : 'muted'}">${problem || summary}</div>
            <div class="row">${previous}${actions[page-1]}</div>`);
        return html`<div class="ng-side">
            <div class="ng-mark">${practice ? '模拟演练' : '新手引导'} <span> / 0${page} OF 05</span></div>
            <h2 id="ng-title" tabindex="-1">${titles[page-1]}</h2>
            <p>${hints[page-1]}</p>
            ${first ? html`<div class="ng-tier">
                <div class="seg" role="group" aria-label="首次预览计算档">
                    <button type="button" data-go="prefer-boost" aria-pressed="${preferBoost}" ${attr('disabled',nx.busy())}>Boost 优先</button>
                    <button type="button" data-go="prefer-strict" aria-pressed="${!preferBoost}" ${attr('disabled',nx.busy())}>严格计算</button>
                </div><small>${preferBoost ? '预览时优先混合精度，硬件不支持时采用严格档。' : '直接预览使用严格档。'}</small>
            </div>` : ''}
            ${switchTier ? html`<div class="ng-tier">
                <button class="b sm" type="button" data-go="switch-tier" ${attr('disabled',nx.busy())}>
                    ${ic('settings')} ${nxOpt.mixed(c) ? '改用严格计算' : '改用 Boost'}</button>
                <small>${nxOpt.mixed(c) ? '混合精度可加快预填，回答可能变化。' : '切换计算档会重新预览显存预算。'}</small>
            </div>` : ''}
            <ol>${steps.map((label,i) => html`<li><button type="button" data-go="${i+1}" ${attr('disabled', i+1 >= page || nx.busy())}
                ${i+1 === page ? html`aria-current="step"` : ''}>
                <b>${i+1 < page ? ic('check') : '0'+(i+1)}</b><span>${label}<small>${stats[i]}</small></span>
                ${i+1 < page ? ic('arrow') : ''}</button></li>`)}</ol>
            ${valid && !report.demo && page > 1 ? html`<div class="ng-proof">${ic('check')}${report.tensors ? report.quantization + ' · ' + report.tensors + ' 个张量' : 'GGUF 文件头通过检查'}
                <small>${report.shards} 个文件 · ${fmt.mibGiB(report.total_mib)} GiB</small></div>` : ''}
            <div class="row ng-tools">${button('spot','逐步提示')}${skip('切换到完整部署')}</div>
        </div>`;
    }
    function chat(s) {
        const online = s.service.status === 'ok';
        if (receipt && receipt.incarnation !== s.service.incarnation) receipt = null;
        if (receipt && !receipt.row) receipt.row = s.recent.find(r => r.id === receipt.request_id);
        const row = receipt?.row;
        return html`<div class="ng-chat"><div class="ng-mark">${row ? '引导完成' : '新手引导'} <span> / 05 OF 05</span></div>
            ${skip(practice ? '返回本机' : row ? '完成引导' : '退出引导')}
            <h2 id="ng-title" tabindex="-1">${row ? practice ? '模拟对话已完成' : '你的模型已答复' : online ? '发送第一条消息' : L.service[s.service.status]}</h2>
            ${row ? html`<div class="ng-spec">${metric('首字时间',fmt.num(receipt.first_answer_ms) + ' ms')}
                    ${metric('输出',fmt.num(row.output_tokens) + ' token')}${metric('生成速度',fmt.dec(row.decode_tps,1) + ' tok/s')}
                    ${button('recent','查看请求剖面')}${button('api','接入 DSH')}</div>` :
                online ? html`<p>选一条示例填到下方，修改后按 Ctrl + Enter 发送。</p>
                <div class="row">${['打个招呼','解释概念','写段代码'].map((label,i) => button('sample'+i,label,false,nx.busy()))}
                    ${button('prompt','自己提问',true,nx.busy())}</div>` :
                html`<p>${s.service.status === 'loading' ? '正在装载权重，完成后这里会出现示例问题。' : '请在下方查看服务状态，恢复服务后继续。'}</p>`}
        </div>`;
    }

    function render(s) {
        help.hidden = !s;
        const deploy = nx.view === 'deploy', runtime = nx.view === 'runtime';
        if (s && selected && selected.inventory !== nxDeploy.inventoryKey(s)) selected = null;
        if (s && page === 5 && nxFacts.canStart(s)) { page = 0; receipt = null; }
        if (s && page === 4 && !nxDeploy.current(s)) page = 3;
        if (s && page === 3 && nxOpt.gpuIssue(s,nxDeploy.base(s))) page = 2;
        const focus = s && !hidden && deploy && page > 0 && page < 5 &&
            (nxFacts.canStart(s) || (page === 4 && s.task?.action === 'start' && nx.busy()));
        if (focus) main.dataset.setup = ['','model','cards','budget','plan'][page];
        else delete main.dataset.setup;
        if ($('ng-actions')) $('ng-actions').hidden = !focus;
        root.hidden = !s || hidden || !(focus || (nx.view === 'overview' && nxFacts.canStart(s)) || (runtime && page && !nxFacts.canStart(s)));
        help.setAttribute('aria-expanded', String(!root.hidden));
        if (root.hidden) {
            // During startup the service can be ready one frame before the runtime view mounts.
            const starting = deploy && page === 4 && s?.task?.action === 'start';
            if (!starting && (s || !practice)) lesson.stop();
            return;
        }
        const c = nxDeploy.base(s);
        if (runtime) page = 5;
        write(root, focus ? wizard(s,c) : runtime ? chat(s) : welcome(s,c));
        lesson.sync(focus || runtime ? page : 0, c, receipt?.row);
    }

    function check() {
        const path = nxDeploy.base(nx.state).weights;
        if (!path || nx.busy()) return;
        if (window.nxDemo?.active) {
            report = {path,status:'ok',model_id:nxOpt.QWEN,demo:true};
            return move(2);
        }
        nx.act('check_weights',{weights:path}, task => {
            if (!nx.state || page !== 1 || nx.view !== 'deploy' || hidden || path !== nxDeploy.base(nx.state).weights) return;
            report = {path,...(task.status === 'done' ? task.result : {message:task.message})};
            if (report.status === 'ok') {
                if (report.model_id === nxOpt.FLASH) {
                    const cfg = structuredClone(nxDeploy.base(nx.state));
                    // A checked existing Flash configuration can keep an explicitly
                    // chosen RT draft. A newly selected or stale Qwen config cannot.
                    if (cfg.inference?.model_id !== nxOpt.FLASH) {
                        cfg.inference = {}; cfg.codec_policy = 'baseline'; cfg.kv_format = 'f32';
                        cfg.parallel = 1;
                    } else if (!(cfg.inference.duet && cfg.parallel === 2)) cfg.parallel = 1;
                    cfg.kv_pool_tokens = 0;
                    cfg.context = Math.min(cfg.context, 262144);
                    cfg.max_tokens = Math.min(cfg.max_tokens, cfg.context - 1);
                    nxDeploy.apply(cfg);
                }
                move(2);
            }
        });
    }
    function advance() {
        if (!main.dataset.setup) return false;
        // Editing a budget and pressing Enter should preview it, never start a calibration.
        $('ng-actions').querySelector(page === 3 ? '[data-go="preview"]' : '.pri')?.click();
        return true;
    }
    function adopted(name, originalPath) {
        if (main.dataset.setup !== 'budget') return false;
        const config = nxDeploy.base(nx.state);
        // The native recommendation canonicalizes the checked path on Windows.
        if (report && report.path === originalPath) report.path = config.weights;
        selected = {name, path:config.weights, inventory:nxDeploy.inventoryKey(nx.state), key:nxDeploy.key(config)};
        render(nx.state);
        $('ng-actions').querySelector('[data-go="preview"]').focus();
        return true;
    }
    function quoted() {
        if (main.dataset.setup === 'budget') move(4);
    }
    function click(event) {
        const action = event.target.closest('[data-go]')?.dataset.go;
        if (!action) return;
        if (action === 'close') return close();
        if (action === 'diagnostics') return $('nx-link').click();
        if (action === 'weights' || action === 'spot') return startGuide();
        if (action === 'download') { move(1); return nxDownload.open(); }
        if (action === 'back') return move(page-1);
        if (Number(action)) return move(Number(action));
        if (action === 'check') return check();
        if (action === 'budget') {
            if (!nxOpt.gpuIssue(nx.state,nxDeploy.base(nx.state))) move(3);
            return;
        }
        if (action === 'compare') return nxDeploy.guideRecommendation();
        if (action === 'prefer-boost' || action === 'prefer-strict') {
            preferBoost = action === 'prefer-boost';
            return render(nx.state);
        }
        if (action === 'preview') return nxDeploy.quote(null, {preferBoost:preferBoost && fresh(nx.state,nxDeploy.base(nx.state))});
        if (action === 'switch-tier') return nxDeploy.compute(!nxOpt.mixed(nx.state.config));
        if (action === 'quick') return nxTuning.quickRun(nx.state, true);
        if (action === 'start') return nxDeploy.start();
        if (action === 'recent') return nxXray.detail(receipt.row);
        if (action === 'api') return nxApi.open();
        const area = $('rt-prompt');
        if (action.startsWith('sample')) {
            if (area.value && !samples.includes(area.value)) nx.notice('已保留你输入的内容。清空输入框后即可填入示例。');
            else {
                area.value = samples[Number(action.slice(-1))];
                area.dispatchEvent(new Event('input', {bubbles:true}));
            }
        }
        area.focus({preventScroll:true});
        area.scrollIntoView({block:'center'});
    }
    root.onclick = click;
    $('v-deploy').addEventListener('click', event => {
        if (event.target.closest('#ng-actions')) click(event);
    });
    function reveal(field) {
        if (!main.dataset.setup) return;
        if (field.closest('#dp-model')) move(1);
        else if (field.closest('#dp-cards')) move(2);
        else if (field.closest('#dp-budget')) move(3);
        else close();
    }
    function answered(s) {
        if (!hidden && page === 5) {
            const {request_id, first_answer_ms} = s.task.result;
            receipt = {request_id, first_answer_ms, incarnation:s.service.incarnation};
        }
    }
    return {begin, render, advance, adopted, quoted, reveal, answered,
        checkedModel:c => checkedWeight(c)?.model_id, checkedVariant:c => checkedWeight(c)?.variant,
        boostPreferred:() => main.dataset.setup !== 'budget' || preferBoost};
})();
