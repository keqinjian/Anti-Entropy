'use strict';

// The server owns the preview. Start only the configuration it returned.
const nxLaunch = (() => {
    const {key} = nxDeploy;
    const stale = '服务或部署设置已变化，请重新核对方案。';
    let status = {phase:'idle', message:'', busy:false, error:false};
    function update(phase, message) {
        status = {phase, message, busy:!['idle','done','error'].includes(phase), error:phase === 'error'};
        if (status.error) nx.notice(message);
        nx.paint();
    }
    function step(action, args, message) {
        const inventory = nxDeploy.inventoryKey(nx.state);
        if (nxOpt.inventoryIssue(nx.state)) throw Error(nxOpt.inventoryIssue(nx.state));
        update(action === 'check_weights' ? 'check' : action, message);
        return new Promise((resolve, reject) => {
            nx.act(action, args, task => {
                if (task.status !== 'done') reject(Object.assign(Error(task.message || '任务未完成。'), {code:task.code}));
                else if (nxOpt.inventoryIssue(nx.state) || nxDeploy.inventoryKey(nx.state) !== inventory) reject(Error(stale));
                else resolve(task.result);
            }).then(id => { if (!id) reject(Error(stale)); }, reject);
        });
    }
    // Match the host's RAM headroom. Q6 can split layers, IQ3 needs one GPU.
    function defaults(s, weights = '', variant, modelId) {
        const flash = modelId === nxOpt.FLASH || variant === 'flash_q8g_iq3_s';
        const host = s.host, reserve = 256;
        const free = Math.floor(host.available_bytes / 2**20);
        // Flash's 48 layers of experts need about 47 GiB before staging.
        const cap = (flash ? 50 : 26) * 1024;
        const ram = host.available_bytes == null ? Math.min(16384, Math.floor((host.ram_bytes ?? 32 * 2**30) / 2**21)) :
            Math.max(1, Math.min(cap, Math.max(Math.floor(free / 2), free - 6144)));
        const cards = s.devices.map(d => {
            // The inventory can predate a load or reflect a running service.
            // The recommender probes again and prices the actual available room.
            const previous = s.service.config?.gpus.find(g => g.gpu === d.gpu)?.vram_mib || 0;
            const room = Math.max(nxDeploy.gpuRoom(d, reserve), Math.min(previous, Math.floor(d.vram_bytes / 2**20) - reserve));
            const caps = nxOpt.deviceCaps(d);
            return {gpu:d.gpu, sm:d.sm || 0, vram_mib:room, preferred:!!(flash ? caps.flash_boost : caps.qwen_boost)};
        })
            .filter(d => d.vram_mib > 0 && (!flash || d.preferred))
            .sort((a,b) => b.preferred - a.preferred || b.vram_mib - a.vram_mib || b.sm - a.sm);
        const gpus = [];
        let total = 0;
        for (const {gpu, preferred, vram_mib} of cards) {
            if (gpus.length && (flash ? gpus.length >= 2 :
                variant !== 'q6_k_xl' || !preferred || gpus.length === 4 || total >= 30 * 1024)) break;
            gpus.push({gpu, vram_mib});
            total += vram_mib;
        }
        // Leave room for a follow-up even when the first answer uses the full allowance.
        const context = variant === 'q6_k_xl' && total >= 40 * 1024 ? 32768 : total >= 20 * 1024 ? 16384 : 8192;
        return {weights, gpus, cores:Math.min(8, host.physical_cores || 4), ram_mib:ram, pinned_mib:Math.min(128, ram),
            reserve_mib:reserve, context, max_tokens:context / 4, parallel:1, kv_pool_tokens:0, goal:'balanced',
            codec_policy:'baseline', kv_format:'f32', inference:{}, port:0};
    }
    const retainPort = (s,c) => !c.port && s.service.port && key(c) !== key(s.service.config) ?
        {...c, port:s.service.port} : c;
    const gpuList = c => c.gpus.map(g => 'GPU ' + g.gpu + ' · ' + fmt.num(g.vram_mib) + ' MiB').join(' / ');
    function change(s) {
        const old = s.service.config, next = s.config;
        if (!old || !s.plan) return [];
        const rows = [];
        function diff(label, a, b) {
            if (a !== b) rows.push(label + ' ' + a + ' → ' + b);
        }
        diff('权重', old.weights, next.weights);
        diff('显卡', gpuList(old), gpuList(next));
        for (const [k,label] of Object.entries({cores:'CPU 核数', ram_mib:'内存 MiB', pinned_mib:'锁页 MiB',
            reserve_mib:'每卡预留 MiB', context:'上下文', parallel:'并发路数', max_tokens:'输出上限', kv_pool_tokens:'共享 KV 池'}))
            diff(label, fmt.num(old[k]), fmt.num(next[k]));
        diff('目标', L.goals[old.goal], L.goals[next.goal]);
        diff('历史精度', old.kv_format, next.kv_format);
        diff('驻留', nxOpt.title(old.codec_policy), nxOpt.title(next.codec_policy));
        diff('推理', nxOpt.summary(old) || '默认', nxOpt.summary(next) || '默认');
        diff('计算档', nxOpt.tier(old.inference?.matmul), nxOpt.tier(next.inference?.matmul));
        diff('草稿目录', old.inference?.draft_dir || '无', next.inference?.draft_dir || '无');
        diff('端口', s.service.port, next.port || s.service.port);
        if (!rows.length && s.service.restart_required) rows.push('引擎方案或调优策略已更新，需重新装载。');
        return rows;
    }
    function blocked(s) {
        if (nxOpt.inventoryIssue(s)) return nxOpt.inventoryIssue(s);
        if (nxFacts.canStart(s)) return '';
        if (!['ok','unloaded','draining'].includes(s.service.status)) return '请等待服务恢复稳定后再切换。';
        if (s.service.active || s.service.queued || s.service.counting || s.service.submitting || s.requests?.length)
            return '还有运行中或排队的请求，完成后再切换。';
        return '';
    }
    function confirm(title, body, label) {
        update('confirm', title);
        return new Promise(resolve => {
            const dialog = nx.modal({title, sec:'DEPLOY', body,
                actions:[{label:'取消'}, {label, cls:'pri', run:() => resolve(true)}]});
            dialog.addEventListener('close', () => resolve(false), {once:true});
        });
    }
    // A recommendation may narrow allowances. It cannot expand them, drop
    // a manually selected card or shorten a custom context.
    function within(c, limits, custom) {
        return ['cores','ram_mib','pinned_mib'].every(k => c[k] <= limits[k]) &&
            c.reserve_mib === limits.reserve_mib && c.gpus.every(g =>
                g.vram_mib <= limits.gpus.find(x => x.gpu === g.gpu)?.vram_mib) &&
            (!custom || (c.gpus.length === limits.gpus.length && c.gpus.every((g,i) => g.gpu === limits.gpus[i].gpu) &&
                c.context === limits.context && c.max_tokens === limits.max_tokens && c.parallel === limits.parallel));
    }
    async function prepare(s, config, custom) {
        const report = await step('check_weights', {weights:config.weights}, '正在检查权重和分片…');
        if (report.status !== 'ok') throw Error(report.message);
        if (!custom) config = defaults(s, config.weights, report.variant, report.model_id);
        const issue = nxOpt.problem(s, config);
        if (issue) throw Error(issue);
        let title = custom ? '指定资源' : '自动分配';
        if ([nxOpt.QWEN, nxOpt.FLASH].includes(report.model_id) && s.capabilities.recommend && config.parallel === 1 &&
            config.goal === 'balanced' && !nxOpt.custom(config) && config.codec_policy === 'baseline' && config.kv_format === 'f32') {
            const result = await step('recommend', {config}, '正在比较可用显存、主存和推理方案…');
            const rows = result.recommendations.filter(r => r.ok && within(r.config, config, custom));
            const pick = (report.model_id === nxOpt.QWEN && rows.find(r => r.kind === 'fast' && nxOpt.mixed(r.config))) ||
                rows.find(r => r.kind === 'balanced') || rows[0];
            if (pick) {
                config = {...pick.config, port:config.port};
                title = pick.title;
            }
        }
        config = retainPort(s, config);
        try {
            await step('plan', {config}, '正在预览「' + title + '」的实际分配…');
        } catch (e) {
            if (custom || config.context <= 2048 || !(e.code === 'budget_shortfall' || /显存不足|预算不足|no feasible|out of memory/i.test(e.message))) throw e;
            const context = config.context > 8192 ? 8192 : 2048;
            title = '低显存 · 单路 ' + fmt.tokens(context);
            await step('plan', {config:{...config, context, max_tokens:context / 4, inference:{}, codec_policy:'baseline'}},
                '预算不足，正在按' + title + ' 重新预览…');
        }
        if (!nx.state.plan) throw Error('没有收到有效的预算方案，请重新预览。');
        if ((report.model_id === nxOpt.FLASH || (report.model_id && nx.state.plan.model_id)) && nx.state.plan.model_id !== report.model_id)
            throw Error('预算方案与已核对的模型不一致，请重新选择权重。');
        nxDeploy.apply(null);
        return title;
    }
    const instance = s => JSON.stringify([s.service.incarnation, s.service.status, s.service.port, key(s.service.config)]);
    const signature = s => JSON.stringify([nxDeploy.setupKey(s), s.plan, s.bunny?.scope, s.bunny?.revision]);
    async function launch(s) {
        if (!nxDeploy.current(s)) throw Error('请按当前设置重新预览预算。');
        const issue = nxOpt.problem(s, s.config) || blocked(s);
        if (issue) throw Error(issue);
        const live = !nxFacts.canStart(s), diff = change(s), reload = live && !diff.length && s.service.status === 'unloaded';
        if (live && !diff.length && !reload) return update('done', '运行中的服务已使用这套方案。');
        const svc = s.service;
        if (live && !reload && !s.config.port && svc.port) {
            await step('plan', {config:{...s.config, port:svc.port}}, '正在核对原服务端口和新方案…');
            if (instance(nx.state) !== instance(s) || nx.state.config.port !== svc.port) throw Error(stale);
            return launch(nx.state);
        }
        const before = signature(s);
        const experimental = nxOpt.experimental(s.plan.model_id);
        if ((live && !reload) || experimental) {
            const swap = live && !reload;
            const accepted = await confirm(swap ? '确认切换部署方案' : '启动实验性模型', html`
                <p><b>${nxOpt.name(s.plan.model_id)}</b> · ${fmt.mem(s.plan.vram_bytes)} 显存 · ${fmt.tokens(s.config.context)} 上下文</p>
                ${swap ? html`<ul class="launch-diff">${diff.map(text => html`<li>${text}</li>`)}</ul>
                    <p>确认后仅在空闲时停止原服务，再按预览启动。切换期间 API 暂时不可用，当前会话会清空。新方案启动失败时服务将保持停止。</p>
                    <p>端口 ${s.config.port || svc.port} · ${s.capabilities.api_key === 'temporary' ? '临时密钥会重新生成' :
                        s.capabilities.api_key === 'unavailable' ? '原密钥不可用' : '沿用现有 API 密钥'}</p>` : ''}
                ${experimental ? html`<p class="note warn">此模型的硬件兼容性、精度和多轮对话仍在验证。</p>` : ''}`,
                swap ? '确认切换' : '继续启动');
            if (!accepted) return update('idle', '已取消，保留预览。');
            if (!nx.state || instance(nx.state) !== instance(s) || signature(nx.state) !== before || !nxDeploy.current(nx.state))
                throw Error(stale);
            if (blocked(nx.state)) throw Error(blocked(nx.state));
        }
        if (live && !reload) {
            await step('stop', {incarnation:svc.incarnation, idle_only:true}, '正在停止原服务…');
            if (!nxFacts.canStart(nx.state) || signature(nx.state) !== before || !nxDeploy.current(nx.state)) throw Error(stale);
        }
        if (reload) await step('load', {incarnation:svc.incarnation}, '正在重新装载模型…');
        else await step('start', {config:s.config}, '正在启动服务…');
        if (nx.state.service.status !== 'ok') throw Error('启动已返回，请在运行页核对服务状态。');
        update('done', '服务已就绪 · 端口 ' + nx.state.service.port);
        if (nxDemo.lesson) location.replace('#runtime');
        else if (['overview','deploy'].includes(nx.view)) location.hash = 'runtime';
    }
    async function run(config, {mode = 'auto', preview = false} = {}) {
        const s = nx.state;
        if (!s || nx.busy() || status.busy) return;
        try {
            if (nxOpt.inventoryIssue(s)) throw Error(nxOpt.inventoryIssue(s));
            if (config) {
                config = structuredClone(config);
                if (!config.weights?.trim()) throw Error('请先选择本机模型。');
                if (!nxDeploy.clean(s) && key(nxDeploy.base(s)) !== key(config)) {
                    const draft = nxDeploy.setupKey(s, nxDeploy.base(s));
                    if (!await confirm('替换专业设置中的草稿？', html`<p>预览通过后，简易部署方案会替换尚未预览的专业设置。已保存的配置不受影响。</p>`, '继续预览'))
                        return update('idle', '已保留专业设置。');
                    if (!nx.state || nxDeploy.setupKey(nx.state, nxDeploy.base(nx.state)) !== draft) throw Error(stale);
                }
                const title = await prepare(s, config, mode === 'custom');
                if (preview) return update('done', title + ' · 预览通过');
                if (instance(nx.state) !== instance(s)) throw Error(stale);
            }
            await launch(nx.state);
        } catch (error) {
            update('error', error.message);
        }
    }
    return {defaults, run, start:() => run(), change, blocked, retainPort, get status() { return status; }};
})();
