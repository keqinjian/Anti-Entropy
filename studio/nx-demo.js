'use strict';

// Front-end only simulator for previewing Studio NX without a host, an engine or a GPU.
window.nxDemo = (() => {
    if (!new URLSearchParams(location.search).has('demo')) return {active:false};
    const GiB = 2**30, MiB = 2**20, LAYERS = 48, WEIGHTS = 'D:\\models\\Qwen4-35B-A3B\\Qwen4-35B-A3B-Q6_K.gguf';
    let seq = 1000, port = 18080, incarnation = 0;
    const id = p => `${p}-${(++seq).toString(16)}${Math.random().toString(16).slice(2, 8)}`;
    const now = () => performance.now();
    const devices = [
        {gpu:0, name:'NVIDIA GeForce RTX 4090', pci:'0000:01:00.0', sm:89, vram_bytes:24 * GiB, free_bytes:22.6 * GiB},
        {gpu:1, name:'NVIDIA GeForce RTX 4080 SUPER', pci:'0000:04:00.0', sm:89, vram_bytes:16 * GiB, free_bytes:15.1 * GiB},
    ];
    const caps = {engine:'ae 0.1.0-demo +server +cublas', server:true, bunny:true, bunny_v2:true, bunny_named:true, model_id:'qwen4-35b-a3b',
        pick_weights:true, kv_formats:['f32','adaptive'], goals:['balanced','decode','ttft','prefill','throughput'],
        trial_goals:['balanced','complete','ttft','prefill','decode'], single_profiles:['wide-cache','compact','no-draft'],
        dual_profiles:['wide-cache','compact','prefill-helper','primary'], trial_min_context:8192, api_key:'local'};
    const config = {weights:WEIGHTS, gpus:[{gpu:0, vram_mib:21504}, {gpu:1, vram_mib:14336}], ram_mib:49152, pinned_mib:4096, reserve_mib:512,
        cores:12, context:32768, max_tokens:8192, parallel:2, goal:'balanced', port:0, inference:{}, kv_pool_tokens:0, kv_format:'f32', codec_policy:'baseline'};

    function planFor(c) {
        const limit = c.gpus.reduce((n, g) => n + g.vram_mib * MiB, 0);
        const need = 19.2 * GiB + c.context * c.parallel * 36 * 1024;
        if (!c.weights) throw Error('请先填写权重路径。');
        if (!c.gpus.length) throw Error('至少选择一张显卡。');
        if (limit < need) throw Error(`显存上限合计 ${(limit / GiB).toFixed(2)} GiB，此配置至少需要 ${(need / GiB).toFixed(2)} GiB。可收紧上下文或增加显卡。`);
        let at = 0;
        const stages = c.gpus.map((g, i) => {
            const share = g.vram_mib * MiB / limit, n = i === c.gpus.length - 1 ? LAYERS - at : Math.round(LAYERS * share);
            const st = {gpu:g.gpu, begin:at, end:at + n, bytes:Math.round(need * n / LAYERS)};
            at += n;
            return st;
        });
        return {model_id:'qwen4-35b-a3b', vram_bytes:need, stages, context_per_lane:c.context, parallel:c.parallel, kv_pool_tokens:c.kv_pool_tokens,
            prefill_window:c.goal === 'prefill' ? 8192 : 4096, expert_cache_slots:384, projection_cache_bytes:1.4 * GiB, state_and_work_bytes:2.1 * GiB,
            pinned_bytes:c.pinned_mib * MiB, matmul:'strict', kv_format:c.kv_format || 'f32'};
    }
    const command = c => `ae serve --model "${c.weights}" --gpus ${c.gpus.map(g => g.gpu + ':' + g.vram_mib).join(',')} --ram ${c.ram_mib} --cores ${c.cores} --context ${c.context} --parallel ${c.parallel} --goal ${c.goal}`;

    const recent = [];
    function receipt(i) {
        const input = 1200 + Math.round(Math.random() * 9000), out = 120 + Math.round(Math.random() * 900), tps = 150 + Math.random() * 110;
        return {id:id('req'), reason:'stop', input_tokens:input, cached_tokens:Math.round(input * (i % 2 ? .82 : .1)), output_tokens:out, reasoning_tokens:0,
            first_visible_ms:90 + Math.random() * 400, model_first_ms:80 + Math.random() * 300, queue_ms:Math.random() * 6, prompt_ms:200 + Math.random() * 800,
            decode_ms:out / tps * 1000, total_ms:out / tps * 1000 + 600, prefill_tps:3800 + Math.random() * 2400, decode_tps:tps, max_tokens:8192};
    }
    for (let i = 0; i < 6; i++) recent.push(receipt(i));

    const plan = planFor(config);
    const state = {version:1, csrf:'demo', capabilities:caps,
        host:{physical_cores:16, ram_bytes:64 * GiB, available_bytes:41.3 * GiB, cuda:'CUDA 12.8 · 驱动 572.16'},
        devices, config:structuredClone(config), plan, trial_plan:null, command:command(config), codec_baseline:null,
        service:{status:'ok', port, model:'Qwen4 35B A3B', active:0, queued:0, config:structuredClone(config), plan, incarnation:++incarnation,
            capabilities:{reasoning_efforts:['low','high','xhigh'], response_formats:['json_object','json_array'], json_with_reasoning:false, max_tokens:8192},
            restart_required:false, load_trace:{prepare_ms:820, ready_ms:5400, serving_ms:5610, elapsed_ms:5610, segments:[]}},
        requests:[], recent, presets:[{name:'4090 长文 32K', model_id:'qwen4-35b-a3b', devices:[{name:'NVIDIA GeForce RTX 4090', vram_mib:21504}], goal:'prefill', context:32768, parallel:1}],
        bunny:{revision:3, profile:'v2', scope:'demo', can_rollback:false, previous:null, trial:null,
            demand:{enabled:true, requests:128, follow_fraction:.42, mean_fresh:1830, mean_steps:412, decode_tps:188.4, loads:6, requests_per_load:21},
            trials:[{trial:'t-0193', goal:'decode', started_unix:Date.now() / 1000 - 86400 * 2, elapsed:288.4, seconds:300, max_runs:6, runs:new Array(6).fill({}),
                requested_kv_format:'f32', baseline:{profile:'default', revision:2}, aborted:null, economy:null,
                decision:{status:'regressed', challenger:null, screening:{compact:{score:.982, regression:true}}, validation:[]}}]},
        task:null, diagnostics:[], prefill_advice:null};

    // ---------- simulation ----------
    const jobs = [];
    function tick() {
        const t = now();
        for (const job of [...jobs]) if (job(t) === false) jobs.splice(jobs.indexOf(job), 1);
        const s = state.service;
        s.active = state.requests.filter(r => r.status === 'running').length;
    }
    function begin(action, message) {
        state.task = {id:id('task'), action, status:'running', message, events:[], result:null};
        return state.task;
    }
    const finish = (task, result = null, message = '完成') => Object.assign(task, {status:'done', result, message});
    const fail = (task, message, code) => Object.assign(task, {status:'error', message, code});
    function after(ms, fn) {
        const end = now() + ms;
        jobs.push(t => { if (t < end) return true; fn(); return false; });
    }

    function load(task, then) {
        const s = state.service, t0 = now(), p = s.plan;
        s.status = 'loading';
        s.load_trace = {prepare_ms:null, ready_ms:null, serving_ms:null, elapsed_ms:0, segments:[]};
        jobs.push(t => {
            const ms = t - t0, tr = s.load_trace;
            tr.elapsed_ms = ms;
            if (ms > 700) tr.prepare_ms ??= 700;
            if (ms > 700) tr.segments = p.stages.map((st, i) => {
                const span = st.end - st.begin, local = Math.min(1, Math.max(0, (ms - 700 - i * 400) / 4200));
                const sent = Math.round(st.bytes * local);
                return {gpu:st.gpu, begin:st.begin, end:st.end, marks:[[0, 700], [Math.floor(span * local), ms]], byte_marks:[[sent, st.bytes, ms]]};
            });
            if (ms > 5600) tr.ready_ms ??= 5600;
            if (ms < 6000) return true;
            tr.serving_ms = 6000;
            s.status = 'ok';
            s.incarnation = ++incarnation;
            s.model = 'Qwen4 35B A3B';
            task.events.push({message:'服务就绪 · 端口 ' + s.port});
            finish(task, null, '模型已就绪');
            then?.();
            return false;
        });
    }

    const replies = [
        `## 逆熵的分层调度\n\n引擎会先读取每张卡的**实际可用显存**，再按层把权重切开：\n\n- 主卡负责嵌入、前段层和采样\n- 辅卡承担后段层，并在长文预填时分担窗口\n- 中间激活通过 \`handoff\` 缓冲交接\n\n\`\`\`text\nGPU0  L0 ─────── L28   21.0 GiB\nGPU1  L29 ────── L47   13.8 GiB\n\`\`\`\n\n预算方案锁定后，所有优化都在你设定的上限之内进行。`,
        `可以。下面是一个最小的 OpenAI 兼容调用示例：\n\n\`\`\`python\nfrom openai import OpenAI\n\nclient = OpenAI(base_url="http://127.0.0.1:${port}/v1", api_key="local")\nreply = client.chat.completions.create(\n    model="qwen4-35b-a3b",\n    messages=[{"role": "user", "content": "你好"}],\n)\nprint(reply.choices[0].message.content)\n\`\`\`\n\n1. \`base_url\` 指向本机服务地址\n2. 本地凭据可在运行页复制\n3. 流式输出把 \`stream\` 设为 \`True\` 即可`,
        `这段代码的问题在于**锁的粒度**：\n\n> 每次写入都持有全局锁，导致并发请求在同一个临界区排队。\n\n建议改为按请求分片的锁，或者用无锁环形缓冲区承接日志。改动后，四路并发的尾延迟预计会明显下降，但仍需要实测确认。`,
    ];
    function chat(args) {
        const task = begin('chat', '已提交');
        const req = id('req');
        const history = (args.history || []).reduce((n, m) => n + m.content.length, 0);
        const input = Math.round((args.text.length + history) / 1.6) + 24, cached = history ? Math.round(history / 1.6) : 0;
        const boost = Math.random() < .25 ? 1.35 : 1;
        const rate = (165 + Math.random() * 95) * boost;
        const thinking = args.reasoning_effort ? 60 + Math.round(Math.random() * 120) : 0;
        let text = args.response_format ? JSON.stringify({answer:'逆熵把权重按层分配到所选显卡', layers:LAYERS, gpus:state.service.config.gpus.length, ok:true}) :
            replies[(args.text.length + (args.history?.length || 0)) % replies.length];
        const total = Math.min(args.max_tokens, thinking + Math.round(text.length / 1.3));
        const r = {id:req, status:'queued', input_tokens:input, cached_tokens:cached, prefilled_tokens:0, output_tokens:0, max_tokens:args.max_tokens,
            elapsed_ms:0, decode_tps:null, reasoning_tokens:0};
        const t0 = now();
        let first = null;
        after(120, () => { task.result = {text:'', thinking:false, first_answer_ms:null, request_id:req, finish_reason:null, usage:null}; });
        state.requests.push(r);
        r.job = t => {
            if (task.status !== 'running') return false;
            const ms = t - t0;
            r.elapsed_ms = ms;
            if (ms < 120) return true;
            r.status = 'running';
            const fresh = input - cached, prefill = Math.max(150, fresh / 5.2);
            if (ms < 120 + prefill) { r.prefilled_tokens = Math.round(fresh * (ms - 120) / prefill); return true; }
            r.prefilled_tokens = fresh;
            const gen = (ms - 120 - prefill) / 1000;
            r.output_tokens = Math.min(total, Math.floor(gen * rate));
            r.decode_tps = r.output_tokens > 2 ? rate * (.94 + Math.random() * .08) : null;
            r.reasoning_tokens = Math.min(thinking, r.output_tokens);
            const visible = Math.max(0, r.output_tokens - thinking);
            task.result.thinking = r.output_tokens < thinking;
            const chars = visible >= total - thinking ? text.length : Math.floor(visible * 1.3);
            task.result.text = text.slice(0, chars);
            if (chars && first == null) first = task.result.first_answer_ms = ms;
            if (r.output_tokens < total) return true;
            const reason = total < thinking + Math.round(text.length / 1.3) ? 'length' : 'stop';
            done(task, r, reason, ms);
            return false;
        };
        jobs.push(r.job);
        return task;
    }
    function done(task, r, reason, ms) {
        state.requests = state.requests.filter(x => x !== r);
        const row = {id:r.id, reason, input_tokens:r.input_tokens, cached_tokens:r.cached_tokens, output_tokens:r.output_tokens, reasoning_tokens:r.reasoning_tokens,
            first_visible_ms:task.result?.first_answer_ms ?? ms, model_first_ms:(task.result?.first_answer_ms ?? ms) * .8, queue_ms:3, prompt_ms:ms * .2, decode_ms:ms * .8,
            total_ms:ms, prefill_tps:3600 + Math.random() * 2600, decode_tps:r.decode_tps, max_tokens:r.max_tokens};
        recent.unshift(row);
        recent.splice(24);
        if (reason === 'cancelled') return fail(task, '已取消', 'cancelled');
        task.result.finish_reason = reason;
        task.result.thinking = false;
        task.result.usage = {prompt_tokens:r.input_tokens, completion_tokens:r.output_tokens, prompt_tokens_details:{cached_tokens:r.cached_tokens},
            completion_tokens_details:{reasoning_tokens:r.reasoning_tokens}};
        finish(task, task.result, '完成');
    }

    function trial(args) {
        const task = begin('trial', '准备试验');
        const order = state.trial_plan?.screening_order || ['v2', 'wide-cache', 'compact'];
        const steps = ['载入基线 ' + order[0], '选拔 · 首问与追问', '载入候选 ' + order[1], '选拔 · 首问与追问', '留出甲 · 候选先测', '留出乙 · 基线先测', '汇总判定'];
        const t0 = now();
        jobs.push(t => {
            if (task.status !== 'running') return false;
            const k = Math.floor((t - t0) / 1400);
            while (task.events.length < Math.min(k, steps.length)) task.events.push({message:steps[task.events.length]});
            task.message = task.events.at(-1)?.message || '准备试验';
            if (k <= steps.length) return true;
            const record = {trial:id('t'), goal:args.goal, started_unix:Date.now() / 1000, elapsed:Math.min(args.seconds, 212.6), seconds:args.seconds,
                max_runs:args.max_runs, runs:new Array(Math.min(args.max_runs, 6)).fill({}), requested_kv_format:args.config.kv_format || 'f32',
                baseline:{profile:state.bunny.profile, revision:state.bunny.revision}, aborted:null, economy:null,
                holdouts:{mean_saved_ms:412.5, failed_pairs:0},
                decision:args.max_runs >= 6 ? {status:'eligible', challenger:order[1], screening:{[order[1]]:{score:1.084, matched:true}, [order[2]]:{score:.991}},
                    validation:[{score:1.061, matched:true}, {score:1.047, matched:true}]} :
                    {status:'incomplete', challenger:order[1], screening:{[order[1]]:{score:1.07, matched:true}}, validation:[]}};
            state.bunny.trials.unshift(record);
            finish(task, null, '试验完成');
            return false;
        });
        return task;
    }

    const handlers = {
        refresh:() => { const t = begin('refresh', '正在探测'); after(600, () => finish(t, null, '已探测 2 张显卡')); return t; },
        pick_weights:() => { const t = begin('pick_weights', '等待选择'); after(500, () => finish(t, {weights:WEIGHTS})); return t; },
        plan:({config:c}) => {
            const t = begin('plan', '正在核算各卡容量');
            after(900, () => {
                try {
                    const p = planFor(c);
                    state.config = structuredClone(c);
                    state.plan = p;
                    state.command = command(c);
                    state.bunny.scope = 'demo';
                    finish(t, null, '预览完成');
                } catch (error) { state.plan = null; fail(t, error.message); }
            });
            return t;
        },
        start:({config:c}) => {
            const t = begin('start', '正在启动');
            Object.assign(state.service, {config:structuredClone(c), plan:state.plan, port:++port, restart_required:false});
            load(t);
            return t;
        },
        load:() => { const t = begin('load', '重新装载'); load(t); return t; },
        stop:() => {
            const t = begin('stop', '正在停止');
            state.requests = [];
            state.service.status = 'unloading';
            after(900, () => { Object.assign(state.service, {status:'stopped', port:null, model:null, config:null, plan:null, incarnation:null}); finish(t); });
            return t;
        },
        unload:() => {
            const t = begin('unload', '释放资源');
            state.service.status = 'unloading';
            after(900, () => { Object.assign(state.service, {status:'unloaded', model:null}); finish(t); });
            return t;
        },
        drain:() => { const t = begin('drain', '暂停接单'); state.service.status = 'draining'; after(300, () => finish(t)); return t; },
        resume:() => { const t = begin('resume', '恢复接单'); state.service.status = 'ok'; after(300, () => finish(t)); return t; },
        chat,
        cancel:({id:target}) => {
            const r = state.requests.find(x => x.id === target);
            if (r) {
                const t = state.task;
                r.status = 'cancelling';
                after(300, () => { jobs.splice(jobs.indexOf(r.job), 1); if (t?.action === 'chat') done(t, r, 'cancelled', r.elapsed_ms); });
                return null;
            }
            if (state.task?.id === target && state.task.action === 'trial') {
                state.task.events.push({message:'已取消，保留原方案'});
                fail(state.task, '试验已取消', 'cancelled');
            }
            return null;
        },
        save_config:({name, config:c}) => {
            const t = begin('save_config', '保存');
            state.presets.push({name, model_id:'qwen4-35b-a3b', devices:c.gpus.map(g => ({name:devices[g.gpu].name, vram_mib:g.vram_mib})), goal:c.goal, context:c.context, parallel:c.parallel});
            finish(t, {notes:['已保存「' + name + '」。']});
            return t;
        },
        load_config:({name}) => {
            const t = begin('load_config', '载入');
            const p = state.presets.find(x => x.name === name);
            Object.assign(state.config, {goal:p.goal, context:p.context, parallel:p.parallel, gpus:p.devices.map((d, i) => ({gpu:i, vram_mib:d.vram_mib}))});
            state.plan = null;
            finish(t, {notes:['已载入，请重新预览。']});
            return t;
        },
        delete_config:({name}) => { const t = begin('delete_config', '删除'); state.presets = state.presets.filter(x => x.name !== name); finish(t); return t; },
        trial_plan:args => {
            const t = begin('trial_plan', '核算候选');
            after(800, () => {
                const order = [state.bunny.profile, ...(args.config.gpus.length === 2 ? caps.dual_profiles : caps.single_profiles)].slice(0, args.candidate === 'auto' ? 4 : 2);
                if (args.candidate !== 'auto') order[1] = args.candidate;
                state.trial_plan = {...args, config:structuredClone(args.config), baseline:{profile:state.bunny.profile, revision:state.bunny.revision},
                    screening_order:order, plans:Object.fromEntries(order.map((n, i) => [n, {vram_bytes:state.plan.vram_bytes * (1 + i * .03)}])), economy:null};
                finish(t, null, '预览完成');
            });
            return t;
        },
        trial,
        activate:({trial:tid}) => {
            const t = begin('activate', '应用策略'), b = state.bunny, rec = b.trials.find(x => x.trial === tid);
            b.previous = {profile:b.profile, trial:b.trial};
            Object.assign(b, {profile:rec.decision.challenger, trial:tid, revision:b.revision + 1, can_rollback:true});
            state.plan = null;
            finish(t, null, '已应用');
            return t;
        },
        rollback:() => {
            const t = begin('rollback', '撤回策略'), b = state.bunny;
            Object.assign(b, {profile:b.previous.profile, trial:b.previous.trial, revision:b.revision + 1, can_rollback:false, previous:null});
            state.plan = null;
            finish(t, null, '已撤回');
            return t;
        },
        learning:({enabled}) => { const t = begin('learning', '更新'); state.bunny.demand.enabled = enabled; if (!enabled) state.bunny.demand.requests = 0; finish(t); return t; },
    };

    async function request(endpoint, options = {}) {
        await new Promise(r => setTimeout(r, 40));
        tick();
        if (endpoint === 'state') return structuredClone({...state, requests:state.requests.map(({job, ...r}) => r)});
        if (endpoint === 'download') throw Error('演示数据不提供模型下载。');
        const body = JSON.parse(options.body || '{}');
        const {action, ...args} = body;
        if (action !== 'cancel' && state.task?.status === 'running') throw Error('另一项任务正在进行，请稍候。');
        const handler = handlers[action];
        if (!handler) throw Error('演示数据不支持此操作。');
        const task = handler(args);
        return {task_id:task?.id || state.task?.id};
    }
    return {active:true, request};
})();
