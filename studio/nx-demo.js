'use strict';

// Front-end only simulator for previewing Studio NX without a host, an engine or a GPU.
window.nxDemo = (() => {
    if (!new URLSearchParams(location.search).has('demo')) return {active:false};
    const GiB = 2**30, MiB = 2**20, LAYERS = 40, WEIGHTS = 'D:\\models\\Qwen4-35B-A3B\\Qwen4-35B-A3B-Q6_K.gguf';
    let seq = 1000, port = 18080, incarnation = 0;
    const id = p => `${p}-${(++seq).toString(16)}${Math.random().toString(16).slice(2, 8)}`;
    const now = () => performance.now();
    const capabilities = {qwen_boost:'guarded', flash_boost:'primary', prefill_helpers:[89,70]};
    const devices = [
        {gpu:0, name:'NVIDIA GeForce RTX 4090', pci:'0000:01:00.0', sm:89, capabilities, vram_bytes:24 * GiB, free_bytes:22.6 * GiB},
        {gpu:1, name:'NVIDIA GeForce RTX 4080 SUPER', pci:'0000:04:00.0', sm:89, capabilities, vram_bytes:16 * GiB, free_bytes:15.1 * GiB},
    ];
    const caps = {engine:'ae 0.1.0-demo +server +cublas', server:true, bunny:true, bunny_v2:true, bunny_named:true, model_id:'qwen4-35b-a3b',
        pick_weights:true, kv_formats:['f32','adaptive'], goals:['balanced','decode','ttft','prefill','throughput'],
        trial_goals:['balanced','complete','ttft','prefill','decode'], single_profiles:['wide-cache','compact','no-draft'],
        dual_profiles:['wide-cache','compact','prefill-helper','primary'], trial_min_context:8192, api_key:'local',
        codec_policies:['baseline','residency','representation','joint','phase','mapped'], cpu_gate_option:true, batch_verify_option:true,
        replica_option:true, triple_replica_option:false, prefill_helper:true, prefill_cuts:true, performance_mode:'staged', draft_lookup_max:30,
        has_nextn:true, recommend:true, calibrate:true, quick:{seconds:180, max_runs:6, goal:'complete'}, quick_min_context:8192};
    const RESIDENT = {baseline:28, residency:34, representation:31, joint:36, phase:40, mapped:26};
    const config = {weights:WEIGHTS, gpus:[{gpu:0, vram_mib:21504}, {gpu:1, vram_mib:14336}], ram_mib:49152, pinned_mib:4096, reserve_mib:512,
        cores:12, context:32768, max_tokens:8192, parallel:2, goal:'balanced', port:0, inference:{}, kv_pool_tokens:0, kv_format:'f32', codec_policy:'baseline'};

    function planFor(c) {
        const limit = c.gpus.reduce((n, g) => n + g.vram_mib * MiB, 0);
        const need = 19.2 * GiB + c.context * c.parallel * 36 * 1024;
        if (!c.weights) throw Error('请先填写权重路径。');
        if (!c.gpus.length) throw Error('至少选择一张显卡。');
        if (limit < need) throw Error(`显存上限合计 ${(limit / GiB).toFixed(2)} GiB，此配置至少需要 ${(need / GiB).toFixed(2)} GiB。可收紧上下文或增加显卡。`);
        const v = c.inference || {}, policy = c.codec_policy || 'baseline', helper = v.prefill_helper && c.gpus.length > 1;
        let at = 0;
        const stages = helper ? [{gpu:c.gpus[0].gpu, begin:0, end:LAYERS, bytes:Math.round(need * .86), slots:320}] : c.gpus.map((g, i) => {
            const share = g.vram_mib * MiB / limit, n = i === c.gpus.length - 1 ? LAYERS - at : Math.round(LAYERS * share);
            const st = {gpu:g.gpu, begin:at, end:at + n, bytes:Math.round(need * n / LAYERS), slots:Math.round(384 * n / LAYERS)};
            at += n;
            return st;
        });
        const resident = v.cpu_experts ? 26 : RESIDENT[policy] ?? 28, cold = (LAYERS - resident) / LAYERS;
        const fixed = v.mtp && !['engine','auto'].includes(v.mtp), mtp = fixed ? Number(v.mtp) : v.mtp === 'auto' ? 2 : v.cpu_experts ? 0 : 3;
        const kv = c.context * c.parallel * 20 * 1024, adaptive = c.kv_format === 'adaptive';
        const p = {model_id:'qwen4-35b-a3b', vram_bytes:need, stages, context_per_lane:c.context, parallel:c.parallel, kv_pool_tokens:c.kv_pool_tokens,
            prefill_window:v.window || (c.goal === 'prefill' ? 8192 : 4096), expert_cache_slots:policy === 'joint' ? 352 : 384,
            projection_cache_bytes:v.wide_cache || v.matmul ? 1.4 * GiB : 0, state_and_work_bytes:2.1 * GiB, per_lane_bytes:168 * MiB,
            pinned_bytes:c.pinned_mib * MiB, peak_pinned_bytes:Math.min(c.pinned_mib * MiB, 2.4 * GiB), matmul:v.matmul || 'strict',
            boost_matmul:'staged', codec_policy:policy, resident_expert_layers:resident, host_weights:Math.round(9.6 * GiB * cold),
            ssd_backing_bytes:['joint','phase'].includes(policy) ? 0 : Math.round(1.8 * GiB * cold), max_expert_h2d_per_step:Math.round(420 * MiB * cold),
            expert_full_bytes:12 * GiB, expert_cache_bytes:Math.round(12 * GiB * resident / LAYERS),
            mtp_max:mtp, adaptive_mtp:!fixed && mtp > 0, lookup_max:v.cpu_experts ? 0 : v.lookup ?? 16, batch_verify:!!v.batch_verify,
            kv_format:adaptive ? 'mixed' : 'f32', kv_bytes:adaptive ? kv * .7 : kv, kv_f32_bytes:kv, kv_layers:10, kv_fp16_layers:adaptive ? 4 : 0, kv_i8_layers:adaptive ? 2 : 0,
            kv_pool_bytes:c.kv_pool_tokens * 20 * 1024, mapped_expert_bytes:policy === 'mapped' ? 3.2 * GiB : 0,
            codec_decision:`policy=${policy} resident=${resident}/${LAYERS} slots=${policy === 'joint' ? 352 : 384}`};
        if (v.cpu_experts) Object.assign(p, {cpu_gate_slots:v.cpu_experts, cpu_gate_workers:c.cores - (mtp ? 1 : 2)});
        if (policy === 'phase') p.adaptive_layers = 6;
        if (helper) {
            const following = c.gpus.slice(2).map((g, i) => ({gpu:g.gpu, begin:12 + i * 8, end:20 + i * 8, bytes:3.1 * GiB}));
            p.prefill_helper = {gpu:c.gpus[1].gpu, layers:12, bytes:4.4 * GiB, following, minimum_tokens:8192, while_decoding_minimum:16384, parallel_load:true};
        }
        if (v.replica_lanes) {
            const groups = [c.gpus.slice(0, 1), c.gpus.slice(1)];
            p.replicas = groups.map((gpus, r) => ({replica:r, parallel:r ? c.parallel - v.replica_lanes : v.replica_lanes, cores:Math.floor(c.cores / 2),
                stages:gpus.map(g => ({gpu:g.gpu, begin:0, end:LAYERS, bytes:need / 2})), context_per_lane:c.context, prefill_window:4096, kv_format:'f32',
                kv_bytes:kv / 2, ram_limit_bytes:c.ram_mib * MiB / 2, pinned_limit_bytes:c.pinned_mib * MiB / 2}));
            p.stages = p.replicas.flatMap(x => x.stages.map(st => ({...st, replica:x.replica})));
        }
        return p;
    }
    function preset(name, c, boost = null) {
        const keep = ['cores','ram_mib','pinned_mib','reserve_mib','context','max_tokens','parallel','kv_pool_tokens','goal','codec_policy','kv_format'];
        const {cpu_experts, ...portable} = c.inference || {};
        return {name, model_id:'qwen4-35b-a3b', devices:c.gpus.map(g => ({name:devices[g.gpu].name, pci:devices[g.gpu].pci, vram_mib:g.vram_mib})),
            goal:c.goal, codec_policy:c.codec_policy, kv_format:c.kv_format, context:c.context, parallel:c.parallel,
            cpu_experts:cpu_experts || 0, rt_chain:false, ahead:false, replica_lanes:c.inference?.replica_lanes || 0, replica_count:c.inference?.replica_count ?? null,
            portable:{format:'ae.studio.intent.v1', model_id:'qwen4-35b-a3b', vram_mib:c.gpus.map(g => g.vram_mib), ...Object.fromEntries(keep.map(k => [k, c[k]])),
                inference:portable.replica_lanes ? {} : portable}, config:structuredClone(c), boost};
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
            capabilities:{reasoning_efforts:['off','low','high','xhigh'], response_formats:['json_object','json_array'], json_with_reasoning:false, max_tokens:8192},
            restart_required:false, load_trace:{prepare_ms:820, ready_ms:5400, serving_ms:5610, elapsed_ms:5610, segments:[]}},
        requests:[], recent, presets:[
            preset('4090 长文 32K', {...config, gpus:[{gpu:0, vram_mib:21504}], goal:'prefill', parallel:1}),
            preset('双卡 · 四路并发', {...config, context:8192, parallel:4, goal:'throughput', kv_format:'adaptive', codec_policy:'joint'}),
            preset('双卡 · CPU 协助', {...config, parallel:1, codec_policy:'mapped', inference:{model_id:'qwen4-35b-a3b', mtp:'0', lookup:0, cpu_experts:2}})],
        bunny:{revision:3, profile:'v2', scope:'demo', can_rollback:false, previous:null, trial:null,
            demand:{enabled:true, requests:128, follow_fraction:.42, mean_fresh:1830, mean_steps:412, decode_tps:188.4, loads:6, requests_per_load:21},
            trials:[{trial:'t-0193', goal:'decode', started_unix:Date.now() / 1000 - 86400 * 2, elapsed:288.4, seconds:300, max_runs:6, runs:new Array(6).fill({}),
                requested_kv_format:'f32', baseline:{profile:'default', revision:2}, aborted:null, economy:null,
                decision:{status:'regressed', challenger:null, screening:{compact:{score:.982, regression:true}}, validation:[]}}]},
        task:null, diagnostics:[], prefill_advice:null};

    const lesson = new URLSearchParams(location.search).has('lesson');
    if (lesson) {
        Object.assign(state.config, {weights:'', gpus:[]});
        Object.assign(state.service, {status:'stopped', port:null, model:null, config:null, plan:null, incarnation:null});
        recent.length = 0;
        Object.assign(state, {plan:null, command:''});
    }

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
        `可以。下面是一个最小的 OpenAI 兼容调用示例：\n\n\`\`\`python\nimport os\nfrom openai import OpenAI\n\nclient = OpenAI(base_url="http://127.0.0.1:${port}/v1", api_key=os.environ["AE_API_KEY"])\nreply = client.chat.completions.create(\n    model=client.models.list().data[0].id,\n    messages=[{"role": "user", "content": "你好"}],\n)\nprint(reply.choices[0].message.content)\n\`\`\`\n\n1. \`base_url\` 指向本机服务地址\n2. 在「运行 → API 接入」创建并复制密钥，客户端通过环境变量 \`AE_API_KEY\` 读取\n3. 流式输出把 \`stream\` 设为 \`True\` 即可`,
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
        const answer = {answer:'逆熵把权重按层分配到所选显卡', layers:LAYERS, gpus:state.service.config.gpus.length, ok:true};
        const text = args.response_format ? JSON.stringify(args.response_format === 'json_array' ? [answer] : answer) :
            lesson ? '你好！这是一条演练回复。你已经走通了模型部署和对话的完整流程。' :
            replies[(args.text.length + (args.history?.length || 0)) % replies.length];
        const needed = thinking + Math.round(text.length / 1.3);
        const total = Math.min(args.max_tokens, needed);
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
            if (r.status === 'cancelling') {
                done(task, r, 'cancelled', ms);
                return false;
            }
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
            const chars = r.output_tokens >= needed ? text.length : Math.floor(visible * 1.3);
            task.result.text = text.slice(0, chars);
            if (chars && first == null) first = task.result.first_answer_ms = ms;
            if (r.output_tokens < total) return true;
            const reason = total < needed ? 'length' : 'stop';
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
        if (args.quick) {
            task.quick = true;
            args = {...args, ...caps.quick};
        }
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
            finish(task, {trial:record.trial}, '试验完成');
            return false;
        });
        return task;
    }

    const handlers = {
        check_weights:({weights}) => {
            const t = begin('check_weights', '模拟权重检查');
            finish(t, {status:'ok', model_id:'qwen4-35b-a3b', variant:'q6_k_xl', path:weights});
            return t;
        },
        refresh:() => { const t = begin('refresh', '正在探测'); after(600, () => finish(t, null, '已探测 2 张显卡')); return t; },
        pick_weights:() => { const t = begin('pick_weights', '等待选择'); after(500, () => finish(t, {weights:WEIGHTS})); return t; },
        plan:({config:c}) => {
            const t = begin('plan', '正在核算各卡容量');
            after(900, () => {
                try {
                    const p = planFor(c);
                    state.config = structuredClone(c);
                    state.plan = p;
                    state.service.restart_required = !!state.service.config && nxDeploy.key(c) !== nxDeploy.key(state.service.config);
                    state.codec_baseline = p.codec_policy !== 'baseline' ? planFor({...c, codec_policy:'baseline', inference:{}}) : null;
                    state.prefill_advice = p.prefill_helper && c.gpus.length > 2 ? {input_tokens:24576, window:4096, prompt_ms:3820,
                        original:c.inference.cuts || null, candidates:[{cuts:[14, 26], estimated_prompt_ms:3310, estimated_saving_ms:510}]} : null;
                    state.command = command(c);
                    state.bunny.scope = 'demo';
                    finish(t, null, '预览完成');
                } catch (error) { state.plan = null; fail(t, error.message); }
            });
            return t;
        },
        start:({config:c}) => {
            const t = begin('start', '正在启动');
            Object.assign(state.service, {config:structuredClone(c), plan:state.plan, port:c.port || ++port, restart_required:false});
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
            if (r) { r.status = 'cancelling'; return null; }
            if (state.task?.id === target && state.task.action === 'trial') {
                state.task.events.push({message:'已取消，保留原方案'});
                fail(state.task, '试验已取消', 'cancelled');
            }
            return null;
        },
        save_config:({name, config:c, remember_boost}) => {
            const t = begin('save_config', '保存');
            if (state.presets.some(p => p.name === name)) { fail(t, '已有同名配置，请换一个名称。', 'duplicate_name'); return t; }
            const boost = remember_boost && c.inference?.matmul ? {inference:structuredClone(c.inference), matmul:c.inference.matmul} : null;
            state.presets.push(preset(name, structuredClone(c), boost));
            finish(t, {notes:['已保存「' + name + '」。']});
            return t;
        },
        load_config:({name}) => {
            const t = begin('load_config', '载入');
            const p = state.presets.find(x => x.name === name), c = structuredClone(p.config);
            if (c.inference?.matmul) { delete c.inference.matmul; if (Object.keys(c.inference).length <= 1) c.inference = {}; }
            state.config = c;
            state.plan = null;
            finish(t, {notes:['已载入「' + name + '」，请重新预览。'], saved_boost:p.boost && {name, ...p.boost}});
            return t;
        },
        import_config:({preset:intent}) => {
            const t = begin('import_config', '导入');
            const {format, model_id, vram_mib, ...rest} = intent;
            state.config = {...state.config, ...rest, kv_format:'f32', weights:'', gpus:[]};
            state.plan = null;
            finish(t, {notes:[`原显存上限为 ${vram_mib.join(' / ')} MiB。请重新选择本机模型和显卡。`, '仅导入资源偏好，原设备的测量和激活记录不会迁移。']});
            return t;
        },
        calibrate:({config:c}) => {
            const t = begin('calibrate', '模拟硬件标定');
            after(800, () => {
                const rows = c.gpus.map(({gpu}) => ({gpu, sm:devices[gpu].sm, device_gbps:gpu ? 630 : 862,
                    fp32_tflops:gpu ? 42 : 70, copy_gbps:gpu ? 12.4 : 23.2, mapped_gbps:gpu ? 11.5 : 20.8}));
                state.hardware = {source:'local', demo:true, rows, cores:c.cores, gpus:rows.map(r => r.gpu),
                    elapsed_ms:800, measured_unix:Date.now() / 1000, device_mib:64, pinned_mib:Math.min(c.pinned_mib, 64)};
                finish(t, state.hardware, '模拟标定完成');
            });
            return t;
        },
        recommend:({config:c}) => {
            const t = begin('recommend', '比较方案');
            after(900, () => {
                const tier = (kind, title, reason, ram, ctx, scale) => {
                    const cfg = {...structuredClone(c), parallel:1, kv_format:'f32', inference:{}, codec_policy:'baseline', ram_mib:ram, context:ctx,
                        gpus:c.gpus.map(g => ({...g, vram_mib:Math.round(g.vram_mib * scale / 256) * 256}))};
                    try { return {kind, title, reason, ok:true, config:cfg, plan:planFor(cfg)}; }
                    catch (error) { return {kind, title, reason, ok:false, error:{message:error.message}}; }
                };
                finish(t, {config:c, hardware:state.hardware, recommendations:[tier('balanced', '均衡', '保留常用上下文与缓存，适合日常对话和代码。', 49152, 32768, 1),
                    tier('fast', '速度优先', '多留专家缓存与锁页内存，减少生成时的权重搬运。', 57344, 16384, 1),
                    tier('economy', '节省资源', '收紧显存与内存，给其他程序留出空间。', 32768, 8192, .78)]}, '比较完成');
            });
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
    // A desktop rehearsal shares its native window with Studio. Closing it
    // would close the host. Drop the simulator query and fetch live state.
    const leave = () => location.replace(location.pathname + '#overview');
    return {active:true, lesson, request, leave};
})();
