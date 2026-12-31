'use strict';

// Only the engine can quote a policy. Hardware examples in models.js are independent.
const storagePolicy = (() => {
    const names = {baseline:'默认分配', residency:'调整驻留', representation:'调整布局', joint:'联合分配',
        phase:'分阶段驻留', elastic:'动态专家缓存', mapped:'GPU 直取专家', adaptive:'自适应专家驻留',
        'phase-fused':'分阶段驻留 · 实验计算'};
    const title = key => names[key] || key;
    const known = key => typeof key === 'string' && Object.hasOwn(names,key);
    const available = state => (state.capabilities.codec_policies || []).filter(known);
    const isBonsai = id => id?.startsWith('ternary-bonsai-');
    const isFlash = id => id === 'qwen3.8-flash-next-q8g';
    function explanation(key, id) {
        const flash = isFlash(id);
        if (key === 'baseline') return id === 'qwen4-35b-a3b' ?
            '使用部署目标。推理参数均跟随目标时，恢复该预算已批准的 Bunny 策略。' : '使用引擎默认布局和驻留策略。';
        if (isBonsai(id)) return '交错排列 PTQ1_0 投影权重，保留嵌入和词表的原始布局。';
        if (key === 'elastic') return '预填时逐层复用压缩权重，生成时根据访问记录重新分配缓存。支持单卡和双卡，适合锁页额度较小的机器。';
        if (key === 'mapped') return 'GPU 直接读取锁页主存中的压缩专家。单路支持至多 2 个 MTP 或原文候选。单卡双路请开启共享 KV 池，关闭 MTP 和原文查找。';
        if (key === 'adaptive') return '分层预填达到 2,048 行时，借用一至两个面板装载整层专家，保留其余动态槽。生成时按近期路由留下常用专家，缺失时由 GPU 直取锁页主存。限单路，MTP 和原文查找各不超过 2。';
        if (key === 'phase-fused') return '同时启用 GPU 路由分桶、共享专家矩阵与 n-gram 计算。保留 FP32，但归约顺序不同，长文实测超出严格误差阈值，可能改变回答。';
        if (key === 'phase') return flash ?
            '显存不足时，按锁页和主存余额缓存常用压缩专家。全驻留时可复制交界层，长文首轮读完后移交状态。' :
            '按使用目标在常驻专家、动态槽和投影之间分配预算。偏重预填可能拖慢长输出。';
        if (key === 'residency') return flash ? '按复用情况替换专家缓存，保持原有投影布局。' :
            '用部分动态缓存固定专家层，减少运行时对原文件的依赖，可能延长启动。';
        if (key === 'representation') return flash ? '保持专家分配，用剩余显存缓存 FP32 投影。' :
            '最多分配 128 MiB 缓存投影，可能减少可动态替换的专家槽。';
        return flash ? '结合专家复用情况和剩余显存，调整替换策略并缓存投影。' :
            '一起核算常驻专家和投影缓存。投影上限 128 MiB，优先留足动态槽。';
    }

    function settings(config, choice = 'baseline', cpu = 0, mtp = '0') {
        if (!cpu && config.codec_policy === 'elastic' && config.inference?.cpu_experts)
            return inference.settings(config);
        const result = {codec_policy:choice};
        if (choice !== 'phase' && config.inference?.rt_chain && prefill.volta(config,app.state.devices))
            result.inference = {...config.inference,ahead:false,rt_chain:false};
        else if (choice !== 'phase' && config.inference?.ahead) result.inference = {...config.inference,ahead:false};
        if (choice !== config.codec_policy && inference.flashBoost(config)) {
            result.inference = {...(result.inference || config.inference)};
            delete result.inference.matmul;
        }
        if (cpu || config.inference?.cpu_experts) {
            // The baseline quote also drops only CPU assistance.
            if (!cpu) mtp = config.inference.mtp ?? '0';
            result.inference = {model_id:'qwen4-35b-a3b',mtp,lookup:0};
            if (app.state.capabilities.qwen_stream_boost && inference.mixed(config) && !inference.flashBoost(config))
                result.inference.matmul = config.inference.matmul;
            if (cpu) result.inference.cpu_experts = cpu;
        }
        return result;
    }

    function choose(state, quote) {
        const current = state.config.codec_policy || 'baseline';
        const id = state.plan?.model_id || state.capabilities.model_id;
        const helper = state.plan?.prefill_helper;
        const cpu = state.config.inference?.cpu_experts || 0, cores = state.config.cores;
        const single = state.config.parallel === 1;
        const pair = state.config.parallel === 2 && available(state).includes('elastic');
        const assistKey = pair ? 'elastic' : 'mapped';
        const canAuto = single && id === 'qwen4-35b-a3b' && state.capabilities.qwen_stream_boost;
        const stored = state.config.inference?.mtp;
        const supported = canAuto ? ['auto','1','2'] : cpu && single ? ['1','2'] : [];
        const currentDepth = supported.includes(stored) ? stored : '0';
        const assist = state.capabilities.cpu_gate_option ? html`<div id="cpu-assist" hidden>
            <label class="reference"><span id="cpu-budget">CPU 协助预算</span>
                <select id="cpu-experts" autocomplete="off" aria-describedby="cpu-info" ${disabled(cores < 4)}>
                    <option value="0">关闭</option>${[1,2,3,4].map(n => html`<option value="${n}">${n}</option>`)}
                </select>
            </label>
            ${single ? html`<label class="reference">MTP 深度 · 单路可选
                <select id="cpu-mtp" autocomplete="off" aria-describedby="cpu-info">
                    <option value="0">关闭</option>${canAuto ? html`<option value="auto">自动 · 最多 2 步</option>` : ''}
                    <option value="1">固定 1 步</option><option value="2">固定 2 步</option>
                </select>
            </label>` : ''}
            <small id="cpu-info" aria-live="polite"></small>
        </div>` : '';
        let choice = current;
        modal('选择压缩与驻留策略', html`<p>${models.name(id)} · 原权重文件不变。调整专家驻留不会更改历史精度设置。${id === 'qwen4-35b-a3b' ? '手选策略会暂时停用自动调优。' : ''}</p>
            <div id="policy-options" role="group" aria-label="可用策略">
                ${available(state).map(key => html`<button data-policy="${key}" aria-pressed="${key === current}">
                    <strong>${helper && key === 'phase' ? '按长度分段' : title(key)}${key === current ? ' · 当前' : ''}</strong>
                    <small>${helper ? key === 'phase' ?
                        '8,192 词元起可借卡。首轮按长度选择 1,024、2,048 或 4,096 行分段，跨卡交接自动比较原码与无损压缩。' :
                        '使用固定窗口的长文分段，按原始布局交接。' : pair && key === 'elastic' ?
                        '单卡双路共享冷专家，CPU 协助预填和合批解码。关闭 MTP、原文查找和前缀缓存。' :
                        explanation(key,id)}${key === 'mapped' && assist ? ' 可选 CPU 协助。' : ''}</small></button>
                    ${key === assistKey ? assist : ''}`)}
            </div>
            ${state.config.inference?.ahead ? html`<p>切换到其他策略会关闭提前验证。</p>` : ''}
            ${state.config.inference?.rt_chain && prefill.volta(state.config,state.devices) ?
                html`<p>这组混合双卡离开分阶段驻留时，RT 将恢复单步。</p>` : ''}
            ${inference.flashBoost(state.config) ? html`<p>更换驻留策略后会回到日用档，预览通过后可重新选择 Flash Boost。</p>` : ''}
            <p>以当前预算重新核算。预览通过后用于下一次启动，不影响运行中的服务。</p>`,
            '重新核算', () => quote(settings(state.config,choice,count(),depth?.value)));
        const group = el('policy-options'), select = el('cpu-experts'), depth = el('cpu-mtp');
        const count = () => choice === assistKey && select ? Number(select.value) : 0;
        function assistHint() {
            if (cores < 4) return '需要至少 4 个物理核，请调整核数后重新预览。';
            if (pair) return '按 512 行预填，使用独立 KV。实际线程分工以预览为准。关闭 CPU 协助会恢复默认分配。';
            if (!count() && cpu) return currentDepth === '0' ? '关闭 CPU 协助，MTP 和原文查找保持关闭。' :
                `仅关闭 CPU 协助。MTP 保持${currentDepth === 'auto' ? '自动深度' : '固定 ' + currentDepth + ' 步'}，原文查找保持关闭。`;
            if (depth && depth.value !== '0')
                return `CPU 仅协助预填，使用 ${cores - 1} 个工作线程。分流预算不占动态专家槽。GPU 负责解码和验证，原文查找关闭。`;
            const draft = single ? '开启 MTP 后，CPU 只协助预填。' : '双路关闭 MTP。';
            return `${draft}启用协助后关闭原文查找，用 ${cores - 2} 个工作线程协助解码的门控和上投影。`;
        }
        function update() {
            for (const b of group.querySelectorAll('button')) b.setAttribute('aria-pressed', b.dataset.policy === choice);
            if (depth) {
                depth.disabled = !count();
                if (depth.disabled) depth.value = currentDepth;
            }
            if (select) {
                el('cpu-assist').hidden = choice !== assistKey;
                put('cpu-budget',depth && depth.value !== '0' ? 'CPU 协助 · 预填分流预算' : 'CPU 协助 · 解码每层专家上限');
                put('cpu-info',assistHint());
            }
            el('accept').disabled = (pair && choice === assistKey && (!count() || cores < 4)) ||
                (choice === current && count() === cpu && (!depth || depth.value === currentDepth));
        }
        if (depth) {
            depth.value = currentDepth;
            depth.onchange = update;
        }
        if (select) {
            select.value = String(cpu);
            select.onchange = () => {
                if (pair && select.value === '0') choice = 'baseline';
                update();
            };
        }
        update();
        group.onclick = event => {
            const button = event.target.closest('button');
            if (!button) return;
            choice = button.dataset.policy;
            if (pair && choice === assistKey && select && select.value === '0') select.value = '4';
            update();
        };
    }

    // Mapped weights are already included in pinned_bytes, but excluded from host_weights.
    const hostWeights = p => p.host_weights + (p.mapped_expert_bytes || 0) + (p.mapped_embedding_bytes || 0);

    function comparison(plan, base) {
        plan = {...plan,host_weights:hostWeights(plan)};
        base = {...base,host_weights:hostWeights(base)};
        const bonsai = isBonsai(plan.model_id);
        const rows = [['计划显存','vram_bytes'],['主干 KV','kv_bytes'],['FP16 历史层','kv_fp16_layers',number],
            ['INT8 历史层','kv_i8_layers',number],['专家显存','expert_cache_bytes']];
        if (!bonsai) rows.push(['常驻专家层','resident_expert_layers',number],[isFlash(plan.model_id) ? '每层槽数下限' : '动态专家槽','expert_cache_slots',number],
            ['主存权重','host_weights'],['文件后备','ssd_backing_bytes'],['投影缓存','projection_cache_bytes'],
            ['每步上传上限','max_expert_h2d_per_step']);
        if (plan.model_id === 'qwen4-35b-a3b')
            rows.push(['全机轮换面板数','adaptive_layers',number],['锁页专家','mapped_expert_bytes'],['锁页输入词表','mapped_embedding_bytes'],
                ['文件输入词表','file_embedding_bytes'],['输入暂存区','embedding_staging_bytes'],
                ['锁页峰值','peak_pinned_bytes'],['预填区借槽','decode_extra_slots',number]);
        if (isFlash(plan.model_id)) rows.push(['RT 最大深度','mtp_max',number],['压缩行缓存','ple_cache_bytes'],['锁页专家','mapped_expert_bytes']);
        if (plan.cpu_gate_slots && !isFlash(plan.model_id))
            rows.push([plan.codec_policy === 'elastic' ? 'CPU 每层专家上限' :
                plan.mtp_max ? 'CPU 预填分流预算' : 'CPU 临时槽（已计入）','cpu_gate_slots',number]);
        if (plan.expert_down_slots) rows.push(['解码借用 · 下投影','expert_down_slots',number]);
        const changes = rows.filter(([,k]) => hasNumber(base[k]) && hasNumber(plan[k]) && base[k] !== plan[k]);
        if (!changes.length) return html`<p>与默认分配相比，已报告的显存、权重和传输预算相同。实际速度请通过请求验证。</p>`;
        return html`<table class="compare-grid policy-cost">
            <thead><tr><th scope="col">核算项目</th><th scope="col">默认</th><th scope="col">当前</th><th scope="col">差额</th></tr></thead>
            <tbody>${changes.map(([label,k,format=memory]) => {
                const delta = plan[k] - base[k];
                return html`<tr><th scope="row">${label}</th>
                    <td title="${number(base[k])}">${format(base[k])}</td><td title="${number(plan[k])}">${format(plan[k])}</td>
                    <td>${delta > 0 ? '+' : '−'}${format(Math.abs(delta))}</td></tr>`;
            })}</tbody>
        </table>`;
    }

    function cost(state) {
        const {plan,codec_baseline:base} = state;
        const manual = state.config.codec_policy !== 'baseline';
        const moved = hostWeights(base) + base.ssd_backing_bytes - hostWeights(plan) - plan.ssd_backing_bytes;
        return html`<section class="panel policy-result">
            <div class="row"><h3>同预算对照 · ${title(plan.codec_policy)}</h3>
                ${manual ? html`<button class="link" id="restore-policy" ${disabled(app.busy())}>切回默认并预览</button>` :
                    html`<a href="#bunny">管理 Bunny 策略 ${icon('arrow')}</a>`}</div>
            ${comparison(plan,base)}
            ${plan.model_id === 'qwen4-35b-a3b' && plan.ssd_backing_bytes > 0 && plan.expert_cache_slots < base.expert_cache_slots ?
                html`<p class="warning">仍有专家依赖原文件。动态槽比默认少 ${number(base.expert_cache_slots-plan.expert_cache_slots)} 个，长回答可能反复搬运权重。偏重持续生成时建议保留默认分配。</p>` : ''}
            ${plan.flash_prefill_split ? html`<p>长文预填从第 ${plan.flash_prefill_split} 层起交给后卡，单路生成从第 ${plan.stages[0].end} 层起交接。两卡各存一份第 ${layerRange(plan.flash_prefill_split,plan.stages[0].end)}的权重。</p>` : ''}
            ${plan.flash_duet_splits ? html`<p>两路同时生成时，主路在第 ${plan.flash_duet_splits[0]} 层后交接，第二路在第 ${plan.flash_duet_splits[1]} 层后交接。任一路结束后，另一条回到单路分工。</p>` : ''}
            ${plan.model_id === 'qwen4-35b-a3b' && moved > 0 && plan.resident_expert_layers > base.resident_expert_layers ?
                html`<p>有 ${memory(moved)} 专家权重改为在启动时预载。启动可能更慢，运行时对原文件的依赖减少。</p>` : ''}
        </section>`;
    }

    function cpuDetails(plan) {
        const {cpu_gate_slots:budget,cpu_gate_workers:workers} = plan;
        if (!budget) return '';
        if (plan.codec_policy === 'elastic' && plan.batch_decode)
            return html`<p>双路合批解码 · CPU 计算 ${workers} 线程，搬运 ${plan.cpu_upload_workers || 0} 线程。解码每层最多协助 ${budget} 个专家。
                预填窗口 ${plan.prefill_window} 行，独立 KV。MTP、原文查找和前缀缓存已关闭。</p>`;
        if (isFlash(plan.model_id)) return html`<p>CPU 协助 · 基础工作线程 ${workers} 个。预填按读取负载借用读线程，动态分配冷专家。解码每层每步最多协助 ${budget} 个专家。</p>`;
        if (plan.mtp_max) return html`<p>CPU 仅协助预填 · ${workers} 个工作线程，分流预算 ${budget}，不占动态专家槽。
            MTP ${plan.adaptive_mtp ? '自动，最多' : '固定'} ${plan.mtp_max} 步，原文查找关闭。GPU 负责解码和验证。</p>`;
        return html`<p>CPU 协助 · ${workers} 核计算，2 核协调和提交。MTP 和原文查找关闭。
            动态槽含 ${budget} 个临时槽，余下 ${number(plan.expert_cache_slots - budget)} 个可复用。实际采用量见请求详情。</p>`;
    }

    function kvLayout(plan, config) {
        const labels = {f32:'FP32',f16:'FP16',i8:'INT8',prefix8:'INT8 · 首窗 FP32',mixed:'混合精度'};
        const {kv_layers:layers,kv_fp16_layers:half,kv_i8_layers:i8,kv_bytes:used,kv_f32_bytes:full} = plan;
        const format = labels[plan.kv_format] || '布局未知';
        const grant = config?.kv_format || plan.bunny?.requested_kv_format;
        const choice = grant === 'adaptive' ? '允许自适应 · ' : '';
        const compact = plan.kv_format && plan.kv_format !== 'f32';
        const saved = full > used && used > 0 ? full - used : 0;
        const known = layers > 0 && [layers,half,i8].every(hasNumber);
        const protectedRows = [['FP16',plan.kv_fp16_prefix_tokens],['INT8',plan.kv_prefix_tokens]];
        if (isBonsai(plan.model_id)) return html`<p>历史 KV · ${format}</p>`;
        return html`<details class="storage">
            <summary>历史 KV · ${choice}${format} · ${used > 0 ? memory(used) : '占用未知'}</summary>
            <dl class="facts plan-facts">
                <dt>主干 KV 层</dt><dd>${known ?
                    `FP32 × ${layers-half-i8} · FP16 × ${half} · INT8 × ${i8}` : '未知'}</dd>
                ${protectedRows.filter(([,n]) => n > 0).map(([type,n]) => html`<dt>${type} 层</dt><dd>前 ${number(n)} token 保留 FP32</dd>`)}
                ${plan.kv_pool_bytes > 0 ? html`<dt>共享 KV 池</dt><dd>${memory(plan.kv_pool_bytes)}</dd>` : ''}
                ${saved ? html`<dt>同容量 FP32</dt><dd>${memory(full)} · KV 节省 ${memory(saved)}</dd>` : ''}
                <dt>专家显存 / 全驻留</dt><dd>${plan.expert_full_bytes > 0 ?
                    usedOf(plan.expert_cache_bytes,plan.expert_full_bytes) : '未知'}</dd>
                ${plan.stages?.filter(s => hasNumber(s.slots)).map(s => html`
                    <dt>GPU ${s.gpu}</dt><dd>${isFlash(plan.model_id) ? '每层专家槽' : '动态槽'} ${number(s.slots)}</dd>`)}
            </dl>
            ${compact ? html`<p>历史精度降低可能改变回答。KV 节省的空间可供专家和工作区使用，实际耗时见运行页。</p>` :
                grant === 'adaptive' && plan.kv_format === 'f32' ? html`<p>${plan.bunny?.format === 'bunny-service-v2' &&
                    !plan.bunny_recipe?.kv ? '已应用的自动调优方案保留 FP32。' : '本次布局保留 FP32，未压缩历史。'}</p>` : ''}
        </details>`;
    }

    function render(plan, state, config = state?.config) {
        if (plan.replicas) return html`<details class="storage">
            <summary>副本分配 · 每路独立 KV</summary>
            ${plan.replicas.map(p => html`<dl class="facts plan-facts">
                <dt>${'ABC'[p.replica]} 组 · ${p.parallel} 路</dt>
                <dd>GPU ${p.stages.map(s => s.gpu).join(' + ')} · ${p.cores} 核</dd>
                <dt>每路上下文</dt><dd>${number(p.context_per_lane)} token · 预填 ${number(p.prefill_window)} 行</dd>
                <dt>历史 KV</dt><dd>${p.kv_format === 'f32' ? 'FP32' : '布局未知'} · ${p.kv_bytes > 0 ? memory(p.kv_bytes) : '占用未知'}</dd>
                <dt>内存 / 锁页上限</dt><dd>${memory(p.ram_limit_bytes)} / ${memory(p.pinned_limit_bytes)}</dd>
            </dl>`)}
            <p>每组常驻 40 层，仅多路组联合验证。MTP 自动调节，原文查找上限 ${plan.lookup_max}。</p>
        </details>`;
        const kv = kvLayout(plan,config);
        if (plan.prefill_helper) return html`${kv}<div class="storage">
            ${state ? '' : prefill.reserves(plan)}${inference.status(plan,state)}
            ${state && available(state).length > 1 ? html`<div class="row">
                <span>${plan.codec_policy === 'phase' ? '按长度分段 · 自适应传输' : '固定分段 · 原码传输'}</span>
                <button class="link" id="choose-policy" aria-haspopup="dialog" ${disabled(app.busy())}>切换策略 ${icon('arrow')}</button>
            </div>` : ''}
        </div>`;
        const id = plan.model_id || state?.capabilities.model_id;
        const key = plan.codec_policy || 'baseline';
        const bonsai = isBonsai(id);
        const backup = state?.codec_baseline?.ssd_backing_bytes;
        const canChoose = state && !state.config.inference?.wide_cache && available(state).length > 1;
        const total = plan.stages?.at(-1)?.end;
        const resident = plan.resident_expert_layers;
        const host = isFlash(id) && plan.stages?.find(s => s.host_slots);
        const layers = hasNumber(resident) && total ? `${resident} / ${total} 层专家常驻` : '';
        const slots = plan.expert_cache_slots > 0 ? (isFlash(id) ?
            '每层至少 ' + number(plan.expert_cache_slots) + ' 个专家槽' : number(plan.expert_cache_slots) + ' 个动态槽') : '';
        const label = bonsai ? '三值权重常驻显存' : [layers,slots].filter(Boolean).join(' · ');
        const metrics = bonsai ? [
            ['各路状态和工作区',plan.state_and_work_bytes], ['每路状态',plan.per_lane_bytes]
        ] : [
            ['主存权重',hostWeights(plan)], ['文件后备',plan.ssd_backing_bytes],
            ['每步专家上传上限',plan.max_expert_h2d_per_step]
        ];
        const loans = id === 'qwen4-35b-a3b' ? plan.stages?.reduce((n,s) => n + (s.kv_loan_slots || 0) + (s.decode_extra_slots || 0),0) : 0;
        if (isFlash(id) && plan.ple_cache_bytes > 0) metrics.push(['压缩行缓存',plan.ple_cache_bytes]);
        if (isFlash(id) && plan.mapped_expert_bytes > 0) metrics.push(['其中锁页专家',plan.mapped_expert_bytes]);
        return html`${kv}<div class="storage">
            <div class="row"><h3>压缩与驻留 <small>${title(key)}</small></h3>
                ${canChoose ? html`<button class="link" id="choose-policy" aria-haspopup="dialog" ${disabled(app.busy())}>切换策略 ${icon('arrow')}</button>` : ''}</div>
            ${plan.flash_fused_fp32 ? html`<p>已启用实验计算，长文可能产生不同回答。选择分阶段驻留可恢复标准计算。</p>` : ''}
            ${label ? html`<p>${label}</p>` : ''}
            ${cpuDetails(plan)}
            ${plan.mapped_expert_bytes && plan.kv_pool_tokens && plan.parallel === 2 ? html`<p>双路共享 ${number(plan.kv_pool_tokens)} 个 KV 位置。空闲尾页最多再容纳 ${number(plan.stages[0].kv_loan_slots)} 个专家。两条长任务可同时出字，优先整组完成时间时建议选单路。</p>` : ''}
            ${plan.adaptive_layers > 0 ? html`<p>全机共 ${number(plan.adaptive_layers)} 个轮换面板。当次分层预填达到 2,048 行且槽位足够时，每个流式阶段借用一至两个面板。单面板在注意力和路由计算时装入专家，双面板可提前准备下一层。</p>` : ''}
            <div class="storage-metrics">
                ${metrics.filter(([,n]) => hasNumber(n)).map(([name,n]) => html`<div><small>${name}</small><strong>${memory(n)}</strong></div>`)}
            </div>
            ${host ? html`<p>每个流式层在主存保留 ${number(host.host_slots)} 个压缩专家槽，其中 ${number(host.pinned_slots)} 个可直接上传。首次访问时填充，锁页已计入 RAM。</p>` :
                plan.mapped_expert_bytes > 0 ? html`<p>GPU 直取 ${memory(plan.mapped_expert_bytes)} 专家权重，已计入锁页额度。</p>` : ''}
            ${plan.mapped_embedding_bytes > 0 ? html`<p>输入词表借用 ${memory(plan.mapped_embedding_bytes)} 锁页内存，显存留给专家缓存。输出投影仍在显卡上。</p>` : ''}
            ${plan.file_embedding_bytes > 0 ? html`<p>输入词表按行从文件读取，使用 ${memory(plan.embedding_staging_bytes)} 暂存区，已计入锁页峰值。首次访问会受磁盘速度影响。</p>` : ''}
            ${loans > 0 ? html`<p>生成时最多临借 ${number(loans)} 个专家槽，其中预填工作区提供 ${number(plan.decode_extra_slots || 0)} 个。其余随上下文增长归还。</p>` : ''}
            ${plan.ssd_backing_bytes > 0 || backup > 0 ? html`<p>文件后备是依赖原文件的权重大小。实际读取量随请求和缓存变化。</p>` : ''}
            ${inference.status(plan,state)}
            ${plan.codec_decision ? html`<details><summary>引擎选择依据</summary><p class="mono">${plan.codec_decision}</p></details>` : ''}
        </div>`;
    }
    return {render,choose,title,cost,known,settings};
})();
