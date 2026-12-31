'use strict';

const telemetry = (() => {
    const id = n => String(n).padStart(2,'0');
    function standby(state, review) {
        const {config:c, service:s, devices} = state;
        const p = state.plan && deploy.matches(state) ? state.plan : null;
        const failed = s.status === 'error' || (state.task?.action === 'start' && state.task.status === 'error');
        const loaded = !!c.weights, ready = !!p && !failed;
        const list = c.gpus.map(g => ({...g,card:devices.find(d=>d.gpu === g.gpu)}));
        const model = loaded ? stackPortrait.identity(c,p?.model_id) : '等待选择模型';
        const stages = p ? hardware.stages(p) : [];
        const label = !loaded ? '选择权重' : !ready ? '检查部署' : '确认部署';
        const step = (n, name, value, done) => html`<div data-checked="${done}">
            <span>${id(n)}<i></i>${name}</span><strong>${value}</strong></div>`;
        const issue = state.diagnostics.find(d=>d.level==='error');
        return html`<div class="rt-base">
            <div class="rt-manifest">
                <header class="rt-tag"><i></i> ${failed?'ERROR':ready?'READY TO LOAD':'STANDBY'}<span>02 / LOCAL</span></header>
                <h2>${failed?'服务启动失败':review?'服务已停止':ready?'等待启动':'尚未启动服务'}</h2>
                <p>${issue?.message || (ready ? '预算核算完成。在部署页确认后，模型将加载到下方设备。' :
                    loaded?'已载入部署参数。核算显存与内存预算后，可在部署页启动推理。':'选择本机权重并分配显存，启动后在这里发送请求、观察吞吐和队列。')}</p>
                <div class="rt-check">
                ${step(1,'模型',model,loaded)}
                ${step(2,'资源',list.length?`${list.length} GPU　/　${number(c.cores)} 核`:'待选择',!!list.length)}
                ${step(3,'预算',p?memory(p.vram_bytes):'待核算',!!p)}
                </div>
                <div class="actions">
                    <a class="button primary" href="#deploy">${label} ${icon('arrow')}</a>
                    ${loaded && !p && deploy.matches(state) ? html`<button id="rt-check-plan" ${disabled(app.busy())}>${icon('settings')} 预览预算</button>`:''}
                    ${failed ? html`<button data-diag>查看诊断</button>`:html`<a class="button" href="#replay">实测回放</a>`}
                </div>
            </div>
            <div class="rt-dock" aria-hidden="true">
                <svg viewBox="0 0 680 380" fill="none">
                    <defs><pattern id="rt-hatch" width="5" height="5" patternTransform="rotate(35)" patternUnits="userSpaceOnUse">
                        <path d="M0 0v5" stroke="currentColor" stroke-width="1.4"/></pattern></defs>
                    <g transform="translate(340 200) rotate(-12) scale(1 .57)">
                        <circle r="246" stroke="#61726d" stroke-width="1"/>
                        <circle r="274" stroke="currentColor" stroke-width="7" stroke-dasharray="1 5"/>
                        <circle r="213" stroke="url(#rt-hatch)" stroke-width="34" stroke-dasharray="110 48 30 262"/>
                        <circle r="245" stroke="currentColor" stroke-width="4" stroke-dasharray="320 520 270 435"/>
                        <path d="M0-294V294M-306 0H306" stroke="#8ca29c" stroke-dasharray="5 7"/>
                    </g>
                    <path d="M280 80H130L94 44H17M390 258H529L597 326H658" stroke="#adbfb6"/>
                    <path d="M14 41h6v6h-6ZM655 323h6v6h-6Z" fill="currentColor"/>
                </svg>
                <div class="rt-machine">${list[0]?.card ? hardware.device(list[0].card) : icon('gpu')}</div>
                <span>${list.length?'GPU '+id(list[0].gpu)+'　/　'+gpuName(list[0].card):'NO DEVICE'}</span>
                <span>${p?'显存计划　'+memory(p.vram_bytes):list.length?'主卡限额　'+memory(list[0].vram_mib*2**20):'尚未配置'}</span>
            </div>
        </div>
        <div class="rt-map">
            <header><i></i>推理资源 <small>ALLOCATION</small><a href="#overview">计算阵列 ${icon('arrow')}</a></header>
            <div class="rt-cells">
                <div><small>主机内存上限</small><b>${memory(c.ram_mib*2**20)}</b><em>${number(c.cores)} 物理核</em></div>
                ${list.map(g=>{
                    const place = stages.find(a=>a.gpu===g.gpu);
                    return html`<div><small>GPU ${id(g.gpu)}　${gpuName(g.card)}</small>
                        <b>${memory(g.vram_mib*2**20)}</b>
                        <em>${place&&hasNumber(place.begin)?layerRange(place.begin,place.end):'显存限额'}</em></div>`;
                })}
                <div><small>上下文 × 并发</small><b>${compactTokens(p?.context_per_lane??c.context)} × ${p?.parallel??c.parallel}</b>
                    <em>${goals[c.goal]||c.goal}</em></div>
                <div><small>计算档</small><b>${inference.mixed(c)?'Boost':'Strict'}</b>
                    <em>${inference.mixed(c)?'实验':'日用'}</em></div>
            </div>
        </div>${review}`;
    }

    // Mirrors can have a different owner in each phase. The two tracks
    // represent a plan, not utilization samples.
    function placement({service:s,devices}) {
        const p=s.plan;
        if (!p?.stages?.length || p.replicas?.length) return '';
        const stages=hardware.stages(p);
        const count=Math.max(...p.stages.map(t=>t.end));
        if (!count) return '';
        const input=hardware.prefillStages(p);
        const tone=['#e2ff21','#65dfff','#ff976b','#ca9eff'];
        function track(title,parts) {
            const names=parts.map(t=>`GPU ${id(t.gpu)} · ${layerRange(t.begin,t.end)}`).join('　/　');
            return html`<span class="rt-layers" title="${names}">
                <span>${title}</span>
                <span role="img" aria-label="${names}">
                    ${parts.map(t=>html`<i style="flex:${t.end-t.begin};--color:${tone[stages.findIndex(s=>s.gpu===t.gpu)%4]};--n:${t.end-t.begin}"></i>`)}
                </span>
                <em>${parts.map(t=>t.end-t.begin).join(' + ')}</em>
            </span>`;
        }
        return html`<button type="button" id="rt-map-button" aria-label="查看启动时的逐卡分配与内存预算">
            <span class="rt-chips">
                ${stages.map((t,i)=>{
                    const d=devices.find(g=>g.gpu===t.gpu);
                    return html`<span style="--color:${tone[i%4]}">
                        ${d ? hardware.device(d):''}
                        <span><small>GPU ${id(t.gpu)}　/　${i>=p.stages.length?'协助预填':memory(t.bytes)}</small>
                        <strong>${gpuName(d)}</strong></span>
                    </span>`;
                })}
            </span>
            <span class="rt-tracks">
                ${p.prefill_helper ? track('预填助手',stages.slice(p.stages.length)) : track('长文预填',input)}
                ${track(p.flash_duet?'主路生成':'单路生成',p.stages)}
            </span>
            <span class="rt-plan-key">
                <small>${count} LAYERS　/　${compactTokens(p.context_per_lane)} × ${p.parallel}</small>
                <strong>查看部署分配 ${icon('arrow')}</strong>
            </span>
        </button>`;
    }
    function verification(r) {
        const {proposed:n,accepted,verified_rows:rows,verified_batches:batches,flash_ahead:ahead}=r;
        if (!n || !hasNumber(accepted)) return '';
        const pair=ahead?.enabled && ahead.attempts>0;
        const times=[['排队',r.queue_ms],['预填',r.prompt_ms],['生成',r.decode_ms]];
        const total=times.reduce((sum,[,ms])=>sum+ms,0);
        return html`<div class="rt-verification">
            <div class="rt-counts">
                <div><small>草稿采纳</small><b>${decimal(pct(accepted,n),1)}<em>%</em></b></div>
                <div><small>验证批次</small><b>${number(batches)}</b></div>
                <div><small>每批验证</small><b>${batches?decimal(rows/batches):'—'}<em> 行</em></b></div>
                <div><small>${pair?'提前验证复用':'实际起草'}</small>
                    <b>${pair?decimal(pct(ahead.reused,ahead.attempts),1):number(r.drafted)}<em>${pair?'%':' 步'}</em></b></div>
            </div>
            <div class="rt-stripe" title="采纳 ${number(accepted)}　/　提议 ${number(n)} token"><i style="width:${pct(accepted,n)}%"></i></div>
            ${total>0 ? html`<div class="rt-segments" aria-label="排队、预填和生成所用时间">
                ${times.map(([name,ms])=>html`<span title="${name} ${decimal(ms,1)} ms" style="width:${pct(ms,total)}%"></span>`)}
            </div>
            <div class="rt-phases">${times.map(([name,ms])=>
                html`<span>${name} ${ms<1000?number(ms)+' ms':seconds(ms)+' s'}</span>`)}</div>`:''}
        </div>`;
    }

    // Only the service clock and this account's committed tokens form a rate.
    // The colored rail below the chart is instantaneous queue telemetry.
    let key, cursor;
    const samples = [], intervals = [];
    function sample({service:s, at_ms:at, token_sequence:tokens, requests}) {
        const identity = [s.incarnation,s.port,s.model].join(':');
        const last = samples.at(-1);
        const live = ['ok','draining'].includes(s.status) && hasNumber(at) && hasNumber(tokens);
        if (key !== identity || !live || at - last?.at > 60000 ||
            at < last?.at || tokens < last?.tokens) {
            samples.length = intervals.length = 0;
            cursor = null;
        }
        key = identity;
        if (!live || samples.at(-1)?.at === at) return;
        const writing = requests.filter(r => r.status==='running' && r.output_tokens>0).length;
        const reading = requests.filter(r => r.status==='running' && !r.output_tokens).length;
        const previous=samples.at(-1);
        samples.push({at,tokens});
        if (!previous) return;
        const delta=tokens-previous.tokens;
        intervals.push({at,start:previous.at,writing,reading,waiting:s.queued,delta,value:1000*delta/(at-previous.at)});
        while (intervals.length>1 && at-intervals[0].at>60000) {
            samples.shift();
            intervals.shift();
        }
    }
    function plot() {
        const last=samples.at(-1), first=samples[0], elapsed=last?.at-first?.at;
        if (!intervals.length || !last.tokens && !intervals.some(r=>r.reading || r.waiting)) {
            const message = !last ? '引擎暂未报告吞吐数据' : !last.tokens ? '收到输出后显示吞吐曲线' : '等待下一次采样';
            return html`<div class="rt-scope"><div class="rt-scales">本账号吞吐</div>
                <p class="empty">${message}</p></div>`;
        }
        const peak = Math.max(...intervals.map(r=>r.value));
        const average = (last.tokens-first.tokens)*1000/elapsed;
        const scale = Math.max(1,Math.ceil(peak/20)*20);
        const x = t => Math.round((t-first.at)/elapsed*9000)/10;
        const y = v => Math.round(1050-v/scale*1000)/10;
        const trace = intervals.map(r => `V${y(r.value)}H${x(r.at)}`).join('');
        const rail = intervals.map(r=>html`<rect x="${x(r.start)}" y="112" width="${x(r.at)-x(r.start)}" height="6"
            fill="${r.writing?'#e2ff21':r.reading?'#64daff':r.waiting?'#ff9365':'#323d3a'}"/>`);
        return html`<div class="rt-scope" aria-label="本账号每秒输出 token，含空闲时间">
            <div class="rt-scales"><span>窗口均值 <b>${decimal(average,1)}</b></span>
                <span>峰值 <b>${decimal(peak,1)}</b></span>
                <span>${decimal(elapsed/1000,1)} s</span></div>
            <div class="rt-grid" id="rt-chart" role="slider" aria-label="按时间查看吞吐，左右键选取采样" tabindex="0"
                aria-valuemin="0" aria-valuemax="${Math.max(0,intervals.length-1)}" aria-valuenow="${Math.max(0,intervals.length-1)}">
                <svg viewBox="0 0 900 120" preserveAspectRatio="none" aria-hidden="true">
                    <defs>
                        <linearGradient id="rt-fill" x2="0" y2="1">
                            <stop stop-color="#d1fe1c" stop-opacity=".58"/><stop offset="1" stop-color="#95b739" stop-opacity=".07"/>
                        </linearGradient>
                        <pattern id="rt-bands" width="6" height="120" patternUnits="userSpaceOnUse">
                            <rect width="4" height="120" fill="url(#rt-fill)"/>
                        </pattern>
                    </defs>
                    <path d="M0 5H900M0 30H900M0 55H900M0 80H900M0 105H900" stroke="#52625a" stroke-dasharray="2 3"/>
                    <path d="M0 105${trace}V105Z" fill="url(#rt-bands)"/>
                    <path d="M0 105${trace}" stroke="#e2ff21" stroke-width="1.8" fill="none" vector-effect="non-scaling-stroke"/>
                    ${rail}
                </svg>
                <i id="rt-cursor" hidden></i><output id="rt-tooltip" hidden></output>
            </div>
            <div class="rt-legend"><span>预填</span><span>生成</span><span>排队</span><small>逐段查看 ↔</small></div>
        </div>`;
    }
    function seek(i) {
        const line=el('rt-cursor'),tip=el('rt-tooltip'),r=intervals[i];
        cursor=r?.at;
        if (!line) return;
        line.hidden=tip.hidden=!r;
        if(!r) return;
        const last=intervals.at(-1).at, first=intervals[0].start;
        const pos=100*((r.start+r.at)/2-first)/(last-first);
        line.style.left=pos+'%';
        tip.style[pos>50?'left':'right']='auto';
        tip.style[pos>50?'right':'left']=(pos>50?100-pos:pos)+'%';
        const label=`${decimal((last-r.at)/1000,1)} 秒前 · ${decimal(r.value,1)} tok/s`;
        tip.textContent=`${label}\n${number(r.delta)} token / ${number(r.at-r.start)} ms\n预填 ${r.reading} · 生成 ${r.writing} · 排队 ${number(r.waiting)}`;
        el('rt-chart').setAttribute('aria-valuenow',i);
        el('rt-chart').setAttribute('aria-valuetext',label);
    }
    function mount() {
        el('rt-route').onclick=()=>{
            const details=el('service-budget').querySelector('details');
            if(!details) return;
            details.open=true;
            details.querySelector('summary').focus({preventScroll:true});
            details.scrollIntoView({block:'start'});
        };
        const node=el('throughput');
        node.addEventListener('pointermove',event=>{
            const chart=el('rt-chart');
            if(!chart || !intervals.length || !chart.contains(event.target)) return seek(-1);
            const {left,width}=chart.getBoundingClientRect(), first=intervals[0].start;
            const time=first+(event.clientX-left)/width*(intervals.at(-1).at-first);
            seek(intervals.findIndex(r=>r.at>=time));
        });
        node.onpointerleave=()=>seek(-1);
        node.addEventListener('keydown',e=>{
            if (e.target.id!=='rt-chart' || !intervals.length) return;
            const last=intervals.length-1;
            const i=cursor==null?last:intervals.findIndex(r=>r.at===cursor);
            const next={Home:0,End:last,ArrowLeft:i-1,ArrowRight:i+1,Escape:-1}[e.key];
            if (next===undefined) return;
            e.preventDefault();
            seek(e.key==='Escape'?-1:Math.max(0,Math.min(last,next)));
        });
        el('service').addEventListener('click',e=>{
            if(e.target.closest('#rt-check-plan')) app.act('plan',{config:app.state.config});
        });
    }
    function render(state,hidden) {
        write('rt-route',hidden?'':placement(state));
        if(hidden) {
            write('throughput','');
            cursor=null;
            return;
        }
        const s=state.service, row=state.recent[0];
        const chart=plot();
        const last=samples.at(-1);
        write('throughput',html`<div class="rt-rate">
            <div class="rt-tag"><i></i> 本账号吞吐 <span>OUT / S</span></div>
            <div><b>${decimal(intervals.at(-1)?.value,1)}</b> tok/s</div>
            <p>累计输出 <strong>${number(last?.tokens)}</strong> token</p>
            <div class="rt-lanes"><span>运行 <b>${number(s.active)}</b></span>
                <span>排队 <b>${number(s.queued)}</b></span></div>
        </div>
        ${chart}
        <div class="rt-last">
            <div class="rt-tag">最近请求 <span>LAST</span></div>
            ${[['首段',number(row?.first_visible_ms),'ms'],['预填',decimal(row?.prefill_tps,1),'tok/s'],
                ['生成',decimal(row?.decode_tps,1),'tok/s']].map(([name,value,unit])=>
                html`<div><span>${name}</span><b>${value}</b><small>${unit}</small></div>`)}
        </div>`);
        if(cursor!=null) seek(intervals.findIndex(r=>r.at===cursor));
    }
    return {mount,render,sample,standby,verification,get history(){ return intervals; }};
})();
