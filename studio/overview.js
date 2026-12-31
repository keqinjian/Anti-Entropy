'use strict';

const overview = (() => {
    const root = el('overview');
    const m = 2**20;
    const sum = (xs,key) => xs.reduce((s,x)=>s+(x[key]||0),0);
    const tag = n => String(n).padStart(2,'0');
    const fill = (n,total) => html`<span class="ov-meter"><i style="width:${pct(n,total)}%"></i></span>`;
    // Each tick covers half a second. The latest measurement sits at the top.
    let sweep=null, trace=[];
    function signal() {
        trace=[];
        const history=telemetry.history;
        const now=history.at(-1)?.at;
        if(!now) return '';
        const peak=Math.max(1,...history.map(r=>r.value));
        const bars=[];
        let j=history.length-1;
        for(let i=0;i<120;++i) {
            const t=now-i*500-250;
            while(j>=0 && history[j].start>t) --j;
            if(j<0) break;
            const r=history[j], h=r.delta?5+Math.round(21*r.value/peak):r.reading||r.waiting?7:1;
            trace.push(r);
            const color=r.delta?'#ddff28':r.reading?'#61dfff':r.waiting?'#ff9359':'#677572';
            bars.push(html`<path transform="rotate(${-3*i-1.5})" stroke="${color}" d="M0 -192v-${h}"/>`);
        }
        return bars;
    }
    function dial() {
        const ticks = Array.from({length:120},(_,i) => html`<path transform="rotate(${i*3})"
            d="M0 -178v${i%10 ? i%5?3:7:13}" stroke="${i%10?'#848d83':'#e8efea'}" stroke-width="${i%5?.75:1.5}"/>`);
        return html`<svg class="ov-dial" viewBox="-210 -210 420 420" fill="none" aria-hidden="true">
            <circle r="185" stroke="#e6f2db" opacity=".32" stroke-dasharray="1 3"/>
            <circle r="156" stroke="#e6f2db" opacity=".15"/>
            ${ticks}
            <g id="ov-wave" stroke-width="4.5"></g>
            <path d="M-194-32v64m388-64v64M-7-194H7M-7 194H7" stroke="#afc1ba" stroke-width="2"/>
            <g transform="rotate(-90)">
                <circle r="188" stroke="#d9ff0f" opacity=".12" stroke-width="4"/>
                <circle id="ov-arc" r="188" pathLength="100" stroke="#e2ff21" stroke-width="2.4"/>
            </g>
            <path d="M0-181l-4-6h8Z" fill="#f1f3ea"/>
            <g id="ov-beam" visibility="hidden" stroke="#e4fff6">
                <path d="M0-93V-216M-5-194h10" stroke-dasharray="2 3"/>
                <circle r="4" cy="-188" fill="#0d1f24"/>
                <path d="M0-198v-17" stroke-width="6"/>
            </g>
            <path d="M-148-138h10m-5-5v10M138-138h10m-5-5v10M-148 138h10m-5-5v10M138 138h10m-5-5v10" stroke="#9ba69e"/>
        </svg>`;
    }
    function init(){
        write('overview',html`<div class="ov-title"><h1>本机推理</h1>
            <button id="ov-library" aria-haspopup="dialog">${icon('library')} 配置库</button>
        </div>
        <section class="ov-sky" aria-label="模型与服务">
            <div class="ov-orbit"><canvas aria-hidden="true" id="ov-field"></canvas>
                <div class="ov-core" id="ov-core"></div>${dial()}
                <button id="ov-lens" type="button" hidden aria-label="打开观测台，左右键回看一分钟内的吞吐">
                    <span>观测台 ↗</span></button></div>
            <div class="ov-lead" id="ov-lead"></div>
            <div id="ov-stats"></div>
        </section>
        <section class="ov-presets" id="ov-presets" hidden></section>
        <section class="ov-rack" aria-labelledby="ov-devices">
            <header><h2 id="ov-devices">本机资源</h2>
                <button id="ov-scan" class="link" title="读取本机设备容量快照">${icon('refresh')} 重新探测</button>
            </header>
            <div id="ov-boards"></div>
        </section>`);
        drawOrbit(el('ov-field'));
        const lens=el('ov-lens');
        const point=i=>{
            if (sweep===i) return;
            sweep=i;
            readout(app.state);
        };
        lens.onpointermove=e=>{
            if (e.pointerType==='touch') return;
            const b=lens.getBoundingClientRect();
            const x=(e.clientX-b.left)/b.width-.5, y=(e.clientY-b.top)/b.height-.5;
            const angle=(Math.atan2(-x,-y)/(2*Math.PI)+1)%1;
            const i=Math.floor(angle*120);
            point(Math.hypot(x,y)>.32 && i<trace.length ? i : null);
        };
        lens.onblur=lens.onpointerleave=()=>point(null);
        lens.onkeydown=e=>{
            if(!trace.length || !['ArrowLeft','ArrowRight'].includes(e.key)) return;
            e.preventDefault();
            const step=e.key==='ArrowLeft'?1:-1;
            point(Math.max(0,Math.min(trace.length-1,(sweep??0)+step)));
        };
        lens.onclick=()=>flowMonitor.open(trace[sweep]?.at);
        const rack = el('ov-boards');
        for (const event of ['pointerover','pointerleave','focusin','focusout']) {
            rack.addEventListener(event,e => {
                if (e.pointerType === 'touch') return;
                const card = event === 'pointerleave' || event === 'focusout' ? null : e.target.closest('[data-card]');
                readout(app.state,card?.dataset.card);
            });
        }
        el('ov-scan').onclick = () => app.act('refresh');
        root.onclick = e => {
            const button=e.target.closest('button');
            if (!button) return;
            if (button.dataset.card) inspect(Number(button.dataset.card));
            if (button.id==='ov-library') library.open();
            if (button.dataset.presetName) library.choose(button.dataset.presetName);
            if (button.id==='ov-choose') choose();
            if (button.id==='ov-plan') app.act('plan',{config:app.state.config});
        };
    }

    function choose() {
        const picker=app.state.capabilities.pick_weights;
        modal('选择本机模型',html`<form id="ov-path">
            <p>单文件选择 GGUF，分片模型选择包含全部分片的目录。权重保留在原位置。</p>
            ${picker ? html`<div class="ov-pickers">
                <button type="button" data-pick="file">${icon('file')} 选择文件</button>
                <button type="button" data-pick="directory">${icon('folder')} 选择目录</button>
            </div>` : ''}
            <label>本机完整路径<input name="path" required spellcheck="false" placeholder="粘贴文件或目录路径"></label>
            <div class="actions"><button class="primary" type="submit">配置部署 ${icon('arrow')}</button></div>
        </form>`);
        const form = el('ov-path');
        function use(path) {
            if(!path) return;
            deploy.render(app.state);
            deploy.picked(path);
            location.hash='deploy';
        }
        form.onclick=e=>{
            const pick=e.target.closest('[data-pick]');
            if (!pick) return;
            el('modal').close();
            app.act('pick_weights',{kind:pick.dataset.pick},task=>{
                if (task.result?.weights) use(task.result.weights);
                else if (task.status==='error') notice(task.message);
            });
        };
        form.onsubmit=e=>{
            e.preventDefault();
            const path=form.elements.path.value.trim().replace(/^"(.+)"$/,'$1').trim();
            if (!path || app.busy()) return;
            el('modal').close();
            use(path);
        };
    }
    function inspect(id) {
        const state=app.state, d=state.devices.find(v=>v.gpu===id);
        if (!d) return;
        const {config,plan}=source(state);
        const grant=config.gpus.find(v=>v.gpu===id);
        const stages=plan?hardware.stages(plan).filter(s=>s.gpu===id):[];
        modal(gpuName(d),html`<div class="ov-solo">${hardware.device(d)}<dl class="facts">
            <dt>设备编号</dt><dd>GPU ${d.gpu}</dd>
            <dt>总线</dt><dd>${d.pci}</dd>
            <dt>计算能力</dt><dd>SM ${d.sm}</dd>
            <dt>空闲 / 容量快照</dt><dd>${usedOf(d.free_bytes,d.vram_bytes)}</dd>
            <dt>显存上限</dt><dd>${grant?memory(grant.vram_mib*m):'未分配'}</dd>
            ${stages.map(s=>html`<dt>层分配</dt><dd>${layerRange(s.begin,s.end)} · ${memory(s.bytes)}</dd>`)}
            </dl></div>`);
    }
    function source(state) {
        const live=state.service;
        if(live.config && live.status!=='stopped') return {config:live.config,plan:live.plan,live:true};
        return {config:state.config,plan:deploy.matches(state) ? state.plan : null,live:false};
    }
    function readout(state,slot) {
        if (!state) return;
        const {plan,config}=source(state);
        const one=state.devices.find(d=>String(d.gpu)===slot);
        const grants=one ? config.gpus.filter(g=>g.gpu===one.gpu) : config.gpus;
        const limit=sum(grants,'vram_mib')*m;
        const capacity=sum(state.devices.filter(d=>grants.some(g=>g.gpu===d.gpu)),'vram_bytes');
        const fitted=one ? plan && hardware.stages(plan).find(s=>s.gpu===one.gpu)?.bytes : plan?.vram_bytes;
        const free=one && (!limit || !config.weights);
        const capacityOnly=free && !hasNumber(one.free_bytes);
        const idle=!one && !config.weights;
        const bytes=idle ? sum(state.devices,'vram_bytes') : free ? one.free_bytes??one.vram_bytes : fitted??limit;
        const label=idle?'总容量':capacityOnly?'容量':free?'空闲':hasNumber(fitted)?'计划':'限额';
        const share=pct(bytes,free ? one.vram_bytes : hasNumber(fitted) ? limit : capacity);

        const core=el('ov-core');
        const streaming=state.service.status==='ok' || state.service.status==='draining';
        const last=telemetry.history.at(-1);
        const showRate=!one && streaming && !!last && (state.requests.length || last.delta);
        const pick=streaming && !one && trace[sweep];
        const beam=el('ov-beam');
        beam.setAttribute('visibility',pick?'visible':'hidden');
        if(pick) beam.setAttribute('transform',`rotate(${-3*sweep-1.5})`);
        core.toggleAttribute('data-slot',!!one);
        write('ov-core',pick ? html`<span>−${decimal((last.at-pick.at)/1000,1)} s · ${pick.delta?'生成':pick.reading?'预填':pick.waiting?'排队':'空闲'}</span>
            <strong>${decimal(pick.value,1)}</strong><span>tok/s</span>` : showRate ? html`<span>${last.reading&&!last.delta?'预填中':'本账号吞吐'}</span>
            <strong>${decimal(last.value,1)}</strong><span>tok/s</span>` :
            html`<span>${one?'GPU '+tag(one.gpu)+' · ':'显存'}${label}</span>
            <strong>${hasNumber(bytes)&&(one||limit||idle)?gib(bytes):'—'}</strong><span>GiB</span>`);
        el('ov-arc').setAttribute('stroke-dasharray', `${idle||capacityOnly?0:share} 100`);
    }
    function card(d,grant,stage) {
        const title=gpuName(d);
        const layers=stage && hasNumber(stage.begin) && hasNumber(stage.end);
        const free=hasNumber(d.free_bytes);
        return html`<button class="ov-device" id="ov-slot-${d.gpu}" data-card="${d.gpu}"
            aria-haspopup="dialog" aria-label="${title} 设备信息">
            <span class="ov-loc">GPU ${tag(d.gpu)}<em>${layers ? layerRange(stage.begin,stage.end) : grant?'已选':'可选'}</em></span>
            <strong>${title}</strong>
            ${hardware.device(d)}
            <span class="ov-size">${free?'可用 ':'容量 '}${free?usedOf(d.free_bytes,d.vram_bytes):memory(d.vram_bytes)}</span>
            ${free ? fill(d.free_bytes,d.vram_bytes) : ''}
        </button>`;
    }
    function render(state){
        if(!el('ov-field')) init();
        const {config:c,plan,live}=source(state);
        const {presets,devices,service:s,host}=state;
        const edited=!live && !deploy.matches(state);
        const p=edited ? null : plan;
        const streaming=live && ['ok','draining'].includes(s.status);
        const ready=!!p && !live;
        const error=state.diagnostics.find(d=>d.level==='error' && ['engine_missing','server_missing'].includes(d.code));
        const empty=!live && !c.weights && !edited;
        const phase=live ? serviceNames[s.status] : edited?'有未预览的修改':ready?'预算已确认':c.weights?'等待预览':'服务未启动';
        const active=state.requests.length;
        if(!streaming) { trace=[]; sweep=null; }
        el('ov-lens').hidden=!streaming;
        write('ov-wave',streaming ? signal() : '');
        el('ov-library').disabled=app.busy();
        const label=edited ? '继续配置模型' : empty ? 'Qwen4 35B A3B' : stackPortrait.identity(c,p?.model_id);
        const desc=error?.message || (edited ? '部署页已保留你的修改。确认设备和预算后，再启动服务。' :
            empty ? 'UD-Q6_K_XL · 两片共 48.63 GiB。已有权重可直接选择本机目录。' :
            live && s.port ? 'http://127.0.0.1:'+s.port+'/v1' : basename(c.weights));
        const action=empty && !error ? html`<button data-qwen class="primary">${qwenDownload.label(state.download)}</button>
                <button id="ov-choose" ${disabled(app.busy())}>${icon('folder')} 本机权重</button>` :
            html`<a href="${live?'#runtime':'#deploy'}" class="button primary">${live?(s.status==='ok'?'发送请求':'管理服务'):ready?'确认并启动':'继续部署'} ${icon('arrow')}</a>`;
        const aux=error ? html`<button data-diag>查看诊断</button>` :
            empty ? html`<button class="link" data-capacity>模型与实验性功能</button>` :
            live ? html`<a class="button" href="#deploy">部署设置</a>` :
            !edited && !ready ? html`<button id="ov-plan" ${disabled(app.busy())}>预览预算</button>` : '';
        write('ov-lead',html`<div class="ov-cap" data-live="${streaming}"><i></i>${phase}</div>
            <h2 class="${label.length>14?'compact':''}">${label}</h2>
            <p class="${live?'mono':''}" title="${desc}">${desc}</p>
            <div class="ov-actions">${action}${aux}</div>`);
        const stat=(title,value)=>html`<div><span>${title}</span><strong>${value}</strong></div>`;
        const recent=state.recent[0];

        write('ov-stats',empty || edited ? html`
            ${stat('可见显卡',devices.length+' 张')}${stat('系统内存',memory(host.ram_bytes))}
            ${stat('CPU 物理核',number(host.physical_cores))}${stat('可用内存',memory(host.available_bytes))}` :
            html`${stat('单路上下文',compactTokens(p?.context_per_lane??c.context))}
            ${stat(streaming?'运行中 / 并发':'并发上限',streaming?active+' / '+(p?.parallel??c.parallel):c.parallel+' 路')}
            ${stat('计算档',inference.mixed(c)?'Boost':'Strict')}
            ${stat(streaming && hasNumber(recent?.decode_tps)?'最近解码':'优化目标',streaming && hasNumber(recent?.decode_tps)?decimal(recent.decode_tps,1)+' tok/s':goals[c.goal] || c.goal)}`);
        el('ov-presets').hidden=live || !presets.length;
        if (!live && presets.length) write('ov-presets',html`<h2>已存配置</h2><div class="ov-saved">
            ${presets.slice(0,3).map(r=>html`<button data-preset-name="${r.name}" title="加载 ${r.name}，保留当前服务" ${disabled(app.busy())}>
                ${icon('deploy')}<span><strong>${r.name}</strong><small>${models.name(r.model_id)} · ${compactTokens(r.context)} · ${r.portable.parallel} 路</small></span>${icon('arrow')}
            </button>`)}</div>`);
        el('ov-scan').disabled=app.busy()||live;
        const stages=p?hardware.stages(p):[];
        write('ov-boards',devices.length?devices.map(d=>card(d,edited?null:c.gpus.find(g=>g.gpu===d.gpu),stages.find(v=>v.gpu===d.gpu))):
            html`<p class="empty">未探测到可用设备。<button class="link" data-diag>本机诊断</button></p>`);
        const focus=root.querySelector('[data-card]:is(:hover,:focus-visible)');
        readout(state,focus?.dataset.card);
    }
    return {render};
})();
