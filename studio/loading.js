'use strict';

// The process owns the trace, so reopening the monitor doesn't restart the clock.
const loading = (() => {
    const panel=el('load-dialog');
    const hues=['#e1ff25','#60e5ff','#ff9561','#cba5ff'];
    const nn=n=>String(n).padStart(2,'0');
    const mark=r=>r.marks.at(-1);
    const seek=el('load-seek');
    const duration=ms=>ms<.1?'< 0.1 ms':ms<100?decimal(ms,1)+' ms':seconds(ms)+' s';
    let shown, automatic=false, frame=0;

    // Shards can submit most weights before completing a single layer.
    // Use the GGUF fraction when available and keep completed layers distinct.
    function filled(r) {
        const bytes=r.byte_marks?.at(-1);
        return bytes ? Math.floor((r.end-r.begin)*bytes[0]/bytes[1]) : mark(r)[0];
    }
    const lastMark=r=>Math.max(mark(r)[1],r.byte_marks?.at(-1)?.[2]??0);
    function rotor(rows) {
        const count=rows.reduce((s,r)=>s+r.end-r.begin,0);
        const plates=[];
        const span=620, gap=Math.min(32,110/Math.max(1,rows.length-1));
        const pitch=(span-(rows.length-1)*gap)/Math.max(1,count-1);
        let dx=0;
        rows.forEach((r,i)=>{
            const n=r.end-r.begin, done=filled(r), color=hues[i%4];
            for(let j=0;j<n;j++) {
                const face=j===0, lit=j<done;
                const x=dx+j*pitch;
                plates.push(html`<g transform="translate(${x.toFixed(2)} 0)" color="${color}">
                    <use href="#ld-part" class="${lit?'ld-lit':'ld-wire'}"/>
                    ${face ? html`<use href="#ld-hub" />` : ''}
                    ${lit && j===done-1 && done<n ? html`<use href="#ld-part" class="ld-edge" />`:''}
                </g>`);
            }
            dx+=pitch*n+gap;
        });
        const label=rows.map((r,i)=>{
            const off=rows.slice(0,i).reduce((s,r)=>s+(r.end-r.begin)*pitch+gap,0);
            return html`<g transform="translate(${off} 0)" color="${hues[i%4]}">
                <path d="M8-83l20-26h30" stroke="currentColor" fill="none"/>
                <text x="32" y="-114" font-size="11" fill="currentColor">GPU ${nn(r.gpu)}</text>
            </g>`;
        });
        return html`<svg class="ld-art" viewBox="0 0 900 342" fill="none" aria-hidden="true">
            <defs>
                <pattern id="ld-dots" width="5" height="5" patternUnits="userSpaceOnUse"><circle r=".7" cx="1" cy="1" fill="#09211e"/></pattern>
                <g id="ld-part">
                    <path d="M-59-68l17-22 69-8 25 17 13 78-10 70-25 25-73 5-20-21-9-80Z" fill="#09110f" stroke="currentColor" stroke-width="2"/>
                    <path d="M-50-60l18-19 55-5 20 15 11 71-9 56-22 22-58 4-16-18-9-66Z" stroke="currentColor" stroke-opacity=".6"/>
                    <path d="M-47-83l18-3M-38 90l20-2M34 82l16-16M-68-13l4 35M-24-92l21-2" stroke-width="5" stroke="currentColor"/>
                </g>
                <g id="ld-hub">
                    <path d="M-51-60l18-18 56-5 20 14 11 71-9 56-22 22-58 4-16-18-9-66Z" fill="#161d1b" stroke="#e4f1ec"/>
                    <g transform="scale(.65 1)">
                        <circle r="65" fill="#050b0a" stroke="#5b6862" stroke-width="7"/>
                        <circle r="65" stroke="#ebf7f0" stroke-width="6" stroke-dasharray="1 6"/>
                        <circle r="55" stroke="currentColor" stroke-width="1.5"/>
                        <circle r="49" fill="currentColor"/><circle r="49" fill="url(#ld-dots)"/>
                        <use href="#brand" x="-33" y="-30" width="66" height="60" color="#0a100d"/>
                        <path d="M-12-74h24m-24 148h24" stroke="currentColor" stroke-width="3"/>
                    </g>
                </g>
            </defs>
            <g stroke="#73948c" stroke-width=".75" opacity=".64">
                <path d="M30 76v200M870 76v200M14 172h870M74 172A135 135 0 0 1 218 37M650 305a135 135 0 0 0 139-125" stroke-dasharray="3 5"/>
                <path d="M12 65h38M31 45v39M854 277h38M872 257v39M20 295H190l15-15h86m584-244H685l-18 18h-81"/>
            </g>
            <g transform="matrix(1 -.115 .34 .89 128 205)">
                <path d="M-90 0H750M-15-64H710M-15 64H710" stroke="#8ba3a1" stroke-dasharray="6 3"/>
                <path d="M-8 117H625m-633-4v8m633-8v8" stroke="#5c746d"/>
                <path d="M-4 117H622" stroke="#b6c0b8" stroke-width="5" stroke-dasharray="1 15"/>
                ${plates.reverse()}
                ${rows.length<=3?label:''}
                <path d="M84-34H702M80-25H739M90 57H759" stroke-width="2" stroke="#dadfd8" stroke-opacity=".6" />
                <path class="ld-flow" d="M84-34H702M80-25H739M90 57H759" stroke="#f6ffcf" stroke-width="3" stroke-dasharray="50 610"/>
            </g>
            <g fill="#a9beb7" font-size="11" letter-spacing="2"><text x="23" y="316">0 / INPUT</text><text x="876" y="26" text-anchor="end">${nn(count)} / STAGES</text></g>
        </svg>`;
    }
    function strip(r,i,devices) {
        const [done]=mark(r), ms=lastMark(r), n=r.end-r.begin, bytes=r.byte_marks?.at(-1);
        const device=devices.find(d=>d.gpu===r.gpu);
        return html`<div class="ld-slice" style="--hue:${hues[i%4]}">
            <div><span>GPU / ${nn(r.gpu)}</span><b>${gpuName(device)}</b></div>
            <div><span>${layerRange(r.begin,r.end)}</span><b>${done} / ${n}</b></div>
            <div><span>段内提交</span><b>${done||bytes?duration(ms-r.marks[0][1]):'—'}</b></div>
            <div class="ld-strip">${Array.from({length:n},(_,j)=>html`<i class="${j<filled(r)?'on':''}"></i>`)}</div>
            ${bytes?html`<div class="ld-bytes">权重清单　${gib(bytes[0])} / ${gib(bytes[1])} GiB <strong>${Math.floor(100*bytes[0]/bytes[1])}%</strong></div>`:''}
        </div>`;
    }
    function draw(state,at=null) {
        const {service:s,devices}=state;
        const p=s.plan||state.plan, cfg=s.config||state.config, trace=s.load_trace;
        const replay=hasNumber(trace.serving_ms) && trace.segments.length>0;
        el('load-rail').hidden=!replay;
        if(replay && at===null) {
            seek.max=trace.serving_ms;
            seek.value=trace.serving_ms;
            el('load-end').value=seconds(trace.serving_ms)+' s';
        }
        const past=replay && at!==null && at<trace.serving_ms;
        const t=past?{elapsed_ms:at,ready_ms:trace.ready_ms<=at?trace.ready_ms:null,
            segments:trace.segments.map(r=>({...r,marks:r.marks.filter(([,ms])=>ms<=at),
                byte_marks:r.byte_marks?.filter(([,,ms])=>ms<=at)})).filter(r=>r.marks.length)}:trace;
        if(replay) seek.setAttribute('aria-valuetext',seconds(t.elapsed_ms)+' 秒');
        const ready=hasNumber(t.ready_ms), open=hasNumber(t.serving_ms);
        const rows=t.segments, total=rows.reduce((v,r)=>v+r.end-r.begin,0);
        const done=rows.reduce((v,r)=>v+mark(r)[0],0);
        const bytes=rows.map(r=>r.byte_marks?.at(-1)).filter(Boolean);
        const all=total>0 && done===total && bytes.every(([sent,size])=>sent===size);
        const bySize=bytes.length && bytes.length===rows.length;
        const percent=bySize && Math.floor(100*bytes.reduce((v,m)=>v+m[0],0)/bytes.reduce((v,m)=>v+m[1],0));
        const phase=open?'装载完成':ready?'连接服务':all?'初始化运行时':total?'提交分层权重':'准备设备与权重';
        const first=total ? Math.min(...rows.map(r=>r.marks[0][1])):null;
        const last=all ? Math.max(...rows.map(lastMark)):null;
        const points=[0,first,last,t.ready_ms,t.serving_ms];
        panel.classList.toggle('ld-busy',!open&&!past);
        write('load-body',html`<div class="ld-tag"><i></i> ANTI-ENTROPY　 /　 MODEL LOADER</div>
            <div class="ld-main">
                <header><div><h2 id="load-title">${stackPortrait.identity(cfg,p?.model_id)}</h2>
                    <p>${phase}　·　${compactTokens(p?.context_per_lane??cfg.context)} × ${p?.parallel??cfg.parallel}</p></div>
                <div class="ld-time">${seconds(t.elapsed_ms)}<span> s</span></div></header>
                <div class="ld-drawing">
                    ${total ? rotor(rows):html`<div class="ld-await"><svg viewBox="0 0 44 40"><use href="#brand"/></svg><span>${phase}</span></div>`}
                    ${total?html`<div class="ld-count">${bySize
                        ? html`<span>权重提交</span><b>${percent}</b> %`
                        : html`<span>已提交层段</span><b>${done}</b> / ${total}`}</div>`:''}
                </div>
                <div class="ld-devices">${rows.map((r,i)=>strip(r,i,devices))}</div>
            </div>
            <div class="ld-stages">${['设备与文件准备','提交层权重','运行时就绪','服务确认'].map((name,i)=>{
                const start=points[i], end=points[i+1], active=!open && hasNumber(start) && !hasNumber(end);
                return html`<div class="${active?'now':hasNumber(end)?'past':''}"><span>0${i+1}</span> ${name}
                   <b>${(hasNumber(start) && (active || hasNumber(end)))?duration(Math.max(0,(end??t.elapsed_ms)-start)):'—'}</b></div>`;
            })}</div>
            <p class="ld-note">${bytes.length?'按权重字节计进度，含文件映射。每层张量全部就位才计一层。':'按设备统计权重提交进度，跨卡镜像分别计数。'}${replay?'拖动时间轴查看该时刻的装载记录。':'各卡可同时工作，服务确认后可发送请求。'}</p>`);
    }
    function activeTask(state) {
        const t=state?.task;
        return t?.status==='running' && (t.action==='start'||t.action==='load');
    }
    function available(state) {
        const trace=state?.service.load_trace;
        return trace && (activeTask(state) || hasNumber(trace.serving_ms));
    }
    function render(state,view) {
        const active=activeTask(state);
        if(!available(state) || (automatic && !active)) {
            if(panel.open) panel.close();
            return;
        }
        const show=active && state.task.id!==shown && ['deploy','runtime'].includes(view);
        if(!panel.open && (!show || document.querySelector('dialog[open]'))) return;
        if(panel.open && !active && hasNumber(state.service.load_trace.serving_ms) && !el('load-rail').hidden) return;
        if(show) shown=state.task.id;
        draw(state);
        if(!panel.open) {
            automatic=true;
            panel.showModal();
        }
    }
    el('load-hide').onclick=()=>panel.close();
    seek.oninput=()=>{
        if(!frame) frame=requestAnimationFrame(()=>{
            frame=0;
            if(panel.open && app.state?.service.load_trace) draw(app.state,seek.valueAsNumber);
        });
    };
    document.addEventListener('click',e=>{
        if(!e.target.closest('#load-details') || !app.state?.service.load_trace) return;
        automatic=false;
        draw(app.state);
        panel.showModal();
    });
    return {render,available};
})();
