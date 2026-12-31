'use strict';

// A stack of trailing means over the same committed-token counter. Between
// clock readings use constant rate; never extrapolate across missing history.
const flowMonitor = (() => {
    const dialog = document.createElement('dialog');
    dialog.id = 'observation';
    dialog.setAttribute('aria-label','吞吐观测台');
    document.body.append(dialog);
    const lime = '#e0ff29', ice = '#68e8fc', pearl = '#eff2ed';
    let span = 15, frame, frozen, cursor, drawId, timer;
    const clamp = v => Math.min(1,Math.max(0,v));
    const speed = v => decimal(v,1);
    const narrow = (r) => '#' + r.id.split('_').pop().slice(-6);
    function clock(values) {
        const first = values[0].start, time = values.at(-1).at;
        const grid = [first], tokens = [0];
        for (const v of values) {
            grid.push(v.at);
            tokens.push(tokens.at(-1)+v.delta);
        }
        // Clock intervals are irregular (in particular across tab switches).
        function total(at) {
            let lo=0, hi=values.length;
            while (lo+1<hi) {
                const i=(lo+hi)>>1;
                if (grid[i]<=at) lo=i;
                else hi=i;
            }
            return tokens[lo]+values[lo].value*(at-grid[lo])/1000;
        }
        function rate(i,width) {
            if (!width) return values[i].value;
            const v=values[i], start=v.at-width;
            return start<first ? null : (tokens[i+1]-total(start))*1000/width;
        }
        const start = Math.max(time-span*1000,first);
        const from = values.findIndex(v=>v.at>start);
        return {start,time,from,rate,avg:1000*(tokens.at(-1)-total(start))/(time-start)};
    }
    function plot(rows) {
        const canvas=el('obs-field');
        const width=canvas.clientWidth, height=canvas.clientHeight;
        if (!width || !height) return;
        const ratio=Math.min(2,window.devicePixelRatio);
        canvas.width=width*ratio;
        canvas.height=height*ratio;
        const ctx=canvas.getContext('2d');
        ctx.scale(ratio,ratio);
        const {start,time,from,rate,avg}=clock(rows);
        const sample=rows.slice(from), mx=Math.max(...sample.map(r=>r.value));
        let peak=Math.max(10,mx);
        const unit=10**Math.floor(Math.log10(peak));
        peak=Math.ceil(peak/unit*2)*unit/2;
        const extent=time-start, back=Math.min(8000,(time-rows[0].start)*.68);
        const w=width<600, left=w?34:62, right=w?22:48, skew=(width-left-right)*(w ? .15 : .195);
        const runway=width-left-skew-right, base=height-(w?39:54);
        const drop=(base-25)*.38, rise=base-25-drop;
        const tx=t=>clamp((t-start)/extent);
        const px=(t,z)=>left+skew*z+runway*t;
        const py=(r,z)=>base-drop*z-rise*r/peak;
        const line=(a,b,c,d,ink,weight=1)=>{
            ctx.strokeStyle=ink; ctx.lineWidth=weight; ctx.beginPath();
            ctx.moveTo(a,b); ctx.lineTo(c,d); ctx.stroke();
        };
        function label(text,x,y,align='left',ink='#a5b9b5') {
            ctx.fillStyle=ink;
            ctx.textAlign=align;
            ctx.font=(w?'10':'12')+'px Consolas,monospace';
            ctx.fillText(text,x,y);
        }
        const xTicks=w?4:6;
        ctx.setLineDash([2,5]);
        for(let k=0;k<=4;k++) {
            const y=py(k*peak/4,1);
            line(px(0,1),y,px(1,1),y,'#34504a');
            line(px(0,0),y+drop,px(0,1),y,'#41594d');
            label(number(k*peak/4),left-8,y+drop+4,'right',k===4?lime:undefined);
        }
        for(let k=0;k<=xTicks;k++) {
            const x=k/xTicks;
            line(px(x,1),py(0,1),px(x,1),py(peak,1),'#385052');
            line(px(x,0),base,px(x,1),py(0,1),'#385052');
            const tick=frame.recorded ? speed((start+x*extent)/1000)+'s' :
                k===xTicks?'NOW':'−'+speed((1-x)*extent/1000)+'s';
            label(tick,px(x,0),base+25,'center');
        }
        ctx.setLineDash([]);
        label('tok/s',left,py(peak,0)-15,'center',pearl);
        label('AVG '+speed(back/1000)+' s',px(1,1),py(peak,1)-9,'right',ice);
        const sheets=width>800?33:21;
        let prior;
        for (let layer=sheets-1;layer>=0;layer--) {
            const z=layer/(sheets-1);
            const curve=[];
            for (let i=from;i<rows.length;i++) {
                const r=rate(i,back*z);
                if (r==null) continue;
                const v=rows[i],x0=px(tx(v.start),z),x=px(tx(v.at),z),y=py(r,z);
                if (!curve.length || !layer) curve.push([x0,y]);
                curve.push([x,y]);
            }
            if (!curve.length) continue;
            const ink=`rgb(${224-120*z} ${255-23*z} ${41+211*z})`;
            const path=new Path2D();
            for(const [x,y] of curve) path.lineTo(x,y);
            const area=new Path2D(path);
            area.lineTo(curve.at(-1)[0],py(0,z));
            area.lineTo(curve[0][0],py(0,z));
            area.closePath();
            ctx.fillStyle=layer?'rgba(6,18,19,.42)':'rgba(9,20,17,.68)';
            ctx.fill(area);
            ctx.strokeStyle=ink;
            ctx.lineWidth=layer?1:2;
            ctx.globalAlpha=layer ? .69 : 1;
            ctx.stroke(path);
            ctx.globalAlpha=1;
            if (prior && layer) {
                for (let i=1;i<=prior.length;i++) {
                    const [x,y]=prior.at(-i), [a,b]=curve.at(-i);
                    line(x,y,a,b,'#91eeca33');
                }
            }
            prior=curve;
            if(!layer) {
                const luminous=ctx.createLinearGradient(0,py(peak,0),0,base);
                luminous.addColorStop(0,'#dcff3057');
                luminous.addColorStop(1,'#dfff2704');
                ctx.fillStyle=luminous;
                ctx.fill(area);
                ctx.save();
                ctx.clip(area);
                for(let x=left;x<left+runway;x+=6) line(x,base,x,py(peak,0),'#dcff3736');
                ctx.restore();
            }
        }
        // Align the phase rail with the exact interval, even for long gaps.
        for(const v of sample) {
            const x=px(tx(v.start),0), end=px(tx(v.at),0);
            [v.writing,v.reading,v.waiting].forEach((n,j)=>{
                if(!n) return;
                ctx.fillStyle=[lime,ice,'#ff9054'][j];
                ctx.fillRect(x,base+j*4+1,end-x,3);
            });
        }
        const i=cursor==null ? rows.length-1 : rows.findIndex(v=>v.at>=Math.max(start+0.001,cursor));
        const point=rows[i] || rows.at(-1), x=px(tx(point.at),0), y=py(point.value,0);
        const rear=rate(i,back);
        if (rear!=null) line(x,y,x+skew,py(rear,1),pearl,1);
        line(x,base+10,x,Math.min(y-12,py(peak,0)),pearl);
        ctx.fillStyle=pearl;
        ctx.fillRect(x-4,y-4,8,8);
        const position = frame.recorded ? seconds(point.at)+' s' : time===point.at?'最新':'−'+seconds(time-point.at)+' s';
        const info = position+'　'+speed(point.value)+' tok/s　'+
            number(point.delta)+' tok / '+number(point.at-point.start)+' ms';
        put('obs-point',info);
        if (frame.recorded) readPoint(point,i);
        canvas.setAttribute('aria-valuenow', i);
        canvas.setAttribute('aria-valuemax',rows.length-1);
        canvas.setAttribute('aria-valuemin',from);
        canvas.setAttribute('aria-valuetext',info);
        canvas.onpointermove=e=>{
            if(frame.recorded) pause();
            const t=start+clamp((e.clientX-canvas.getBoundingClientRect().left-left)/runway)*extent;
            seek(t);
        };
        canvas.onkeydown=e=>{
            const target={ArrowLeft:i-1,ArrowRight:i+1,Home:from,End:rows.length-1}[e.key];
            if(target==null) return;
            e.preventDefault();
            if(frame.recorded) pause();
            seek(rows[Math.min(rows.length-1,Math.max(from,target))].at);
        };
        put(frame.recorded?'obs-now':'obs-mean',speed(avg));
        put('obs-peak',speed(mx));
        put('obs-depth',speed(back/1000));
        put('obs-span',seconds(extent));
    }
    function seek(at) {
        cursor=at;
        cancelAnimationFrame(drawId);
        drawId=requestAnimationFrame(()=>{if(dialog.open && frame?.rows.length) plot(frame.rows);});
    }
    function lane(r,ended) {
        const writing=r.output_tokens>0;
        const phase=ended?'完成':r.status==='running'?(writing?'生成':'预填'):r.status==='queued'?'排队':'收尾';
        const rate=writing?r.decode_tps:r.prefill_tps;
        const count=writing?r.output_tokens:r.prefilled_tokens;
        const total=writing?r.max_tokens:r.input_tokens-r.cached_tokens;
        return html`<div class="obs-path" data-state="${phase}">
            <div><b>${narrow(r)}</b>　${phase}<strong>${speed(rate)} <small>tok/s</small></strong></div>
            <i><b style="width:${pct(count,total)}%"></b></i>
            <div>${number(count)} / ${number(total)} tok <span>${seconds(ended?r.total_ms:r.elapsed_ms)} s</span></div>
        </div>`;
    }
    // Irregular polls get their actual share of wall time, including
    // observations with no output while a writer was active.
    function distribution(rows) {
        if (!rows.length) return '';
        const begin=rows.at(-1).at-span*1000;
        const live=rows.filter(r=>r.at>begin && (r.writing || r.delta))
                       .map(r=>[r.value,r.at-Math.max(begin,r.start)]).sort((a,b)=>a[0]-b[0]);
        if (!live.length) return '';
        const total=live.reduce((t,p)=>t+p[1],0);
        const upper=Math.max(50,Math.ceil(live.at(-1)[0]/50)*50);
        const bands=Array(36).fill(0);
        for (const [rate,ms] of live) bands[Math.min(bands.length-1,Math.floor(rate*bands.length/upper))]+=ms;
        const tallest=Math.max(...bands);
        const at=q=>{
            let t=total*q;
            for (const [rate,dt] of live) if ((t-=dt)<=0) return rate;
        };
        return html`<h3>生成速度分布<small>${seconds(total)} s</small></h3>
            <div class="obs-density" title="只统计采到生成或有输出的区间。柱高按持续时间归一，空转也算入生成区间。">
                <div class="obs-spectrum" aria-hidden="true">
                    ${bands.map((ms,i)=>html`<i style="height:${100*ms/tallest}%" title="${decimal(i*upper/bands.length,1)}–${decimal((i+1)*upper/bands.length,1)} tok/s · ${speed(100*ms/total)}%"></i>`)}
                </div>
                <div class="obs-domain"><span>0</span><span>按时长 · tok/s</span><span>${number(upper)}</span></div>
                <div class="obs-points">${[10,50,90].map(q=>html`<div><small>P${q}</small><b>${speed(at(q/100))}</b></div>`)}</div>
            </div>`;
    }
    function layout({service:{plan:p},devices}) {
        if(!p.stages?.length) return '';
        const stages=hardware.stages(p);
        const input=hardware.prefillStages(p);
        return html`<h3>装载分布<small>PLACEMENT</small></h3>${stages.map((part,i)=>{
            const d=devices.find(g=>g.gpu===part.gpu);
            const prefill=input!==p.stages && input[i] ? layerRange(input[i].begin,input[i].end) : null;
            const layers=layerRange(part.begin,part.end);
            const role=i>=p.stages.length ? '预填助手' : p.replicas?.length ? '副本' : prefill ? '生成' : '执行';
            return html`<div class="obs-card">
                ${d ? hardware.device(d) : ''}
                <div><b>${gpuName(d)}</b>
                    <small>GPU ${part.gpu}　${memory(part.bytes)}</small>
                    ${prefill?'预填 '+prefill+' · ':''}${role} ${layers}
                </div></div>`;
        })}`;
    }
    function readPoint(p,i) {
        put('obs-mean',speed(p.value));
        put('obs-output',number(p.total));
        el('obs-progress').style.width=pct(p.at,frame.rows.at(-1).at)+'%';
        put('obs-active',number(p.writing+p.reading));
        put('obs-queued',number(p.waiting));
        put('obs-last',seconds(p.at)+' s');
        const stats=[['采样编号',i+1,''],['区间时长',p.at-p.start,'ms'],['区间输出',p.delta,'tok'],
            ['预填中',p.reading,'路'],['生成中',p.writing,'路']];
        write('obs-latest',stats.map(([label,n,unit])=>html`<div><small>${label}</small><b>${number(n)}</b> ${unit}</div>`));
    }
    function pause() {
        clearTimeout(timer);
        timer=null;
        put('obs-hold','▶ 播放');
    }
    function play() {
        if(timer!=null) return pause();
        const {rows}=frame;
        const {from}=clock(rows);
        const pos=cursor==null ? -1 : rows.findIndex(r=>r.at>=cursor);
        let i=pos<from || pos===rows.length-1 ? from : pos;
        const zero=performance.now()-rows[i].start;
        put('obs-hold','Ⅱ 暂停');
        function step() {
            const t=performance.now()-zero;
            while(i<rows.length-1 && rows[i].at<t) i++;
            seek(rows[i].at);
            if(i===rows.length-1) return pause();
            timer=setTimeout(step,Math.max(1,rows[i].at-t+1));
        }
        step();
    }
    function paint() {
        const {rows,state:{service:s,requests,recent,token_sequence:out}}=frame;
        const {plan:p}=s, r=recent[0];
        put('obs-model',s.model || models.name(p.model_id));
        put('obs-mode',serviceNames[s.status]);
        put('obs-limit',compactTokens(p.context_per_lane)+' × '+p.parallel);
        put('obs-output',number(out));
        el('obs-save').disabled=!rows.length;
        put('obs-now',speed(rows.at(-1)?.value));
        put('obs-held',frozen?'定格中':'实时');
        put('obs-hold',frozen?'恢复实时':'定格画面');
        put('obs-active',number(s.active));
        put('obs-queued',number(s.queued));
        put('obs-roster',requests.length?'在途请求':'最近结束');
        const history=recent.slice(0,4);
        write('obs-bands',distribution(rows));
        write('obs-list',requests.length?requests.map(r=>lane(r,false)):history.length?
            history.map(r=>lane(r,true)):'等待首个请求');
        const facts=[['首段',number(r?.first_visible_ms),'ms'],['预填',speed(r?.prefill_tps),'tok/s'],
            ['生成',speed(r?.decode_tps),'tok/s'],['命中',number(r?.cached_tokens),'tok'],
            ['草稿采纳',r?.proposed?speed(pct(r.accepted,r.proposed)):'—','%']];
        write('obs-latest',facts.map(([name,val,unit])=>html`<div><small>${name}</small><b>${val}</b> ${unit}</div>`));
        put('obs-last',r?narrow(r):'—');
        if(rows.length) seek(cursor);
    }
    function refresh(state) {
        if (!dialog.open || frame.recorded) return;
        const s=state?.service;
        if (!s?.plan || !['ok','draining'].includes(s.status) || s.incarnation!==frame.id) return dialog.close();
        if (!frozen) {
            frame={id:s.incarnation,state,rows:telemetry.history.slice()};
            if (cursor<frame.rows[0]?.start) cursor=null;
            paint();
        }
    }
    function open(at,recording) {
        frame=recording || {id:app.state.service.incarnation};
        frozen=false;
        cursor=at??null;
        if(at!=null || recording) span=60;
        write(dialog.id,html`<article>
          <div class="obs-head"><svg aria-hidden="true" width="40" height="39"><use href="#brand"/></svg>
            <div><b>逆熵 / ${recording?'吞吐实录':'观测台'}</b><small>ANTI–ENTROPY　/　OBSERVATORY</small></div>
            <strong id="obs-model"></strong><span id="obs-limit"></span>
            <span id="obs-mode"></span>
            ${recording?'':html`<button id="obs-save" title="仅导出设备分工与采样计数，不含请求文本">导出曲线</button>`}
            <button id="obs-hold"></button><button class="square" id="obs-close" aria-label="退出观测台">${icon('close')}</button>
          </div>
          <div class="obs-map">
            <div class="obs-banner"><div>
              <small>${recording?'窗口均值':'本账号吞吐'}　/　OUTPUT RATE</small>
              <strong id="obs-now"></strong> tok/s
            </div><div><small>${recording?'所选采样':'均值'}</small><b id="obs-mean">—</b></div><div><small>峰值</small><b id="obs-peak">—</b></div>
            <div class="obs-toggle">${[15,60].map(n=>html`<button data-span="${n}" aria-pressed="${n===span}">${n} s</button>`)}</div></div>
            <canvas id="obs-field" role="slider" aria-label="查看吞吐采样，左右键移动" tabindex="0"></canvas>
            <div class="obs-key"><strong id="obs-point">等待采样</strong><i>生成</i><i>预填</i><i>排队</i></div>
            <div class="obs-axes">${recording?'片段末尾':'沿横轴读取近'} <b id="obs-span">—</b> 秒。前沿为各次实测，向后为不同长度的移动均值，最远 <b id="obs-depth">—</b> 秒。</div>
          </div>
          <aside><div class="obs-tally"><small>${recording?'片段至此':'累计输出'}　/　TOKENS</small><strong id="obs-output"></strong>
            <div>运行 <b id="obs-active"></b>　排队 <b id="obs-queued"></b><span id="obs-held"></span></div></div>
            <h3><span id="obs-roster"></span><small>${recording?'CAPTURE':'REQUESTS'}</small></h3>
            <div id="obs-list"></div>
            <div id="obs-bands"></div>
            <div id="obs-boards"></div>
          </aside>
          <section><div><small>${recording?'片段时间':'最近结束'}</small><b id="obs-last"></b></div><div id="obs-latest"></div></section>
        </article>`);
        el('obs-close').onclick=()=>dialog.close();
        if (recording) {
            const {rows,state:{service:{plan:p}}}=frame;
            put('obs-model',models.name(p.model_id));
            put('obs-limit',compactTokens(p.context_per_lane)+' × '+p.parallel);
            put('obs-held','已录制');
            put('obs-mode','采样回放');
            put('obs-roster','片段汇总');
            write('obs-list',html`<div class="obs-path">
                <div>${rows.length} 次采样<strong>${seconds(rows.at(-1).at)} s</strong></div>
                <i><b id="obs-progress"></b></i>
                <div>累计输出 ${number(rows.at(-1).total)} tok<span>不含会话内容</span></div>
            </div>`);
            write('obs-bands',distribution(rows));
            pause();
            el('obs-hold').onclick=play;
        } else {
            el('obs-field').onpointerleave=()=>seek(null);
            el('obs-hold').onclick=()=>{frozen=!frozen; if(frozen) paint(); else refresh(app.state);};
            el('obs-save').onclick=()=>flowTrace.save(frame);
        }
        const ranges=dialog.querySelectorAll('[data-span]');
        for(const b of ranges) b.onclick=()=>{
            if (recording) pause();
            span=Number(b.dataset.span);
            for(const item of ranges) item.setAttribute('aria-pressed',item===b);
            write('obs-bands',distribution(frame.rows));
            seek(null);
        };
        dialog.showModal();
        write('obs-boards',layout(recording?.state || app.state));
        if (recording) seek(null);
        else refresh(app.state);
        if (at!=null) { frozen=true; paint(); }
        watch.observe(el('obs-field'));
    }
    const watch=new ResizeObserver(()=>seek(cursor));
    const hide=()=>{if(document.hidden && timer!=null) pause()};
    document.addEventListener('visibilitychange',hide);
    dialog.onclose=()=>{
        clearTimeout(timer);
        timer=null;
        watch.disconnect();
        frame=null;
        cancelAnimationFrame(drawId);
    };
    return {open,refresh,review:data=>open(null,flowTrace.read(data))};
})();
