'use strict';

// Match the session chart's wall clock. A turn takes the same angle in
// each ring, but the strip below uses real durations on one time axis.
function chronograph(title, runs, inspect) {
    const d=document.createElement('dialog');
    d.id='chronograph';
    d.setAttribute('aria-labelledby','ch-title');
    const colors=['#78e5f5','#e5ff27','#ffa163'];
    const maximum=Math.max(...runs.map(r=>r.total));
    const count=runs[0].turns.length;
    const sector=278/count;
    const angle=u=>-139+sector*u;
    const pos=(r,a)=>[r*Math.sin(a*Math.PI/180),-r*Math.cos(a*Math.PI/180)];
    const arc=(r,a,b)=>`M${pos(r,a)}A${r},${r},0,${Number(b-a>180)},1,${pos(r,b)}`;
    const pctTime=t=>100*t/maximum+'%';
    const ms=x=>x<1000 ? number(x)+' ms' : seconds(x)+' s';
    const tag=n=>String(n).padStart(2,'0');
    const cuts=[0];
    const lanes=runs.map((run,i)=>{
        let at=run.startup;
        if(at) cuts.push(at);
        const turns=run.turns.map(t=>{
            const from=at, first=t.first_ms==null ? null : from+t.first_ms;
            at+=t.total_ms;
            if(first!==null)cuts.push(first);
            cuts.push(at);
            return {...t,from,first,until:at};
        });
        return {...run,turns,color:colors[i%3],radius:248-41*i};
    });
    cuts.push(maximum);
    const marks=[...new Set(cuts.map(x=>Math.min(maximum,x)))].sort((a,b)=>a-b);
    const scale=Array.from({length:141},(_,j)=>{
        const a=-139+278*j/140;
        return html`<line x1="0" y1="-274" x2="0" y2="${j%10 ? -278:-287}" transform="rotate(${a})"/>`;
    });
    function ring({color,radius:r,turns},i) {
        return html`<g style="--channel:${color}" stroke="${color}" fill="none">
            ${turns.map((t,j)=>{
                const a=angle(j)+.7,b=angle(j+1)-.7;
                const first=t.first_ms==null || !t.total_ms ? 0 : t.first_ms/t.total_ms;
                const tick=a+(b-a)*first;
                return html`<path d="${arc(r,a,b)}" stroke-width="27" opacity=".10"/>
                    <path d="${arc(r,a,b)}" stroke-width="27" opacity=".24" stroke-dasharray="1 3"/>
                    <path class="ch-run" d="${arc(r,a,b)}" stroke-width="26" pathLength="1" stroke-dasharray="1" stroke-dashoffset="1"/>
                    ${first>0 ? html`<path d="${arc(r-9,a,tick)}" stroke="#071210" stroke-width="7" opacity=".7"/>
                      <path d="M${pos(r-14,tick)}L${pos(r+14,tick)}" stroke="#e7f9ed" stroke-width="1.5"/>` : ''}
                    <path d="${arc(r,a,b)}" class="ch-hit" data-i="${i}" data-j="${j}" stroke-width="36" stroke="transparent"><title>${t.name} · ${ms(t.total_ms)}</title></path>`;
            })}
            <g class="ch-probe"><circle cy="${-r}" r="10" fill="#081114" stroke-width="3"/><circle cy="${-r}" r="4" fill="${color}" stroke="none"/></g>
        </g>`;
    }
    function card(row,i) {
        return html`<button class="ch-lane" type="button" style="--channel:${row.color}" data-i="${i}">
            <span class="ch-name"><i>${tag(i+1)}</i><b>${row.title}</b><span>${seconds(row.total)} s</span></span>
            <span class="ch-status"><span class="ch-phase"></span><span class="ch-left"></span></span>
            <span class="ch-note">${row.note||title}</span>
            <span class="ch-parts">${row.turns.map(t=>html`<i data-failed="${!t.ok}"></i>`)}</span>
        </button>`;
    }
    document.body.append(d);
    write(d.id,html`<article>
      <header><div class="ch-emblem">AE</div><h2 id="ch-title">同步回放 <small>CHRONOGRAPH</small></h2>
      <span>${title}</span><button id="ch-out" aria-label="关闭同步回放" autofocus>${icon('close')}</button></header>
      <div class="ch-face">
         <svg viewBox="-332 -320 664 592" aria-hidden="true">
            <g stroke="#8daba4">${scale}</g>
            <path d="${arc(264,-139,139)}" stroke="#709993" fill="none"/>
            ${Array.from({length:count},(_,j)=>{
                const [x,y]=pos(302,angle(j+.5));
                return html`<text fill="#abc4bd" x="${x}" y="${y}" text-anchor="middle" dominant-baseline="central">${tag(j+1)}</text>`;
            })}
            ${lanes.map(ring)}
            <path d="M-94 163h188M-81 169h162" stroke="#526b65"/>
            <text text-anchor="middle" y="-58" font-size="13" fill="#9bbdb5" letter-spacing="3">T + ELAPSED</text>
            <text text-anchor="middle" y="15" font-size="63" font-weight="bold" letter-spacing="-4" fill="#f2f7e9" id="ch-time"></text>
            <text text-anchor="middle" y="54" font-size="14" fill="#e5ff27">秒　/　${seconds(maximum)} s</text>
            <text text-anchor="middle" y="98" font-size="15" fill="#c2d1cc">白线标记首响应</text>
            <text text-anchor="middle" y="203" font-size="15" fill="#afc4bd">${runs.some(r=>r.startup)?'包含装载':'从请求提交起算'}</text>
         </svg>
      </div>
      <section class="ch-readings">
         <div class="ch-title">请求进度 <small>外圈 → 内圈　/　点按检查</small></div>
         ${lanes.map(card)}
         <p>每格一笔请求，按实测时长走时。点圆环跳到该笔首响应，点右侧进度查看剖面。底部按秒对齐，斜线是首响应前的等待。</p>
      </section>
      <section class="ch-transport">
        <div class="ch-track">
          ${lanes.map(r=>html`<div class="ch-strip" style="--channel:${r.color}">
            ${r.startup ? html`<i class="ch-boot" style="width:${pctTime(r.startup)}"></i>` : ''}
            ${r.turns.map(t=>html`<i style="left:${pctTime(t.from)};width:${pctTime(t.total_ms)}">
                <b style="width:${100*(t.first_ms??0)/(t.total_ms||1)}%"></b></i>`)}
          </div>`)}
          <span id="ch-line"></span>
          <input type="range" aria-label="同步经过时间" id="ch-seek" min="0" max="${maximum}" step="any">
        </div>
        <div class="ch-actions">
          <button id="ch-play"></button><button id="ch-prev">‹ 上一事件</button><button id="ch-next">下一事件 ›</button>
          <span>0　—　${seconds(maximum)} s</span><label>回放速度<select id="ch-rate">${[.5,1,2,4].map(v=>html`<option value="${v}" ${selected(v===1)}>${v}×</option>`)}</select></label>
        </div>
      </section>
    </article>`);
    const seek=el('ch-seek'),time=el('ch-time'),button=el('ch-play'),line=el('ch-line');
    const arcs=d.querySelectorAll('.ch-run'),markers=d.querySelectorAll('.ch-probe');
    const cards=[...d.querySelectorAll('.ch-lane')].map(button=>({
        button, phase:button.querySelector('.ch-phase'), left:button.querySelector('.ch-left'),
        parts:button.querySelectorAll('.ch-parts i')
    }));
    let at=0, running=false, previous=0, frame=0;
    function paint(t) {
        at=Math.max(0,Math.min(t,maximum));
        seek.value=at;
        time.textContent=seconds(at);
        line.style.left=pctTime(at);
        lanes.forEach(({turns,startup,total},i)=>{
            const card=cards[i];
            let index=turns.findIndex(r=>r.until>at);
            const done=index<0;
            if(done)index=count-1;
            const r=turns[index];
            const fraction=done ? 1 : Math.max(0,(at-r.from)/(r.total_ms||1));
            markers[i].setAttribute('transform',`rotate(${angle(index+fraction)})`);
            const phase=at<startup ? '装载中' : done ? at>=total ? '完成' : '收尾中' :
                r.first===null ? '处理中' : at<r.first ? '等首响应' : '已响应';
            const desc=phase+' · '+(at<startup ? ms(startup) : done ? count+' 笔请求' : tag(index+1)+' '+r.name);
            if (card.phase.textContent!==desc) card.phase.textContent=desc;
            card.left.textContent=at<total ? '还需 '+seconds(total-at)+' s' : '已交付';
            card.button.dataset.j=index;
            turns.forEach((_,j)=>{
                const progress=j<index?1:j===index?fraction:0;
                arcs[i*count+j].style.strokeDashoffset=1-progress;
                card.parts[j].style.setProperty('--done',100*progress+'%');
            });
        });
    }
    function tick(now) {
        if(!running)return;
        if(now-previous>=32) {
            paint(at+(now-previous)*Number(el('ch-rate').value));
            previous=now;
        }
        if(at>=maximum)play(false);
        else frame=requestAnimationFrame(tick);
    }
    function play(on) {
        running=on;
        cancelAnimationFrame(frame);
        if(on) {
            if(at>=maximum)paint(0);
            previous=performance.now();
            frame=requestAnimationFrame(tick);
        }
        button.textContent=on?'Ⅱ　暂停':at>=maximum?'↺　重播':'▶　播放';
    }
    function jump(t) {paint(t);play(false)}
    function move(sign) {
        jump(sign>0 ? marks.find(t=>t>at+.001)??maximum : marks.findLast(t=>t<at-.001)??0);
    }
    button.onclick=()=>play(!running);
    el('ch-next').onclick=()=>move(1);
    el('ch-prev').onclick=()=>move(-1);
    el('ch-out').onclick=()=>d.close();
    seek.oninput=()=>jump(+seek.value);
    d.onclick=e=>{
        const target=e.target.closest('[data-i]');
        if(!target)return;
        const i=Number(target.dataset.i),j=Number(target.dataset.j);
        if(target.matches('.ch-hit')) {
            const turn=lanes[i].turns[j];
            jump(turn.first??turn.from);
        } else {
            d.close();
            inspect(i,j);
        }
    };
    d.onkeydown=e=>{
        if(e.target.matches('select,input'))return;
        if(e.key==='ArrowLeft'||e.key==='ArrowRight') {e.preventDefault();move(e.key==='ArrowLeft'?-1:1)}
    };
    const hide=()=>{if(document.hidden)play(false)};
    document.addEventListener('visibilitychange',hide);
    d.onclose=()=>{
        cancelAnimationFrame(frame);
        document.removeEventListener('visibilitychange',hide);
        d.remove();
    };
    d.showModal();
    jump(Math.min(...runs.map(r=>r.total)));
}
