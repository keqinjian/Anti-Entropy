'use strict';

// Both the rehearsal and the live walkthrough use the existing deployment controls.
function nxLesson(practice, move) {
    const layer = document.createElement('div');
    layer.id = 'nx-lesson';
    layer.hidden = true;
    layer.innerHTML = '<div class="nl-mask"></div><div class="nl-frame"></div>' +
        '<aside aria-labelledby="nl-title" aria-live="polite" tabindex="-1"></aside>';
    document.body.append(layer);
    const card = layer.querySelector('aside');
    let active = practice, page = 0, phase = 0, target, last = '', raf, snapshot, seenAnswer;

    function step(c, row) {
        const next = (selector,title,body,action) => ({selector,title,body,action});
        if (page === 1) {
            if (!c.weights || !phase && !practice)
                return practice ? next('[data-pick="file"]','选一份模型权重',
                    '点击「选择文件」。这次会填入示例 GGUF 路径，不会打开磁盘、下载文件或使用显卡。') :
                    next('#dp-model','找到你的 GGUF 文件',
                        '选单个文件或包含全部分片的目录，也可以粘贴路径。还没准备好权重？点下方「免下载演练」。', c.weights ? '用这份权重' : '');
            return next('#ng-actions [data-go="check"]','检查权重',
                practice ? '示例路径已经填好。点击亮起的按钮。实际部署时，逆熵会检查文件头和分片是否齐全。' :
                '点击「检查权重并继续」。若检查失败，请核对所有分片是否在同一目录。');
        }
        if (page === 2) {
            if (practice && c.gpus.length && c.gpus[0].vram_mib < 20000)
                return next('#dp-devices .dev .ctl','给示例模型多一点空间',
                    '演练需要约 19.5 GiB。把滑块向右拉到 20 GiB 以上，或在数字框里输入 21504 MiB。');
            if (!c.gpus.length || !phase && !practice)
                return next(practice ? '#dp-devices .dev:first-child' : '#dp-devices','选一张主卡',
                    practice ? '勾选 RTX 4090 左侧的方框。第一张选中的卡是主卡，这次用一张卡就够了。' :
                    '勾选要参与推理的显卡。优先选空闲显存较多的一张，排在首位的就是主卡。', c.gpus.length ? '看显存上限' : '');
            if (phase < (practice ? 1 : 2)) return next('#dp-devices .dev .ctl','给显卡留一点余量',
                '拖动滑块可以限制占用。红线是扣除预留后的可用显存。第一次可以沿用当前值。','记住了');
            return next('#ng-actions [data-go="budget"]','显卡已就位',
                '点击「配置预算」，接下来设置模型每次能读多长的内容。');
        }
        if (page === 3) {
            if (!phase) return next(practice ? '#dp-presets [data-preset="0"]' : '#dp-presets','先试一次短对话',
                '点击「日常 8K」。它为一路对话分配 8192 个 token，输入、思考和回答共用这份额度。',practice ? '' : '沿用当前设置');
            return next('#ng-actions [data-go="preview"]','先算一遍能不能放下',
                '当前每路 ' + fmt.num(c.context) + ' token，输出上限 ' + fmt.num(c.max_tokens) +
                '。点击「预览预算」核算资源，确认启动后才装载模型。');
        }
        if (page === 4) {
            if (!phase) return next('#dp-vram-summary','读懂这两个数字',
                '大字是计划使用的显存，右侧是你允许使用的总量。核对预算后再启动。','去看启动按钮');
            return next('#ng-actions [data-go="start"]',practice ? '模拟启动服务' : '启动本机服务',
                practice ? '点击亮起的启动按钮。几秒后会自动进入对话页，过程中不占用真实显存。' :
                '点击后将实际装载权重并占用所选显卡。就绪后会自动打开对话页。');
        }
        if (row && practice && seenAnswer !== row.id)
            return next('#rt-thread .turn:last-child .bot .body','收到第一条回复',
                '开启「沿用上文」可以接着追问。选择「新话题」，下一条消息就不再带上这段对话。','看看生成速度');
        if (row) return next('#nx-guide .ng-spec',practice ? '演练完成' : '第一条对话已完成',
            practice ? '以上是模拟数据。返回本机后将重新读取真实显卡，选择自己的权重即可部署。' :
            '首字时间反映等多久才看到回答，生成速度反映后续输出快慢。你也可以从这里接入 DSH。', '完成');
        if (!phase && !$('rt-prompt')?.value) return next('#nx-guide [data-go="sample0"]','填入第一条消息',
            '点击「打个招呼」，示例会填到消息框里，发送前还可以修改。', '自己写');
        if (phase < 2) return next('#rt-prompt','确认消息内容',
            practice ? '试着改几个字。这里用固定的模拟答复演示流程。' : '编辑你的问题，或保留示例。实际发送前还可以调整思考强度。',
            $('rt-prompt')?.value.trim() ? '继续' : '');
        if (phase === 2 && $('rt-effort-wrap')?.getClientRects().length)
            return next('#rt-effort-wrap','决定要不要思考','简单问题可以关闭思考。复杂任务可选高档，通常会多花一些时间和输出额度。','去发送');
        return next('#rt-send','发送第一条消息','点击「发送」。平时也可以在消息框里按 Ctrl + Enter。');
    }

    function stop() {
        active = false;
        observer.disconnect();
        layer.hidden = true;
        cancelAnimationFrame(raf);
        if (card.contains(document.activeElement)) $('nx-help').focus({preventScroll:true});
        target = null;
        last = '';
    }
    function sync(n, config, row) {
        if (!active) return;
        if (!n) return stop();
        if (page !== n) { page = n; phase = 0; }
        snapshot = [config,row];
        if (nx.busy() || nxLaunch.status.busy || (page === 5 && nx.state.service.status !== 'ok')) {
            layer.hidden = true;
            return;
        }
        if (layer.hidden && nx.state.task?.status === 'error' && last) return stop();
        const item = step(config,row);
        const el = document.querySelector(item.selector);
        if (!el || el.disabled || !el.getClientRects().length) return stop();
        const changed = item.selector !== last || layer.hidden;
        last = item.selector;
        if (el !== target) {
            observer.disconnect();
            target = el;
            observer.observe(el);
            observer.observe(card);
        }
        layer.hidden = false;
        layer.dataset.stage = page;
        write(card,html`<div class="nl-head"><b>${practice ? '模拟演练' : '本机操作'}</b>
            <span>0${page} / 05</span><button type="button" data-lesson="exit" aria-label="${practice ? '退出演练并返回本机' : '退出逐步提示'}" title="${practice ? '返回本机' : '退出提示'} · Esc">${ic('close')}</button></div>
            <div class="nl-track">${[1,2,3,4,5].map(n => html`<i class="${n <= page ? 'lit' : ''}"></i>`)}</div>
            <h2 id="nl-title">${item.title}</h2><p>${item.body}</p>
            <div class="nl-foot">
            ${page < 5 && (phase || page > 1) ? html`<button data-lesson="back">上一步</button>` : ''}
            ${page === 1 && !practice ? html`<a href="?demo&amp;lesson#deploy" target="_blank" rel="noopener">免下载演练 ↗</a>` : ''}
            ${row && practice && seenAnswer === row.id ? html`<button data-lesson="repeat">再练一次</button>` : ''}
            ${item.action ? html`<button class="b pri sm" data-lesson="next">${row && practice && seenAnswer === row.id ? '返回 Studio' : item.action}${ic('arrow')}</button>` :
                html`<span><i></i>${el.matches('textarea') ? '输入一条消息' : '操作高亮区域'}</span>`}
            </div>`);
        if (changed) {
            requestAnimationFrame(() => {
                if (el === target && !layer.hidden) el.scrollIntoView({block:'center',behavior:'instant'});
            });
            card.focus({preventScroll:true});
        }
        schedule();
    }

    function position() {
        if (layer.hidden || !target?.isConnected) return;
        const r = target.getBoundingClientRect(), gap = 21, margin = 12;
        const w = layer.clientWidth, h = layer.clientHeight;
        const left = Math.max(4,r.left-7), right = Math.min(w-4,r.right+7);
        const top = Math.max(4,r.top-7), bottom = Math.min(h-4,r.bottom+7);
        if (bottom < top || right < left) {
            target.scrollIntoView({block:'center',behavior:'instant'});
            return;
        }
        const cw = card.offsetWidth, ch = card.offsetHeight;
        const clamp = (v,max) => Math.max(margin,Math.min(v,max-margin));
        let x = clamp((left+right-cw)/2,w-cw), y = clamp((top+bottom-ch)/2,h-ch), edge;
        if (left >= cw+gap+margin) { x = left-cw-gap; edge = 'right'; }
        else if (w-right >= cw+gap+margin) { x = right+gap; edge = 'left'; }
        else if (h-bottom >= ch+gap+margin || h-bottom >= top) { y = bottom+gap; edge = 'top'; }
        else { y = top-ch-gap; edge = 'bottom'; }
        if (y < margin || y+ch > h-margin) {
            const dy = y < margin ? y-margin : y+ch-h+margin;
            const before = scrollY;
            window.scrollBy({top:dy,behavior:'instant'});
            if (before !== scrollY) return schedule();
            y = clamp(y,h-ch);
        }
        const px = n => Math.round(n)+'px';
        for (const [key,value] of Object.entries({left,right,top,bottom}))
            layer.style.setProperty('--'+key,px(value));
        card.style.left = px(x);
        card.style.top = px(y);
        card.dataset.edge = edge;
        card.style.setProperty('--tip-x',px(Math.max(22,Math.min(cw-22,(left+right)/2-x))));
        card.style.setProperty('--tip-y',px(Math.max(22,Math.min(ch-22,(top+bottom)/2-y))));
    }
    function schedule() {
        cancelAnimationFrame(raf);
        if (!layer.hidden) raf = requestAnimationFrame(position);
    }
    const observer = new ResizeObserver(schedule);
    window.addEventListener('resize',schedule);
    window.addEventListener('scroll',schedule,true);
    function refresh() { sync(page,...snapshot); }
    layer.onclick = event => {
        const action = event.target.closest('button')?.dataset.lesson;
        if (!action) return;
        if (action === 'exit') return practice ? nxDemo.leave() : stop();
        if (action === 'repeat') {
            history.replaceState(null,'','#deploy');
            return location.reload();
        }
        if (action === 'back') {
            if (!phase) return move(page-1);
            phase--;
        } else if (snapshot[1] && practice && seenAnswer !== snapshot[1].id) {
            seenAnswer = snapshot[1].id;
        } else if (snapshot[1]) {
            stop();
            $('ng-skip').click();
            return;
        } else if (page === 5 && last === '#nx-guide [data-go="sample0"]') {
            phase = 1;
            refresh();
            return $('rt-prompt').focus({preventScroll:true});
        } else if (page === 5 && last === '#rt-prompt') phase = 2;
        else phase++;
        refresh();
    };
    document.addEventListener('click', event => {
        if (layer.hidden || !event.target.closest('[data-preset]') || page !== 3) return;
        phase = 1;
        refresh();
    });
    document.addEventListener('input',event => {
        if (!layer.hidden && event.target.id === 'rt-prompt') {
            phase = 1;
            refresh();
        }
    });
    document.addEventListener('keydown',event => {
        if (layer.hidden || event.isComposing || document.querySelector('dialog[open]')) return;
        if (event.key === 'Escape') { event.preventDefault(); return practice ? nxDemo.leave() : stop(); }
        if (event.key !== 'Tab') return;
        const controls = 'button:enabled,a[href],input:enabled,textarea:enabled,select:enabled';
        const focus = [target,...target.querySelectorAll(controls),...card.querySelectorAll(controls)]
            .filter(el => el.matches(controls) && el.getClientRects().length);
        const i = focus.indexOf(document.activeElement);
        event.preventDefault();
        const index = event.shiftKey ? (i < 0 ? -1 : i-1) : i+1;
        focus[(index + focus.length) % focus.length].focus({preventScroll:true});
    },true);
    return {sync, stop, start() { active = true; phase = 0; last = ''; }};
}
