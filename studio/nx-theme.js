'use strict';

// Palette workshop: a few guided choices produce a full palette. Bases and accents are
// pre-tuned; readability is corrected automatically. While this page is open the workbench
// previews the draft; leaving without saving restores the saved palette.
nx.register('theme', (() => {
    const BASES = {
        light: {
            neutral:{bg:'#e3e3de', panel:'#f3f3ef', ink:'#121314', rail:'#141516'},
            warm:{bg:'#e8e1d6', panel:'#f7f3ec', ink:'#1d1813', rail:'#1d1813'},
            cool:{bg:'#dfe4ea', panel:'#f4f6f9', ink:'#0f1720', rail:'#0f1720'},
            sage:{bg:'#dfe3dc', panel:'#f2f5f0', ink:'#141a15', rail:'#141a15'},
            stark:{bg:'#ececec', panel:'#ffffff', ink:'#000000', rail:'#000000'},
        },
        dark: {
            neutral:{bg:'#0b0c0d', panel:'#141517', ink:'#ecedee', rail:'#060707'},
            warm:{bg:'#100f0d', panel:'#191714', ink:'#f3ede6', rail:'#0a0908'},
            cool:{bg:'#090b0f', panel:'#11151b', ink:'#e8edf3', rail:'#050709'},
            sage:{bg:'#0a0d0b', panel:'#131814', ink:'#e9efe9', rail:'#050706'},
            stark:{bg:'#000000', panel:'#0a0a0a', ink:'#ffffff', rail:'#000000'},
        },
    };
    const STATUS = {
        light:{ok:'#1d9152', warn:'#c76a00', err:'#d22c46'},
        dark:{ok:'#35d07f', warn:'#ffb02e', err:'#ff5d73'},
    };
    const TONES = [['neutral', '中性'], ['warm', '暖'], ['cool', '冷'], ['sage', '苔绿'], ['stark', '高对比']];
    const TINTS = [['无', 0], ['轻', .04], ['中', .08], ['浓', .13]];
    // Accent and its default partner.
    const ACCENTS = [
        ['#ffe100', '工业黄', '#0a86c4'], ['#f5a524', '琥珀', '#2f54ff'], ['#ff7a1a', '物流橙', '#2ad4ff'],
        ['#ff6b5b', '珊瑚', '#0e8f84'], ['#e23a3f', '信号红', '#d68f00'], ['#d6336c', '玫红', '#0e8f84'],
        ['#ff8fb1', '樱粉', '#3fe0c0'], ['#a98bff', '极光紫', '#3fe0c0'], ['#5b5bd6', '靛蓝', '#f5a524'],
        ['#2f54ff', '钢蓝', '#00968f'], ['#3b9eff', '天蓝', '#ff7a1a'], ['#2ad4ff', '夜航青', '#ffd60a'],
        ['#0e8f84', '沙丘青', '#d2581c'], ['#1d9152', '森绿', '#2f54ff'], ['#e2ff21', '荧光', '#5ef0c8'],
    ];
    const GUIDE = [
        ['先定基调', '浅色清爽，适合白天与明亮的环境；深色沉稳，长时间盯着屏幕也更舒服。'],
        ['再铺底色', '中性最百搭，暖调柔和，冷调利落，苔绿安静；高对比让每一行字都分外清晰。'],
        ['挑一个主色', '它会出现在按钮、选中状态和第一张显卡上。选一个你愿意每天看见的颜色，或者用「自选」取任何颜色。'],
        ['细节随心', '让主色轻轻染进底色，或者换一个辅助色。对比度会自动校正，尽管放手尝试。'],
    ];
    let root, pick = null, active = false, previewing = false, tour = 0;

    const stored = () => { try { return localStorage.getItem('ae-nx-palette') || nxTheme.defaultPalette; } catch { return nxTheme.defaultPalette; } };
    const guided = () => { try { return localStorage.getItem('ae-nx-theme-guide') === 'done'; } catch { return true; } };
    const hue = (hex, turn) => {
        const [r, g, b] = nxTheme.rgb(hex).map(v => v / 255), max = Math.max(r, g, b), min = Math.min(r, g, b), l = (max + min) / 2, d = max - min;
        if (!d) return hex;
        const s = d / (1 - Math.abs(2 * l - 1));
        let h = max === r ? ((g - b) / d) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
        h = ((h * 60 + turn) % 360 + 360) % 360;
        const c = (1 - Math.abs(2 * l - 1)) * s, x = c * (1 - Math.abs((h / 60) % 2 - 1)), m = l - c / 2;
        const [p, q, w] = h < 60 ? [c, x, 0] : h < 120 ? [x, c, 0] : h < 180 ? [0, c, x] : h < 240 ? [0, x, c] : h < 300 ? [x, 0, c] : [c, 0, x];
        return '#' + [p, q, w].map(v => Math.round((v + m) * 255).toString(16).padStart(2, '0')).join('');
    };
    // Partner candidates: the curated partner first, then a spread of the other accents.
    const partners = accent => {
        const own = ACCENTS.find(a => a[0] === accent), first = own ? own[2] : hue(accent, 150);
        return [first, ...ACCENTS.map(a => a[0]).filter(c => c !== accent && c !== first)].slice(0, 9);
    };
    function keysOf(p) {
        const base = BASES[p.mode][p.tone] || BASES[p.mode].neutral, t = TINTS[p.tint || 0][1];
        const list = partners(p.accent), raw = list[(p.alt || 0) % list.length];
        const tinted = {bg:nxTheme.mix(base.bg, p.accent, t), panel:nxTheme.mix(base.panel, p.accent, t * .5), ink:base.ink, rail:nxTheme.mix(base.rail, p.accent, t * .6)};
        let signal = raw;
        for (let s = .1; nxTheme.contrast(signal, tinted.panel) < 3 && s <= .6; s += .1) signal = nxTheme.mix(raw, base.ink, s);
        return {...tinted, accent:p.accent, signal, ...STATUS[p.mode]};
    }
    // Start from what is on screen: its scheme and accent.
    function initial() {
        const own = nxTheme.saved();
        if (nx.palette() === 'custom' && own?.pick) return {tint:0, alt:0, ...own.pick};
        const cs = getComputedStyle(document.documentElement);
        const accent = cs.getPropertyValue('--accent').trim().toLowerCase();
        return {mode:cs.colorScheme === 'dark' ? 'dark' : 'light', tone:'neutral', accent:/^#[0-9a-f]{6}$/.test(accent) ? accent : ACCENTS[0][0], tint:0, alt:0};
    }

    function preview() {
        nxTheme.apply(keysOf(pick));
        previewing = true;
        draw();
    }
    function enter() {
        active = true;
        previewing = false;
        pick = initial();
        tour = guided() ? 0 : 1;
        draw();
    }
    function leave() {
        active = false;
        if (!previewing) return;
        previewing = false;
        nx.setPalette(stored());
    }
    function endTour() {
        tour = 0;
        try { localStorage.setItem('ae-nx-theme-guide', 'done'); } catch { /* Shown again next visit. */ }
        draw();
    }
    function save() {
        try { localStorage.setItem('ae-nx-custom', JSON.stringify({...keysOf(pick), pick})); } catch {
            return nx.notice('浏览器禁止写入本地存储，配色只在当前页面生效。');
        }
        nx.setPalette('custom');
        previewing = false;
        nx.log('PRTS', '自定义配色 · 已保存');
        draw();
    }

    // ---------- markup ----------
    function head() {
        return html`<span class="deco-word" aria-hidden="true">CUSTOM</span>
            <div class="th-copy"><div class="row"><span class="tag acc">PALETTE WORKSHOP</span><span class="lab">三步成型 · 细节随心 · 对比度自动校正</span></div>
                <h2>配色工坊</h2>
                <p>定下明暗，铺好底色，挑一个主色，一套完整的配色就成形了。每一次点选，整个工作台都会即时呈现。</p></div>
            <div class="th-act">
                <span class="tag" data-tone="${previewing ? 'warn' : 'ok'}">${previewing ? '预览中 · 未保存' : nx.palette() === 'custom' ? '已应用' : '未改动'}</span>
                <div class="row"><button class="b ghost" id="th-guide-restart" data-th="guide" ${attr('disabled', tour > 0)}>使用引导</button>
                    <button class="b" id="th-revert" data-th="revert" ${attr('disabled', !previewing)}>放弃修改</button>
                    <button class="b pri" id="th-save" data-th="save">${ic('check')} 保存并应用</button></div></div>`;
    }
    function guide(n) {
        if (tour !== n) return '';
        const [title, text] = GUIDE[n - 1], last = n === GUIDE.length;
        return html`<div class="th-guide" role="note">
            <div class="th-guide-top"><span class="lab">引导 · ${n} / ${GUIDE.length}</span>
                <span class="th-pips">${GUIDE.map((_, i) => html`<i class="${i < n ? 'on' : ''}"></i>`)}</span></div>
            <h3>${title}</h3><p>${text}</p>
            ${last ? html`<p class="th-guide-end">满意了就点右上角「保存并应用」。没有保存就离开，界面会回到原来的样子。</p>` : ''}
            <div class="row"><button class="b sm ${last ? 'pri' : 'ink'}" id="th-guide-next" data-th="${last ? 'done' : 'next'}">${last ? '开始定制' : '下一步'}</button>
                ${last ? '' : html`<button class="b sm ghost" id="th-guide-skip" data-th="done">跳过引导</button>`}</div></div>`;
    }
    function step(n, title, body, hint = '') {
        return html`<div class="th-step ${tour === n ? 'is-focus' : ''}"><span class="th-n">${n}</span>
            <div><div class="lab">${title}${hint ? html`<span class="th-opt">${hint}</span>` : ''}</div>${body}${guide(n)}</div></div>`;
    }
    function tailor() {
        const keys = keysOf(pick), {vars} = nxTheme.derive(keys), list = partners(pick.accent), mode = BASES[pick.mode];
        const curated = ACCENTS.some(a => a[0] === pick.accent), alt = (pick.alt || 0) % list.length;
        const fixed = [vars.hi !== keys.accent && '高亮文字已自动加深', nxTheme.contrast(list[alt], keys.panel) < 3 && '辅助色已加深'].filter(Boolean);
        return html`<div class="ph"><span class="pi">01</span><h2>定制</h2><span class="en">TAILOR</span>
                <div class="tools"><span class="th-read" data-tone="${fixed.length ? 'busy' : 'ok'}">${ic('check')} 可读性达标${fixed.length ? ' · ' + fixed.join('，') : ''}</span></div></div>
            ${step(1, '明暗', html`<div class="seg">${[['light', '浅色'], ['dark', '深色']].map(([id, name]) =>
                html`<button id="th-mode-${id}" data-mode="${id}" aria-pressed="${pick.mode === id}">${name}</button>`)}</div>`)}
            ${step(2, '底色调', html`<div class="th-tones">${TONES.map(([id, name]) => html`<button id="th-tone-${id}" data-tone-pick="${id}" aria-pressed="${pick.tone === id}">
                <span style="background:${mode[id].bg}"><i style="background:${mode[id].panel}"></i><i style="background:${mode[id].ink}"></i></span>${name}</button>`)}</div>`)}
            ${step(3, '主色', html`<div class="th-accents">${ACCENTS.map(([c, name]) => html`<button id="th-accent-${c.slice(1)}" data-accent="${c}" aria-pressed="${pick.accent === c}" title="${name}" aria-label="${name}">
                    <i style="background:${c}"></i><span>${name}</span></button>`)}
                <label class="th-own" aria-pressed="${!curated}" title="自选颜色"><input id="th-own" type="color" data-own value="${pick.accent}" aria-label="自选主色">
                    <i style="background:${curated ? 'transparent' : pick.accent}"></i><span>自选</span></label></div>`)}
            ${step(4, '细节', html`<div class="th-fine">
                <div><span class="th-sub">底色染色</span><div class="seg th-tint">${TINTS.map(([name], i) =>
                    html`<button id="th-tint-${i}" data-tint="${i}" aria-pressed="${(pick.tint || 0) === i}">${name}</button>`)}</div></div>
                <div><span class="th-sub">辅助色</span><div class="th-partners">${list.map((c, i) => html`<button id="th-alt-${i}" data-alt="${i}" aria-pressed="${alt === i}"
                    title="${i ? '辅助色 ' + (i + 1) : '自动搭配'}" aria-label="${i ? '辅助色 ' + (i + 1) : '自动搭配'}"><i style="background:${c}"></i>${i ? '' : html`<span>自动</span>`}</button>`)}</div></div>
                </div>`, '可选')}`;
    }
    function specimen() {
        return html`<div class="ph"><span class="pi">02</span><h2>样张</h2><span class="en">SPECIMEN</span></div>
            <div class="th-spec">
                <div class="row"><button class="b pri" type="button" tabindex="-1">${ic('play')} 启动服务</button><button class="b" type="button" tabindex="-1">预览预算</button>
                    <button class="b dan" type="button" tabindex="-1">停止</button></div>
                <div class="row"><span class="tag acc">ONLINE</span><span class="tag" data-tone="ok">通过</span><span class="tag" data-tone="busy">预填</span>
                    <span class="tag" data-tone="warn">排队</span><span class="tag" data-tone="err">失败</span></div>
                <div class="th-bars">${[['GPU 0', 62, 0], ['GPU 1', 44, 1]].map(([n, v, i]) => html`
                    <div><span class="lab">${n}</span><div class="bar"><i class="gc gc${i}" style="width:${v}%"></i></div><span class="mono small">${v}%</span></div>`)}</div>
                <div class="th-art">${nxHw.face({name:'RTX 4090'}, {fill:62, state:'idle'})}${nxHw.emblem('busy')}</div>
                <div class="th-term"><span>EVENT</span> PRTS 预览预算 · 完成<i class="caret"></i></div>
            </div>`;
    }
    function draw() {
        if (!root || !pick) return;
        const focused = root.contains(document.activeElement);
        write(root.querySelector('#th-head'), head());
        const panel = root.querySelector('#th-tailor');
        panel.classList.toggle('th-tour', tour > 0);
        write(panel, tailor());
        // write() retains the active control by ID. If a guide/revert action
        // disappears or becomes disabled, move only that lost cursor.
        if (focused && !root.contains(document.activeElement) && !root.hidden)
            (root.querySelector(tour ? '#th-guide-next' : '[data-mode][aria-pressed="true"]') || root.querySelector('#th-save'))?.focus({preventScroll:true});
    }

    function scrollGuide() {
        const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches || document.documentElement.dataset.fx === 'lite';
        root.querySelector('.th-guide')?.scrollIntoView({block:'nearest', behavior:reduce ? 'auto' : 'smooth'});
    }
    function mount(node) {
        root = node;
        root.innerHTML = esc(html`<div class="g"><section class="p dark c12 th-head" id="th-head"></section>
            <section class="p c7" id="th-tailor"></section><div class="c5 sticky"><section class="p" id="th-spec"></section></div></div>`);
        write(root.querySelector('#th-spec'), specimen());
        // Dragging the picker only repaints variables; the panel redraws once the picker closes.
        root.addEventListener('input', event => {
            if (!event.target.hasAttribute('data-own')) return;
            pick = {...pick, accent:event.target.value.toLowerCase(), alt:0};
            nxTheme.apply(keysOf(pick));
            previewing = true;
        });
        root.addEventListener('change', event => { if (event.target.hasAttribute('data-own')) preview(); });
        root.addEventListener('click', event => {
            const b = event.target.closest('button');
            if (!b) return;
            const d = b.dataset;
            if (d.mode) { pick = {...pick, mode:d.mode}; preview(); }
            if (d.tonePick) { pick = {...pick, tone:d.tonePick}; preview(); }
            if (d.accent) { pick = {...pick, accent:d.accent, alt:0}; preview(); }
            if (d.tint) { pick = {...pick, tint:Number(d.tint)}; preview(); }
            if (d.alt) { pick = {...pick, alt:Number(d.alt)}; preview(); }
            if (d.th === 'next') { tour = Math.min(GUIDE.length, tour + 1); draw(); scrollGuide(); }
            if (d.th === 'done') endTour();
            if (d.th === 'guide') { tour = 1; draw(); scrollGuide(); }
            if (d.th === 'save') save();
            if (d.th === 'revert') { leave(); enter(); }
        });
        window.addEventListener('hashchange', () => { if (active && nx.view !== 'theme') leave(); });
    }
    function render() {
        if (!root) return;
        if (nx.view === 'theme' && !active) enter();
        else draw();
    }
    return {mount, render};
})());
