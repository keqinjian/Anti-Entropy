'use strict';

const answerReader = (() => {
    const panel = html`<div id="reader-dock">
        <section id="answer-reader" aria-labelledby="reader-title">
            <header class="reader-bar">
                <h3 id="reader-title">模型回复</h3>
                <div id="reader-modes" role="group" aria-label="显示方式">
                    <button type="button" id="reader-read" aria-controls="response">阅读</button>
                    <button type="button" id="reader-raw" aria-controls="response">原文</button>
                </div>
                <div id="answer-actions"></div>
                <button type="button" id="reader-expand" aria-haspopup="dialog" aria-controls="reader-screen">
                    ${icon('read-wide')} 放大阅读</button>
                <button type="button" id="reader-close" title="收起阅读窗口 (Esc)">${icon('close')} 收起</button>
            </header>
            <div class="reader-rail" id="reader-rail" hidden>
                <select id="reader-guide" aria-label="跳转到标题或代码块" hidden></select>
                <div class="reader-size" role="group" aria-label="文字大小">
                    <button type="button" id="reader-minus" aria-label="缩小字号">A−</button>
                    <button type="button" id="reader-plus" aria-label="增大字号">A+</button>
                </div>
                <button type="button" id="reader-top" aria-label="回到开头" title="回到开头 (Home)">${icon('read-up')}</button>
                <button type="button" id="reader-bottom" aria-label="到末尾" title="到末尾 (End)">${icon('read-down')}</button>
            </div>
            <div id="response" tabindex="0" aria-label="模型回复"></div>
            <p id="answer-info" role="status"></p>
        </section>
    </div><dialog id="reader-screen" aria-labelledby="reader-title"></dialog>`;

    // Only text nodes receive model output. Keep syntax as hidden text so
    // #response.textContent, clipboard and the actual conversation agree.
    function node(tag, className, text) {
        const n = document.createElement(tag);
        if (className) n.className = className;
        if (text) n.textContent = text;
        return n;
    }
    function marker(text) {
        const span = node('span','',text);
        span.hidden = true;
        return span;
    }
    function inline(parent, text) {
        let start = 0;
        for (const match of text.matchAll(/`[^`\r\n]+`|\*\*[^*\r\n]+\*\*/g)) {
            const token = match[0], code = token[0] === '`', width = code ? 1 : 2;
            const inner = token.slice(width,-width);
            if (text[match.index-1] === token[0] || text[match.index+token.length] === token[0] ||
                text[match.index-1] === '\\' || (!code && inner !== inner.trim())) continue;
            parent.append(text.slice(start,match.index), marker(token.slice(0,width)),
                node(code ? 'code' : 'strong','',inner), marker(token.slice(-width)));
            start = match.index + token.length;
        }
        parent.append(text.slice(start));
    }

    function codeBlock(open, source, close, language) {
        const frame = node('div','reader-code'), bar = node('div','reader-code-bar');
        bar.dataset.language = language || 'CODE';
        const copy = node('button','reader-copy');
        copy.type = 'button';
        copy.setAttribute('aria-label','复制代码');
        const pre = node('pre','',source);
        pre.tabIndex = 0;
        bar.append(copy);
        frame.append(marker(open),bar,pre,marker(close));
        return frame;
    }

    // Limited syntax by design: ATX headings, single-line quotes, emphasis,
    // inline code and closed code fences. Other syntax stays literal.
    function format(source) {
        const page = node('article','reader-page'), sections = [];
        const lines = source.match(/[^\r\n]*(?:\r\n?|\n|$)/g);
        lines.pop(); // final zero-width match
        let codes = 0;
        for (let i=0;i<lines.length;i++) {
            const line = lines[i], body = line.replace(/[\r\n]+$/,'');
            const fence = /^ {0,3}(`{3,}|~{3,})(.*)$/.exec(body);
            if (fence) {
                const ticks = fence[1], language = fence[2].trim();
                let end = i+1;
                for (;end<lines.length;end++) {
                    const tail = /^ {0,3}(`{3,}|~{3,})\s*$/.exec(lines[end]);
                    if (tail && tail[1].startsWith(ticks)) break;
                }
                if (end === lines.length) {
                    page.append(node('div','reader-literal',lines.slice(i).join('')));
                    break;
                }
                if (!/^[a-zA-Z0-9_.#+-]{0,32}$/.test(language)) {
                    page.append(node('div','reader-literal',lines.slice(i,end+1).join('')));
                    i = end;
                    continue;
                }
                const block = codeBlock(line,lines.slice(i+1,end).join(''),lines[end],language);
                sections.push([block,'代码 ' + (++codes) + (language ? ' · ' + language : '')]);
                page.append(block);
                i = end;
                continue;
            }
            const title = /^(#{1,4}[ \t]+)(\S.*)$/.exec(body);
            const quote = /^(>[ \t]+)(.+)$/.exec(body);
            const prefix = title || quote;
            const item = node(title ? 'h' + (title[1].trim().length+2) : 'div',
                title ? 'reader-heading' : quote ? 'reader-quote' : !body ? 'reader-gap' :
                    /^(?:[-+*]|\d+[.)])[ \t]+/.test(body) ? 'reader-item' : '');
            if (prefix) item.append(marker(prefix[1]));
            inline(item, prefix ? prefix[2] : body);
            if (line.length !== body.length) item.append(marker(line.slice(body.length)));
            if (title) sections.push([item,title[2]]);
            page.append(item);
        }
        return {page,sections};
    }

    async function copyCode(button) {
        const text = button.parentElement.nextElementSibling.textContent;
        try {
            await navigator.clipboard.writeText(text);
            button.setAttribute('aria-label','已复制');
            setTimeout(() => button.setAttribute('aria-label','复制代码'),1500);
        } catch {
            modal('复制代码',html`<textarea id="reader-copy-source" rows="8" aria-label="代码原文" readonly></textarea>`);
            const box = el('reader-copy-source');
            box.value = text;
            box.select();
        }
    }

    let reply, output, screen, guide, size = 16, preferReading = true;

    function position() {
        const range = output.scrollHeight - output.clientHeight;
        return range > 0 ? output.scrollTop / range : 0;
    }
    function restore(fraction) {
        output.scrollTop = fraction * (output.scrollHeight - output.clientHeight);
    }
    function show() {
        const readable = reply.actual && !reply.running && reply.format === 'text';
        const reading = readable && preferReading;
        const read = el('reader-read');
        read.disabled = !readable;
        read.title = readable ? '按标题、段落和代码排版' :
            reply.format?.startsWith('json') ? 'JSON 保留原文' : '正文生成后可用';
        read.setAttribute('aria-pressed',reading);
        el('reader-raw').setAttribute('aria-pressed',!reading);
        output.classList.toggle('reader-reading',reading);
        output.classList.toggle('reader-empty',!reply.actual);
        if (reading && !reply.layout) {
            reply.layout = format(reply.text);
            const options = reply.layout.sections.map(([,title],i) => {
                const option = node('option','',title.length > 60 ? title.slice(0,60) + '…' : title);
                option.value = i;
                return option;
            });
            guide.replaceChildren(node('option','','跳转到标题 / 代码'),...options);
        }
        const content = reading ? reply.layout.page : reply.plain;
        if (output.firstChild !== content) output.replaceChildren(content);
        guide.hidden = !reading || !reply.layout.sections.length;
        el('reader-rail').hidden = guide.hidden && !screen.open;
    }

    function render(id,text,format,running,actual) {
        const fresh = !reply || reply.id !== id;
        if (!fresh && text === reply.text && running === reply.running && actual === reply.actual) return;
        const follow = !fresh && reply.running && (running || reply.actual) &&
            output.scrollHeight - output.clientHeight - output.scrollTop < 24;
        if (!fresh && running && reply.running && actual === reply.actual && text.startsWith(reply.text)) {
            // The live stream stays in a single text node until the last update.
            reply.plain.appendData(text.slice(reply.text.length));
            reply.text = text;
            if (follow) output.scrollTop = output.scrollHeight;
            return;
        }
        const progress = fresh ? 0 : position();
        guide.replaceChildren();
        reply = {id,text,format,running,actual,plain:document.createTextNode(text)};
        show();
        restore(follow ? 1 : progress);
    }

    function expand(open) {
        const progress = position(), dock = el('reader-dock'), reader = el('answer-reader');
        if (open) {
            dock.style.height = dock.offsetHeight + 'px';
            screen.append(reader);
            screen.showModal();
        } else {
            dock.append(reader);
            screen.close();
            dock.style.height = '';
        }
        el('reader-rail').hidden = guide.hidden && !open;
        restore(progress);
        (open ? output : el('reader-expand')).focus({preventScroll:true});
    }
    function clear() {
        if (screen.open) expand(false);
        reply = null;
        guide.replaceChildren();
        output.replaceChildren();
    }

    function mount() {
        output = el('response');
        screen = el('reader-screen');
        guide = el('reader-guide');
        function mode(read) {
            const progress = position();
            preferReading = read;
            show();
            restore(progress);
        }
        function resize(delta) {
            const progress = position();
            size += delta;
            output.style.setProperty('--reader-size',size + 'px');
            el('reader-minus').disabled = size <= 13;
            el('reader-plus').disabled = size >= 22;
            restore(progress);
        }
        function jump(top) {
            output.focus({preventScroll:true});
            output.scrollTop = top;
        }
        guide.onchange = () => {
            if (!guide.selectedIndex) return;
            const target = reply.layout.sections[guide.value][0];
            jump(output.scrollTop + target.getBoundingClientRect().top - output.getBoundingClientRect().top - 12);
            guide.selectedIndex = 0;
        };
        el('reader-read').onclick = () => mode(true);
        el('reader-raw').onclick = () => mode(false);
        el('reader-plus').onclick = () => resize(1);
        el('reader-minus').onclick = () => resize(-1);
        el('reader-top').onclick = () => jump(0);
        el('reader-bottom').onclick = () => jump(output.scrollHeight);
        el('reader-expand').onclick = () => expand(true);
        el('reader-close').onclick = () => expand(false);
        output.onclick = event => {
            const copy = event.target.closest('.reader-copy');
            if (copy) copyCode(copy);
        };
        screen.oncancel = event => { event.preventDefault(); expand(false); };
        window.addEventListener('hashchange',() => { if (screen.open) expand(false); });
    }
    return {panel,mount,render,clear};
})();
