// Optional offline accessibility regression. Node.js + Playwright + local Chromium.
'use strict';
const assert = require('node:assert/strict');
const {join} = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');
const entry = pathToFileURL(join(__dirname,'..','studio','index.html')).href;
const wanted = process.argv.slice(2);
const enabled = name => !wanted.length || wanted.includes(name);

async function check(browser, viewport) {
    const page = await browser.newPage({viewport,reducedMotion:'reduce'});
    const errors=[], network=[];
    page.on('pageerror', e => errors.push(e.message));
    await page.route(/^https?:/,r=>{network.push(r.request().url());return r.abort();});
    await page.addInitScript(()=>{sessionStorage.setItem('nx-booted','1');});
    await page.goto(entry+'?demo#overview');
    await page.waitForFunction(()=>!!nx.state);
    const find = sel => page.locator(sel);
    const focused = () => page.evaluate(()=>document.activeElement?.id);
    const open = async () => { await find('#nx-cmd').focus(); await page.keyboard.press('Enter'); await find('#nx-cmdk[open]').waitFor(); };
    const active = async () => page.evaluate(()=>{const q=document.querySelector('#nx-cmdk-q');return document.getElementById(q.getAttribute('aria-activedescendant'))?.textContent.trim() || null;});
    const current = () => find('#nx-cmdk-list [aria-selected="true"]');
    if (enabled('commands')) {
        await open();
        assert.equal(await focused(),'nx-cmdk-q');
        assert.equal(await find('#nx-cmdk-q').getAttribute('role'),'combobox');
        assert.equal(await find('#nx-cmdk-q').getAttribute('aria-expanded'),'true');
        const before=await active(); assert.ok(before);
        await page.keyboard.press('ArrowDown');
        assert.notEqual(await active(),before);
        assert.match(await find('#nx-cmdk-q').getAttribute('aria-activedescendant'),/^nx-cmdk-option-/);
        const imeBefore=await active();
        const events=await page.evaluate(()=>['ArrowDown','ArrowUp','Enter'].map(key=>document.activeElement.dispatchEvent(new KeyboardEvent('keydown',{key,isComposing:true,bubbles:true,cancelable:true}))));
        assert.deepEqual(events,[true,true,true]);
        assert.equal(await active(),imeBefore);
        await page.keyboard.press('Escape'); await find('#nx-cmdk:not([open])').waitFor({state:'attached'});
        await page.waitForFunction(() => $('nx-cmdk-q').getAttribute('aria-expanded') === 'false');
        assert.equal(await focused(),'nx-cmd');
        assert.equal(await find('#nx-cmdk-q').getAttribute('aria-expanded'),'false');
        assert.equal(await find('#nx-cmdk-q').getAttribute('aria-activedescendant'),null);
    }
    if (enabled('stale')) {
        await page.evaluate(()=>{
            const real=nxDemo.request;
            window.a11yOffline=false;
            nxDemo.request=async (name,...args)=>{if(window.a11yOffline&&name==='state')throw Error('offline fixture');return real(name,...args);};
        });
        const disconnect = async () => { await page.evaluate(async()=>{window.a11yOffline=true;await nx.sync();}); await page.waitForFunction(()=>!nx.state,{},{timeout:12000}); };
        const reconnect = async () => { await page.evaluate(async()=>{window.a11yOffline=false;await nx.sync();}); await page.waitForFunction(()=>!!nx.state,{},{timeout:12000}); };
        await open(); await find('#nx-cmdk-q').fill('重新探测设备');
        assert.equal(await current().getAttribute('aria-disabled'),'false');
        const name=(await current().textContent()).trim(); assert.match(name,/重新探测设备/);
        await disconnect();
        assert.equal(await current().getAttribute('aria-disabled'),'true');
        assert.equal(await active(),name);
        await page.keyboard.press('Enter'); assert.equal(await find('#nx-cmdk').evaluate(d=>d.open),true);
        await reconnect(); assert.equal(await current().getAttribute('aria-disabled'),'false'); assert.equal(await active(),name);
        // Disappearing (not just disabled) command must not substitute another.
        await find('#nx-cmdk-q').fill('预览预算'); assert.match(await active(),/预览预算/);
        await disconnect(); assert.equal(await active(),null);
        assert.equal(await current().count(),0);
        await page.keyboard.press('Enter'); assert.equal(await find('#nx-cmdk').evaluate(d=>d.open),true);
        await reconnect(); assert.equal(await active(),null);
        await page.keyboard.press('ArrowDown'); assert.match(await active(),/预览预算/);
        await find('#nx-cmdk-q').fill('快捷键一览'); const local=await active();
        await disconnect(); assert.equal(await active(),local); assert.equal(await current().getAttribute('aria-disabled'),'false');
        await reconnect(); assert.equal(await active(),local);
        await page.keyboard.press('Escape'); assert.equal(await focused(),'nx-cmd');
    }
    if (enabled('theme')) {
        await page.evaluate(()=>location.hash='theme'); await find('#v-theme:not([hidden])').waitFor();
        const mode = find('[data-mode][aria-pressed="false"]').first(); await mode.focus(); const selectedMode=await mode.getAttribute('data-mode');
        await page.keyboard.press('Enter'); assert.equal(await page.evaluate(()=>document.activeElement?.dataset.mode),selectedMode);
        for (const attr of ['data-tone-pick','data-accent','data-tint']) {
            const item=find('['+attr+'][aria-pressed="false"]').first(); await item.focus(); const value=await item.getAttribute(attr);
            await page.keyboard.press('Enter'); assert.equal(await page.evaluate(attr=>document.activeElement?.getAttribute(attr),attr),value);
        }
        await page.evaluate(()=>location.hash='overview');
        await find('#v-overview:not([hidden])').waitFor();
    }
    if (enabled('contrast')) {
        const failures = await page.evaluate(()=>{
            const failed=[];
            function check(label,v,b) {
                const long = c => /^#[0-9a-f]{3}$/i.test(c) ? '#' + [...c.slice(1)].map(x=>x+x).join('') : c;
                const ratio=nxTheme.contrast(long(v),long(b));
                if(ratio<4.5)failed.push([label,v,b,ratio]);
            }
            for(const id of nx.palettes.map(x=>x[0])){
                nx.setPalette(id);const css=getComputedStyle(document.documentElement),get=k=>css.getPropertyValue('--'+k).trim();
                const surfaces=['bg','bg2','panel','panel2','field'].map(get);
                for(const bg of surfaces){check(id+' ink3',get('ink3'),bg);check(id+' hi',get('hi'),bg);for(const k of ['ok','warn','err','signal'])check(id+' '+k,get(k+'-text')||get(k),bg);}
                check(id+' primary',get('accent-ink'),get('accent'));check(id+' rail',get('rail-ink2'),get('rail'));
            }
            // Mid-luminance custom accent, both light/dark derived palettes.
            for(const [bg,panel,ink] of [['#e3e3de','#f3f3ef','#121314'],['#0b0c0d','#141517','#ecedee']]){
                const {vars:v}=nxTheme.derive({bg,panel,ink,accent:'#777777',signal:'#888888',rail:'#141516',ok:'#1d9152',warn:'#c76a00',err:'#d22c46'});
                for(const b of [v.bg,v.bg2,v.panel,v.panel2,v.field]){check('custom ink2',v.ink2,b);check('custom ink3',v.ink3,b);check('custom hi',v.hi,b);for(const k of ['ok','warn','err','signal'])check('custom '+k,v[k+'-text']||v[k],b);}
                check('custom primary',v['accent-ink'],v.accent);check('custom hover',v['accent-ink'],v['accent-hover']||nxTheme.mix(v.accent,v.ink,.14));check('custom rail',v['rail-ink2'],v.rail);
            }
            nx.setPalette('field');
            return failed;
        });
        assert.deepEqual(failures,[]);
        await find('#nx-cmd').focus();await page.keyboard.press('Tab');
        const fg = await page.evaluate(()=>{let x=document.activeElement,st=getComputedStyle(x);return [st.outlineStyle,st.outlineColor,x.id];});
        assert.notEqual(fg[0],'none',JSON.stringify(fg));
        assert.notEqual(fg[1],'rgb(255, 225, 0)');
    }
    if (enabled('motion')) {
        const animation = async mode => page.evaluate(mode=>{
            const root=document.documentElement,old=root.dataset.fx;root.dataset.fx=mode;
            const e=document.createElement('div');e.innerHTML='<span class="spin"></span><span class="caret"></span><span data-tone="busy"><i class="led"></i></span>';document.body.append(e);
            const result=[...e.querySelectorAll('.spin,.caret,.led')].map(x=>getComputedStyle(x).animationName);e.remove();root.dataset.fx=old;return result;
        },mode);
        assert.deepEqual(await animation('full'),['none','none','none']);
        assert.deepEqual(await animation('lite'),['none','none','none']);
        await page.emulateMedia({reducedMotion:'no-preference'});
        assert.deepEqual(await animation('lite'),['spin','blink','blink']);
    }
    assert.deepEqual(errors,[]);
    assert.deepEqual(network,[]);
    console.log('accessibility',viewport.width,viewport.height,wanted.length?wanted:'all','passed');
    await page.close();
}
chromium.launch({executablePath:process.env.CHROME_PATH,args:['--disable-gpu']}).then(async b=>{
    try {for(const viewport of [{width:1280,height:720},{width:375,height:780},{width:320,height:568}])await check(b,viewport);}
    finally {await b.close();}
}).catch(e=>{console.error(e);process.exitCode=1;});
