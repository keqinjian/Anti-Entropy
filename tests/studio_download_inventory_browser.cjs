// Optional offline browser regression: GPU inventory freshness is independent of disk downloads.
'use strict';
const assert = require('node:assert/strict');
const {join} = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

async function check(browser, viewport) {
    const page = await browser.newPage({viewport, reducedMotion:'reduce'});
    const errors = [], network = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.route(/^https?:/, route => { network.push(route.request().url()); return route.abort(); });
    try {
        await page.goto(pathToFileURL(join(__dirname,'..','studio','index.html')).href+'?demo#overview');
        await page.waitForFunction(()=>!!nx.state);
        await page.evaluate(async()=>{
            const G=2**30, state=structuredClone(nx.state), original=nxDemo.request;
            const d={variant:'q6_k_xl', model_id:'qwen4-35b-a3b', label:'Q6', source:'huggingface',
                status:'idle', parent:'D:/models', total:48*G, sources:{huggingface:'Hugging Face'}};
            state.download=d; state.plan=null;
            const fixture={state,free:100*G,calls:[]};
            window.downloadInventory=fixture;
            nxDemo.request=async(endpoint,opts)=>{
                if(endpoint==='state') return structuredClone(state);
                if(endpoint==='download') {
                    const args=JSON.parse(opts.body);
                    fixture.calls.push(args.mode);
                    if(args.mode==='inspect') return {...d,free:fixture.free,required:d.total,folder:'D:/models/q6',
                        readiness:{status:'ok',message:'本机显存容量充足，可预览 Boost 方案。'}};
                    if(args.mode==='start') { d.status='running';return structuredClone(d); }
                    throw Error('unexpected download operation');
                }
                return original(endpoint,opts);
            };
            await nx.sync();
            nxDownload.open();
        });
        const find=s=>page.locator(s);
        await page.waitForFunction(()=>!$('dl-start').disabled);
        assert.ok(await find('#dl-hardware').isVisible());
        assert.ok(!(await find('#dl-inventory-note').isVisible()));
        const setStale=async stale=>page.evaluate(async stale=>{
            const c=downloadInventory.state.capabilities;
            if(stale)c.inventory_error='显卡探测失败，保留上次的设备。';
            else delete c.inventory_error;
            await nx.sync();
        },stale);
        await setStale(true);
        assert.ok(await find('#dl-inventory-note').isVisible());
        assert.match(await find('#dl-inventory-note').innerText(), /仍可下载权重/);
        assert.ok(!(await find('#dl-hardware').isVisible()));
        assert.ok(await find('#dl-start').isEnabled());
        // Disk gating remains in force even while the GPU inventory is stale.
        await page.evaluate(()=>{downloadInventory.free=0});
        await find('#dl-parent').fill('D:/small');
        await page.waitForFunction(()=>$('dl-room').textContent.includes('空间不足'));
        assert.ok(await find('#dl-start').isDisabled());
        await page.evaluate(()=>{downloadInventory.free=100*2**30});
        await find('#dl-parent').fill('D:/models');
        await page.waitForFunction(()=>!$('dl-start').disabled);
        await setStale(false);
        assert.ok(await find('#dl-hardware').isVisible());
        assert.ok(!(await find('#dl-inventory-note').isVisible()));
        await setStale(true);
        await find('#dl-start').click();
        await page.waitForFunction(()=>downloadInventory.calls.includes('start'));
        assert.ok(await find('#dl-pause').isVisible());
        assert.equal(await page.evaluate(()=>downloadInventory.calls.filter(x=>x==='start').length),1);
        assert.deepEqual(errors,[]);
        assert.deepEqual(network,[]);
    } finally { await page.close(); }
}
chromium.launch({executablePath:process.env.CHROME_PATH,args:['--disable-gpu']}).then(async browser=>{
    try {
        for(const viewport of [{width:320,height:568},{width:390,height:844},{width:1440,height:900}]) {
            await check(browser,viewport);
            console.log('download inventory',viewport.width,'passed');
        }
    } finally {await browser.close();}
}).catch(error=>{console.error(error);process.exitCode=1;});
