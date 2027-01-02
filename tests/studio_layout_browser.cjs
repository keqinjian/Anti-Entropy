// Optional offline regression. Node.js + Playwright; CHROME_PATH may select Chromium.
'use strict';
const assert = require('node:assert/strict');
const {join, basename} = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

const studio = join(__dirname, '..', 'studio');
const entry = pathToFileURL(join(studio, 'index.html')).href;
const widths = [[320,568], [375,780], [390,844], [844,390], [768,1024], [1440,900]];

async function pageFor(browser, width, height) {
    const page = await browser.newPage({viewport:{width,height}, reducedMotion:'reduce'});
    page.setDefaultTimeout(8000);
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.route(/^https?:/, r => r.abort());
    return {page, errors};
}

async function chat(browser) {
    for (const [width,height] of widths) {
        const {page,errors} = await pageFor(browser,width,height);
        try {
            await page.goto(entry + '?demo#runtime');
            const find = s => page.locator(s), click = s => find(s).click();
            await click('#rt-api');
            await click('[data-guide="1"]');
            await click('[data-guide="2"]');
            await click('#nx-modal-close');
            await click('#rt-sampling');
            const temp = find('#rt-sampling-form [name=temperature]');
            await temp.fill('0.65');
            await temp.press('Enter');
            await click('#rt-doc');
            await find('#rt-doc-text').fill('discarded');
            await click('#nx-modal-close');
            await click('#rt-doc');
            await click('#nx-modal-close');
            await find('#rt-format').selectOption('json_array');
            await find('#rt-prompt').fill('Return a JSON array.');
            await click('#rt-send');
            await find('#rt-thread [data-copy-turn]').waitFor();
            assert.ok(Array.isArray(JSON.parse(await find('#rt-thread pre').textContent())));
            const rects = await page.evaluate(() => {
                const r = s => document.querySelector(s).getBoundingClientRect();
                const h = r('#rt-main .chat .ph'), t = r('#rt-thread'), f = r('#rt-form'), c = r('#rt-main .chat');
                return {header:h.height>0 && h.bottom<=t.top+1, thread:t.height>=100,
                    composer:t.bottom<=f.top+1 && f.bottom<=c.bottom+1};
            });
            assert.deepEqual(rects,{header:true,thread:true,composer:true},'chat tracks at '+width);
            await click('#rt-new'); // strict real hit-test; fails if sticky switch or message intercepts.
            assert.ok(await find('#rt-new').isDisabled());
            assert.deepEqual(errors,[]);
        } finally { await page.close(); }
    }
}

async function longText(browser) {
    for(const [width,height] of [[320,740],[390,844],[1024,768],[1440,900]]) {
        const {page,errors} = await pageFor(browser,width,height);
        try {
            await page.goto(entry + '?demo#overview');
            await page.waitForFunction(() => !!nx.state);
            await page.evaluate(async () => {
                const request = nxDemo.request;
                nxDemo.request = async (endpoint, options) => {
                    const s = await request(endpoint,options);
                    if(endpoint==='state') {
                        s.task={id:'layout-fixture',action:'benchmark',status:'running',
                            message:'读取权重 D:/'+('Long_Model_Path_'.repeat(40))+'.gguf',events:[]};
                        s.diagnostics=[{level:'error',code:'fixture',
                            message:'未能读取 D:/'+('Long_Model_Path_'.repeat(50))+('超长中文模型诊断'.repeat(20))+'.gguf'}];
                    }
                    return s;
                };
                await nx.sync();
            });
            const fits = async selector => page.locator(selector).evaluate(n=>n.scrollWidth<=n.clientWidth+1);
            assert.ok(await fits('#nx-task'), 'task banner at '+width);
            assert.ok(await fits('#ov-diag'), 'overview diagnostics at '+width);
            await page.locator('#nx-link').click();
            assert.ok(await fits('#nx-modal-body'), 'diagnostic modal at '+width);
            assert.match(await page.locator('#nx-modal-body').innerText(),/Long_Model_Path_/);
            assert.deepEqual(errors,[]);
        } finally { await page.close(); }
    }
}

async function httpHeader(browser) {
    for(const [width,height] of [[320,568],[375,780],[390,844],[1024,768],[1440,900]]) {
        const {page,errors} = await pageFor(browser,width,height);
        try {
            // Fulfill the normal assets at an HTTP origin without contacting any network service.
            await page.route('http://studio-layout.test/**', async r => {
                const name=basename(new URL(r.request().url()).pathname);
                if(!/^[\w.-]+\.(?:html|js|css|svg)$/.test(name)) return r.abort();
                await r.fulfill({path:join(studio,name)});
            });
            await page.goto('http://studio-layout.test/index.html?demo#overview');
            await page.waitForFunction(() => !!nx.state);
            assert.equal(await page.locator('#nx-link-text').textContent(),'演练 · 返回本机');
            const geometry = await page.evaluate(() => {
                const top=document.querySelector('.nx-top'), refresh=$('nx-refresh');
                return {header:top.scrollWidth<=top.clientWidth+1,
                    refresh:refresh.getBoundingClientRect().right<=document.documentElement.clientWidth+1};
            });
            assert.deepEqual(geometry,{header:true,refresh:true},'HTTP toolbar at '+width);
            assert.equal(await page.locator('#nx-link-text').getAttribute('title'),'演练 · 返回本机');
            const long = await page.evaluate(() => {
                // A future localized connection label must not push toolbar actions out of view.
                const label=$('nx-link-text'), previous=label.textContent;
                label.textContent='下载校验过程中遇到需要人工确认的超长中文连接状态标签'.repeat(3);
                const top=document.querySelector('.nx-top');
                const result={header:top.scrollWidth<=top.clientWidth+1,
                    refresh:$('nx-refresh').getBoundingClientRect().right<=document.documentElement.clientWidth+1,
                    clipped:label.scrollWidth>label.clientWidth};
                label.textContent=previous;
                return result;
            });
            assert.deepEqual(long,{header:true,refresh:true,clipped:true},'long HTTP label at '+width);
            await page.locator('#nx-refresh').click();
            assert.deepEqual(errors,[]);
        } finally { await page.close(); }
    }
}

async function topology(browser) {
    for(const [width,height] of [[1024,768],[2560,1080]]) {
        const {page,errors} = await pageFor(browser,width,height);
        try {
            await page.goto(entry+'?demo#deploy');
            await page.waitForFunction(() => !!nx.state);
            await page.evaluate(async () => {
                const G=2**30, request=nxDemo.request, s=structuredClone(nx.state);
                const names=['NVIDIA H100 PCIe','NVIDIA GeForce RTX 4090 48GB',
                    'NVIDIA RTX 6000 Ada Generation','NVIDIA '+('超长显卡型号'.repeat(20))];
                s.devices=names.map((name,gpu)=>({gpu,name,identity:'test-'+gpu,
                    sm:89,pci:'00:0'+gpu+'.0',vram_bytes:48*G,free_bytes:44*G,
                    capabilities:{qwen_boost:'guarded',prefill_helpers:[89,70]}}));
                s.config={...s.config,gpus:names.map((_,gpu)=>({gpu,vram_mib:40960}))};
                s.service={...s.service,status:'stopped',config:null,plan:null};
                s.plan={...s.plan,model_id:'qwen4-35b-a3b',variant:'q6_k_xl',vram_bytes:80*G,
                    stages:names.map((_,gpu)=>({gpu,begin:gpu*10,end:gpu*10+10,bytes:20*G}))};
                s.task=null;
                window.layoutState=s;
                nxDemo.request=(endpoint,options)=>endpoint==='state'?Promise.resolve(structuredClone(layoutState)):request(endpoint,options);
                await nx.sync();nxQuick.show('pro');
            });
            const readRows=()=>page.locator('.dp-topo svg.nxh > g').evaluateAll(groups=>groups.map(g=>{
                const [name,sub,value]=g.querySelectorAll('text');
                const a=name.getBoundingClientRect(),c=value.getBoundingClientRect();
                const right=t=>{
                    const box=t.closest('svg'), root=g.ownerSVGElement, x=Number(box.getAttribute('x'))+Number(box.getAttribute('width'));
                    return new DOMPoint(x,0).matrixTransform(root.getScreenCTM()).x;
                };
                return {title:g.querySelector('title').textContent, name:name.textContent, sub:sub.textContent,
                    // Use the clipping viewports, not the unclipped text bounding boxes.
                    separate:a.bottom<=c.top+1, bounded:right(name)<=c.right+1,
                    clip:[name,sub].map(t=>getComputedStyle(t.closest('svg')).overflow),
                    subSeparate:right(sub)<c.left, actual:value.textContent};
            }));
            const checkGeometry=rows=> { for(const row of rows) {
                assert.ok(row.separate && row.bounded && row.subSeparate,'topology geometry '+width);
                assert.deepEqual(row.clip,['hidden','hidden']);
                assert.ok(row.title.includes(row.name));
            }};
            const rows=await readRows();
            assert.equal(rows.length,4); checkGeometry(rows);
            assert.ok(rows.every(row=>row.actual==='20.00 / 40.00'));
            assert.match(rows[2].name,/RTX 6000 Ada Generation/);
            assert.ok(rows[3].name.length>100);
            assert.ok((await page.locator('#dp-grant-3').getAttribute('aria-label')).includes(rows[3].name.split(' · ')[1]));
            if(width===2560) {
                // Display-only fixtures: multiple ranges and helper/replica plans keep their
                // own line and memory values. They are not native-engine plan approvals.
                await page.evaluate(async()=>{
                    const s=layoutState, G=2**30;
                    const spans=[[0,4],[8,13],[20,27],[33,40]];
                    s.plan.stages=spans.map(([begin,end])=>({gpu:0,begin,end,bytes:5*G}));
                    s.plan.stages.push({gpu:1,begin:4,end:8,bytes:5*G},
                        {gpu:2,begin:13,end:20,bytes:5*G},{gpu:3,begin:27,end:33,bytes:5*G});
                    s.plan.vram_bytes=35*G;
                    await nx.sync();
                });
                const spans=await readRows();checkGeometry(spans);
                assert.match(spans[0].sub,/L0–3 L8–12 L20–26 L33–39/);
                await page.evaluate(async()=>{
                    const s=layoutState,G=2**30;
                    s.config={...s.config,gpus:s.config.gpus.slice(0,2),parallel:4,
                        inference:{model_id:'qwen4-35b-a3b',replica_lanes:2}};
                    const stages=[0,1].map(gpu=>({gpu,begin:0,end:40,bytes:18*G,replica:gpu}));
                    s.plan={...s.plan,parallel:4,stages,vram_bytes:36*G,
                        replicas:stages.map(st=>({replica:st.replica,parallel:2,cores:2,stages:[st],prefill_window:4096}))};
                    await nx.sync();
                });
                const replicas=await readRows();checkGeometry(replicas);
                assert.deepEqual(replicas.map(r=>r.actual),['18.00 / 40.00','18.00 / 40.00']);
                assert.match(await page.locator('#dp-plan .layers').innerText(),/A/);
                assert.match(await page.locator('#dp-plan .layers').innerText(),/B/);
                await page.evaluate(async()=>{
                    const s=layoutState,G=2**30;
                    s.config={...s.config,parallel:1,inference:{model_id:'qwen4-35b-a3b',prefill_helper:true,window:4096}};
                    s.plan={...s.plan,replicas:undefined,parallel:1,vram_bytes:24*G,
                        stages:[{gpu:0,begin:0,end:40,bytes:20*G}],
                        prefill_helper:{gpu:1,layers:12,bytes:4*G,following:[],minimum_tokens:8192,while_decoding_minimum:16384}};
                    await nx.sync();
                });
                const helper=await readRows();checkGeometry(helper);
                assert.deepEqual(helper.map(r=>r.actual),['20.00 / 40.00','4.00 / 40.00']);
                await page.evaluate(async()=>{layoutState.plan=null;await nx.sync()});
                const draft=await readRows();checkGeometry(draft);
                assert.deepEqual(draft.map(r=>r.actual),['40.00 / 48.00','40.00 / 48.00']);
            }
            assert.deepEqual(errors,[]);
        } finally { await page.close(); }
    }
}

(async () => {
    const browser = await chromium.launch({...(process.env.CHROME_PATH?{executablePath:process.env.CHROME_PATH}:{}),headless:true});
    try { await chat(browser); await longText(browser); await httpHeader(browser); await topology(browser); }
    finally { await browser.close(); }
    console.log('Studio responsive layout regressions passed (17 viewport checks, plus topology snapshots)');
})().catch(e=>{ console.error(e); process.exitCode=1; });
