// Optional real-browser UI test with simulated downloader responses.
// No model payload, API keys, native engine or external network is used.
'use strict';
const assert = require('node:assert/strict');
const {join} = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

async function check(browser, viewport) {
    const page = await browser.newPage({viewport, reducedMotion:'reduce'});
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.setDefaultTimeout(10000);
    await page.goto(pathToFileURL(join(__dirname,'..','studio','index.html')).href + '?demo#overview');
    await page.waitForFunction(() => !!nx.state);
    await page.evaluate(async () => {
        const GiB = 2**30, FLASH = nxOpt.FLASH, QWEN = nxOpt.QWEN;
        const q6 = {variant:'q6_k_xl', model_id:QWEN, label:'UD-Q6_K_XL', total:48*GiB,
            parent:'D:\\models', source:'huggingface', status:'idle',
            sources:{huggingface:'Hugging Face',modelscope:'ModelScope'}, revisions:{huggingface:'abc'}};
        const iq3 = {...q6,variant:'iq3_xxs',label:'UD-IQ3_XXS',total:26*GiB};
        const revision = '148a8d27f94a3965e3acaf9044b15b49356ae839';
        const repo = 'rSalone/Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g-GGUF';
        const flash = {variant:'flash_q8g_iq3_s',model_id:FLASH,label:'Q8G IQ3_S',total:83848431296,
            parent:'D:\\models',source:'huggingface',status:'idle',repository:repo,
            sources:{huggingface:'Hugging Face'},revisions:{huggingface:revision},
            model_url:'https://huggingface.co/'+repo+'/tree/'+revision,
            license_url:'https://huggingface.co/'+repo+'/blob/'+revision+'/LICENSE',license_name:'Qwen Community License 1.0'};
        const states = [q6,iq3,flash];
        window.flashUiCalls = [];
        const original = nxDemo.request;
        const download = () => ({...q6,variants:states});
        nxDemo.request = async (endpoint, options) => {
            if (endpoint === 'state') return {...await original(endpoint,options),download:download()};
            if (endpoint !== 'download') return original(endpoint,options);
            const args = JSON.parse(options.body);
            window.flashUiCalls.push(args);
            const item = states.find(d => d.variant === args.variant);
            if (args.mode === 'inspect') return {...item,folder:args.parent+'\\'+item.variant,
                required:item.total,free:args.parent.includes('spacious') ? 100*GiB : 10*GiB,
                readiness:{status:'ok',message:'仅为模拟容量预览'}};
            if (args.mode === 'start') {
                assertFixture(args.variant===flash.variant && args.source==='huggingface');
                item.status='running';item.parent=args.parent;
                return download();
            }
            throw Error('Unexpected simulated download mode');
        };
        function assertFixture(ok) { if(!ok) throw Error('wrong model/source'); }
        await nx.sync();
    });
    await page.waitForFunction(() => nx.state?.download?.variants?.length === 3);
    await page.evaluate(() => nxDownload.open(nxOpt.FLASH));
    assert.match(await page.locator('#dl-about').innerText(), /78\.09 GiB/);
    assert.match(await page.locator('#dl-license-note').innerText(), /Qwen Community License 1\.0/);
    assert.equal(await page.locator('#dl-source button').count(), 1);
    assert.equal(await page.locator('#dl-source [data-source=huggingface]').getAttribute('aria-pressed'),'true');
    assert.match(await page.locator('#dl-license-exact').getAttribute('href'), /148a8d27.*\/LICENSE$/);
    await page.locator('#dl-room').getByText('空间不足，请换目录。').waitFor();
    assert.ok(await page.locator('#dl-start').isDisabled());
    assert.equal(await page.evaluate(() => flashUiCalls.filter(x=>x.mode==='start').length),0);
    await page.locator('#dl-variants [data-variant=q6_k_xl]').click();
    assert.equal(await page.locator('#dl-source button').count(), 2);
    await page.locator('#dl-source [data-source=modelscope]').click();
    await page.locator('#dl-variants [data-variant=flash_q8g_iq3_s]').click();
    assert.equal(await page.locator('#dl-source button').count(), 1);
    await page.locator('#dl-parent').fill('D:\\spacious');
    await page.waitForFunction(() => !$('dl-start').disabled);
    assert.equal(await page.evaluate(() => flashUiCalls.filter(x=>x.mode==='start').length),0);
    await page.locator('#dl-start').click();
    await page.waitForFunction(() => flashUiCalls.some(x=>x.mode==='start'));
    assert.deepEqual(await page.evaluate(() => flashUiCalls.filter(x=>x.mode==='start')),
        [{mode:'start',parent:'D:\\spacious',source:'huggingface',variant:'flash_q8g_iq3_s'}]);
    assert.deepEqual(errors,[]);
    await page.close();
}

async function checkDeployment(browser) {
    const page = await browser.newPage({viewport:{width:1440,height:900},reducedMotion:'reduce'});
    page.setDefaultTimeout(10000);
    await page.goto(pathToFileURL(join(__dirname,'..','studio','index.html')).href+'?demo#overview');
    await page.waitForFunction(() => !!nx.state);
    const result = await page.evaluate(async () => {
        const initial = await nxDemo.request('state');
        const FLASH = nxOpt.FLASH;
        const cfg = {...nxLaunch.defaults(initial,'D:\\models\\flash','flash_q8g_iq3_s',FLASH),
            gpus:[{gpu:1,vram_mib:12000},{gpu:0,vram_mib:16000}],context:12288,max_tokens:1024};
        const state = {...initial, config:structuredClone(cfg),plan:null,task:null,
            models:{items:[{weights:cfg.weights,name:'Flash Next',ready:true,model_id:FLASH,variant:'flash_q8g_iq3_s'}]},
            service:{...initial.service,status:'stopped',config:null,plan:null,incarnation:null,port:null}};
        const calls = [];
        let plannedModel = FLASH, n = 0;
        nxDemo.request = async (endpoint, options) => {
            if (endpoint === 'state') return structuredClone(state);
            if (endpoint !== 'action') throw Error('Unexpected action');
            const data = JSON.parse(options.body);
            calls.push(data);
            let result;
            if(data.action === 'check_weights') result = {status:'ok',model_id:FLASH,variant:'flash_q8g_iq3_s'};
            else if(data.action === 'recommend') {
                // A bad candidate that drops the selected card must not be used.
                const bad = {...data.config,gpus:[data.config.gpus[0]]};
                const balanced = {...data.config,cores:4};
                result = {recommendations:[{ok:true,kind:'fast',title:'bad',config:bad},
                    {ok:true,kind:'balanced',title:'均衡',model_id:FLASH,config:balanced}]};
            } else if(data.action === 'plan') {
                state.config = structuredClone(data.config);
                state.plan = {...initial.plan,model_id:plannedModel,
                    stages:data.config.gpus.map((g,i)=>({gpu:g.gpu,begin:i*24,end:(i+1)*24,bytes:g.vram_mib*2**19})),
                    context_per_lane:data.config.context,parallel:1,kv_pool_tokens:0,matmul:'strict'};
                result = {config:state.config,plan:state.plan};
            } else throw Error('Unexpected start or mutation');
            state.task = {id:'flash-'+(++n),action:data.action,status:'done',result};
            return {task_id:state.task.id};
        };
        await nx.sync();
        nxDeploy.apply(null);
        await nxLaunch.run(cfg,{mode:'custom',preview:true});
        const first = {status:nxLaunch.status.message,error:nxLaunch.status.error,config:structuredClone(state.config)};
        plannedModel = nxOpt.QWEN;
        await nxLaunch.run(state.config,{mode:'custom',preview:true});
        const second = {message:nxLaunch.status.message,error:nxLaunch.status.error};
        plannedModel = undefined;
        await nxLaunch.run(state.config,{mode:'custom',preview:true});
        const third = {message:nxLaunch.status.message,error:nxLaunch.status.error};
        return {first, second, third, calls, expected:cfg};
    });
    assert.equal(result.first.error,false, result.first.status);
    assert.match(result.first.status,/预览通过/);
    assert.deepEqual(result.first.config.gpus,result.expected.gpus);
    assert.equal(result.first.config.context,result.expected.context);
    assert.equal(result.first.config.max_tokens,result.expected.max_tokens);
    assert.equal(result.first.config.parallel,1);
    for (const rejected of [result.second,result.third]) {
        assert.equal(rejected.error,true);
        assert.match(rejected.message,/模型不一致/);
    }
    assert.deepEqual(result.calls.map(x=>x.action),Array.from({length:3},()=>['check_weights','recommend','plan']).flat());
    await page.close();
}

chromium.launch({executablePath:process.env.CHROME_PATH,args:['--disable-gpu']}).then(async browser => {
    try {
        await check(browser,{width:1440,height:900});
        await check(browser,{width:390,height:844});
        await checkDeployment(browser);
        console.log('Flash browser fixtures passed: desktop/mobile downloader and custom deployment.');
    } finally { await browser.close(); }
}).catch(error => { console.error(error); process.exitCode=1; });
