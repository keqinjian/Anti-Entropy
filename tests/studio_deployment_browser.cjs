// Optional actual-browser deployment contract tests using a local simulated host.
// CHROME_PATH=/path/to/chromium node tests/studio_deployment_browser.cjs
'use strict';
const assert = require('node:assert/strict');
const {join} = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

async function check(browser, width) {
    const page = await browser.newPage({viewport:{width,height:844},reducedMotion:'reduce'});
    const errors = [], requests = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.route(/^https?:\/\//, r => { requests.push(r.request().url()); return r.abort(); });
    await page.goto(pathToFileURL(join(__dirname,'..','studio','index.html')).href + '?demo#overview');
    await page.waitForFunction(() => !!nx.state);
    await page.evaluate(async () => {
        const s = structuredClone(nx.state);
        const bonsai = {name:'Bonsai',weights:'D:/models/bonsai.gguf',model_id:nxOpt.BONSAI,parts:1,total:1,ready:true};
        s.models = {...s.models,items:[bonsai]};
        s.config.kv_pool_tokens = 32768;
        s.config.context = 16384;
        s.config.max_tokens = 2048;
        s.config.parallel = 2;
        s.plan = {...s.plan,model_id:nxOpt.QWEN,variant:'q6_k_xl',context_per_lane:16384,parallel:2,kv_pool_tokens:32768};
        s.capabilities.variant = 'q6_k_xl';
        s.service.status = 'stopped';
        window.fixture = {s,calls:[],bonsai};
        nxDemo.request = async (endpoint, options) => {
            if (endpoint === 'state') return structuredClone(fixture.s);
            if (endpoint !== 'action') throw Error('unexpected endpoint '+endpoint);
            const action = JSON.parse(options.body);
            fixture.calls.push(action);
            fixture.s.task = {id:'mock',action:action.action,status:'error',message:'test captures requests only'};
            return {task_id:'mock'};
        };
        await nx.sync();
        nxQuick.show('pro');
    });
    // Both the native and GUI model limits use the same inclusive ceiling.
    const ctx = page.locator('#dp-context');
    await page.locator('#dp-adv').evaluate(el=>el.open=true);
    await page.locator('#dp-kv_pool_tokens').fill('0');
    await ctx.fill('262145');
    await ctx.press('Tab');
    assert.equal(await ctx.evaluate(n => n.validity.rangeOverflow),true);
    assert.equal(await page.locator('#dp-quote').isDisabled(),true);
    await ctx.press('Control+Enter');
    assert.equal(await page.evaluate(() => fixture.calls.length),0);
    await ctx.fill('262144');
    await ctx.press('Tab');
    assert.equal(await page.locator('#dp-quote').isDisabled(),false);
    await page.locator('#dp-undo').click();

    // Switching to Bonsai must not silently change budgets. Its single-GPU
    // and independent-history constraints are resolved by explicit edits.
    await page.evaluate(() => nxDeploy.picked(fixture.bonsai.weights));
    const reason = page.locator('#dp-plan .plan-state').first();
    assert.match(await reason.innerText(), /Bonsai.*一张显卡/);
    assert.equal(await page.locator('#dp-quote').isDisabled(),true);
    assert.deepEqual(await page.evaluate(()=>nxDeploy.base(nx.state).gpus), await page.evaluate(()=>fixture.s.config.gpus));
    await page.locator('#dp-grant-1').uncheck();
    assert.match(await reason.innerText(), /Bonsai.*共享 KV 池/);
    assert.equal(await page.locator('#dp-quote').isDisabled(),true);
    await page.locator('#dp-adv').evaluate(el=>el.open=true);
    await page.locator('#dp-kv_pool_tokens').fill('0');
    assert.equal(await page.locator('#dp-quote').isDisabled(),false); // Bonsai supports independent parallel lanes
    assert.equal(await page.evaluate(() => nxDeploy.base(nx.state).parallel),2);
    await page.locator('#dp-undo').click();

    // The backend retains physical grants after a failed inventory and clears
    // the plan. The UI must prevent new work, while leaving re-probe available.
    const saved = await page.evaluate(() => nxDeploy.base(nx.state));
    await page.evaluate(async () => {
        fixture.s.capabilities.inventory_error = '显卡探测失败，保留上次的设备和预算。请重新探测。';
        fixture.previousPlan = structuredClone(fixture.s.plan);
        fixture.s.plan = null;
        await nx.sync();
    });
    assert.match(await reason.innerText(), /显卡探测失败/);
    for (const id of ['dp-quote','dp-start','dp-recommend','dp-calibrate']) {
        assert.equal(await page.locator('#'+id).isDisabled(),true,id);
    }
    assert.equal(await page.locator('#dp-probe').isDisabled(),false);
    assert.deepEqual(await page.evaluate(() => nxDeploy.base(nx.state)), saved);
    assert.equal(await page.evaluate(() => nxDeploy.current(nx.state)),false);
    assert.equal(await page.evaluate(() => nxDeploy.current({...nx.state,plan:fixture.previousPlan})),false);
    await ctx.press('Control+Enter');
    await page.evaluate(() => nxDeploy.preview(nx.state.config)); // tuning handoff path
    await page.evaluate(() => nxQuick.show('auto'));
    assert.equal(await page.locator('#nq-launch').isDisabled(),true);
    assert.equal(await page.locator('#nq-preview').isDisabled(),true);
    assert.match(await page.locator('#nx-quick').innerText(), /上次探测 · 预计选卡/);
    await page.evaluate(() => {location.hash='overview'});
    await page.locator('#ov-probe').waitFor({state:'visible'});
    assert.match(await page.locator('#ov-filter').innerText(), /上次探测/);
    assert.equal(await page.locator('#ov-probe').isDisabled(),false);
    assert.equal(await page.locator('#nq-launch').isDisabled(),true);
    assert.equal(await page.locator('#nq-preview').isDisabled(),true);
    await page.evaluate(() => nxLaunch.run(nx.state.config,{mode:'custom',preview:true}));
    await page.evaluate(() => {location.hash='tuning'});
    await page.locator('#v-tuning').waitFor({state:'visible'});
    assert.match(await page.locator('#v-tuning').innerText(), /显卡探测失败/);
    assert.equal(await page.locator('#tn-calibrate').isDisabled(),true);
    assert.equal(await page.evaluate(() => fixture.calls.length),0);

    // An inventory problem must not prevent the operator from releasing an
    // existing service's resources.
    await page.evaluate(async () => {
        fixture.previousService = structuredClone(fixture.s.service);
        Object.assign(fixture.s.service,{status:'ok',config:fixture.s.config,plan:fixture.previousPlan,port:18080,incarnation:17,active:0,queued:0});
        fixture.s.requests = [];
        await nx.sync();
        location.hash='runtime';
    });
    await page.locator('#v-runtime').waitFor({state:'visible'});
    assert.equal(await page.locator('[data-svc="stop"]').isDisabled(),false);
    assert.equal(await page.locator('[data-svc="unload"]').isDisabled(),false);
    await page.evaluate(async () => {
        fixture.s.service = fixture.previousService;
        await nx.sync();
    });

    // Only a successful re-probe restores action eligibility; a fresh native
    // preview is still mandatory before startup.
    await page.evaluate(async () => {
        delete fixture.s.capabilities.inventory_error;
        await nx.sync();
        nxQuick.show('pro');
    });
    await page.locator('#dp-quote').waitFor({state:'visible'});
    assert.equal(await page.locator('#dp-quote').isDisabled(),false);
    assert.equal(await page.locator('#dp-start').isDisabled(),true);
    assert.deepEqual(await page.evaluate(() => nxDeploy.base(nx.state)),saved);

    // The deployment reload path, like the runtime button, must bind the
    // request to the observed service instance. The fake backend only records it.
    await page.evaluate(async () => {
        fixture.s.plan = fixture.previousPlan;
        Object.assign(fixture.s.service,{status:'unloaded',config:structuredClone(fixture.s.config),
            plan:fixture.s.plan,port:18080,incarnation:19,restart_required:false,active:0,queued:0});
        fixture.s.requests = [];
        await nx.sync();
        nxDeploy.apply(null);
        await nxLaunch.start();
    });
    assert.deepEqual(await page.evaluate(() => fixture.calls), [{action:'load',incarnation:19}]);
    assert.deepEqual(errors,[]);
    assert.deepEqual(requests,[]);
    await page.close();
}

// Real reloads against an intercepted Studio HTTP origin to exercise browser
// sessionStorage in normal (non-demo) mode without a server or network.
async function checkDraftRestore(browser) {
    const page = await browser.newPage({viewport:{width:390,height:844},reducedMotion:'reduce'});
    const errors = [];
    page.on('pageerror', e=>errors.push(e.message));
    await page.route(/^https?:\/\//, r => r.abort());
    await page.goto(pathToFileURL(join(__dirname,'..','studio','index.html')).href + '?demo#overview');
    await page.waitForFunction(() => !!nx.state);
    const s = await page.evaluate(() => structuredClone(nx.state));
    s.devices.forEach(d => d.identity = 'fixture-'+d.gpu);
    s.config.context = 32768;
    s.config.max_tokens = 8192;
    s.config.kv_pool_tokens = 0;
    s.plan = null;
    Object.assign(s.service,{status:'stopped',config:null,plan:null});
    const origin = 'http://studio.test';
    const checks = [];
    await page.route(origin+'/**', async route => {
        const url = new URL(route.request().url());
        if (url.pathname === '/api/studio/v1/state') return route.fulfill({json:s});
        if (url.pathname === '/api/studio/v1/action') {
            const action = route.request().postDataJSON();
            checks.push(action);
            const id = 'check-'+checks.length;
            const result = checks.length === 1 ? {status:'error',message:'fixture: 缺少分片'} :
                {status:'ok',model_id:'qwen4-35b-a3b',variant:'q6_k_xl'};
            s.task = {id,action:action.action,status:'done',message:'OK',result};
            return route.fulfill({json:{task_id:id}});
        }
        if (url.pathname === '/index.html' || /^\/[\w-]+\.(?:js|css)$/.test(url.pathname))
            return route.fulfill({path:join(__dirname,'..','studio',url.pathname.slice(1))});
        return route.abort();
    });
    await page.goto(origin+'/index.html#deploy');
    await page.waitForFunction(() => !!nx.state && !nxDemo.active);
    await page.evaluate(() => nxQuick.show('pro'));
    const context = page.locator('#dp-context');
    await context.fill('65536');
    await context.press('Tab');
    const slot = 'ae.studio.draft.1';
    const initial = await page.evaluate(slot => JSON.parse(sessionStorage.getItem(slot)),slot);
    assert.equal(initial.draft.context,65536);
    const healthyKey = await page.evaluate(()=>nxDeploy.setupKey(nx.state));

    // A transient failed probe preserves physical IDs and grants. Reload while
    // failed must restore the user's edits without authorizing hardware work.
    s.capabilities.inventory_error = '显卡探测失败，保留上次的设备和预算。请重新探测。';
    await page.reload();
    await page.waitForFunction(() => !!nx.state?.capabilities.inventory_error);
    assert.equal(await context.inputValue(),'65536');
    assert.equal(await page.locator('#dp-quote').isDisabled(),true);
    assert.notEqual(await page.evaluate(()=>nxDeploy.setupKey(nx.state)),healthyKey);
    assert.deepEqual(await page.evaluate(slot=>JSON.parse(sessionStorage.getItem(slot)),slot),initial);

    // Weights checking is independent of CUDA probing. It is permitted by the
    // backend before the stale-inventory guard and must work during the guide.
    await page.evaluate(()=> {location.hash='overview'});
    await page.locator('#nx-guide [data-go="weights"]').click();
    const check = page.locator('#ng-actions [data-go="check"]');
    assert.equal(await check.isDisabled(),false);
    await check.click();
    await page.waitForFunction(()=> document.querySelector('#ng-actions [role="status"]')?.textContent.includes('缺少分片'));
    assert.equal(await check.isDisabled(),false);
    await check.click();
    await page.locator('#ng-actions [data-go="budget"]').waitFor({state:'visible'});
    assert.equal(await page.locator('#ng-actions [data-go="budget"]').isDisabled(),true);
    assert.match(await page.locator('#ng-actions [role="status"]').innerText(), /显卡探测失败/);
    assert.deepEqual(checks,Array.from({length:2},()=>({action:'check_weights',weights:s.config.weights})));
    s.task = null;

    // Recover with precisely the same devices, then reload again.
    delete s.capabilities.inventory_error;
    await page.reload();
    await page.waitForFunction(() => !!nx.state && !nx.state.capabilities.inventory_error);
    assert.equal(await context.inputValue(),'65536');
    assert.equal(await page.locator('#dp-quote').isDisabled(),false);
    assert.equal(await page.evaluate(()=>nxDeploy.setupKey(nx.state)),healthyKey);

    // Replacing the selected physical device in its existing slot is not a
    // failed probe. The backend clears the old grant group; the UI must not
    // restore that now-invalid saved draft onto the new card.
    s.devices[0].identity = 'replacement';
    s.config.gpus = [];
    await page.reload();
    await page.waitForFunction(() => !!nx.state && nx.state.devices[0].identity==='replacement');
    assert.deepEqual(await page.evaluate(()=>nxDeploy.base(nx.state).gpus),[]);
    assert.equal(await page.evaluate(()=>nxDeploy.base(nx.state).context),32768);
    assert.equal(await page.evaluate(slot=>sessionStorage.getItem(slot),slot),null);
    assert.deepEqual(errors,[]);
    await page.close();
}

chromium.launch({executablePath:process.env.CHROME_PATH,args:['--disable-gpu','--no-sandbox']}).then(async browser => {
    try {
        for (const width of [320,390,1440]) await check(browser,width);
        await checkDraftRestore(browser);
        console.log('Studio deployment browser contracts passed (320/390/1440).');
    } finally { await browser.close(); }
}).catch(error=>{ console.error(error); process.exitCode=1; });
