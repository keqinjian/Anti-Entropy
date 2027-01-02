// Optional offline smoke test. Run with Node.js + Playwright and a local Chromium.
'use strict';
const assert = require('node:assert/strict');
const {join} = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

async function check(browser) {
    const page = await browser.newPage({reducedMotion:'reduce', viewport:{width:375, height:780}});
    page.setDefaultTimeout(8000);
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    const find = selector => page.locator(selector);
    const click = selector => find(selector).click();
    const go = async view => {
        await click(`#nx-nav a[href="#${view}"]`);
        await find('#v-' + view + ':not([hidden])').waitFor({state:'attached'});
    };
    const entry = pathToFileURL(join(__dirname, '..', 'studio', 'index.html'));
    await page.goto(entry.href + '?demo#runtime');
    await click('#rt-api');
    assert.match(await find('#api-client').innerText(), /OpenAI Chat Completions/);
    assert.equal(await find('#api-client [data-key-action]').count(), 0);
    await click('[data-guide="1"]');
    const mapping = await find('#api-client [aria-label="复制 YAML 字段"]').getAttribute('data-copy');
    assert.deepEqual(JSON.parse(mapping.slice('reasoningEfforts: '.length)), {off:'off', low:'low', high:'high', xhigh:'xhigh'});
    assert.ok(await find('#api-client').evaluate(n => n.scrollWidth <= n.clientWidth));
    await click('[data-guide="2"]');
    assert.match(await find('.api-receipt').innerText(), /等待新请求/);
    await click('#nx-modal-close');
    await click('#rt-sampling');
    const temp = find('#rt-sampling-form [name=temperature]');
    await temp.fill('0.65');
    await temp.press('Enter');
    assert.match(await find('#rt-sampling-label').innerText(), /0\.65/);
    await click('#rt-doc');
    await find('#rt-doc-text').fill('discarded');
    await click('#nx-modal-close');
    await click('#rt-doc');
    assert.equal(await find('#rt-doc-text').inputValue(), '');
    await click('#nx-modal-close');

    await find('#rt-format').selectOption('json_array');
    await find('#rt-prompt').fill('Return a JSON array.');
    await click('#rt-send');
    await find('#rt-thread [data-copy-turn]').waitFor();
    assert.ok(Array.isArray(JSON.parse(await find('#rt-thread pre').textContent())));
    await click('#rt-new');
    assert.ok(await find('#rt-new').isDisabled());
    await go('overview');
    for (let i = 0; i < 2; ++i) {
        await find('#ov-recent tbody button').first().click();
        await click('#nx-modal [data-xray]');
        await find('#xr-older').waitFor();
        await click('#nx-modal-close');
    }

    await go('runtime');
    await click('[data-svc=stop]');
    await click('#nx-modal-actions .dan');
    await find('[data-rt-start]').waitFor();
    await click('#rt-standby [data-api-open]');
    assert.equal(await find('#api-connection [data-copy]').count(), 0);
    await click('#nx-modal-close');
    await go('deploy');
    await find('#nq-start').waitFor();
    await click('#nq-library');
    await find('#ml-search').fill('Qwen4');
    await click('[data-ml-pick]');
    await click('#nq-custom');
    await find('#dp-context').fill('16384');
    await find('#nq-launch').waitFor();
    await click('#nx-quick [data-mode=pro]');
    assert.equal(await find('#dp-context').inputValue(), '16384');
    // Rebuilding a device row must populate the refocused input, even after a memory change.
    const grant = find('#dp-vram-0'), limit = await grant.inputValue();
    await grant.focus();
    await page.evaluate(() => {
        const s = structuredClone(nx.state);
        s.devices[0].free_bytes -= 2**30;
        nxDeploy.render(s);
    });
    assert.equal(await grant.inputValue(), limit);
    await grant.fill('');
    assert.equal(await page.evaluate(() => nxDeploy.base(nx.state).gpus[0].vram_mib), null);
    await grant.fill(limit);
    await go('overview');
    const popup = page.waitForEvent('popup');
    await click('#nx-guide a[href*="lesson"]');
    const tutorial = await popup;
    tutorial.setDefaultTimeout(6000);
    tutorial.on('pageerror', e => errors.push(e.message));
    const next = '[data-lesson=next]';
    for (const selector of ['[data-pick=file]', '[data-go=check]', '#dp-grant-0', next, '[data-go=budget]',
                            '[data-preset="0"]', '[data-go=preview]', next]) {
        await tutorial.locator(selector).click();
    }
    await tutorial.locator('#ng-actions [data-go=start]').waitFor();
    assert.equal(await tutorial.locator('#dp-max_tokens').inputValue(), '4096');
    await tutorial.keyboard.press('Escape');
    await tutorial.waitForURL(url => !url.search && url.hash === '#overview');
    assert.equal(await tutorial.evaluate(() => nxDemo.active), false);
    assert.ok(await tutorial.locator('#nx-lesson').isHidden());
    await tutorial.close();
    await click('#ng-skip');
    assert.equal(await find('#nq-start').count(), 0);
    await go('runtime');
    assert.equal(await find('[data-rt-start]').count(), 0);
    await go('deploy');
    await click('#dp-undo');
    await go('overview');
    await find('#nq-start').waitFor();
    await go('tuning');
    assert.doesNotMatch(await find('#tn-quick').innerText(), /undefined/);
    // A completed task discovered after reconnection must not resume the previous action chain.
    const actions = await page.evaluate(async () => {
        const {request} = nxDemo, s = nx.state, results = [];
        const task = {id:'interrupted', action:'calibrate', status:'done', events:[]};
        try {
            nxDemo.request = async endpoint => {
                if (endpoint === 'action') return {task_id:task.id};
                throw TypeError('offline');
            };
            await nx.act(task.action, {config:s.config}, t => results.push(t.status));
            nxDemo.request = async () => ({...s, task});
            await nx.sync();
            return results;
        } finally {
            nxDemo.request = request;
            await nx.sync();
        }
    });
    assert.deepEqual(actions, ['error']);
    await go('archive');
    const flow = await page.evaluate(() => JSON.stringify(observedFlow));
    await find('#ar-file').setInputFiles({name:'flow.json', mimeType:'application/json', buffer:Buffer.from(flow)});
    await click('#ar-clear');
    assert.equal(await find('#ar-clear').count(), 0);

    // An ordinal-only change must preserve the budget. A replacement at the same slot must not.
    const grants = await page.evaluate(() => {
        const state = structuredClone(nx.state);
        state.devices.forEach(d => d.identity = 'card-' + d.gpu);
        nxDeploy.observe(state);
        nxDeploy.apply({...state.config, gpus:[{gpu:0,vram_mib:12345}]});
        state.devices = state.devices.map(d => ({...d, gpu:1-d.gpu}));
        nxDeploy.observe(state);
        const moved = nxDeploy.base(state).gpus;
        state.devices = state.devices.map(d => ({...d, identity:'replacement-' + d.gpu}));
        nxDeploy.observe(state);
        return [moved, nxDeploy.base(state).gpus];
    });
    assert.deepEqual(grants, [[{gpu:1,vram_mib:12345}], []]);
    assert.deepEqual(errors, []);
}

chromium.launch({executablePath:process.env.CHROME_PATH, args:['--disable-gpu']}).then(async browser => {
    try { await check(browser); }
    finally { await browser.close(); }
}).catch(error => { console.error(error); process.exitCode = 1; });
