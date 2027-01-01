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
        await find('#v-' + view).waitFor();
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
    await find('#dp-context').fill('16384');
    await go('overview');
    await click('#ng-skip');
    assert.equal(await find('[data-ov=start]').count(), 0);
    await go('runtime');
    assert.equal(await find('[data-rt-start]').count(), 0);
    await go('deploy');
    await click('#dp-undo');
    await go('overview');
    await find('[data-ov=start]').waitFor();
    await go('tuning');
    assert.doesNotMatch(await find('#tn-quick').innerText(), /undefined/);
    assert.deepEqual(errors, []);
}

chromium.launch({executablePath:process.env.CHROME_PATH, args:['--disable-gpu']}).then(async browser => {
    try { await check(browser); }
    finally { await browser.close(); }
}).catch(error => { console.error(error); process.exitCode = 1; });
