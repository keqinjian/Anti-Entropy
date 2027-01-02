// Optional offline runtime regression. Run with Node.js, Playwright and local Chromium.
// Synthetic completions only: no engine, model, external request or system clipboard.
'use strict';
const assert = require('node:assert/strict');
const {join} = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

async function runtime(browser, viewport, check) {
    const page = await browser.newPage({viewport, reducedMotion:'reduce'});
    const errors = [], network = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.route(/^https?:/, route => { network.push(route.request().url()); return route.abort(); });
    page.setDefaultTimeout(8000);
    try {
        await page.goto(pathToFileURL(join(__dirname, '..', 'studio', 'index.html')).href + '?demo#runtime');
        await page.waitForFunction(() => !!nx.state && !!$('rt-send'));
        await page.evaluate(() => {
            const state = structuredClone(nx.state), fixture = {state, calls:[], copies:[], next:null};
            let seq = 0;
            fixture.finish = (reason = 'stop') => {
                const task = state.task;
                task.status = 'done';
                task.result.finish_reason = reason;
                state.requests = [];
                state.service.active = 0;
                state.recent.unshift({id:task.result.request_id, reason, input_tokens:100, cached_tokens:0,
                    output_tokens:30, reasoning_tokens:0, decode_tps:50});
            };
            nxDemo.request = async (endpoint, options) => {
                if (endpoint === 'state') return structuredClone(state);
                if (endpoint !== 'action') throw Error('Unexpected simulated runtime operation');
                const args = JSON.parse(options.body);
                fixture.calls.push(args);
                if (['load', 'stop', 'unload'].includes(args.action)) {
                    const id = 'task-' + (++seq);
                    state.task = {id, action:args.action, status:'done'};
                    return {task_id:id};
                }
                if (args.action !== 'chat' || !fixture.next) throw Error('Unexpected simulated chat');
                const {text, running} = fixture.next;
                fixture.next = null;
                const id = 'task-' + (++seq), request_id = 'req-' + seq;
                state.task = {id, action:'chat', status:'running', result:{request_id, text, first_answer_ms:30,
                    finish_reason:null, usage:{prompt_tokens:100, completion_tokens:30}}};
                state.requests = [{id:request_id,status:'running',input_tokens:100,cached_tokens:0,
                    prefilled_tokens:100,output_tokens:30,max_tokens:128,elapsed_ms:100,decode_tps:50}];
                state.service.active = 1;
                if (!running) fixture.finish();
                return {task_id:id};
            };
            // Verify the text passed by the real copy-button handler without accessing the OS clipboard.
            nx.copy = text => { fixture.copies.push(text); };
            window.rtFixture = fixture;
        });
        const find = selector => page.locator(selector), prompt = find('#rt-prompt');
        const turn = () => find('#rt-thread .turn').filter({has:find('.msg.user')}).last();
        const press = async node => { await node.focus(); await node.press('Enter'); };
        const submit = async (question, text, running = false) => {
            const count = await page.evaluate(() => rtFixture.calls.length);
            await page.evaluate(next => { rtFixture.next = next; }, {text, running});
            await prompt.fill(question);
            await prompt.press('Control+Enter');
            await page.waitForFunction(n => rtFixture.calls.length === n, count + 1);
            await page.waitForFunction(n => nx.state.task?.id === 'task-' + n, count + 1);
            if (running) await find('#rt-send-box [data-stop]').waitFor({state:'attached'});
            else await turn().locator('[data-copy-turn]').waitFor({state:'attached'});
        };
        const copy = async (button, expected) => {
            const count = await page.evaluate(() => rtFixture.copies.length);
            await press(button);
            assert.deepEqual(await page.evaluate(n => rtFixture.copies.slice(n), count), [expected]);
        };
        await check({page, find, turn, prompt, press, submit, copy});
        assert.deepEqual(errors, []);
        assert.deepEqual(network, []);
    } finally { await page.close(); }
}

async function inlineLiteral({turn, submit, copy}) {
    const text = '**outer `a **b**` tail** and `& <tag> &#42; **literal** 🌈`';
    await submit('Inline code', text);
    const body = turn().locator('.msg.bot .body');
    assert.deepEqual(await body.locator('p code').allTextContents(), ['a **b**', '& <tag> &#42; **literal** 🌈']);
    assert.equal(await body.locator('p > b > code').count(), 1);
    assert.equal(await body.locator('tag').count(), 0);
    await copy(turn().locator('[data-copy-turn]'), text);
}

async function fenceLiteral({turn, submit, copy}) {
    const first = 'start\n```literal\nlast 🌈';
    const second = 'first\n```\nsecond\n```literal\nlast';
    const text = '```text\n' + first + '\n```` \n\n````text\n' + second + '\n````\n\nAfter the fence.';
    await submit('Fenced code', text);
    assert.deepEqual(await turn().locator('.rt-code pre').allTextContents(), [first, second]);
    assert.match(await turn().locator('.msg.bot .body').innerText(), /After the fence/);
    for (const [i, expected] of [first, second].entries())
        await copy(turn().locator('[data-copy-code]').nth(i), expected);
    await copy(turn().locator('[data-copy-turn]'), text);
}

async function editDraft({page, find, turn, prompt, press, submit}) {
    await submit('Question', 'Reply');
    const draft = ('Line in unsent draft.\n').repeat(24) + 'End 🌈';
    await prompt.fill(draft);
    await prompt.press('Control+Home');
    await prompt.press('ArrowRight');
    await prompt.press('ArrowRight');
    await prompt.press('Shift+ArrowLeft');
    await prompt.press('Shift+ArrowLeft');
    const snapshot = () => prompt.evaluate(n => ({value:n.value, start:n.selectionStart,end:n.selectionEnd,
        direction:n.selectionDirection, scrollTop:n.scrollTop}));
    const before = await snapshot();
    assert.equal(before.value, draft);
    assert.equal(before.end - before.start, 2);
    await press(turn().locator('[data-retry-turn]'));
    assert.equal(await prompt.inputValue(), 'Question');
    await prompt.fill('discard edited question');
    await press(find('#rt-edit-cancel'));
    assert.deepEqual(await snapshot(), before);

    // Sending an edited turn must also restore the same unsent draft/selection.
    await press(turn().locator('[data-retry-turn]'));
    await page.evaluate(() => { rtFixture.next = {text:'Edited reply'}; });
    await prompt.fill('Edited question');
    await prompt.press('Control+Enter');
    await page.waitForFunction(() => nx.state.task?.id === 'task-2');
    await turn().locator('[data-copy-turn]').waitFor({state:'attached'});
    assert.deepEqual(await snapshot(), before);

    // Reloading the model while editing clears the old turn, but retains its saved draft.
    await press(turn().locator('[data-retry-turn]'));
    await prompt.fill('discard on model reload');
    await page.evaluate(async () => {
        rtFixture.state.service.incarnation++;
        rtFixture.state.task = null;
        await nx.sync();
    });
    await page.waitForFunction(() => nx.state.task === null);
    assert.equal(await find('#rt-thread .turn').count(), 0);
    assert.deepEqual(await snapshot(), before);
}

async function replayLock({page, find, turn, submit}) {
    await submit('First turn', 'Completed');
    const buttons = '#rt-thread [data-retry-turn], #rt-thread [data-regenerate], #rt-thread [data-continue]';
    const disabled = expected => find(buttons).evaluateAll((nodes, value) =>
        nodes.length > 0 && nodes.every(n => n.disabled === value), expected);
    assert.ok(await disabled(false), 'Completed turns allow replay when accepting requests');

    // The service may enter draining in another tab while this tab's chat completes.
    await submit('Pending turn', 'Second answer', true);
    assert.ok(await disabled(true), 'Existing replay controls lock while a request is active');
    const finishDraining = async reason => {
        await page.evaluate(async ending => {
            rtFixture.state.service.status = 'draining';
            rtFixture.finish(ending);
            await nx.sync();
        }, reason);
        await page.waitForFunction(() => nx.state.service.status === 'draining' && nx.state.task?.status === 'done');
        await turn().locator('[data-retry-turn]').waitFor({state:'attached'});
        assert.ok(await disabled(true), 'A completion rendered during draining inherits the existing lock');
        assert.ok(await find('#rt-send').isDisabled());
    };
    const resume = async () => {
        await page.evaluate(async () => { rtFixture.state.service.status = 'ok'; await nx.sync(); });
        await page.waitForFunction(() => nx.state.service.status === 'ok');
        assert.ok(await disabled(false), 'Resuming admission unlocks existing and newly rendered controls');
    };
    await finishDraining('stop');
    await resume();

    await submit('Truncated turn', 'Partial', true);
    await finishDraining('length');
    assert.ok(await turn().locator('[data-continue]').isDisabled());
    await resume();
    assert.ok(await turn().locator('[data-continue]').isEnabled());
}

async function inventoryLoad({page, find, press}) {
    const message = '设备清单已失效，请重新探测。';
    const load = find('[data-svc=load]'), stop = find('[data-svc=stop]');
    const setInventory = async issue => {
        await page.evaluate(async value => {
            if (value) rtFixture.state.capabilities.inventory_error = value;
            else delete rtFixture.state.capabilities.inventory_error;
            await nx.sync();
        }, issue);
        await page.waitForFunction(value => (nx.state.capabilities.inventory_error || '') === value, issue);
    };
    const calls = () => page.evaluate(() => rtFixture.calls.map(args => args.action));
    await page.evaluate(async () => {
        rtFixture.state.service.status = 'unloaded';
        rtFixture.state.service.incarnation = 'unloaded-fixture';
        rtFixture.state.service.model = null;
        rtFixture.state.service.restart_required = false;
        await nx.sync();
    });
    await load.waitFor({state:'attached'});
    await setInventory(message);
    assert.ok(await load.isDisabled());
    assert.ok(await stop.isEnabled());
    assert.match(await find('#rt-svc .rt-info').innerText(), /设备清单已失效/);
    assert.deepEqual(await calls(), []);

    await setInventory('');
    assert.ok(await load.isEnabled());
    await page.evaluate(() => nxDeploy.apply({...nx.state.config, context:nx.state.config.context / 2}));
    assert.equal(await page.evaluate(() => nxDeploy.clean(nx.state)), false);
    await press(load);
    assert.ok(await find('#nx-modal').evaluate(n => n.open));
    assert.match(await find('#nx-modal-title').innerText(), /重新装载原方案/);
    // A later inventory failure must invalidate an already open confirmation.
    await setInventory(message);
    await press(find('#nx-modal-actions .pri'));
    assert.deepEqual(await calls(), []);
    assert.match(await find('#nx-notice').innerText(), /设备清单已失效/);

    // Once the inventory is restored, the original confirmation still works.
    await setInventory('');
    await press(load);
    await press(find('#nx-modal-actions .pri'));
    await page.waitForFunction(() => rtFixture.calls.length === 1);
    assert.deepEqual(await calls(), ['load']);
    assert.equal(await page.evaluate(() => rtFixture.calls[0].incarnation), 'unloaded-fixture');

    // Existing process can still release resources even with stale inventory.
    await page.evaluate(async () => {
        rtFixture.state.service.status = 'ok';
        rtFixture.state.service.model = 'Fixture model';
        await nx.sync();
    });
    await setInventory(message);
    assert.ok(await stop.isEnabled());
    assert.ok(await find('[data-svc=unload]').isEnabled());
}

chromium.launch({executablePath:process.env.CHROME_PATH, args:['--disable-gpu']}).then(async browser => {
    const failures = [];
    try {
        for (const viewport of [{width:320,height:568}, {width:390,height:780}, {width:1440,height:900}]) {
            for (const check of [inlineLiteral, fenceLiteral, editDraft, replayLock, inventoryLoad]) {
                try {
                    await runtime(browser, viewport, check);
                    console.log(viewport.width, check.name, 'passed');
                } catch (error) {
                    failures.push(viewport.width + ' ' + check.name + ': ' + error.message);
                }
            }
        }
    } finally { await browser.close(); }
    assert.deepEqual(failures, []);
}).catch(error => { console.error(error); process.exitCode = 1; });
