// Optional real-browser UI regression (no GPU, weights or external requests).
// CHROME_PATH=/path/to/chromium node tests/studio_download_ui.cjs
'use strict';
const assert = require('node:assert/strict');
const {join} = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

async function check(browser, viewport) {
    const page = await browser.newPage({viewport,reducedMotion:'reduce'});
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.setDefaultTimeout(10000);
    await page.goto(pathToFileURL(join(__dirname,'..','studio','index.html')).href+'?demo#overview');
    await page.waitForFunction(() => !!nx.state);
    await page.evaluate(async () => {
        const original = nxDemo.request;
        const GiB = 2**30, MiB = 2**20, P = 'D:\\models';
        const q6 = {variant:'q6_k_xl',model_id:nxOpt.QWEN,label:'UD-Q6_K_XL',status:'idle',total:48*GiB,
            parent:P, source:'auto', sources:{auto:'自动测速',huggingface:'Hugging Face',modelscope:'ModelScope'},
            revisions:{huggingface:'fixed-rev'}};
        const flash = {...q6,variant:'flash_q8g_iq3_s',model_id:nxOpt.FLASH,
            label:'Q8G IQ3_S',total:78*GiB,source:'huggingface',sources:{huggingface:'Hugging Face'}};
        const custom = {status:'idle',parent:P};
        let incarnation = 0;
        const hf = {revision:'1'.repeat(40),files:[
            {path:'Q4/model-00001-of-00002.gguf',size:2*GiB,sha256:'a'.repeat(64)},
            {path:'Q4/model-00002-of-00002.gguf',size:2*GiB,sha256:'b'.repeat(64)},
            {path:'Q8.gguf',size:8*GiB,sha256:'c'.repeat(64)},
            {path:'config.json',size:600,algorithm:'git-sha1',digest:'d'.repeat(40)},
            {path:'no-hash.gguf',size:200},
        ]};
        const ms = {revision:'2'.repeat(40),files:hf.files.slice(0,4).map(f=>structuredClone(f))};
        ms.files[2].sha256='e'.repeat(64);
        ms.files[3]={path:'config.json',size:600,sha256:'f'.repeat(64)};
        const snapshot = () => ({...q6,variants:[{...q6},{...flash}],custom:{...custom}});
        window.dlCalls=[];
        window.dlState={fixed:q6,custom};
        window.dlOffline=false;
        nxDemo.request = async (endpoint, options) => {
            if (endpoint==='state') {
                if (dlOffline) throw Error('fixture disconnected');
                const data = {...await original(endpoint,options),download:snapshot()};
                if (window.dlHardware) {
                    const h=window.dlHardware;
                    data.devices=h.devices.map((d,i)=>({...data.devices[i%data.devices.length],...d}));
                    data.host={...data.host,...h.host};
                    data.config={...data.config,...h.config};
                }
                if (window.dlHoldState) {
                    window.dlHoldState = false;
                    window.dlStaleReturned = false;
                    await new Promise(resolve=>{window.dlReleaseState=resolve;});
                    window.dlStaleReturned = true;
                }
                return data;
            }
            if (endpoint!=='download') return original(endpoint,options);
            const data = JSON.parse(options.body);
            dlCalls.push(data);
            if (data.kind!=='custom') {
                if (data.mode==='inspect') {
                    if (data.variant===flash.variant) return {...flash,folder:data.parent+'\\flash',required:flash.total,
                        free:100*GiB,readiness:{message:'Flash 预览提示：请先核对原生预算。'}};
                    const required=data.parent.includes('existing') && !window.dlFixedMissing ? 0 : 20*GiB;
                    if (data.parent.includes('slow')) await new Promise(resolve=>setTimeout(resolve,700));
                    return {...q6,folder:data.parent+'\\q6',total:q6.total,required,free:50*GiB};
                }
                if (data.mode==='verify' && (window.dlVerifyFailure || data.parent.includes('existing'))) {
                    const failure=window.dlVerifyFailure;
                    window.dlVerifyFailure=null;
                    window.dlFixedMissing=true;
                    Object.assign(q6,{status:'error',error:'文件缺失，请继续下载。',done:0,parent:data.parent,folder:data.parent+'\\q6'});
                    if(failure==='throw') throw Error('fixture POST failure');
                    if(failure==='timeout') throw new DOMException('fixture POST timeout','TimeoutError');
                    return snapshot();
                }
                if (data.mode==='start' || data.mode==='verify') {
                    Object.assign(q6,{status:'running',done:GiB,parent:data.parent,folder:data.parent+'\\q6',source:data.source,
                        active_source:'modelscope',phase_kind:'download',phase:'下载并校验 · 1/2',
                        file_name:'q6.gguf',file_index:1,file_count:2,file_done:GiB,file_total:24*GiB,
                        network_bytes_s:55*MiB,bytes_s:55*MiB,eta_seconds:600,
                        probes:[{source:'huggingface',status:'ok',bytes_s:20*MiB},{source:'modelscope',status:'ok',bytes_s:55*MiB}]});
                    return snapshot();
                }
                if (data.mode==='pause') { q6.status='paused';return snapshot(); }
            } else {
                if (data.mode==='search') return {results:[{repo:'org/Model'}]};
                if (data.mode==='lookup') {
                    if (data.repo==='org/Big') {
                        const files = Array.from({length:1025},(_,i)=>({path:'file-'+i+'.gguf',size:1,sha256:'a'.repeat(64)}));
                        return {lookup_id:'big-token',repo:'org/Big',sources:{huggingface:{revision:hf.revision,files}}};
                    }
                    return {lookup_id:'fixture-token',repo:'org/Model',sources:{huggingface:hf,modelscope:ms}};
                }
                if (data.mode==='inspect') {
                    assertFixture(data.lookup_id==='fixture-token');
                    // Wrong/different results cannot reach the transfer.
                    assertFixture(data.source!=='auto' || data.paths.every(p=>p.startsWith('Q4/')));
                    if (data.source==='auto' && window.dlRejectAutoPreview)
                        return {comparison:{status:'different',reason:'fixture comparison mismatch'},files:[]};
                    if (data.parent.includes('slow')) await new Promise(resolve=>setTimeout(resolve,700));
                    const total=data.paths.reduce((n,p)=>n+(hf.files.find(f=>f.path===p)?.size||0),0);
                    return {folder:data.parent+'\\org\\Model',total,required:data.parent.includes('existing') && !window.dlCustomMissing ? 0 : total,
                        free:data.parent.includes('full') ? 1 : 20*GiB,
                        comparison:{status:data.source==='auto'?'equal':'different'}};
                }
                if (data.mode==='verify_selection') {
                    assertFixture(data.lookup_id==='fixture-token' && data.source==='modelscope' && data.parent.includes('existing'));
                    window.dlCustomMissing=true;
                    throw Error('有文件缺失，请继续下载。');
                }
                if (data.mode==='start') {
                    assertFixture(data.lookup_id==='fixture-token' && data.source==='modelscope');
                    Object.assign(custom,{status:'running',job_id:'fixture-'+(++incarnation),repo:'org/Model',folder:data.parent+'\\org\\Model',parent:data.parent,
                        total:8*GiB,done:8*GiB,files:data.paths,source:data.source,
                        active_source:'modelscope',phase_kind:'verify',phase:'校验本地数据 · 1/1',
                        file_name:'Q8.gguf',file_index:1,file_count:1,file_done:8*GiB,file_total:8*GiB,
                        file_hashed:GiB,file_verified:0,network_bytes_s:0,verify_bytes_s:100*MiB});
                    return {...custom};
                }
                if(data.mode==='pause'){
                    assertFixture(data.job_id===custom.job_id);
                    custom.status='paused';return {...custom};
                }
                if(data.mode==='resume' || data.mode==='verify'){
                    assertFixture(data.job_id===custom.job_id);
                    const ready = data.mode==='verify' && custom.status==='ready';
                    custom.job_id='fixture-'+(++incarnation);
                    custom.status='running';custom.phase_kind=ready?'verify':'retry';custom.phase=ready?'重新校验':'正在恢复';
                    if(ready) { custom.file_hashed=0;custom.file_verified=0; }
                    else { custom.retry_reason='连接中断';custom.retry_in_seconds=2;custom.attempt=1;custom.max_attempts=3; }
                    return {...custom};
                }
            }
            throw Error('unexpected download mode');
        };
        const assertFixture = ok=>{if(!ok)throw Error('bad fixture request');};
        await nx.sync();
    });
    await page.waitForFunction(() => !!nx.state?.download?.custom);
    // The model library's downloader remains a usable entry point only while
    // the management service is connected.
    await page.evaluate(() => nxModels.open());
    assert.ok(await page.locator('#ml-download').isEnabled());
    await page.evaluate(async()=>{window.dlOffline=true;await nx.sync();});
    await page.waitForFunction(()=>!nx.state);
    assert.ok(await page.locator('#ml-download').isDisabled());
    await page.evaluate(async()=>{window.dlOffline=false;await nx.sync();});
    await page.waitForFunction(()=>!!nx.state && !$('ml-download').disabled);
    await page.locator('#ml-download').click();

    // Device notes must follow the selected model and live budget, not the
    // variant which happened to be selected when the modal was created.
    await page.evaluate(async()=>{
        const G=2**30;
        window.dlHardware={
            devices:[
                {gpu:0,identity:'fixture-qwen',name:'NVIDIA Qwen-only 64',sm:75,vram_bytes:64*G,free_bytes:60*G,
                    capabilities:{qwen_boost:'staged',flash_boost:null,prefill_helpers:[]}},
                {gpu:1,identity:'fixture-flash',name:'NVIDIA Flash primary 24',sm:89,vram_bytes:24*G,free_bytes:20*G,
                    capabilities:{qwen_boost:'guarded',flash_boost:'primary',prefill_helpers:[]}},
            ],
            host:{available_bytes:64*G,ram_bytes:96*G},
            config:{gpus:[{gpu:0,vram_mib:48*1024},{gpu:1,vram_mib:18*1024}],reserve_mib:1024,ram_mib:32*1024}
        };
        await nx.sync();
    });
    await page.waitForFunction(()=>nx.state?.devices?.[0]?.identity==='fixture-qwen');
    await page.locator('#dl-hardware-metrics').getByText(/Qwen-only 64/).waitFor();
    assert.match(await page.locator('#dl-hardware-metrics .metrics').innerText(),/48\.00/);
    await page.locator('[data-variant=flash_q8g_iq3_s]').click();
    await page.locator('#dl-hardware-metrics').getByText(/Flash primary 24/).waitFor();
    assert.doesNotMatch(await page.locator('#dl-hardware-metrics').innerText(),/Qwen-only/);
    assert.match(await page.locator('#dl-hardware-metrics .metrics').innerText(),/18\.00/);
    await page.locator('#dl-hint').getByText(/Flash 预览提示/).waitFor();
    await page.evaluate(async()=>{
        dlHardware.devices[1].free_bytes=8*2**30;
        dlHardware.host.available_bytes=10*2**30;
        await nx.sync();
    });
    await page.waitForFunction(()=>$('dl-hardware-metrics').innerText.includes('7.00') && $('dl-hardware-metrics').innerText.includes('10.00'));
    assert.doesNotMatch(await page.locator('#dl-hint').innerText(),/Flash 预览提示/);
    await page.evaluate(async()=>{
        dlHardware.devices[1].capabilities.flash_boost=null;
        dlHardware.host.available_bytes=null;
        dlHardware.host.ram_bytes=null;
        await nx.sync();
    });
    await page.waitForFunction(()=>$('dl-hint').innerText.includes('所选显卡缺少'));
    assert.doesNotMatch(await page.locator('#dl-hardware-metrics').innerText(),/Qwen-only|Flash primary|GiB/);
    await page.evaluate(async()=>{
        dlHardware.devices[1].capabilities.flash_boost='primary';
        dlHardware.devices[1].vram_bytes=null;
        dlHardware.devices[1].free_bytes=null;
        await nx.sync();
    });
    await page.waitForFunction(()=>$('dl-hint').innerText.includes('显存容量或预算待核对'));
    assert.doesNotMatch(await page.locator('#dl-hardware-metrics .metrics').innerText(),/GiB/);
    // Restore the ordinary fixture before exercising actual download controls.
    await page.evaluate(async()=>{window.dlHardware=null;await nx.sync();});
    await page.locator('[data-variant=q6_k_xl]').click();
    // Recommended downloads: default auto source, measured source and network ETA;
    // no false speed during verify; inspect the retained bytes on pause.
    assert.equal(await page.locator('[data-source=auto]').getAttribute('aria-pressed'),'true');
    await page.locator('[data-source=modelscope]').press('Enter');
    assert.equal(await page.evaluate(()=>document.activeElement?.matches('[data-source=modelscope]')),true);
    await page.locator('[data-source=auto]').press('Space');
    assert.equal(await page.evaluate(()=>document.activeElement?.matches('[data-source=auto]')),true);
    await page.waitForFunction(() => !$('dl-start').disabled);
    await page.locator('#dl-start').press('Enter');
    await page.locator('#dl-status').getByText('预计剩余 10 分钟').waitFor();
    await page.waitForFunction(()=>document.activeElement.id==='dl-status');
    assert.match(await page.locator('#dl-status').innerText(), /当前来源：ModelScope/);
    assert.match(await page.locator('#dl-status').innerText(), /55\.0 MiB\/s/);
    assert.match(await page.locator('#dl-status').innerText(), /q6\.gguf/);
    await page.locator('#dl-pause').press('Space');
    await page.locator('#dl-status').getByText(/本地已保留/).waitFor();
    assert.equal(await page.evaluate(()=>document.activeElement.id),'dl-status');
    assert.match(await page.locator('#dl-status').innerText(), /28\.00 GiB/);
    // The normal ready path still offers deployment, and allows explicit re-verification.
    await page.evaluate(async()=>{dlState.fixed.status='ready';dlState.fixed.done=dlState.fixed.total;await nx.sync();});
    await page.locator('#dl-use').waitFor();
    assert.ok(await page.locator('#dl-reverify').isEnabled());
    await page.locator('#dl-reverify').click();
    await page.locator('#dl-pause').waitFor();
    assert.deepEqual(await page.evaluate(()=>dlCalls.filter(d=>d.kind!=='custom'&&['start','verify'].includes(d.mode)).map(d=>[d.mode,d.source,d.parent,d.variant])),
        [['start','auto','D:\\models','q6_k_xl'],['verify','auto','D:\\models','q6_k_xl']]);
    await page.locator('#dl-pause').click();
    await page.locator('#dl-status').getByText(/本地已保留/).waitFor();

    // Reverification may discover missing files or lose its response. A poll
    // captured before the mutation must never re-enable stale Ready controls.
    for (const failure of ['missing','throw','timeout']) {
        await page.evaluate(async()=>{
            dlState.fixed.status='ready';dlState.fixed.error='';dlState.fixed.done=dlState.fixed.total;await nx.sync();
        });
        await page.locator('#dl-use').waitFor();
        await page.evaluate(failure=>{
            window.dlVerifyFailure=failure;window.dlReleaseState=null;window.dlHoldState=true;
            void nx.sync();
        },failure);
        await page.waitForFunction(()=>!!window.dlReleaseState);
        await page.locator('#dl-reverify').click();
        await page.locator('#dl-status').getByText(/文件缺失/).waitFor();
        assert.ok(await page.locator('#dl-use').isHidden());
        if (failure==='throw') assert.match(await page.locator('#dl-error').innerText(),/fixture POST failure/);
        if (failure==='timeout') assert.match(await page.locator('#dl-error').innerText(),/fixture POST timeout/);
        await page.evaluate(()=>window.dlReleaseState());
        await page.waitForFunction(()=>window.dlStaleReturned);
        assert.equal(await page.evaluate(()=>nx.state.download.variants[0].status),'error');
        assert.ok(await page.locator('#dl-use').isHidden());
    }
    // A previous all-files-present preview cannot authorize a later directory.
    await page.evaluate(()=>{window.dlFixedMissing=false;});
    await page.locator('#dl-parent').fill('D:\\existing-slow');
    await page.waitForFunction(()=>dlCalls.some(d=>d.mode==='inspect'&&d.parent.includes('existing-slow')));
    await page.locator('#dl-parent').fill('D:\\models');
    await page.waitForFunction(()=>!$('dl-start').disabled);
    await page.waitForTimeout(800);
    assert.match(await page.locator('#dl-start').innerText(),/继续下载/);
    await page.locator('#dl-start').click();
    await page.locator('#dl-pause').waitFor();
    assert.equal(await page.evaluate(()=>dlCalls.filter(d=>['start','verify'].includes(d.mode)).at(-1).mode),'start');
    await page.locator('#dl-pause').click();
    await page.locator('#dl-status').getByText(/本地已保留/).waitFor();
    // Exact current preview with required==0 is a local-only check, not Start.
    await page.locator('#dl-parent').fill('D:\\existing');
    await page.locator('#dl-start').getByText('校验已有权重').waitFor();
    await page.locator('#dl-start').click();
    await page.locator('#dl-status').getByText(/文件缺失/).waitFor();
    assert.deepEqual(await page.evaluate(()=>dlCalls.filter(d=>['start','verify'].includes(d.mode)).at(-1)),
        {mode:'verify',parent:'D:\\existing',source:'auto',variant:'q6_k_xl'});
    await page.locator('#dl-start').getByText('继续下载').waitFor();
    // If disk state changes again while the job remains Error, rechecking the
    // same directory must still invalidate its consumed zero-byte preview.
    await page.evaluate(()=>{window.dlFixedMissing=false;});
    await page.locator('[data-source=huggingface]').click();
    await page.locator('#dl-start').getByText('校验已有权重').waitFor();
    await page.locator('#dl-start').click();
    await page.locator('#dl-start').getByText('继续下载').waitFor();
    assert.deepEqual(await page.evaluate(()=>dlCalls.filter(d=>['start','verify'].includes(d.mode)).at(-1)),
        {mode:'verify',parent:'D:\\existing',source:'huggingface',variant:'q6_k_xl'});

    // Ordinary model search -> choose exact repo -> no accidental all-model transfer.
    await page.locator('#dl-other').press('Enter');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'dl-other');
    await page.locator('#dl-recommended').press('Space');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'dl-recommended');
    await page.locator('#dl-other').press('Space');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'dl-other');
    await page.locator('#mdl-repo').fill(' Model ');
    await page.evaluate(()=>$('mdl-repo').dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',isComposing:true,bubbles:true})));
    assert.equal(await page.evaluate(()=>dlCalls.filter(d=>d.kind==='custom'&&d.mode==='search').length),0);
    await page.locator('#mdl-repo').press('Enter');
    await page.locator('#mdl-search-results button').waitFor();
    assert.equal(await page.evaluate(()=>dlCalls.filter(d=>d.kind==='custom'&&d.mode==='search').at(-1).query),'Model');
    await page.locator('#mdl-search-results button').press('Enter');
    await page.locator('#mdl-file-count').waitFor();
    await page.waitForFunction(() => $('mdl-file-count').textContent.includes('已选 0 项'));
    assert.equal(await page.evaluate(()=>document.activeElement.id),'mdl-filter');
    assert.ok(await page.locator('#mdl-start').isDisabled());
    await page.locator('#mdl-filter').fill(' q4 ');
    await page.locator('#mdl-files input').first().press('Space');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'mdl-file-0');
    assert.ok(await page.locator('#mdl-files input').first().isChecked());
    assert.match(await page.locator('#mdl-shards').innerText(), /补选 1 个分片/);
    await page.locator('#mdl-shards').press('Enter');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'mdl-filter');
    assert.match(await page.locator('#mdl-file-count').innerText(), /已选 2 项/);
    assert.equal(await page.locator('[data-model-source=auto]').getAttribute('aria-pressed'),'true');
    await page.waitForFunction(() => !$('mdl-start').disabled);
    assert.match(await page.locator('#mdl-alignment').innerText(), /完全一致/);
    assert.match(await page.locator('#mdl-preview').innerText(), /4\.00 GiB/);
    // A stricter server comparison may remove the selected automatic option.
    await page.evaluate(()=>{window.dlRejectAutoPreview=true;});
    await page.locator('[data-model-source=auto]').press('Enter');
    await page.waitForFunction(()=>!$('mdl-source-auto'));
    assert.equal(await page.evaluate(()=>document.activeElement.id),'mdl-source-huggingface');
    assert.ok(await page.locator('#mdl-start').isDisabled());
    await page.evaluate(()=>{window.dlRejectAutoPreview=false;});

    // A Git object ID is acceptable for an explicitly selected source, never a dual-site SHA-256 proof.
    await page.locator('#mdl-none').press('Space');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'mdl-filter');
    await page.locator('#mdl-filter').fill('config.json');
    await page.locator('#mdl-all').click();
    assert.equal(await page.locator('[data-model-source=auto]').count(),0);
    assert.match(await page.locator('#mdl-alignment').innerText(), /缺少可比的 SHA-256/);
    assert.ok(await page.locator('[data-model-source=huggingface]').isEnabled());
    assert.ok(await page.locator('#mdl-start').isDisabled());
    await page.locator('#mdl-none').click();
    await page.locator('#mdl-filter').fill('no-hash');
    assert.ok(await page.locator('#mdl-files input').isDisabled());
    assert.ok(await page.locator('#mdl-all').isDisabled());

    // Change to a file whose SHA-256 differs: no silent auto or stale disk approval.
    await page.locator('#mdl-filter').fill('Q8');
    await page.locator('#mdl-files input').check();
    assert.equal(await page.locator('[data-model-source=auto]').count(),0);
    assert.match(await page.locator('#mdl-alignment').innerText(), /请选择一个/);
    assert.ok(await page.locator('#mdl-start').isDisabled());
    const hashDetails = page.locator('#mdl-files .dl-hash-details');
    assert.match(await page.locator('#mdl-files .dl-file-info').innerText(), /cccccccccc…cccccccc/);
    assert.equal(await hashDetails.getAttribute('open'),null);
    await hashDetails.locator('summary').press('Enter');
    assert.deepEqual(await hashDetails.locator('code').allTextContents(),['c'.repeat(64),'e'.repeat(64)]);
    assert.ok(await hashDetails.getByRole('button',{name:'复制 Hugging Face 完整摘要'}).isVisible());
    assert.ok(await page.locator('#mdl-files input').isChecked());
    await hashDetails.locator('summary').press('Enter');
    assert.ok(await page.locator('[data-model-source=huggingface]').isVisible());
    assert.ok(await page.locator('[data-model-source=modelscope]').isVisible());
    assert.equal(await page.evaluate(()=>dlCalls.some(d=>d.kind==='custom'&&d.mode==='start')),false);
    await page.locator('[data-model-source=huggingface]').press('Enter');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'mdl-source-huggingface');
    await page.locator('[data-model-source=modelscope]').press('Space');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'mdl-source-modelscope');
    await page.waitForFunction(() => !$('mdl-start').disabled);
    assert.equal(await page.evaluate(()=>document.activeElement.id),'mdl-source-modelscope');
    assert.equal(await page.locator('[data-model-source=modelscope]').getAttribute('aria-pressed'),'true');
    const fit = await page.locator('#nx-modal').evaluate(el=>({dialog:el.scrollWidth<=el.clientWidth+1,
        body:el.querySelector('#nx-modal-body').scrollWidth<=el.querySelector('#nx-modal-body').clientWidth+1}));
    assert.deepEqual(fit,{dialog:true,body:true});

    // Quoted, Unicode and space-containing directories are trimmed only at
    // their outer boundary; the preview retains the exact local path.
    await page.locator('#mdl-parent').fill('  "D:\\模型 目录"  ');
    await page.waitForFunction(() => !$('mdl-start').disabled);
    assert.equal(await page.evaluate(()=>dlCalls.filter(d=>d.kind==='custom'&&d.mode==='inspect').at(-1).parent),'D:\\模型 目录');
    // A complete local selection uses verify_selection. Missing files discovered
    // by that check must preserve selection and require an explicit later Start.
    await page.locator('#mdl-parent').fill('D:\\existing');
    await page.locator('#mdl-start').getByText('校验已有文件').waitFor();
    await page.locator('#mdl-start').press('Enter');
    await page.locator('#mdl-error').getByText(/有文件缺失/).waitFor();
    await page.waitForFunction(()=>document.activeElement.id==='mdl-error');
    assert.equal(await page.evaluate(()=>nx.state.download.custom.status),'idle');
    assert.equal(await page.evaluate(()=>dlCalls.filter(d=>d.kind==='custom'&&d.mode==='verify_selection').length),1);
    assert.equal(await page.evaluate(()=>dlCalls.filter(d=>d.kind==='custom'&&d.mode==='start').length),0);
    await page.waitForFunction(() => !$('mdl-start').disabled && $('mdl-start').textContent==='开始下载');
    await page.locator('#mdl-parent').fill('D:\\slow');
    await page.waitForFunction(()=>dlCalls.some(d=>d.kind==='custom'&&d.mode==='inspect'&&d.parent.includes('slow')));
    await page.locator('#mdl-parent').fill('D:\\full');
    await page.locator('#mdl-preview').getByText(/空间不足/).waitFor();
    // The delayed, successful inspection of another directory must not re-enable Start.
    await page.waitForTimeout(800);
    assert.ok(await page.locator('#mdl-start').isDisabled());
    await page.locator('#mdl-parent').fill('D:\\models');
    await page.waitForFunction(() => !$('mdl-start').disabled);
    // Simulate a network disconnect in the browser, not a failed file transfer.
    await page.evaluate(async()=>{window.dlOffline=true;await nx.sync();});
    await page.waitForFunction(()=>!nx.state);
    assert.ok(await page.locator('#mdl-start').isDisabled());
    assert.match(await page.locator('#mdl-error').innerText(),/连接中断/);
    await page.evaluate(async()=>{window.dlOffline=false;await nx.sync();});
    await page.waitForFunction(() => !!nx.state && !$('mdl-start').disabled);
    await page.locator('#mdl-start').press('Enter');
    await page.locator('#mdl-job').getByText(/本地文件校验/).waitFor();
    await page.waitForFunction(()=>document.activeElement.id==='mdl-job-status');
    assert.match(await page.locator('#mdl-job').innerText(), /不计入网络速度/);
    assert.match(await page.locator('#mdl-job').innerText(), /数据已全部保存，仍需完成完整性校验/);
    assert.match(await page.locator('#mdl-job').innerText(), /当前文件校验预计剩余 2 分钟/);
    assert.equal(await page.getByRole('progressbar',{name:'总体传输及已保留进度'}).getAttribute('aria-valuenow'),'100.0');
    assert.equal(await page.getByRole('progressbar',{name:'当前文件校验读取进度'}).getAttribute('aria-valuenow'),'12.5');
    assert.doesNotMatch(await page.locator('#mdl-job').innerText(),/文件已保存并校验完成/);
    assert.ok(await page.locator('#mdl-pause').isVisible());
    assert.equal(await page.locator('#dl-use').count(),0);
    // Earlier servers had only a file_verified field for hash-read progress.
    await page.evaluate(async()=>{delete dlState.custom.file_hashed;dlState.custom.file_verified=2**30;await nx.sync();});
    assert.equal(await page.getByRole('progressbar',{name:'当前文件校验读取进度'}).getAttribute('aria-valuenow'),'12.5');
    assert.deepEqual(await page.evaluate(()=>dlCalls.filter(d=>d.kind==='custom'&&d.mode==='start').map(d=>[d.source,d.paths])),
        [['modelscope',['Q8.gguf']]]);

    // A fixed model remains browseable, but cannot start during a custom transfer.
    await page.locator('#dl-recommended').click();
    await page.locator('#dl-status').getByText(/另一项模型下载/).waitFor();
    assert.ok(await page.locator('#dl-start').isDisabled());
    await page.locator('#dl-other').click();

    // Retained bytes whose filesystem inspection failed are not a valid
    // percentage, even in the global banner outside the download modal.
    await page.evaluate(async()=>{
        dlState.custom.retained_known=false;
        dlState.custom.status='error';
        await nx.sync();
    });
    await page.locator('[data-model-download]').getByText(/状态待核对/).waitFor();
    assert.doesNotMatch(await page.locator('[data-model-download]').innerText(),/%/);
    await page.evaluate(async()=>{
        dlState.custom.retained_known=true;
        dlState.custom.status='running';
        await nx.sync();
    });
    // The fixed job's overview row must not report stale bytes or open an
    // unrelated running custom job. The separate global banner still opens it.
    await page.evaluate(async()=>{
        dlState.fixed.retained_known=false;
        dlState.fixed.status='error';dlState.fixed.done=20*2**30;
        await nx.sync();
    });
    await page.locator('#nx-modal-close').click();
    const fixedRow=page.locator('#ov-host .host-row').filter({has:page.locator('[data-ov=download]')});
    assert.match(await fixedRow.innerText(),/进度待核对/);
    assert.doesNotMatch(await fixedRow.locator('[data-ov=download]').innerText(),/%/);
    await fixedRow.locator('[data-ov=download]').click();
    assert.ok(await page.locator('#dl-parent').isVisible());
    assert.equal(await page.locator('#mdl-repo').count(),0);
    await page.locator('#nx-modal-close').click();
    // The custom download remains accessible independently of the fixed row.
    await page.locator('[data-model-download]').click();
    await page.locator('#mdl-pause').press('Space');
    await page.locator('#mdl-job').getByText(/本地已保留/).waitFor();
    await page.waitForFunction(()=>document.activeElement.id==='mdl-job-status');
    assert.match(await page.locator('#mdl-job').innerText(), /校验已暂停/);
    assert.match(await page.locator('#mdl-job').innerText(), /保存进度不代表已通过完整性校验/);
    await page.locator('#mdl-resume').press('Enter');
    await page.locator('#mdl-job').getByText(/2 秒后重试/).waitFor();
    await page.waitForFunction(()=>document.activeElement.id==='mdl-job-status');
    assert.deepEqual(await page.evaluate(()=>dlCalls.filter(d=>d.kind==='custom'&&d.mode==='resume')),
        [{job_id:'fixture-1',kind:'custom',mode:'resume'}]);
    // A fully verified custom job may be checked again without choosing a new manifest.
    await page.evaluate(async()=>{dlState.custom.status='ready';dlState.custom.verified=dlState.custom.total;await nx.sync();});
    await page.locator('#mdl-reverify').waitFor();
    assert.match(await page.locator('#mdl-job').innerText(),/文件已保存并校验完成/);
    assert.ok(await page.locator('#mdl-new').isVisible());
    await page.locator('#mdl-reverify').click();
    await page.locator('#mdl-job').getByText(/本地文件校验/).waitFor();
    assert.deepEqual(await page.evaluate(()=>dlCalls.filter(d=>d.kind==='custom'&&['resume','verify'].includes(d.mode)).map(d=>[d.mode,d.job_id])),
        [['resume','fixture-1'],['verify','fixture-2']]);
    await page.locator('#mdl-pause').click();
    await page.waitForFunction(()=>!$('mdl-new').hidden && !$('mdl-new').disabled);
    await page.locator('#mdl-new').press('Enter');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'mdl-repo');
    await page.locator('#mdl-existing').press('Space');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'mdl-job-status');
    await page.locator('#mdl-new').press('Enter');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'mdl-repo');
    await page.locator('#mdl-repo').fill('org/Big');
    await page.locator('#mdl-lookup').click();
    await page.waitForFunction(() => $('mdl-file-count').textContent.includes('1025'));
    await page.locator('#mdl-all').click();
    assert.match(await page.locator('#mdl-file-error').innerText(),/最多选择 1024/);
    assert.match(await page.locator('#mdl-file-count').innerText(),/已选 0 项/);
    assert.ok(await page.locator('#mdl-start').isDisabled());
    // No horizontal scrolling at the narrowest supported viewport.
    const fits = await page.locator('#nx-modal').evaluate(el=>el.scrollWidth<=el.clientWidth+1);
    assert.ok(fits);
    assert.deepEqual(errors,[]);
    await page.close();
}

chromium.launch({executablePath:process.env.CHROME_PATH,args:['--disable-gpu']}).then(async browser=>{
    try {
        for (const viewport of [{width:1440,height:900},{width:390,height:844},{width:320,height:568}]) await check(browser,viewport);
        console.log('Studio downloader UI desktop/mobile passed');
    } finally { await browser.close(); }
}).catch(e=>{console.error(e);process.exitCode=1;});
