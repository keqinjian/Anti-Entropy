// Offline contract tests for model identity, Flash defaults and preparation labels.
// No browser or native engine/GPU/weights are needed; the scripts are evaluated
// in one classic-script context just as they are in Studio.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {join} = require('node:path');
const fixture = {
    fmt:{num:String, mem:String},
    nxGuide:{checkedModel:()=>null,checkedVariant:()=>null},
    nxModels:{lookup:(s,w)=>s.models.items.find(item=>item.weights===w)},
    nxDeploy:{key:JSON.stringify, gpuRoom:(d,reserve)=>Math.floor(d.vram_bytes/2**20)-reserve}
};
const context = vm.createContext(fixture);
for (const f of ['nx-options.js','nx-launch.js','nx-download.js'])
    vm.runInContext(fs.readFileSync(join(__dirname,'..','studio',f),'utf8'), context,{filename:f});
vm.runInContext(`
    const G=2**30, FLASH=nxOpt.FLASH, QWEN=nxOpt.QWEN;
    const primary = {qwen_boost:'guarded', flash_boost:'primary', prefill_helpers:[89,70]};
    const peer = {qwen_boost:'staged', flash_boost:'peer', prefill_helpers:[]};
    const basis={weights:'/q',gpus:[{gpu:1,vram_mib:40000}], parallel:1, context:8192,
        max_tokens:2048, kv_pool_tokens:0, ram_mib:8192,pinned_mib:128,codec_policy:'baseline',kv_format:'f32',inference:{}};
    const s={config:basis, capabilities:{engine:true,server:true}, plan:{model_id:QWEN,variant:'q6_k_xl'},
        host:{available_bytes:64*G,physical_cores:16}, service:{},
        devices:[{gpu:0,sm:61,vram_bytes:64*G},{gpu:1,sm:89,capabilities:primary,vram_bytes:48*G},
            {gpu:2,sm:75,capabilities:peer,vram_bytes:16*G},{gpu:3,sm:70,capabilities:{...peer,qwen_boost:"guarded"},vram_bytes:8*G}],
        models:{items:[{weights:'/flash',model_id:FLASH,variant:'flash_q8g_iq3_s'}]},
        download:{variants:[{variant:'q6_k_xl',model_id:QWEN,total:48*G},{variant:'iq3_xxs',model_id:QWEN,total:19*G},
            {variant:'flash_q8g_iq3_s',model_id:FLASH,total:78*G,status:'ready',folder:'/download-flash'}]}};
    const cfg={...basis,weights:'/flash',pinned_mib:128};
    if(nxOpt.selectedModel(s,cfg)!==FLASH || nxOpt.selectedModel(s,{...cfg,weights:'/download-flash'})!==FLASH)
        throw Error('known local or downloaded Flash weights must select Flash instead of stale Qwen plan');
    if(nxOpt.selectedModel(s,{...cfg,weights:'/random-flash-name'})!==null)
        throw Error('model identity must never be inferred from filename');
    if(nxOpt.problem(s,cfg)) throw Error('Flash strict single stream unexpectedly blocked');
    if(!nxOpt.problem(s,{...cfg,pinned_mib:0}).includes('Flash Next')) throw Error('Flash zero pinned memory must not pass GUI GPU validation');
    if(!nxOpt.problem(s,{...cfg,parallel:4}) || !nxOpt.problem(s,{...cfg,parallel:2,kv_pool_tokens:8192,inference:{duet:true}}))
        throw Error('Flash disallows ordinary multistream/shared history');
    if(nxOpt.problem(s,{...cfg,parallel:2,inference:{model_id:FLASH,duet:true}}))
        throw Error('explicit duet should be allowed to reach the native validator');
    if(!nxOpt.problem(s,{...cfg,gpus:[]}).includes('--cpu')) throw Error('missing CPU CLI guidance');
    if(!nxOpt.problem(s,{...basis,pinned_mib:0}).includes('Qwen4')) throw Error('Qwen pin validation regressed');
    const defaults=nxLaunch.defaults(s,'/flash','flash_q8g_iq3_s',FLASH);
    if(defaults.ram_mib!==50*1024 || nxLaunch.defaults(s,'/q','q6_k_xl',QWEN).ram_mib!==26*1024 ||
       nxLaunch.defaults({...s,host:{...s.host,available_bytes:20*G}},'/flash','flash_q8g_iq3_s',FLASH).ram_mib!==14*1024)
        throw Error('automatic RAM must match the model and preserve host headroom');
    if(defaults.gpus.length!==2 || defaults.gpus[0].gpu!==1 || defaults.gpus[1].gpu!==2 || defaults.parallel!==1 ||
        defaults.kv_pool_tokens!==0 || defaults.kv_format!=='f32' || Object.keys(defaults.inference).length)
        throw Error('Flash defaults must choose compatible cards and strict single stream with no implicit RT');
    if(!nxDownload.supports(s.download,FLASH) || !nxDownload.sizes(s.download,FLASH).includes(String(78*G)) ||
        nxDownload.sizes(s.download).includes(String(78*G))) throw Error('Download sizes must be family-specific');
    if(nxDownload.shortLabel(s.download.variants[2])!=='Flash Next') throw Error('Flash mislabeled in progress');
    const caps={...s, devices:s.devices.map(d=>({...d,capabilities:{
        qwen_boost:null, flash_boost:d.gpu===2?'primary':null, prefill_helpers:d.gpu===2?[89]:[]
    }}))};
    if(nxLaunch.defaults(caps,'/flash','flash_q8g_iq3_s',FLASH).gpus[0]?.gpu!==2 ||
       nxOpt.constraint({gpus:[{gpu:2},{gpu:1}], cores:4},caps.devices))
        throw Error('deployment must follow native capabilities');
    if(!nxOpt.problem(s,{...basis,gpus:[{gpu:3,vram_mib:9999}]}).includes('物理容量'))
        throw Error('reject budgets beyond physical VRAM');
`,context);
assert.ok(true);
console.log('Flash UI offline contracts passed');
