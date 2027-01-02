// Offline NX draft regression: real deployment and option scripts, no GPU or browser.
// Manual run: node tests/studio_inventory_ui.cjs (not part of the CPU build/test CI).
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {join} = require('node:path');

const context = vm.createContext({nx:{register:()=>{}}, fmt:{num:String,mem:String}, structuredClone});
for (const f of ['nx-options.js','nx-deploy.js'])
    vm.runInContext(fs.readFileSync(join(__dirname,'..','studio',f),'utf8'), context,{filename:f});

const result = vm.runInContext(`
    const cfg = {gpus:[{gpu:0,vram_mib:4096}],goal:'balanced',inference:{},kv_format:'f32',codec_policy:'baseline'};
    const card = {gpu:0,identity:'first',pci:'02:00.0',name:'fixture',sm:89,vram_bytes:8*2**30};
    const second = {...card,gpu:1,identity:'second',pci:'01:00.0'};
    const s = {config:cfg,devices:[card,second],capabilities:{engine:'fixture'},host:{},plan:{}};
    nxDeploy.observe(s);
    nxDeploy.apply({...cfg,gpus:[{gpu:0,vram_mib:1234}]});
    // A newly assigned ordinal preserves the same confirmed physical handle.
    s.devices = [{...second,gpu:0},{...card,gpu:1}];
    nxDeploy.observe(s);
    const moved = nxDeploy.base(s).gpus;
    // An unrelated handle disappearing must not clear the selected draft.
    s.devices = [{...second,gpu:0,identity:'unconfirmed-second'},{...card,gpu:1}];
    nxDeploy.observe(s);
    const unaffected = nxDeploy.base(s).gpus;
    // Studio clears an entire grant group if any selected identity is unconfirmed.
    nxDeploy.apply({...cfg,gpus:[{gpu:1,vram_mib:1234},{gpu:0,vram_mib:2345}]});
    s.config = {...cfg,gpus:[]};
    s.plan = null;
    s.devices = [{...second,gpu:0,identity:'unconfirmed-second'},
                 {...card,gpu:1,identity:'unconfirmed-first'}];
    nxDeploy.observe(s);
    JSON.stringify({moved,unaffected,cleared:nxDeploy.base(s).gpus,
                    current:nxDeploy.current(s),clean:nxDeploy.clean(s)});
`,context);
assert.deepEqual(JSON.parse(result), {
    moved:[{gpu:1,vram_mib:1234}], unaffected:[{gpu:1,vram_mib:1234}],
    cleared:[], current:false, clean:false});
console.log('Studio inventory UI offline contracts passed');
