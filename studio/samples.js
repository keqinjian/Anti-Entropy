'use strict';

// Persist only the clock differences and the device layout. Never serialize
// the service snapshot: it can contain user text, filenames and request IDs.
const flowTrace = (() => {
    const format = 'ae.throughput.v1';
    function pack({rows,state}) {
        const {plan:p} = state.service;
        const cards = hardware.stages(p).map(({gpu,begin,end,bytes}) => {
            const d = state.devices.find(v => v.gpu === gpu);
            return {gpu,begin,end,bytes,name:gpuName(d || {gpu})};
        });
        return {format,model:p.model_id,context:p.context_per_lane,lanes:p.parallel,
            split:p.flash_prefill_split || 0,cards,owners:p.stages.length,replicated:!!p.replicas?.length,
            samples:rows.map(r => [r.at-r.start,r.delta,r.writing,r.reading,r.waiting])};
    }

    function read({model,context,lanes,split,cards,owners=cards.length,replicated,samples}) {
        const count = n => Number.isSafeInteger(n) && n >= 0;
        if (typeof model !== 'string' || !/^[a-zA-Z0-9._-]{1,80}$/.test(model) ||
            ![context,lanes,split].every(count) || !lanes ||
            !Array.isArray(cards) || cards.length > 16 || !count(owners) || owners>cards.length ||
            !Array.isArray(samples) || !samples.length || samples.length > 4096) throw Error();
        const devices = cards.map(({gpu,begin,end,bytes,name}) => {
            if (![gpu,begin,end,bytes].every(count) || end<=begin ||
                typeof name !== 'string' || name.length > 128) throw Error();
            return {gpu,begin,end,bytes,name};
        });
        let time=0, total=0;
        const rows = samples.map(item => {
            if (!Array.isArray(item) || item.length!==5) throw Error();
            const [dt,delta,writing,reading,waiting] = item;
            if (!Number.isFinite(dt) || dt<.001 || dt>86400000 ||
                ![delta,writing,reading,waiting].every(count)) throw Error();
            const start=time;
            time+=dt;
            total+=delta;
            return {start,at:time,value:1000*delta/dt,delta,writing,reading,waiting,total};
        });
        const plan={model_id:model,context_per_lane:context,parallel:lanes,flash_prefill_split:split,
            stages:devices.slice(0,owners)};
        if (replicated) plan.replicas=plan.stages;
        if (owners<devices.length) {
            const [head,...following]=devices.slice(owners);
            plan.prefill_helper={...head,layers:head.end,following};
        }
        return {recorded:true,rows,state:{devices,service:{plan}}};
    }

    function save(frame) {
        const data = pack(frame);
        const a = document.createElement('a');
        a.href = URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));
        a.download = 'anti-entropy-throughput.json';
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }
    return {format,read,save};
})();
