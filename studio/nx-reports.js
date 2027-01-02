'use strict';

// Offline reports. Keep only the fields drawn in the archive, never request text or paths.
const nxReports = (() => {
    const phases = {
        session:{inspect:'通读', review:'审阅', patch:'补丁', small:'小改', medium:'长审计'},
        history:{review:'代码走读', follow:'回归测试', fill:'结构回填'},
        prefill:{cold:'冷态审查', service:'服务审查', warm:'热态复测', clients:'客户端', execution:'执行引擎',
            'lookup/checkpoint':'查找断点', 'tool/refill':'工具回填'}
    };
    const title = {session:'五步会话', history:'三轮历史', prefill:'七项预填'};
    const valid = (...values) => values.every(v => Number.isFinite(v) && v >= 0);
    const count = n => Number.isSafeInteger(n) && n >= 0;
    const sum = (rows, get) => rows.reduce((n, r) => n + get(r), 0);

    function row(report, kind, keys, packaged) {
        const {plan, startup_s, fixed_history, summary} = report;
        const source = report.records || report.requests;
        if (!valid(plan.vram_bytes) || !plan.vram_bytes || (startup_s != null && !valid(startup_s)) ||
            !source || Object.keys(source).length !== keys.length || report.ledger === false || report.drained === false) throw Error();
        const requests = {}, ids = new Set();
        const data = keys.map(k => {
            const r = source[k], e = r.engine;
            const probe = kind === 'history' && fixed_history && k !== 'fill';
            if (typeof r.ok !== 'boolean' || r.error || !valid(r.total_ms) || !r.total_ms ||
                (!(probe && r.first_ms == null) && (!valid(r.first_ms) || r.first_ms > r.total_ms)) ||
                ![e.input_tokens,e.cached_tokens,e.output_tokens].every(count) || e.cached_tokens >= e.input_tokens ||
                !e.output_tokens || !valid(e.prompt_ms) || !e.prompt_ms ||
                (e.output_tokens > 1 && (!valid(e.decode_ms) || !e.decode_ms))) throw Error();
            if (!packaged && kind !== 'session') {
                if (r.name !== k || !r.id || ids.has(r.id) || r.id !== e.id || r.finish !== e.reason ||
                    r.new_tokens !== e.input_tokens - e.cached_tokens || (probe && (!r.cache_probe || e.output_tokens !== 1))) throw Error();
                ids.add(r.id);
            }
            requests[k] = {total_ms:r.total_ms};
            return r;
        });
        const [first, ...follow] = data;
        const total = sum(data, r => r.total_ms);
        const wall = kind === 'session' ? report.metrics?.total_ms : summary?.[kind === 'prefill' ? 'wall_ms' : 'total_ms'];
        if (!packaged && (!valid(wall) || (kind === 'session' ? total - wall : Math.abs(total - wall)) > .03)) throw Error();
        const total_ms = wall ?? total;
        const speed = rows => 1000 * sum(rows, r => r.engine.input_tokens - r.engine.cached_tokens) / sum(rows, r => r.engine.prompt_ms);
        // prefill_workloads excludes its cold request and single-token probes from the warm decode rate.
        const decoding = kind === 'prefill' ? follow.filter(r => r.engine.output_tokens > 1) : data;
        const duration = sum(decoding, r => r.engine.decode_ms || 0);
        const metrics = {total_ms, startup_and_task_ms:startup_s == null ? null : total_ms + startup_s * 1000,
            ttft_ms:first.first_ms, fresh_prefill_tps:speed([first]), prefill_tps:speed(follow),
            decode_tps:duration ? 1000 * sum(decoding, r => r.engine.output_tokens - 1) / duration : null,
            passed:data.filter(r => r.ok).length};
        if (report.short_turns) requests.short = {total_ms:sum(data.slice(3), r => r.total_ms)};
        return {startup_s, metrics, requests, plan:{vram_bytes:plan.vram_bytes}};
    }

    function compare(a, b, kind, keys) {
        const same = (x,y) => JSON.stringify(x) === JSON.stringify(y);
        if (kind === 'session' || !a.weights?.length || !a.devices?.length || !same(a.weights,b.weights) ||
            !same(a.devices,b.devices) || !a.plan.model_id || a.plan.model_id !== b.plan.model_id ||
            (kind === 'history' && (!a.material || !same(a.material,b.material) || !same(a.fixed_history,b.fixed_history)))) throw Error();
        let matched = true;
        for (const k of keys) {
            const x = (a.records || a.requests)[k], y = (b.records || b.requests)[k];
            const input = x.input_sha256 === y.input_sha256;
            if (![x.input_sha256,y.input_sha256,x.output_sha256,y.output_sha256].every(h => /^[a-f0-9]{64}$/i.test(h)) ||
                !same(x.sampling,y.sampling) || (!input && (kind === 'prefill' || k === 'review'))) throw Error();
            matched &&= input && x.output_sha256 === y.output_sha256 && x.finish === y.finish && x.engine.output_tokens === y.engine.output_tokens;
        }
        return matched;
    }

    function dataset(reports, kind, packaged = false) {
        const names = {...phases[kind]}, keys = Object.keys(names);
        if (kind === 'history' && reports[0].short_turns) {
            keys.push(...Array.from({length:8}, (_, i) => 'extra' + i));
            names.short = '短追问 ×8';
        }
        const rows = reports.map(r => row(r,kind,keys,packaged));
        const comparable = packaged ? reports.every(r => Object.values(r.requests).every(t => !t.inputClass && !t.outputClass && !t.gradeClass)) :
            reports.length === 1 || compare(...reports,kind,keys);
        const devices = reports.map(r => (r.devices || []).map(d => fmt.gpu(d)));
        const labels = reports.map((r,i) => packaged ? r.version + ' · ' + r.matmul : '报告 ' + 'AB'[i]);
        return {rows, devices, labels, comparable, kind, names, total:keys.length, title:(packaged ? '版本实测' : '本地') + ' · ' +
            (reports[0].fixed_history ? '固定历史' : names.short ? '长文与短追问' : title[kind])};
    }

    function parse(reports) {
        const [r] = reports;
        if (r.format === 'ae.throughput.v1') {
            const {model, context, lanes, cards, samples} = r;
            if (reports.length !== 1 || typeof model !== 'string' || !count(context) || !count(lanes) || !lanes ||
                !Array.isArray(cards) || cards.length > 16 || cards.some(d => !count(d.gpu) || !count(d.begin) ||
                    !count(d.end) || d.end <= d.begin || typeof d.name !== 'string') ||
                !Array.isArray(samples) || !samples.length || samples.length > 4096 ||
                samples.some(x => !Array.isArray(x) || x.length !== 5 || !Number.isFinite(x[0]) || x[0] < .001 || x[0] > 86400000 ||
                    !x.slice(1).every(count))) throw Error();
            return {flow:{model, context, lanes, cards:cards.map(({gpu, name, begin, end}) => ({gpu, name, begin, end})), samples}};
        }
        const kind = r.format === 'ae.session.v1' ? 'session' : r.records ? 'history' : 'prefill';
        if (reports.some(x => x.format !== r.format || !!x.records !== !!r.records) || (r.format && kind !== 'session')) throw Error();
        return {set:dataset(reports,kind)};
    }
    return {phases, dataset, parse};
})();
