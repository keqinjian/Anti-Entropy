"""Build Studio's offline replay data from local release measurements.

python -B tools/studio_evidence.py --versions R27 R28 --qwen OLD NEW \
    --flash OLD_STRICT NEW_STRICT NEW_IQ --out studio/release-evidence.js
"""
import argparse
import json
import math
from pathlib import Path
import re


PREFILL = ('cold', 'service', 'warm', 'clients', 'execution', 'lookup/checkpoint', 'tool/refill')
HISTORY = ('review', 'follow', 'fill')
GPU = re.compile(r'(?:NVIDIA (?:GeForce )?)?(?:RTX \d{4}(?: Ti)?(?: SUPER)?|'
                 r'(?:Tesla )?V100S?(?:-(?:PCIE|PCIe|SXM[23]|DGXS))?-(?:16|32)GB)')
CLOCKS = ('queue_ms', 'handoff_ms', 'decode_ms')
COUNTS = ('verified_rows', 'verified_batches', 'proposed', 'accepted', 'flash_iq_down_rows', 'qsa_interval_rows')
PLAN = ('parallel', 'prefill_window', 'vram_bytes', 'projection_cache_bytes')
KV_LAYOUT = ('kv_layers', 'kv_fp16_layers', 'kv_i8_layers', 'kv_prefix_tokens', 'kv_fp16_prefix_tokens')
PROFILES = ('model_id', 'matmul', 'parallel', 'prefill_window', 'context_per_lane', 'mtp_max',
            'adaptive_mtp', 'lookup_max', 'prefix_cache', 'codec_policy', 'kv_format', *KV_LAYOUT)


def require(ok):
    if not ok:
        raise ValueError('Incomplete or incompatible experiment')


def numbers(source, required, optional=(), *, integer=True):
    selected = {}
    for key in (*required, *optional):
        value = source.get(key)
        if value is None and key in optional:
            continue
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0)
        if integer:
            require(type(value) is int and value < 2**53)
        selected[key] = value
    return selected


def profile(e):
    """Export the operator counters needed by X-ray, never request text, IDs or clock origins."""
    data = numbers(e, (), ('drafted', 'screened_rows'))
    data.update(numbers(e, ('total_ms',), ('first_visible_ms', 'prefill_tps', 'decode_tps', 'ple_read_ms'),
                        integer=False))
    for key, paths in (('prefill_dense_rows', ('fp32', 'f16', 'f16x2', 'q8_digits', 'q8_block32')),
                       ('prefill_expert_rows', ('fp32', 'f16', 'i8', 'i8x2', 'i8x3', 'i8x4', 'flash_iq'))):
        data[key] = numbers(e.get(key, {}), (), paths)
    chunks = e.get('prefill_chunks', [])
    require(all(type(n) is int and n > 0 for pair in chunks for n in pair) and all(len(p) == 2 for p in chunks))
    data['prefill_chunks'] = chunks
    stages = e.get('prefill_stage_ms', [])
    require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in stages))
    data['prefill_stage_ms'] = stages
    data['draft_confidence'] = [numbers(b, ('depth', 'decile', 'issued', 'verified', 'accepted'))
                                for b in e.get('draft_confidence', [])]
    data['draft_cost'] = [numbers(b, ('depth', 'batches', 'skipped', 'verified', 'accepted')) |
                          numbers(b, ('elapsed_ms',), integer=False) for b in e.get('draft_cost', [])]
    return data


def request(row, task, *, history):
    e = row['engine']
    require(row['name'] == task and type(row['ok']) is bool and not row.get('error'))
    require(row['id'] == e['id'] and row['finish'] == e['reason'])
    require(all(re.fullmatch('[0-9a-fA-F]{64}', row[k]) for k in ('input_sha256', 'output_sha256')))
    engine = numbers(e, ('input_tokens', 'cached_tokens', 'output_tokens'), COUNTS)
    engine.update(numbers(e, ('prompt_ms',), CLOCKS, integer=False))
    if e.get('total_ms') is not None and 'prefill_expert_rows' in e:
        engine.update(profile(e))
    require(e['prompt_ms'] > 0 and e['output_tokens'] > 0)
    require(e['output_tokens'] == 1 or engine.get('decode_ms', 0) > 0)
    require(e['input_tokens'] - e['cached_tokens'] == row['new_tokens'] > 0)
    require((e['cached_tokens'] > 0) == (history and task != 'review'))
    experts = e.get('prefill_expert_rows') or {}
    if 'flash_iq' in experts:
        engine['flash_iq_rows'] = numbers(experts, ('flash_iq',))['flash_iq']
    # Only Flash records share a clock origin. Prefill start offsets are per request.
    clocks = ('max_gap_ms', 'start_ms') if history else ('max_gap_ms',)
    timing = numbers(row, ('first_ms', 'total_ms'), clocks, integer=False)
    require(row['first_ms'] <= row['total_ms'] and row['total_ms'] > 0)
    return dict(ok=row['ok'], engine=engine, **timing)


def measurement(report, tasks, version):
    history = tasks == HISTORY
    records = report['records' if history else 'requests']
    require(tuple(records) == tasks and len({r['id'] for r in records.values()}) == len(tasks))
    require(not report.get('fixed_history') and report.get('ledger', True) and report.get('drained', True))
    requests = {name: request(records[name], name, history=history) for name in tasks}
    elapsed = sum(r['total_ms'] for r in requests.values())
    require(abs(report['summary']['total_ms' if history else 'wall_ms'] - elapsed) <= .03)
    settings = report['plan']
    require(settings['model_id'] == ('qwen3.8-flash-next-q8g' if history else 'qwen4-35b-a3b'))
    require(settings['matmul'] in ('strict', 'guarded', 'progressive', 'staged', 'flash-iq'))
    require(settings['stages'] and not settings.get('prefill_helper'))
    plan = numbers(settings, PLAN, ('kv_pool_tokens', 'context_per_lane', 'kv_bytes', 'kv_f32_bytes',
                                    'expert_cache_bytes', 'expert_full_bytes', *KV_LAYOUT))
    if 'kv_format' in settings:
        require(settings['kv_format'] in ('f32', 'f16', 'i8', 'prefix8', 'mixed'))
        plan['kv_format'] = settings['kv_format']
    plan['stages'] = [numbers(s, ('gpu', 'bytes'), ('begin', 'end', 'slots', 'kv_loan_slots'))
                      for s in settings['stages']]
    devices = [dict(**numbers(d, ('gpu',)), name=d['name']) for d in report['devices'] if GPU.fullmatch(d['name'])]
    return dict(version=version, plan=plan, devices=devices, matmul=settings['matmul'],
                requests=requests, **numbers(report, (), ('startup_s',), integer=False))


def bundle(paths, tasks, versions):
    raw = [json.loads(path.read_text(encoding='utf-8-sig')) for path in paths]
    history = tasks == HISTORY
    result = [measurement(r, tasks, versions[0] if i == 0 else versions[1]) for i, r in enumerate(raw)]
    # Use a local equality class for each field. No source identifiers, file names,
    # hashes, model output or command arguments leave this function.
    profiles = []
    sources = [r['records' if history else 'requests'] for r in raw]
    for r, row in zip(raw, result):
        require(all(r[k] and r[k] == raw[0][k] for k in ('weights', 'devices')))
        require(r['exe']['sha256'])
        if history:
            require(r['material'] and r['material'] == raw[0]['material'])
        config = r['config' if history else 'options']
        require(config)
        profile = (config, [r['plan'].get(k) for k in PROFILES], [s['gpu'] for s in row['plan']['stages']])
        profiles.append(profile)
        row['profile'] = profiles.index(profile)
    for key in tasks:
        records = [s[key] for s in sources]
        inputs = [r['input_sha256'] for r in records]
        if not history or key == 'review':
            require(len(set(inputs)) == 1)
        require(all(r.get('sampling') == records[0].get('sampling') for r in records))
        outputs = [(r['output_sha256'], r['finish'], r['engine']['output_tokens']) for r in records]
        grades = [(r['ok'], r.get('grade')) for r in records]
        for i, row in enumerate(result):
            row['requests'][key].update(inputClass=inputs.index(inputs[i]), outputClass=outputs.index(outputs[i]),
                                        gradeClass=grades.index(grades[i]))
    return dict(kind='history' if history else 'prefill', rows=result)


def main():
    parser = argparse.ArgumentParser(description='Export local serial benchmark evidence to the Studio package.')
    parser.add_argument('--versions', nargs=2, default=('R27', 'R28'), metavar=('OLD', 'NEW'))
    parser.add_argument('--qwen', type=Path, nargs=2, metavar=('OLD', 'NEW'))
    parser.add_argument('--flash', type=Path, nargs='+', metavar='REPORT', help='Old strict, new strict and optional new IQ')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not (args.qwen or args.flash) or (args.flash and len(args.flash) not in (2, 3)):
        parser.error('Use --qwen OLD NEW and/or --flash OLD NEW [NEW_IQ].')
    if not all(re.fullmatch(r'R\d{1,4}', v) for v in args.versions):
        parser.error('Expected two release labels such as R27 R28.')
    if args.out.suffix != '.js' or args.out.resolve() in {p.resolve() for p in (args.qwen or []) + (args.flash or [])}:
        parser.error('Select a separate JavaScript output file.')
    try:
        sets = [bundle(paths, tasks, args.versions) for paths, tasks in ((args.qwen, PREFILL), (args.flash, HISTORY)) if paths]
    except (OSError, ValueError, KeyError, AttributeError, TypeError, OverflowError):
        parser.error('Reports must contain complete measurements of the same task, weights and devices.')
    data = json.dumps(sets, allow_nan=False, separators=(',', ':'))
    args.out.write_text('const releaseEvidence = ' + data + ';\n', encoding='utf-8')


if __name__ == '__main__':
    main()
