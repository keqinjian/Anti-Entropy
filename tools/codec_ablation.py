"""Paired Qwen4 codec experiments. Build ae_prefill_eval with CUDA and cuBLAS.

    ae_prefill_eval codec MODEL PROMPT > first.jsonl
    ae_prefill_eval codec MODEL PROMPT --reverse > second.jsonl
    python tools/codec_ablation.py first.jsonl second.jsonl --out report.json

Use the same card, prompt, build and limits for both orders. Default limits
are 24 GiB VRAM, 16 GiB RAM and four cores. Deltas are candidate minus
reference in milliseconds. A negative delta means less time.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

ARMS = ('io.1', 'io.4', 'fixed.raw', 'fixed.q6x4', 'adaptive.raw', 'adaptive.q6x4')


def load(path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines()]
    if not rows or rows[0].get('schema') != 'ae.qwen_codec/1':
        raise ValueError(f'{path}: expected ae.qwen_codec/1')
    device = rows[0]
    modes = [r['mode'] for r in rows if r['type'] == 'plan']
    if sorted(modes) != sorted(ARMS):
        raise ValueError(f'{path}: incomplete or repeated arm')
    timings, plans, transfers = {}, {}, {}
    for mode in modes:
        group = [r for r in rows[1:] if r['mode'] == mode]
        if [r['type'] for r in group] != ['plan', *(['run']*device['rounds']), 'audit']:
            raise ValueError(f'{path}: incomplete run for {mode}')
        plan, *runs, audit = group
        first = runs[0]
        if (not audit['bitwise'] or audit['prefixes'] != min(5, first['output_tokens'])
                or not first['output_tokens'] or [r['round'] for r in runs] != list(range(device['rounds']))):
            raise ValueError(f'{path}: failed verification for {mode}')
        if (plan['layout'] != ('Q6x4' if mode.endswith('.q6x4') else 'Q6_K')
                or plan['file_readers'] != (4 if mode == 'io.4' else 1)
                or plan['logical_slots'] != 256*plan['resident'] + plan['slots']
                or plan['panel_bytes'] or plan['device_bytes'] > device['vram_mib']*2**20
                or plan['host_weights'] + plan['pinned_peak'] > device['ram_mib']*2**20):
            raise ValueError(f'{path}: incorrect treatment or budget for {mode}')
        plans[mode] = plan
        transfers[mode] = [dict(output_id=r['output_id'], output_tokens=r['output_tokens'],
                                expert_bytes=r['expert_bytes'], prefill_bytes=r['prefill_bytes'],
                                miss_layers=r['miss_layers']) for r in runs]
        timings[mode] = dict(load=first['load_ms'], first_token=first['first_ms'],
                             decode=first['decode_ms'], ready=first['wall_ms'],
                             cold=first['load_ms']+first['wall_ms'], release=audit['release_ms'])
        if len(runs) > 1:
            timings[mode]['repeat'] = mean(r['wall_ms'] for r in runs[1:])
        if not all(math.isfinite(t) and t >= 0 for t in timings[mode].values()):
            raise ValueError(f'{path}: invalid timing for {mode}')
    for field in ('device_bytes', 'workspace', 'logical_slots', 'upload_slots', 'pinned_peak'):
        if len({p[field] for p in plans.values()}) != 1:
            raise ValueError(f'{path}: unmatched {field}')
    if plans['io.1']['resident'] or not 0 < plans['fixed.raw']['resident'] < plans['adaptive.raw']['resident']:
        raise ValueError(f'{path}: distinct placement controls required')
    if len({(t['output_id'], t['output_tokens']) for seq in transfers.values() for t in seq}) != 1:
        raise ValueError(f'{path}: generated tokens changed')
    for a, b in zip(ARMS[::2], ARMS[1::2]):
        if (transfers[a] != transfers[b] or any(plans[a][k] != plans[b][k]
                for k in ('resident', 'host_weights', 'disk_weights', 'expert_setup_bytes'))):
            raise ValueError(f'{path}: placement or transfers changed in {a} vs {b}')
    return device, plans, transfers, timings


def effects(timings):
    result = {}
    for field in timings[ARMS[0]]:
        one, four, a, b, c, d = (timings[arm][field] for arm in ARMS)
        result[field] = dict(readers=four-one, layout=((b-a)+(d-c))/2,
                             placement=((c-a)+(d-b))/2, interaction=(d-c)-(b-a),
                             layout_at_fixed=b-a, layout_at_adaptive=d-c,
                             placement_at_raw=c-a, placement_at_q6x4=d-b)
    return result


def report(first, second):
    a, b = load(first), load(second)
    if a[:3] != b[:3] or list(a[1]) != list(reversed(b[1])):
        raise ValueError('need opposite orders with matching inputs, device, plans, transfers and outputs')
    averages = {mode: {key: mean((value, b[3][mode][key])) for key, value in times.items()}
                for mode, times in a[3].items()}
    return dict(schema='ae.qwen_codec_report/1', device=a[0], plans=a[1], transfers=a[2],
                mean_ms=averages, delta_ms=effects(averages),
                orders=[dict(file=path.name, ms=data[3], delta_ms=effects(data[3]))
                        for path, data in ((first, a), (second, b))])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    try:
        result = report(args.first, args.second)
        if args.out:
            args.out.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
            print(json.dumps(result['delta_ms']))
        else:
            print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
