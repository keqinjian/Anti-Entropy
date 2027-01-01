"""Summarize one Qwen4 ae run stderr trace. No GPU or model files required.

All stage costs are CUDA event milliseconds per full window on one device.
Events include waits and gaps. Devices can overlap. Only the original run
reports TTFT and prefill throughput. remove_x applies to that device's timed
intervals alone, assuming one cost group disappears with everything else fixed.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path


# qwen_stage.hpp marks in execution order. Keep the groups aligned with docs/compare.md.
STAGES = ('ple', 'attention_mix', 'input_projection', 'core', 'output_inject',
          'ffn_mix_route', 'shared', 'gate_up', 'down', 'merge')
GROUPS = dict(routed=('gate_up', 'down'), projections=('input_projection', 'output_inject'),
              mix_route=('attention_mix', 'ffn_mix_route'), core=('core',), other=('ple', 'shared', 'merge'))


def read_trace(path, window=None):
    tiles = defaultdict(dict)
    plan, result, ids = {}, {}, None
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.startswith('{'):
                obj = json.loads(line)
                if 'prefill_window' in obj:
                    plan = obj
                elif 'prompt_tokens' in obj:
                    result = obj
                elif 'input_ids' in obj:
                    ids = obj['input_ids']
            elif line.startswith('ae.layer.us,'):
                fields = line.rstrip().split(',')
                gpu, start, rows, layer = map(int, fields[1:5])
                values = tuple(map(float, fields[5:]))
                if len(values) != len(STAGES) or not all(math.isfinite(v) and v >= 0 for v in values):
                    raise ValueError(f'{path}: invalid CUDA events at offset {start}, layer {layer}')
                tile = tiles[start, rows]
                if start < 0 or layer in tile:
                    raise ValueError(f'{path}: expected a single unbatched prefill, offset {start}, layer {layer}')
                tile[layer] = gpu, values

    width = window or plan.get('prefill_window')
    if not width or width < 32:
        raise ValueError(f'{path}: need a prefill window of at least 32 rows, use --window for event-only logs')
    full = [tile for (start, rows), tile in sorted(tiles.items()) if rows == width]
    tokens = result.get('prompt_tokens', len(ids) if ids is not None else max((s+n for s, n in tiles), default=0))
    if ids is not None and len(ids) != tokens:
        raise ValueError(f'{path}: input ID count differs from prompt_tokens')
    if not full or len(full) != tokens//width or any((i*width, width) not in tiles for i in range(len(full))):
        raise ValueError(f'{path}: missing full windows for {tokens} tokens at width {width}')
    if any(tile.keys() != set(range(40)) for tile in full):
        raise ValueError(f'{path}: expected one event row per layer 0..39 in each full window')
    # compare_engines.py and compare_strata.py use comma-separated decimal IDs.
    # Keep the JSON-array digest for readers of earlier ae.prefill_profile/1 files.
    info = dict(file=path.name, window=width, full_windows=len(full), excluded_tail_rows=tokens%width,
                prompt_tokens=result.get('prompt_tokens'), matmul=plan.get('matmul', 'strict' if plan else None),
                input_ids_sha256=None, input_sha256=None,
                ttft_ms=result.get('ttft_ms'), prefill_tps=result.get('prefill_tps'))
    if ids is not None:
        info['input_ids_sha256'] = hashlib.sha256(','.join(map(str, ids)).encode('ascii')).hexdigest()
        info['input_sha256'] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    return info, full


def summarize(tiles, sm):
    events = defaultdict(lambda: {'gdn': [], 'qsa': []})
    for tile in tiles:
        for layer, (gpu, values) in tile.items():
            events[gpu]['qsa' if layer%4 == 3 else 'gdn'].append(values)

    devices = {}
    for gpu, layers in sorted(events.items()):
        def means(kind):
            return {name: sum(v[i] for v in layers[kind]) / (1000*len(tiles))
                    for i, name in enumerate(STAGES)}

        gdn, qsa = means('gdn'), means('qsa')
        stages = {k: gdn[k]+qsa[k] for k in STAGES}
        total = sum(stages.values())
        groups = {}
        for name, parts in GROUPS.items():
            cost = sum(stages[k] for k in parts)
            groups[name] = dict(ms=round(cost, 3), share_pct=round(100*cost/total, 2) if total else None,
                                remove_x=round(total/(total-cost), 4) if cost < total else None)
        devices[str(gpu)] = dict(sm=sm.get(gpu), event_ms=round(total, 3), groups=groups,
                                 gdn_ms=round(sum(gdn.values()), 3), qsa_ms=round(sum(qsa.values()), 3),
                                 stages={k: dict(ms=round(stages[k], 3), gdn_ms=round(gdn[k], 3),
                                                 qsa_ms=round(qsa[k], 3)) for k in STAGES})
    return dict(windows=len(tiles), devices=devices)


def profile(path, baseline=None, sm=None, window=None):
    info, tiles = read_trace(path, window)
    report = dict(schema='ae.prefill_profile/1', scope='mean CUDA event ms per full window. Devices can overlap.',
                  **info, first=summarize(tiles[:1], sm or {}), later=summarize(tiles[1:], sm or {}))
    if not baseline:
        return report

    old, prior = read_trace(baseline, window)

    def layout(rows):
        return [[t[i][0] for i in range(40)] for t in rows]

    matched = (info['window'] == old['window'] and info['excluded_tail_rows'] == old['excluded_tail_rows']
               and layout(tiles) == layout(prior))
    same_input = None
    if info['input_ids_sha256'] and old['input_ids_sha256']:
        same_input = info['input_ids_sha256'] == old['input_ids_sha256']
    report['baseline'] = dict(**old, same_placement_and_windows=matched, same_input=same_input,
                              same_matmul=info['matmul'] == old['matmul'] if info['matmul'] and old['matmul'] else None)
    if matched and same_input:
        # Pair by window and layer. Do not blend drift from setup into later windows.
        report['layer_delta_us'] = [
            dict(window=j, layer=i, gpu=tile[i][0], **{
                stage: round(a-b, 2) for stage, a, b in zip(STAGES, tile[i][1], prior[j][i][1])
            }) for j, tile in enumerate(tiles) for i in sorted(tile)
        ]
    if matched and same_input is not False:
        for phase, rows in (('first', prior[:1]), ('later', prior[1:])):
            before = summarize(rows, sm or {})['devices']
            for gpu, device in report[phase]['devices'].items():
                device['delta_ms'] = round(device['event_ms']-before[gpu]['event_ms'], 3)
                for section in ('groups', 'stages'):
                    for name, block in device[section].items():
                        block['delta_ms'] = round(block['ms']-before[gpu][section][name]['ms'], 3)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace', type=Path)
    p.add_argument('--baseline', type=Path, help='another raw event log; deltas are candidate minus baseline')
    p.add_argument('--sm', action='append', default=[], metavar='GPU:SM', help='optional label, e.g. --sm 0:89')
    p.add_argument('--window', type=int, help='rows per full window for logs without a plan')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    try:
        sm = dict(tuple(map(int, spec.split(':'))) for spec in args.sm)
        report = profile(args.trace, args.baseline, sm, args.window)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        report.pop('layer_delta_us', None)
        for phase in ('first', 'later'):
            for device in report[phase]['devices'].values():
                del device['stages']
    print(json.dumps(report))


if __name__ == '__main__':
    main()
