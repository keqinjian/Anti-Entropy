"""Summarize diagnostic Qwen and Flash service logs in microseconds.

Fields are totals per group. Within one stage, copy_wait_us, gpu_us and
cpu_join_us are disjoint parts of routed_us. The copy queue, host activity
and per-device clocks overlap. Missing samples are null. measured_only
totals refer to layers with every stream interval measured.

Qwen paths describe Q or QKVZ and the output projection. input_projection_us
includes companion projections. Bunny selections are process-wide and count
graph capture. qwen_verify counts actual replays. Flash gather overlaps GPU work. The
consumer's remaining read time is part of PLE. Never add these intervals.
Duet front_later_us and tail_later_us accumulate the difference between
host completion times from the same wave start. Hints are inside page reads.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

if __package__:
    from .prefill_profile import STAGES
else:
    from prefill_profile import STAGES


FLASH = ('wall', 'host_wait', 'h2d', 'hc', 'projection', 'gdn', 'index', 'attention',
         'router', 'shared', 'routed', 'merge', 'd2h', 'head', 'graph')
ROWS = {'ae.flash.us': 1, 'ae.flash.verify.us': 2, 'ae.flash.verify3.us': 3,
        'ae.flash.prefill.us': None}
EXPERT = ('expert_bytes', 'cpu_bytes', 'cpu_experts', 'cpu_rows', 'wire_bytes',
          'host_route_wait_us', 'host_slab_wait_us', 'host_read_us', 'cpu_us',
          'routed_us', 'dma_us', 'copy_wait_us', 'gpu_us', 'cpu_join_us')
PATH = ('device', 'op', 'rows', 'projected_rows', 'outputs', 'q8x4', 'cached', 'retained',
        'layout', 'q8_kernel', 'expert_math', 'output_path', 'output_retained')
WAVE = ('front_end', 'tail_start', 'front_rows', 'tail_rows')


def times(names, fields):
    return {name + '_us': float(v) for name, v in zip(names, fields, strict=True)}


def totals(rows):
    def add(values):
        return None if None in values else round(sum(values), 2)
    return {k: add([row[k] for row in rows]) for k in rows[0]}


def projection(fields):
    n, m, packed, cached, retained, layout, kernel, math, *output = fields
    out, kept = (output[0], output[1] == '1') if output else (None, None)
    return (int(n), int(m), packed == '1', cached == '1', retained == '1',
            layout, kernel, math, out, kept)


def wave_cost(fields):
    front, tail, total = map(float, fields)
    paired = front and tail
    return dict(front_us=front or None, tail_us=tail or None, total_us=total,
                front_later_us=max(front - tail, 0) if paired else None,
                tail_later_us=max(tail - front, 0) if paired else None,
                retire_us=total - max(front, tail))


def summarize(lines, layers=False, skip=0):
    qwen, flash, staged = defaultdict(list), defaultdict(list), defaultdict(dict)
    paths, graphs, bunny = defaultdict(list), defaultdict(list), Counter()
    tiles, pending, current, draft, paired, accepted = [], {}, {}, defaultdict(list), [], []
    active, reads, ple = {}, defaultdict(list), []
    waves, pages = defaultdict(list), []
    skipped = requests = 0
    for line in lines:
        if not line.startswith('ae.'):
            continue
        if line.startswith('ae.bunny hit '):
            bunny[line.rstrip()] += 1
            continue
        kind, *f = line.rstrip().split(',')
        if kind == 'ae.layer.tile.us':
            dev, start, n, first, end = map(int, f[:5])
            requests += start == first == 0
        if skip and requests <= skip and kind.startswith(('ae.layer.', 'ae.verify.')):
            continue
        if kind in ('ae.layer.us', 'ae.layer.path'):
            dev, start, n, layer = map(int, f[:4])
            op = 'qsa' if layer % 4 == 3 else 'gdn'
            samples = qwen[dev, start, n, op]
            if kind == 'ae.layer.us':
                samples.append(times(STAGES, f[4:]))
                if layers and dev in active:
                    active[dev]['layers'][layer] = samples[-1].copy()
            else:
                # The path follows its layer in the same stderr write.
                key = (dev, op, n, *projection(f[4:]))
                paths[key].append(samples[-1])
                if layers and dev in active:
                    active[dev]['layers'][layer]['path'] = dict(zip(PATH, key, strict=True))
        elif kind == 'ae.layer.tile.us':
            span, wall, wait = map(float, f[5:])
            tile = dict(device=dev, start=start, rows=n, first=first, end=end,
                        stream_us=span, wall_us=wall, host_wait_us=wait if wait >= 0 else None)
            if layers:
                tile['layers'] = {}
                active[dev] = tile
            tiles.append(tile)
        elif kind == 'ae.layer.skip':
            skipped += 1
        elif kind == 'ae.verify.us':
            graphs[int(f[1])].append(times(('trunk', 'head', 'readback'), f[2:]))
        elif kind in ROWS:
            key = tuple(map(int, f[:3]))
            costs = times(FLASH, f[3:])
            if ROWS[kind] is None:
                pending[key] = costs
            else:
                flash[key + (ROWS[kind],)].append(costs)
        elif kind == 'ae.flash.tile.us':
            dev, first, end, n = map(int, f[:4])
            costs = pending.pop((dev, first, end))
            costs['ple_us'] = float(f[4])
            flash[dev, first, end, n].append(costs)
            current[dev] = (first, end, n, costs)
        elif kind == 'ae.flash.stream.us':
            dev, window, start, n, layer = map(int, f[:5])
            values = [*map(int, f[5:10]), *map(float, f[10:])]
            row = {k: v if v >= 0 else None for k, v in zip(EXPERT, values, strict=True)}
            first, end, tile_rows, costs = current[dev]
            if n != tile_rows or not first <= layer < end:
                raise ValueError('stream sample outside its stage')
            batch = staged[dev, window, start, n]
            batch.setdefault('stage', dict(first=first, end=end, **costs))
            batch.setdefault('layers', {})[layer] = row
        elif kind in ('ae.flash.draft.us', 'ae.flash.follow.us'):
            draft[kind.split('.')[2]].append(float(f[1]))
        elif kind in ('ae.flash.read.us', 'ae.flash.gather.us'):
            op = kind.split('.')[2]
            reads[op].append(dict(rows=int(f[1]), misses=int(f[2]), **times((op,), f[3:])))
        elif kind == 'ae.flash.ple.us':
            ple.append(dict(ple_us=float(f[1])))
        elif kind == 'ae.flash.pages.us':
            start, n, misses, unique, hinted = map(int, f[:5])
            pages.append(dict(start=start, rows=n, misses=misses, new_pages=unique, hinted_pages=hinted,
                              **times(('total', 'hint', 'join'), f[5:])))
        elif kind == 'ae.flash.duet.us':
            waves[tuple(map(int, f[:4]))].append(wave_cost(f[4:]))
        elif kind == 'ae.flash.pair.us':
            paired.append(times(('trunk', 'head', 'commit'), f[2:]))
        elif kind == 'ae.flash.accept':
            accepted.append(tuple(map(int, f[1:3])))
    if pending:
        raise ValueError('incomplete Flash prefill timing')
    if skip and requests <= skip:
        raise ValueError('need a serial Qwen prefill tile at offset zero after skipped requests')
    if not (qwen or graphs or bunny or flash or paired or draft or reads or ple or pages or waves):
        raise ValueError('no timing markers found')

    result = dict(schema='ae.wait_profile/1', scope=__doc__.strip())
    if qwen:
        result['qwen'] = [dict(device=d, start=s, rows=n, op=op, samples=len(v), **totals(v))
                          for (d, s, n, op), v in qwen.items()]
        result.update(qwen_tiles=tiles, skipped_tiles=skipped)
    if paths:
        result['qwen_paths'] = [dict(zip(PATH, key, strict=True), calls=len(v), **totals(v))
                                for key, v in paths.items()]
    if graphs:
        result['qwen_verify'] = [dict(rows=n, replays=len(v), **totals(v))
                                 for n, v in sorted(graphs.items())]
    if bunny:
        result['bunny'] = []
        for line, count in bunny.items():
            fields = (part.split('=', 1) for part in line.split()[2:])
            entry = {k: v if k == 'op' else int(v) for k, v in fields}
            result['bunny'].append(dict(selections=count, **entry))
    if flash:
        result['flash'] = [dict(device=d, first=i, end=j, rows=n, samples=len(v), **totals(v))
                           for (d, i, j, n), v in flash.items()]
    if staged:
        result['stream'] = []
        for (dev, window, start, n), batch in staged.items():
            rows = batch['layers']
            covered = [r for r in rows.values() if r['gpu_us'] is not None]
            item = dict(device=dev, window=window, start=start, rows=n, stage=batch['stage'],
                        staged_layers=len(rows), measured_layers=len(covered),
                        **totals(list(rows.values())))
            if len(covered) < len(rows):
                item['measured_only'] = totals(covered) if covered else None
            if layers:
                item['layers'] = rows
            result['stream'].append(item)
    if paired or draft:
        result['draft'] = {k: dict(samples=len(v), us=round(sum(v), 2)) for k, v in draft.items()}
    for op, rows in reads.items():
        result['flash_' + op] = dict(samples=len(rows), **totals(rows))
    if ple:
        result['flash_ple'] = dict(samples=len(ple), **totals(ple))
    if pages:
        result['flash_pages'] = pages
    if waves:
        result['flash_duet'] = [dict(zip(WAVE, key, strict=True), waves=len(v), **totals(v))
                                for key, v in waves.items()]
    if paired:
        result['verify'] = dict(batches=len(paired), **totals(paired))
        if len(accepted) == len(paired):
            result['verify'].update(rows=sum(n for n, _ in accepted),
                                    verified_tokens=sum(1 + hits for _, hits in accepted))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--layers', action='store_true', help='include individual Qwen and staged Flash layers')
    parser.add_argument('--skip', type=int, default=0,
                        help='exclude initial serial Qwen requests with offset-zero tile markers')
    args = parser.parse_args()
    with args.trace.open(encoding='utf-8-sig') as lines:
        report = summarize(lines, args.layers, args.skip)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    else:
        print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
