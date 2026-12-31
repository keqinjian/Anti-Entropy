"""Archive one operator sweep with workload, build and GPU identity. No prompt or tensor dumps."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import os
import statistics
import tempfile
import time

if __package__:
    from .gguf_files import gguf_files
    from .compare_engines import MATMUL_MODES
    from .local_service import check_benchmark_host
else:
    from gguf_files import gguf_files
    from compare_engines import MATMUL_MODES
    from local_service import check_benchmark_host

def digest(path, partial=False):
    with path.open('rb') as f:
        h = hashlib.sha256()
        if partial:
            for p in (0, path.stat().st_size // 2, max(0, path.stat().st_size - 1048576)):
                f.seek(p)
                h.update(f.read(1048576))
        else:
            for b in iter(lambda: f.read(1048576), b''):
                h.update(b)
        return h.hexdigest()

def compare(base, current):
    for field in ('schema', 'prompt_sha256', 'weights', 'retain', 'gpu', 'mode', 'clock', 'layers', 'rounds'):
        if base[field] != current[field]:
            raise ValueError(f'Baseline differs in {field}')
    state = current['schema']=='ae.opbench.state/1'
    if base.get('replay') != current.get('replay'):
        raise ValueError('Different service traces or tiles')
    if base.get('prefix', 0) != current['prefix']:
        raise ValueError('Different live prefix lengths')
    if [r['rows'] for r in base['runs']] != [r['rows'] for r in current['runs']]:
        raise ValueError('Different prefill lengths')
    summary = []
    for prev, now in zip(base['runs'], current['runs']):
        if prev['device'] != now['device']:
            raise ValueError('Different device, CUDA version or token sequence')

        def index(run):
            return {(r['layer'], r['op'], r['path']): r for r in run['records']}

        a, b = index(prev), index(now)
        if a.keys() != b.keys():
            raise ValueError('Different operator coverage')
        for key, r in b.items():
            old = a[key]
            identity = ('prefix','reference','committed') if state else ('n','m','k','reference','routes')
            if any(old[k]!=r[k] for k in identity):
                raise ValueError(f'Incompatible reference, state or routes at {key}')
            pair = dict(rows=now['rows'], layer=int(r['layer']), op=r['op'], path=r['path'],
                        median_speedup=old['median_us']/r['median_us'],
                        p95_speedup=old['p95_us']/r['p95_us'])
            pair['prefix'] = current['prefix']
            if not state:
                pair['rel_l2'] = r['rel_l2']
                pair['fp64_sample_rel_l2'] = r['fp64_sample_rel_l2']
            summary.append(pair)
    return summary


def replay_turn(a):
    """Reconstruct the request's actual token span from the service ledger."""
    report = json.loads(a.session.read_text(encoding='utf-8'))
    name = report.get('exported_turn')
    if report.get('format') != 'ae.session.v1' or not name:
        raise ValueError('use a session_bench.py report made with --export-turn')
    row = report['requests'][name]
    body = row['replay_body']
    if hashlib.sha256(body.encode()).hexdigest() != row['input_sha256']:
        raise ValueError('request contents differ from session')
    ledger = row['engine']
    window = report['plan']['prefill_window']
    chunks = ledger['prefill_chunks']
    total = sum(rows * count for rows, count in chunks)
    if not 0 <= a.tile < sum(count for _, count in chunks) or total != row['new_tokens']:
        raise ValueError('tile outside recorded prefill chunks')
    index, offset = a.tile, 0
    for rows, count in chunks:
        offset += min(index, count) * rows
        if index < count:
            break
        index -= count
    if not 0 <= offset < row['new_tokens'] or ledger['input_tokens'] != ledger['cached_tokens'] + row['new_tokens']:
        raise ValueError('tile outside measured uncached span')
    a.prefix = ledger['cached_tokens'] + offset
    a.rows = [rows]
    a.source_rev = report['source_rev']
    a.replay = dict(turn=name, tile=a.tile, window=window, input_tokens=ledger['input_tokens'],
                    cached_tokens=ledger['cached_tokens'], input_sha256=row['input_sha256'],
                    scenario_sha256=report['scenario_sha256'], original_matmul=report['matmul'])
    a.replay.update(prefill_chunks=chunks, reference='single-gpu-strict', history='prefill')
    if a.decode_history:
        plan = report['plan']
        if report['matmul'] != 'strict' or plan['parallel'] != 1:
            raise ValueError('decode history requires a strict single-lane recording')
        history, cached = [], 0
        for turn in ('inspect','review','patch','small','medium'):
            entry = report['requests'][turn]['engine']
            if entry['cached_tokens'] != cached:
                raise ValueError('history requires contiguous prefix hits')
            if turn == name:
                break
            history.append([entry[k] for k in ('input_tokens','output_tokens','max_tokens',
                                               'proposed','accepted','verified_batches')])
            cached = entry['input_tokens'] + entry['output_tokens'] - 1
        a.replay.update(history='decode', turns=history,
                        draft=[plan['mtp_max'], plan['lookup_max'], int(plan['adaptive_mtp'])])
    a.shards = [dict(file=w['name'], bytes=w['bytes'], sample_sha256=w['sampled_sha256'])
                for w in report['weights']]
    request = dict(model='qwen4-35b-a3b', temperature=0, **json.loads(body))
    return json.dumps(request, ensure_ascii=False, sort_keys=True).encode('utf-8')


def select_ops(records):
    """Count each measured layer and length once. Never trade output bits for speed."""
    paths = {'hc': {0: 'shared', 1: 'unrolled', 2: 'transpose', 3: 'local'},
             'q8': {0: 'fp32', 1: 'baseline', 2: 'mask', 3: 'pad', 4: 'split', 5: 'wide'}}
    groups = {}
    for row in records:
        op, n = row['op'], row['n']
        row['path'] = paths[op][row['candidate']]
        if op == 'q8' and (n < 1024 or row['path']=='fp32'):
            continue
        bucket = n if op=='hc' else (n <= 2048, n % 64 == 0)
        key = op, row['m'], bucket, row['retained'], row['graph'], row['scratch']
        groups.setdefault(key, {}).setdefault(row['candidate'], []).append(row)

    choices = []
    for (op, m, _, retained, graph, scratch), candidates in groups.items():
        first = next(iter(candidates.values()))
        sizes = sorted({r['n'] for r in first})
        # Compare within the same arithmetic contract. For Q8, regular
        # tiles and opt-in partial tiles both ship the wide kernel.
        static = 0 if op=='hc' else 5
        times = {i: statistics.fmean(r['median_us'] for r in runs)
                 for i, runs in candidates.items() if all(r['exact'] for r in runs)}
        if static not in times:
            raise ValueError(f'{op} static path failed bitwise verification at {sizes}')
        prebuilt = min((i for i in times if op!='hc' or i!=3), key=times.get)
        winner = min(times, key=times.get)
        if winner != prebuilt and times[winner] >= 0.98 * times[prebuilt]:
            winner = prebuilt
        if times[winner] >= 0.98 * times[static]:
            winner = static
        choices.append(dict(op=op, m=m, n=sizes[0], sizes=sizes, retained=retained, graph=graph,
                            scratch=scratch, candidate=winner, path=paths[op][winner],
                            static_path=paths[op][static],
                            median_us=times[winner], static_us=times[static], best_prebuilt_us=times[prebuilt],
                            local_us=times.get(3) if op=='hc' else None))
    return choices


def write_ops(path, info):
    contracts = {'hc':'hc-packed4-f32-v1', 'q8':'q8x4-digits3-v1'}
    choices = select_ops(info['runs'][0]['records'])
    info.update(choices=choices, contracts=contracts, minimum_gain=0.02)
    info['operators'] = {
        'hc': dict(n=[2,3], m=[260], k=8192, layout='Q8_0 / packed4 FP32', output='FP32 low and mix',
                   graph=True, scratch=0),
        'q8': dict(n=[1024,4096], m=[8192,12288], k=2048, layout='Q8x4 / 3 digits', output='FP32',
                   graph=False, buckets='n <= 2048 or larger, complete or partial 64-row tile'),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='ascii') as dest:
        print(info['binding'], len(choices), file=dest)
        for c in choices:
            print(contracts[c['op']], *(c[k] for k in ('m','n','retained','graph','scratch','candidate')),
                  file=dest)
    info['table_sha256'] = digest(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bench', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--prompt', type=Path, default=Path(__file__).resolve().parents[1]/'docs'/'architecture.md')
    source.add_argument('--source-rev', help='use the long session corpus from a fixed Git revision')
    source.add_argument('--session', type=Path, help='replay a public benchmark request exported with --export-turn')
    p.add_argument('--decode-history', action='store_true',
                   help='regenerate earlier answers and check cache boundaries, tokens and draft totals')
    p.add_argument('--tile', type=int, default=0, help='zero-based window to measure in --session')
    p.add_argument('--rows', type=int, nargs='+')
    p.add_argument('--layers', type=int, nargs='+')
    p.add_argument('--rounds', type=int, default=9)
    p.add_argument('--mode', choices=MATMUL_MODES, default='strict')
    p.add_argument('--temporary', action='store_true', help='include weight expansion in the candidate')
    p.add_argument('--state', action='store_true', help='replay QSA and GDN from a private copy of a real state')
    p.add_argument('--prefix', type=int, default=0, help='tokens cached in a prior request before operator replay')
    p.add_argument('--gpu', type=int, default=0, help='CUDA ordinal after device filtering')
    p.add_argument('--baseline', type=Path, help='paired comparison against a compatible operator report')
    p.add_argument('--bunny', type=Path, metavar='TABLE',
                   help='calibrate HC (2/3 rows) and guarded Q8 (32+), export a new local AE_BUNNY_OPS table')
    p.add_argument('--both', action='store_true', help='measure both retained and temporary Q8 with --bunny')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.layers = a.layers or ([6,15] if a.bunny else [0,15,38])
    if a.both and (not a.bunny or a.temporary):
        p.error('--both requires --bunny and excludes --temporary')
    if a.bunny:
        if a.state or a.baseline or a.session:
            p.error('--bunny uses one live projection sweep without --state, --session or --baseline')
        if a.bunny.exists() or a.bunny.resolve()==a.out.resolve():
            p.error('--bunny needs a fresh table path distinct from --out')
        a.shapes = sorted(set(a.rows or ([2,3,2048,4096] if a.mode=='guarded' else [2,3])))
        if any(n not in (2,3) and not 32 <= n <= 4096 for n in a.shapes):
            p.error('--bunny accepts HC rows 2/3 and Q8 rows 32..4096')
        size = max(a.shapes)
        if size >= 32 and (a.mode!='guarded' or max(a.layers)>=16):
            p.error('Q8 calibration needs --mode guarded and --layers in 0..15')
        a.rows = [max(1024, (size + 63)//64*64) if size >= 32 else 32]
    if a.state and (a.mode!='strict' or a.temporary):
        p.error('--state uses strict mode and excludes projections from timing')
    if a.mode=='strict' and a.temporary:
        p.error('strict baseline already includes temporary expansion')
    if a.session:
        if a.prefix or a.rows:
            p.error('--session derives prefix and rows from the selected tile')
        with tempfile.TemporaryDirectory() as folder:
            a.prompt = Path(folder)/'request.json'
            a.prompt.write_bytes(replay_turn(a))
            return run(a)
    if a.tile or a.decode_history:
        p.error('--tile and --decode-history require --session')
    a.rows = a.rows or [256,1024,4096]
    if a.prefix<0 or a.prefix+max(a.rows)>=262144:
        p.error('leave room for the replay window and one output token after --prefix')
    if a.source_rev:
        if __package__:
            from .session_bench import material
        else:
            from session_bench import material
        with tempfile.TemporaryDirectory() as folder:
            a.prompt = Path(folder)/'corpus.txt'
            a.prompt.write_bytes(material(a.source_rev, True).encode('utf-8'))
            return run(a)
    run(a)


def run(a):
    started = time.monotonic()
    shards = gguf_files(a.weights)
    if not shards:
        raise SystemExit('expected the directory of GGUF shards')
    info = dict(schema='ae.opbench/3', prefix=a.prefix, source_rev=a.source_rev,
                binary_sha256=digest(a.bench), prompt_sha256=digest(a.prompt),
                weights=[dict(file=w.name, bytes=w.stat().st_size, sample_sha256=digest(w,True)) for w in shards],
                cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'), cuda_device_order=os.getenv('CUDA_DEVICE_ORDER'),
                mode=a.mode, retain=not a.temporary, gpu=a.gpu, layers=a.layers, rounds=a.rounds,
                clock='CUDA event microseconds, eager stream, 20ms minimum warmup, rotating order', runs=[])
    if a.session:
        if info['weights'] != a.shards:
            raise ValueError('weights differ from the captured session')
        info['replay'] = a.replay
    if a.state:
        info.update(schema='ae.opbench.state/1', retain=False,
                    validation='bitwise output and committed state vs. serial replay',
                    clock=info['clock']+', restore excluded and timed separately')
    if a.bunny:
        info.update(schema='ae.opbench.bunny/1', shapes=a.shapes, retain='both' if a.both else not a.temporary,
                    validation='bitwise HC low+mix and valid Q8 prefix vs. complete tiles, padding untouched',
                    clock='CUDA event microseconds, rotating order, HC graph (24 norm+low+mix), Q8 eager')
    for rows in a.rows:
        cmd = [a.bench.resolve(), a.weights, a.prompt, str(rows), a.mode, *map(str,a.layers),
               '--gpu', str(a.gpu), '--rounds', str(a.rounds)]
        if a.session:
            cmd.extend(['--chat', str(a.replay['input_tokens']), str(a.replay['window'])])
            if a.decode_history:
                cmd.extend(['--draft', *map(str,a.replay['draft'])])
                for turn in a.replay['turns']:
                    cmd.extend(['--turn', *map(str,turn)])
        if a.prefix:
            cmd.extend(['--prefix',str(a.prefix)])
        if a.bunny:
            for shape in a.shapes:
                cmd.extend(['--bunny', str(shape)])
        if a.state:
            cmd.append('--state')
        elif a.both:
            cmd.append('--both')
        elif not a.temporary:
            cmd.append('--retain')
        check_benchmark_host()
        raw = subprocess.run(cmd, capture_output=True, text=True, encoding='utf8', errors='replace')
        if raw.returncode:
            raise SystemExit(raw.stderr or f'benchmark exited {raw.returncode}')
        records = []
        for record in csv.DictReader(io.StringIO(raw.stdout)):
            if a.bunny:
                records.append({k:(v if k=='op' else float(v) if '_us' in k or k.startswith('us_') else int(v))
                                for k,v in record.items()})
            else:
                records.append({k:(v if k in ('op','path','reference','routes','committed') else float(v)) for k,v in record.items()})
        if not records:
            raise SystemExit('empty benchmark')
        info['runs'].append(dict(rows=rows, device=raw.stderr.strip(), records=records))
        print(rows, len(records), 'records', flush=True)
    if a.bunny:
        info['binding'], = (line.split('=',1)[1] for line in raw.stderr.splitlines()
                            if line.startswith('bunny_binding=bunny-ops-v1/'))
        write_ops(a.bunny, info)
        info['calibration_seconds'] = time.monotonic() - started
    if a.baseline:
        info['comparison'] = compare(json.loads(a.baseline.read_text(encoding='utf8')), info)
        info['baseline_sha256'] = digest(a.baseline)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(info, indent=2, ensure_ascii=False)+'\n', encoding='utf8')

if __name__=='__main__':
    main()
