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
    from .local_service import check_benchmark_host, report_mask
else:
    from gguf_files import gguf_files
    from local_service import check_benchmark_host, report_mask

IQ_LAYOUTS = {'iq-gate': (512, 2048, 'IQ3_S', 'IQ3_P'), 'iq-down': (2048, 512, 'IQ3_S', 'IQ3_P'),
              'iq-q4': (2048, 512, 'Q4_K single', 'Q4_K pair'),
              'iq-iq4': (2048, 512, 'IQ4_XS single', 'IQ4_XS pair'),
              'iq-q6': (2048, 4096, 'Q6_K pair', 'Q6_K single'),
              'iq-q5': (12288, 2048, 'Q5_K', 'Q5 panel')}
WINDOWS = {f'iq-{stage}{bits}': (m, k, f'Q{bits}_K', 'retained')
           for stage in ('win', 'half') for bits, m, k in [(5,12288,2048),(6,2048,4096)]}
WINDOWS['iq-prefill-gate'] = (512, 2048, 'IQ3_P', 'MMA')
CONTRACTS = {'hc':'hc-packed4-f32-v1', 'q8':'q8x4-digits3-v1', 'hc-panel':'hc-panel-f32-v1',
             **{op: op+'-v1' for op in WINDOWS},
             'verify':'verify-input-f32-v1', **{op: op+'-v1' for op in IQ_LAYOUTS}}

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
    if base.get('projection_cache_mib') != current.get('projection_cache_mib') or base.get('mtp') != current.get('mtp'):
        raise ValueError('Different projection cache or MTP settings')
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


def within_margin(left, right):
    return len(left) == len(right) and all(
        (a['layer'], a['n']) == (b['layer'], b['n']) and a['median_us'] <= 1.03*b['median_us']
        for a, b in zip(left, right))


def stable_gain(left, right):
    """Paired per-round measurements, indexed by layer and token count."""
    if not within_margin(left, right):
        return False
    faster = count = 0
    for a, b in zip(left, right):
        for key in b:
            if key.startswith('us_'):
                count += 1
                faster += a[key] < b[key]
    return count >= 5 and 5*faster >= 3*count


def panel_measurements(runs, choices):
    """Prepacked verification is a storage decision; never set a raw HC ID for it."""
    rows = []
    for choice in choices:
        if choice['op']!='hc':
            continue
        n = choice['n']
        panel = [r for r in runs.get('panels', ()) if r['n']==n]
        raw = [r for r in runs['records'] if r['op']=='hc' and r['n']==n and r['candidate']==choice['candidate']]
        if not panel:
            continue
        elapsed = statistics.fmean(r['median_us'] for r in panel)
        exact = all(r['exact'] for r in panel)
        faster = exact and elapsed < 0.98*choice['median_us'] and stable_gain(panel,raw)
        rows.append(dict(n=n, exact=exact, raw=choice['path'], raw_us=choice['median_us'],
                         panel_us=elapsed, faster=faster))
    return rows


def panel_choices(panels, sm):
    """Before Ada, reserve the optional verification layout only for measured wins."""
    if not 70 <= sm < 89:
        return []
    return [dict(op='hc-panel', m=260, n=p['n'], sizes=[p['n']], retained=1, graph=1,
                 scratch=0, candidate=0, path='panel', static_path=p['raw'],
                 median_us=p['panel_us'], static_us=p['raw_us']) for p in panels if p['faster']]


def select_ops(records, *, stable=False, verify_default=1):
    """Count each measured layer and length once. Never trade output bits for speed."""
    paths = {'hc': {0: 'shared', 1: 'unrolled', 2: 'transpose', 3: 'local'},
             'verify': {0: 'split', 1: 'joined', 2: 'wide'},
             'q8': {0: 'fp32', 1: 'baseline', 2: 'mask', 3: 'pad', 4: 'split', 5: 'wide'}}
    paths.update({op: {0: raw, 1: panel} for op, (_, _, raw, panel) in (IQ_LAYOUTS | WINDOWS).items()})
    groups = {}
    unsafe = set()
    for row in records:
        op, n = row['op'], row['n']
        if op in IQ_LAYOUTS:
            if n not in (2, 3):
                continue
            if not row['exact']:
                unsafe.add(op)  # Both graph shapes share one weight layout.
        row['path'] = paths[op][row['candidate']]
        if op == 'q8' and (n < 1024 or row['path']=='fp32'):
            continue
        bucket = (n <= 2048, n % 64 == 0) if op=='q8' else n
        key = op, row['m'], bucket, row['retained'], row['graph'], row['scratch']
        groups.setdefault(key, {}).setdefault(row['candidate'], []).append(row)

    # IQ3_P replaces the source bank. A win at two rows cannot compensate
    # for a material slowdown at three rows on a machine using both graphs.
    for (op, *_), candidates in groups.items():
        if op in ('iq-gate', 'iq-down') and not within_margin(candidates.get(1, []), candidates.get(0, [])):
            unsafe.add(op)
    choices = []
    for (op, m, _, retained, graph, scratch), candidates in groups.items():
        first = next(iter(candidates.values()))
        sizes = sorted({r['n'] for r in first})
        # Compare within the same arithmetic contract. For Q8, regular
        # tiles and opt-in partial tiles both ship the wide kernel.
        if (op in IQ_LAYOUTS or op in WINDOWS) and candidates.keys() != {0, 1}:
            continue
        static = {'q8':5, 'verify':verify_default}.get(op, 0)
        times = {i: statistics.fmean(r['median_us'] for r in runs)
                 for i, runs in candidates.items() if all(r['exact'] for r in runs)}
        if static not in times:
            raise ValueError(f'{op} static path failed bitwise verification at {sizes}')
        def wins(i, reference):
            if times[i] >= 0.98 * times[reference]:
                return False
            return not stable or stable_gain(candidates[i], candidates[reference])

        prebuilt = min((i for i in times if op!='hc' or i!=3), key=times.get)
        # A separately compiled kernel must also beat the fastest shipping one.
        eligible = [i for i in times if op not in unsafe and wins(i,static)
                    and (op!='hc' or i!=3 or wins(i,prebuilt))]
        winner = min(eligible, key=times.get, default=static)
        choices.append(dict(op=op, m=m, n=sizes[0], sizes=sizes, retained=retained, graph=graph,
                            scratch=scratch, candidate=winner, path=paths[op][winner],
                            static_path=paths[op][static],
                            median_us=times[winner], static_us=times[static], best_prebuilt_us=times[prebuilt],
                            local_us=times.get(3) if op=='hc' else None))
    for c in choices:
        if c['op'] in WINDOWS:
            c['saving_ns'] = round(1000 * (c['static_us'] - c['median_us']))
    for op in IQ_LAYOUTS:
        pair = [c for c in choices if c['op'] == op]
        if sorted(c['n'] for c in pair) == [2, 3]:
            for c in pair:
                c['saving_ns'] = round(1000 * (c['static_us'] - c['median_us']))
        elif pair:
            choices = [c for c in choices if c['op'] != op]
    return choices


def applies(choice):
    # An explicit zero keeps the planner from spending VRAM on a losing layout.
    return 'saving_ns' in choice or choice['path'] != choice['static_path']


def write_ops(path, info):
    sliced = info.get('capture') == 'weight-slice-v1'
    sm = int(info['binding'].split('/')[1][2:])
    # Turing keeps split projections until a calibrated join wins.
    choices = select_ops(info['runs'][0]['records'], stable=sliced, verify_default=int(sm!=75))
    if sm < 80:
        choices = [c for c in choices if c['op'] != 'iq-prefill-gate']
    info.update(choices=choices, contracts=CONTRACTS, minimum_gain=0.02)
    info['operators'] = {
        'hc': dict(n=[2,3], m=[260], k=8192, layout='Q8_0 / packed4 FP32', output='FP32 low and mix',
                   graph=True, scratch=0),
        'q8': dict(n=[1024,4096], m=[8192,12288], k=2048, layout='Q8x4 / 3 digits', output='FP32',
                   graph=False, buckets='n <= 2048 or larger, complete or partial 64-row tile'),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    if sliced:
        info['verify_panel'] = panel_measurements(info['runs'][0], choices)
        choices.extend(panel_choices(info['verify_panel'], sm))
        info['operators']['hc-panel'] = dict(n=[2,3], m=[260], k=8192, layout='Q8_0 / verification panel',
                                             output='FP32 low and mix', graph=True, scratch=0)
        info['operators']['verify'] = dict(n=[2,3], m=[8192,12288], k=2048, layout='Q8x4 + Q8_0 / BF16',
                                          output='FP32', graph=True, scratch=0)
        for op, (m, k, raw, panel) in (IQ_LAYOUTS | WINDOWS).items():
            sizes = sorted({c['n'] for c in choices if c['op']==op})
            if sizes:
                long = op in WINDOWS
                info['operators'][op] = dict(n=sizes, m=[m], k=k, layout=f'{raw} / {panel}',
                                             output='FP32', graph=not long, scratch=96*1024**2 if long else 0)
        choices = [c for c in choices if applies(c)]
        info.update(overrides=len(choices), minimum_win_fraction=0.60, max_shape_slowdown=0.03)
    with path.open('x', encoding='ascii') as dest:
        print(info['binding'], len(choices), file=dest)
        for c in choices:
            print(CONTRACTS[c['op']], *(c[k] for k in ('m','n','retained','graph','scratch')),
                  c.get('saving_ns', c['candidate']), file=dest)
    info['table_sha256'] = digest(path)


def main():
    if __package__:
        from .compare_engines import MATMUL_MODES
    else:
        from compare_engines import MATMUL_MODES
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
    capture = p.add_mutually_exclusive_group()
    capture.add_argument('--state', action='store_true', help='replay QSA and GDN from a private copy of a real state')
    capture.add_argument('--experts', action='store_true', help='only replay resident Q6 or mixed IQ experts (2+ rows)')
    capture.add_argument('--dispatch', action='store_true', help='record actual expert assignments without timing')
    capture.add_argument('--verify', action='store_true', help='replay joined projections at common prefixes of up to 12 rows')
    p.add_argument('--vram-mib', type=int, help='limit the device grant for --dispatch or --verify')
    p.add_argument('--tokens', type=int, default=1, help='maximum output length for --dispatch')
    p.add_argument('--projection-cache-mib', type=int, help='use the live projection and IQ panel planner')
    p.add_argument('--mtp', type=int, choices=range(5), default=0, help='load a native draft window for --dispatch or --experts')
    p.add_argument('--prefix', type=int, default=0, help='tokens cached in a prior request before operator replay')
    p.add_argument('--gpu', type=int, default=0, help='CUDA ordinal after device filtering')
    p.add_argument('--baseline', type=Path, help='paired comparison against a compatible operator report')
    p.add_argument('--bunny', type=Path, metavar='TABLE',
                   help='calibrate HC and verification (2/3 rows), guarded Q8 (32+), export a new local AE_BUNNY_OPS table')
    p.add_argument('--both', action='store_true', help='measure both retained and temporary Q8 with --bunny')
    p.add_argument('--slice', action='store_true', help='sample GGUF projections and embeddings without loading the full model')
    p.add_argument('--cores', type=int, default=4)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.layers = a.layers or ([6,15] if a.bunny else [0,15,38])
    if (a.dispatch or a.experts or a.verify) and (a.bunny or a.temporary):
        p.error('expert capture runs independently of --bunny and --temporary')
    if (a.dispatch or a.verify) and (a.baseline or a.session):
        p.error('--dispatch and --verify take a prompt or source revision without --baseline')
    if a.verify:
        if a.mode!='strict' or (a.rows and (len(a.rows)!=1 or not 2<=a.rows[0]<=12)):
            p.error('--verify uses strict mode and one prefix length in 2..12')
        a.rows = a.rows or [12]
    if a.tokens < 1 or (not a.dispatch and a.tokens!=1):
        p.error('--tokens requires --dispatch and a positive value')
    if a.vram_mib is not None and (a.vram_mib < 1 or not (a.dispatch or a.verify)):
        p.error('--vram-mib requires --dispatch or --verify and a positive value')
    if a.mode=='boost' or a.projection_cache_mib is not None or a.mtp:
        if not (a.dispatch or a.experts) or a.session:
            p.error('Boost, --projection-cache-mib and --mtp need --dispatch or --experts without session replay')
        if a.projection_cache_mib is not None and a.projection_cache_mib < 0:
            p.error('supply a nonnegative cache size')
    if a.slice and (not a.bunny or a.prefix):
        p.error('--slice requires --bunny without a prefix')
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


def run(a, *, env=None, execute=subprocess.run, quiet=False):
    started = time.monotonic()
    environment = os.environ if env is None else env
    dispatch = getattr(a, 'dispatch', False)
    experts = getattr(a, 'experts', False)
    verify = getattr(a, 'verify', False)
    shards = gguf_files(a.weights)
    if not shards:
        raise SystemExit('expected the directory of GGUF shards')
    info = dict(schema='ae.opbench/3', prefix=a.prefix, source_rev=a.source_rev,
                binary_sha256=digest(a.bench), prompt_sha256=digest(a.prompt),
                weights=[dict(file=w.name, bytes=w.stat().st_size, sample_sha256=digest(w,True)) for w in shards],
                cuda_visible_devices=report_mask(environment), cuda_device_order=environment.get('CUDA_DEVICE_ORDER'),
                mode=a.mode, retain=not a.temporary, gpu=a.gpu, layers=a.layers, rounds=a.rounds,
                clock='CUDA event microseconds, eager stream, 20ms minimum warmup, rotating order', runs=[])
    if a.session:
        if info['weights'] != a.shards:
            raise ValueError('weights differ from the captured session')
        info['replay'] = a.replay
    if experts:
        info.update(schema='ae.opbench.experts/1', retain=False,
                    validation='same hidden rows and route order, sampled FP64 GGUF reference')
    if experts or dispatch:
        info.update(projection_cache_mib=a.projection_cache_mib, mtp=a.mtp)
    if dispatch:
        info.update(schema='ae.opbench.dispatch/1', retain=False, clock=None, rounds=0,
                    vram_mib=a.vram_mib, max_tokens=a.tokens)
    if verify:
        info.update(schema='ae.opbench.verify/1', retain=False, vram_mib=a.vram_mib,
                    validation='bitwise comparison with split FP32 projections on each input prefix',
                    clock='CUDA event microseconds, CUDA graph, 20ms minimum warmup, rotating order')
    if a.state:
        info.update(schema='ae.opbench.state/1', retain=False,
                    validation='bitwise output and committed state vs. serial replay',
                    clock=info['clock']+', restore excluded and timed separately')
    if a.bunny:
        info.update(schema='ae.opbench.bunny/1', shapes=a.shapes, retain='both' if a.both else not a.temporary,
                    validation='bitwise operator outputs vs. baseline, valid Q8 prefix, padding untouched',
                    clock='CUDA event microseconds, rotating order, short graphs and eager Q8')
        if a.slice:
            info.update(capture='weight-slice-v1', cores=a.cores,
                        input='token embeddings and per-layer HC output, no hidden-state replay')
    for rows in a.rows:
        cmd = [a.bench.resolve(), a.weights, a.prompt, str(rows), a.mode, *map(str,a.layers),
               '--gpu', str(a.gpu), '--rounds', str(a.rounds)]
        if a.slice:
            cmd.append('--slice')
        if a.cores!=4:
            cmd.extend(['--cores', str(a.cores)])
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
        if dispatch or experts:
            if a.projection_cache_mib is not None:
                cmd.extend(['--projection-cache-mib', str(a.projection_cache_mib)])
            if a.mtp:
                cmd.extend(['--draft', str(a.mtp), '0', str(int(a.mtp==2))])
        if dispatch or verify:
            cmd.extend(['--dispatch', '--tokens', str(a.tokens)] if dispatch else ['--verify'])
            if a.vram_mib is not None:
                cmd.extend(['--vram-mib', str(a.vram_mib)])
        elif experts:
            cmd.append('--experts')
        elif a.state:
            cmd.append('--state')
        elif a.both:
            cmd.append('--both')
        elif not a.temporary:
            cmd.append('--retain')
        check_benchmark_host()
        raw = execute(cmd, env=env, capture_output=True, text=True, encoding='utf8', errors='replace')
        if raw.returncode:
            raise SystemExit(raw.stderr or f'benchmark exited {raw.returncode}')
        records = []
        for record in csv.DictReader(io.StringIO(raw.stdout)):
            if dispatch:
                records.append({**record, 'layer':int(record['layer']), 'rows':int(record['rows'])})
            elif verify:
                records.append({k:(v if k in ('op','implementation') else float(v) if k.endswith('_us') or k=='max_abs' else int(v))
                                for k,v in record.items()})
            elif a.bunny:
                records.append({k:(v if k=='op' else float(v) if '_us' in k or k.startswith('us_') else int(v))
                                for k,v in record.items()})
            else:
                records.append({k:(v if k in ('op','path','reference','routes','committed') else float(v)) for k,v in record.items()})
        if not records:
            raise SystemExit('empty benchmark')
        panels = []
        if a.slice:
            panels = [r for r in records if r['op']=='hc-panel']
            records = [r for r in records if r['op']!='hc-panel']
            rows = records[0]['rows']
            info.update(requested_shapes=a.shapes, shapes=sorted({r['n'] for r in records}))
            if not any(r['op']=='q8' for r in records):
                info['retain'] = False
        info['runs'].append(dict(rows=rows, device=raw.stderr.strip(), records=records))
        if a.slice:
            info['runs'][-1]['panels'] = panels
        if not quiet:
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
    return info

if __name__=='__main__':
    main()
