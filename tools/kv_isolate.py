"""Locate Flash KV rounding sensitivity on frozen quality_gate requests, one private server.

Pass ae serve options after --. Default: restore one layer at a time in a rounded
history. Use --scan single for the inverse test or --int8 for three extra probes.
Use --scope for FP16 and INT8 position ranges, or --scope fp16-heads / int8-heads
to protect each physical KV head individually. --scope margins records the top
eight scores. --scope routes requires a single 1232-token prefill (--window 4096)
and replays the first request's router scores on selected layers and rows.
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

if __package__:
    from . import quality_gate as gate
    from .local_service import launch
else:
    import quality_gate as gate
    from local_service import launch


REVISION = '99f7296'
TARGET, CONTROL = 'lookup/plan', 'tool/replies'
LAYERS = tuple(range(3, 48, 4))
ALL = (1 << len(LAYERS)) - 1
PROMPT = 1232


def tasks():
    suite = gate.suite(REVISION)
    return {key: suite[key] for key in (TARGET, CONTROL)}


def first_difference(a, b):
    """Zero-based visible character index, not a token or logit divergence."""
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def numeric(value):
    # Both fixed fixtures contain only numbers and zero-padded run numbers.
    if isinstance(value, list):
        return [numeric(v) for v in value]
    if isinstance(value, (int, float)) or isinstance(value, str) and value.isdecimal():
        return value
    return None


def exercise(server, path, cases, scan, int8, scope=None):
    plan = server.plan or {}
    if (server.model != 'qwen3.8-flash-next-q8g' or plan.get('kv_format') != 'f32'
            or plan.get('prefix_cache') or plan.get('parallel') != 1):
        raise ValueError('Expected Flash, FP32 storage, one lane and --no-prefix-cache')
    records, originals, seen = {}, {}, {}
    start = time.perf_counter()

    def probe(name, mode, k, v, task=TARGET, repeat=False, *, prefix=0, end=0, protect=0, freeze=0):
        config = (mode, k, v, prefix, end, protect) if scope else (mode, k, v)
        key = task, config, freeze
        if not repeat and key in seen:
            return seen[key]
        if scope == 'routes':
            (path.parent / 'control').write_text(str(freeze), encoding='ascii')
            for log in path.parent.glob('layer[0-9]*'):
                log.write_text('', encoding='ascii')
        path.write_text(' '.join(map(str, config)) + '\n', encoding='ascii')
        prompt, expected = cases[task]
        # LocalService supplies temperature=0, matching quality_gate's original body.
        body = dict(prompt, max_tokens=512, reasoning_effort='off',
                    stream=True, stream_options={'include_usage': True})
        row, reply = gate.capture(server, start, name, body)
        if row.get('error'):
            raise RuntimeError(f"{name}: {row['error']}")
        usage = row['usage'] or {}
        if usage.get('prompt_tokens_details', {}).get('cached_tokens') != 0:
            raise RuntimeError(f'{name}: missing usage or prefix reuse')
        if scope and usage['prompt_tokens'] != PROMPT:
            raise RuntimeError(f'{name}: expected {PROMPT} input tokens for scope probes')
        check = row.copy()
        verdict = gate.assess(check, reply, prompt, expected)
        actual = check.get('actual')
        if task == TARGET and isinstance(actual, dict):
            actual = {key: numeric(actual[key]) for key in expected if key in actual}
        else:
            actual = numeric(actual)
        text = reply['content']
        original = originals.setdefault(task, text)
        row.update(task=task, mode=mode, kmask=k, vmask=v, verdict=verdict, ok=verdict == 'pass',
                   actual=actual, first_diff_char=first_difference(original, text))
        if scope:
            row.update(prefix=prefix, end=end, protect=protect)
        if scope in ('margins', 'routes'):
            scores = (path.parent / 'scores.txt').read_text().splitlines()
            row['top8'] = [[int(cols[0]), {int(i): float(s) for i, s in zip(cols[1::2], cols[2::2])}]
                           for cols in map(str.split, scores)]
            if not scores:
                raise RuntimeError('No target logits')
        if scope == 'routes':
            row['frozen_layers'] = freeze % 100
            row['replaced'] = ('all', 'changed', 'unchanged')[freeze // 100]
            row['router_set_changes'] = [int((path.parent / f'layer{i}').read_text()) for i in range(48)]
        records[name] = seen[key] = row
        print(name, verdict, json.dumps(actual), 'first_diff_char', row['first_diff_char'], flush=True)
        return row

    checks, summary = scope_scan(probe, scope) if scope else layer_scan(probe, scan, int8)
    for initial in checks:
        again = probe(initial['name'] + '_repeat', initial['mode'], initial['kmask'], initial['vmask'], repeat=True)
        if again['output_sha256'] != initial['output_sha256'] or again['finish'] != initial['finish']:
            raise RuntimeError(f"{initial['name']}: inconsistent replay")
    stats, drained, balanced = gate.ledger_check(server, records)
    if not drained or not balanced or stats['reasoning_tokens'] or any('error' in r for r in records.values()):
        raise RuntimeError('Request ledger mismatch or unexpected reasoning')
    summary.update(requests=len(records), elapsed_s=round(time.perf_counter()-start, 3))
    return dict(model=server.model, summary=summary, records=records, startup_s=server.startup,
                plan={k: plan.get(k) for k in ('matmul', 'kv_format', 'parallel', 'context_per_lane', 'graph',
                                              'prefill_window', 'mtp_max', 'prefix_cache')})


def scope_scan(probe, scope):
    modes = {'fp16': 1, 'int8': 2}
    if scope == 'routes':
        checks = [probe('fp32', 0, 0, 0)]
        for name, mode in modes.items():
            checks.append(probe(name, mode, ALL, ALL))
            for depth in (8, 24, 48):
                probe(f'{name}_fix{depth}', mode, ALL, ALL, freeze=depth)
            for code, subset in enumerate(('changed', 'unchanged'), 1):
                probe(f'{name}_{subset}8', mode, ALL, ALL, freeze=code*100+8)
        return checks, dict(scope=scope, prompt_tokens=PROMPT)
    if scope == 'margins':
        checks = [probe('fp32', 0, 0, 0)]
        for name, mode in modes.items():
            checks.append(probe(name, mode, ALL, ALL))
            probe(name+'_k', mode, ALL, 0)
            probe(name+'_v', mode, 0, ALL)
            probe(name+'_keep7', mode, ALL ^ 2, ALL ^ 2)
            probe(name+'_only3', mode, 1, 1)
            probe(name+'_quarter_1', mode, ALL, ALL, prefix=308, end=616)
        return checks, dict(scope=scope, prompt_tokens=PROMPT)
    if scope != 'ranges':
        name = scope.removesuffix('-heads')
        modes = {name: modes[name]}
    checks = [probe('fp32', 0, 0, 0)]
    checks.extend(probe(name, mode, ALL, ALL) for name, mode in modes.items())
    ranges = dict(keep_first4=(4, 0), keep_last64=(0, PROMPT-64), keep_both=(4, PROMPT-64),
                  prompt_only=(0, PROMPT), generation_only=(PROMPT, 0))
    ranges.update({f'quarter_{i}': (PROMPT*i//4, PROMPT*(i+1)//4) for i in range(4)})
    changed = {}
    for ref in checks[1:]:
        name, mode = ref['name'], ref['mode']
        rows = []
        if scope == 'ranges':
            for label, (start, end) in ranges.items():
                rows.append(probe(f'{name}_{label}', mode, ALL, ALL, prefix=start, end=end))
            # Bit 2*i+h protects KV head h of LAYERS[i].
            heads = {f'keep_h{h}': sum(1 << (2*i+h) for i in range(len(LAYERS))) for h in (0, 1)}
            heads.update(keep_l47_h0=1 << (2*11), keep_l7_h01=3 << (2*1))
        else:
            heads = {f'keep_l{layer}_h{h}': 1 << (2*i+h) for i, layer in enumerate(LAYERS) for h in (0, 1)}
        for label, mask in heads.items():
            rows.append(probe(f'{name}_{label}', mode, ALL, ALL, protect=mask))
        changed[name] = [r['name'] for r in rows if r['ok'] != ref['ok']]
    return checks, dict(scope=scope, prompt_tokens=PROMPT, changed_verdict=changed)


def layer_scan(probe, scan, int8):
    base = probe('fp32', 0, 0, 0)
    half = probe('fp16', 1, ALL, ALL)
    probe('fp16_k', 1, ALL, 0)
    probe('fp16_v', 1, 0, ALL)
    control = probe('control_fp32', 0, 0, 0, CONTROL)
    control_half = probe('control_fp16', 1, ALL, ALL, CONTROL)

    # Find one adjacent prefix transition. Effects need not be monotone.
    metric = 'ok' if base['ok'] != half['ok'] else 'output_sha256'
    boundary = None
    if base[metric] != half[metric]:
        low, high = 0, len(LAYERS)
        while high - low > 1:
            mid = (low + high) // 2
            mask = (1 << mid) - 1
            if probe(f'prefix_{mid}', 1, mask, mask)[metric] == base[metric]:
                low = mid
            else:
                high = mid
        boundary = LAYERS[low]
        suffix = ALL ^ ((1 << (len(LAYERS)//2)) - 1)
        probe('upper_half', 1, suffix, suffix)

    def layer_test(kind, layer):
        bit = 1 << LAYERS.index(layer)
        mask = bit if kind == 'single' else ALL ^ bit
        return probe(f'{kind}_{layer}', 1, mask, mask)

    sweep = {layer: layer_test(scan, layer) for layer in LAYERS}
    reference = base if scan == 'single' else half
    changed = [layer for layer, row in sweep.items() if row['ok'] != reference['ok']]
    inverse = 'restore' if scan == 'single' else 'single'
    # Keep the whole trial within ae's 32-entry request ledger.
    candidates = list(dict.fromkeys(([boundary] if boundary is not None else []) + changed))
    paired = {layer: layer_test(inverse, layer) for layer in candidates[:4]}
    if int8:
        probe('int8', 2, ALL, ALL)
        probe('int8_k', 2, ALL, 0)
        probe('int8_v', 2, 0, ALL)
    summary = dict(control_equal=control['output_sha256'] == control_half['output_sha256'],
                   prefix_metric=metric, prefix_transition_layer=boundary, scan=scan, changed_verdict_layers=changed,
                   sweep={i: r['name'] for i, r in sweep.items()}, paired={i: r['name'] for i, r in paired.items()})
    return (base, half), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ('ae', 'weights', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=32768)
    parser.add_argument('--scan', choices=('restore', 'single'), default='restore')
    parser.add_argument('--int8', action='store_true')
    parser.add_argument('--scope', nargs='?', const='ranges', choices=('ranges', 'routes', 'margins', 'fp16-heads', 'int8-heads'))
    parser.add_argument('options', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new --out path')
    if '--no-prefix-cache' not in args.options:
        args.options.append('--no-prefix-cache')
    cases = tasks()
    with TemporaryDirectory(prefix='ae-kv-') as directory:
        path = Path(directory) / 'audit.txt'
        path.write_text('0 0 0 0 0 0\n' if args.scope else '0 0 0\n', encoding='ascii')
        env = {**os.environ, 'AE_KV_AUDIT': str(path.resolve())}
        if args.scope == 'routes':
            env['AE_KV_ROUTES'] = str(path.parent)
        if args.scope in ('margins', 'routes'):
            env['AE_KV_SCORES'] = str(path.parent / 'scores.txt')
        with launch(args, env=env) as server:
            report = exercise(server, path, cases, args.scan, args.int8, args.scope)
    report.update(source_rev=REVISION, material=gate.digest(cases), ae_sha256=gate.identity(args.ae, True)['sha256'],
                  expected={name: value for name, (_, value) in cases.items()}, bit_layers=LAYERS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['summary']))


if __name__ == '__main__':
    main()
