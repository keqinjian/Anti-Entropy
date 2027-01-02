"""Score the same observed continuation under different Qwen4 prefill kernels."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean
import subprocess
import tempfile

if __package__:
    from .gguf_files import gguf_files
    from .compare_engines import identity
    from .local_service import check_benchmark_host, report_mask
    from .quality_gate import path_misses, path_name
else:
    from gguf_files import gguf_files
    from compare_engines import identity
    from local_service import check_benchmark_host, report_mask
    from quality_gate import path_misses, path_name


def summarize(rows):
    def values(key):
        return [float(r[key]) for r in rows]

    changed = [r for r in rows if r['current_top1'] != r['reference_top1']]
    tv = sorted(values('total_variation'))
    base, test = map(fmean, (values('reference_nll'), values('current_nll')))
    return dict(tokens=len(rows), top1_changed=len(changed),
                bitwise_changed=sum(r['bitwise'] == '0' for r in rows),
                strict_failed=sum(r['strict'] == '0' for r in rows),
                largest_reference_gap=max((float(r['reference_cross_gap_nats']) for r in changed), default=0),
                reference_nll=base, current_nll=test, nll_delta=test-base, perplexity_ratio=math.exp(test-base),
                tv_mean=fmean(tv), tv_p95=tv[math.ceil(.95*len(tv))-1], tv_max=tv[-1],
                logit_rel_l2_max=max(values('logit_rel_l2')),
                kl_forward=fmean(values('kl_reference_to_current_nats')),
                kl_reverse=fmean(values('kl_current_to_reference_nats')))


def paths(stderr, positions, groups):
    """Keep the initial prefill of a span separate from its one-token continuations."""
    events = [json.loads(line) for line in stderr.splitlines() if line.startswith(b'{"prefix":')]
    if events and [r['prefix'] for r in events] != positions:
        raise ValueError('Prefill telemetry does not match the scored prefixes')

    def counts(rows):
        if not rows:
            return None
        result = dict(cached_tokens=rows[0]['cached_tokens'], new_tokens=sum(r['new_tokens'] for r in rows))
        for key in ('prefill_expert_rows', 'prefill_dense_rows'):
            total = Counter()
            for r in rows:
                if r.get(key) is None:  # Older binaries did not report these paths.
                    result[key] = None
                    break
                total.update(r[key])
            else:
                result[key] = dict(total)
        return result

    return {s: dict(start=counts(events[part.start:part.start+1]), follow=counts(events[part.start+1:part.stop]))
            for s, part in groups.items()}


def measure(args):
    positions, groups = [], {}
    required = defaultdict(list)
    for variant, path in args.require_path:
        if variant not in args.compare:
            raise ValueError(f'--require-path variant {variant} is missing from --compare')
        required[variant].append(path_name(path))
    for span in args.span:
        start, count = map(int, span.split(':'))
        if count <= 0 or start <= (positions[-1] if positions else 0):
            raise ValueError('use ascending, disjoint start:count spans')
        groups[span] = slice(len(positions), len(positions)+count)
        positions.extend(range(start, start+count))
    common = ['--gpu', str(args.gpu), '--sgemm', '--projection-cache', '--resume',
              '--ram-mib', str(args.ram_mib)]
    for key, value in [('--vram-mib', args.vram_mib), ('--pinned-mib', args.pinned_mib)]:
        if value is not None:
            common += [key, str(value)]
    for n in positions:
        common += ['--prefix', str(n)]
    report = dict(format='ae.teacher.v1', engine=identity(args.eval, True),
                  weights=[identity(p) for p in gguf_files(args.weights)],
                  prompt_sha256=hashlib.sha256(args.prompt.read_bytes()).hexdigest(),
                  gpu=args.gpu, cuda_visible_devices=report_mask(),
                  cuda_device_order=os.getenv('CUDA_DEVICE_ORDER'),
                  ram_mib=args.ram_mib, vram_mib=args.vram_mib, pinned_mib=args.pinned_mib,
                  reference=f'strict@{args.window}',
                  spans=args.span, comparisons={})
    report['reference_engine'] = identity(args.reference_eval, True) if args.reference_eval else report['engine']
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as folder:
        raw = Path(folder)/'reference.bin'
        def run(action, mode, window):
            check_benchmark_host()
            engine = args.reference_eval if action == 'save' and args.reference_eval else args.eval
            cmd = [engine, args.weights, args.prompt, str(window), action, raw, '--matmul', mode, *common]
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode:
                raise RuntimeError(r.stderr[-1000:].decode(errors='replace'))
            return r.stdout.decode().splitlines(), paths(r.stderr, positions, groups)

        _, report['reference_paths'] = run('save', 'strict', args.window)
        for variant in args.compare:
            mode, _, width = variant.partition('@')
            lines, observed = run('compare', mode, int(width or args.window))
            rows = list(csv.DictReader(lines))
            if [int(r['tokens']) for r in rows] != positions or not rows[-1].get('current_nll'):
                raise ValueError('need an up-to-date evaluator and one real token after the last span')
            result = summarize(rows)
            result['spans'] = {s: summarize(rows[part]) for s, part in groups.items()}
            result['paths'] = observed
            result['required_paths'] = required[variant]
            starts = {s: info['start'] or {} for s, info in observed.items()}
            result['path_misses'] = path_misses(starts, required[variant])
            report['comparisons'][variant] = result
            print(variant, 'top1 changes', result['top1_changed'], 'of', len(rows),
                  'mean TV %.6g, KL %.6g, PPL ratio %.6f' %
                  (result['tv_mean'], result['kl_forward'], result['perplexity_ratio']), flush=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
            if result['path_misses']:
                print(variant, 'missing paths', json.dumps(result['path_misses']), flush=True)
    if any(r['path_misses'] for r in report['comparisons'].values()):
        raise SystemExit(2)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('eval', 'weights', 'prompt', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--reference-eval', type=Path, help='Separate strict reference binary (default: --eval)')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--ram-mib', type=int, default=24576)
    p.add_argument('--vram-mib', type=int)
    p.add_argument('--pinned-mib', type=int)
    p.add_argument('--window', type=int, default=4096)
    p.add_argument('--span', nargs='+', required=True, help='prefix:count, e.g. 4096:64 8192:64')
    p.add_argument('--compare', nargs='+', required=True, help='mode[@window], e.g. strict@1024 compensated')
    p.add_argument('--require-path', nargs=2, action='append', default=[], metavar=('VARIANT', 'FAMILY:PATH'),
                   help='Require a measured path at every span start, e.g. mixed3 expert:i8x3')
    measure(p.parse_args())
