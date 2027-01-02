"""Compare Flash Boost with Strict on fixed source tokens using ae_prefill_eval.

A span of 21000:64 scores the next original token after prefixes 21000
through 21063. The next span at 25159 adds a full 4096-row window.
With --strict-window 1536 a third run changes only the Strict window.
"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from .gguf_files import gguf_files
    from .compare_engines import identity
    from .local_service import check_benchmark_host, report_mask
    from .teacher_forcing import summarize
else:
    from gguf_files import gguf_files
    from compare_engines import identity
    from local_service import check_benchmark_host, report_mask
    from teacher_forcing import summarize


def spans(specs, context):
    positions, groups = [], {}
    for spec in specs:
        start, count = map(int, spec.split(':'))
        if count < 1 or start <= (positions[-1] if positions else 0) or start + count > context:
            raise ValueError('Expected increasing disjoint prefix:count spans within context')
        groups[spec] = slice(len(positions), len(positions) + count)
        positions.extend(range(start, start + count))
    return positions, groups


def trace(stderr, positions, recipe, window):
    """Match kernel dispatches to the committed prefill, including unscored rows."""
    mode = 3 if recipe == 'flash-iq' else 0
    previous = 0
    samples, batches, seen = [], [], []
    calls = Counter()
    for line in stderr.splitlines():
        if line.startswith(b'ae.flash.iq,'):
            width, mask = map(int, line.split(b',')[1:3])
            if mask & ~mode:
                raise ValueError(f'Unexpected IQ mask {mask} for requested mode {mode}')
            calls[width, mask] += 1
        elif line.startswith(b'{"prefix":'):
            event = json.loads(line)
            n, fresh = event['prefix'], event['new_tokens']
            if event.get('matmul') != recipe:
                raise ValueError(f'Expected {recipe} at prefix {n}')
            chunks = event['chunks']
            if (event['cached_tokens'] != previous or n != previous + fresh or
                    sum(width * count for width, count in chunks) != fresh):
                raise ValueError(f'Flash append mismatch at prefix {n}')
            if fresh > 1:
                coverage = {}
                for width in sorted({w for w, _ in calls}):
                    work = {m: calls[width, m] for m in range(4)}
                    gate, down = work[1] + work[3], work[2] + work[3]
                    if not sum(work.values()) or (mode & 1 and not gate) or (mode & 2 and not down):
                        raise ValueError(f'Missing IQ dispatch audit for {width} rows at prefix {n}')
                    coverage[width] = dict(calls=sum(work.values()), gate_up=gate, down=down)
                # The device may split a logical 4096-token append into two
                # physical 2048-token passes. The audit logs every MoE layer.
                expected = sum(w * count for w, count in chunks if w >= 64)
                if sum(w * row['calls'] for w, row in coverage.items()) != 48 * expected:
                    raise ValueError(f'Unexpected physical IQ coverage at prefix {n}: {coverage}')
                batches.append(dict(prefix=n, cached=previous, fresh=fresh, window=event['prefill_window'],
                                    chunks=chunks, iq=coverage))
            seen.append(n)
            samples.append(event['sample'])
            previous = n
            calls.clear()
    if seen != positions or calls:
        raise ValueError('Incomplete Flash prefix trace')
    if not any(b['iq'] for b in batches):
        raise ValueError('No audited Flash batches of at least 64 rows')
    if max(b['fresh'] for b in batches) >= window and not any(w == window for b in batches for w, _ in b['chunks']):
        raise ValueError(f'No audited full {window}-row window')
    return samples, batches


def metrics(rows):
    # Cross-gap measures the loss under the reference at the candidate's
    # winner. The runner-up margin instead measures reference confidence.
    changed = [r for r in rows if r['reference_top1'] != r['current_top1']]
    severe = [int(r['tokens']) for r in rows if float(r['reference_cross_gap_nats']) >= 2]
    confident = [int(r['tokens']) for r in changed if float(r['reference_margin_nats']) >= 2]
    return dict(summarize(rows), severe_flips=len(severe), severe_prefixes=severe,
                high_margin_flips=len(confident), high_margin_prefixes=confident)


def geometry(batches):
    """Compare both logical tiles and the physical widths seen by the experts."""
    return [(b['prefix'], b['chunks'], {w: v['calls'] for w, v in b['iq'].items()}) for b in batches]


def score(rows, groups, batches, recipe, window):
    summary = metrics(rows)
    summary.update(batches=batches, matmul=recipe, window=window)
    summary['spans'] = {s: metrics(rows[part]) for s, part in groups.items()}
    starts = {part.start for part in groups.values()}
    summary['span_starts'] = metrics([rows[i] for i in sorted(starts)])
    if len(rows) > len(starts):
        summary['continuations'] = metrics([r for i, r in enumerate(rows) if i not in starts])
    # Keep paired errors for later attribution, without token IDs or logits.
    summary['positions'] = [
        dict(prefix=int(r['tokens']), tv=float(r['total_variation']),
             delta_nll=float(r['current_nll']) - float(r['reference_nll']),
             changed=r['reference_top1'] != r['current_top1'],
             gap=float(r['reference_cross_gap_nats'])) for r in rows]
    return summary


def contrast(candidate, control):
    """Both comparisons are against the same Strict scores, not against each other."""
    def partition(a, b):
        return dict(boost_only=sorted(a - b), window_only=sorted(b - a), shared=sorted(a & b))

    def changes(s):
        return {r['prefix'] for r in s['positions'] if r['changed']}

    return dict(top1=partition(changes(candidate), changes(control)),
                severe=partition(set(candidate['severe_prefixes']), set(control['severe_prefixes'])),
                high_margin=partition(set(candidate['high_margin_prefixes']), set(control['high_margin_prefixes'])),
                boost_minus_control_nll=candidate['current_nll'] - control['current_nll'])


def measure(args):
    positions, groups = spans(args.span, args.context)
    flags = ['--resume', '--sgemm', '--graph', '--codec-policy', 'phase',
             '--flash-draft', str(args.flash_draft), '--flash-checkpoint-mib', str(args.flash_checkpoint_mib),
             '--gpu', str(args.gpu[0]), '--gpu', str(args.gpu[1]), '--vram-mib', str(args.vram_mib[0]),
             '--next-vram-mib', str(args.vram_mib[1]), '--context', str(args.context),
             '--ram-mib', str(args.ram_mib), '--pinned-mib', str(args.pinned_mib), '--cores', str(args.cores)]
    draft = [args.flash_draft / f for f in ('dense.bin', 'dense.txt', 'experts.bin', 'experts.txt', 'draft_vocab.bin')]
    report = dict(format='ae.flash.teacher.v2', engine=identity(args.eval, True),
                  weights=[identity(p) for p in gguf_files(args.weights) + draft if p.exists()],
                  source=identity(args.prompt, True), window=args.window, spans=args.span,
                  flags=flags, environment=dict(CUDA_VISIBLE_DEVICES=report_mask(),
                                                CUDA_DEVICE_ORDER=os.getenv('CUDA_DEVICE_ORDER'),
                                                AE_FLASH_BULK_LOAD=os.getenv('AE_FLASH_BULK_LOAD')),
                  reference=f'strict@{args.window}', comparisons={})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as folder:
        def run(mode, window, action='compare'):
            check_benchmark_host()
            command = [args.eval, args.weights, args.prompt, str(window), action,
                       Path(folder) / 'strict.bin', '--matmul', mode, *flags]
            for n in positions:
                command += ['--prefix', str(n)]
            env = dict(os.environ, AE_FLASH_IQ_AUDIT='1')
            env.pop('AE_FLASH_IQ_MMA', None)
            result = subprocess.run(command, env=env, capture_output=True)
            if result.returncode:
                raise RuntimeError(result.stderr[-1500:].decode(errors='replace'))
            recipe = 'flash-iq' if mode == 'boost' else 'strict'
            samples, batches = trace(result.stderr, positions, recipe, window)
            return samples, batches, list(csv.DictReader(result.stdout.decode().splitlines()))

        reference, report['reference_batches'], _ = run('strict', args.window, 'save')
        baseline = geometry(report['reference_batches'])
        print('Flash strict reference', len(reference), 'positions,', positions[-1], 'source tokens', flush=True)
        trials = [(mode, args.window) for mode in args.compare]
        if args.strict_window:
            trials.append(('strict', args.strict_window))
        for mode, window in trials:
            current, batches, rows = run(mode, window)
            if ([int(r['tokens']) for r in rows] != positions or
                    [int(r['reference_top1']) for r in rows] != reference or
                    [int(r['current_top1']) for r in rows] != current):
                raise ValueError('Flash greedy samples do not match the scored prefixes and full logits')
            observed = geometry(batches)
            if window == args.window and observed != baseline:
                raise ValueError('Flash reference and candidate used different prefill boundaries')
            if window != args.window and [b[2] for b in observed] == [b[2] for b in baseline]:
                raise ValueError('Strict control did not change physical expert batches')
            name = mode if window == args.window else f'strict@{window}'
            summary = score(rows, groups, batches, 'flash-iq' if mode == 'boost' else mode, window)
            report['comparisons'][name] = summary
            if window != args.window and 'boost' in report['comparisons']:
                report['contrast'] = contrast(report['comparisons']['boost'], summary)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
            print(name, {key: summary[key] for key in ('tokens', 'top1_changed', 'severe_flips',
                  'tv_mean', 'kl_forward', 'kl_reverse', 'nll_delta')}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('eval', 'weights', 'flash-draft', 'prompt', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--span', nargs='+', default=['21000:64', '25159:64'], help='prefix:count')
    p.add_argument('--compare', nargs='+', choices=('strict', 'boost'), default=['boost'])
    p.add_argument('--window', type=int, default=4096)
    p.add_argument('--strict-window', type=int, help='Extra Strict control with different physical batch widths')
    p.add_argument('--context', type=int, default=65536)
    p.add_argument('--gpu', nargs=2, type=int, default=[0, 1])
    p.add_argument('--vram-mib', nargs=2, type=int, default=[45056, 29440])
    p.add_argument('--ram-mib', type=int, default=6144)
    p.add_argument('--pinned-mib', type=int, default=64)
    p.add_argument('--flash-checkpoint-mib', type=int, default=3840)
    p.add_argument('--cores', type=int, default=4)
    args = p.parse_args()
    if args.strict_window is not None and (args.strict_window < 512 or args.strict_window == args.window):
        p.error('--strict-window must be at least 512 and differ from --window')
    if args.out.exists():
        p.error('Choose a new --out path')
    measure(args)
