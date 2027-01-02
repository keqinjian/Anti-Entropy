"""Check a deadline_bench pair and optional review_batch and overlap_service controls."""
import argparse
import json
from pathlib import Path

if __package__:
    from .deadline_bench import INSPECT, compare, summarize
    from .review_batch import SHORT
else:
    from deadline_bench import INSPECT, compare, summarize
    from review_batch import SHORT


def review_schedule(report):
    """The client launch policy is not part of the native options or input digest."""
    delay = report['summary'].get('delay_after_first_ms')
    rows = report['requests']
    short = set(SHORT) & rows.keys()
    json_object = report['summary'].get('json_object', False)
    if delay is None:
        if short:
            return None  # Mixed report without trigger evidence.
    elif type(delay) is not int or delay < 0 or short != set(SHORT) or type(json_object) is not bool:
        return None
    # Mixed short requests are triggered by observed first text. Their absolute
    # scheduled timestamps depend on engine speed, unlike the review offsets.
    offsets = tuple((name, row.get('scheduled_ms')) for name, row in sorted(rows.items())
                    if delay is None or name not in SHORT)
    if not offsets or any(type(ms) not in (int, float) or not 0 <= ms < float('inf')
                          for _, ms in offsets):
        return None
    return delay, json_object if delay is not None else False, offsets


def check(paths, mode):
    off, on = (json.loads(path.read_text(encoding='utf-8')) for path in paths)
    a, b = off['summary'], on['summary']
    details = {}
    same = bool(on.get('devices')) and all(off[k] == on[k] for k in ('options', 'context', 'devices', 'gpu'))
    if mode == 'deadline':
        # Reconstruct the same diagnostics from archived v1 reports.
        a, b = summarize(off), summarize(on)
        paired = compare(on, off)
        same &= paired['comparable']
        if 'deadline' in off or 'deadline' in on:
            same &= off.get('deadline') is False and on.get('deadline') is True
        details['same_binary'] = paired['same_binary']
        details['mismatch'] = paired['mismatch']
        details['failures'] = [s['failures'] for s in (a, b)]
        details['before_main'] = [s['before_main'] for s in (a, b)]
        details['inspect_packed_rows'] = [
            [r['requests'].get(k, {}).get('engine', {}).get('packed_prefill_tokens') for k in INSPECT]
            for r in (off, on)]
        limits = dict(cold_first_ms=.75, main_first_ms=1.20, cold_total_ms=1)
        fields = (*limits, 'cold_max_gap_ms', 'main_ms', 'main_p95_ms', 'main_gap_ms',
                  'live_first_ms', 'refill_first_ms', 'wall_ms', 'max_start_lag_ms')
    elif mode == 'sync':
        schedule = review_schedule(off)
        details['same_schedule'] = schedule is not None and schedule == review_schedule(on)
        same &= details['same_schedule']
        same &= off['scenario_sha256'] == on['scenario_sha256'] and off['answers'] == on['answers']
        same &= all(not s['failed'] and s['drained'] and s['balanced'] for s in (a, b))
        limits = dict(wall_ms=1)
        fields = ('wall_ms', 'max_ttft_ms', 'max_gap_ms')
    else:
        def signatures(report):
            return {r['name']: (r['prompt_sha256'], r['status'], r['output_sha256'] if r['name'] != 'writer' else None)
                    for r in report['clients']}
        same &= signatures(off) == signatures(on)
        same &= all(r['totals']['cancelled'] == 1 and not r['totals']['failed'] for r in (off, on))
        limits = dict(cancel_to_done_ms=1)
        fields = ('cancel_to_done_ms', 'writer_gap_p95_ms', 'writer_gap_max_ms')
    ms = {k: [a[k], b[k]] for k in fields}
    misses = [k for k, ratio in limits.items() if None in ms[k] or b[k] > a[k]*ratio]
    return dict(paired=same, missed=misses, off_on_ms=ms, **details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('deadline', type=Path, nargs=2, metavar='REPORT')
    for mode in ('sync', 'cancel'):
        parser.add_argument('--'+mode, type=Path, nargs=2, metavar=('OFF', 'ON'))
    report = {mode: check(paths, mode) for mode, paths in vars(parser.parse_args()).items() if paths}
    print(json.dumps(report, ensure_ascii=False))
    return 2 if any(not r['paired'] or r['missed'] for r in report.values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
