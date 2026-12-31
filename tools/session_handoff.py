"""Time a late short question and a live review during Qwen4 helper handoff."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

if __package__:
    from . import session_bench as session, workflow_bench as wf
    from .local_service import report_devices
else:
    import session_bench as session
    import workflow_bench as wf
    from local_service import report_devices


def exercise(server, long, short, short_only):
    window = server.plan['prefill_window']
    origin = time.perf_counter()
    rows, arrivals = {}, {}

    def ask(case, name):
        text = case[-1][name][0] if name == 'budget' else case[1]
        return wf.request(server, case, origin, name, [wf.user(text)])[0]

    def wait_for(name, ahead):
        # Trigger on completed tiles, independent of GPU speed and startup.
        while not inspect.done():
            live = server.call('requests')['requests']
            row = next((r for r in live if r['max_tokens'] == wf.LIMIT['inspect']), None)
            if not row or not row['input_tokens']:
                time.sleep(.005)
                continue
            last = (row['input_tokens']-1)//window
            target = (last-ahead)*window
            cursor = row['prefilled_tokens']
            if cursor >= target:
                arrivals[name] = dict(target=target, observed=cursor, at_ms=wf.ms(time.perf_counter()-origin))
                return
            time.sleep(.005 if target-cursor <= window else .070)
        raise RuntimeError(f"inspect ended before {name} could start")

    with ThreadPoolExecutor(2) as workers:
        inspect = workers.submit(ask, long, 'inspect')
        if not short_only:
            wait_for('review', 2)
            review = workers.submit(ask, short, 'review')
        wait_for('budget', 0)
        rows['budget'] = ask(short, 'budget')
        if not short_only:
            rows['review'] = review.result()
        rows['inspect'] = inspect.result()
    _, drained, balanced = wf.ledger_check(server, rows)
    return rows, arrivals, dict(drained=drained, balanced=balanced)


def evaluate(report):
    rows, arrivals = report['requests'], report['arrivals']
    inputs, outputs, failures = wf.graded_requests(rows, report['ledger'])
    main, guest = rows['inspect'], rows['budget']
    engine = main.get('engine', {})
    if not engine.get('handoff_bytes') or engine.get('cached_tokens'):
        failures['inspect'] = 'missing_cold_handoff'
    if any(a['target'] != a['observed'] for a in arrivals.values()):
        failures['arrival'] = 'missed_window'
    if guest['start_ms'] >= main['start_ms'] + (main['first_ms'] or 0):
        failures['budget'] = 'missed_prefill'
    metrics = dict(inspect_first_ms=main['first_ms'], budget_first_ms=guest['first_ms'],
                   budget_wait_ms=guest.get('engine', {}).get('scheduler_ms'),
                   handoff_ms=engine.get('handoff_ms'), failures=failures)
    if review := rows.get('review'):
        offset = guest['start_ms'] - review['start_ms']
        if not (review['first_ms'] or 0) < offset < (review['last_ms'] or 0):
            failures['review'] = 'no_live_overlap'
        metrics.update(review_first_ms=review['first_ms'], review_p95_gap_ms=review['p95_gap_ms'],
                       review_max_gap_ms=review['max_gap_ms'])
    return metrics, inputs, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--ae', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=262144)
    parser.add_argument('--parallel', type=int, default=4)
    parser.add_argument('--source-rev')
    parser.add_argument('--case', type=int, default=31, help='Seed for the public service prompts.')
    parser.add_argument('--extra', action='store_true', help='Use the extended service source fixture.')
    parser.add_argument('--short-only', action='store_true', help='Omit the concurrent review.')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args, extra = parser.parse_known_args()
    args.options = ['--parallel', str(args.parallel), *extra]
    long = wf.fixtures(args.case, material=session.material(args.source_rev, args.extra))
    short = wf.fixtures(args.case, material='', inline_ci=True)
    key = wf.digest([long, short, args.short_only, wf.TOOL, wf.LIMIT])
    weights = [wf.identity(path) for path in wf.gguf_files(args.weights)]
    base = session.baseline_for(args.baseline, key, weights)
    with wf.launch(args) as server:
        plan = server.plan
        lanes = 2 if args.short_only else 3
        if not plan.get('prefill_helper') or plan['matmul'] != 'strict' or plan['parallel'] < lanes:
            parser.error('expected --prefill-helper with strict math and one lane per request')
        rows, arrivals, ledger = exercise(server, long, short, args.short_only)
    report = dict(format='ae.session_handoff.v1', scenario_sha256=key, source_rev=args.source_rev,
                  case=args.case, extra=args.extra, short_only=args.short_only, weights=weights,
                  ae=wf.identity(args.ae, True), gpu=args.gpu, options=args.options, plan=plan,
                  startup_s=server.startup, devices=report_devices(args.ae, plan),
                  requests=rows, arrivals=arrivals, ledger=ledger)
    metrics, inputs, outputs = evaluate(report)
    if base:
        before, report['baseline_sha256'] = base
        prior, old_inputs, old_outputs = evaluate(before)
        same_capacity = all(plan[k] == before['plan'][k] for k in ('context_per_lane', 'kv_pool_tokens', 'prefill_window'))
        metrics['comparable'] = (not metrics['failures'] and not prior['failures'] and
                                 same_capacity and inputs == old_inputs and outputs == old_outputs and
                                 args.options == before['options'] and report['devices'] == before['devices'])
    report['metrics'] = metrics
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(metrics))
    return 2 if metrics['failures'] or metrics.get('comparable') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
