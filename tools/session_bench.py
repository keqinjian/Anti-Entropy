"""Natural tool-use session. Replay fresh, public source and deterministic CI fixtures."""
import argparse
import json
from pathlib import Path
import random
import time

if __package__:
    from . import workflow_bench as wf
    from .local_service import report_devices
else:
    import workflow_bench as wf
    from local_service import report_devices


def audit_rows(seed, count):
    rng = random.Random(seed)
    rates = rng.sample(range(100, 980), count)
    ids = [f'batch-{rng.randrange(1000, 9999)}-{i}' for i in range(count)]
    rows = []
    for name, rate in zip(ids, rates):
        cached = rng.choice((2304, 4096, 8192, 16384))
        rows.append(f'{name}  input_tokens={cached+rate} cached_tokens={cached} prompt_ms=200')
    pick = rng.randrange(count//4, 3*count//4)
    question = (f'按你修复的公式，算出 {ids[pick]} 的预填速度，单位 tok/s。'
                '保留整数。只输出包含字段 id 和 rate 的 JSON 对象，rate 为数字。\n')
    return question+'\n'.join(rows), {'id': ids[pick], 'rate': rates[pick]*5}


STEPS = ('inspect', 'review', 'patch', 'small', 'medium')
CORPORA = ('service', 'clients', 'execution')


def material(rev, extra, corpus='service'):
    # Freeze each document independently. A split inferred from a 32K read
    # should also survive a shorter client trace and a different C++ workload.
    files = {
        'service': ['tools/local_service.py', 'tools/overlap_service.py', 'tools/throughput_service.py',
                    'tools/replay_service.py', 'tools/verify_service.py', 'tools/compare_engines.py',
                    'tools/compare_strata.py', 'src/server/server.cpp', 'src/execution/qwen.cpp'],
        'clients': ['tools/replay_clients.py', 'tools/replay_lifecycle.py', 'tools/replay_vision.py',
                    'tools/long_lanes.py', 'tools/context_run.py', 'tools/challenge.py', 'tools/kv_pressure.py'],
        'execution': ['src/execution/lanes.hpp', 'src/execution/qwen_plan.hpp',
                      'src/execution/qwen_pipeline.hpp', 'src/execution/qwen_mtp.cpp',
                      'src/execution/qwen_workspace.hpp', 'src/execution/prefix_flights.hpp'],
    }[corpus]
    if extra:
        files += {
            'service': ['tests/server.cpp', 'src/execution/qwen_pipeline.hpp', 'src/execution/qwen_plan.hpp',
                        'src/server/input.cpp', 'src/server/protocol.cpp', 'src/server/tools.cpp',
                        'src/backends/qwen_ops.cu', 'src/backends/gdn.cu', 'src/backends/qsa.cu',
                        'docs/architecture.md', 'docs/evaluation.md'],
            'clients': ['tools/bunny.py', 'tools/tune_demo.py', 'tools/draft_sweep.py',
                        'tools/compare_engines.py', 'tools/compare_strata.py', 'docs/server.md',
                        'docs/compare.md', 'docs/preview.md', 'tests/server.cpp'],
            'execution': ['src/execution/engine.cpp', 'src/execution/expert_cache.hpp',
                          'src/execution/qwen_weights.cpp', 'tests/attention.cu', 'tests/batch.cu',
                          'tests/qwen_ops.cu', 'docs/matrix.md', 'docs/evaluation.md', 'docs/architecture.md'],
        }[corpus]
    return '\n'.join(f'=== {f} ===\n{wf.source(f,rev)}' for f in files)


def exercise(server, case, checks, export_turn=None):
    _, prompt, ci, _, _ = case
    history = [wf.user(prompt)]
    start = time.perf_counter()
    reports = {}
    for name in STEPS:
        if name in checks:
            question, expected = checks[name]
            history.append(wf.user(question))
            body = dict(messages=history, max_tokens=128, stream=True, reasoning_effort='off',
                        stream_options={'include_usage': True}, tools=[wf.TOOL])
            row, answer = wf.capture(server, start, name, body, tool_id=history[2]['tool_call_id'],
                                     export=name == export_turn)
            if row['finish'] == 'stop' and 'error' not in row:
                try:
                    row['ok'] = json.loads(answer['content']) == expected
                    if not row['ok']:
                        row['mismatch'] = 'wrong_audit_result'
                except ValueError:
                    row['mismatch'] = 'invalid_json'
        else:
            row, answer = wf.request(server, case, start, name, history, export=name == export_turn)
        reports[name] = row
        if 'error' in row:
            break
        # Only inspect has a corresponding tool response. Never send an
        # unanswered call or a truncated message as the next turn's history.
        if name != 'inspect' and (answer.get('tool_calls') or row['finish'] != 'stop'):
            row['ok'] = False
            row['mismatch'] = 'unexpected_tool' if answer.get('tool_calls') else 'unexpected_finish'
            break
        history.append(answer)
        if name == 'inspect':
            if not row['ok']:
                break
            history.append(dict(role='tool', tool_call_id=answer['tool_calls'][0]['id'], content=ci))
            time.sleep(wf.TOOL_MS/1000)
        elif name == 'review':
            history.append(wf.user(wf.PATCH))
            time.sleep(wf.FOLLOW_MS/1000)
    _, drained, balanced = wf.ledger_check(server, reports)
    previous = 0
    for row in reports.values():
        entry = row.get('engine')
        if not entry:
            continue
        row['previous_sequence'] = previous
        row['cache_shortfall'] = max(0, previous-entry['cached_tokens'])
        previous = entry['input_tokens']+entry['output_tokens']
    blocked = [k for k in STEPS if k not in reports]
    misses = [k for k in STEPS if k not in reports or not reports[k]['ok']]
    passed = len(STEPS) - len(misses)
    return reports, dict(drained=drained, balanced=balanced, count=len(reports), planned=len(STEPS),
                         passed=passed, pass_rate=passed/len(STEPS), misses=misses, blocked=blocked,
                         truncated=[k for k, v in reports.items() if v['finish'] == 'length'],
                         elapsed_ms=max(v['end_ms'] for v in reports.values()))


def score(source, requests, summary):
    inputs, outputs, failures = wf.graded_requests(requests, summary)
    steps = {}
    for name in STEPS:
        row = requests.get(name)
        if not row or "engine" not in row:
            failures.setdefault(name, "missing_ledger" if row else "skipped")
            continue
        eng = row["engine"]
        if row.get("finish") != ("tool_calls" if name == "inspect" else "stop"):
            failures.setdefault(name, "unexpected_finish")
        cached = eng["cached_tokens"]
        # One sampled terminal token may not have a KV entry. Replaying earlier
        # answers must never count as useful new input.
        if name == "inspect":
            if cached:
                failures["cold"] = "unexpected_cache_hit"
        elif not cached or row["cache_shortfall"] > 1:
            failures[name + "_cache"] = "missing_history"
        if (cached >= eng["input_tokens"] or eng["output_tokens"] < 2 or
                not all(eng[k] and eng[k] > 0 for k in ("prompt_ms", "decode_ms"))):
            failures.setdefault(name, "incomplete_timing")
        steps[name] = dict(first_ms=row["first_ms"], total_ms=row["total_ms"],
                           cached_tokens=cached, cache_shortfall=row["cache_shortfall"],
                           new_tokens=eng["input_tokens"]-cached, output_tokens=eng["output_tokens"],
                           prompt_ms=eng["prompt_ms"], decode_ms=eng["decode_ms"],
                           prefix_stage_ms=eng.get("prefix_stage_ms", 0), suffix_stage_ms=eng.get("suffix_stage_ms", 0),
                           handoff_bytes=eng.get("handoff_bytes", 0), handoff_ms=eng.get("handoff_ms", 0))
    stats = dict(total_ms=summary["elapsed_ms"], finish={n: x[1] for n, x in outputs.items()},
                 sampled_tokens=sum(t["output_tokens"] for t in steps.values()))
    if not failures:
        fresh, *follow = steps.values()
        rows = sum(t["new_tokens"] for t in follow)
        stats.update(cached_tokens=sum(t['cached_tokens'] for t in follow),
                     max_text_gap_ms=max((requests[k].get('max_gap_ms') or 0) for k in STEPS[1:]),
                     ttft_ms=fresh["first_ms"], text_ms=requests["review"]["start_ms"]+follow[0]["first_ms"],
                     fresh_prefill_tps=1000*fresh["new_tokens"]/fresh["prompt_ms"],
                     follow_ms=sum(t["first_ms"] for t in follow), incremental_tokens=rows,
                     prefill_tps=1000*rows/sum(t["prompt_ms"] for t in follow),
                     decode_tps=1000*(stats["sampled_tokens"]-len(steps))/sum(t["decode_ms"] for t in steps.values()))
    return dict(input=wf.digest([source, inputs]), output=wf.digest(outputs),
                stats=stats, session=dict(**summary, steps=steps), failures=failures)


def contrast(report, base):
    """Keep diagnostics on mismatched transcripts, never score a shorter failed job."""
    current, old = report['requests'], base['requests']

    def mode(data):
        # Early strict builds did not include a matmul field.
        return (data.get('plan') or {}).get('matmul', data.get('matmul', 'strict'))

    pairs = {}
    for name in STEPS:
        new, prior = current.get(name, {}), old.get(name, {})
        pairs[name] = dict(lost=bool(prior.get('ok') and not new.get('ok')))
        for side in ('input', 'output'):
            digest, count = side+'_sha256', side+'_tokens'
            tokens = new.get('engine', {}).get(count)
            pairs[name]['same_'+side] = (bool(new.get(digest)) and new[digest] == prior.get(digest)
                                          and tokens is not None and tokens == prior.get('engine', {}).get(count))
    matched = all(p['same_input'] and p['same_output'] for p in pairs.values())
    numeric = mode(report) == mode(base)
    ok, before = not evaluate(report)['failures'], not evaluate(base)['failures']
    valid = numeric and matched and ok and before
    for name, row in pairs.items():
        row['delta_ms'] = round(current[name]['total_ms']-old[name]['total_ms'], 2) if valid else None

    def setup(data):
        plan = data.get('plan') or {}
        return dict(context=data.get('context'), options=data.get('options'),
                    stages=plan.get('stages'), helper=plan.get('prefill_helper'),
                    vram_bytes=plan.get('vram_bytes'), window=plan.get('prefill_window'))

    return dict(baseline_setup=setup(base), candidate_setup=setup(report),
                baseline_matmul=mode(base), matmul=mode(report), same_numeric_contract=numeric,
                baseline_passed=base['summary']['passed'], passed=report['summary']['passed'],
                baseline_pass_rate=base['summary']['passed']/len(STEPS), pass_rate=report['summary']['passed']/len(STEPS),
                planned=len(STEPS), baseline_complete=before, complete=ok,
                same_transcript=matched, comparable=valid,
                speedup=base['summary']['elapsed_ms']/report['summary']['elapsed_ms'] if valid else None,
                **pairs)


def evaluate(result):
    """Use the same quality and history checks for live runs, archived traces and Bunny."""
    if result['format'] != 'ae.session.v1':
        raise ValueError('expected a session_bench report')
    summary = result['summary']
    grade = score(result['scenario_sha256'], result['requests'], summary)
    if summary['planned'] != len(STEPS) or summary['passed'] != len(STEPS) or summary['elapsed_ms'] <= 0:
        grade['failures'].setdefault('session', 'incomplete')
    return dict(**grade['stats'], startup_and_task_ms=round(1000*result['startup_s'] + summary['elapsed_ms'], 2),
                passed=summary['passed'], failures=grade['failures'])


def baseline_for(path, key, weights):
    if not path:
        return None
    data = path.read_bytes()
    base = json.loads(data)
    if key != base['scenario_sha256'] or weights != base['weights']:
        raise ValueError('Baseline uses different materials or weights')
    return base, wf.sha(data)


def analyze(result, baseline=None):
    metrics = result['metrics'] = evaluate(result)
    if baseline:
        prev, result['baseline_sha256'] = baseline
        comparison = contrast(result, prev)
        metrics.update(comparable=comparison['comparable'], speedup=comparison['speedup'])
        if comparison['comparable']:
            metrics['speedup_with_startup'] = (prev['startup_s']*1000 + prev['summary']['elapsed_ms'])/metrics['startup_and_task_ms']
        result['comparison'] = comparison
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--ae', type=Path)
    p.add_argument('--weights', type=Path)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--context', type=int)
    p.add_argument('--source-rev')
    p.add_argument('--extra', action='store_true', help='include implementation and design files for a longer review')
    p.add_argument('--corpus', choices=CORPORA, default='service')
    p.add_argument('--case', type=int, default=19)
    p.add_argument('--out', type=Path)
    p.add_argument('--analyze', type=Path, help='score a saved session offline without starting an engine')
    p.add_argument('--baseline', type=Path)
    p.add_argument('--export-turn', choices=STEPS,
                   help='include the selected full public benchmark request in the report for operator replay')
    args, args_extra = p.parse_known_args()
    if args.analyze:
        if args_extra or args.ae or args.weights or args.out:
            p.error('--analyze accepts a report and optional --baseline only')
        saved = json.loads(args.analyze.read_text(encoding='utf-8'))
        metrics = analyze(saved, baseline_for(args.baseline, saved['scenario_sha256'], saved['weights']))
        print(json.dumps(metrics))
        return 2 if metrics['failures'] else 0
    if not (args.ae and args.weights and args.out):
        p.error('a live session requires --ae, --weights and --out')
    if args.context is None:
        args.context = 131072 if args.extra else 49152
    args.options = args_extra
    case = wf.fixtures(args.case, material=material(args.source_rev, args.extra, args.corpus))
    checks = dict(small=audit_rows(args.case+101, 11), medium=audit_rows(args.case+202, 134))
    key = wf.digest([case, checks, wf.TOOL, wf.PATCH, wf.LIMIT, wf.TOOL_MS, wf.FOLLOW_MS])
    weights = [wf.identity(f) for f in wf.gguf_files(args.weights)]
    baseline = baseline_for(args.baseline, key, weights)
    with wf.launch(args) as server:
        rows, summary = exercise(server, case, checks, args.export_turn)
        result = dict(format='ae.session.v1', scenario_sha256=key, corpus=args.corpus, source_rev=args.source_rev, case=args.case,
                      ae=wf.identity(args.ae, True), weights=weights, plan=server.plan, startup_s=server.startup,
                      matmul=(server.plan or {}).get('matmul', 'strict'),
                      options=args.options, context=args.context, gpu=args.gpu, extra=args.extra,
                      requests=rows, summary=summary)
    if args.export_turn in rows:
        result['exported_turn'] = args.export_turn
    metrics = analyze(result, baseline)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result['devices'] = report_devices(args.ae, result['plan'])
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(metrics))
    return 2 if metrics['failures'] else 0


if __name__=='__main__':
    raise SystemExit(main())
