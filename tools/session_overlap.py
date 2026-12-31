"""Replay two independent Qwen4 conversations and two late arrivals on one private service."""
import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import time

if __package__:
    from . import session_bench as session, workflow_bench as wf
    from .local_service import report_devices
else:
    import session_bench as session
    import workflow_bench as wf
    from local_service import report_devices


TURNS = ('inspect', 'review', 'patch', 'archive', 'lookup', 'config', 'budget')
PREVIOUS = dict(review='inspect', patch='review', lookup='archive')
GUEST = ('archive', 'lookup', 'isolation')
LIMIT = dict(**wf.LIMIT, lookup=64, isolation=wf.LIMIT['budget'])
OBJECT_FORMATS = {name: {'type': 'json_object'} for name in ('config', 'lookup')}


def formats(json_object, json_array):
    result = OBJECT_FORMATS.copy() if json_object else {}
    if json_array:
        result['archive'] = {'type': 'json_array'}
    return result


def fixtures(seed, material, *, json_object=False, json_array=False):
    case = wf.fixtures(seed, material=material)
    # Keep the release engineer's CI evidence separate from the reviewer's.
    run, _, ci, expected, _ = wf.fixtures(seed+1, material='')
    sides = case[-1].copy()
    query, codes = sides['archive']
    sides['archive'] = (f'=== 发布检查报告 ===\n{ci}\n=== 发布工单 ===\n{query}', codes)
    sides['lookup'] = ('从前面的发布检查报告中提取运行编号和 test_00 的 expected 值。'
                       '只输出一个 JSON 对象，字段 run 为字符串，expected 为整数。',
                       dict(run=run, expected=expected))
    slots = sides['config'][1]
    sides['config'] = (f'开发配置 parallel=2，生产配置 parallel={slots}。请提取生产配置。'
                       '只输出一个 JSON 对象，唯一字段 parallel 为整数。', dict(parallel=slots))
    sides['isolation'] = sides['budget']
    key = wf.digest([case, sides, wf.TOOL, wf.PATCH, LIMIT, wf.ARRIVALS, wf.TOOL_MS, wf.FOLLOW_MS])
    if mode := formats(json_object, json_array):
        key = wf.digest([key, {'response_format': mode}])
    return case, sides, key


def exercise(server, guest, case, sides, *, json_object=False, json_array=False):
    mode = formats(json_object, json_array)
    first_text, records = Future(), {}
    history = [wf.user(case[1])]
    origin = time.perf_counter()

    def ask(name, prior=()):
        question, expected = sides[name]
        body = dict(messages=[*prior, wf.user(question)], max_tokens=LIMIT[name], stream=True,
                    reasoning_effort='off', stream_options={'include_usage': True})
        if name in mode:
            body['response_format'] = mode[name]
        row, answer = wf.capture(guest if name in GUEST else server, origin, name, body)
        if row['finish'] == 'stop' and 'error' not in row:
            try:
                row['ok'] = wf.digest(json.loads(answer['content'])) == wf.digest(expected)
                if not row['ok']:
                    row['mismatch'] = 'wrong_result'
            except ValueError:
                row['mismatch'] = 'invalid_json'
        return row, answer

    def side(name, delay):
        start = first_text.result()
        if start is None:
            return {}
        target = start+delay/1000
        time.sleep(max(0, target-time.perf_counter()))
        row, answer = ask(name)
        row['scheduled_ms'] = wf.ms(target-origin)
        result = {name: row}
        if name == 'archive' and row['finish'] == 'stop' and 'error' not in row:
            time.sleep(wf.FOLLOW_MS/1000)
            result['lookup'], _ = ask('lookup', [wf.user(sides[name][0]), answer])
        return result

    with ThreadPoolExecutor(len(wf.ARRIVALS)) as pool:
        records['inspect'], call = wf.request(server, case, origin, 'inspect', history)
        if records['inspect']['ok']:
            history += [call, dict(role='tool', tool_call_id=call['tool_calls'][0]['id'], content=case[2])]
            # Start the waiting clients during tool latency, outside the SSE callback.
            resume = time.perf_counter()+wf.TOOL_MS/1000
            jobs = [pool.submit(side, name, delay) for name, delay in wf.ARRIVALS.items()]
            try:
                time.sleep(max(0, resume-time.perf_counter()))
                review, answer = wf.request(server, case, origin, 'review', history, first_text.set_result)
            finally:
                if not first_text.done():
                    first_text.set_result(None)
            records['review'] = review
            if review['finish'] == 'stop' and 'error' not in review:
                history += [answer, wf.user(wf.PATCH)]
                time.sleep(wf.FOLLOW_MS/1000)
                records['patch'], _ = wf.request(server, case, origin, 'patch', history)
            for job in jobs:
                records.update(job.result())

    # No polling on the timed path. Reissue an identical prompt as the other
    # principal only after both conversations and short jobs have finished.
    if 'budget' in records:
        records['isolation'], _ = ask('isolation')
    ledgers = {}
    for account, client in (('reviewer', server), ('release', guest)):
        group = {k: v for k, v in records.items() if (k in GUEST) == (account == 'release')}
        stats, drained, balanced = wf.ledger_check(client, group)
        ledgers[account] = dict(stats=stats, drained=drained, balanced=balanced)
    return records, ledgers


def evaluate(report):
    rows, plan = report['requests'], report['plan']
    ledger = {k: all(account[k] for account in report['ledgers'].values()) for k in ('drained', 'balanced')}
    inputs, outputs, failures = wf.graded_requests(rows, ledger)
    if plan['matmul'] != 'strict':
        failures['matmul'] = 'expected_strict'
    if plan['parallel'] < 2:
        failures['parallel'] = 'expected_multiple_lanes'
    if len({r.get('id') for r in rows.values() if r.get('id')}) != len(rows):
        failures['ids'] = 'missing_or_duplicate'
    if inputs.get('budget') != inputs.get('isolation') or outputs.get('budget') != outputs.get('isolation'):
        failures['isolation'] = 'different_transcript'

    helper, relays, history = plan.get('prefill_helper'), {}, {}
    if '--prefill-helper' in report['options'] and not helper:
        failures['helper'] = 'missing_plan'
    for name in (*TURNS, 'isolation'):
        row = rows.get(name, {})
        engine = row.get('engine')
        if not engine:
            failures.setdefault(name, 'missing_ledger' if row else 'skipped')
            continue
        hit, total = engine['cached_tokens'], engine['input_tokens']
        if name in PREVIOUS:
            prev = rows.get(PREVIOUS[name], {}).get('engine')
            if not prev or not 0 <= prev['input_tokens']+prev['output_tokens']-hit <= 1:
                failures[name+'_cache'] = 'missing_history'
            if prev:
                # The last sampled token never entered KV. A zero common count
                # means no completed history was measured, even on a shared hit.
                previous = prev['input_tokens'] + prev['output_tokens'] - 1
                common = engine.get('history_common_tokens') or None
                history[name] = dict(previous_tokens=previous, common_tokens=common, cached_tokens=hit,
                                     gap_tokens=engine.get('history_gap_tokens') if common else None,
                                     outside_common_tokens=max(0, previous-common) if common else None)
        elif hit:
            failures[name+'_cache'] = 'unexpected_hit'
        if hit >= total or not engine['prompt_ms'] or not engine['decode_ms']:
            failures.setdefault(name, 'incomplete_timing')
        if engine.get('handoff_bytes'):
            relays[name] = engine['handoff_bytes']
        threshold = 'while_decoding_minimum' if engine.get('decoding_on_arrival') else 'minimum_tokens'
        expected = helper and name in ('inspect', 'archive') and total >= helper[threshold]
        if (name in relays) != bool(expected):
            failures[name+'_relay'] = 'missing_handoff' if expected else 'unexpected_handoff'

    review = rows.get('review', {})
    first = review.get('start_ms', 0) + (review.get('first_ms') or 0)
    last = review.get('start_ms', 0) + (review.get('last_ms') or 0)
    overlap = {}
    for name in wf.ARRIVALS:
        side = rows.get(name)
        if side:
            duration = min(last, side['end_ms']) - max(first, side['start_ms'])
            overlap[name] = round(max(0, duration), 2)
            if not overlap[name]:
                failures[name+'_overlap'] = 'outside_review_text'
    total = max(row['end_ms'] for name, row in rows.items() if name in TURNS)
    ttft = {name: rows[name]['first_ms'] for name in TURNS if name in rows}
    metrics = dict(passed=sum(rows.get(k, {}).get('ok', False) for k in TURNS), planned=len(TURNS),
                   failures=failures, total_ms=total, startup_and_task_ms=round(1000*report['startup_s']+total, 2),
                   ttft_ms=ttft, text_ms=round(first, 2) if review.get('first_ms') is not None else None,
                   review_gap_ms=review.get('max_gap_ms'), review_p95_gap_ms=review.get('p95_gap_ms'),
                   review_decode_tps=review.get('engine', {}).get('decode_tps'), review_overlap_ms=overlap,
                   cached_tokens={k: rows[k]['engine']['cached_tokens'] for k in PREVIOUS if 'engine' in rows.get(k, {})},
                   history=history, handoff_bytes=relays)
    return metrics, inputs, outputs


def analyze(report, baseline=None):
    metrics, inputs, outputs = evaluate(report)
    if baseline:
        old, prev_in, prev_out = evaluate(baseline)
        mismatch = [name for name in TURNS if inputs.get(name) != prev_in.get(name)
                    or outputs.get(name) != prev_out.get(name)]
        capacity = ('parallel', 'context_per_lane', 'kv_pool_tokens')
        same_capacity = all(report['plan'][k] == baseline['plan'][k] for k in capacity)
        valid = same_capacity and not (mismatch or metrics['failures'] or old['failures'])
        metrics.update(comparable=valid, transcript_mismatch=mismatch, same_capacity=same_capacity,
                       speedup=old['total_ms']/metrics['total_ms'] if valid else None,
                       speedup_with_startup=old['startup_and_task_ms']/metrics['startup_and_task_ms'] if valid else None)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--ae', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=40960)
    parser.add_argument('--parallel', type=int, default=4)
    parser.add_argument('--source-rev')
    parser.add_argument('--corpus', choices=session.CORPORA, default='service')
    parser.add_argument('--case', type=int, default=19)
    parser.add_argument('--json-object', action='store_true',
                        help='Request JSON objects for config and lookup. Use a baseline with the same mode.')
    parser.add_argument('--json-array', action='store_true', help='Ask for a JSON array on the archive turn.')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args, extra = parser.parse_known_args()
    args.options = ['--parallel', str(args.parallel), *extra]
    material = session.material(args.source_rev, False, args.corpus)
    case, sides, key = fixtures(args.case, material, json_object=args.json_object, json_array=args.json_array)
    weights = [wf.identity(path) for path in wf.gguf_files(args.weights)]
    base = session.baseline_for(args.baseline, key, weights)
    token = secrets.token_hex(24)
    env = {**os.environ, 'AE_CLIENT_KEYS': json.dumps({'release': token})}
    with wf.launch(args, env=env) as server:
        rows, ledgers = exercise(server, server.with_token(token), case, sides, json_object=args.json_object, json_array=args.json_array)
        report = dict(format='ae.session_overlap.v1', scenario_sha256=key, case=args.case, corpus=args.corpus,
                      json_object=args.json_object, json_array=args.json_array,
                      source_rev=args.source_rev, ae=wf.identity(args.ae, True), weights=weights,
                      gpu=args.gpu, options=args.options, plan=server.plan, startup_s=server.startup,
                      arrivals_ms=wf.ARRIVALS, requests=rows, ledgers=ledgers)
    if base:
        report['baseline_sha256'] = base[1]
    metrics = report['metrics'] = analyze(report, base[0] if base else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report['devices'] = report_devices(args.ae, report['plan'], env=env)
    args.out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(metrics))
    return 2 if metrics['failures'] or metrics.get('comparable') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
