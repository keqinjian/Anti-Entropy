"""Audit preview_bench outcomes without treating fewer generated tokens as a speedup."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re


COUNTS = ('input_tokens', 'output_tokens', 'reasoning_tokens', 'cached_tokens')
METRICS = ('total_ms', 'first_ms', *COUNTS)
PARSED = ('pass', 'wrong_answer', 'extra_fields')


def signature(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def digest(value):
    return isinstance(value, str) and bool(re.fullmatch(r'[0-9a-f]{64}', value))


def count(value):
    return value if type(value) is int and value >= 0 else None


def duration(value):
    try:
        return value if type(value) in (int, float) and isfinite(value) and value >= 0 else None
    except OverflowError:
        return None


def object_or_empty(value):
    return value if isinstance(value, dict) else {}


def field_hits(row, kind, name, completed):
    """Count exact typed top-level answer components, not tokens or prose."""
    if kind == 'speed':
        if name != 'select':
            return None
        fields = row.get('fields')
        if isinstance(fields, dict) and fields and all(type(v) is bool for v in fields.values()):
            return dict(correct=sum(fields.values()) if completed else 0, total=len(fields),
                        basis='fence_allowed' if row.get('fenced') else 'strict')
        return None
    if 'expected' not in row:
        return None
    expected = row['expected']
    actual = row.get('actual')
    if isinstance(expected, dict):
        size = len(expected)
        hits = sum(k in actual and signature(actual[k]) == signature(v) for k, v in expected.items()) \
            if isinstance(actual, dict) else 0
    elif isinstance(expected, list):
        size = len(expected)
        if row.get('finish') == 'tool_calls' and isinstance(actual, list):
            # The grader accepts parallel calls in either order; duplicates count.
            hits = sum((Counter(map(signature, actual)) & Counter(map(signature, expected))).values())
        else:
            hits = sum(signature(a) == signature(b) for a, b in zip(actual, expected)) \
                if isinstance(actual, list) else 0
    else:
        size = 1
        hits = int('actual' in row and signature(actual) == signature(expected))
    return dict(correct=hits if completed else 0, total=size, basis='strict')


def structure(row, kind, verdict):
    """Strict parser acceptance is necessary but not sufficient for the requested shape."""
    if verdict == 'pass':
        return True
    if verdict != 'wrong_answer':
        return False
    if kind == 'speed':
        errors = row.get('field_errors')
        extra = count(row.get('extra_field_count'))
        if extra is None or not isinstance(errors, dict):
            return None  # The old summary does not contain enough shape evidence.
        return extra == 0 and all(v == 'value' for v in errors.values())
    if 'expected' not in row or 'actual' not in row:
        return None
    a, b = row['actual'], row['expected']
    if type(a) is not type(b):
        return False
    if isinstance(b, dict):
        return a.keys() == b.keys() and all(type(a[k]) is type(v) for k, v in b.items())
    if isinstance(b, list):
        return len(a) == len(b) and all(type(x) is type(y) for x, y in zip(a, b))
    return True


def sample(row, kind, name):
    graded = kind == 'quality' or name == 'select'
    if not isinstance(row, dict):
        return dict(completion='invalid_record', finish=None, output_known=False, metrics=dict.fromkeys(METRICS),
                    graded=graded, strict_json=None, strict_structure=None, passed=None, fields=None)
    engine = object_or_empty(row.get('engine'))
    finish = row.get('finish')
    finish = finish if isinstance(finish, str) else None
    verdict = row.get('verdict' if kind == 'quality' else 'grade')
    verdict = verdict if isinstance(verdict, str) else None
    first = duration(row.get('first_ms'))
    if row.get('error') or verdict == 'transport' or engine.get('reason') not in (None, finish):
        completion = 'error'
    elif finish == 'length':
        completion = 'truncated'
    elif first is None:
        completion = 'no_visible_output' if 'first_ms' in row and row['first_ms'] is None else 'missing_visible_evidence'
    elif finish is None:
        completion = 'missing_finish'
    elif finish != 'stop' and not (kind == 'quality' and finish == 'tool_calls'):
        completion = 'unexpected_finish'
    elif verdict in ('wrong_finish', 'empty_or_unexpected_tool'):
        completion = 'unusable_output'
    else:
        completion = 'completed'
    metrics = dict(total_ms=duration(row.get('total_ms')), first_ms=first,
                   **{k: count(engine.get(k)) for k in COUNTS})
    invalid_usage = any(engine.get(k) is not None and metrics[k] is None for k in COUNTS)
    # Reasoning is part of output, cached tokens are part of input. Do not add twice.
    for part, total in (('reasoning_tokens', 'output_tokens'), ('cached_tokens', 'input_tokens')):
        if metrics[part] is not None and metrics[total] is not None and metrics[part] > metrics[total]:
            metrics[part] = metrics[total] = None
            invalid_usage = True
    if invalid_usage and completion == 'completed':
        completion = 'invalid_usage'
    completed = completion == 'completed'
    judged = graded and (not completed or isinstance(verdict, str))
    return dict(completion=completion, finish=finish, graded=graded, output_known=digest(row.get('output_sha256')),
                metrics=metrics, strict_json=completed and verdict in PARSED if judged else None,
                strict_structure=completed and structure(row, kind, verdict) if judged else None,
                passed=completed and verdict == 'pass' if judged else None,
                fields=field_hits(row, kind, name, completed))


def summarize(samples):
    metrics = {}
    for k in METRICS:
        observed = [s['metrics'][k] for s in samples if s['metrics'][k] is not None]
        total = sum(observed) if observed else None
        if isinstance(total, float) and not isfinite(total):
            total = None
        metrics[k] = dict(observed=len(observed), missing=len(samples)-len(observed), sum=total)
    applicable = sum(s['graded'] for s in samples)

    def rate(name):
        known = [s[name] for s in samples if s[name] is not None]
        return dict(count=sum(known), applicable=applicable, known=len(known),
                    missing=applicable-len(known), rate_known=sum(known)/len(known) if known else None,
                    rate_all=sum(known)/applicable if applicable else None)
    fields = [s['fields'] for s in samples if s['fields'] is not None]
    correct, total = sum(f['correct'] for f in fields), sum(f['total'] for f in fields)
    return dict(samples=len(samples), completion=dict(Counter(s['completion'] for s in samples)),
                finish=dict(Counter(s['finish'] or 'unreported' for s in samples)),
                metrics=metrics, strict_json=rate('strict_json'), strict_structure=rate('strict_structure'), passed=rate('passed'),
                fields=dict(correct=correct, total=total, observed=len(fields), missing=applicable-len(fields),
                            fence_allowed=sum(f['basis'] == 'fence_allowed' for f in fields),
                            rate=correct/total if total else None))


def compare(baseline, candidate):
    reports, rows = [], []
    groups = defaultdict(lambda: [[], []])
    attempts, report_copies = defaultdict(list), defaultdict(list)
    for side, files in enumerate((baseline, candidate)):
        seen_reports, seen_attempts = set(), {}
        for index, report in enumerate(files, 1):
            info = dict(side=side, report=index, status='accepted')
            reports.append(info)
            if not isinstance(report, dict):
                info['status'] = 'invalid_report'
                continue
            quality = report.get('format') == 'ae.quality.v1' and 'requests' in report
            kind = 'quality' if quality else 'speed'
            scenario = report.get('scenario_sha256' if quality else 'scenario')
            records = report.get('requests' if quality else 'records')
            summary = object_or_empty(report.get('summary'))
            checks = [summary.get(k) for k in ('drained', 'balanced')] if quality else []
            ledger = ('failed' if any(v is False for v in checks) else
                      'verified' if checks and all(v is True for v in checks) else 'unknown')
            index_in_load = count(report.get('round', 1))
            phase = 'new' if quality or index_in_load == 1 else 'resident' if index_in_load else None
            if report.get('load_phase', phase) != phase:
                phase = None
            if not isinstance(records, dict) or not records:
                info['status'] = 'invalid_report'
                continue
            try:
                report_sig = signature(report)
            except (ValueError, OverflowError, TypeError, RecursionError):
                info['status'] = 'invalid_report'
                continue
            repeated_report = report_sig in seen_reports
            seen_reports.add(report_sig)
            info.update(kind=kind, phase=phase, samples=len(records), scenario=scenario if digest(scenario) else None,
                        ledger=ledger, startup_s=duration(report.get('startup_s')),
                        suite_elapsed_s=duration(summary.get('elapsed_s')) if quality else None)
            if repeated_report:
                info['status'] = 'duplicate_report'
            for name, raw in records.items():
                row = object_or_empty(raw)
                attempt = row.get('id')
                attempt = attempt if isinstance(attempt, str) and attempt else None
                inp = row.get('input_sha256')
                entry = dict(side=side, report=index, kind=kind, phase=phase, problem=name, ledger=ledger,
                             scenario=scenario if digest(scenario) else None,
                             input_sha256=inp if digest(inp) else None, **sample(raw, kind, name))
                rows.append(entry)
                entry['pair_status'] = 'unmatched'
                # Without an ID, a byte-equivalent record for the same task
                # cannot establish an independent run just by changing startup_s.
                row_sig = signature(raw)
                if not attempt and phase and digest(scenario) and digest(inp):
                    attempt = (kind, scenario, phase, name, row_sig)
                attempt_key = (attempt, row_sig) if attempt else None
                if repeated_report or (attempt_key and attempt_key in seen_attempts):
                    entry['pair_status'] = 'duplicate_sample'
                    # Preserve explicit failed ledger evidence from any copy
                    # of the same request, regardless of input-file order.
                    if ledger == 'failed' and attempt_key in seen_attempts:
                        seen_attempts[attempt_key]['ledger'] = 'failed'
                    continue
                report_copies[report_sig].append(entry)
                if attempt_key:
                    seen_attempts[attempt_key] = entry
                    attempts[attempt].append((entry, attempt_key[1]))
                if phase is None or not digest(scenario) or not digest(inp) or not isinstance(raw, dict):
                    entry['pair_status'] = 'invalid_identity'
                    continue
                key = kind, scenario, phase, name, inp
                groups[key][side].append((entry, row.get('output_sha256')))
    # Request IDs are process-local evidence, not global attempt identities.
    # Equal IDs with different contents may be independent (or conflicting
    # copies). Retain them in all-sample counts, but do not pair them.
    for entries in attempts.values():
        if len({sig for _, sig in entries}) > 1:
            for e, _ in entries:
                e['pair_status'] = 'conflicting_attempt_id'
        elif len({e['side'] for e, _ in entries}) > 1:
            for e, _ in entries:
                e['pair_status'] = 'duplicate_across_sides'
    for entries in report_copies.values():
        if len({e['side'] for e in entries}) > 1:
            for e in entries:
                if e['pair_status'] != 'conflicting_attempt_id':
                    e['pair_status'] = 'duplicate_across_sides'

    pairs = []
    paired = [[], []]
    same_output = [[], []]
    for left, right in groups.values():
        left, right = ([item for item in side if item[0]['pair_status'] == 'unmatched'] for side in (left, right))
        if len(left) > 1 or len(right) > 1:
            for entry, _ in left + right:
                entry['pair_status'] = 'ambiguous_repeat'
        elif left and right:
            a, x = left[0]
            b, y = right[0]
            output = 'same' if digest(x) and x == y else 'changed' if digest(x) and digest(y) else 'unknown'
            # quality_gate writes failed whole-run reconciliation reports before
            # exiting nonzero, even if every recorded request looked normal.
            both = (a['completion'] == b['completion'] == 'completed'
                    and all(s['ledger'] != 'failed' for s in (a, b)))
            a['pair_status'] = b['pair_status'] = 'paired'
            pairs.append(dict(problem=a['problem'], baseline_report=a['report'], candidate_report=b['report'],
                              kind=a['kind'], phase=a['phase'], scenario=a['scenario'], input_sha256=a['input_sha256'],
                              output=output, both_completed=both))
            if both:
                paired[0].append(a)
                paired[1].append(b)
                if output == 'same':
                    same_output[0].append(a)
                    same_output[1].append(b)
    def split(samples):
        # Do not pool different scenarios or report formats.
        cohorts = defaultdict(list)
        for s in samples:
            unproven = s['report'] if s['scenario'] is None or s['phase'] is None else None
            cohorts[s['kind'], s['scenario'], s['phase'], unproven].append(s)
        return [dict(kind=kind, scenario=scenario, phase=phase, unproven_report=unproven, **summarize(items))
                for (kind, scenario, phase, unproven), items in cohorts.items()]
    result = {}
    for side, label in enumerate(('baseline', 'candidate')):
        supplied = [r for r in rows if r['side'] == side]
        included = [r for r in supplied if r['pair_status'] != 'duplicate_sample']
        result[label] = dict(supplied=len(supplied), excluded_duplicates=len(supplied)-len(included),
                             all_samples=split(included), paired_completed=split(paired[side]),
                             paired_completed_same_output=split(same_output[side]))
    return dict(**result, reports=reports, samples=rows, pairs=pairs)


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate JSON key')
    return result


def read(path):
    def reject(value):
        raise ValueError('nonfinite JSON number')
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=unique, parse_constant=reject)
    except (OSError, ValueError, UnicodeError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', nargs='+', type=Path, required=True)
    parser.add_argument('--candidate', nargs='+', type=Path, required=True)
    args = parser.parse_args()
    result = compare([read(path) for path in args.baseline], [read(path) for path in args.candidate])
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 2 if any(r['status'] == 'invalid_report' for r in result['reports']) else 0


if __name__ == '__main__':
    raise SystemExit(main())
