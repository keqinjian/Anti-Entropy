"""Compare two frozen challenge reports. Never grade an unfinished generation."""
import argparse
import json
from pathlib import Path


def compare(before, after):
    if (before['model'] != after['model'] or len(before['rounds']) != len(after['rounds'])
            or not before['results'] or before['results'].keys() != after['results'].keys()):
        raise ValueError('need completed runs of one model, same groups and widths')
    frozen = bool(before.get('cases_sha256') and after.get('cases_sha256'))
    if frozen and before['cases_sha256'] != after['cases_sha256']:
        raise ValueError('case digests differ')

    rows = {}
    for key, new in after['results'].items():
        old = before['results'][key]
        row = {}
        if key != 'prefill':
            pairs = [(a[key], b[key]) for a, b in zip(before['rounds'], after['rounds'])]
            answers = []
            for left, right in pairs:
                if (left['limit'] != right['limit'] or left['inputs'] != right['inputs']
                        or len(left['clients']) != len(right['clients'])):
                    raise ValueError(f'input or output limits differ in {key}')
                for x, y in zip(left['clients'], right['clients']):
                    if x['prompt_sha256'] != y['prompt_sha256']:
                        raise ValueError(f'prompt digest differs in {key}')
                    answers.append(x['output_sha256'] == y['output_sha256'])
            row.update(matching_answers=sum(answers), answers=len(answers),
                       worst_first_ms=[max(p[i]['last_first_ms'] for p in pairs) for i in (0, 1)])
        a, b = old['median_tps'], new['median_tps']
        row.update(before=a, after=b, change_pct=round(100 * (b / a - 1), 2) if a and b else None)
        rows[key] = row
    return dict(model=after['model'], groups=len(after['rounds']), results=rows,
                prompt_check='full-set' if frozen else 'generation-only',
                plans=[r['plan'] for r in (before, after)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    args = parser.parse_args()
    delta = compare(*(json.loads(p.read_text(encoding='utf-8')) for p in (args.before, args.after)))
    print(json.dumps(delta, indent=2, allow_nan=False))
