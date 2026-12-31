"""Audit the Qwen4 tool-history fixture and emit frozen native and token-ID controls."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import quality_gate as quality
from compare_strata import ids_hash
from workflow_bench import digest


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def results(body):
    """Validate the join independently of the generator, using only the wire messages."""
    calls = body['messages'][1]['tool_calls']
    by_id = quality.unique([(c['id'], quality.parse(c['function']['arguments'])['pipeline']) for c in calls])
    seen = {}
    for m in body['messages'][2:-1]:
        pipeline = by_id[m['tool_call_id']]
        data = quality.parse(m['content'])
        if data['pipeline'] != pipeline or pipeline in seen or m['name'] != 'list_runs':
            raise ValueError('Tool call and result disagree')
        seen[pipeline] = data['runs']
    if len(seen) != len(calls):
        raise ValueError('Missing tool result')
    return seen


def ranked(rows):
    return sorted((r for r in rows if r['branch'] == 'stable' and r['status'] == 'fail'),
                  key=lambda r: int(r['run']), reverse=True)


def expected(row):
    return [['read_report', dict(run=row['run'], lane=row['lane'], logs=False)]]


def cases():
    original, target = quality.refill_case()
    rows = results(original)['worker']
    best, second, *_ = ranked(rows)
    if digest(expected(best)) != digest(target):
        raise ValueError('Independent oracle disagrees with the fixture')
    tasks = {'tool/refill': (original, target)}

    def add(name, prompt, pipeline='worker'):
        tasks['tool/' + name] = prompt, expected(ranked(results(prompt)[pipeline])[0])

    prompt = deepcopy(original)
    prompt['messages'][2:4] = reversed(prompt['messages'][2:4])
    add('ordered-results', prompt)
    prompt = deepcopy(original)
    prompt['messages'][-1]['content'] = prompt['messages'][-1]['content'].replace('worker', 'web')
    add('web', prompt, 'web')
    for variant in ('swap', 'new-max', 'short'):
        prompt = deepcopy(original)
        worker = next(m for m in prompt['messages'] if m.get('tool_call_id') == 'call_worker')
        data = quality.parse(worker['content'])
        runs = data['runs']
        i, j = rows.index(best), rows.index(second)
        if variant == 'swap':
            runs[i], runs[j] = runs[j], runs[i]
        elif variant == 'new-max':
            runs[i]['run'] = '099999'
        else:
            for message in prompt['messages'][2:-1]:
                part = quality.parse(message['content'])
                part['runs'] = ranked(part['runs'])[:2][::-1]
                message['content'] = compact(part)
        if variant != 'short':
            worker['content'] = compact(data)
        add(variant, prompt)
    return tasks


def historical(report, prompt):
    row = report['requests']['tool/refill']
    body = dict(prompt, max_tokens=1800, reasoning_effort='off', stream=True,
                stream_options={'include_usage': True})
    if row['input_sha256'] != digest(body):
        raise ValueError('Baseline used a different task or request budget')
    # Compare only concrete, valid calls to reports in the supplied tool results.
    matches = []
    for pipeline, rows in results(prompt).items():
        eligible = ranked(rows)
        for i, record in enumerate(rows):
            name, arguments = expected(record)[0]
            message = ['', [dict(name=name, arguments=compact(arguments))]]
            if digest(message) == row['output_sha256']:
                rank = eligible.index(record)+1 if record in eligible else None
                matches.append(dict(pipeline=pipeline, row=i+1, rank=rank, **record))
    return dict(finish=row['finish'], input_tokens=row['engine']['input_tokens'],
                cached_tokens=row['engine']['cached_tokens'], output_sha256=row['output_sha256'],
                matching_calls=matches)


def tokenizer(folder):
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    spec = json.loads((folder/'tokenizer.json').read_text(encoding='utf-8'))
    model = models.BPE.from_file(str(folder/'vocab.json'), str(folder/'merges.txt'),
                                 ignore_merges=spec['ignore_merges'])
    enc = Tokenizer(model)
    enc.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(spec['pre_pattern']), 'isolated'),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    enc.decoder = decoders.ByteLevel()
    enc.add_special_tokens(['<|im_start|>', '<|im_end|>', '<think>', '</think>', '<tool_call>', '</tool_call>'])
    return enc


def render(folder, prompt, canonical):
    """Use one off-mode template, varying only the JSON serialization of tool signatures."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    template = (folder/'chat_template.jinja').read_text(encoding='utf-8')
    # Ignore training-mask delimiters. These fixtures contain no literal control tokens.
    template = template.replace('{%- generation -%}', '').replace('{%- endgeneration -%}', '')
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    if canonical:  # Match nlohmann::json in AE's configure_tools().
        env.filters['tojson'] = lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    else:
        env.filters['tojson'] = lambda value: json.dumps(value, ensure_ascii=False)
    data = deepcopy(prompt)
    for call in data['messages'][1]['tool_calls']:
        fn = call['function']
        fn['arguments'] = quality.parse(fn['arguments'])
    return env.from_string(template).render(**data, reasoning_effort='off', add_generation_prompt=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, help='Strata root with pack/tokenizer. ID export uses tokenizers and jinja2.')
    p.add_argument('--baseline', type=Path, nargs='+')
    args = p.parse_args()
    tasks = cases()
    original = tasks['tool/refill'][0]
    eligible = {k: ranked(v) for k, v in results(original).items()}
    summary = dict(expected=tasks['tool/refill'][1], candidates={k: len(v) for k, v in eligible.items()})
    files = {'cases': tasks}
    if args.baseline:
        summary['historical'] = {f.stem: historical(json.loads(f.read_text(encoding='utf-8')), original)
                                 for f in args.baseline}
    if args.data:
        folder = args.data/'pack/tokenizer'
        enc = tokenizer(folder)
        summary['tokens'] = {}
        for name, canonical in [('canonical', True), ('jinja', False)]:
            text = render(folder, original, canonical)
            encoded = enc.encode(text)
            ids = encoded.ids
            if text != enc.decode(ids, skip_special_tokens=False):
                raise ValueError('Token round-trip mismatch')
            if text != render(folder, tasks['tool/ordered-results'][0], canonical):
                raise ValueError('Parallel tool results did not follow their originating calls')
            files[name] = dict(input_ids=ids, rendered=text)
            positions = {}
            for record in eligible['worker'][:2]:
                run = record['run']
                start = text.index(compact(record)) + compact(record).index(run)
                positions[run] = [encoded.char_to_token(start), encoded.char_to_token(start + len(run) - 1)]
            summary['tokens'][name] = dict(count=len(ids), sha256=ids_hash(ids),
                                           worker_top_two_ids_zero_based_inclusive=positions)
    files['audit'] = summary
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in files.items():
        (args.out/f'{name}.json').write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
