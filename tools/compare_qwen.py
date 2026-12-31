"""Qwen4: two uncached reads per engine, first warms the execution path."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from compare_engines import elapsed, identity, llama, sha
from compare_strata import decode_text, ids_hash, run_ae, single_request, strata_args
from doctor import qwen4_receipt
from local_service import check_benchmark_host, launch
from throughput_service import sample


VARIANTS = ('strict', 'boost', 'strict-mtp', 'boost-mtp', 'llama',
            'strata', 'strata-mtp', 'maya', 'maya-mtp')


def ae_pair(a, env, variant, text, ids):
    mode = variant.removesuffix('-mtp')
    depth = 2 if variant.endswith('-mtp') else 0
    options = ['--no-prefix-cache', '--seed', '1', '--cores', str(a.cores), '--window', str(a.window),
               '--sgemm', '--matmul', mode, '--projection-cache-mib', 'auto', '--mtp', str(depth),
               '--lookup', '0', '--ram-mib', str(a.ram_mib), '--vram-mib', str(a.vram_mib)]
    cfg = argparse.Namespace(ae=a.ae, weights=a.weights, gpu=0, context=a.context, options=options)
    runs = []
    with launch(cfg, env=env, deadline=time.monotonic() + a.timeout) as server:
        plan = server.plan
        recipe = plan.get('boost_matmul') if mode == 'boost' else mode
        if (plan['matmul'], plan['mtp_max'], plan['lookup_max'], plan['prefix_cache']) != (recipe, depth, 0, False):
            raise RuntimeError('unexpected matrix, MTP, lookup or prefix policy')
        for _ in range(2):
            data = sample(server, 0, threading.Barrier(1), a.max_tokens, False, text)
            r = server.call('requests')['recent'][0]
            if (r['id'] != data['id'] or r['cached_tokens'] or r['input_tokens'] != len(ids)
                    or data['input_tokens'] != len(ids) or r['lookup_proposed']
                    or r['output_tokens'] != data['output_tokens']):
                raise RuntimeError('unexpected AE prompt, cache or response accounting')
            runs.append(dict(prompt_tokens=r['input_tokens'], sampled_tokens=r['output_tokens'],
                             finish=data['reason'], proposed=r['proposed'], accepted=r['accepted'],
                             cached_tokens=r['cached_tokens'],
                             prefill_tps=r['prefill_tps'], decode_tps=r['decode_tps'], prompt_ms=r['prompt_ms'],
                             model_first_ms=r['model_first_ms'], first_ms=data['first_ms'],
                             request_ms=elapsed(data['start'], data['end']), output_sha256=data['output_sha256']))
    return dict(plan=plan, options=options, first=runs[0], warm=runs[1])


def llama_pair(a, env, shards, ids):
    _, result = llama(a, shards[0], ids, env)

    def timing(row):
        return dict(**row['metrics'], first_ms=row['request_to_visible_ms'], request_ms=row['request_ms'],
                    cached_tokens=row['timings'].get('cache_n', 0),
                    prompt_ms=row['timings']['prompt_ms'], output_sha256=row['visible_sha256'])

    return dict(first=timing(result), warm=timing(result['warm_diagnostic']))


def pipe_pair(a, env, variant, shards, ids):
    engine = variant.removesuffix('-mtp')
    mtp = variant.endswith('-mtp')
    if engine == 'maya':
        env = dict(env, MAYA_Q4_NO_REUSE='1')
        cmd = [a.maya, '--serve', '--model', shards[0], '--backend', 'cuda', '--gpus', '0',
               '--cpu-threads', str(a.cores), '--max-context', str(a.context), '--prefill', str(a.window),
               '--prompt-cache', '0', '--ignore-cal', '--kv', 'f16', '--drafting', 'mtp' if mtp else 'off']
    else:
        spec = argparse.Namespace(**{**vars(a), 'mtp': mtp, 'depth': 2})
        cmd = [a.strata, *strata_args(spec, shards), '--short-read', '0', '--lookup-chain', '0',
               '--prompt-cache', '0', '--kv-resident', '0', '--spec-min-p', '0']
    log_path = a.out.with_suffix('.' + variant + '.log')
    runs = []
    check_benchmark_host()
    with log_path.open('wb') as log, subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
            text=True, encoding='utf8', errors='replace', env=env) as child:
        timeout = threading.Timer(a.timeout, child.kill)
        timeout.start()
        try:
            if not any(line.startswith('READY') for line in child.stdout):
                raise RuntimeError(f'{variant} exited before READY, see {log_path}')
            for _ in range(1 if a.input_ids else 2):
                # Both protocols put generated/input tokens and reused positions in DONE fields 1, 2, 8.
                samples, row = single_request(child, ids, a.max_tokens)
                done = row['done'].split()
                prompt_ms = float(done[3])
                row['first_ms'] = row.pop('ttft_ms')
                row.update(prompt_ms=prompt_ms, cached_tokens=int(done[8]), prefill_tps=len(ids)*1000/prompt_ms)
                runs.append(row)
            child.stdin.write('QUIT\n')
            child.stdin.flush()
            child.stdout.read()
            if child.wait():
                raise RuntimeError(f'{variant} exit failure, see {log_path}')
        finally:
            timeout.cancel()
            if child.poll() is None:
                child.kill()
    if a.input_ids:
        return samples, dict(metrics=runs[0])
    return dict(command=list(map(str, cmd)), first=runs[0], warm=runs[1])


def replay_ids(a, env, variant, shards, ids):
    """Single cold diagnostic. Bypass every HTTP chat template and tool parser."""
    if variant == 'llama':
        samples, result = llama(a, shards[0], ids, env)
    elif variant.startswith(('strata', 'maya')):
        samples, result = pipe_pair(a, env, variant, shards, ids)
    else:
        options = ['--gpu', '0', '--cores', str(a.cores), '--context', str(a.context), '--window', str(a.window),
                   '--ram-mib', str(a.ram_mib), '--vram-mib', str(a.vram_mib), '--sgemm', '--temperature', '0',
                   '--effort', 'off', '--seed', '1', '--projection-cache-mib', 'auto', '--lookup', '0',
                   '--matmul', variant.removesuffix('-mtp'), '--mtp', '2' if variant.endswith('-mtp') else '0',
                   '--max-tokens', str(a.max_tokens), '--trace-input', '--trace-output']
        cmd = [a.ae, 'run', a.weights, *options, '--tokens', ','.join(map(str, ids))]
        check_benchmark_host()
        proc = subprocess.run(cmd, env=env, timeout=a.timeout, capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr[-800:].decode(errors='replace'))
        trace = [json.loads(line) for line in proc.stderr.splitlines() if line.startswith(b'{')]
        if not any(row.get('input_ids') == ids for row in trace):
            raise RuntimeError('AE input IDs differ')
        samples = next(row['output_ids'] for row in trace if 'output_ids' in row)
        result = dict(plan=next(row for row in trace if 'stages' in row), options=options,
                      metrics=next(row for row in trace if 'finish' in row))
    if not samples or result['metrics']['prompt_tokens'] != len(ids):
        raise RuntimeError('No raw samples or input length changed')
    result.update(output_ids=samples, raw=decode_text(a.data/'pack/tokenizer', samples).decode(errors='replace'))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('ae', 'llama', 'strata', 'maya', 'data', 'out'):
        p.add_argument('--'+name, type=Path, required=name not in ('llama', 'strata', 'maya'))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--prompt-file', type=Path)
    group.add_argument('--input-ids', type=Path, help='JSON with input_ids for one raw replay per engine, no timing pair')
    p.add_argument('--only', choices=VARIANTS, nargs='+', help='Ordered subset, e.g. --only boost-mtp maya-mtp')
    p.add_argument('--gpu', type=int, default=0, help='PCI bus order')
    p.add_argument('--cores', type=int, default=4)
    p.add_argument('--context', type=int, default=16384)
    p.add_argument('--window', type=int, default=4096)
    p.add_argument('--max-tokens', type=int, default=192)
    p.add_argument('--timeout', type=int, default=300, help='Seconds per engine')
    p.add_argument('--ram-mib', type=int, default=24576, help='AE host allocation limit')
    p.add_argument('--vram-mib', type=int, default=45056, help='AE device allocation limit')
    a = p.parse_args()
    variants = a.only or VARIANTS
    if a.cores < 2 or a.max_tokens < 2 or len(set(variants)) != len(variants):
        p.error('use >=2 cores, >=2 generated tokens and unique variants')
    binaries = {'ae': identity(a.ae, True)}
    for engine in ('llama', 'strata', 'maya'):
        if any(tag.startswith(engine) for tag in variants):
            if not getattr(a, engine):
                p.error(f'provide --{engine} or select an applicable --only subset')
            binaries[engine] = identity(getattr(a, engine), True)
    # A local Studio download contains the shards directly. Only Strata
    # and raw token decoding require the separate conversion directory.
    a.weights = a.data / 'weights'
    if not a.weights.is_dir() and not (a.input_ids or 'strata' in binaries):
        a.weights = a.data
    shards = sorted(a.weights.glob('*.gguf'))
    if len(shards) != 2:
        p.error('expected two Qwen4 GGUF shards')
    variant = qwen4_receipt(a.weights)
    if 'strata' in binaries:
        manifest = json.loads((a.data / 'pack/conversions.json').read_text(encoding='utf8'))
        if manifest['source_shards'] != [dict(name=f.name, size=f.stat().st_size) for f in shards]:
            p.error('Strata pack does not match the Qwen4 GGUF shards')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('STRATA_', 'MAYA_', 'AE_', 'LLAMA_ARG_'))}
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(a.gpu), OMP_NUM_THREADS=str(a.cores))
    check_benchmark_host()
    host = json.loads(subprocess.check_output([a.ae, 'devices'], env=env, timeout=30))
    if len(host['devices']) != 1:
        p.error('expected one visible GPU')
    if a.out.exists():
        p.error('choose a new --out path')
    a.review_case = None
    a.llama_native, a.llama_repeat = True, not a.input_ids
    if a.input_ids:
        ids = json.loads(a.input_ids.read_text(encoding='utf-8-sig'))['input_ids']
        if not ids or any(type(i) is not int or i < 0 for i in ids):
            p.error('expected nonnegative input token IDs')
    else:
        # Match ae run --prompt-file: remove a leading BOM but keep CRLF.
        text = a.prompt_file.read_bytes().decode('utf-8-sig')
        trace = argparse.Namespace(**{**vars(a), 'max_tokens': 1, 'mtp': False, 'matmul': 'strict',
                                      'projection_cache_mib': None})
        ids, _, _ = run_ae(trace, env, weights=a.weights)
    if len(ids) + a.max_tokens > a.context:
        p.error('context must hold the full prompt and output budget')
    report = dict(variant, format='ae.compare.qwen.v1', status='different-contract', binaries=binaries,
                  device=host['devices'][0], weights=[identity(f) for f in shards],
                  input_ids_sha256=ids_hash(ids), prompt_tokens=len(ids), max_tokens=a.max_tokens,
                  cores=a.cores, context=a.context, window=a.window,
                  protocol='Greedy off. AE CLI traces IDs, HTTP repeats the same text and checks input count. '
                           'Others consume those IDs. Prefix reuse forbidden. Pairs repeat on the same process. '
                           'Prefill uses engine prompt time. HTTP first nonblank vs first pipe token. '
                           'Pipe decode uses first to last token. No forced EOS suppression.',
                  runs={})
    if a.input_ids:
        report.update(format='ae.compare.raw.v1', protocol='One greedy cold replay of supplied IDs per engine. '
                      'No chat template, tool parser or paired speed comparison.', source=identity(a.input_ids, True))
    else:
        report['prompt_sha256'] = sha(text.encode())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for tag in variants:
        try:
            if a.input_ids:
                result = report['runs'][tag] = replay_ids(a, env, tag, shards, ids)
                print(tag, result['metrics']['finish'], len(result['output_ids']), flush=True)
                continue
            if tag == 'llama':
                pair = llama_pair(a, env, shards, ids)
            elif tag.startswith(('strata', 'maya')):
                pair = pipe_pair(a, env, tag, shards, ids)
            else:
                pair = ae_pair(a, env, tag, text, ids)
            rows = [pair['first'], pair['warm']]
            for row in rows:
                if row['cached_tokens']:
                    raise RuntimeError(f"unexpected prefix reuse: {row['cached_tokens']} tokens")
                if row['finish'] not in ('stop', 'eos', 'eog', 'length', 'limit') or not 0 < row['sampled_tokens'] <= a.max_tokens:
                    raise RuntimeError(f"invalid generation: {row['finish']} ({row['sampled_tokens']} tokens)")
                if not tag.endswith('-mtp') and row.get('proposed'):
                    raise RuntimeError('unexpected speculation')
            pair['full_budget'] = all(r['sampled_tokens'] == a.max_tokens for r in rows)
            report['runs'][tag] = pair
            print(tag, pair['warm'], flush=True)
        except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as e:
            errors.append(tag)
            report['runs'][tag] = dict(error=str(e))
            print(tag, e, flush=True)
        finally:
            a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')
    if errors:
        raise SystemExit('Failed: ' + ', '.join(errors))


if __name__ == '__main__':
    main()
