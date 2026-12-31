"""Compare equal-byte precision layouts on the fixed M5ba captures (NumPy).

    python tools/kv_prior.py --out out/m5bc/kv_prior.json

The first 2048 rows calibrate layer scores and remain FP32. Rank suffix pages
at encoding time from their own K,V and prefix statistics. Only evaluation
sees the last query. Dense pre-gate attention is a local error measurement.
The prior counts remaining MoE gates, including the current block. It does
not predict expert identities. M5bb route interventions are reported apart.
"""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .kv_sensitivity import ROW, TOKENS, TRAIN, half, int8
else:
    from kv_sensitivity import ROW, TOKENS, TRAIN, half, int8

import numpy as np

PAGE = 64
PAGES = (TOKENS - TRAIN) // PAGE
ENCODE = dict(f32=np.asarray, f16=half, i8=int8)


def perturbation(k, v, low_k, low_v):
    """Uniform attention, isotropic queries. Estimate K and V rounding variance."""
    def power(x):
        return (x ** 2).reshape(-1, 2, 256).sum(axis=2)

    center = v[:TRAIN].mean(axis=0)
    delta = power(low_v - v) + power(low_k - k) * power(v - center) / 256
    return delta.mean(axis=1) / power(v[:TRAIN]).mean()


def layer_parts(query, k, v):
    """One numerator and denominator per page, with a common softmax shift."""
    q = query.reshape(2, -1, 256).astype(np.float64)
    logits, values, noise = {}, {}, {}
    for fmt, encode in ENCODE.items():
        x, y = encode(k), encode(v)
        logits[fmt] = q @ x.reshape(TOKENS, 2, 256).transpose(1, 2, 0) / 16
        values[fmt] = y.reshape(-1, PAGE, 2, 256).transpose(0, 2, 1, 3)
        noise[fmt] = perturbation(k, v, x, y)
    peak = np.maximum.reduce([z.max(axis=-1, keepdims=True) for z in logits.values()])
    parts = {}
    for fmt, z in logits.items():
        p = np.exp(z - peak).reshape(2, q.shape[1], -1, PAGE).transpose(2, 0, 1, 3)
        parts[fmt] = np.concatenate((p @ values[fmt], p.sum(axis=-1, keepdims=True)), axis=-1)
    return parts, noise


def top(scores, count):
    order = np.argsort(-scores, axis=-1, kind='stable')
    mask = np.zeros_like(scores, dtype=bool)
    np.put_along_axis(mask, order[..., :count], True, axis=-1)
    return mask


def uniform(length, count):
    # Average the squared error over every phase of a regular allocation.
    shifts = np.arange(length)[:, None]
    offsets = np.arange(count) * length // count
    mask = np.zeros((length, length), dtype=bool)
    mask[shifts, (shifts + offsets) % length] = True
    return np.unique(mask, axis=0)


def layouts(delta, remaining):
    layers = len(delta)
    train = delta[:, :TRAIN].mean(axis=1)
    pages = delta[:, TRAIN:].reshape(layers, PAGES, PAGE).mean(axis=2)
    quarter = (layers + 3) // 4
    for count in (quarter, layers - quarter):
        choices = dict(uniform=uniform(layers, count), early=np.arange(layers) < count,
                       late=np.arange(layers) >= layers-count, noise=top(train, count),
                       prior=top(train * remaining, count))
        masks = {name: np.broadcast_to(a[..., None], (*a.shape, PAGES)) for name, a in choices.items()}
        # Spend the same number of pages in two ways. Either spread the tail
        # across layers, or protect one recent page each before ranking layers.
        total = count * PAGES
        age = np.arange(PAGES-1, -1, -1)
        masks['recent'] = age * layers + np.arange(layers)[:, None] < total
        for policy, priority in (('early_recent', remaining), ('prior_recent', train * remaining)):
            rank = np.argsort(np.argsort(-priority, kind='stable'))
            masks[policy] = (age == 0) | (rank[:, None] * (PAGES-1) + age-1 < total-layers)
        yield f'layers_{count}', masks
    for count in (1, 2):
        recent = np.broadcast_to(np.arange(PAGES) >= PAGES-count, pages.shape)
        choices = dict(uniform=np.broadcast_to(uniform(PAGES, count)[:, None, :],
                                               (PAGES // count, *pages.shape)),
                       recent=recent, noise=top(pages, count),
                       prior=top((pages * remaining[:, None]).ravel(), layers*count).reshape(pages.shape))
        if count == 2:
            choices['ends'] = np.broadcast_to(np.isin(np.arange(PAGES), [0, PAGES-1]), pages.shape)
            choices['recent_noise'] = np.column_stack((top(pages[:, :-1], 1), np.ones(layers, bool)))
        yield f'pages_{count}', choices


def compare(parts, low, high, delta, remaining):
    def output(x):
        return x[..., :256] / x[..., 256:]

    prefix = parts['f32'][:, :-PAGES].sum(axis=1)
    truth = parts['f32'][:, -PAGES:].sum(axis=1)
    old = parts[low][:, -PAGES:]
    gain = parts[high][:, -PAGES:] - old
    base = old.sum(axis=1)
    layers = len(remaining)

    def evaluate(mask):
        # One policy or all the uniformly spaced phases, never a best phase.
        masks = mask.reshape(-1, layers, PAGES)
        correction = masks.transpose(1, 0, 2) @ gain.reshape(layers, PAGES, -1)
        observed = base + correction.swapaxes(0, 1).reshape(len(masks), *base.shape)
        scores = {}
        for name, start in (('full', prefix), ('suffix', 0)):
            ref = output(start + truth)
            e = ((output(start + observed) - ref) ** 2).sum(axis=(2, 3, 4)).mean(axis=0)
            signal = (ref ** 2).sum(axis=(1, 2, 3))
            scores[name+'_ppm'] = float(np.sqrt(e.sum() / signal.sum()) * 1e6)
            # Normalize each layer independently before applying the depth prior.
            scores[name+'_depth_ppm'] = float(np.sqrt(np.average(e / signal, weights=remaining)) * 1e6)
        return scores

    result = dict(base=evaluate(np.zeros((layers, PAGES), bool)),
                  prefix_variance_delta=delta[:, :TRAIN].mean(axis=1).tolist())
    for label, choices in layouts(delta, remaining):
        counts = {int(n) for m in choices.values() for n in m.sum(axis=(-1, -2)).reshape(-1)}
        assert len(counts) == 1
        n = counts.pop()
        budget = (TOKENS-TRAIN) * layers * ROW[low] + PAGE * n * (ROW[high] - ROW[low])
        scores = {name: evaluate(mask) for name, mask in choices.items()}
        result[label] = dict(upgraded_pages=n, suffix_bytes=budget, methods=scores)
        if label.startswith('layers'):
            result[label]['pages_per_layer'] = {k: v.sum(axis=1).tolist()
                                                for k, v in choices.items() if k != 'uniform'}
        else:
            result[label]['prior_pages'] = np.argwhere(choices['prior']).tolist()
    return result


def model(root, name, layers, heads):
    kv = np.memmap(root / (name+'.f32'), mode='r', dtype='<f4').reshape(layers, 2, TOKENS, 512)
    query = np.fromfile(root / (name+'.q'), dtype='<f4').reshape(layers, heads, 256)
    results = [layer_parts(q, k, v) for q, (k, v) in zip(query, kv)]
    parts = {fmt: np.stack([p[fmt] for p, _ in results]) for fmt in ENCODE}
    noise = {fmt: np.stack([s[fmt] for _, s in results]) for fmt in ENCODE}
    remaining = 1 + 4 * np.arange(layers-1, -1, -1)
    out = dict(kv_sha256=hashlib.sha256(kv).hexdigest(), query_sha256=hashlib.sha256(query).hexdigest(),
               remaining_gates=remaining.tolist(), prefix_bytes=TRAIN * layers * ROW['f32'])
    for low, high in (('i8', 'f16'), ('f16', 'f32'), ('i8', 'f32')):
        out[low+'_to_'+high] = compare(parts, low, high, noise[low]-noise[high], remaining)
    return out


def diagnostics(root):
    def read(stem):
        return json.loads((root / (stem+'.json')).read_text(encoding='utf-8-sig'))

    routes = read('routes')
    records = routes['records']
    task = records['fp32']['task']
    route = {}
    for name in ('fp16', 'int8'):
        for label in (name, name+'_fix8', name+'_fix24'):
            row = records[label]
            changed = row['router_set_changes']
            route[label] = dict(first_eight=sum(changed[:8]), later=sum(changed[8:]), passed=row['ok'])
    # These other prompts evaluate existing layouts only. No labels enter the prior.
    gates = {}
    for stem in ('fi8', 'fprefix8', 'qi8', 'qprefix8', 'qfit-i8'):
        report = read('gate-'+stem)
        other = set(report['requests']) - {task}
        gates[stem] = dict(tasks=len(other), **{k: len(other.intersection(report['comparison'][k]))
                                               for k in ('lost', 'gained', 'changed')})
    return dict(task=task, input_tokens=routes['summary']['prompt_tokens'],
                flash_route_rows=route, other_prompts_existing_layouts=gates)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--captures', type=Path, default=Path('out/m5ba'))
    parser.add_argument('--diagnostics', type=Path, default=Path('out/m5bb'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = dict(schema='ae.kv_prior/1', train=TRAIN, suffix=TOKENS-TRAIN, page=PAGE,
                  diagnostics=diagnostics(args.diagnostics))
    for name, layers, heads in (('q', 10, 16), ('f', 12, 24)):
        result = model(args.captures, name, layers, heads)
        report[name] = result
        for group in ('layers_3', 'pages_1', 'pages_2'):
            scores = result['i8_to_f16'][group]['methods']
            print(name, group, {k: round(v['full_ppm'], 1) for k, v in scores.items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
