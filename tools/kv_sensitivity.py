"""Measure K/V rounding sensitivity with a single captured query (NumPy).

    python tools/kv_sensitivity.py out/m5ba/f.f32 --layers 12 --query out/m5ba/f.q --out out/m5bb/f.json

The query at position 3071 attends densely to all rows through itself, before
gating. A second replay uses only the last 1024 rows to evaluate a selector
calibrated on the first 2048. No sparse index, gate or downstream propagation.
Mixed formats list K first. pN_tM restores the first N and last M visible rows
to FP32. bytes assumes replacement, overlay_bytes keeps the compressed copy.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

if __package__:
    from .kv_groups import half
else:
    from kv_groups import half

import numpy as np

TOKENS = 3072
TRAIN = 2048
ROW = {'f32': 4096, 'f16': 2048, 'i8': 1152}  # Both K and V for one layer


def int8(x):
    # Match backends/kv_i8.cuh: one FP32 scale per 32 signed codes.
    blocks = x.reshape(-1, 32)
    scale = np.abs(blocks).max(axis=1, keepdims=True) * np.float32(1 / 127)
    inv = np.divide(1, scale, out=np.zeros_like(scale), where=scale > 0)
    return (np.rint(blocks * inv).clip(-127, 127) * scale).reshape(x.shape)


def risk(k, v, encoder):
    """Uniform-attention proxy for rounding variance with isotropic queries."""
    def norm2(x):
        return (x ** 2).reshape(len(x), 2, 256).sum(axis=2)

    # At uniform attention a score perturbation multiplies (v_t - mean_v).
    score_var = norm2(encoder(k) - k) / 256
    return (norm2(encoder(v) - v) + score_var * norm2(v - v.mean(axis=0))).mean(axis=0)


def windows(n, layers):
    # The last window costs at most one complete FP32 layer upgrade.
    tails = (0, 1, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    pairs = [(p, t) for p in (0, 4) for t in tails if 0 < p + t < n]
    pairs += [(64, 0), (1, 64), (64, 64), (4, n // layers - 4)]
    if n == TOKENS:
        pairs += [(2048, 0), (2048, 64)]
    return pairs


def replay(query, keys, values, pairs):
    """Combine unnormalized numerator/denominator bands under one common shift."""
    n = len(keys)
    edges = sorted({0, n, *(p for p, _ in pairs), *(n - t for _, t in pairs)})
    query = query.reshape(2, -1, 256).astype(np.float64)
    scores, vectors = {}, {}
    for fmt, encode in (('f32', np.asarray), ('f16', half), ('i8', int8)):
        scores[fmt] = query @ encode(keys).reshape(n, 2, 256).transpose(1, 2, 0) / 16
        vectors[fmt] = encode(values).reshape(n, 2, 256).transpose(1, 0, 2).astype(np.float64)
    peak = np.maximum.reduce([s.max(axis=-1, keepdims=True) for s in scores.values()])
    weights = {fmt: np.exp(s - peak) for fmt, s in scores.items()}

    def bands(k, v):
        p = weights[k]
        out = np.empty((len(edges)-1, *query.shape[:2], 257))
        for j, (a, b) in enumerate(zip(edges, edges[1:])):
            segment = p[..., a:b]
            out[j, ..., :256] = segment @ vectors[v][:, a:b]
            out[j, ..., 256] = segment.sum(axis=-1)
        return out

    def normalize(parts):
        total = parts.sum(axis=0)
        return total[..., :256] / total[..., 256:]

    parts = {(k, v): bands(k, v) for k in ROW for v in ROW}
    original = parts['f32', 'f32']
    reference = normalize(original)
    signal = (reference ** 2).sum(axis=-1)
    errors = {}

    def score(name, parts):
        errors[name] = ((normalize(parts) - reference) ** 2).sum(axis=-1)

    # A mixed format is always named in K, V order.
    for (k, v), pair in parts.items():
        if k != v:
            score(f'{k}_{v}', pair)
    starts = np.array(edges[:-1])
    for fmt in ('f16', 'i8'):
        base = parts[fmt, fmt]
        score(fmt, base)
        for prefix, tail in pairs:
            keep = ((starts < prefix) | (starts >= n - tail))[:, None, None, None]
            name = f'{fmt}_p{prefix}_t{tail}'
            score(name, np.where(keep, original, base))
            if (prefix, tail) == (4, 64):
                score(name + '_K', np.where(keep, parts['f32', fmt], base))
                score(name + '_V', np.where(keep, parts[fmt, 'f32'], base))
    return signal, errors


def metrics(signal, error, detail=False):
    def ppm(axis):
        return np.sqrt(error.sum(axis=axis) / np.maximum(signal.sum(axis=axis), 1e-30)) * 1e6

    heads = np.sqrt(error / np.maximum(signal, 1e-30)) * 1e6
    result = dict(ppm=float(ppm(None)), p95_query_ppm=float(np.percentile(heads, 95)),
                  max_query_ppm=float(heads.max()), mean_layer_ppm=float(ppm((1, 2)).mean()))
    if detail:
        result.update(layer_ppm=ppm((1, 2)).tolist(), kv_head_ppm=ppm(2).tolist(),
                      kv_head_error_share=(error.sum(axis=2) / error.sum()).tolist())
    return result


def compare(kv, query, first, risks):
    layers = len(kv)
    n = TOKENS - first
    pairs = windows(n, layers)
    signal = []
    errors = defaultdict(list)
    for q, (k, v) in zip(query, kv):
        ref, layer = replay(q, k[first:], v[first:], pairs)
        signal.append(ref)
        for method, e in layer.items():
            errors[method].append(e)
    signal = np.stack(signal)
    results = {}
    for k in ROW:
        for v in ROW:
            if k == v:
                continue
            key = f'{k}_{v}'
            results[key] = dict(**metrics(signal, np.stack(errors[key]), True),
                                bytes=n * layers * (ROW[k] + ROW[v]) // 2)
    for fmt, risk_map in risks.items():
        base = np.stack(errors[fmt])
        size = n * layers * ROW[fmt]
        extra = ROW['f32'] - ROW[fmt]
        results[fmt] = dict(**metrics(signal, base, True), bytes=size)
        for prefix, tail in pairs:
            key = f'{fmt}_p{prefix}_t{tail}'
            kept = layers * (prefix + tail)
            results[key] = dict(**metrics(signal, np.stack(errors[key]), (prefix, tail) == (4, 64)),
                                bytes=size + kept * extra, overlay_bytes=size + kept * ROW['f32'])
            if (prefix, tail) == (4, 64):
                for side in ('_K', '_V'):
                    results[key+side] = dict(**metrics(signal, np.stack(errors[key+side])),
                                             bytes=size + kept * extra // 2,
                                             overlay_bytes=size + kept * ROW['f32'] // 2)
        # Switching a layer or head back to FP32 zeroes its local error exactly.
        # Keep the same two KV heads' worth of space in all four comparisons.
        best = int(risk_map.sum(axis=1).argmax())
        choices = dict(first_layer=[0, 1], last_layer=[2*layers-2, 2*layers-1],
                       risk_layer=[2*best, 2*best+1], risk_heads=np.argsort(-risk_map.ravel())[:2].tolist())
        for name, indices in choices.items():
            selected = [divmod(i, 2) for i in indices]
            e = base.copy()
            for layer, head in selected:
                e[layer, head] = 0
            results[f'{fmt}_{name}'] = dict(**metrics(signal, e), heads=selected, bytes=size + n * extra)
    # fit compresses the last attention layers first. Keep each layer's
    # actual local contribution, without assuming errors propagate upstream.
    fit = []
    for count in range(1, layers+1):
        f16 = np.stack(errors['f16'])
        f16[:-count] = 0
        i8 = np.stack(errors['f16'])
        i8[-count:] = errors['i8'][-count:]
        fit.append(dict(layers=count, f32_to_f16_ppm=metrics(signal, f16)['ppm'],
                        f16_to_i8_ppm=metrics(signal, i8)['ppm']))
    return dict(first=first, tokens=n, reference_bytes=n * layers * ROW['f32'], results=results,
                suffix_layers=fit)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dump', type=Path)
    parser.add_argument('--query', type=Path, required=True)
    parser.add_argument('--layers', type=int, choices=(10, 12), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    heads = 16 if args.layers == 10 else 24
    kv = np.memmap(args.dump, mode='r', dtype='<f4').reshape(args.layers, 2, TOKENS, 512)
    query = np.fromfile(args.query, dtype='<f4').reshape(args.layers, heads, 256)
    risks = {fmt: np.stack([risk(k[:TRAIN], v[:TRAIN], encode) for k, v in kv])
             for fmt, encode in (('f16', half), ('i8', int8))}
    report = dict(schema='ae.kv_sensitivity/1', sha256=hashlib.sha256(kv).hexdigest(),
                  query_sha256=hashlib.sha256(query).hexdigest(), layers=args.layers, query_heads=heads,
                  position=TOKENS-1, metric='relative L2 x 1e6, dense pre-gate attention',
                  full=compare(kv, query, 0, risks), suffix=compare(kv, query, TRAIN, risks))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for mode in ('full', 'suffix'):
        r = report[mode]['results']
        for fmt in risks:
            names = (fmt, f'{fmt}_f32', f'f32_{fmt}', f'{fmt}_p4_t64', f'{fmt}_risk_heads')
            print(mode, {key: round(r[key]['ppm'], 2) for key in names})


if __name__ == '__main__':
    main()
