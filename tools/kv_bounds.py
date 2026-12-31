"""Dense pre-gate attention at the last recorded position, using M5ba E3 heads.

    python tools/kv_bounds.py out/m5ba/q --layers 10 --out out/m5bb/q-bounds.json

Bounds concern real arithmetic and unknown independent low bits. FP64 checks
and rounding the final output to FP32 are empirical, not CUDA equivalence.
Byte counts cover compressed streams and directory, not scratch or cache lines.
"""
import argparse
import json
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '4'

import numpy as np

LIMITS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 0.)
GROUPS = (64, 1)
LOW = np.uint32(2047)
BITS = np.arange(11, dtype=np.uint16)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def softmax(x):
    w = np.exp(x - x.max(axis=-1, keepdims=True))
    return w / w.sum(axis=-1, keepdims=True)


def head_bytes(raw):
    # Same E3 exponent windows as kv_residual.cpp, including even padding
    # and the 24-byte x64 directory entry per 64-token, 512-value-wide page.
    size = 2 * raw.size
    for page in raw.reshape(-1, 64 * 512):
        hist = np.bincount((page >> 23) & 255, minlength=256)
        hits = np.convolve(hist, np.ones(7, dtype=int), 'valid').max()
        size += 24 + (len(page) - int(hits) + 1) // 2 * 2
    return size


def encode(raw):
    # Row-major tails give independent 352-byte reads per KV head and token.
    head = raw & ~LOW
    a = head.view('<f4').astype(float)
    b = (head | LOW).view('<f4').astype(float)
    low = (raw & LOW).astype(np.uint16)
    tails = np.packbits(((low[..., None] >> BITS) & 1).reshape(*low.shape[:2], -1), axis=-1)
    return head, (a + b) / 2, np.abs(a - b) / 2, tails


def certificate(q, mid, radius):
    """Per-query, per-row sufficient costs, computed before reading any tails.

    p is the midpoint softmax. Exact weights have factors exp(delta) with
    |delta| <= d. Relative to y0, sum p*(v-y0) vanishes. Bounding the two
    remaining terms gives C for every completion, including partial reads.
    Relative to a partial output, only unread K factors and unread V errors
    remain. Their numerator costs add and ||exact|| >= ||y0|| - C.
    """
    k, v = mid
    rk, rv = radius
    p = softmax(q @ k.T)
    d = np.abs(q) @ rk.T
    y0 = p @ v
    dist = norm(v[None] - y0[:, None])
    w = p / (p * np.exp(-d)).sum(1, keepdims=True)
    key = w * np.expm1(d)
    value = w * np.exp(d) * norm(rv)
    c = (key * dist + value).sum(1, keepdims=True)
    length = norm(y0)[:, None]
    if np.any(length <= c):
        raise ValueError('midpoint enclosure includes zero, use all tails')
    key *= dist + norm(rv) + c
    return np.stack((key, value), axis=1) / (length - c)[:, None], (p, d, length + c)


def necessary(exact, v, rv, enclosure):
    """Oracle lower bound only. It never drives selection.

    For unit u, complete unread K logits at +/- d according to the sign
    of u.(v_i-exact). Complete unread V at opposite box corners along u.
    Measured from exact, the projected numerator changes have opposite
    signs. Their separation is at least twice the weighted sum below,
    using the largest possible softmax normalizer for both completions.
    A common answer with relative error <= eps requires separation <=
    2*eps*max_norm. This holds in every direction, here we test two.
    """
    p, d, max_norm = enclosure
    w = p / ((p * np.exp(d)).sum(1, keepdims=True) * max_norm)
    costs = []
    for direction in (exact, p @ rv):
        u = direction / norm(direction)[:, None]
        projection = u @ v.T - (u * exact).sum(1, keepdims=True)
        key = w * np.sinh(d) * np.abs(projection)
        value = w * np.exp(-d) * (np.abs(u) @ rv.T)
        costs.append(np.stack((key, value), axis=1))
    return np.concatenate(costs)


def minimum_reads(cost):
    # Even an oracle must pay for the largest terms first to minimize
    # residual uncertainty for one head. Include the mean constraint too.
    rows = np.vstack((cost, cost.mean(0)))
    return np.sort(rows, axis=1).cumsum(1).max(0)


def evaluate(raw, q, results):
    head, mid, radius, tails = encode(raw)
    upper, enclosure = certificate(q, mid, radius)
    # Reference and adversarial oracle have access to the full rows.
    k, v = raw.view('<f4').astype(float)
    prob = softmax(q @ k.T)
    exact = prob @ v
    length = norm(exact)
    lower = necessary(exact, v, radius[1], enclosure)
    for group in GROUPS:
        def aggregate(cost):
            return cost.reshape(len(cost), -1, group).sum(-1)

        cost = aggregate(upper)
        order = np.argsort(cost.max(0), kind='stable')
        prefix = cost[:, order].cumsum(1).max(0)
        oracle = minimum_reads(aggregate(lower))
        ideal = minimum_reads(cost)
        restored = mid.copy()
        last = len(order)
        for eps in LIMITS:
            # Omit the cheapest prefix. All GQA readers share the chosen rows.
            skip = int(np.searchsorted(prefix, eps, side='right'))
            rows = (order[skip:last, None] * group + np.arange(group)).ravel()
            select = np.unravel_index(rows, tails.shape[:2])
            bits = np.unpackbits(tails[select], axis=-1).reshape(-1, 256, 11)
            low = bits @ (1 << BITS)
            restored[select] = (head[select] | low).view('<f4')
            last = skip
            ka, va = restored
            approx = softmax(q @ ka.T) @ va
            mixed = prob @ va
            err = norm(approx - exact)
            err_k, err_v = norm(approx - mixed), norm(mixed - exact)
            omitted = np.zeros(len(order))
            omitted[order[:skip]] = 1
            bound = np.einsum('hct,ct->hc', upper, np.repeat(omitted, group).reshape(2, -1))
            observed = np.stack((err_k, err_v), axis=1) / length[:, None]
            if np.any(observed > bound + 1e-12) or bound.sum(1).max() > eps + 1e-12:
                raise ArithmeticError('K/V enclosure failed')
            count = np.bincount(order[skip:] // (len(order) // 2), minlength=2)
            row = results[group][eps]
            row['k_rows'] += int(count[0]) * group
            row['v_rows'] += int(count[1]) * group
            row['min_rows'] += int((oracle > eps).sum()) * group
            row['certificate_min_rows'] += int((ideal > eps).sum()) * group
            for label, x in [('bound', bound.sum(1)), ('max_rel_l2', err / length),
                             ('max_k_rel_l2', observed[:, 0]), ('max_v_rel_l2', observed[:, 1])]:
                row[label] = max(row[label], float(x.max()))
            row['error'] += float(err @ err)
            row['energy'] += float(length @ length)
            rounded = lambda x: x.astype('<f4').view('<u4')
            row['fp32_changed'] += int((rounded(approx) != rounded(exact)).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--layers', type=int, required=True, choices=(10, 12))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    layers = args.layers
    heads = 16 if layers == 10 else 24
    raw = np.memmap(args.prefix.with_suffix('.f32'), mode='r', dtype='<u4').reshape(layers, 2, -1, 2, 256)
    query = np.fromfile(args.prefix.with_suffix('.q'), '<f4').reshape(layers, 2, heads // 2, 256)
    template = dict(k_rows=0, v_rows=0, min_rows=0, certificate_min_rows=0, bound=0.,
                    max_rel_l2=0., max_k_rel_l2=0., max_v_rel_l2=0., error=0., energy=0., fp32_changed=0)
    results = {g: {e: dict(template, tolerance=e) for e in LIMITS} for g in GROUPS}
    base = head_bytes(raw)
    for layer, q in zip(raw, query):
        for i in range(2):
            evaluate(layer[:, :, i], q[i].astype(float) / 16, results)
    for group, entries in results.items():
        for row in entries.values():
            row['relative_l2'] = (row.pop('error') / row.pop('energy')) ** .5
            row['read_bytes'] = base + (row['k_rows'] + row['v_rows']) * 352
            row['min_bytes'] = base + row['min_rows'] * 352
            if not row['min_rows'] <= row['certificate_min_rows'] <= row['k_rows'] + row['v_rows']:
                raise ArithmeticError('inconsistent read bounds')
        results[group] = list(entries.values())
    report = dict(layers=layers, position=raw.shape[2]-1, heads=heads, output_values=query.size,
                  fp32_bytes=raw.nbytes, head_bytes=base, tail_bytes=raw.size*11//8, by_tokens=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
