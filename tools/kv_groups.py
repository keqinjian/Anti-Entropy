"""CPU probe for post-commit KV compression (NumPy).

    python tools/kv_groups.py cache.f32 --layers 10 --query cache.q --pre-rope --out out/kv.json

Input is little-endian FP32 [attention layer, K/V, token, 512], after RoPE.
Fit pairs and PCA on a prefix, then encode each held-out row independently
once all its layers are available. All costs cover the suffix alone.

rank64 uses 64 FP16 coefficients per layer. q4_payload targets 288 bytes
per layer per token, matching symmetric Q4 with a FP16 scale per 32 values.
q4_total also charges the PCA basis and other metadata against this budget.
pca_q4_total spends the same budget on a small PCA and a Q4 residual with
64 values per scale. centered_q4g64 removes only the FP16 prefix mean.
The optional query compares dense attention before
gating for one position, using all suffix rows including the current row.
"""
import argparse
from collections import defaultdict
from functools import cache
import hashlib
import json
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(name, '4')

import numpy as np

WIDTH = 512
BLOCK = 32
RESIDUAL_BLOCK = 64
Q4_BYTES = WIDTH // 2 + 2 * (WIDTH // BLOCK)
RESIDUAL_BYTES = WIDTH // 2 + 2 * (WIDTH // RESIDUAL_BLOCK)


def layer_cka(prefix):
    """Linear CKA with U-centered Gram matrices to remove diagonal bias."""
    n = min(768, prefix.shape[1])
    sample = np.linspace(0, prefix.shape[1] - 1, n, dtype=int)
    upper = np.triu_indices(n, 1)
    vectors = []
    for layer in prefix:
        x = layer[sample].astype(np.float64)
        gram = x @ x.T
        np.fill_diagonal(gram, 0)
        sums = gram.sum(axis=1) / (n - 2)
        gram -= sums[:, None] + sums[None, :]
        gram += sums.sum() / (n - 1)
        v = gram[upper]
        vectors.append(v / max(np.linalg.norm(v), 1e-30))
    matrix = np.stack(vectors)
    return matrix @ matrix.T


def pair_layers(scores):
    """Maximum-weight perfect matching on the 10 or 12 attention layers."""
    @cache
    def best(left):
        if not left:
            return 0., ()
        i, *others = left
        winner = (-np.inf, ())
        for j in others:
            score, tail = best(tuple(k for k in others if k != j))
            score += scores[i, j]
            if score > winner[0]:
                winner = score, ((i, j), *tail)
        return winner

    return best(tuple(range(len(scores))))[1]


def half(x):
    return x.astype(np.float16).astype(np.float32)


def q4(x, block=BLOCK):
    blocks = x.reshape(-1, block)
    scale = half(np.abs(blocks).max(axis=1, keepdims=True) / 7)
    codes = np.rint(blocks / np.where(scale > 0, scale, 1)).clip(-7, 7)
    return (codes * scale).reshape(x.shape)


def energy(x):
    return np.sum(x * x, dtype=np.float64)


def measure(signal, error):
    per_layer = np.sqrt(error / np.maximum(signal, 1e-30))
    return dict(relative_l2=float(np.sqrt(error.sum() / max(signal.sum(), 1e-30))),
                mean_layer_l2=float(per_layer.mean()), layer_l2=per_layer.tolist())


def rope(x, start=0, inverse=False):
    # Plain text, as in qsa.cu::store_rotated and flash/kernels.cu::rotate.
    pos = np.arange(start, start + x.shape[-2], dtype=np.float32)
    angle = np.outer(pos, 1e7 ** (-np.arange(32, dtype=np.float32) / 32))[:, None, :]
    c, s = np.cos(angle), np.sin(-angle if inverse else angle)
    y = x.copy()
    heads = y.reshape(*y.shape[:-1], 2, 256)
    a, b = heads[..., :32], heads[..., 32:64]
    a[:], b[:] = a * c - b * s, a * s + b * c
    return y


def weights(query, keys):
    # Consecutive query heads share a KV head (8 for Qwen4, 12 for Flash).
    logits = query.reshape(2, -1, 256) @ keys.reshape(-1, 2, 256).transpose(1, 2, 0) / 16
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def attend(p, values):
    return p @ values.reshape(-1, 2, 256).transpose(1, 0, 2)


def store(results, method, value):
    budget, _, layout = method.partition('.')
    if layout:
        results.setdefault(budget, {})[layout] = value
    else:
        results[budget] = value


def budgets(size, train, test):
    # Per layer: FP16 mean, FP16 RMS and one byte for the layer permutation.
    # Each extra component costs one FP16 column and one FP16 code per token.
    width = size * WIDTH
    fixed = size * (2 * (WIDTH + 1) + 1)
    remaining = size * Q4_BYTES * test - fixed
    limit = size * min(Q4_BYTES // 2, (train - 1) // 2)
    ranks = dict(rank64=min(64 * size, limit), q4_payload=limit,
                 q4_total=min(limit, remaining // (2 * (width + test))))
    hybrid = (remaining - size * RESIDUAL_BYTES * test) // (2 * (width + test))
    if hybrid > 0:
        ranks['pca_q4_total'] = min(limit, hybrid)
    for key, rank in ranks.items():
        residual = size * RESIDUAL_BYTES if key == 'pca_q4_total' else 0
        yield key, rank, fixed + 2 * width * rank, 2 * rank + residual


def reconstruct(rows, group, train, plan):
    # Scale layers independently so a high-energy layer cannot take all the rank.
    x = np.concatenate([rows[i] for i in group], axis=1)
    mean = half(x[:train].mean(axis=0))
    centered = (x - mean).reshape(len(x), len(group), WIDTH)
    rms = half(np.sqrt(np.mean(centered[:train] ** 2, axis=(0, 2))))
    scale = np.repeat(np.where(rms > 0, rms, 1), WIDTH)
    normalized = centered.reshape(x.shape) / scale
    fit = normalized[:train]
    _, vectors = np.linalg.eigh(fit.T @ fit)
    largest = max(rank for _, rank, _, _ in plan)
    basis = half(vectors[:, -largest:][:, ::-1])
    codes = half(normalized[train:] @ basis)
    for key, rank, _, _ in plan:
        restored = (codes[:, :rank] @ basis[:, :rank].T) * scale + mean
        if key == 'pca_q4_total':
            restored += q4(x[train:] - restored, RESIDUAL_BLOCK)
        yield key, restored.reshape(-1, len(group), WIDTH).transpose(1, 0, 2)


def evaluate(rows, train, observe=None, pre_rope=False):
    layers, tokens, _ = rows.shape
    test = rows[:, train:]
    if pre_rope:
        rows = rope(rows, inverse=True)
    scores = layer_cka(rows[:, :train])
    layouts = dict(single=[(i,) for i in range(layers)],
                   adjacent=[(i, i + 1) for i in range(0, layers, 2)],
                   cka=pair_layers(scores))
    signal = np.array([energy(x) for x in test])
    errors = defaultdict(lambda: np.empty(layers))
    costs = dict(q4=(None, 0, layers * Q4_BYTES), q4g64=(None, 0, layers * RESIDUAL_BYTES),
                 centered_q4g64=(0, layers * 2 * WIDTH, layers * RESIDUAL_BYTES))

    def score(method, i, decoded):
        if pre_rope:
            decoded = rope(decoded, train)
        errors[method][i] = energy(decoded - test[i])
        if observe:
            observe(method, i, decoded)

    for i, x in enumerate(rows[:, train:]):
        mean = half(rows[i, :train].mean(axis=0))
        score('q4', i, q4(x))
        score('q4g64', i, q4(x, RESIDUAL_BLOCK))
        score('centered_q4g64', i, mean + q4(x - mean, RESIDUAL_BLOCK))

    # Adjacent and CKA layouts often share pairs. Fit each pair only once.
    plans = {size: list(budgets(size, train, tokens - train)) for size in (1, 2)}
    uses = defaultdict(list)
    for name, groups in layouts.items():
        for group in groups:
            uses[group].append(name)
        for key, rank, metadata, payload in plans[len(groups[0])]:
            costs[f'{key}.{name}'] = rank, metadata * len(groups), payload * len(groups)
    for group, names in uses.items():
        for key, decoded in reconstruct(rows, group, train, plans[len(group)]):
            for name in names:
                for i, x in zip(group, decoded):
                    score(f'{key}.{name}', i, x)
    results = {}
    for method, (rank, metadata, payload) in costs.items():
        store(results, method, dict(**measure(signal, errors[method]), rank_per_group=rank,
                                    payload_bytes_per_token=payload, metadata_bytes=metadata,
                                    total_bytes=payload * (tokens - train) + metadata))
    return dict(groups=layouts, mean_train_cka={
        name: float(np.mean([scores[i, j] for i, j in groups]))
        for name, groups in layouts.items() if name != 'single'}, results=results)


def experiment(kv, train, query, pre_rope):
    # Retain attention probabilities instead of a full decoded cache per method.
    modes = ('K', 'K_pre_rope') if pre_rope else ('K',)
    probs = defaultdict(dict)
    errors = {mode: defaultdict(lambda: np.empty(len(kv))) for mode in modes}
    if query is not None:
        q = query.astype(np.float64)
        reference = [attend(weights(q[i], k[train:]), v[train:]) for i, (k, v) in enumerate(kv)]

    def save_weights(method, i, keys):
        probs[method, i][mode] = weights(q[i], keys)

    def compare(method, i, values):
        for variant, p in probs.pop((method, i)).items():
            errors[variant][method][i] = energy(attend(p, values) - reference[i])

    report = {}
    for mode in modes:
        report[mode] = evaluate(kv[:, 0], train, save_weights if query is not None else None,
                                pre_rope=mode == 'K_pre_rope')
    report['V'] = evaluate(kv[:, 1], train, compare if query is not None else None)
    if query is not None:
        signal = np.array([energy(x) for x in reference])
        attention = dict(query_sha256=hashlib.sha256(query).hexdigest(), query_heads=query.shape[1],
                         position=kv.shape[2]-1, first_key=train, pre_gate=True)
        for mode in modes:
            attention[mode] = {}
            for method, error in errors[mode].items():
                store(attention[mode], method, measure(signal, error))
        report['attention'] = attention
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dump', type=Path)
    parser.add_argument('--layers', required=True, type=int, choices=(10, 12))
    parser.add_argument('--train', type=int, help='prefix tokens (default: first two thirds)')
    parser.add_argument('--query', type=Path, help='FP32 rotated Q for the last token [layers, heads, 256]')
    parser.add_argument('--pre-rope', action='store_true', help='also encode unrotated keys (zero-based text)')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    tokens, extra = divmod(args.dump.stat().st_size, args.layers * 2 * WIDTH * 4)
    train = args.train if args.train is not None else 2 * tokens // 3
    if extra or train < 4 or tokens - train < 8:
        parser.error('expected whole FP32 K/V rows, at least 4 training and 8 held-out tokens')
    kv = np.memmap(args.dump, mode='r', dtype='<f4', shape=(args.layers, 2, tokens, WIDTH))
    query = None
    if args.query:
        heads = 16 if args.layers == 10 else 24
        query = np.fromfile(args.query, dtype='<f4').reshape(args.layers, heads, 256)
    report = dict(schema='ae.kv_groups/2', sha256=hashlib.sha256(kv).hexdigest(),
                  numpy=np.__version__, layers=args.layers, tokens=tokens, train=train, test=tokens-train,
                  **experiment(kv, train, query, args.pre_rope))
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + '\n', encoding='utf-8')
        summary = {kind: report[kind]['results'] for kind in ('K', 'K_pre_rope', 'V') if kind in report}
        if query is not None:
            summary = {f'attention.{kind}': report['attention'][kind] for kind in summary if kind != 'V'}
        for label, metrics in summary.items():
            for budget, result in metrics.items():
                print(label, budget, round(result['relative_l2'], 6) if 'relative_l2' in result else
                      {k: round(v['relative_l2'], 6) for k, v in result.items()})
    else:
        print(output)


if __name__ == '__main__':
    main()
