"""Generate reproducible geometry and CPU benchmarks for the J-space dashboard."""
from __future__ import annotations

import argparse
import gc
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from jspace_lab import (
    forward, init_model, make_data, margins, nnmp_nonnegative, train_epoch,
)


HERE = Path(__file__).resolve().parent
KS = (1, 2, 3, 4, 6, 8, 9)
LABELS = [f"{f}频·{d}阻尼" for f in "低中高" for d in "低中高"]


def unit_rows(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def lenses(m, cal):
    # Averaging the downstream ReLU gates commutes with multiplication by fixed weights.
    w = m["W3"] - m["W3"].mean(axis=1, keepdims=True)
    gates = (forward(m, cal)[4] > 0).mean(axis=0)
    return (m["W2"] @ (gates[:, None] * w)).T, w.T


class SparseFit:
    """Batch the original greedy/60-step NNLS algorithm and reuse support factors."""

    def __init__(self, dictionary):
        self.D = dictionary
        self.norm = np.maximum(np.linalg.norm(dictionary, axis=1), 1e-12)
        self.atoms = dictionary / self.norm[:, None]
        self.gram = self.atoms @ self.atoms.T
        self.factors = {}

    def factor(self, ids):
        if ids not in self.factors:
            A = self.atoms[list(ids)]
            G = self.gram[np.ix_(ids, ids)]
            self.factors[ids] = (np.linalg.pinv(A.T, rcond=max(A.shape) * np.finfo(float).eps),
                                 G, 1 / (np.linalg.norm(G, 2) + 1e-12))
        return self.factors[ids]

    def fit(self, H, limits):
        limits = set(limits)
        n, p = len(H), len(self.D)
        dots = H @ self.atoms.T
        support = np.full((n, max(limits)), -1, dtype=int)
        chosen = np.zeros((n, p), dtype=bool)
        coeff = np.zeros((n, p))
        live = np.arange(n)
        result = {}
        for k in range(1, max(limits) + 1):
            if len(live):
                scores = dots[live] - coeff[live] @ self.gram
                scores[chosen[live]] = -np.inf
                best = scores.argmax(axis=1)
                keep = scores[np.arange(len(live)), best] > 1e-10
                live, best = live[keep], best[keep]
            if len(live):
                chosen[live, best] = True
                support[live, k - 1] = best
                keys, inverse = np.unique(support[live, :k], axis=0, return_inverse=True)
                factors = [self.factor(tuple(key)) for key in keys]
                pinv, gram, step = (np.asarray(values)[inverse] for values in zip(*factors))
                active = support[live, :k]
                rhs = dots[live[:, None], active]
                c = np.maximum(np.einsum("nkw,nw->nk", pinv, H[live]), 0)
                for _ in range(60):
                    c = np.maximum(c - step[:, None] * (np.einsum("nij,nj->ni", gram, c) - rhs), 0)
                coeff[live[:, None], active] = c
            if k in limits:
                a = coeff / self.norm
                result[k] = (a, a @ self.D)
        return result


def svd_basis(D):
    U, s, _ = np.linalg.svd(D.T, full_matrices=False)
    r = int(np.count_nonzero(s > s[0] * 1e-10))
    return U[:, :r], s[:r]


def geometry_metrics(D, D0, previous):
    unit = unit_rows(D)
    cos = unit @ unit.T
    off = cos[~np.eye(len(D), dtype=bool)]
    U, s = svd_basis(D)
    p = s**2 / max(float(s @ s), 1e-12)
    V, _ = svd_basis(D0)
    cube = D.reshape(3, 3, -1)
    add = cube.mean(axis=0, keepdims=True) + cube.mean(axis=1, keepdims=True) - cube.mean(axis=(0, 1))
    return dict(cosine=cos, rank=len(s), effective_rank=np.exp(-np.sum(p * np.log(p))),
                same_frequency=cos[(np.arange(9)[:, None] // 3 == np.arange(9) // 3)
                                   & ~np.eye(9, dtype=bool)].mean(),
                other_frequency=cos[np.arange(9)[:, None] // 3 != np.arange(9) // 3].mean(),
                max_cos=off.max(), factor_energy=1 - np.sum((cube - add)**2) / np.sum(cube**2),
                prev_cos=None if previous is None else (unit * unit_rows(previous)).sum(axis=1).mean(),
                initial_cos=(unit * unit_rows(D0)).sum(axis=1).mean(),
                span_overlap=np.sum((U.T @ V)**2) / max(U.shape[1], V.shape[1], 1))


def downstream(m, h, layer):
    if layer == 0:
        h = np.maximum(h @ m["W2"] + m["b2"], 0)
    return h @ m["W3"] + m["b3"]


def decomp_metrics(m, H, J, z, y, layer, controls, random_energy):
    n2 = np.maximum(np.sum(H * H, axis=1), 1e-12)
    left = H - J
    captured = 1 - np.sum(left**2, axis=1) / n2
    only = downstream(m, J, layer)
    removed = downstream(m, left, layer)
    size = np.linalg.norm(J, axis=1, keepdims=True)
    random_margin = np.array([margins(downstream(m, H - size * r, layer), y).mean() for r in controls])
    adv = random_margin - margins(removed, y).mean()
    return dict(energy=captured.mean(), coverage=(captured >= .2).mean(), random=random_energy.mean(),
                random_min=random_energy.min(), random_max=random_energy.max(), advantage=adv.mean(),
                advantage_min=adv.min(), advantage_max=adv.max(), only_accuracy=accuracy(only, y),
                only_agreement=(only.argmax(axis=1) == z.argmax(axis=1)).mean(),
                removed_accuracy=accuracy(removed, y),
                random_removed_accuracy=np.mean([accuracy(downstream(m, H-size*r, layer), y) for r in controls]),
                captured=captured, raw_energy=np.mean(np.sum(J*J, axis=1)/n2),
                only_logits=only, removed_logits=removed)


def accuracy(scores, y):
    return float(np.mean(scores.argmax(axis=1) == y))


def measure(fn):
    fn()
    values = []
    for _ in range(9):
        start = perf_counter_ns()
        for _ in range(16):
            fn()
        values.append((perf_counter_ns() - start) / 16_000)
    return dict(us=float(np.median(values)), low=float(np.min(values)), high=float(np.max(values)))


def single_benchmark(predict, test):
    pool = [test[i:i+1] for i in np.linspace(0, len(test)-1, 16, dtype=int)]
    turn = 0

    def once():
        nonlocal turn
        sample = pool[turn % len(pool)]
        turn += 1
        return predict(sample)

    return measure(once)


def gap(z):
    pair = np.partition(z, -2, axis=1)[:, -2:]
    return pair[:, 1] - pair[:, 0]


def inference_suite(m, train, cal, cy, test, y, D1, D2, seed):
    input_dim, W = m["W1"].shape
    classes = m["W3"].shape[1]
    first_cost = input_dim * W
    head_cost = W * classes
    tail_cost = W * W + head_cost
    total = first_cost + tail_cost
    head = lambda x: np.maximum(x @ m["W1"] + m["b1"], 0)
    teacher, cal_h, cal_h2, *_ = forward(m, cal)
    ref = forward(m, test)[0]
    ref_pred = ref.argmax(axis=1)
    tlog, th, *_ = forward(m, train)
    response = tlog - tlog.mean(axis=1, keepdims=True)
    tc = th - th.mean(axis=0)
    ridge = np.linalg.solve(tc.T @ tc + np.eye(W)*.1, tc.T @ (response - response.mean(axis=0)))
    cast = lambda z: z - z.mean(axis=1, keepdims=True)
    rows = []

    def record(kind, name, predict, mac, **extra):
        p = predict(test)
        rows.append(dict(kind=kind, name=name, acc=float(np.mean(p == y)), agreement=float(np.mean(p == ref_pred)),
                         mac=mac, batch=measure(lambda: predict(test)), single=single_benchmark(predict, test), **extra))

    record("full", "完整 MLP", lambda x: forward(m,x)[0].argmax(axis=1), total)
    for name, weights, bias in (
        ("J-lens 早退", D1.T, cast(teacher).mean(axis=0) - cal_h.mean(axis=0) @ D1.T),
        ("蒸馏线性早退", ridge, response.mean(axis=0) - th.mean(axis=0) @ ridge),
    ):
        cal_scores = cal_h @ weights + bias
        cal_gap = gap(cal_scores)
        thresholds = [0.0, *np.quantile(cal_gap, np.arange(.1, 1, .1)).tolist()]
        options = []
        for tau in thresholds:
            leave = cal_gap >= tau
            p = np.where(leave, cal_scores.argmax(axis=1), teacher.argmax(axis=1))
            options.append((float(np.mean(p == cy)), float(leave.mean())))
        candidates = [i for i, (a, _) in enumerate(options) if a >= accuracy(teacher, cy) - .01]
        chosen = max(candidates, key=lambda i: options[i][1]) if candidates else -1
        inspect_h = head(test)
        for i, tau in enumerate(thresholds):
            def predict(x, tau=tau):
                a = head(x)
                z = a @ weights + bias
                p = z.argmax(axis=1)
                if tau > 0:
                    fallback = gap(z) < tau
                    if fallback.any():
                        p[fallback] = downstream(m, a[fallback], 0).argmax(axis=1)
                return p
            fallback = float(np.mean(gap(inspect_h @ weights + bias) < tau))
            record("route", name, predict, first_cost + head_cost + fallback*tail_cost,
                   tau=tau, exit=1-fallback, cal_exit=options[i][1], cal_acc=options[i][0],
                   selected=i == chosen, index=i)

    U, _ = svd_basis(D2)
    for r in (2, 4, U.shape[1]):
        basis = U[:, :r].copy()
        read = basis.T @ m["W3"]
        def scores(x):
            h2 = np.maximum(head(x) @ m["W2"] + m["b2"], 0)
            return (h2 @ basis) @ read + m["b3"]
        error = float(np.max(np.abs(cast(scores(test)) - cast(ref))))
        record("rank", f"A2 低秩读出 r={r}", lambda x: scores(x).argmax(axis=1),
               first_cost+W*W+(W+classes)*r, rank=r, max_centered_error=error)

    sparse = SparseFit(D2)
    def sparse_predict(x):
        h2 = np.maximum(head(x) @ m["W2"] + m["b2"], 0)
        _, component = sparse.fit(h2, (3,))[3]
        return downstream(m, component, 1).argmax(axis=1)
    record("sparse", "A2 先拟合再预测 k=3", sparse_predict, None)

    def prune(name, keep):
        keep = np.sort(keep)
        W2 = np.ascontiguousarray(m["W2"][:, keep])
        b2 = m["b2"][keep]
        W3 = np.ascontiguousarray(m["W3"][keep])
        def pruned(x):
            return (np.maximum(head(x) @ W2 + b2, 0) @ W3 + m["b3"]).argmax(axis=1)
        record("prune", f"{name} {len(keep)}/{W}", pruned, first_cost+(W+classes)*len(keep), kept=len(keep))

    importance = (cal_h2**2).mean(axis=0)**.5 * np.linalg.norm(D2, axis=0)
    order = np.argsort(importance)
    for fraction in (.25, .5, .75):
        prune("J-lens 剪枝", order[-round(W*fraction):])
    prune("权重范数剪枝", np.argsort(np.linalg.norm(m["W3"],axis=1))[-round(W*.5):])
    random = np.random.default_rng(seed+271)
    for i in range(3):
        prune(f"随机剪枝 #{i+1}", random.choice(W, size=round(W*.5), replace=False))
    return rows, accuracy(teacher, cy)


def execute(width, epochs, train, ty, cal, cy, test, y, seed):
    w_rng = np.random.default_rng(seed + 91)
    m = init_model(w_rng, width)
    controls = []
    for layer in range(2):
        rng = np.random.default_rng(seed + 1009*(layer+1))
        controls.append(([SparseFit(unit_rows(rng.normal(size=(9, width)))) for _ in range(4)],
                         [unit_rows(rng.normal(size=(len(y), width))) for _ in range(4)]))
    states = []
    times = dict(train=0, accuracy=0, analysis=0)
    picks = np.concatenate([np.flatnonzero(y == c)[:4] for c in range(9)])
    history = []
    initial = previous = None
    sweep = []
    for epoch in range(epochs+1):
        if epoch:
            t = perf_counter_ns()
            train_epoch(m, train, ty, w_rng, .035, 64)
            times["train"] += perf_counter_ns() - t
        t = perf_counter_ns()
        z, h1, h2, *_ = forward(m, test)
        history.append(accuracy(z, y))
        times["accuracy"] += perf_counter_ns() - t
        if epoch % 8 and epoch != epochs:
            continue
        t = perf_counter_ns()
        ds = lenses(m, cal)
        if initial is None:
            initial = ds
        entry = dict(epoch=epoch, accuracy=history[-1], logits=z[picks])
        slices = []
        for li, (H, D) in enumerate(zip((h1,h2),ds)):
            chosen_k = KS if epoch == epochs else (3,)
            fit = SparseFit(D)
            fits = fit.fit(H, chosen_k)
            random_models, random_dirs = controls[li]
            rd = [r.fit(H, chosen_k) for r in random_models]
            n2 = np.maximum(np.sum(H*H, axis=1), 1e-12)
            geometry = geometry_metrics(D, initial[li], None if previous is None else previous[li])
            comparisons = {}
            for k, (a, J) in fits.items():
                random_energy = np.asarray([np.mean(1-np.sum((H-r[k][1])**2, axis=1)/n2) for r in rd])
                v = decomp_metrics(m,H,J,z,y,li,random_dirs,random_energy)
                sample = {key:v.pop(key)[picks] for key in ("captured","only_logits","removed_logits")}
                v.update(k=k, active=float(np.count_nonzero(a > 1e-10,axis=1).mean()))
                comparisons[k] = (v, H, D, J, a[picks], sample)
            v = comparisons[3][0]
            slices.append(dict(**geometry, **v))
            if epoch == epochs:
                sweep.append(comparisons)
        entry["layers"] = slices
        states.append(entry)
        previous = ds
        times["analysis"] += perf_counter_ns() - t
        print(f"width={width} epoch={epoch}/{epochs} accuracy={history[-1]:.4f}", flush=True)

    online, cal_acc = inference_suite(m, train, cal, cy, test, y, *ds, seed)
    final_layers = []
    for comparisons in sweep:
        _, H, D, *_ = comparisons[3]
        mu = H.mean(axis=0)
        _, s, vt = np.linalg.svd(H - mu, full_matrices=False)
        basis = vt[:2].T
        geom = []
        for k, (v, _, _, J, a, sample) in comparisons.items():
            geom.append(dict(**v, j=(J[picks]-mu)@basis, coeff=a, **sample))
        fast = SparseFit(D)
        a, j = fast.fit(H, (3,))[3]
        t = perf_counter_ns()
        old = [nnmp_nonnegative(h,D,3) for h in H]
        scalar_us = (perf_counter_ns()-t)/1000
        old_a = np.asarray([r[0] for r in old])
        old_j = H - np.asarray([r[1] for r in old])
        if not np.allclose(j, old_j, atol=1e-8) or not np.allclose(a, old_a, atol=1e-8):
            raise RuntimeError("Batched and scalar NNMP disagree")
        final_layers.append(dict(cloud=(H-mu)@basis,h=(H[picks]-mu)@basis,origin=-mu@basis,
                                 arrows=unit_rows(D)@basis, pca_share=np.sum(s[:2]**2)/np.sum(s**2),
                                 sweep=geom, scalar_us=scalar_us,
                                 batch_cold=measure(lambda: SparseFit(D).fit(H,(3,))),
                                 batch_warm=measure(lambda: fast.fit(H,(3,))),
                                 coefficient_error=np.max(np.abs(a-old_a)),
                                 component_error=np.max(np.abs(j-old_j))))
    return dict(width=width, checkpoints=states, history=history, layers=final_layers,
                efficiency=online, cal_accuracy=cal_acc, sample_ids=picks, labels=y, times_ms={k:v/1e6 for k,v in times.items()})


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist() if value.dtype.kind != "f" else np.round(value, 7).tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", nargs="+", type=int, default=[36,128,256,512])
    parser.add_argument("--epochs", type=int, default=128)
    parser.add_argument("--samples", type=int, default=900)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, default=HERE/"jspace-explorer-data.js")
    args = parser.parse_args()
    if min(args.widths) < 9 or args.samples < 300 or args.epochs < 1:
        parser.error("use widths >= 9, samples >= 300 and epochs >= 1")
    X, y = make_data(args.seed,args.samples,.07)
    a,b = int(.65*len(y)), int(.65*len(y))+int(.17*len(y))
    gc.collect()
    reports = [execute(w,args.epochs,X[:a],y[:a],X[a:b],y[a:b],X[b:],y[b:],args.seed) for w in args.widths]
    data = dict(epochs=args.epochs, seed=args.seed, train=a, cal=b-a, test=len(y)-b,
                numpy=np.__version__, platform=platform.system(), labels=LABELS, reports=reports)
    args.output.write_text("window.JSPACE_DATA = "+json.dumps(data, default=json_value, allow_nan=False,
                                                               ensure_ascii=False, separators=(",",":"))+";\n",encoding="utf-8")
    print(f"wrote {args.output}",flush=True)


if __name__ == "__main__":
    main()
