"""Train a small waveform classifier and export checkpoint-wise J-space diagnostics."""
from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
import webbrowser
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LABELS = [f"f{f} / d{d}" for f in ("低", "中", "高") for d in ("低", "中", "高")]


def softmax(z):
    q = z - z.max(axis=1, keepdims=True)
    e = np.exp(q)
    return e / e.sum(axis=1, keepdims=True)


def make_data(seed, n, noise):
    rng = np.random.default_rng(seed)
    # Frequency and damping are independent three-level physical properties.
    fs, ds = (2.4, 4.0, 5.6), (0.10, 0.28, 0.48)
    x = np.linspace(0, 1.65, 32)
    X, y = [], []
    for i in range(n):
        f_id, d_id = i % 3, (i // 3) % 3
        phase = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(0.75, 1.25)
        sig = amp * np.exp(-ds[d_id] * x) * np.sin(2 * np.pi * fs[f_id] * x + phase)
        sig += rng.normal(0, noise, size=x.size)
        X.append(sig)
        y.append(f_id * 3 + d_id)
    order = rng.permutation(n)
    return np.asarray(X, np.float64)[order], np.asarray(y, np.int64)[order]


def init_model(rng, width, input_dim=32, classes=9):
    scale = lambda a, b: np.sqrt(2.0 / a)
    return {
        "W1": rng.normal(0, scale(input_dim, width), (input_dim, width)), "b1": np.zeros(width),
        "W2": rng.normal(0, scale(width, width), (width, width)), "b2": np.zeros(width),
        "W3": rng.normal(0, scale(width, classes), (width, classes)), "b3": np.zeros(classes),
    }


def forward(m, x):
    z1 = x @ m["W1"] + m["b1"]
    h1 = np.maximum(z1, 0)
    z2 = h1 @ m["W2"] + m["b2"]
    h2 = np.maximum(z2, 0)
    logits = h2 @ m["W3"] + m["b3"]
    return logits, h1, h2, z1, z2


def train_epoch(m, X, y, rng, lr, batch):
    order = rng.permutation(len(y))
    for start in range(0, len(y), batch):
        ids = order[start:start + batch]
        x, target = X[ids], y[ids]
        logits, h1, h2, z1, z2 = forward(m, x)
        p = softmax(logits)
        p[np.arange(len(target)), target] -= 1
        p /= len(target)
        gW3, gb3 = h2.T @ p, p.sum(axis=0)
        gh2 = p @ m["W3"].T
        gz2 = gh2 * (z2 > 0)
        gW2, gb2 = h1.T @ gz2, gz2.sum(axis=0)
        gh1 = gz2 @ m["W2"].T
        gz1 = gh1 * (z1 > 0)
        gW1, gb1 = x.T @ gz1, gz1.sum(axis=0)
        for name, grad in (("W1", gW1), ("b1", gb1), ("W2", gW2), ("b2", gb2), ("W3", gW3), ("b3", gb3)):
            m[name] -= lr * grad


def nnmp_nonnegative(h, D, k=3):
    """Greedy nonnegative matching pursuit with nonnegative least-squares refits."""
    norms = np.linalg.norm(D, axis=1)
    atoms = D / np.maximum(norms[:, None], 1e-12)
    chosen, coeff = [], np.zeros(len(D))
    residual = h.copy()
    for _ in range(min(k, len(D))):
        scores = atoms @ residual
        scores[chosen] = -np.inf
        idx = int(np.argmax(scores))
        if scores[idx] <= 1e-10:
            break
        chosen.append(idx)
        A = atoms[chosen].T
        # Projected-gradient NNLS on the active set.
        c = np.maximum(np.linalg.lstsq(A, h, rcond=None)[0], 0)
        lipschitz = np.linalg.norm(A.T @ A, 2) + 1e-12
        for _ in range(60):
            c = np.maximum(c - (A.T @ (A @ c - h)) / lipschitz, 0)
        coeff[:] = 0
        coeff[chosen] = c / np.maximum(norms[chosen], 1e-12)
        residual = h - coeff @ D
    return coeff, h - coeff @ D


def nnmp_nonnegative_batch(H, D, k=3, iterations=60):
    """Vectorized nonnegative matching pursuit for a batch of activations.

    The support is selected independently for each sample. Small NNLS refits
    are then solved together with projected-gradient updates, avoiding the
    Python loop and repeated least-squares setup in ``nnmp_nonnegative``.
    """
    H = np.asarray(H, dtype=float)
    D = np.asarray(D, dtype=float)
    n, width = H.shape
    atoms_norm = np.linalg.norm(D, axis=1)
    atoms = D / np.maximum(atoms_norm[:, None], 1e-12)
    coeff = np.zeros((n, len(D)), dtype=float)
    residual = H.copy()
    chosen = np.zeros((n, len(D)), dtype=bool)
    support = np.zeros((n, min(k, len(D))), dtype=np.int64)

    for step in range(support.shape[1]):
        scores = residual @ atoms.T
        scores[chosen] = -np.inf
        idx = np.argmax(scores, axis=1)
        valid = np.isfinite(scores[np.arange(n), idx]) & (scores[np.arange(n), idx] > 1e-10)
        idx = np.where(valid, idx, 0)
        support[:, step] = idx
        chosen[np.arange(n), idx] |= valid

        A = atoms[support[:, :step + 1]]
        gram = np.einsum("nsi,nti->nst", A, A)
        target = np.einsum("nsi,ni->ns", A, H)
        c = np.maximum(np.einsum("nst,nt->ns", np.linalg.pinv(gram, hermitian=True), target), 0)
        eig_max = np.linalg.eigvalsh(gram)[:, -1]
        step_size = 1.0 / np.maximum(eig_max, 1e-12)
        for _ in range(iterations):
            grad = np.einsum("nst,nt->ns", gram, c) - target
            c = np.maximum(c - step_size[:, None] * grad, 0)

        active = np.arange(step + 1)[None, :] <= np.maximum(chosen.sum(axis=1)[:, None] - 1, 0)
        c *= active
        coeff.fill(0)
        rows = np.arange(n)[:, None]
        coeff[rows, support[:, :step + 1]] = c / np.maximum(atoms_norm[support[:, :step + 1]], 1e-12)
        residual = H - coeff @ D

    return coeff, residual


def j_lens(m, X, layer):
    """Mean centered-logit gradient with respect to a true hidden activation."""
    logits, h1, h2, z1, z2 = forward(m, X)
    wc = m["W3"] - m["W3"].mean(axis=1, keepdims=True)
    if layer == 1:
        # d(centered logits)/d(h1) = W2 diag(ReLU'(z2)) W3_centered^T
        J = np.einsum("ha,na,ac->nhc", m["W2"], (z2 > 0).astype(float), wc)
    else:
        J = np.broadcast_to(wc[None, :, :], (len(X), wc.shape[0], wc.shape[1]))
    return J.mean(axis=0).T, (h1 if layer == 1 else h2)


def logits_from_hidden(m, x, layer, replacement):
    if layer == 1:
        h1 = replacement
        h2 = np.maximum(h1 @ m["W2"] + m["b2"], 0)
    else:
        h2 = replacement
    return h2 @ m["W3"] + m["b3"]


def margins(logits, y):
    correct = logits[np.arange(len(y)), y]
    other = logits.copy()
    other[np.arange(len(y)), y] = -np.inf
    return correct - other.max(axis=1)


def pca2(points):
    centered = points - points.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:2].T
    return centered @ basis, basis


def analyze(m, cal_x, test_x, test_y, seed, intervention_samples=None):
    rng = np.random.default_rng(seed)
    base_logits, h1, h2, *_ = forward(m, test_x)
    base_pred = base_logits.argmax(axis=1)
    base_margin = margins(base_logits, test_y)
    rows, layer_details = [], {}
    for layer, H in ((1, h1), (2, h2)):
        D, _ = j_lens(m, cal_x, layer)
        rng_layer = np.random.default_rng(seed + layer * 10007)
        random_D = rng_layer.normal(size=D.shape)
        random_D *= np.maximum(np.linalg.norm(D, axis=1).mean(), 1e-8) / np.maximum(np.linalg.norm(random_D, axis=1).mean(), 1e-8)
        coeffs, residuals = nnmp_nonnegative_batch(H, D, 3)
        _, random_residuals = nnmp_nonnegative_batch(H, random_D, 3)
        HJ = H - residuals
        norm2 = np.sum(H * H, axis=1) + 1e-12
        j_frac = np.sum(HJ * HJ, axis=1) / norm2
        random_frac = 1 - np.sum(random_residuals**2, axis=1) / norm2
        intervention_ids = np.arange(len(H)) if intervention_samples is None else np.asarray(intervention_samples)
        j_logits = logits_from_hidden(m, test_x[intervention_ids], layer, residuals[intervention_ids])
        rng_intervene = np.random.default_rng(seed + layer * 20011)
        random_removed = rng_intervene.normal(size=(len(intervention_ids), H.shape[1]))
        random_removed /= np.maximum(np.linalg.norm(random_removed, axis=1, keepdims=True), 1e-12)
        random_removed *= np.linalg.norm(HJ[intervention_ids], axis=1, keepdims=True)
        rand_logits = logits_from_hidden(m, test_x[intervention_ids], layer, H[intervention_ids] - random_removed)
        base_pred_i, test_y_i = base_pred[intervention_ids], test_y[intervention_ids]
        base_margin_i = base_margin[intervention_ids]
        j_acc_drop = float(np.mean(base_pred_i == test_y_i) - np.mean(j_logits.argmax(axis=1) == test_y_i))
        rand_acc_drop = float(np.mean(base_pred_i == test_y_i) - np.mean(rand_logits.argmax(axis=1) == test_y_i))
        j_margin_loss = float(np.mean(base_margin_i - margins(j_logits, test_y_i)))
        rand_margin_loss = float(np.mean(base_margin_i - margins(rand_logits, test_y_i)))
        j_cos = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
        cosine = j_cos @ j_cos.T
        layer_details[str(layer)] = {
            "dictionary": D.tolist(), "cosine": cosine.tolist(), "coefficients": coeffs.tolist(),
            "activation": H.tolist(), "j_component": HJ.tolist(), "residual": residuals.tolist(),
            "random_fraction": float(random_frac.mean()),
            "j_fraction": float(j_frac.mean()), "j_fraction_sd": float(j_frac.std(ddof=1) / math.sqrt(len(j_frac))),
            "random_fraction_sd": float(random_frac.std(ddof=1) / math.sqrt(len(random_frac))),
            "j_acc_drop": j_acc_drop, "random_acc_drop": rand_acc_drop,
            "j_margin_loss": j_margin_loss, "random_margin_loss": rand_margin_loss,
            "j_margin_advantage": j_margin_loss - rand_margin_loss,
            "j_accantage": j_acc_drop - rand_acc_drop,
            "k_mean": float(np.mean(np.count_nonzero(coeffs, axis=1))),
            "example_pca": {"coords": None, "basis": None},
        }
        idx = min(4, len(H) - 1)
        # PCA basis from the held-out activation cloud; component arrows are projected into it.
        coords, basis = pca2(H)
        layer_details[str(layer)]["example_pca"] = {
            "cloud": coords[:180].tolist(), "h": ((H[idx] - H.mean(axis=0)) @ basis).tolist(),
            "j": ((HJ[idx] - H.mean(axis=0)) @ basis).tolist(),
            "residual": (residuals[idx] @ basis).tolist(),
            "basis": basis.tolist(), "mean": H.mean(axis=0).tolist(),
            "variance": (np.linalg.svd(H - H.mean(axis=0), compute_uv=False)[:2] ** 2 / np.sum((H - H.mean(axis=0)) ** 2)).tolist(),
        }
        rows.append({"layer": layer, "j_fraction": float(j_frac.mean()), "random_fraction": float(random_frac.mean()),
                     "j_margin_advantage": j_margin_loss - rand_margin_loss, "j_accantage": j_acc_drop - rand_acc_drop})
    return layer_details, rows


def build_report(epochs, width, samples, seed, lr, noise, batch, analysis_stride=8, full_intervention=False):
    X, y = make_data(seed, samples, noise)
    n_train = int(0.65 * samples); n_cal = int(0.17 * samples)
    train_x, train_y = X[:n_train], y[:n_train]
    cal_x = X[n_train:n_train+n_cal]
    test_x, test_y = X[n_train+n_cal:], y[n_train+n_cal:]
    rng = np.random.default_rng(seed + 91)
    model = init_model(rng, width)
    checkpoints = []
    previous_dictionary = {}
    analysis_stride = max(1, int(analysis_stride))
    intervention_ids = None if full_intervention else np.arange(min(len(test_y), 48))
    timings = {"train_seconds": 0.0, "analysis_seconds": 0.0, "analysis_count": 0}
    for epoch in range(epochs + 1):
        train_started = time.perf_counter()
        if epoch:
            train_epoch(model, train_x, train_y, rng, lr, batch)
        timings["train_seconds"] += time.perf_counter() - train_started
        if epoch % analysis_stride and epoch != epochs:
            continue
        logits = forward(model, test_x)[0]
        analysis_started = time.perf_counter()
        details, metrics = analyze(model, cal_x, test_x, test_y, seed + epoch * 31, intervention_ids)
        timings["analysis_seconds"] += time.perf_counter() - analysis_started
        timings["analysis_count"] += 1
        for layer in ("1", "2"):
            current = np.asarray(details[layer]["dictionary"], dtype=float)
            current = current / np.maximum(np.linalg.norm(current, axis=1, keepdims=True), 1e-12)
            if layer in previous_dictionary:
                # Labels are fixed, so compare the same answer direction across checkpoints.
                direction_stability = float(np.mean(np.sum(current * previous_dictionary[layer], axis=1)))
            else:
                direction_stability = None
            details[layer]["direction_stability"] = direction_stability
            details[layer]["direction_drift"] = None if direction_stability is None else 1.0 - direction_stability
            previous_dictionary[layer] = current
        checkpoints.append({"epoch": epoch, "accuracy": float(np.mean(logits.argmax(axis=1) == test_y)),
                            "loss": float(-np.log(np.maximum(softmax(logits)[np.arange(len(test_y)), test_y], 1e-12)).mean()),
                            "layers": details, "metrics": metrics})
        print(f"epoch {epoch:03d}/{epochs}: held-out accuracy {checkpoints[-1]['accuracy']:.3f}", flush=True)
    patterns = {}
    for layer in ("1", "2"):
        arr = [c["layers"][layer] for c in checkpoints]
        flags = [a["j_fraction"] > a["random_fraction"] and a["j_margin_advantage"] > 0 for a in arr]
        ranges, start = [], None
        for i, flag in enumerate(flags + [False]):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                ranges.append([checkpoints[start]["epoch"], checkpoints[i - 1]["epoch"]]); start = None
        valid_stability = [a["direction_stability"] for a in arr if a["direction_stability"] is not None]
        best = int(np.argmax([a["j_margin_advantage"] for a in arr]))
        patterns[layer] = {
            "candidate_ranges": ranges,
            "energy_gain_end_minus_start": float(arr[-1]["j_fraction"] - arr[0]["j_fraction"]),
            "super_random_end": float(arr[-1]["j_fraction"] - arr[-1]["random_fraction"]),
            "direction_stability_end": None if not valid_stability else float(valid_stability[-1]),
            "direction_drift_total": float(1.0 - valid_stability[-1]) if valid_stability else None,
            "peak_margin_advantage": float(arr[best]["j_margin_advantage"]),
            "peak_margin_epoch": checkpoints[best]["epoch"],
            "mean_k_end": float(arr[-1]["k_mean"]),
        }
    return {"config": {"task": "阻尼振荡波形：频率等级 × 阻尼等级，共 9 类", "input_dim": 32, "width": width,
                        "samples": samples, "train": n_train, "calibration": n_cal, "test": len(test_y),
                        "epochs": epochs, "analysis_stride": analysis_stride, "full_intervention": full_intervention,
                        "seed": seed, "lr": lr, "batch": batch, "noise": noise,
                        "k": 3, "definitions": ["J-lens：校准集平均中心化类别 logit 对隐藏激活的梯度", 
                        "J-space：最多 k=3 个 J-lens 的非负稀疏组合近似隐藏激活", 
                        "占据比例：||h_J||² / ||h||²；随机基线用范数匹配的随机字典", 
                        "因果干预：在隐藏层减去 h_J，再让网络后续层照常前向", 
                        "单个随机种子和合成仿真结果，不是物理器件证据"]}, "patterns": patterns, "timings": timings,
            "checkpoints": checkpoints}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=128)
    p.add_argument("--width", type=int, default=36)
    p.add_argument("--samples", type=int, default=900)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--lr", type=float, default=0.035)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--noise", type=float, default=0.07)
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--no-serve", action="store_true")
    p.add_argument("--analysis-stride", type=int, default=8,
                   help="每隔多少 epoch 做一次完整 J-space 分析；末 epoch 总会分析")
    p.add_argument("--full-intervention", action="store_true",
                   help="对完整测试集做干预；默认只用最多 48 个样本估计趋势")
    p.add_argument("--output", type=Path, default=HERE / "jspace_results.json",
                   help="结果 JSON 输出路径")
    args = p.parse_args()
    report = build_report(args.epochs, args.width, args.samples, args.seed, args.lr, args.noise, args.batch,
                          args.analysis_stride, args.full_intervention)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"结果已写入 {args.output}", flush=True)
    if not args.no_serve:
        os.chdir(HERE)
        url = f"http://127.0.0.1:{args.port}/jspace_lab.html"
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
        print(f"打开 {url}；按 Ctrl+C 停止本地服务。", flush=True)
        ThreadingHTTPServer(("127.0.0.1", args.port), SimpleHTTPRequestHandler).serve_forever()


if __name__ == "__main__":
    main()
