"""Repeat the J-space projection and CPU inference experiments on sklearn Digits."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from jspace_explorer import SparseFit, accuracy, inference_suite, json_value, lenses
from jspace_lab import forward, init_model, train_epoch
from jspace_theory import analyze_a2


HERE = Path(__file__).resolve().parent
LIMITS = (1, 2, 3, 4, 6, 9, 10)


def run_split(X, y, seed, width, epochs):
    train_cal, test = train_test_split(
        np.arange(len(y)), test_size=.2, stratify=y, random_state=seed)
    train, cal = train_test_split(
        train_cal, test_size=.2, stratify=y[train_cal], random_state=seed)
    rng = np.random.default_rng(seed + 91)
    model = init_model(rng, width, input_dim=X.shape[1], classes=10)
    checkpoints = sorted({0, epochs, *(e for e in (8, 32, 64, 96) if e < epochs)})
    history = []
    for epoch in range(epochs + 1):
        if epoch:
            train_epoch(model, X[train], y[train], rng, .035, 64)
        if epoch in checkpoints:
            logits, _, H, *_ = forward(model, X[test])
            D1, D2 = lenses(model, X[cal])
            _, component = SparseFit(D2).fit(H, (3,))[3]
            projected = component @ model["W3"] + model["b3"]
            history.append(dict(epoch=epoch, accuracy=accuracy(logits, y[test]),
                                agreement=float(np.mean(projected.argmax(axis=1) == logits.argmax(axis=1)))))

    theory = analyze_a2(model, X[test], y[test], LIMITS)
    methods, cal_accuracy = inference_suite(model, X[train], X[cal], y[cal], X[test], y[test],
                                            D1, D2, seed)
    for method in methods:
        method["batch_speedup"] = methods[0]["batch"]["us"] / method["batch"]["us"]
        method["single_speedup"] = methods[0]["single"]["us"] / method["single"]["us"]
    return dict(seed=seed, train=len(train), cal=len(cal), test=len(test),
                cal_accuracy=cal_accuracy, history=history, theory=theory, methods=methods)


def comparable_methods(run):
    methods = run["methods"]
    original = methods[0]
    rows = [original]
    for name in ("J-lens 早退", "蒸馏线性早退"):
        selected = next((row for row in methods if row["name"] == name and row.get("selected")), None)
        rows.append(selected or dict(original, name=name, exit=0.0, reverted=True))
    rows.append(next(row for row in methods if row.get("kept") == round(run["theory"]["width"] * .5)
                     and row["name"].startswith("J-lens")))
    rows.append(next(row for row in methods if row["kind"] == "sparse"))
    return rows


def plot(reports, path):
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    blue, green, orange = "#2864a0", "#167663", "#ac522c"
    ax = axs[0, 0]
    epochs = [v["epoch"] for v in reports[0]["history"]]
    for key, color, label in (("accuracy", blue, "Full model vs labels"),
                              ("agreement", green, "k=3 vs full model")):
        values = np.array([[v[key] for v in rep["history"]] for rep in reports])
        ax.fill_between(epochs, values.min(axis=0), values.max(axis=0), alpha=.15, color=color)
        ax.plot(epochs, np.median(values, axis=0), "o-", color=color, label=label)
    ax.set(title="Training checkpoints", xlabel="Epoch")
    ax.legend(loc="lower right", fontsize=8)

    ax = axs[0, 1]
    for key, color, label in (("agreement", green, "Same prediction"),
                              ("radiusBound", orange, "Certified by margin radius"),
                              ("explained", blue, "Activation reconstructed")):
        values = np.array([[row[key] if key == "explained" else row[key]/rep["test"]
                            for row in rep["theory"]["sweep"]] for rep in reports])
        ax.fill_between(LIMITS, values.min(axis=0), values.max(axis=0), alpha=.15, color=color)
        ax.plot(LIMITS, np.median(values, axis=0), "o-", color=color, label=label)
    ax.set(title="A2 sparse reconstruction", xlabel="Maximum number of directions (k)", xticks=LIMITS)
    ax.legend(loc="center right", fontsize=8)
    for ax in axs[0]:
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(PercentFormatter(1))

    labels = ["Full MLP", "J-lens exit", "Distilled exit", "J-lens prune 50%", "A2 sparse fit"]
    rows = [comparable_methods(rep) for rep in reports]
    position = np.arange(len(labels))
    jitter = np.linspace(-.13, .13, len(reports)) if len(reports) > 1 else [0]
    ax = axs[1, 0]
    for index, run in enumerate(rows):
        loss = [100*(r["acc"]-run[0]["acc"]) for r in run]
        ax.scatter(loss, position+jitter[index], color=blue, s=25)
    ax.axvline(0, color="#555555", linewidth=1)
    ax.axvline(-1, color=orange, linestyle="--", linewidth=1)
    ax.set(title="Test accuracy change", xlabel="Percentage points vs full model",
           yticks=position, yticklabels=labels)

    ax = axs[1, 1]
    for key, color, offset, label in (("batch_speedup", green, -.19, "Batch of 360"),
                                       ("single_speedup", blue, .19, "Single sample")):
        values = np.array([[r[key] for r in run] for run in rows])
        median = np.median(values, axis=0)
        ax.errorbar(median, position+offset, xerr=[median-values.min(axis=0), values.max(axis=0)-median],
                    fmt="o", color=color, capsize=3, label=label)
    ax.axvline(1, color="#555555", linewidth=1)
    ax.set_xscale("log")
    ax.set(title="CPU speedup", xlabel="Full model latency / method latency",
           yticks=position, yticklabels=labels)
    ax.legend(loc="lower right", fontsize=8)
    for ax in axs[1]:
        ax.invert_yaxis()
    for ax in axs.flat:
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle(f"J-space on 8×8 handwritten digits  |  {len(reports)} split(s)  |  "
                 f"A1 and A2 width {reports[0]['theory']['width']}")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 23, 41])
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=128)
    args = parser.parse_args()
    if args.width < 10 or args.epochs < 1:
        parser.error("use width >= 10 and epochs >= 1")
    digits = load_digits()
    with threadpool_limits(limits=1, user_api="blas"):
        reports = []
        for seed in args.seeds:
            report = run_split(digits.data / 16., digits.target, seed, args.width, args.epochs)
            reports.append(report)
            original, j_lens, distilled, prune, sparse = comparable_methods(report)
            k3 = next(r for r in report["theory"]["sweep"] if r["k"] == 3)
            print(f"seed={seed} full={original['acc']:.4f} A2 k3={k3['agreement']}/{report['test']}",
                  flush=True)
            for row in (j_lens, distilled, prune, sparse):
                print(ascii(row["name"]), f"acc={row['acc']:.4f} exit={row.get('exit', 0):.3f} "
                      f"batch={row['batch_speedup']:.2f}x single={row['single_speedup']:.2f}x", flush=True)
    data = dict(dataset="sklearn Digits", input_dim=64, classes=10, epochs=args.epochs,
                width=args.width, blas_threads=1, reports=reports)
    (HERE/"jspace-digits-results.json").write_text(
        json.dumps(data, default=json_value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    plot(reports, HERE/"jspace-digits.png")


if __name__ == "__main__":
    main()
