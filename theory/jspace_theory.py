"""Check A2 decision preservation for the same models as the J-space explorer."""

import argparse
import json
from pathlib import Path

import numpy as np

from jspace_explorer import KS, SparseFit, svd_basis
from jspace_lab import forward, init_model, make_data, train_epoch


def centered(z):
    return z - z.mean(axis=1, keepdims=True)


def check_width(width, epochs, seed, train, ty, test, y, lr=.035):
    rng = np.random.default_rng(seed + 91)
    model = init_model(rng, width)
    for _ in range(epochs):
        train_epoch(model, train, ty, rng, lr, 64)
    return analyze_a2(model, test, y, KS)


def analyze_a2(model, test, y, limits):
    z, _, H, *_ = forward(model, test)
    W, bias = model["W3"], model["b3"]
    D = (W - W.mean(axis=1, keepdims=True)).T
    U, _ = svd_basis(D)
    HP = (H @ U) @ U.T
    projection_error = float(np.max(np.abs(centered(z) - centered(HP @ W + bias))))
    if projection_error > 1e-9 or np.any(z.argmax(axis=1) != (HP @ W + bias).argmax(axis=1)):
        raise AssertionError("The complete span did not preserve the readout")

    n = len(y)
    row = np.arange(n)
    winner = z.argmax(axis=1)
    other = np.arange(z.shape[1])[None, :] != winner[:, None]
    lead = z[row, winner, None] - z
    gamma = np.min(np.where(other, lead, np.inf), axis=1)
    pair_norm = np.linalg.norm(D[winner, None, :] - D[None, :, :], axis=2)
    radius = np.min(np.divide(lead, pair_norm, out=np.full_like(lead, np.inf),
                             where=other & (pair_norm > 0)), axis=1)
    hnorm = np.maximum(np.sum(H**2, axis=1), 1e-12)
    projection_energy = float(np.mean(np.sum(HP**2, axis=1)/hnorm))
    picks = np.concatenate([np.flatnonzero(y == c)[:4] for c in range(z.shape[1])])
    fits = SparseFit(D).fit(H, limits)
    by_k = []
    for k, (_, J) in fits.items():
        R = H - J
        Rp = (R @ U) @ U.T
        E = R @ D.T
        lost = E[row, winner, None] - E
        remaining = lead - lost
        changed_logits = J @ W + bias
        if not np.allclose(centered(z) - centered(changed_logits), E, rtol=1e-9, atol=1e-10):
            raise AssertionError("Residual score identity failed")
        exact = np.min(np.where(other, remaining, np.inf), axis=1)
        same = changed_logits.argmax(axis=1) == winner
        strict = exact > 1e-10
        nongap = exact < -1e-10
        uniform = gamma > 2*np.max(np.abs(E), axis=1) + 1e-10
        ball = np.all(~other | (lead > pair_norm*np.linalg.norm(Rp, axis=1)[:, None] + 1e-10), axis=1)
        if np.any((strict & ~same) | (nongap & same) | ((uniform | ball) & ~strict)):
            raise AssertionError("A decision guarantee contradicted direct inference")
        first = np.min(np.divide(lead, lost, out=np.full_like(lead, np.inf),
                                where=other & (lost > 1e-12)), axis=1)
        by_k.append(dict(k=k, agreement=int(same.sum()), strict=int(strict.sum()),
                         scoreBound=int(uniform.sum()), radiusBound=int(ball.sum()),
                         rmse=float(np.sqrt(np.mean(E**2))),
                         projectedResidualEnergy=float(np.mean(np.sum(Rp**2, axis=1)/hnorm)),
                         explained=float(np.mean(1-np.sum(R**2, axis=1)/hnorm)),
                         samples=[dict(id=int(i), original=z[i].tolist(), loss=lost[i].tolist(),
                                       radius=float(radius[i]) if np.isfinite(radius[i]) else None,
                                       projectedResidual=float(np.linalg.norm(Rp[i])),
                                       crossing=float(first[i]) if np.isfinite(first[i]) else None)
                                  for i in picks]))
    return dict(width=H.shape[1], rank=U.shape[1], projectionError=projection_error,
                projectionEnergy=projection_energy, sweep=by_k)


def counterexample():
    D = np.array([[1., 0.], [0., 1.], [-1., -1.]])
    H = np.array([[100., 1.]])
    bias = np.array([0., 99.5, 0.])
    _, J = SparseFit(D).fit(H, (1,))[1]
    scores, sparse = H @ D.T + bias, J @ D.T + bias
    energy = 1 - np.sum((H - J)**2) / np.sum(H**2)
    if scores.argmax() == sparse.argmax() or energy <= .9999:
        raise AssertionError("Counterexample did not flip")
    return dict(explained=float(energy), full=scores[0].tolist(), sparse=sparse[0].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", nargs="+", type=int, default=[36, 128, 256, 512])
    parser.add_argument("--epochs", type=int, default=128)
    parser.add_argument("--samples", type=int, default=900)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("jspace-theory-data.js"))
    args = parser.parse_args()
    X, y = make_data(args.seed, args.samples, .07)
    a, b = int(.65*len(y)), int(.65*len(y))+int(.17*len(y))
    reports = [check_width(w, args.epochs, args.seed, X[:a], y[:a], X[b:], y[b:])
               for w in args.widths]
    data = dict(epochs=args.epochs, seed=args.seed, test=len(y)-b,
                reports=reports, counterexample=counterexample())
    args.output.write_text("window.JSPACE_THEORY = " + json.dumps(data, allow_nan=False, separators=(",", ":")) + ";\n",
                           encoding="utf-8")
    for w in reports:
        print(w["width"], "rank", w["rank"], "proj error", w["projectionError"],
              "proj energy", w["projectionEnergy"])
        for r in w["sweep"]:
            print("   ", {key: value for key, value in r.items() if key != "samples"})


if __name__ == "__main__":
    main()
