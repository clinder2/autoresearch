"""Hyperparameter scaling laws for StiefelAdam / StiefelSGD.

Follows the "Fantastic Pretraining Optimizers" recipe (arXiv 2509.02046):
  1. For every (model size N, data budget D) run a grid sweep over hyperparameters.
  2. Keep the hyperparameters of the best-loss run for each (N, D).
  3. Fit a power law  h*(N, D) = a * N^b * D^c  (optionally + d)  to those optima.

Data: data/tsv/results_StiefelSGD.csv and data/tsv/results_updated_final.csv
(the only result files that contain `loss` and `batch_size`).
D is the tokens-per-parameter ratio relative to Chinchilla (model_scale / 20),
matching PowerLaws.py.

Usage:
  python HyperparamScaling.py                 # both optimizers, print fits
  python HyperparamScaling.py --opt sgd --plot
  python HyperparamScaling.py --form offset   # force a*N^b*D^c + d
  python HyperparamScaling.py --tol 0.01      # average optima within 1% of best loss
"""
import argparse
import csv
import os

import numpy as np
from scipy.optimize import curve_fit

ROOT = os.path.dirname(os.path.abspath(__file__))
FILES = {
    "sgd": os.path.join(ROOT, "data/tsv/results_StiefelSGD.csv"),
    "adam": os.path.join(ROOT, "data/tsv/results_updated_final.csv"),
}
NUMERIC = ["model_scale", "stiefel_lr", "stiefel_momentum", "stiefel_beta1",
           "stiefel_beta2", "layers", "num_params_M", "loss", "batch_size"]
HPARAMS = {
    "sgd": ["batch_size", "stiefel_lr", "stiefel_momentum"],
    "adam": ["batch_size", "stiefel_lr", "stiefel_beta1"],
}
CHINCHILLA = 20.0


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in NUMERIC:
                r[k] = float(r[k]) if r.get(k) not in (None, "") else np.nan
            if np.isfinite(r["loss"]):
                rows.append(r)
    return rows


def optima(rows, hparams, tol=0.0):
    """Best run per (layers, model_scale). With tol>0, geometric-mean the
    hyperparameters of all runs whose loss is within tol (relative) of the best."""
    groups = {}
    for r in rows:
        groups.setdefault((int(r["layers"]), r["model_scale"]), []).append(r)
    out = []
    for (layers, scale), g in sorted(groups.items()):
        best = min(g, key=lambda r: r["loss"])
        near = [r for r in g if r["loss"] <= best["loss"] * (1 + tol)]
        hp = {h: float(np.exp(np.mean([np.log(r[h]) for r in near]))) if tol > 0 else best[h]
              for h in hparams if np.isfinite(best[h])}
        out.append(dict(layers=layers, scale=scale, N=best["num_params_M"] * 1e6,
                        D=scale / CHINCHILLA, loss=best["loss"], n_runs=len(g), hp=hp,
                        edge={h: _on_edge(g, h, best[h]) for h in hp}))
    return out


def _on_edge(group, h, val):
    vals = [r[h] for r in group]
    return val in (min(vals), max(vals)) and min(vals) != max(vals)


def fit(N, D, y, form):
    """Returns (predict_fn, params, form_used). Pure power law is fit in log space."""
    N, D, y = map(np.asarray, (N, D, y))
    n = len(y)
    auto = form == "auto"
    if auto:
        form = "offset" if n >= 6 else "pure"
    if form == "pure":
        # log y = log a + b log N + c log D; drop D if it never varies
        cols = [np.ones(n), np.log(N)]
        if np.ptp(D) > 0:
            cols.append(np.log(D))
        if n < len(cols):
            return None, None, form
        coef, *_ = np.linalg.lstsq(np.stack(cols, 1), np.log(y), rcond=None)
        a, b = np.exp(coef[0]), coef[1]
        c = coef[2] if len(coef) > 2 else 0.0
        return (lambda N, D: a * N**b * D**c), dict(a=a, b=b, c=c, d=0.0), form
    if n < 4:
        return None, None, form
    if np.ptp(D) == 0 or np.ptp(N) == 0:
        return fit(N, D, y, "pure") if auto else (None, None, form)
    f = lambda t, a, b, c, d: a * (t[0] / 1e7)**b * t[1]**c + d
    try:
        popt, _ = curve_fit(f, np.stack([N, D]), y, p0=[np.mean(y), -0.1, -0.1, 0.0], maxfev=40000)
    except RuntimeError:
        return fit(N, D, y, "pure") if auto else (None, None, form)
    a, b, c, d = popt
    a = a / 1e7**b  # fold the N normalisation into a
    return (lambda N, D: a * N**b * D**c + d), dict(a=a, b=b, c=c, d=d), form


def analyze(name, tol, form, plot):
    rows = load(FILES[name])
    opts = optima(rows, HPARAMS[name], tol)
    print(f"\n===== Stiefel{name.upper()}  ({len(rows)} runs, {len(opts)} (N, D) configs) =====")
    print(f"{'layers':>6} {'D':>5} {'N (M)':>8} {'loss':>7} {'runs':>4}  optimal hparams (* = grid edge)")
    for o in opts:
        hp = "  ".join(f"{h.replace('stiefel_', '')}={v:g}{'*' if o['edge'][h] else ''}"
                       for h, v in o["hp"].items())
        print(f"{o['layers']:>6} {o['D']:>5g} {o['N']/1e6:>8.2f} {o['loss']:>7.4f} {o['n_runs']:>4}  {hp}")

    N = np.array([o["N"] for o in opts])
    D = np.array([o["D"] for o in opts])
    fits = {}
    for h in HPARAMS[name]:
        idx = [i for i, o in enumerate(opts) if h in o["hp"]]
        y = np.array([opts[i]["hp"][h] for i in idx])
        if len(idx) < 2 or np.ptp(y) == 0:
            print(f"\n{h}: constant/insufficient data ({sorted(set(y))}) - no power law fitted")
            continue
        pred, p, used = fit(N[idx], D[idx], y, form)
        if pred is None:
            print(f"\n{h}: too few configs ({len(idx)}) for the '{used}' form")
            continue
        yh = pred(N[idx], D[idx])
        r2 = 1 - np.sum((np.log(y) - np.log(np.abs(yh) + 1e-30))**2) / max(np.sum((np.log(y) - np.log(y).mean())**2), 1e-30)
        print(f"\n{h} [{used}, {len(idx)} pts]: {p['a']:.4g} * N^{p['b']:.3f} * D^{p['c']:.3f}"
              + (f" + {p['d']:.4g}" if used == "offset" else "") + f"   (log-R^2={r2:.3f})")
        for i, t, q in zip(idx, y, yh):
            print(f"    N={N[i]/1e6:6.2f}M D={D[i]:g}: observed {t:.4g}  fit {q:.4g}")
        fits[h] = (pred, idx, y)

    if plot and fits:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(fits), figsize=(5 * len(fits), 4), squeeze=False)
        grid = np.geomspace(N.min() / 2, N.max() * 4, 100)
        for ax, (h, (pred, idx, y)) in zip(axes[0], fits.items()):
            for d in sorted(set(D[idx])):
                m = D[idx] == d
                sc = ax.scatter(N[idx][m], y[m], label=f"D={d:g} (data)")
                ax.plot(grid, pred(grid, d), color=sc.get_facecolor()[0], label=f"D={d:g} (fit)")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel("num_parameters (N)"); ax.set_ylabel(h)
            ax.set_title(f"Stiefel{name.upper()} optimal {h}"); ax.legend(fontsize=7)
        fig.tight_layout()
        out = os.path.join(ROOT, f"images/hparam_scaling_{name}.png")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, dpi=150)
        print(f"\nSaved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--opt", choices=["sgd", "adam", "both"], default="both")
    ap.add_argument("--form", choices=["auto", "pure", "offset"], default="auto",
                    help="pure: a*N^b*D^c; offset: +d (needs >=4 pts); auto: offset if >=6 pts")
    ap.add_argument("--tol", type=float, default=0.0,
                    help="relative loss tolerance for averaging near-optimal runs (0 = argmin)")
    ap.add_argument("--plot", action="store_true", help="save plots to images/")
    a = ap.parse_args()
    for n in (["sgd", "adam"] if a.opt == "both" else [a.opt]):
        analyze(n, a.tol, a.form, a.plot)
