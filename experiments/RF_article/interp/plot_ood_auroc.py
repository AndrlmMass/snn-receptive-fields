"""
Article OOD figure: AUROC of four novelty scores, MNIST test vs each OOD set.

Rebuilt 09-17 from the stored run (the original lived in a scratch script that was lost).
Black and white, with a legend box, for black-and-white print. Each bar is the
mean over the five seeds of results/notmnist_fixed_test/run_20261104_144304/ood; the whisker
spans the seed range.

Detectors
  population entropy    entropy of excitatory rates pooled per population; no fitted
                        parameters. Familiar input concentrates in one population.
  Mahalanobis           min over classes of the Mahalanobis distance to class-conditional
                        Gaussians with a tied, ridge-regularised covariance, fitted on the
                        first half of the MNIST calibration split (ridge 0.01). The
                        other half calibrates its threshold; AUROC needs none.
  pixel PCA residual    from input_density.json: residual outside MNIST's top-50 pixel
                        principal subspace, two-sided AUROC. No network at all.

Usage:
    python experiments/RF_article/interp/plot_ood_auroc.py [--run <run folder of seeds>]
"""
import argparse, glob, json, os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
# mnist_ood_s0..s4 of the 11-04 rerun: same MNIST models as run_20261027_143316, but the
# notMNIST probe is one fixed set of 10,000 images, shared with the pixel baseline.
RUN = os.path.join(REPO, "results", "notmnist_fixed_test", "run_20261104_144304", "ood")
OOD = ["kmnist", "notmnist", "fmnist"]   # decreasing low-level similarity to MNIST (SVHN dropped)
PRETTY = {"kmnist": "KMNIST", "notmnist": "notMNIST", "fmnist": "FMNIST",
          "svhn": "SVHN"}


def group_entropy(X, assign, n_groups):
    G = np.stack([X[:, assign == g].sum(1) for g in range(n_groups)], 1)
    P = G / np.clip(G.sum(1, keepdims=True), 1e-12, None)
    return -(P * np.log(np.clip(P, 1e-12, None))).sum(1)


def mahalanobis(Xfit, yfit, ridge=1e-2):
    classes = np.unique(yfit)
    mu = np.stack([Xfit[yfit == c].mean(0) for c in classes])
    R = Xfit - mu[np.searchsorted(classes, yfit)]
    S = R.T @ R / len(R)
    S += ridge * np.trace(S) / len(S) * np.eye(len(S))
    L = np.linalg.cholesky(S)

    def score(X):
        d = np.full(len(X), np.inf)
        for m in mu:
            z = np.linalg.solve(L, (X - m).T).T
            d = np.minimum(d, (z * z).sum(1))
        return d
    return score


def auroc(s_id, s_ood):
    """Higher score = more novel."""
    y = np.r_[np.zeros(len(s_id)), np.ones(len(s_ood))]
    return roc_auc_score(y, np.r_[s_id, s_ood])


def compute(run):
    z = np.load(os.path.join(run, "uncertainty_features.npz"))
    assign = z["assignment"]; ng = int(assign.max()) + 1
    Xc, yc, Xt = z["X_cal"].astype(np.float64), z["y_cal"], z["X_test"].astype(np.float64)
    # fitted on the first half of the calibration split; the second half calibrates the
    # rejection threshold
    maha = mahalanobis(Xc[:2500], yc[:2500])
    res = {"entropy": {}, "group": {}, "maha": {}, "pca": {}}
    # predictive entropy of the readout (the baseline): its AUROC is computed by ood.py on
    # the readout probabilities, which the npz does not store for the OOD sets
    for r in json.load(open(os.path.join(run, "ood.json")))[0]["rows"]:
        if r["statistic"] == "entropy" and r["ood"] in OOD:
            res["entropy"][r["ood"]] = r["auroc_2sided"]
    g_id, m_id = group_entropy(Xt, assign, ng), maha(Xt)
    for o in OOD:
        Xo = z[f"X_ood_{o}"].astype(np.float64)
        res["group"][o] = auroc(g_id, group_entropy(Xo, assign, ng))
        res["maha"][o] = auroc(m_id, maha(Xo))
    dens = json.load(open(os.path.join(run, "input_density.json")))
    for o in OOD:
        res["pca"][o] = dens["pixels"]["pca_residual"][o]["auroc_2sided"]
    return res


METHODS = [("entropy", "predictive entropy (readout)", ("white", "")),
           ("group", "population entropy (network)", ("white", "......")),
           ("maha", "Mahalanobis distance (network)", ("white", "//////")),
           ("pca", "pixel PCA residual (no network)", ("#bdbdbd", ""))]


Y_FLOOR = 0.7   # bottom of the AUROC axis (see the note at set_ylim)


def figure(seeds, out):
    """seeds: one compute() result per seed. Bar = seed mean, whisker = seed range."""
    # Drawn at its printed width (\linewidth, ~5.2 in), so font sizes are true points (NCA: 8-12 pt).
    plt.rcParams.update({"font.family": "DejaVu Sans", "hatch.linewidth": 0.5})
    fig, ax = plt.subplots(figsize=(5.52, 2.7))
    x = np.arange(len(OOD)); w = 0.21
    off = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2) * w
    for k, (key, label, (fc, hatch)) in enumerate(METHODS):
        V = np.array([[r[key][o] for o in OOD] for r in seeds])   # seeds x datasets
        m, lo, hi = V.mean(0), V.min(0), V.max(0)
        # Bars start at the axis floor rather than at 0, so no clipped bar outline runs
        # along the bottom and the x-axis line below stays one continuous line.
        ax.bar(x + off[k], m - Y_FLOOR, w * 0.92, bottom=Y_FLOOR, color=fc, hatch=hatch,
               edgecolor="black", lw=0.6, zorder=3)
        if key != "pca":   # the pixel residual involves no network, so no seed range
            ax.errorbar(x + off[k], m, yerr=[m - lo, hi - m], fmt="none", ecolor="black",
                        elinewidth=0.6, capsize=1.5, zorder=4)
        for xi, v, top in zip(x + off[k], m, hi):
            ax.text(xi, top + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    # Axis starts at 0.7, just below the lowest whisker (0.74), not at chance: the caption
    # says so, since the bar heights are then not proportional to AUROC.
    ax.set_ylim(Y_FLOOR, 1.05)
    ax.set_yticks([0.7, 0.8, 0.9, 1.0])
    ax.set_xticks(x)
    ax.set_xticklabels([PRETTY[o] for o in OOD], fontsize=8.5)
    ax.set_ylabel("AUROC (MNIST vs. OOD)", fontsize=9)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.tick_params(length=2.5, width=0.6)
    ax.yaxis.grid(True, color="#e3e3e3", lw=0.4, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # Dedicated axis lines, drawn above the bars and slightly heavier than the bar outlines,
    # so the x-axis reads as one straight baseline across the whole panel.
    for s in ("bottom", "left"):
        ax.spines[s].set_linewidth(0.9)
        ax.spines[s].set_zorder(5)
    ax.set_xlim(x[0] + off[0] - w, x[-1] + off[-1] + w)
    handles = [Patch(facecolor=fc, hatch=h, edgecolor="black", lw=0.6)
               for _, _, (fc, h) in METHODS]
    ax.legend(handles, [m[1] for m in METHODS], loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5, frameon=False,
              handlelength=1.8, handleheight=1.0, columnspacing=1.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):   # _BW is the name the article includes
        for path in (out, out + "_BW"):
            fig.savefig(f"{path}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "figures", "ood_auroc"))
    a = ap.parse_args()
    dirs = sorted(glob.glob(os.path.join(a.run, "mnist_ood_s*")))
    seeds = [compute(d) for d in dirs]
    print(f"{len(dirs)} seeds from {a.run}")
    print(f"{'':30}" + "".join(f"{PRETTY[o]:>22}" for o in OOD))
    for key, label, _ in METHODS:
        V = np.array([[r[key][o] for o in OOD] for r in seeds])
        print(f"{label:30}" + "".join(f"{m:10.3f} [{lo:.3f},{hi:.3f}]"
                                      for m, lo, hi in zip(V.mean(0), V.min(0), V.max(0))))
    figure(seeds, a.out)
    print("wrote", a.out + ".pdf (+ _BW)")


if __name__ == "__main__":
    main()
