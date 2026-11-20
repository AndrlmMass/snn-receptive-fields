"""
Supervised model, four datasets: RF vs Random vs Frozen, one bar per cell.

Each box is the GLMM's predictive distribution for that cell (2000 joint fixed-effect draws
from results/interp/model/prediction_draws.csv, phase 2, learned readout; whiskers 2.5-97.5%),
and the markers are the five observed seeds -- the same convention as the Experiment 1
figure (plot_phase1_predicted.py).

RF (RF weights trained with R-Hebb) is the Experiment 2 reference; Random replaces
the RFs with random weights (still R-Hebb) and Frozen keeps the RFs fixed (R-Hebb off,
readout still learns). The run folders are the same ones build_model_data.py feeds the
GLMM, so the figure and the table show the same runs.

Every box is the SAME decoder: the learned dense softmax-delta readout, on the test set.
Never `test_acc`, which is the PCA+LR evaluator probe in the harness schema and the learned
readout in run_frozen's -- reading one field across both is the 08-25 naming trap.

Style follows plot_risk_coverage.py: project palette (muted rose/slate/sage), no title, no
legend, direct labels. The palette REQUIRES direct labels -- rose and sage separate by only
dE 3.5 under deuteranopia, so identity must never rest on hue alone.

Usage:
    python experiments/RF_article/frozen_supervised/plot_frozen_vs_plastic.py
"""
import argparse, glob, json, os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "experiments", "RF_article", "interp"))
from plot_risk_coverage import PALETTES, THEMES, FS_LABEL, FS_TICK, FS_SERIES, style_axes, pct  # noqa: E402

# Drawn at its printed width (\linewidth, ~5.2 in), so font sizes are true points: NCA
# asks for 8-12 pt lettering. Its own type scale, rather than the shared constants.
F_TITLE, F_TICK = 9, 8.5

RUNS = os.path.join(REPO, "results", "interp", "json", "experiments", "RF_article",
                    "interp", "mnist_family_sweep", "results")
DATASETS = ["mnist", "kmnist", "fmnist", "notmnist"]
# (run folder, arm, datasets), as in build_model_data.py. Random on MNIST/FMNIST/KMNIST is
# the 09-16 rerun with within-group I->E inhibition (9159d743); frozen on those is the 10-27
# run. notMNIST, every arm, is the 11-04 rerun on one fixed 2500-image test set.
NOTMNIST = os.path.join(REPO, "results", "notmnist_fixed_test", "run_20261104_144304", "phase2")
MNIST_FAMILY = ["mnist", "fmnist", "kmnist"]
SOURCES = [
    (os.path.join(RUNS, "run_20260819_112250"), "oriented", MNIST_FAMILY),
    (os.path.join(RUNS, "run_20260916_105832"), "random", MNIST_FAMILY),
    (os.path.join(RUNS, "run_20261027_111346"), "frozen", MNIST_FAMILY),
    (NOTMNIST, "oriented", ["notmnist"]),
    (NOTMNIST, "random", ["notmnist"]),
    (NOTMNIST, "frozen", ["notmnist"]),
]
PRETTY = {"mnist": "MNIST", "fmnist": "FMNIST", "kmnist": "KMNIST",
          "notmnist": "notMNIST"}
FLAT = {"oriented": "RF", "random": "Random", "frozen": "Frozen"}   # condition names as in the article
ORDER = ["frozen", "random", "oriented"]     # weakest-claim first, left to right
N_YTICKS = 5                                 # same tick count in every panel


def learned_readout(path):
    """The learned dense readout's test accuracy -- the article's decoder, in both schemas."""
    try:
        d = json.load(open(path))
    except Exception:
        return None
    for u in d.get("uncertainty", []):
        if u.get("readout") == "learned_readout":
            return float(u["base_acc"])
    return None


def collect():
    """{dataset: {condition: [per-seed accuracies]}}"""
    out = {ds: {c: [] for c in ORDER} for ds in DATASETS}
    for run, arm, datasets in SOURCES:
        for ds in datasets:
            for p in sorted(glob.glob(os.path.join(run, f"{ds}_{arm}_s*", "results.json"))):
                a = learned_readout(p)
                if a is not None:
                    out[ds][arm].append(a)
    return out


def load_draws():
    """GLMM predictive draws for the learned readout, {dataset: {cond: [acc, ...]}}."""
    import csv
    out = {ds: {c: [] for c in ORDER} for ds in DATASETS}
    with open(os.path.join(REPO, "results", "interp", "model", "prediction_draws.csv"),
              newline="") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "2" and r["response"] == "learned" and r["dataset"] in out                     and r["group"] in ORDER:
                out[r["dataset"]][r["group"]].append(float(r["value"]))
    return out


def figure(data, draws, out_path, theme="light", palette="project"):
    """One panel per dataset (2 x 2, black and white), bars on per-dataset y-ranges.

    Bars replaced the boxes on 2026-11-20. Each panel spans its own data range, as the
    boxes did, so bars start at the panel's lower axis edge, not at 0: bar heights compare
    within a panel only. Conditions are named under the bottom row; fill/hatch match the
    Experiment 1 figure.
    """
    T = THEMES[theme]
    FILL = {"frozen": ("#d9d9d9", ""), "random": ("white", "//////"), "oriented": ("none", "")}
    MARK = {"frozen": "o", "random": "o", "oriented": "o"}   # seeds: plain circles; the box fill/hatch carries identity
    SHORT = {"frozen": "frozen", "random": "random", "oriented": "RF"}
    plt.rcParams["hatch.linewidth"] = 0.5
    nds = len(DATASETS)
    # 2 x 2, as the Experiment 1 figure: a single row at print width leaves the panels too narrow.
    fig, axes = plt.subplots(2, 2, figsize=(5.39, 3.9), facecolor=T["surface"])
    axes = axes.ravel()
    # Bars (2026-11-20): bar = mean GLMM-predicted accuracy, whisker = its 95% interval
    # (2.5-97.5th percentile of the predictive draws), circles = the observed seeds. Each
    # panel spans its own data range (author's choice), so bars start at the panel's lower
    # axis edge rather than at 0; the caption says so.
    width = 0.62
    for k, (ax, ds) in enumerate(zip(axes, DATASETS)):
        allv = []
        for cond in ORDER:
            if data[ds][cond] and draws[ds][cond]:
                allv += data[ds][cond] + list(np.percentile(draws[ds][cond], [2.5, 97.5]))
        # Exactly N_YTICKS ticks on whole percents: the smallest step whose N_YTICKS-1
        # intervals cover the data, with the data centred between the end ticks.
        lo_, hi_ = 100 * min(allv), 100 * max(allv)
        step = next(s for s in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20)
                    if (N_YTICKS - 1) * s >= np.ceil(hi_) - np.floor(lo_))
        start = np.floor((lo_ + hi_) / 2 - (N_YTICKS - 1) * step / 2)
        start = min(max(start, np.ceil(hi_) - (N_YTICKS - 1) * step), np.floor(lo_))
        ticks = (start + step * np.arange(N_YTICKS)) / 100
        edge = 0.04 * (ticks[-1] - ticks[0])
        floor = ticks[0] - edge
        for j, cond in enumerate(ORDER):
            vals, pred = data[ds][cond], draws[ds][cond]
            if not vals or not pred:
                continue
            fc, hatch = FILL[cond]
            m = float(np.mean(pred)); lo, hi = np.percentile(pred, [2.5, 97.5])
            ax.bar(j, m - floor, width, bottom=floor, color="white" if fc == "none" else fc,
                   hatch=hatch, edgecolor="black", lw=0.7, zorder=3)
            ax.errorbar(j, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor="black",
                        elinewidth=0.6, capsize=1.5, capthick=0.6, zorder=4)
            # seeds on the bar, spread slightly so coincident values stay visible
            ax.scatter(j + np.linspace(-0.12, 0.12, len(vals)), vals, s=7,
                       marker=MARK[cond], facecolors="white", edgecolors="black",
                       linewidths=0.5, zorder=5, clip_on=False)
        style_axes(ax, T, "", "", fs_label=F_TICK, fs_tick=F_TICK)
        ax.tick_params(length=2.5, width=0.6)
        for sp in ("left", "bottom"): ax.spines[sp].set_linewidth(0.6)
        for gl in ax.get_ygridlines(): gl.set_linewidth(0.4)
        ax.set_yticks(ticks)
        ax.set_ylim(floor, ticks[-1] + edge)
        ax.set_xticks(range(len(ORDER)))
        if k >= 2:   # condition names under the bottom row only, as in the Experiment 1 figure
            ax.set_xticklabels([FLAT[c] for c in ORDER], fontsize=F_TICK)
        else:
            ax.tick_params(axis="x", labelbottom=False)
        ax.set_xlim(-0.6, len(ORDER) - 0.4)   # symmetric, so the title centres on the bars
        ax.yaxis.set_major_formatter(plt.FuncFormatter(pct))
        ax.set_title(PRETTY[ds], fontsize=F_TITLE, color=T["ink"], pad=3)
    for ax in (axes[0], axes[2]):
        ax.set_ylabel("predicted accuracy", fontsize=F_TITLE, color=T["ink"], labelpad=4)
    fig.tight_layout(h_pad=1.2, w_pad=2.0)
    for ext in ("png", "pdf"):   # _BW is the name the article includes
        for path in (out_path, out_path + "_BW"):
            fig.savefig(f"{path}.{ext}", dpi=200, facecolor=T["surface"],
                        bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return out_path + ".png"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "results", "figures",
                                                  "frozen_vs_plastic"))
    ap.add_argument("--theme", default="light", choices=tuple(THEMES))
    ap.add_argument("--palette", default="project", choices=tuple(PALETTES))
    a = ap.parse_args()

    data = collect()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    print(f"{'dataset':<10} " + " ".join(f"{FLAT[c]:>22}" for c in ORDER))
    for ds in DATASETS:
        cells = []
        for c in ORDER:
            v = data[ds][c]
            cells.append(f"{np.mean(v):.4f} +-{np.std(v, ddof=1):.4f} ({len(v)})"
                         if len(v) > 1 else "--")
        print(f"{ds:<10} " + " ".join(f"{c:>22}" for c in cells))
    p = figure(data, load_draws(), a.out, a.theme, a.palette)
    print(f"\n[plot] wrote {p} (+ .pdf)")


if __name__ == "__main__":
    main()
