"""
LaTeX tables for the Results section, generated from the fitted models.

Every number here is read from the beta-binomial fit outputs or the run JSON -- none is
transcribed, so a regenerated table cannot silently disagree with the model.

Sources:
    results/interp/model/prediction_draws.csv   2000 posterior draws per (cell, dataset),
                                                from fit_model.R -- used for phase-1
                                                contrasts, which need draws rather than
                                                marginal predictions to get an interval
                                                on a DIFFERENCE.
    results/interp/model/contrasts.csv          phase-2 oriented-random, already computed
                                                by contrasts.R (one shared dispersion)
    <phase2 runs>/results.json                  selective-prediction coverage, per seed

Tables written to results/tables/:
    tab_phase1.tex           every single change against the base configuration,
                             the RF-vs-random contrast included as its own row
    tab_phase2_prior.tex     oriented vs random under R-STDP, both decoders
    tab_selective.tex        coverage attainable at three accuracy targets

Usage:
    python experiments/RF_article/make_tables.py
"""
import collections, csv, glob, json, os

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = os.path.join(REPO, "results", "interp", "model")
PHASE2 = os.path.join(REPO, "results", "interp", "json", "experiments", "RF_article",
                      "interp", "mnist_family_sweep", "results", "run_20260819_112250")
# notMNIST comes from the 11-04 rerun on one fixed 2500-image test set.
NOTMNIST2 = os.path.join(REPO, "results", "notmnist_fixed_test", "run_20261104_144304", "phase2")


def plastic_rf_runs():
    """results.json of every RF (oriented, R-Hebb) seed, notMNIST from the rerun."""
    return ([f for f in glob.glob(os.path.join(PHASE2, "*_oriented_s*", "results.json"))
             if "notmnist_" not in f]
            + glob.glob(os.path.join(NOTMNIST2, "notmnist_oriented_s*", "results.json")))


OUT =os.path.join(REPO, "results", "tables")
DS = ["mnist", "fmnist", "kmnist", "notmnist"]
PRETTY = {"mnist": "MNIST", "fmnist": "FMNIST", "kmnist": "KMNIST",
          "notmnist": "notMNIST", "svhn": "SVHN"}
# Base/+/- names as in the Methods and the phase-1 figure: signed labels add or remove a
# component, unsigned ones replace it.
COND = {"base_ori": "Baseline", "triplet": "Triplet", "vogels": "$+$iSTDP",
        "frozen": "Frozen", "ee_off": "$-$Recurrence",
        "ie_off": "$-$Inhibition", "base_rnd": "Random"}


def load_draws():
    D = collections.defaultdict(list)
    with open(os.path.join(MODEL, "prediction_draws.csv")) as f:
        for x in csv.DictReader(f):
            D[(x["phase"], x["response"], x["dataset"], x["group"])].append(float(x["value"]))
    return {k: np.asarray(v) for k, v in D.items()}


def contrast(D, a, b, ds, phase="1", resp="probe"):
    """Posterior mean, 95% interval, and two-sided tail probability for a - b, in pp.

    Computed on the DRAWS, not by differencing two marginal predictions with their own
    intervals: the two cells share fixed-effect uncertainty, so differencing the intervals
    would overstate the width of the difference.
    """
    ka, kb = (phase, resp, ds, a), (phase, resp, ds, b)
    if ka not in D or kb not in D:
        return None
    d = D[ka] - D[kb]
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return 100 * d.mean(), 100 * np.percentile(d, 2.5), 100 * np.percentile(d, 97.5), p


def stars(p):
    """Significance marker as a math-mode superscript, WITHOUT its own $ delimiters.

    Callers embed it inside an existing $...$; returning "$^{***}$" would close and
    immediately reopen math mode, which typesets as "$-2.19$$^{***}$" and shifts the
    baseline.
    """
    return "^{***}" if p < .001 else "^{**}" if p < .01 else "^{*}" if p < .05 else ""


def fmt(c):
    if c is None:
        return "--"
    m, lo, hi, p = c
    return f"${m:+.2f}{stars(p)}$ & $[{lo:+.2f},\\, {hi:+.2f}]$"


def write(name, body):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write(body)
    print(f"  wrote {p}")


# ------------------------------------------------------- table 1 (phase 1, merged)

# Single changes from the base configuration (trace-STDP, E->E recurrence, I->E inhibition,
# oriented prior, plastic weights), which is the GLMM's reference level. Every other cell
# differs from base in exactly one thing, so with base as the reference the prior contrast
# (base_rnd) sits in the same block as the mechanism ablations instead of needing its own.
# Grouped as in the phase-1 figure: learning rule, connectivity, prior.
GROUPS = [("learning rule", ["triplet", "vogels", "frozen"]),
          ("connectivity", ["ee_off", "ie_off"]),
          ("prior", ["base_rnd"])]
LADDER = [c for _, cs in GROUPS for c in cs]


def tab_phase1(D):
    """One phase-1 table: each single change against the base configuration.

    The reference used to be frozen weights, which put the receptive-field contrast in a
    second block (its reference was random connectivity). Against base, that contrast is
    just the random-initialization row, with its sign flipped.
    """
    rows = []
    for name, conds in GROUPS:
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{name}}}}} \\\\")
        for cond in conds:
            cells = [f"${c[0]:+.2f}{stars(c[3])}$" if (c := contrast(D, cond, "base_ori", ds))
                     else "--" for ds in DS]
            rows.append(f"{COND[cond]} & " + " & ".join(cells) + " \\\\")
    header = " & ".join(PRETTY[d] for d in DS)
    # RAW f-string: in a normal one "\begin" is a backspace and "\toprule" a tab, which
    # silently emits control characters into the .tex instead of LaTeX commands.
    return rf"""\begin{{table}}[t]
\centering
\caption{{Unsupervised model, in percentage points of accuracy on the linear probe,
against \textit{{Baseline}}: oriented receptive fields under trace-STDP, with recurrent excitation
and fixed lateral inhibition. Every row changes one thing from Baseline, so a positive
entry means that change improves on it. Entries without a marker have intervals spanning
zero.}}
\label{{tab:phase1}}
\begin{{tabular}}{{lrrrr}}
\toprule
& {header} \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}

\footnotesize $^{{*}}p<0.05$, $^{{**}}p<0.01$, $^{{***}}p<0.001$.
\end{{table}}
"""


# ---------------------------------------------------------------- table 3

def tab_phase2_prior():
    with open(os.path.join(MODEL, "contrasts.csv")) as f:
        rows = list(csv.DictReader(f))
    # contrasts.csv also holds oriented - frozen; this table is the receptive-field contrast.
    rows = [r for r in rows if r.get("contrast", "oriented - random") == "oriented - random"]
    by = {(r["response"], r["dataset"]): r for r in rows}
    out = []
    for ds in DS:
        cells = []
        for resp in ("learned", "probe"):
            r = by.get((resp, ds))
            if r is None:
                cells.append("-- & --")
                continue
            m, lo, hi, p = (100 * float(r["est"]), 100 * float(r["lo"]),
                            100 * float(r["hi"]), float(r["p"]))
            cells.append(f"${m:+.2f}{stars(p)}$ & $[{lo:+.2f},\\, {hi:+.2f}]$")
        out.append(f"{PRETTY[ds]} & " + " & ".join(cells) + " \\\\")
    disp = sorted({r["disp"] for r in rows if r["response"] == "learned"})
    return f"""\\begin{{table}}[t]
\\centering
\\caption{{Oriented receptive fields against random initialization under R-STDP, by
decoder. The learned readout is the network's own decoder; the linear probe is an
external control fitted on the same features. The two agree in sign on every dataset but
not in magnitude, so any statement of this contrast has to name its decoder. Both models
share one dispersion $\\phi$ across datasets; for the probe the seed variance is not
identifiable, so that model omits the seed intercept.}}
\\label{{tab:phase2_prior}}
\\begin{{tabular}}{{lrrrr}}
\\toprule
& \\multicolumn{{2}}{{c}}{{Learned readout}} & \\multicolumn{{2}}{{c}}{{Linear probe}} \\\\
\\cmidrule(lr){{2-3}} \\cmidrule(lr){{4-5}}
Dataset & $\\Delta$ (pp) & $95\\%$ CI & $\\Delta$ (pp) & $95\\%$ CI \\\\
\\midrule
{chr(10).join(out)}
\\bottomrule
\\end{{tabular}}

\\footnotesize $^{{*}}p<0.05$, $^{{**}}p<0.01$, $^{{***}}p<0.001$.
\\end{{table}}
"""


# ---------------------------------------------------------------- table 4

def tab_selective():
    """Appendix table: selective prediction with the RF learned readout.

    Every cell is mean +- SD over the five seeds, the usual ML convention. Accuracies and
    coverages are percentages; AUROC is a probability, so it keeps its decimal form with no
    leading zero.
    """
    vals = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in plastic_rf_runs():
        d = json.load(open(f))
        ds = d["config"]["dataset"]
        for u in d.get("uncertainty", []):
            if u["readout"] != "learned_readout":
                continue
            v = vals[ds]
            v["acc"].append(100 * u["base_acc"])
            for s in u["statistics"]:
                if s["statistic"] == "entropy":
                    v["auroc"].append(s["auroc"])
                    v["acc90"].append(100 * float(s["acc_at_cov"]["0.90"]))
                    for t in ("0.95", "0.98", "0.99"):
                        v[t].append(100 * float(s["cov_at_acc"][t]))

    def pct(x):
        return f"${np.mean(x):.1f} \\pm {np.std(x, ddof=1):.1f}$"

    def prob(x):
        return f"${np.mean(x):.3f} \\pm {np.std(x, ddof=1):.3f}$".replace("0.", ".")

    rows = []
    for ds in DS:
        if ds not in vals:
            continue
        v = vals[ds]
        rows.append(f"{PRETTY[ds]} & {pct(v['acc'])} & {pct(v['acc90'])} & {prob(v['auroc'])} & "
                    f"{pct(v['0.95'])} & {pct(v['0.98'])} & {pct(v['0.99'])} \\\\")
    return f"""\\begin{{table}}[t]
\\centering
\\small
\\caption{{Selective prediction with the learned readout of \\textit{{RF}}, abstaining on
high predictive entropy.}}
\\label{{tab:selective}}
\\begin{{tabular}}{{lrrrrrr}}
\\toprule
& \\multicolumn{{2}}{{c}}{{Accuracy (\\%)}} & & \\multicolumn{{3}}{{c}}{{Coverage (\\%) at target accuracy}} \\\\
\\cmidrule(lr){{2-3}}\\cmidrule(lr){{5-7}}
Dataset & Full test set & At $90\\%$ coverage & AUROC & $95\\%$ & $98\\%$ & $99\\%$ \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}

\\vspace{{4pt}}
\\begin{{minipage}}{{\\linewidth}}
\\footnotesize \\textit{{Note.}} Values are means $\\pm$ standard deviations over five seeds.
Accuracy is on the full test set. AUROC is the probability that a randomly
chosen incorrect prediction has higher predictive entropy than a randomly chosen correct one.
Accuracy at $90\\%$ coverage is the accuracy on the $90\\%$ of test items with the lowest
entropy. Coverage at a target is the largest fraction of the test set that can be answered
while the accuracy on the answered items stays at or above that target.
\\end{{minipage}}
\\end{{table}}
"""


# ---------------------------------------------------------------- model selection

def tab_model_selection():
    """Appendix table: BIC of every candidate GLMM, from dataset_fixed_vs_random.csv.

    Rows: how dataset enters the mean; columns: response family x experiment. The model the
    article uses (beta-binomial, one shared phi, dataset fixed and crossed with condition) is
    marked with a dagger; the lowest BIC within each experiment is bold. A fit that cannot be
    estimated (phi -> infinity on some dataset, non-positive-definite Hessian) prints n.e.
    """
    with open(os.path.join(MODEL, "dataset_fixed_vs_random.csv")) as f:
        rows = list(csv.DictReader(f))
    fams = ["betabin, shared phi", "betabin, phi per dataset", "binomial"]
    mods = [("fixed: cond * dataset", "Fixed: configuration $\\times$ dataset"),
            ("random A: cond + (1|dataset)", "Random: $(1 \\mid \\text{dataset})$"),
            ("random B: A + (1|cond:dataset)",
             "Random: $+ (1 \\mid \\text{configuration}{:}\\text{dataset})$")]
    exps = sorted({r["experiment"] for r in rows})
    bic = {(r["experiment"], r["family"], r["model"]):
           (float(r["BIC"]) if r["BIC"] not in ("", "NA") else None) for r in rows}
    best = {e: min(v for (ee, _, _), v in bic.items() if ee == e and v is not None)
            for e in exps}
    nruns = {e: None for e in exps}

    def cell(e, fam, mod):
        v = bic[(e, fam, mod)]
        if v is None:
            return "n.e."
        s = f"{v:.1f}"
        if v == best[e]:
            s = f"\\textbf{{{s}}}"
        if fam == fams[0] and mod == mods[0][0]:
            s += "$^{\\dagger}$"
        return s

    body = []
    for mod, lab in mods:
        body.append(lab + " & " + " & ".join(cell(e, fam, mod) for e in exps for fam in fams)
                    + " \\\\")
    return f"""\\begin{{table}}[H]
\\centering
\\small
\\caption{{Bayesian information criterion (BIC; lower is better) of the candidate GLMMs.
Rows give how dataset enters the linear predictor, columns the response distribution, for
each experiment. All models include a per-seed random intercept, dropped where its variance
is estimated at zero.}}
\\label{{tab:model_selection}}
\\begin{{tabular}}{{lrrrrrr}}
\\toprule
& \\multicolumn{{3}}{{c}}{{Experiment 1 (140 runs)}} & \\multicolumn{{3}}{{c}}{{Experiment 2 (60 runs)}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(lr){{5-7}}
& \\multicolumn{{2}}{{c}}{{Beta-binomial}} & & \\multicolumn{{2}}{{c}}{{Beta-binomial}} & \\\\
\\cmidrule(lr){{2-3}}\\cmidrule(lr){{5-6}}
Dataset term & shared $\\phi$ & $\\phi$ per dataset & Binomial & shared $\\phi$ & $\\phi$ per dataset & Binomial \\\\
\\midrule
{chr(10).join(body)}
\\bottomrule
\\end{{tabular}}

\\vspace{{4pt}}
\\begin{{minipage}}{{\\linewidth}}
\\footnotesize \\textit{{Note.}} $^{{\\dagger}}$The model reported in the main text. Bold marks the
lowest BIC within each experiment. n.e.: not estimable, because the dispersion of at least one
dataset diverges ($\\hat{{\\phi}} \\to \\infty$, a seed-to-seed spread within binomial sampling
noise), which leaves the likelihood flat in that direction. BIC values are comparable only
within an experiment.
\\end{{minipage}}
\\end{{table}}
"""


def main():
    D = load_draws()
    write("tab_phase1.tex", tab_phase1(D))
    write("tab_phase2_prior.tex", tab_phase2_prior())
    write("tab_selective.tex", tab_selective())
    write("tab_model_selection.tex", tab_model_selection())

    # console echo, so the numbers can be checked against the manuscript at a glance
    print("\n--- phase 1: RF - random (trace-STDP) ---")
    for ds in DS:
        c = contrast(D, "base_ori", "base_rnd", ds)
        print(f"  {PRETTY[ds]:<9} {c[0]:+6.2f} pp [{c[1]:+6.2f},{c[2]:+6.2f}] p={c[3]:.4f}")
    print("\n--- phase 1: best plastic - frozen ---")
    plastic = ["base_ori"] + [c for c in LADDER if c not in ("frozen", "base_rnd")]
    for ds in DS:
        best = max(plastic, key=lambda c: D[("1", "probe", ds, c)].mean())
        c = contrast(D, best, "frozen", ds)
        print(f"  {PRETTY[ds]:<9} {best:<9} {c[0]:+6.2f} pp "
              f"[{c[1]:+6.2f},{c[2]:+6.2f}] p={c[3]:.4f}")


if __name__ == "__main__":
    main()
