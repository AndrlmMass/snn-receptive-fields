"""Build results/interp/model/model_data.csv, the input to every GLMM in results/interp/model.

One row per (phase, dataset, cond, seed, response): k correct out of n test images.

Phase 2 (supervised, R-Hebb) is rebuilt from the run folders below. Each response is read
from the run's `uncertainty` block, k = round(base_acc * n_test):
    learned  <- learned_readout   (the network's own decoder)
    probe    <- linear_probe      (external L1-LR probe on the same features)
    pool     <- pool              (class-pool vote)
cond is the arm: oriented (RF: oriented RFs under R-Hebb, the GLMM reference), random
(random connectivity under R-Hebb) or frozen (oriented RFs, R-Hebb off, readout only).

Phase 1 (unsupervised): MNIST/FMNIST/KMNIST rows are carried over unchanged from the existing
file (their run, phase1_ablation/results/run_20260819_112254, is only on the cluster).
notMNIST rows are rebuilt from the fixed-test-set rerun, response = linear probe
(`test_lin_acc`, scored on the 2500 notMNIST test images).

notMNIST, both phases: results/notmnist_fixed_test/run_20261104_144304. Before 2026-11-04
notMNIST's test set was re-drawn per seed; this rerun scores every seed on one fixed
2500-image test set (MERGED_TEST_SEED in neurosnn/_data/get_data.py).

Usage (from the repo root):
    python experiments/RF_article/interp/build_model_data.py
"""
import csv, json, os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RUNS = os.path.join(REPO, "results", "interp", "json", "experiments", "RF_article", "interp",
                    "mnist_family_sweep", "results")
NOTMNIST = os.path.join(REPO, "results", "notmnist_fixed_test", "run_20261104_144304")
OUT = os.path.join(REPO, "results", "interp", "model", "model_data.csv")
DS = ["mnist", "fmnist", "kmnist", "notmnist"]
MNIST_FAMILY = ["mnist", "fmnist", "kmnist"]
SEEDS = range(5)
# (run folder, arm, datasets). Random on MNIST/FMNIST/KMNIST is the 09-16 rerun with the
# grouped-inhibition fix (commit 9159d743); frozen is the 10-27 run. notMNIST, all arms, is
# the 11-04 fixed-test-set rerun.
SOURCES = [
    (os.path.join(RUNS, "run_20260819_112250"), "oriented", MNIST_FAMILY),
    (os.path.join(RUNS, "run_20260916_105832"), "random", MNIST_FAMILY),
    (os.path.join(RUNS, "run_20261027_111346"), "frozen", MNIST_FAMILY),
    (os.path.join(NOTMNIST, "phase2"), "oriented", ["notmnist"]),
    (os.path.join(NOTMNIST, "phase2"), "random", ["notmnist"]),
    (os.path.join(NOTMNIST, "phase2"), "frozen", ["notmnist"]),
]
RESPONSES = {"learned": "learned_readout", "probe": "linear_probe", "pool": "pool"}
FIELDS = ["phase", "dataset", "cond", "seed", "prior", "rule", "response", "k", "n", "acc"]
# Phase 1 conditions -> (prior, rule), as in phase1_ablation/run_slurm.sh.
PHASE1_CONDS = {"base_ori": ("oriented", "trace"), "base_rnd": ("random", "trace"),
                "triplet": ("oriented", "triplet"), "frozen": ("oriented", "frozen"),
                "ee_off": ("oriented", "trace"), "ie_off": ("oriented", "trace"),
                "vogels": ("oriented", "trace")}
PHASE1_N_TEST = 2500


def phase2_rows():
    rows = []
    for run, arm, datasets in SOURCES:
        for ds in datasets:
            for s in SEEDS:
                path = os.path.join(run, f"{ds}_{arm}_s{s}", "results.json")
                with open(path) as f:
                    unc = {u["readout"]: u for u in json.load(f)["uncertainty"]}
                for resp, key in RESPONSES.items():
                    n = int(unc[key]["n_test"])
                    k = int(round(unc[key]["base_acc"] * n))
                    rows.append({"phase": 2, "dataset": ds, "cond": arm, "seed": s,
                                 "prior": "random" if arm == "random" else "oriented",
                                 "rule": "none" if arm == "frozen" else "reward",
                                 "response": resp, "k": k, "n": n, "acc": round(k / n, 6)})
    return rows


def phase1_notmnist_rows():
    rows = []
    for cond, (prior, rule) in PHASE1_CONDS.items():
        for s in SEEDS:
            path = os.path.join(NOTMNIST, "phase1", f"notmnist_{cond}_s{s}", "results.json")
            with open(path) as f:
                acc = json.load(f)["test_lin_acc"]
            n = PHASE1_N_TEST
            k = int(round(acc * n))
            rows.append({"phase": 1, "dataset": "notmnist", "cond": cond, "seed": s,
                         "prior": prior, "rule": rule, "response": "probe",
                         "k": k, "n": n, "acc": round(k / n, 6)})
    return rows


def main():
    with open(OUT, newline="") as f:
        phase1 = [r for r in csv.DictReader(f)
                  if r["phase"] == "1" and r["dataset"] != "notmnist"]
    p1_new = phase1_notmnist_rows()
    rows = phase1 + p1_new + phase2_rows()
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}: {len(phase1)} phase-1 rows carried over, {len(p1_new)} phase-1 "
          f"notMNIST rows rebuilt, {len(rows) - len(phase1) - len(p1_new)} phase-2 rows")


if __name__ == "__main__":
    main()
