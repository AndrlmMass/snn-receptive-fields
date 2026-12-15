# Receptive fields in spiking neural networks

Code and per-run outputs for the article *Biological Realism in Spiking Neural Networks:
Receptive Fields, Reward-Modulated Plasticity, and Prediction Reliability* by Andreas Massey,
Domantas Sakalys, Torbjørn Vefferstad Ness, Gaute Einevoll and Aliaksandr Hubin.

## Overview

The `neurosnn` package simulates a rate-coded spiking neural network (excitatory and
inhibitory populations; CPU, numba-compiled) whose input-to-excitatory weights start either
as oriented, elongated receptive fields (RFs) or as random connectivity. On MNIST, FMNIST,
KMNIST and notMNIST (28x28 grayscale) the article compares an **unsupervised model**
(Experiment 1: recurrent network with trace-STDP, ablated one component at a time, scored by
an L1 logistic-regression probe fitted on 5000 training features) and a **supervised model**
(Experiment 2: reward-modulated Hebbian plasticity, R-Hebb, `--rule reward` in the code, with
a learned softmax readout; arms RF, Random, and Frozen = RFs with R-Hebb off). Experiment 3
analyses prediction reliability: selective prediction (risk-coverage) and rejection of
out-of-distribution (OOD) input by an MNIST-trained network probed with KMNIST, notMNIST and
FMNIST, against a pixel-space baseline without a network. Accuracies are analysed with
beta-binomial GLMMs in R.

## Repository layout

```
neurosnn/                       the SNN library (neurons, synapses, learning rules, data)
experiments/RF_article/
  precache_datasets.py          downloads all datasets once (run before any array job)
  interp/interp_harness.py      trains and evaluates one configuration (all experiments)
  interp/phase1_ablation/       Experiment 1 drivers (SLURM + local)
  interp/mnist_family_sweep/    Experiment 2 drivers (SLURM, SLURM frozen arm, local)
  interp/notmnist_fixed_test/   notMNIST reruns (Exp. 1 and 2) and the OOD networks (Exp. 3)
  interp/*.py                   analysis and figure scripts
  frozen_supervised/            Figure 7 script
  make_tables.py, plot_dataset_samples.py
results/                        run outputs (see "Included results"), GLMM input and R
                                scripts (interp/model/), the article's figures/ and tables/
```

In the code, `phase1` = Experiment 1 and `phase2` = Experiment 2. Condition labels map to
the article as follows. Experiment 1: `base_ori` Baseline, `base_rnd` Random, `triplet`
Triplet, `frozen` Frozen, `ee_off` -Recurrence, `ie_off` -Inhibition, `vogels` +iSTDP.
Experiment 2: `oriented` RF, `random` Random, `frozen` Frozen.

## Installation

```
conda env create -f environment.yml        # Linux x86-64, exact versions, Python 3.12
conda activate snn-rf
pip install -e .
```

`pyproject.toml` lists the same dependencies with lower bounds (`deeplake` must stay on
3.x). The shell drivers activate an environment named `noise_env`; to use them unchanged,
create it under that name (`-n noise_env`). The local drivers source
`$HOME/anaconda3/etc/profile.d/conda.sh` (override with `CONDA_SH=...`).
R requirements (statistics only): R >= 4.3 with the packages `glmmTMB` and `MASS`.

## Data

Datasets are downloaded at run time into `data/` (relative to the repository root).
MNIST, FashionMNIST and KMNIST come from `torchvision.datasets` (cached in
`data/torchvision/`). notMNIST is loaded with `deeplake.load("hub://activeloop/not-mnist-small")`,
or from a non-empty local copy at `data/datasets/notmnist_dl` (path overridable with the
environment variable `NOTMNIST_LOCAL`) when one exists, so compute nodes need no network.
notMNIST has no canonical split: its 18 724 images are merged and a 2500-image test set is
carved with a fixed seed (`MERGED_TEST_SEED` in `neurosnn/_data/get_data.py`), identical for
every run seed. `python experiments/RF_article/precache_datasets.py` fetches everything
once (also SVHN, which the drivers support but the article does not use) and makes the
local notMNIST copy; run it before submitting array jobs.

## Reproducing the article

Run every command from the repository root. Each run writes `results.json` to its output
folder; completed runs are skipped on resubmission. SLURM tasks request 4 CPUs, 32 GB and up
to 24 h; every run trains for 3 epochs, seeds 0-4.

**Experiment 1 (unsupervised ablation).** 7 conditions, recurrent non-grouped network,
trace-STDP baseline (`--rule trace --ee --peak-ie -2`), splits 59 000 / 1000 / 10 000
(train / validation / test; notMNIST 15 000 / 1000 / 2500), `--probe-fit-all 5000`.

```
mkdir -p experiments/RF_article/interp/phase1_ablation/results/slurm_logs
sbatch --array=0-104 experiments/RF_article/interp/phase1_ablation/run_slurm.sh   # MNIST, FMNIST, KMNIST
DATASETS="mnist fmnist kmnist" experiments/RF_article/interp/phase1_ablation/run_local.sh  # without SLURM
mkdir -p results/notmnist_fixed_test/slurm_logs
sbatch --array=0-34 experiments/RF_article/interp/notmnist_fixed_test/run_slurm.sh        # notMNIST
```

The full arrays of `phase1_ablation/` and `mnist_family_sweep/` also contain notMNIST and
SVHN cells; the article does not use them (its notMNIST cells come from the fixed-test-set
rerun in `notmnist_fixed_test/`).

**Experiment 2 (supervised R-Hebb: RF, Random, Frozen).** Grouped, tiled network with the
dense softmax readout (`--rule reward --grouped --group-layout block --tiled --dense-readout
--readout-lr 0.1 --reward-lr 5e-6 --peak-ei 50 --rf-length 3.0 --rf-thickness 1.2
--center-margin 4.0`); Frozen is the same run with `--reward-lr 0`.

```
mkdir -p experiments/RF_article/interp/mnist_family_sweep/results/slurm_logs
sbatch --array=0-29 experiments/RF_article/interp/mnist_family_sweep/run_slurm.sh         # RF, Random
sbatch --array=0-14 experiments/RF_article/interp/mnist_family_sweep/run_slurm_frozen.sh  # Frozen
sbatch --array=35-49 experiments/RF_article/interp/notmnist_fixed_test/run_slurm.sh       # notMNIST, 3 arms
DATASETS="mnist fmnist kmnist" experiments/RF_article/interp/mnist_family_sweep/run_local.sh  # RF, Random without SLURM
```

**Experiment 3 (OOD).** Tasks 50-54 train the RF model on MNIST (55 000 / 5000 / 10 000) with
`--ood-dataset kmnist --ood-dataset notmnist --ood-dataset fmnist --ood-all 10000
--save-weights`. Then, per seed directory:

```
sbatch --array=50-54 experiments/RF_article/interp/notmnist_fixed_test/run_slurm.sh
for s in 0 1 2 3 4; do
  R=results/notmnist_fixed_test/run_20261104_144304/ood/mnist_ood_s$s
  python experiments/RF_article/interp/ood.py --run $R                       # -> $R/ood.json
  KMP_DUPLICATE_LIB_OK=TRUE python experiments/RF_article/interp/input_density.py \
      --run $R --dataset mnist --ood kmnist --ood notmnist --ood fmnist      # -> $R/input_density.json
done
python experiments/RF_article/interp/ood_summary.py      # -> results/interp/model/ood_summary.csv
```

**Statistics.**

```
python experiments/RF_article/interp/build_model_data.py   # -> results/interp/model/model_data.csv
Rscript results/interp/model/fit_model.R                   # -> predictions.csv
Rscript results/interp/model/plot_predictions.R            # -> prediction_draws.csv
Rscript results/interp/model/tables.R                      # -> results/tables/tab_glmm_phase{1,2}.tex
Rscript results/interp/model/contrasts.R                   # -> contrasts.csv (Experiment 2)
Rscript results/interp/model/phase1_contrasts.R            # -> phase1_contrasts.csv (Experiment 1)
Rscript results/interp/model/dataset_fixed_vs_random.R     # -> dataset_fixed_vs_random.csv (appendix)
Rscript results/interp/model/seed_fixed_vs_random.R        # -> seed_fixed_vs_random.csv (appendix)
python experiments/RF_article/make_tables.py               # -> results/tables/
```

`make_tables.py` reads `prediction_draws.csv`, `contrasts.csv`, `dataset_fixed_vs_random.csv`
and the Experiment 2 run JSONs, so it runs last. Fig. 6 and Fig. 7 read `prediction_draws.csv`.

**Figures and tables.** Figures 1-5 are diagrams drawn in the manuscript (no code).

| Article item | Script | Output |
|---|---|---|
| Fig. 6 | `experiments/RF_article/interp/plot_phase1_predicted.py` | `results/figures/fig_phase1_predicted_BW.pdf` |
| Fig. 7 | `experiments/RF_article/frozen_supervised/plot_frozen_vs_plastic.py` | `results/figures/frozen_vs_plastic_BW.pdf` |
| Fig. 8 | `experiments/RF_article/interp/plot_risk_coverage_datasets.py` | `results/figures/coverage_datasets_accuracy_BW.pdf` |
| Fig. 9 | `experiments/RF_article/interp/plot_ood_auroc.py` | `results/figures/ood_auroc_BW.pdf` |
| Appendix, dataset samples | `experiments/RF_article/plot_dataset_samples.py` | `results/figures/dataset_samples.pdf` |
| GLMM tables | `results/interp/model/tables.R` | `results/tables/tab_glmm_phase1.tex`, `tab_glmm_phase2.tex` |
| Selective prediction, model selection | `experiments/RF_article/make_tables.py` | `results/tables/tab_selective.tex`, `tab_model_selection.tex` |
| Hyperparameters | hand-written; mirrors the drivers' flags | `results/tables/tab_hyperparameters.tex` |

Each figure script runs with its default arguments (`python <script>`) and also writes a
PNG copy (some also an un-suffixed duplicate of the `_BW` file). `plot_dataset_samples.py`
needs the datasets in `data/`.

## Included results

`results/` ships the per-run outputs every figure and table is computed from, so all of them
can be regenerated without retraining:

- Experiment 2, MNIST/FMNIST/KMNIST: `results.json` of every run under
  `results/interp/json/experiments/RF_article/interp/mnist_family_sweep/results/`
  (`run_20260819_112250` RF, `run_20260916_105832` Random, `run_20261027_111346` Frozen).
- notMNIST (both experiments) and the OOD networks, with their `uncertainty_features.npz`,
  weights, `ood.json` and `input_density.json`: `results/notmnist_fixed_test/run_20261104_144304/`.
- The GLMM input `model_data.csv` and every CSV the R scripts write.

The run-folder names are the IDs of the original runs and are hard-coded in the analysis
scripts. New submissions get a new ID from the SLURM submit time (`run_YYYYMMDD_HHMMSS`; the
local drivers use `run_local_<time>`, and `RUN_ID=...` overrides both), so point the
scripts at the new folders.

## Known limitations

- Experiment 1's MNIST/FMNIST/KMNIST per-run outputs are not included. Their accuracies
  (105 linear-probe rows, n = 10 000 test images each) enter the analysis only through
  `results/interp/model/model_data.csv`: `build_model_data.py` reads the existing file and
  carries those rows over unchanged, rebuilding only the notMNIST Experiment 1 rows and all
  Experiment 2 rows from run folders. Deleting `model_data.csv` therefore breaks the
  rebuild, and results of a new Experiment 1 run must be added to the CSV separately.
- The SLURM drivers run inside a Singularity image `noise_env.sif` in the repository root
  (built from `environment.yml`, environment `noise_env`) and contain the placeholder
  `#SBATCH --partition=<your-partition>`, which must be set for your cluster.
- The Experiment 1 and 2 drivers write to
  `experiments/RF_article/interp/<sweep>/results/<RUN_ID>/`, while the analysis reads the
  mirrored path `results/interp/json/experiments/RF_article/interp/<sweep>/results/<RUN_ID>/`;
  copy finished runs there. The notMNIST/OOD driver writes to
  `results/notmnist_fixed_test/<RUN_ID>/` directly; it has no local (non-SLURM) twin, but
  its per-task harness command can be run by hand.
- `environment.yml` is Linux-specific (conda build strings, CUDA wheels pulled in by
  `torch`); the code itself runs on CPU.

## Citation

```bibtex
@misc{massey_biological_2026,
  title  = {Biological Realism in Spiking Neural Networks: Receptive Fields, Reward-Modulated Plasticity, and Prediction Reliability},
  author = {Massey, Andreas and Sakalys, Domantas and Ness, Torbj{\o}rn Vefferstad and Einevoll, Gaute and Hubin, Aliaksandr},
  year   = {2026},
  url    = {https://github.com/AndrlmMass/snn-receptive-fields}
}
```

## Licence

GPL-3.0; see `LICENSE`.
