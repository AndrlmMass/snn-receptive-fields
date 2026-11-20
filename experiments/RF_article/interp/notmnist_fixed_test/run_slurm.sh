#!/bin/bash
# notMNIST RERUN WITH A FIXED TEST SET (2026-11-04).
#
# Until now notMNIST's merged pool was shuffled by the run seed, so each seed was scored
# on its own test images (and trained on other seeds' test images). get_data.py now carves
# the 2500-image test set with a fixed seed (MERGED_TEST_SEED) and draws only train/val per
# seed, so notMNIST matches the MNIST family and the seed random effect is meaningful.
# This array reruns every notMNIST cell the article uses, with the original settings:
#
#   tasks  0-34  PHASE 1 (unsupervised ablation, = phase1_ablation/run_slurm.sh)
#                7 conditions x 5 seeds:  cond = task // 5,  seed = task % 5
#                0 base_ori 1 base_rnd 2 triplet 3 frozen 4 ee_off 5 ie_off 6 vogels
#   tasks 35-49  PHASE 2 (supervised R-Hebb, = mnist_family_sweep/run_slurm.sh and
#                run_slurm_frozen.sh)   3 arms x 5 seeds: oriented, random, frozen
#   tasks 50-54  OOD (MNIST-trained RF, probed with kmnist/notmnist/fmnist;
#                = results/ood_mnist/run_20261027_143316). MNIST's own split is unchanged;
#                these are rerun because the notMNIST probe images changed and the harness
#                cannot reload saved weights.
#
# Results go to results/notmnist_fixed_test/<RUN_ID>/{phase1,phase2,ood}/<TAG>/
# (folder layout inside each matches the old runs, so the build scripts only need new paths).
#
# Submit from PROJECT_ROOT:
#   mkdir -p results/notmnist_fixed_test/slurm_logs
#   sbatch experiments/RF_article/interp/notmnist_fixed_test/run_slurm.sh
# Resubmitting with the same RUN_ID skips cells whose results.json is complete:
#   RUN_ID=run_YYYYMMDD_HHMMSS sbatch --export=ALL,RUN_ID ... run_slurm.sh

#SBATCH --job-name=notmnist_fixed
#SBATCH --array=0-54
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --partition=<your-partition>   # set for your cluster
#SBATCH --output=results/notmnist_fixed_test/slurm_logs/%A_%a.out
#SBATCH --error=results/notmnist_fixed_test/slurm_logs/%A_%a.out

set -uo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"   # repository root; submit from there
cd "${PROJECT_ROOT}"

TASK_ID=${SLURM_ARRAY_TASK_ID}
SEED=$(( TASK_ID % 5 ))

# ---- decode task -> phase / tag / harness flags ------------------------------
# notMNIST split: 18724 merged -> 15k train / 1k val / 2500 test (test fixed across seeds).
TRAIN_ALL=15000; VAL_ALL=1000; TEST_ALL=2500
PHASE2_FLAGS=(--rule reward --grouped --group-layout block --tiled
              --dense-readout --readout-lr 0.1 --peak-ei 50
              --rf-length 3.0 --rf-thickness 1.2 --center-margin 4.0)

if [ "${TASK_ID}" -lt 35 ]; then
    PHASE=phase1; DATASET=notmnist
    case $(( TASK_ID / 5 )) in
        0) COND=base_ori; PRIOR=oriented; RULE=trace;   EE="--ee"; PEAK_IE=-2; VOGELS="" ;;
        1) COND=base_rnd; PRIOR=random;   RULE=trace;   EE="--ee"; PEAK_IE=-2; VOGELS="" ;;
        2) COND=triplet;  PRIOR=oriented; RULE=triplet; EE="--ee"; PEAK_IE=-2; VOGELS="" ;;
        3) COND=frozen;   PRIOR=oriented; RULE=frozen;  EE="--ee"; PEAK_IE=-2; VOGELS="" ;;
        4) COND=ee_off;   PRIOR=oriented; RULE=trace;   EE="";     PEAK_IE=-2; VOGELS="" ;;
        5) COND=ie_off;   PRIOR=oriented; RULE=trace;   EE="--ee"; PEAK_IE=0;  VOGELS="" ;;
        6) COND=vogels;   PRIOR=oriented; RULE=trace;   EE="--ee"; PEAK_IE=-2; VOGELS="--use-vogels" ;;
    esac
    TAG="${DATASET}_${COND}_s${SEED}"
    # Recurrent NON-grouped net (no --grouped/--tiled), unsupervised rule.
    ARGS=(--prior "${PRIOR}" --rule "${RULE}" ${EE} --peak-ie "${PEAK_IE}" ${VOGELS} --no-plots)
elif [ "${TASK_ID}" -lt 50 ]; then
    PHASE=phase2; DATASET=notmnist
    case $(( (TASK_ID - 35) / 5 )) in
        0) ARM=oriented; PRIOR=oriented; RLR=5e-6 ;;
        1) ARM=random;   PRIOR=random;   RLR=5e-6 ;;
        2) ARM=frozen;   PRIOR=oriented; RLR=0    ;;   # R-Hebb off, readout only
    esac
    TAG="${DATASET}_${ARM}_s${SEED}"
    ARGS=(--prior "${PRIOR}" "${PHASE2_FLAGS[@]}" --reward-lr "${RLR}")
elif [ "${TASK_ID}" -lt 55 ]; then
    PHASE=ood; DATASET=mnist
    TRAIN_ALL=55000; VAL_ALL=5000; TEST_ALL=10000      # as run_20261027_143316
    TAG="mnist_ood_s${SEED}"
    ARGS=(--prior oriented "${PHASE2_FLAGS[@]}" --reward-lr 5e-6
          --ood-dataset kmnist --ood-dataset notmnist --ood-dataset fmnist
          --ood-all 10000 --save-weights)
else
    echo "FATAL: TASK_ID=${TASK_ID} out of range (0-54)" >&2; exit 1
fi

# ---- one results folder per submission, shared by all array tasks ----------
if [ -z "${RUN_ID:-}" ]; then
    SUBMIT_TIME=$(scontrol show job "${SLURM_ARRAY_JOB_ID}" -o 2>/dev/null \
        | grep -oE 'SubmitTime=[^ ]+' | head -1 | cut -d= -f2)
    if [ -n "${SUBMIT_TIME}" ]; then
        RUN_ID="run_$(date -d "${SUBMIT_TIME}" +%Y%m%d_%H%M%S 2>/dev/null \
            || echo "${SUBMIT_TIME//[:-]/}")"
    else
        RUN_ID="job_${SLURM_ARRAY_JOB_ID}"
    fi
fi
OUTPUT_DIR="${PROJECT_ROOT}/results/notmnist_fixed_test/${RUN_ID}/${PHASE}/${TAG}"
mkdir -p "${OUTPUT_DIR}"

echo "========================================"
echo "Run  : ${RUN_ID}   phase=${PHASE}"
echo "Job  : ${SLURM_JOB_ID}  Task : ${TASK_ID}"
echo "Node : $(hostname)  Started : $(date)"
echo "tag=${TAG}  dataset=${DATASET}  seed=${SEED}  epochs=3"
echo "split: train=${TRAIN_ALL} val=${VAL_ALL} test=${TEST_ALL}  probe-fit=5000"
echo "args : ${ARGS[*]}"
echo "output -> ${OUTPUT_DIR}"
echo "========================================"

SIF="${PROJECT_ROOT}/noise_env.sif"
if [ ! -f "${SIF}" ]; then
    echo "FATAL: container image not found at ${SIF}" >&2
    exit 1
fi

# ---- guard: refuse to run on the OLD get_data.py (per-seed notMNIST test set) ----
if ! grep -q "MERGED_TEST_SEED" neurosnn/_data/get_data.py; then
    echo "FATAL: neurosnn/_data/get_data.py has no MERGED_TEST_SEED -- upload the fixed version." >&2
    exit 1
fi

# ---- skip only GENUINELY-complete runs (results.json with a finite test_acc) -----
is_complete() {
    conda run --no-capture-output -n noise_env python - "$1" <<'PY' 2>/dev/null
import json,sys,math
try:
    d=json.load(open(sys.argv[1]))
    a=d.get("test_acc")
    sys.exit(0 if isinstance(d,dict) and isinstance(a,(int,float)) and math.isfinite(a) else 1)
except Exception:
    sys.exit(1)
PY
}
if singularity exec "${SIF}" bash -c "$(declare -f is_complete); is_complete '${OUTPUT_DIR}/results.json'"; then
    echo "results.json already complete — skipping."
    exit 0
fi

singularity exec "${SIF}" conda run --no-capture-output -n noise_env python -u \
    experiments/RF_article/interp/interp_harness.py \
    --tag           "${TAG}" \
    --dataset       "${DATASET}" \
    --seed          "${SEED}" \
    "${ARGS[@]}" \
    --epochs        3 \
    --train-all     "${TRAIN_ALL}" \
    --val-all       "${VAL_ALL}" \
    --test-all      "${TEST_ALL}" \
    --probe-fit-all 5000 \
    --output-dir    "${OUTPUT_DIR}"

echo "Finished : $(date)"
