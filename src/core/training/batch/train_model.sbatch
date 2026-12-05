#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 8                # 3.6 holds the SWED design and a few hundred coefficients; 3.1/3.2 need far less
#SBATCH -t 04:00:00
#SBATCH -J train_model
#SBATCH -o train_model_%j.log

# Train one Atlas-update model (demo_model_update.ipynb 3.1 / 3.2 / 3.6) on the TRAIN split.
# Submit from the training folder (src/core/training/); the first argument picks the model, the rest go to its script:
#   sbatch batch/train_model.sbatch 3.1 --train 100K                 # UU <repo>/data/train/100K_uu_train_clean.parquet
#   sbatch batch/train_model.sbatch 3.2 --train 100K
#   sbatch batch/train_model.sbatch 3.6 --old 500K --new 100K        # --old defaults to SWED, --new to UU
# A label means <repo>/data/train/ (or $SWED_TRAIN); uu:<label> / swed:<label> pick the source; a path also works.
# 3.1 and 3.2 use the Atlas posterior from src/shared/paths.py (src/resources/ed_atlas/data/...);
# set ATLAS=/path/to/atlas_mortality_posterior.npz to use another. The posterior goes to src/core/training/posteriors/
# <model>_<jobid>.npz unless you pass --out; score it from src/evaluation/ with
#   sbatch batch/score_model.sbatch ../core/training/posteriors/<model>_<jobid>.npz 100K
set -euo pipefail
module load python_ML_packages/3.9.5-cpu
cd "$SLURM_SUBMIT_DIR"

MODEL="${1:?give the model: 3.1, 3.2 or 3.6}"
shift
mkdir -p posteriors

case "$MODEL" in
  3.1|31|fixed) SCRIPT=train_model_31_fixed.py; NAME=31_fixed ;;
  3.2|32|recal) SCRIPT=train_model_32_recal.py; NAME=32_recal ;;
  3.6|36|hier)  SCRIPT=train_model_36_hier.py;  NAME=36_hier ;;
  *) echo "unknown model '$MODEL': use 3.1, 3.2 or 3.6"; exit 1 ;;
esac

ARGS=(--out "posteriors/${NAME}_${SLURM_JOB_ID}.npz")

# argparse keeps the last --out, so an --out in "$@" wins over the default above
python3 "$SCRIPT" "${ARGS[@]}" "$@"
