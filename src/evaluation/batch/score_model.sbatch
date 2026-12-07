#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 4                # the bootstrap is the slow part; memory follows the table size
#SBATCH -t 02:00:00
#SBATCH -J score_model
#SBATCH -o score_model_%j.log

# Score a trained posterior (src/core/training/batch/train_model.sbatch) on the TEST split, with the same metric table as
# atlas_mortality_score.sbatch. Submit from the evaluation folder:
#   sbatch batch/score_model.sbatch ../core/training/posteriors/31_fixed_<jobid>.npz 100K
#   sbatch batch/score_model.sbatch ../core/training/posteriors/36_hier_<jobid>.npz 100K --groups ed_hospital --n-boot 200
# First argument: the posterior; second: the table (a label or a path); the rest go to score_model.py.
# The metrics go to the log and to score_<posterior>_<table>_<jobid>.csv.
set -euo pipefail
module load python_ML_packages/3.9.5-cpu
cd "$SLURM_SUBMIT_DIR"

POSTERIOR="${1:?give the posterior .npz as the first argument}"
TABLE="${2:?give the table (label or path) as the second argument}"
shift 2

OUT="score_$(basename "$POSTERIOR" .npz)_$(basename "$TABLE" .parquet | tr ':' '_')_${SLURM_JOB_ID}.csv"
python3 scoring/score_model.py "$POSTERIOR" "$TABLE" --out "$OUT" "$@"
