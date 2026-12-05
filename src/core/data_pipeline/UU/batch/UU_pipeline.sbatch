#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 4                # the UU tables are small (21 MB + 255 MB)
#SBATCH -t 01:00:00
#SBATCH -J uu_pipeline
#SBATCH -o uu_pipeline_%j.log

# Submit from the UU pipeline folder (src/core/data_pipeline/UU/):
#   sbatch batch/UU_pipeline.sbatch 100000
# The argument is the patient count (default 100000). Runs UU_subset.py,
# UU_build_train_clean.py and SWED_check_train_clean.py in a row.
set -euo pipefail
module load python_ML_packages/3.9.5-cpu
cd "$SLURM_SUBMIT_DIR"

# The scripts find src/ themselves; the inline `-c` helpers below need it on PYTHONPATH.
PIPELINE_ROOT="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"
export PYTHONPATH="$(cd "$PIPELINE_ROOT/../.." && pwd):${PYTHONPATH:-}"   # src/

N="${1:-100000}"
LABEL=$(python3 -c "from shared.data import size_label; print(size_label($N))")

python3 UU_subset.py --n "$N"
python3 UU_build_train_clean.py --label "$LABEL"
TRAIN_DIR=$(python3 -c "from shared.paths import TRAIN; print(TRAIN)")
python3 "$PIPELINE_ROOT/SWED/SWED_check_train_clean.py" "$TRAIN_DIR/${LABEL}_uu_train_clean.parquet"
