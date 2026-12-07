#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 4                # streams the big tables, so no fat node needed
#SBATCH -t 04:00:00
#SBATCH -J swed_subset
#SBATCH -o logs/%x_%j.log
# Draw a patient subset of the SWED tables (src/core/data_pipeline/SWED/SWED_subset.py). From the repo root:
#   sbatch src/batch/swed_subset.sbatch --n 500000      # -> data/interim/500K_SUB_*
#   sbatch src/batch/swed_subset.sbatch --n 10000 --out data/interim/10K
# Options: --n <patients>  --seed N  --out <folder>  --tables <names...>  --overwrite
# If it times out, resubmit: finished tables are skipped.
source "${SLURM_SUBMIT_DIR:-$PWD}/src/batch/_common.sh"

export SWED_WORK="$REPO/src/core/data_pipeline/SWED"   # where out/exclude_lopnr.csv lives
python3 src/core/data_pipeline/SWED/SWED_subset.py "$@"
