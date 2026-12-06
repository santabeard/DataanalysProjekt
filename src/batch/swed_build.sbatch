#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 8                # the diagnosis join's pre-filter merge is the memory peak
#SBATCH -t 01:00:00
#SBATCH -J swed_build
#SBATCH -o logs/%x_%j.log
# Build a SWED train_clean table from a subset, then check it. From the repo root:
#   sbatch src/batch/swed_build.sbatch --label 500K     # data/interim/500K_SUB_* -> data/train/500K_train_clean.parquet
# Options: --label <subset label> (default 500K)
# Runs SWED_build_train_clean.py and SWED_check_train_clean.py (src/core/data_pipeline/SWED/).
source "${SLURM_SUBMIT_DIR:-$PWD}/src/batch/_common.sh"

take_flag label 500K "$@"
LABEL="$FLAG"
if (( ${#REST[@]} )); then echo "unknown options: ${REST[*]}" >&2; exit 1; fi

export SWED_WORK="$REPO/src/core/data_pipeline/SWED"
python3 src/core/data_pipeline/SWED/SWED_build_train_clean.py --label "$LABEL"
python3 src/core/data_pipeline/SWED/SWED_check_train_clean.py "$LABEL"
