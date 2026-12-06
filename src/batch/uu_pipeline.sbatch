#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 4                # the UU tables are small (21 MB + 255 MB)
#SBATCH -t 01:00:00
#SBATCH -J uu_pipeline
#SBATCH -o logs/%x_%j.log
# Build a UU train_clean table: UU_subset.py, UU_build_train_clean.py, then SWED_check_train_clean.py.
# From the repo root:
#   sbatch src/batch/uu_pipeline.sbatch --n 200000      # -> data/train/200K_uu_train_clean.parquet
# Options: --n <patients> (default 100000)
source "${SLURM_SUBMIT_DIR:-$PWD}/src/batch/_common.sh"

take_flag n 100000 "$@"
N="$FLAG"
if (( ${#REST[@]} )); then echo "unknown options: ${REST[*]}" >&2; exit 1; fi

LABEL=$(python3 -c "from shared.data import size_label; print(size_label($N))")
TRAIN_DIR=$(python3 -c "from shared.paths import TRAIN; print(TRAIN)")
python3 src/core/data_pipeline/UU/UU_subset.py --n "$N"
python3 src/core/data_pipeline/UU/UU_build_train_clean.py --label "$LABEL"
python3 src/core/data_pipeline/SWED/SWED_check_train_clean.py "$TRAIN_DIR/${LABEL}_uu_train_clean.parquet"
