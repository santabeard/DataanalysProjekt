#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 8                # 3.6 holds the SWED design and a few hundred coefficients; 3.1/3.2 need far less
#SBATCH -t 04:00:00
#SBATCH -J train
#SBATCH -o logs/%x_%j.log
# Train one Atlas-update model (demo_model_update.ipynb 3.1 / 3.2 / 3.6). From the repo root:
#   sbatch src/batch/train.sbatch --model 3.1 --split 42/80_20     # every row of the split's UU train file
#   sbatch src/batch/train.sbatch --model 3.2 --split 42/80_20
#   sbatch src/batch/train.sbatch --model 3.6 --split 42/80_20     # SWED train file = old data, UU = new
#   sbatch src/batch/train.sbatch --model 3.1 --data uu:200K       # a whole table's hash-train rows instead
#   sbatch src/batch/train.sbatch --model 3.6 --old swed:1000K --new uu:200K
# Options: --model 3.1|3.2|3.6 (required)  --split <seed>/<ratio> | --data <table> (3.6: --old / --new)
#          --source UU|SWED (3.1/3.2 with --split)  --atlas <npz>  --out <npz>  --outcome <column>
# Output: data/models/<model>_<job id>.npz, e.g. 31_fixed_123456.npz
# Score it with: sbatch src/batch/score.sbatch --posterior <job id>
source "${SLURM_SUBMIT_DIR:-$PWD}/src/batch/_common.sh"

take_flag model "" "$@"
case "$FLAG" in
  3.1) SCRIPT=train_model_31_fixed.py ;;
  3.2) SCRIPT=train_model_32_recal.py ;;
  3.6) SCRIPT=train_model_36_hier.py ;;
  *)   echo "give --model 3.1, 3.2 or 3.6 (got '$FLAG')" >&2; exit 1 ;;
esac

python3 "src/core/training/$SCRIPT" ${REST[@]+"${REST[@]}"}
