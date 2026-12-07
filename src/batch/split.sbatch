#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 4                # streams the tables in batches; memory is the patient ID lists
#SBATCH -t 01:00:00
#SBATCH -J split
#SBATCH -o logs/%x_%j.log
# Split the UU and SWED train_clean tables into train/test files by patient.
# Runs src/core/data_pipeline/train_test_split.py. From the repo root:
#   sbatch src/batch/split.sbatch --data uu:200K,swed:1000K --seed 42 --ratio 80/20
#   sbatch src/batch/split.sbatch                       # the only UU and SWED table, 80/20, seed 20261026
# Options: --data uu:<label>,swed:<label>  --seed N  --ratio 80/20  --only UU|SWED  --overwrite
# Output: data/train/<seed>_train_test_split/{UU,SWED}/<ratio>_{uu,swed}_{train,test}.parquet
# Use it with --split <seed>/<ratio>, e.g. sbatch src/batch/train.sbatch --model 3.1 --split 42/80_20
source "${SLURM_SUBMIT_DIR:-$PWD}/src/batch/_common.sh"

python3 src/core/data_pipeline/train_test_split.py "$@"
