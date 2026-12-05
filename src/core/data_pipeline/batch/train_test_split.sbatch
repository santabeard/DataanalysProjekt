#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 4                # streams the tables in batches; memory is the patient ID lists
#SBATCH -t 01:00:00
#SBATCH -J train_test_split
#SBATCH -o train_test_split_%j.log

# Split the SWED and UU train_clean tables into train/test files by patient.
# Submit from the pipeline folder (src/core/data_pipeline/):
#   sbatch batch/train_test_split.sbatch                 # 80/20, seed 20261026
#   sbatch batch/train_test_split.sbatch 70/30 42
#   sbatch batch/train_test_split.sbatch 80/20 42 --uu-label 200K --swed-label 1000K
# [ratio] [seed], then any train_test_split.py option. Output:
#   data/train/<seed>_train_test_split/{UU,SWED}/<ratio>_{uu,swed}_{train,test}.parquet
set -euo pipefail
module load python_ML_packages/3.9.5-cpu
cd "$SLURM_SUBMIT_DIR"

RATIO="${1:-80/20}"
SEED="${2:-20261026}"
shift $(( $# < 2 ? $# : 2 ))

python3 train_test_split.py --ratio "$RATIO" --seed "$SEED" "$@"
