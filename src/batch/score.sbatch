#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 4                # the bootstrap is the slow part; memory follows the table size
#SBATCH -t 02:00:00
#SBATCH -J score
#SBATCH -o logs/%x_%j.log
# Score a trained model on the test rows of the split it was trained with. From the repo root:
#   sbatch src/batch/score.sbatch --posterior 123456                # the training job id
#   sbatch src/batch/score.sbatch --posterior data/models/36_hier_123456.npz --groups ed_hospital --n-boot 200
# Trained with --split: every row of that split's test file. Trained with --data: that table's
# hash-test rows (or --data <other table>'s).
# Options: --posterior <job id | npz> (required)  --data <table>  --groups <column>  --n-boot N
#          --mean-prob  --atlas <npz>  --out <csv>  --predictions <parquet>
# Output: the metrics in the log and in data/scores/<posterior>_on_<table>_<job id>.csv
source "${SLURM_SUBMIT_DIR:-$PWD}/src/batch/_common.sh"

python3 src/evaluation/scoring/score_model.py "$@"
