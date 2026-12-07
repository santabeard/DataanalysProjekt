#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 4                # the bootstrap is the slow part; memory follows the table size
#SBATCH -t 06:00:00         # death takes minutes; a diag posterior bootstraps 930 targets
#SBATCH -J score
#SBATCH -o logs/%x_%j.log
# Score trained models on the test rows of the split they were trained with. From the repo root:
#   sbatch src/batch/score.sbatch --posterior 123456                # every posterior of training job 123456
#   sbatch src/batch/score.sbatch --posterior data/models/36_hier_diag_123456.npz --n-boot 0
# --posterior <job id> scores what that job made: <model>_death_<id>.npz and / or <model>_diag_<id>.npz,
# one CSV each. diag is scored target by target like score_atlas.sbatch --target diag.
# Trained with --split: every row of that split's test file. Trained with --data: that table's
# hash-test rows (or --data <other table>'s).
# Options: --posterior <job id | npz> (required)  --data <table>  --groups <column>
#          --n-boot N (default 1000 death, 100 diag)  --mean-prob  --atlas <npz>  --atlas-diag <npz>
#          --out <csv> (one posterior only)  --predictions <parquet> (death only)
# Output: the metrics in the log and in data/scores/<posterior>_on_<table>_<job id>.csv
source "${SLURM_SUBMIT_DIR:-$PWD}/src/batch/_common.sh"

python3 src/evaluation/scoring/score_model.py "$@"
