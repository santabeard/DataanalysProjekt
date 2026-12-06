#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 4                # the bootstrap is the slow part; memory follows the table size
#SBATCH -t 02:00:00
#SBATCH -J score_atlas
#SBATCH -o logs/%x_%j.log
# Score the ED Atlas mortality model on the same test rows as src/batch/score.sbatch. From the repo root:
#   sbatch src/batch/score_atlas.sbatch --split 42/80_20             # every row of the split's UU test file
#   sbatch src/batch/score_atlas.sbatch --split 42/80_20 --source SWED
#   sbatch src/batch/score_atlas.sbatch --data uu:200K --groups ed_hospital --n-boot 200
# Options: --split <seed>/<ratio> | --data <table>  --source UU|SWED  --all-rows (with --data)
#          --groups <column>  --n-boot N  --mean-prob  --atlas <npz>  --out <csv>  --predictions <parquet>
# The Atlas posterior is src/resources/ed_atlas/data/atlas_mortality_posterior.npz unless --atlas or $ATLAS.
# Output: the metrics in the log and in data/scores/atlas_on_<table>_<job id>.csv
source "${SLURM_SUBMIT_DIR:-$PWD}/src/batch/_common.sh"

python3 src/evaluation/scoring/atlas_mortality_score.py "$@"
