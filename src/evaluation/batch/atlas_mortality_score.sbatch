#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 4                # the bootstrap is the slow part; memory follows the table size
#SBATCH -t 02:00:00
#SBATCH -J atlas_mortality
#SBATCH -o atlas_mortality_%j.log

# Score the ED Atlas mortality model on a train_clean table.
# Submit from the evaluation folder (src/evaluation/; the script is scoring/atlas_mortality_score.py):
#   sbatch batch/atlas_mortality_score.sbatch 100K                    # UU <repo>/data/train/100K_uu_train_clean.parquet
#   sbatch batch/atlas_mortality_score.sbatch swed:500K --groups ed_hospital --n-boot 200
# The first argument is the table (a label or a path); the rest go to atlas_mortality_score.py.
# The Atlas posterior comes from src/shared/paths.py (src/resources/ed_atlas/data/); set ATLAS to override:
#   ATLAS=/path/to/atlas_mortality_posterior.npz sbatch batch/atlas_mortality_score.sbatch ...
set -euo pipefail
module load python_ML_packages/3.9.5-cpu
cd "$SLURM_SUBMIT_DIR"

TABLE="${1:?give the train_clean parquet as the first argument}"
shift

OUT="atlas_mortality_$(basename "$TABLE" .parquet)_${SLURM_JOB_ID}.csv"
python3 scoring/atlas_mortality_score.py "$TABLE" --out "$OUT" "$@"
