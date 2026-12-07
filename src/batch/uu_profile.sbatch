#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 8
#SBATCH -t 02:00:00
#SBATCH -J uu_profile
#SBATCH -o logs/%x_%j.log
# Aggregate-only profile of the uu_data tables, written to the log (src/core/data_pipeline/UU/UU_profile.py).
# From the repo root:
#   sbatch src/batch/uu_profile.sbatch
# Set UU_DIR / SWED_CORE to read other files. The log is meant to be exported: read it yourself first.
source "${SLURM_SUBMIT_DIR:-$PWD}/src/batch/_common.sh"

python3 src/core/data_pipeline/UU/UU_profile.py
