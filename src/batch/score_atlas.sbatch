#!/bin/bash
#SBATCH -A sens2020598
#SBATCH -p core
#SBATCH -n 4                # the bootstrap is the slow part; memory follows the table size (diag: visits x 930 targets)
#SBATCH -t 06:00:00         # death alone takes minutes; diag bootstraps 930 targets
#SBATCH -J score_atlas
#SBATCH -o logs/%x_%j.log
# Score the ED Atlas, 30-day death and/or 30-day diagnosis, on the same test rows as src/batch/score.sbatch.
# From the repo root:
#   sbatch src/batch/score_atlas.sbatch --split 42/80_20                      # death (the default)
#   sbatch src/batch/score_atlas.sbatch --target diag --split 42/80_20        # all 930 diagnosis targets
#   sbatch src/batch/score_atlas.sbatch --target both --split 42/80_20 --source SWED
#   sbatch src/batch/score_atlas.sbatch --target diag --split 42/80_20 --codes I21,I20-I25,09,NODIAG
#   sbatch src/batch/score_atlas.sbatch --data uu:200K --groups ed_hospital --n-boot 200
# Options: --target death|diag|both (default death)  --split <seed>/<ratio> | --data <table>
#          --source UU|SWED  --all-rows (with --data)  --groups <column>  --n-boot N  --mean-prob  --out <csv>
#   death only: --atlas <npz>  --predictions <parquet>
#   diag only:  --codes <targets>  --atlas-diag <npz>  --min-events N   (--n-boot defaults to 100 for diag)
# With --target both, --out is not allowed (each target names its own file).
# Output: the metrics in the log and in data/scores/atlas_on_<table>_<job id>.csv (death),
#         data/scores/atlas_diag_on_<table>_<job id>.csv (diag)
source "${SLURM_SUBMIT_DIR:-$PWD}/src/batch/_common.sh"

DEATH=() DIAG=()
take_flag target death "$@";  TARGET="$FLAG"; set -- ${REST[@]+"${REST[@]}"}
take_flag atlas "" "$@";      [[ -n "$FLAG" ]] && DEATH+=(--atlas "$FLAG");       set -- ${REST[@]+"${REST[@]}"}
take_flag predictions "" "$@"; [[ -n "$FLAG" ]] && DEATH+=(--predictions "$FLAG"); set -- ${REST[@]+"${REST[@]}"}
take_flag codes "" "$@";      [[ -n "$FLAG" ]] && DIAG+=(--codes "$FLAG");        set -- ${REST[@]+"${REST[@]}"}
take_flag atlas-diag "" "$@"; [[ -n "$FLAG" ]] && DIAG+=(--atlas-diag "$FLAG");   set -- ${REST[@]+"${REST[@]}"}
take_flag min-events "" "$@"; [[ -n "$FLAG" ]] && DIAG+=(--min-events "$FLAG");   set -- ${REST[@]+"${REST[@]}"}

case "$TARGET" in
  death|diag|both) ;;
  *) echo "give --target death, diag or both (got '$TARGET')" >&2; exit 1 ;;
esac
if [[ "$TARGET" == both ]]; then
  for a in "$@"; do
    if [[ "$a" == --out || "$a" == --out=* ]]; then
      echo "--out with --target both would write both tables to one file; leave it out" >&2; exit 1
    fi
  done
fi
if [[ "$TARGET" == death && ${#DIAG[@]} -gt 0 ]]; then echo "--codes / --atlas-diag / --min-events need --target diag or both" >&2; exit 1; fi
if [[ "$TARGET" == diag && ${#DEATH[@]} -gt 0 ]]; then echo "--atlas / --predictions need --target death or both" >&2; exit 1; fi

if [[ "$TARGET" == death || "$TARGET" == both ]]; then
  python3 src/evaluation/scoring/atlas_mortality_score.py "$@" ${DEATH[@]+"${DEATH[@]}"}
fi
if [[ "$TARGET" == diag || "$TARGET" == both ]]; then
  python3 src/evaluation/scoring/score_atlas_diag.py "$@" ${DIAG[@]+"${DIAG[@]}"}
fi
