# Sourced by every src/batch/*.sbatch. Prints the script's usage for -h, otherwise moves to the repo root,
# loads Python and puts src/ on the path. Slurm runs a copy of the script, so this file is found from
# the folder the job was submitted from, which must be the repo root.

if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
  # the comment block after the #SBATCH lines
  awk 'NR == 1 || /^#SBATCH/ { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
  exit 0
fi

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -f "$REPO/src/shared/paths.py" ]]; then
  echo "submit from the repo root: cd <repo> && sbatch src/batch/$(basename "$0") ..." >&2
  exit 1
fi
cd "$REPO"
module load python_ML_packages/3.9.5-cpu
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

# take_flag NAME DEFAULT "$@": sets $FLAG to the value of --NAME (or DEFAULT) and $REST to the other arguments
take_flag() {
  local name="$1"; FLAG="$2"; shift 2
  REST=()
  while (( $# )); do
    case "$1" in
      "--$name")   FLAG="${2:?--$name needs a value}"; shift 2 ;;
      "--$name="*) FLAG="${1#*=}"; shift ;;
      *)           REST+=("$1"); shift ;;
    esac
  done
}
