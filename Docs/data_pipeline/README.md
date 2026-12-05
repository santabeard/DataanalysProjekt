# SWED and UU data pipeline: current overview

This is the short current overview. The authoritative design, column definitions, privacy rules,
and full environment-variable reference are in
[`src/core/data_pipeline/PIPELINE.md`](../../src/core/data_pipeline/PIPELINE.md).

Historical pre-refactor notes from 2026-10-26 are kept in
[`Docs/archive/data_pipeline_notes_2026-10-26.md`](../archive/data_pipeline_notes_2026-10-26.md).
They describe deleted scripts and are not current instructions.

## Current folder layout

| Where | What |
|---|---|
| `src/core/data_pipeline/01`–`07` `*.py` / `*.sbatch`, `build_and_stats.sbatch` (environment check: `src/tools/check_env.py`) | The pipeline, flat as in `scripts/` on Bianca: subset, build, export stats, synthesize, then the models. Each sbatch file sits next to its script. |
| `Data/data_info/` | Documentation of the real data: variable lists, the column profile, lab/SNOMED mappings. Not in git; supply via `SWED_REF`. |
| `Docs/notebooks/data_pipeline/` | `swed_tasks.ipynb` (supervisor's tasks) and `explore_built.ipynb` (a look at the built cohort). |
| `src/core/data_pipeline/synthetic/` | Synthetic-data generators: `synth_subset_5k.py` / `synth_subset_50k.py` (fake `subset/` with made-up names) and `make_synthetic_swed.py` (older raw-extract generator). Local output goes under `Data/local/synth/`. |
| `src/core/data_pipeline/common.py` | Shared paths, SNOMED vital map, UU measurement map, and raw-output guard |
| `src/core/data_pipeline/SWED/` | `SWED_subset.py`, `SWED_build_train_clean.py`, `SWED_check_train_clean.py`, `SWED_synthetic_info.py` |
| `src/core/data_pipeline/SWED/batch/` | Slurm wrappers for the SWED subset and build |
| `src/core/data_pipeline/UU/` | `UU_subset.py`, `UU_build_train_clean.py` |
| `src/core/data_pipeline/UU/batch/` | Slurm wrapper and UU profiling job |
| `src/core/data_pipeline/synthetic/` | `generate_data.py` entry point; `generate_raw.py` makes the raw tables |
| `src/shared/check_env.py` | Environment check |
| `Data/synth/synth_subset_5k/`, `Data/synth/synth_subset_50k/` | Legacy committed synthetic fixtures, not current pipeline input |

## Environment

The pipeline reads these variables (all are optional; the defaults are in `common.py`):

| Variable | Default | Meaning |
|---|---|---|
| `SWED_DATA` | `root/data/raw/swed_data` | SWED source tables, read-only |
| `UU_DATA` | `root/data/raw/uu_data` | UU source tables, read-only |
| `SWED_RAW_PREFIX` | `copy_` | Source-file prefix; use `""` if the tables have no prefix |
| `SWED_INTERIM` | `root/data/interim` | Subsets and intermediate files |
| `SWED_TRAIN` | `root/data/train` | `train_clean` outputs |
| `SWED_REF` | `root/docs/data_info` | Reference CSV files |
| `SWED_WORK` | current folder | Where `out/exclude_lopnr.csv` is read from |

On a case-sensitive system, set the paths explicitly: the committed repository uses `Data/` and
`Docs/`, while the code defaults use lowercase `data/` and `docs/`.

## SWED

Run from `src/core/data_pipeline/SWED/`:

```bash
python3 SWED_subset.py --n 5000
python3 SWED_build_train_clean.py --label 5K
python3 SWED_check_train_clean.py 5K
python3 SWED_synthetic_info.py --label 5K
```

The label is derived from the patient count: `--n 5000` produces `5K`, `--n 100000` produces
`100K`. The subset writes `<label>_SUB_*` files to `SWED_INTERIM`; the build writes
`<label>_train_clean.parquet` to `SWED_TRAIN`. The check and synthetic summary read the
`train_clean` table.

On Bianca:

```bash
cd src/core/data_pipeline/SWED
sbatch batch/SWED_subset.sbatch --n 100000
sbatch batch/SWED_build_train_clean.sbatch 100K
```

`SWED_subset.sbatch` passes its arguments to `SWED_subset.py`. The build job takes the label, not
the patient count, and runs the check afterwards.

## UU

Run from `src/core/data_pipeline/UU/`:

```bash
python3 UU_subset.py --n 5000
python3 UU_build_train_clean.py --label 5K
```

The UU build reuses the shared SWED functions for vitals, complaints, the 30-day match, and
diagnosis classes. On Bianca:

```bash
cd src/core/data_pipeline/UU
sbatch batch/UU_pipeline.sbatch 100000
```

The UU job argument is the patient count and runs the subset, build, and check in sequence.

## Environment check

From the repository root:

```bash
PYTHONPATH=src python3 src/shared/check_env.py
```

Set `SWED_DATA`, `SWED_WORK`, and `SWED_REF` before running it. The check expects
`swed_lab_meas_to_snomed.csv` in `SWED_REF` and, if present, `SWED_WORK/out/exclude_lopnr.csv`.

## Synthetic data

`src/core/data_pipeline/synthetic/generate_data.py` writes one CSV per ED visit. It calls
`generate_raw.py` for the 10 synthetic raw tables and links the vitals directly; it does not need
`02_build.py` or the reference maps.

```bash
python3 src/core/data_pipeline/synthetic/generate_data.py -n 5000 -s 42
```

The output is `Data/synth/<size>_<seed>_<date>.csv`. Add `--keep-raw` to also write the 10 raw
tables as CSV beside it.

The committed `Data/synth/synth_subset_5k/` and `synth_subset_50k/` folders are legacy fixtures
from the pre-refactor generator. The retained built output is
`Results/data_pipeline/built_synth_subset_50k/`. No current script on `main` produces or consumes
these directly. Do not treat the legacy commands in
[`Docs/data/synth_subset_5k.md`](../data/synth_subset_5k.md) or the old archive notes as current
instructions.

## Related documentation

- [`src/core/data_pipeline/PIPELINE.md`](../../src/core/data_pipeline/PIPELINE.md) — authoritative pipeline reference
- [`Docs/architecture/README.md`](../architecture/README.md) — repository maps, legacy notes, and diagram checks
- [`Docs/archive/data_pipeline_notes_2026-10-26.md`](../archive/data_pipeline_notes_2026-10-26.md) — historical notes
