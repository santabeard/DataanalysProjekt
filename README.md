# DataanalysProjekt

Bayesian updating of a baseline emergency-department (ED) risk model with routinely recorded
vital signs under realistic missing data. Group 36 project, Uppsala University.

The outcome is **30-day mortality** per ED visit. A baseline model on triage information is
updated with the routinely recorded vital signs. The questions are whether the vitals add
predictive value, whether modular updating beats refitting everything jointly, and how much the
answers depend on how missing vitals are handled.

## Architecture and dependencies

The diagrams below are generated from the tracked files on `main`. Solid black edges are imports
or calls, blue edges are data flow, grey dotted edges are documentation links, and orange dashed
nodes are branch-only modules.

![Repository and data-flow overview](Docs/architecture/repo-overview.svg)

The detailed module/import map is in
[`Docs/architecture/repo-dependencies.svg`](Docs/architecture/repo-dependencies.svg). The source
files, legend, module table, and regeneration commands are in
[`Docs/architecture/README.md`](Docs/architecture/README.md).

<details>
<summary>Detailed module and dependency diagram</summary>

![Detailed repository dependency graph](Docs/architecture/repo-dependencies.svg)

</details>

## Repository layout

```text
Data/        input data, committed fixtures, and generated synthetic CSV files
Docs/        documentation, notebooks, architecture diagrams, and archive
Results/     generated outputs, tables, and figures
Tests/       placeholder on main; real tests live on Feat/Evaluation-pipeline
README.md    this file
src/         Python source, resources, and SLURM scripts
```

Project code is grouped under `src/`:

| Folder | What |
|---|---|
| `shared/` | code used by more than one script: `paths`, `report`, `data`, `stats`, `models` (see `src/shared/README.md`) |
| `core/data_pipeline/` | SWED and UU subset and build, train/test split |
| `core/training/` | Atlas-update models 3.1, 3.2, 3.6 |
| `core/missingness_detection/` | missing-data Gibbs sampler (MNAR selection model) |
| `evaluation/` | scoring (`scoring/`), the Atlas dry run (`atlas/`), hospital/missingness comparison (`simulation/`) |
| `resources/ed_atlas/`, `resources/bayesianUpdating/` | ED Atlas posteriors and the atlas-updating demo; not produced by this project |
| `tools/check_env.py` | environment check for the pipeline |

Only commands supported by files currently in the repository are listed below. Commands for
missing modules (`evaluation/orchestrator.py`, `03b_export_missingness.py`,
`03c_export_joint_stats.py`, `report.tex`) are intentionally omitted.
| `core/data_pipeline/` | Current SWED and UU data pipeline, shared constants, and synthetic raw/CSV generators |
| `core/data_pipeline/SWED/` | SWED subset, build, checks, synthetic summary, and Slurm wrappers |
| `core/data_pipeline/UU/` | UU subset, build, and Slurm wrappers |
| `core/missingness_detection/` | Missing-data Gibbs sampler and synthetic missingness analysis |
| `evaluation/` | Current hospital/missingness comparison; the orchestrated evaluation pipeline is branch-only |
| `resources/ed_atlas/` | ED Atlas posteriors and lookup package |
| `shared/check_env.py` | Environment check for the data pipeline |

The authoritative pipeline design, column definitions, and environment variables are in
[`src/core/data_pipeline/PIPELINE.md`](src/core/data_pipeline/PIPELINE.md). Current pipeline
documentation starts at [`Docs/data_pipeline/README.md`](Docs/data_pipeline/README.md).

## Setup

Run commands from the repository root unless a block changes into a pipeline folder.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

For the data pipeline, point the environment at the source folders and reference mappings:

```bash
export SWED_DATA="/path/to/raw/swed_data"
export UU_DATA="/path/to/raw/uu_data"
export SWED_REF="$PWD/Docs/data_info"
export SWED_INTERIM="$PWD/data/interim"
export SWED_TRAIN="$PWD/data/train"
```

`SWED_DATA` and `UU_DATA` are read-only. `SWED_REF` must contain
`swed_lab_meas_to_snomed.csv` and `complaints_combined.csv`. If the source tables do not use the
`copy_` prefix, set `SWED_RAW_PREFIX=""`. If you have the optional
`out/exclude_lopnr.csv` test-patient list, set `SWED_WORK` to the folder that contains `out/`.
On Bianca, use the real source paths and the lowercase runtime folders described in `PIPELINE.md`.

## Data pipeline

The pipeline has separate SWED and UU paths and produces one model-ready `train_clean` table per
source. Run the scripts from their own folder, or submit the Slurm wrappers on Bianca.

```bash
cd src/core/data_pipeline/SWED
python3 SWED_subset.py --n 5000
python3 SWED_build_train_clean.py --label 5K
python3 SWED_check_train_clean.py 5K
python3 SWED_synthetic_info.py --label 5K
```

```bash
cd src/core/data_pipeline/UU
python3 UU_subset.py --n 5000
python3 UU_build_train_clean.py --label 5K
```

The patient count and label must match: `--n 5000` produces label `5K`. Submit the Slurm jobs from
the repo root. See [src/batch/README.md](src/batch/README.md).

```bash
sbatch src/batch/swed_subset.sbatch --n 100000
sbatch src/batch/swed_build.sbatch --label 100K
sbatch src/batch/uu_pipeline.sbatch --n 100000
```

Check the environment before a Bianca run:

```bash
PYTHONPATH=src python3 src/shared/check_env.py
```

### Synthetic data

`src/core/data_pipeline/synthetic/generate_data.py` makes a synthetic SWED CSV with one row per ED
visit. It calls `synthetic/generate_raw.py` for the 10 raw tables, then links the synthetic vitals
to visits directly; it does not need `02_build.py` or the reference maps.

```bash
export SWED_DATA="$PWD/Data/synth/synth_subset_50k"
export SWED_WORK="$PWD/src/core/data_pipeline"
export SWED_OUT="$PWD/Results/data_pipeline"
export SWED_REF="/path/to/data_info"

python3 src/tools/check_env.py
python3 src/core/data_pipeline/02_build.py
python3 src/core/data_pipeline/03_export_stats.py \
  --built "$SWED_OUT/built_synth_subset_50k"
python3 src/core/data_pipeline/04_synthesize.py \
  --stats "$SWED_OUT/export_stats_built_synth_subset_50k" \
  --validate
python3 src/core/data_pipeline/synthetic/generate_data.py -n 5000 -s 42
```

Add `--keep-raw` to also write the 10 raw tables as CSV next to the result. The output is
`Data/synth/<size>_<seed>_<date>.csv`, e.g. `Data/synth/5K_42_2026-12-02.csv`. The committed
`Data/synth/synth_subset_5k/` and `Data/synth/synth_subset_50k/` folders are legacy pre-refactor
fixtures; the current generator does not read or overwrite them. See
[`Docs/data/synth_subset_5k.md`](Docs/data/synth_subset_5k.md) and
[`Docs/architecture/README.md`](Docs/architecture/README.md) for details.

On Bianca every step runs as a Slurm job from `src/batch/`, submitted from the repo root
(`sbatch src/batch/train.sbatch --model 3.1 --split 42/80_20`). See
[src/batch/README.md](src/batch/README.md) for each script and its options.

## Missingness detection

```bash
PYTHONPATH=src python3 src/core/missingness_detection/simulate_data.py
PYTHONPATH=src python3 src/core/missingness_detection/run_analysis.py
```

The defaults read `Data/missingness_detection/` and write `Results/missingness_detection/`. Use
`--skip-sensitivity` for a faster run, or `--iter` / `--burn` / `--chains` to change the sampler.
See [`Docs/missingness_detection/README.md`](Docs/missingness_detection/README.md).

## Hospital/missingness comparison

```bash
PYTHONPATH=src python3 src/evaluation/simulate_hospital.py --out Data/evaluation/data_h
PYTHONPATH=src python3 src/evaluation/run_hospital_comparison.py \
  --data-dir Data/evaluation/data_h \
  --out Results/evaluation/results_h \
  --quick
```

Drop `--quick` for the full comparison. Add `--with-standard` for ridge/boosting baselines.

The orchestrated evaluation pipeline (`src/orchestrator.py`, `evaluation/evaluator.py`,
`shared/models.py`, and `shared/sampling.py`) is on `Feat/Evaluation-pipeline`, not on `main`.
The metrics are defined in [`Docs/evaluation/METRICS.md`](Docs/evaluation/METRICS.md).

## ED Atlas

The ED Atlas resource package lives in `src/resources/ed_atlas/`:

```bash
PYTHONPATH=src python3 - <<'PY'
from ed_atlas import EdAtlas

atlas = EdAtlas()
print(atlas.predict_death(age=65, is_male=1, sctids=["271594007"]))
PY
```

On first use, prediction grids are generated from the shipped posteriors and cached in
`~/.cache/ed_atlas/`. See
[`src/resources/ed_atlas/README.md`](src/resources/ed_atlas/README.md).

## Notebooks

```bash
jupyter lab
```

- `Docs/notebooks/swed_docs/` contains profiling notebooks for the raw SWED tables.
- `Docs/notebooks/evaluation/evaluation.ipynb` reads
  `Data/healthcare/healthcare_dataset_2_missingness.csv`.
- `Docs/notebooks/missingness_detection/ex.ipynb` reads and writes the missingness data and results.
- `Docs/notebooks/bayesianUpdating/` contains the updating demos.

## Tests

`Tests/` is a placeholder on `main`; there are no source tests here. The real test suite is on
`Feat/Evaluation-pipeline`:

```bash
PYTHONPATH=src python -m pytest -q Tests
```

## Documentation index

| Document | Contents |
|---|---|
| [`Docs/architecture/README.md`](Docs/architecture/README.md) | Graphviz maps, module table, status notes |
| [`Docs/data_pipeline/README.md`](Docs/data_pipeline/README.md) | Current pipeline overview and commands |
| [`src/core/data_pipeline/PIPELINE.md`](src/core/data_pipeline/PIPELINE.md) | Authoritative pipeline design |
| [`Docs/missingness_detection/README.md`](Docs/missingness_detection/README.md) | Missingness model and files |
| [`Docs/evaluation/METRICS.md`](Docs/evaluation/METRICS.md) | Evaluation metric definitions |
| [`src/resources/ed_atlas/README.md`](src/resources/ed_atlas/README.md) | ED Atlas usage and conversion |
| [`Docs/archive/`](Docs/archive/) | Historical pre-refactor notes |
