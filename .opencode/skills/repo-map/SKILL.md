---
name: repo-map
description: Navigate the DataanalysProjekt repository. Use when asked where code lives, how the SWED/UU pipeline or missingness/evaluation code fits together, which modules are branch-only, or how to run current commands.
---

# DataanalysProjekt repo map

Use this skill to orient quickly and avoid stale paths from the pre-refactor pipeline.

## Start here

1. `Docs/architecture/README.md` — module table, legend, legacy and branch-only notes.
2. `Docs/architecture/repo-overview.svg` — high-level data flow.
3. `Docs/architecture/repo-dependencies.svg` — imports, file reads/writes, docs links.
4. `src/core/data_pipeline/PIPELINE.md` — authoritative pipeline design and environment variables.

The Graphviz sources are `Docs/architecture/repo-overview.dot` and
`Docs/architecture/repo-dependencies.dot`. Re-render after changing architecture:

```bash
python3 Docs/architecture/render.py
```

## Current main paths

- SWED subset/build/check/synthetic summary: `src/core/data_pipeline/SWED/`
- UU subset/build: `src/core/data_pipeline/UU/`
- Synthetic SWED generator: `src/core/data_pipeline/synthetic/{generate_raw,generate_data}.py`
- Shared pipeline helpers: `src/core/data_pipeline/common.py`
- Missingness sampler/analysis: `src/core/missingness_detection/`
- Hospital comparison on main: `src/evaluation/`
- ED Atlas package: `src/resources/ed_atlas/` with posteriors in `data/`
- Environment check: `src/shared/check_env.py`
- Data: `Data/`; results: `Results/`; docs/notebooks: `Docs/`

## Branch-only on Feat/Evaluation-pipeline

Do not assume these exist on `main`:

- `src/orchestrator.py`
- `src/evaluation/{evaluator,metrics,plots,posterior,calibration_slope}.py`
- `src/shared/{models,sampling}.py`
- `Tests/test_evaluator.py`, `Tests/test_orchestrator.py`
- `Docs/evaluation/FLOW.md`
- evaluation scoreboards/calibration/ROC outputs under `Results/evaluation/`

`Tests/` on `main` contains only a placeholder; there is no test command on `main`.

## Legacy

- `Data/synth/synth_subset_5k/` and `synth_subset_50k/` are legacy fixtures, not current pipeline
  input. `Results/data_pipeline/built_synth_subset_50k/` is a retained legacy output.
- `Docs/archive/` and legacy docs with historical banners describe deleted pre-refactor scripts.
- The old `02_build.py` is gone. The current synthetic generator joins vitals directly and must not
  be changed back to depend on it.

## Commands

```bash
export PYTHONPATH=src
PYTHONPATH=src python3 src/shared/check_env.py

cd src/core/data_pipeline/SWED
python3 SWED_subset.py --n 5000
python3 SWED_build_train_clean.py --label 5K
python3 SWED_check_train_clean.py 5K

cd ../UU
python3 UU_subset.py --n 5000
python3 UU_build_train_clean.py --label 5K

python3 src/core/data_pipeline/synthetic/generate_data.py -n 5000 -s 42

PYTHONPATH=src python3 src/core/missingness_detection/simulate_data.py
PYTHONPATH=src python3 src/core/missingness_detection/run_analysis.py

PYTHONPATH=src python3 src/evaluation/simulate_hospital.py --out Data/evaluation/data_h
PYTHONPATH=src python3 src/evaluation/run_hospital_comparison.py --data-dir Data/evaluation/data_h --out Results/evaluation/results_h --quick

python3 Docs/architecture/render.py
python3 .github/scripts/check_links.py
```

## Gotchas

- Pipeline scripts are one-off scripts, not installed packages. Run them from their own folder, or
  pass the correct path with `PYTHONPATH=src` where appropriate.
- The tree uses uppercase `Data/` and `Docs/`; code defaults use lowercase `data/` and `docs/`.
  On case-sensitive systems set `SWED_DATA`, `UU_DATA`, `SWED_INTERIM`, `SWED_TRAIN`, and
  `SWED_REF`.
- `SWED_DATA` and `UU_DATA` are read-only. Never write into raw folders.
- The label is derived from the patient count: `--n 5000` -> `5K`, `--n 100000` -> `100K`.
- When moving modules, update both `.dot` files and `Docs/architecture/README.md`, then run
  `python3 Docs/architecture/render.py`.
