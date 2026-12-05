# AGENTS.md

Repository guide for coding agents. Start with the diagrams and the authoritative pipeline doc,
then narrow down to the folder you need.

## Fast orientation

- [`README.md`](README.md) — project overview, setup, current commands, embedded architecture diagram
- [`Docs/architecture/README.md`](Docs/architecture/README.md) — module table, Graphviz maps, legacy and branch-only notes
- [`src/core/data_pipeline/PIPELINE.md`](src/core/data_pipeline/PIPELINE.md) — authoritative SWED/UU pipeline design and environment variables
- [`Docs/data_pipeline/README.md`](Docs/data_pipeline/README.md) — short current pipeline commands

## Layout

- `src/core/data_pipeline/` — current SWED/UU pipeline. Entry points are `SWED/SWED_subset.py`,
  `SWED/SWED_build_train_clean.py`, `UU/UU_subset.py`, and `UU/UU_build_train_clean.py`.
- `src/core/data_pipeline/synthetic/` — synthetic SWED generator: `generate_raw.py` makes 10 raw
  tables and `generate_data.py` joins them into one CSV per ED visit.
- `src/core/missingness_detection/` — missing-data Gibbs sampler and analysis.
- `src/evaluation/` — current hospital/missingness comparison on `main`.
- `src/resources/ed_atlas/` — ED Atlas package; posteriors are tracked in `data/`.
- `Docs/` — documentation, notebooks, architecture diagrams, and historical archive.
- `Data/` — inputs, fixtures, and synthetic data.
- `Results/` — generated outputs.
- `Tests/` — placeholder on `main`; real tests are on `Feat/Evaluation-pipeline`.

## Commands

```bash
# Environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
PYTHONPATH=src python3 src/shared/check_env.py

# SWED pipeline (run from its folder)
cd src/core/data_pipeline/SWED
python3 SWED_subset.py --n 5000
python3 SWED_build_train_clean.py --label 5K
python3 SWED_check_train_clean.py 5K
python3 SWED_synthetic_info.py --label 5K

# Missingness analysis
PYTHONPATH=src python3 src/core/missingness_detection/simulate_data.py
PYTHONPATH=src python3 src/core/missingness_detection/run_analysis.py

# Hospital comparison
PYTHONPATH=src python3 src/evaluation/simulate_hospital.py --out Data/evaluation/data_h
PYTHONPATH=src python3 src/evaluation/run_hospital_comparison.py --data-dir Data/evaluation/data_h --out Results/evaluation/results_h --quick

# Synthetic data
python3 src/core/data_pipeline/synthetic/generate_data.py -n 5000 -s 42

# Diagram regeneration and check
python3 Docs/architecture/render.py
python3 Docs/architecture/render.py --check
python3 .github/scripts/check_links.py
```

There is no test command on `main`; `Tests/` is empty. On `Feat/Evaluation-pipeline`, use
`PYTHONPATH=src python -m pytest -q Tests`.

## Before merging a PR

- If modules, data folders, documentation, or branch-only status changed, update both `.dot`
  sources and `Docs/architecture/README.md`.
- Run `python3 Docs/architecture/render.py` and commit the updated SVGs.
- Run `python3 .github/scripts/check_links.py`.
- If synthetic generation changed, run a small smoke test such as
  `python3 src/core/data_pipeline/synthetic/generate_data.py -n 20 -s 42 -o /tmp/synth-check --overwrite`.
- CI repeats these checks, but it cannot infer architecture changes. The PR author must update the
  curated diagrams.

## Gotchas

- The synthetic generator is self-contained: `generate_data.py` calls `synthetic/generate_raw.py`
  and links vitals directly. Do not restore `data_pipeline/02_build.py` or add a `--ref` dependency.
- The committed `Data/synth/synth_subset_5k/` and `synth_subset_50k/` folders are legacy fixtures.
  They are not produced or consumed by current `main` scripts.
- The orchestrated evaluation pipeline (`src/orchestrator.py`, `evaluation/evaluator.py`,
  `evaluation/metrics.py`, `evaluation/plots.py`, `evaluation/posterior.py`,
  `evaluation/calibration_slope.py`, `shared/models.py`, `shared/sampling.py`, and real tests) is
  branch-only on `Feat/Evaluation-pipeline`.
- The repository uses uppercase `Data/` and `Docs/`; pipeline defaults use lowercase `data/` and
  `docs/`. On case-sensitive systems set `SWED_DATA`, `UU_DATA`, `SWED_INTERIM`, `SWED_TRAIN`, and
  `SWED_REF` explicitly.
- `SWED_DATA` and `UU_DATA` are read-only. Never write outputs into the raw folders.
- `generate_data.py` and the Python pipeline are one-off scripts, not installed packages; run them
  from their own directories or with the correct `PYTHONPATH`.
- `Docs/archive/` and the historical banners in legacy docs describe removed pre-refactor scripts.
  Do not treat them as current instructions.
- When modules move or change branch status, update both `.dot` sources and
  `Docs/architecture/README.md`, then run `python3 Docs/architecture/render.py`.
