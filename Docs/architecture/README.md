# Repository architecture and dependencies

This directory is the fast orientation map for the repository. It is generated from the tracked
files on `main`, with branch-only modules shown explicitly as dashed nodes.

| Diagram | Use it for |
|---|---|
| [`repo-overview.svg`](repo-overview.svg) | High-level data flow: sources, pipeline, analyses, outputs, docs |
| [`repo-dependencies.svg`](repo-dependencies.svg) | Detailed module imports, file reads/writes, tests, and documentation links |

Graphviz sources are [`repo-overview.dot`](repo-overview.dot) and
[`repo-dependencies.dot`](repo-dependencies.dot). The same overview is embedded in the root
[`README.md`](../../README.md).

## How to read the diagrams

| Style | Meaning |
|---|---|
| Solid black edge | Python import or direct call |
| Blue edge | Data flow: one script/file writes what another reads |
| Grey dotted edge | Documentation link or notebook/result relationship |
| Orange dashed node/edge | Branch-only module on `Feat/Evaluation-pipeline`; not present on `main` |
| Red dashed node/edge | Broken reference: a file or script that does not exist on `main` |
| Cylinder | Data file or dataset |
| Folder | Directory or output bundle |
| Note | Markdown documentation |

## Current repository map

| Area | Entry point | Reads | Writes | Notes |
|---|---|---|---|---|
| Shared pipeline helpers | `src/core/data_pipeline/common.py` | Environment variables | – | Paths, SNOMED vital map, UU measurement map, raw-output guard |
| SWED subset | `src/core/data_pipeline/SWED/SWED_subset.py` | `raw/swed_data/copy_*.parquet`, `Docs/data_info/swed_lab_meas_to_snomed.csv` | `data/interim/<label>_SUB_*`, sample CSV | Patient-level sampling, vitals SNOMED tagging |
| SWED build | `src/core/data_pipeline/SWED/SWED_build_train_clean.py` | SWED subset files | `data/train/<label>_train_clean.parquet` | Joins vitals, diagnoses, deaths; builds targets |
| SWED checks | `src/core/data_pipeline/SWED/SWED_check_train_clean.py` | A `train_clean` table | Screen/log | Verifies design rules |
| SWED synthetic summary | `src/core/data_pipeline/SWED/SWED_synthetic_info.py` | SWED `train_clean` | `data/interim/<label>_synthetic_info.json` | Privacy-guarded summary |
| UU subset | `src/core/data_pipeline/UU/UU_subset.py` | `raw/uu_data/copy_*.parquet`, `Docs/data_info/complaints_combined.csv` | `data/interim/<label>_UU_SUB_*` | Maps complaints and vitals to SNOMED |
| UU build | `src/core/data_pipeline/UU/UU_build_train_clean.py` | UU subset files + shared SWED rules | `data/train/<label>_uu_train_clean.parquet` | Same target rules as SWED |
| Slurm wrappers | `SWED/batch/*.sbatch`, `UU/batch/*.sbatch` | – | Logs | Bianca job entry points |
| Synthetic CSV generator | `src/core/data_pipeline/synthetic/generate_data.py` | Missing files, see below | `Data/synth/<size>_<seed>_<date>.csv` | Broken on `main` |
| Missingness analysis | `src/core/missingness_detection/{simulate_data,run_analysis,bayes_missing}.py` | Synthetic EHR data | `Data/missingness_detection/`, `Results/missingness_detection/` | Pure numpy/scipy Gibbs sampler |
| Hospital comparison | `src/evaluation/{simulate_hospital,bayes_missing_h,run_hospital_comparison}.py` | Synthetic hospital data | `Data/evaluation/data_h/`, `Results/evaluation/results_h/` | Current on `main` |
| ED Atlas | `src/resources/ed_atlas/` | Shipped `.npz` posteriors | `~/.cache/ed_atlas/` | Resource package, not produced by the pipeline |
| Tests | `Tests/.gitkeep` | – | – | Placeholder on `main` |

The authoritative pipeline details, including every design decision and environment variable, are
in [`src/core/data_pipeline/PIPELINE.md`](../../src/core/data_pipeline/PIPELINE.md).

## Branch-only evaluation pipeline

These modules are not on `main`. They live on `Feat/Evaluation-pipeline` and are drawn as orange
dashed nodes in the detailed diagram:

- `src/orchestrator.py`
- `src/evaluation/{evaluator,metrics,plots,posterior,calibration_slope}.py`
- `src/shared/{models,sampling}.py`
- `Tests/test_evaluator.py`, `Tests/test_orchestrator.py`
- `Docs/evaluation/FLOW.md`
- evaluation scoreboards and calibration/ROC outputs under `Results/evaluation/`

The main branch still contains metric definitions in
[`Docs/evaluation/METRICS.md`](../evaluation/METRICS.md), but the code that implements the
orchestrated comparison is branch-only.

## Known stale or broken references

- **`synthetic/generate_data.py` is broken on `main`.** It imports
  `src/core/data_pipeline/synthetic/synth_subset_5k.py` and runs
  `src/core/data_pipeline/02_build.py`; both were deleted in the data-pipeline refactor.
  The script also defaults `--ref` to `Data/data_info`, while the tracked reference maps are in
  `Docs/data_info`.
- **`Data/synth/synth_subset_5k/` and `synth_subset_50k/` are legacy fixtures.** They were made by
  the removed pre-refactor generator. No current script on `main` consumes them directly.
  `Results/data_pipeline/built_synth_subset_50k/` is a retained legacy build output.
- **`Tests/` is a placeholder on `main`.** Real tests are on `Feat/Evaluation-pipeline`.
- **Case-sensitive filesystems:** the committed tree uses `Data/` and `Docs/`, while pipeline code
  defaults to lowercase `data/` and `docs/`. This works on macOS, but on Linux/Bianca set
  `SWED_DATA`, `UU_DATA`, `SWED_INTERIM`, `SWED_TRAIN`, and `SWED_REF` explicitly.

Historical pre-refactor notes are kept in [`Docs/archive/`](../archive/) with historical banners.
They are not instructions for the current pipeline.

## Regenerating the diagrams

From the repository root, after editing either `.dot` file:

```bash
dot -Tsvg Docs/architecture/repo-overview.dot -o Docs/architecture/repo-overview.svg
dot -Tsvg Docs/architecture/repo-dependencies.dot -o Docs/architecture/repo-dependencies.svg
```

Graphviz is the only tool needed. If you want PNG copies for a slide deck:

```bash
dot -Tpng -Gdpi=180 Docs/architecture/repo-overview.dot -o Docs/architecture/repo-overview.png
dot -Tpng -Gdpi=180 Docs/architecture/repo-dependencies.dot -o Docs/architecture/repo-dependencies.png
```

Update the `.dot` sources when modules move, are renamed, or change status between `main` and a
feature branch. Keep the legend and the status notes in this README in sync.
