# src/shared/: code used by more than one script

## The rule

- **One copy.** A function or constant that two or more files need lives here, once. Never copy a helper into a second file.
- **No script imports another script.** Code that a second folder needs moves here first. One example: UU's build once imported SWED's build script.
- **Paths only from `paths.py`.** No script works out a folder from its own location.
- **Imports go one way:** `paths` → `report` → `data` → `stats` → `models`. A module imports only modules to its left, and never a script.
- **Only modules live here.** Scripts that people run live elsewhere, e.g. `src/tools/check_env.py`.
- **Folder-specific code stays in its folder.** Code that only one folder uses stays there. For example, `core/data_pipeline/common.py` holds the raw table names and the UU measurement map.

## The modules

| Module | Contents | Merged from | Imports from `shared` |
|---|---|---|---|
| `paths.py` | `SRC`, `ROOT`, `DATA`, `UU_DATA`, `INTERIM`, `TRAIN`, `REF`, `WORK`, `ATLAS`, `SIM_DATA`, `RESULTS` | Folder definitions in each script | – |
| `report.py` | `log`, `check`, `style_axes`, plot colours (`INK`, `INK2`, `MUTED`, `GRID`, `SURF`) | `common.log`, `model_common.log`, two `check`s, two plot styles | – |
| `data.py` | **files:** `guard_output`, `atomic_write`, `read_subset`<br>**tables:** `size_label`, `train_clean_path`, `train_clean_label`, `source_of`, `PATIENT_ID`<br>**patients:** `sample_patients`, `split_by_hash`, `split_by_shuffle`, `parse_ratio`<br>**build:** `first_vitals`, `complaint_rows`, `assign_diag_class`, `first_within_30d`, `codes_within_30d`, `icd10_chapter`, `complaint_codes`<br>**constants:** `VITAL_SNOMED`, `SPO2_ON_OXYGEN`, `VITALS`, `WINDOW_DAYS` | io, tables, patients and build helpers (from `common.py`, `SWED_build_train_clean.py`, both subset scripts, `train_test_split.py`, `model_common.py`) | `paths`, `report` |
| `stats.py` | **link:** `sigmoid`, `mean_probability`<br>**fits:** `fit_logistic`, `binomial`, `newton_map`, `laplace_cov`, `logistic_laplace`<br>**metrics:** `auroc`, `log_loss`, `calibration`, `binary_metrics`, `evaluate`, `as_table` | stats and metrics (from `evaluate.py`, `model_common.py`, the simulation and missingness studies) | `report` |
| `models.py` | **Atlas:** `MortalityPosterior`, `atlas_mu_sigma`, `AGE_MIN`/`AGE_MAX`, `OTHER_SCTID`<br>**models 3.1/3.2/3.6:** `SPLIT`, `OUTCOME`, `load_rows`, `fit_vital_spec`, `vital_features`, `fit_base_spec`, `base_features`, `build_design`, `collapse_base`, `save_posterior`/`load_posterior`, `train_info`, `coef_table`<br>**scoring:** `score_visits` | atlas and models (from `atlas_mortality_dryrun.py`, `model_common.py`, both scorers) | `data`, `report`, `stats` |

**Who uses what:**
- **Pipeline scripts:** `data`, `report`, `paths`.
- **Training scripts:** `models`, `stats`.
- **Scorers:** `models`, `stats`.
- **Simulation and missingness studies:** `stats`, `report`.

**If `data.py` grows past about 500 lines,** the build section can move out to `build.py`.

## Two choices still open

- **Two split rules:**
  - `split_by_hash` (models: a patient's side depends only on their ID);
  - `split_by_shuffle` (`train_test_split.py`: a seeded shuffle of the patients in the file).

  They're in one place, but they are still two rules. Using one for everything is an experiment decision, not a tidy-up.
- **`fit_logistic` vs `logistic_laplace`:**
  - `fit_logistic` is plain maximum likelihood on a dense design (calibration, the missingness study);
  - `logistic_laplace` is the Bayesian fit with priors on a sparse, weighted design (models 3.1/3.2/3.6).

  They share `sigmoid`, but each is the right tool for its own job.

## Importing `shared`

Every script starts with the same three lines. They find `src/` wherever the script sits:

```python
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from shared.data import train_clean_path
```

The same lines make the folder's own modules importable as packages, e.g. `from core.data_pipeline.common import raw_table`.
