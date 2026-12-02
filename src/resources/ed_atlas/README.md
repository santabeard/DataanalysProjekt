# ED Atlas

Bayesian logistic regression priors for ED triage. Predicts 30-day diagnosis (930 ICD-10 codes)
and 30-day mortality from age, sex, and presenting complaint (SNOMED CT).

## Usage

Add `src/` to `PYTHONPATH` (or run from a checkout with `PYTHONPATH=src`):

```python
from ed_atlas import EdAtlas

atlas = EdAtlas()
probs = atlas.predict(age=65, is_male=1, sctids=["271594007"])        # (n_icds,)
p_death = atlas.predict_death(age=65, is_male=1, sctids=["271594007"]) # float
mu, sigma = atlas.predict_death_distribution(age=65, is_male=1, sctids=["271594007"])
```

On first run, prediction grids are computed from the shipped posteriors and cached in
`~/.cache/ed_atlas/`. Later runs load from the cache.

## Files

| File | What |
|---|---|
| `__init__.py` | Public exports: `EdAtlas`, `ParameterPosterior` |
| `_lookup.py` | Module code: grid lookup and exact structured posterior access |
| `data/*.npz` | Shipped posteriors: MVN approximation of PyMC MCMC posteriors (<1% error vs samples) |
| `convert_traces.py` | One-off conversion script from PyMC NetCDF traces; not needed at runtime |

The tracked shipped posterior is
`src/resources/ed_atlas/data/atlas_mortality_posterior.npz`. A diagnosis posterior file may be
added from the same conversion process.

## Converting traces

Conversion requires `arviz`, `netcdf4`, and `patsy` (already listed in the project
`requirements.txt`). The script expects its trace inputs (`trace.nc`, `trace_diag_*.nc`) and
`mortality_dummies.parquet` in `src/resources/ed_atlas/`; those large/raw inputs are not tracked
in git. Run from the repository root:

```bash
python src/resources/ed_atlas/convert_traces.py
```

The generated `.npz` files go to `src/resources/ed_atlas/data/`. See the script header for the
exact input/output layout and the structured covariance format.

## Dependencies

Runtime: `numpy`, `polars`. Conversion only: `arviz`, `netcdf4`, `patsy`.
