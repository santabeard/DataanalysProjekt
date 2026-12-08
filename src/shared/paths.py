"""Every folder the src/ scripts use, defined once.

Scripts never work out a path from their own location; they import it from here:

    from shared.paths import TRAIN, ATLAS

Each folder can be overridden with an environment variable (e.g. on the cluster).
To make src/ importable (shared.*, core.data_pipeline.common, ...), a script starts with the same
three lines everywhere. They look for the folder that holds shared/paths.py, so they keep working
wherever the script is moved:

    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
"""
import os
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]  # src/  (the only place a folder depth is counted)
ROOT = SRC.parent                          # the repo root


def _env(name, default):
    return Path(os.environ.get(name, default))


DATA = _env("SWED_DATA", ROOT / "data" / "raw" / "swed_data")    # SWED source tables, read-only
UU_DATA = _env("UU_DATA", ROOT / "data" / "raw" / "uu_data")      # UU source tables, read-only
INTERIM = _env("SWED_INTERIM", ROOT / "data" / "interim")         # everything produced that is not model-ready
TRAIN = _env("SWED_TRAIN", ROOT / "data" / "train")               # model-ready tables and train/test splits
MODELS = _env("MODELS", ROOT / "data" / "models")                 # trained posteriors, <model>_<job id>.npz
SCORES = _env("SCORES", ROOT / "data" / "scores")                 # scoring metric tables, <posterior>_on_<table>_<job id>.csv
REF = _env("SWED_REF", ROOT / "docs" / "data_info")               # reference files (SNOMED maps, complaints)
WORK = _env("SWED_WORK", Path.cwd())                              # where out/exclude_lopnr.csv lives
ATLAS = _env("ATLAS", SRC / "resources" / "ed_atlas" / "data" / "atlas_mortality_posterior.npz")
ATLAS_DIAG = _env("ATLAS_DIAG", SRC / "resources" / "ed_atlas" / "data" / "atlas_diagnosis_posterior.npz")
SIM_DATA = _env("SIM_DATA", ROOT / "Data")                        # simulation studies' made-up data
RESULTS = _env("RESULTS", ROOT / "Results")                       # simulation studies' figures and tables

#Bianca shared path /proj/nobackup/sens2020598/bayesian_addon