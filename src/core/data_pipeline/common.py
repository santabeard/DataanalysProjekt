"""Pipeline-only settings: raw table names and the SWED and UU measurement maps.

    from core.data_pipeline.common import raw_table, UU_MEASUREMENT_SNOMED

Folders are in src/shared/paths.py; the vitals and the helpers both builds use are in
src/shared/data.py. Repo layout:
  data/raw/swed_data/  SWED source tables, read-only (named copy_<table>.parquet)
  data/raw/uu_data/    UU source tables, read-only (named copy_<table>.parquet)
  data/interim/        everything produced that is not model-ready
  data/train/          model-ready tables only
  docs/data_info/      reference files (swed_lab_meas_to_snomed.csv, complaints_combined.csv)
Every path can be overridden with an environment variable, e.g. on the cluster.
"""

import os

from shared.paths import DATA, UU_DATA

RAW_PREFIX = os.environ.get("SWED_RAW_PREFIX", "copy_")  # set to "" where tables have no prefix

# SpO2 on extra oxygen (shared.data.SPO2_ON_OXYGEN): how each source marks it.
SWED_SPO2_ON_OXYGEN_TERMS = ["Saturation med syrgas"]        # SWED term_name
UU_O2_FLOW = ("Indirekt oximetri", "ResultOfMeasurement2")  # UU (NameOfMeasurement, column), l/min > 0

# UU measurements: NameOfMeasurement -> [(result column, SNOMED ID), ...]. Same SNOMED IDs as
# shared.data.VITAL_SNOMED, so UU and SWED end up with the same vital_* columns. UU_subset.py turns
# each row into one reading per pair (Blodtryck -> systolic + diastolic). Names not listed are dropped.
UU_MEASUREMENT_SNOMED = {
    "Blodtryck":         [("ResultOfMeasurement1", "271649006"),   # systolic, mmHg
                          ("ResultOfMeasurement2", "271650006")],  # diastolic, mmHg
    "Puls":              [("ResultOfMeasurement1", "65653002")],   # /min
    "Temperatur":        [("ResultOfMeasurement1", "56342008")],   # °C
    "Indirekt oximetri": [("ResultOfMeasurement1", "284032008")],  # SpO2 %; Result2 = O2 flow, see UU_O2_FLOW
    "Andning":           [("ResultOfMeasurement1", "86290005")],   # /min
}


def raw_table(name):
    """Path of a source table, e.g. 'swed_ed_core' -> data/raw/swed_data/copy_swed_ed_core.parquet."""
    return DATA / f"{RAW_PREFIX}{name}.parquet"


def uu_raw_table(name):
    """Path of a UU source table, e.g. 'edvisit' -> data/raw/uu_data/copy_edvisit.parquet."""
    return UU_DATA / f"{RAW_PREFIX}{name}.parquet"
