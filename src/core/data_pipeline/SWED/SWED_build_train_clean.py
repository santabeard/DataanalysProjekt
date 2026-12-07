#!/usr/bin/env python3
"""Build the model-ready train_clean table from the <N>K_SUB_* subset files.

Implements the decisions in notes/ed_atlas_vitals_pipeline_discussion.tex
(Chapter 3 and Section 3.1), in this order:

  visits     swed_ed_core. Visits with no end time or with ed_inexact_time
             are dropped.
  vitals     The 6 vitals, by the vitals_snomed column SWED_subset.py added to
             both measurement tables. SpO2 is split: "Saturation med syrgas"
             goes to vital_spo2_on_oxygen, other SpO2 readings to vital_spo2.
             The first reading between 60 min before arrival and the visit
             end is kept. No hospital filter.
  diagnosis  The first Hdia code from 0 to 30 days after arrival (local
             Stockholm date, day 30 included). Also diag_codes_30d: every
             distinct code (Hdia and DIAGNOS1-30) dated in that window, as a
             list. This is the ED-Atlas approach: time window only, any position.
  death      date_death_minimp from 0 to 30 days after arrival.
  diag_class NODIAG if no diagnosis. The Hdia code itself if it occurs at
             least --hdia-min-count times. Otherwise other_<ICD-10 chapter>.
  complaints One row per complaint. A visit with two complaints becomes two
             rows weighted 0.5 each; a visit with none gets complaint "none".
             Codes rarer than --complaint-min-count become "other_complaint"
             in the one-hot complaint_bucket_* columns.

    python3 SWED_build_train_clean.py
    python3 SWED_build_train_clean.py --label 50K --hdia-min-count 50
"""

import argparse
from functools import partial
from pathlib import Path

import pandas as pd

# --- find src/ so shared.* and core.* can be imported (folders: shared/paths.py) ---
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from core.data_pipeline.common import SWED_SPO2_ON_OXYGEN_TERMS  # noqa: E402
from shared.data import (SPO2_ON_OXYGEN, VITAL_SNOMED, VITALS, assign_diag_class, codes_within_30d,  # noqa: E402
                         complaint_rows, first_vitals, first_within_30d, guard_output, read_subset)
from shared.paths import INTERIM, TRAIN  # noqa: E402
from shared.report import log  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset-dir", type=Path, default=INTERIM, help="where SWED_subset.py wrote <N>K_SUB_*")
    ap.add_argument("--out-dir", type=Path, default=TRAIN, help="where <N>K_train_clean.parquet goes")
    ap.add_argument("--label", default="500K", help="the <N>K prefix of the subset files")
    ap.add_argument("--hdia-min-count", type=int, default=30)
    ap.add_argument("--complaint-min-count", type=int, default=30)
    args = ap.parse_args()

    read = partial(read_subset, args.subset_dir, f"{args.label}_SUB")  # read(table, columns)

    dst = args.out_dir / f"{args.label}_train_clean.parquet"
    guard_output(dst)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # -- visits ----------------------------------------------------------------
    visits = read("swed_ed_core", ["lopnr_swed", "ed_hospital", "ed_arrival_datetime", "ed_time_total_minutes", "ed_age",
                                   "is_male", "ed_inexact_time", "ed_presented_complaint_std"])
    visits.insert(0, "ed_visit_id", range(len(visits)))
    n_total = len(visits)
    visits = visits[visits["ed_time_total_minutes"].notna() & ~visits["ed_inexact_time"].fillna(False).astype(bool)]
    log(f"visits: {n_total:,} read, {len(visits):,} kept after dropping null end time / inexact time")

    # -- vitals: first reading per vital in [arrival - 60 min, visit end] -------
    meas = []
    for table in ["ehr_karolinska_meas", "ehr_danderyd_lab_meas"]:
        m = read(table, ["lopnr_swed", "datetime_analysis", "vitals_snomed", "value_num", "term_name"])
        m["vital"] = m["vitals_snomed"].map(VITAL_SNOMED)  # labs have vitals_snomed null -> dropped
        m.loc[(m["vital"] == "spo2") & m["term_name"].isin(SWED_SPO2_ON_OXYGEN_TERMS), "vital"] = SPO2_ON_OXYGEN
        meas.append(m.dropna(subset=["vital", "value_num"]).drop(columns=["vitals_snomed", "term_name"]))
    meas = pd.concat(meas, ignore_index=True)
    visits = first_vitals(visits, meas, "lopnr_swed", "ed_arrival_datetime", "ed_time_total_minutes")
    del meas

    # -- diagnosis and death within 30 days -----------------------------------
    visits["arrival_date"] = (visits["ed_arrival_datetime"].dt.tz_convert("Europe/Stockholm")
                              .dt.tz_localize(None).dt.normalize())

    code_cols = ["Hdia"] + [f"DIAGNOS{i}" for i in range(1, 31)]
    patreg = read("sos_patreg_wide", ["lopnr_swed", "INDATUM"] + code_cols)
    diag = first_within_30d(visits, patreg[["lopnr_swed", "INDATUM", "Hdia"]].dropna(subset=["Hdia"]), "INDATUM")
    visits["diag_codes_30d"] = codes_within_30d(visits, patreg, "INDATUM", code_cols)
    log(f"diag_codes_30d: {visits['diag_codes_30d'].str.len().mean():.2f} distinct codes per visit on average")
    del patreg
    visits["diag_hdia_first"] = visits["ed_visit_id"].map(diag["Hdia"])
    visits["diag_hdia_any"] = visits["diag_hdia_first"].notna()

    death = first_within_30d(visits, read("sos_deathreg_wide", ["lopnr_swed", "date_death_minimp", "inexact_death_date"]),
                             "date_death_minimp")
    visits["death_days_to_death"] = visits["ed_visit_id"].map(death["days"])
    visits["death_date_inexact"] = visits["ed_visit_id"].map(death["inexact_death_date"])
    visits["died_30d"] = visits["death_days_to_death"].notna()
    log(f"diagnosed within 30d: {visits['diag_hdia_any'].mean():.1%}, died within 30d: {visits['died_30d'].mean():.2%}")

    # -- diag_class: NODIAG / frequent Hdia code / other_<chapter> -------------
    visits = assign_diag_class(visits, args.hdia_min_count)

    # -- complaints: one row per complaint ------------------------------------
    rows = complaint_rows(visits, "ed_presented_complaint_std", args.complaint_min_count)

    # -- write ----------------------------------------------------------------
    columns = (["ed_visit_id", "lopnr_swed", "ed_hospital", "ed_age", "is_male", "complaint_sctid", "complaint_role", "complaint_weight"]
               + [c for c in rows.columns if c.startswith("complaint_bucket_")]
               + [f"vital_{v}" for v in VITALS]
               + ["died_30d", "death_days_to_death", "death_date_inexact",
                  "diag_hdia_first", "diag_hdia_any", "diag_class", "diag_codes_30d"])
    rows[columns].to_parquet(dst, index=False)
    log(f"wrote {dst} ({len(rows):,} rows x {len(columns)} columns)")


if __name__ == "__main__":
    main()
