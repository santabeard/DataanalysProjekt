#!/usr/bin/env python3
"""Generate a synthetic SWED dataset with a chosen number of patients and seed, as one CSV file.

You choose the size and the seed; the script generates the raw tables and writes the result to
Data/synth/ as <size>_<seed>_<date>.csv, e.g. Data/synth/15K_42_2026-11-24.csv.

    python src/core/data_pipeline/synthetic/generate_data.py                       # asks for size and seed
    python src/core/data_pipeline/synthetic/generate_data.py --n-patients 15000 --seed 42
    python src/core/data_pipeline/synthetic/generate_data.py -n 15000 -s 42 --keep-raw
    python src/core/data_pipeline/synthetic/generate_data.py --help

What runs, in order:
    1. generate_raw.py  makes the 10 raw tables (fake patients, visits, vitals, labs, deaths, ...)
    2. this script      links vitals to visits and writes one row per ED visit

The CSV has one row per ED visit:
    ed_visit_id, patient_id, hospital, arrival, age, male, complaint, complaints,
    one column per vital sign (first plausible value in the visit), n_vitals (of temperature,
    systolic blood pressure, pulse), days_to_death, died_30d

From Python (with PYTHONPATH=src):
    from core.data_pipeline.synthetic.generate_data import generate
    path = generate(n_patients=15000, seed=42)

The same size and seed always give exactly the same data. The data is made up: use it to test
code, never as results.
"""

from __future__ import annotations

import argparse
import importlib.util
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

# --- find src/ so shared.* can be imported (folders: shared/paths.py) ---
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from shared.data import size_label  # noqa: E402
from shared.paths import SIM_DATA  # noqa: E402

HERE = Path(__file__).resolve().parent              # this script's own helpers sit next to it
RAW_GENERATOR = HERE / "generate_raw.py"
BUILD_SCRIPT = HERE.parent / "02_build.py"
DEFAULT_OUT = SIM_DATA / "synth"
DEFAULT_REF = SIM_DATA / "data_info"
LAB_MAPS = ["swed_lab_meas_to_snomed.csv", "lab_unit_normalization_07sep2026.csv"]
MAIN_VITALS = ["body_temp", "systolic_bp", "pulse_rate"]  # the 3 vitals the models use
VISIT_BEFORE_MIN = 60
VISIT_FALLBACK_MIN = 24 * 60
PLAUSIBLE = {
    "systolic_bp": (40, 300), "diastolic_bp": (20, 200), "pulse_rate": (20, 250),
    "resp_rate": (3, 80), "body_temp": (30, 44), "spo2": (50, 100), "consciousness": (1, 8),
}


def file_name(n_patients: int, seed: int, day: date | None = None) -> str:
    """The output name, e.g. '15K_42_2026-11-24.csv'."""
    return f"{size_label(n_patients)}_{seed}_{(day or date.today()).isoformat()}.csv"


def _run_generator(n_patients: int, seed: int, raw: Path):
    """Step 1: the 10 raw tables, from main() in generate_raw.py."""
    spec = importlib.util.spec_from_file_location("synthetic_generate_raw", RAW_GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(n_patients, raw, seed)
    return module


def _visit_windows(ed: pd.DataFrame) -> pd.DataFrame:
    """One row per visit: the interval in which a measurement belongs to that visit."""
    w = ed[["lopnr_swed", "ed_visit_id", "ed_arrival_datetime", "ed_time_total_minutes"]].dropna(
        subset=["ed_arrival_datetime"])
    minutes = w["ed_time_total_minutes"].clip(lower=0).fillna(VISIT_FALLBACK_MIN)
    w = w.assign(win_start=w["ed_arrival_datetime"] - pd.Timedelta(minutes=VISIT_BEFORE_MIN),
                 win_end=w["ed_arrival_datetime"] + pd.to_timedelta(minutes, unit="min"))
    return w[["lopnr_swed", "ed_visit_id", "win_start", "win_end"]].sort_values("win_start")


def _link_visits(measurements: pd.DataFrame, windows: pd.DataFrame) -> pd.Series:
    """The ed_visit_id of the latest visit window that contains each measurement."""
    out = pd.Series(pd.NA, index=measurements.index, dtype="Int64")
    has_time = measurements["datetime_analysis"].notna()
    if not has_time.any():
        return out
    left = measurements.loc[has_time, ["lopnr_swed", "datetime_analysis"]].reset_index()
    left = left.sort_values("datetime_analysis")
    left["lopnr_swed"] = left["lopnr_swed"].astype("int64")
    windows = windows.assign(lopnr_swed=windows["lopnr_swed"].astype("int64"))
    left["datetime_analysis"] = left["datetime_analysis"].astype("datetime64[ns, UTC]")
    windows = windows.assign(win_start=windows["win_start"].astype("datetime64[ns, UTC]"),
                             win_end=windows["win_end"].astype("datetime64[ns, UTC]"))
    matched = pd.merge_asof(left, windows, left_on="datetime_analysis", right_on="win_start",
                            by="lopnr_swed", direction="backward")
    inside = matched["datetime_analysis"] <= matched["win_end"]
    out.loc[matched.loc[inside, "index"].to_numpy()] = matched.loc[inside, "ed_visit_id"].astype("int64").to_numpy()
    return out


def _one_row_per_visit(raw: Path, raw_generator) -> pd.DataFrame:
    """Step 2: join the raw tables into one row per ED visit."""
    ed = pd.read_parquet(raw / "swed_ed_core.parquet",
                         columns=["lopnr_swed", "ed_hospital", "ed_arrival_datetime", "ed_age",
                                  "is_male", "ed_presented_complaint_std", "ed_time_total_minutes"])
    ed = (ed.dropna(subset=["lopnr_swed"])
          .sort_values(["lopnr_swed", "ed_arrival_datetime"], kind="stable")
          .reset_index(drop=True))
    ed.insert(0, "ed_visit_id", range(len(ed)))

    codes = ed["ed_presented_complaint_std"].fillna("").astype(str).str.findall(r"\[(\d+)\]")
    df = pd.DataFrame({
        "ed_visit_id": ed["ed_visit_id"].astype("int64"),
        "patient_id": ed["lopnr_swed"].astype("int64"),
        "hospital": ed["ed_hospital"],
        "arrival": ed["ed_arrival_datetime"],
        "age": ed["ed_age"],
        "male": ed["is_male"],
        "complaint": codes.str[0],          # first SNOMED code of the visit
        "complaints": codes.str.join(";"),  # all codes
    })

    concepts = {v[0]: v[-1] for v in raw_generator.VITALS}
    m = pd.concat([
        pd.read_parquet(raw / "ehr_karolinska_meas.parquet",
                        columns=["lopnr_swed", "datetime_analysis", "term_name", "value_num"]),
        pd.read_parquet(raw / "ehr_danderyd_lab_meas.parquet",
                        columns=["lopnr_swed", "datetime_analysis", "term_name", "value_num"]),
    ], ignore_index=True)
    m["concept"] = m["term_name"].map(concepts).replace({"heart_rate": "pulse_rate"})
    m["value_num"] = pd.to_numeric(m["value_num"], errors="coerce")
    m = m[m["concept"].notna() & m["value_num"].notna() & m["datetime_analysis"].notna()].copy()
    m["lopnr_swed"] = m["lopnr_swed"].astype("int64")
    m["ed_visit_id"] = _link_visits(m, _visit_windows(ed))
    m = m[m["ed_visit_id"].notna()].copy()
    m["ed_visit_id"] = m["ed_visit_id"].astype("int64")

    lo = m["concept"].map(lambda c: PLAUSIBLE.get(c, (float("-inf"), float("inf")))[0])
    hi = m["concept"].map(lambda c: PLAUSIBLE.get(c, (float("-inf"), float("inf")))[1])
    m = m[m["value_num"].between(lo, hi)]

    # first plausible value of each vital sign in the visit
    first = (m.sort_values("datetime_analysis")
             .groupby(["ed_visit_id", "concept"])["value_num"].first().unstack())
    df = df.join(first, on="ed_visit_id")
    for c in MAIN_VITALS:
        if c not in df:
            df[c] = float("nan")
    df["n_vitals"] = df[MAIN_VITALS].notna().sum(axis=1)

    # death within 30 days of arrival
    deaths = pd.read_parquet(raw / "sos_deathreg_wide.parquet",
                             columns=["lopnr_swed", "date_death_minimp"]).drop_duplicates("lopnr_swed")
    death = pd.to_datetime(df["patient_id"].map(deaths.set_index("lopnr_swed")["date_death_minimp"]))
    arrival_day = df["arrival"].dt.tz_convert("Europe/Stockholm").dt.tz_localize(None).dt.normalize()
    df["days_to_death"] = (death - arrival_day).dt.days
    df["died_30d"] = df["days_to_death"].between(0, 30).astype(int)
    return df.sort_values(["patient_id", "arrival"]).reset_index(drop=True)


def generate(n_patients: int, seed: int, out: Path | str | None = None, keep_raw: bool = False,
             overwrite: bool = False, day: date | None = None) -> Path:
    """Generate the data and return the path of the CSV, e.g. Data/synth/15K_42_2026-11-24.csv.

    n_patients  number of patients (each has one or more ED visits)
    seed        random seed: the same n_patients and seed always give the same data
    out         folder for the CSV (default Data/synth)
    keep_raw    also save the 10 raw tables as CSV in a folder with the same name
    overwrite   replace the CSV if it already exists
    """
    if n_patients < 1:
        raise ValueError("n_patients must be at least 1")
    out = Path(out or DEFAULT_OUT)
    path = out / file_name(n_patients, seed, day)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists (use --overwrite to replace it)")
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw"
        raw.mkdir()
        print(f"1/2 generating {n_patients:,} patients with seed {seed}")
        raw_generator = _run_generator(n_patients, seed, raw)
        print("2/2 joining into one row per ED visit")
        df = _one_row_per_visit(raw, raw_generator)
        if df[MAIN_VITALS].notna().sum().sum() == 0:
            raise RuntimeError("no vital signs in the result")
        df.to_csv(path, index=False)
        if keep_raw:
            raw_dir = path.with_suffix("")
            raw_dir.mkdir(exist_ok=True)
            for f in sorted(raw.glob("*.parquet")):
                pd.read_parquet(f).to_csv(raw_dir / f"{f.stem}.csv", index=False)

    print(f"done: {path}  ({len(df):,} ED visits, {df['patient_id'].nunique():,} patients, "
          f"{df['died_30d'].sum():,} deaths within 30 days, {path.stat().st_size / 1e6:.1f} MB)")
    return path


def ask_int(question: str, minimum: int) -> int:
    """Ask in the terminal until the answer is a whole number >= minimum."""
    while True:
        try:
            answer = input(question).strip().replace(",", "").replace("_", "")
        except EOFError:
            raise ValueError("no answer given") from None
        if answer.lstrip("-").isdigit() and int(answer) >= minimum:
            return int(answer)
        print(f"  please type a whole number of at least {minimum}, e.g. 15000")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Generate synthetic SWED data (made-up patients) as one CSV: Data/synth/<size>_<seed>_<date>.csv. "
                    "Run it without arguments and it asks for the number of patients and the seed.",
        epilog="examples:  python src/core/data_pipeline/synthetic/generate_data.py            (asks you)\n"
               "           python src/core/data_pipeline/synthetic/generate_data.py -n 15000 -s 42",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--n-patients", type=int, help="number of patients, e.g. 15000 (asked if left out)")
    ap.add_argument("-s", "--seed", type=int, help="random seed, e.g. 42; same seed = same data (asked if left out)")
    ap.add_argument("-o", "--out", type=Path, default=DEFAULT_OUT, help="output folder (default Data/synth)")
    ap.add_argument("--keep-raw", action="store_true",
                    help="also save the 10 raw tables as CSV in a folder named like the file")
    ap.add_argument("--overwrite", action="store_true", help="replace the CSV if it already exists")
    a = ap.parse_args(argv)
    try:
        if a.n_patients is None:
            a.n_patients = ask_int("Number of patients: ", 1)
        if a.seed is None:
            a.seed = ask_int("Seed: ", 0)
        generate(a.n_patients, a.seed, out=a.out, keep_raw=a.keep_raw, overwrite=a.overwrite)
    except (ValueError, FileExistsError, RuntimeError) as e:
        ap.exit(1, f"error: {e}\n")


if __name__ == "__main__":
    main()
