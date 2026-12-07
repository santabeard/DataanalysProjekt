"""Getting data in shape: files, table names, choosing patients, and the cleaning steps SWED and
UU share.

    from shared.data import train_clean_path, first_vitals, VITALS

Sections:
  constants    the vitals, the 30-day window, the patient ID column per source
  files        guard_output, atomic_write, read_subset
  tables       size_label, train_clean_path, train_clean_label, split_file, source_of
  outputs      run_id, output_path, posterior_outputs, posterior_paths
  patients     sample_patients, split_by_hash, split_by_shuffle, parse_ratio
  build        first_vitals, complaint_rows, assign_diag_class, first_within_30d, codes_within_30d
"""
import hashlib
import os
import re
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from shared.paths import DATA, MODELS, ROOT, TRAIN, UU_DATA
from shared.report import log

# ----------------------------------------------------------------------------- constants
# The 6 vitals, by SNOMED ID. SWED_subset.py writes these IDs into vitals_snomed.
VITAL_SNOMED = {
    "271649006": "systolic_bp",
    "271650006": "diastolic_bp",
    "284032008": "spo2",
    "56342008": "temperature",
    "65653002": "pulse",
    "86290005": "resp_rate",
}
# spo2 284032008 has two types of measurments spo2 and spo2 on oxygen gas, they are mapped the the
# same code since that is how they are mapped in the SNOMED mapping. 

# Consciousness (SNOMED 6942003) is not used: SWED records it on RETTS and NEWS scales, UU as AVPU,
# with no shared scale (decision in PIPELINE.md section 15).

# SpO2 is split by oxygen: a reading taken on extra oxygen goes to vital_spo2_on_oxygen, every other
# SpO2 reading to vital_spo2. SWED marks it in the term name; UU by an oxygen flow above 0 l/min.
SPO2_ON_OXYGEN = "spo2_on_oxygen"
VITALS = sorted([*VITAL_SNOMED.values(), SPO2_ON_OXYGEN])  # vital_* columns, SpO2 split by oxygen

WINDOW_DAYS = 30  # diagnosis and death count from day 0 to day 30 after the arrival date

PATIENT_ID = {"SWED": "lopnr_swed", "UU": "PersonId"}
TRAIN_CLEAN_SUFFIX = {"UU": "_uu_train_clean.parquet", "SWED": "_train_clean.parquet"}

ICD10_CHAPTERS = [  # WHO ICD-10 chapter ranges, by first three characters
    ("A00", "B99", "infectious"), ("C00", "D48", "neoplasm"), ("D50", "D89", "blood_immune"),
    ("E00", "E90", "endocrine_metabolic"), ("F00", "F99", "mental_behavioural"),
    ("G00", "G99", "nervous_system"), ("H00", "H59", "eye"), ("H60", "H95", "ear"),
    ("I00", "I99", "circulatory"), ("J00", "J99", "respiratory"), ("K00", "K93", "digestive"),
    ("L00", "L99", "skin"), ("M00", "M99", "musculoskeletal"), ("N00", "N99", "genitourinary"),
    ("O00", "O99", "pregnancy_childbirth"), ("P00", "P96", "perinatal"), ("Q00", "Q99", "congenital"),
    ("R00", "R99", "symptoms_signs"), ("S00", "T98", "injury_poisoning"),
    ("U00", "U99", "special_purposes"), ("V01", "Y98", "external_causes"),
    ("Z00", "Z99", "health_status_factors"),
]
ICD10_CHAPTER_NUMBER = {  # WHO chapter numbers I-XXII, as the ED Atlas names its chapter targets ('09')
    "infectious": "01", "neoplasm": "02", "blood_immune": "03", "endocrine_metabolic": "04",
    "mental_behavioural": "05", "nervous_system": "06", "eye": "07", "ear": "08", "circulatory": "09",
    "respiratory": "10", "digestive": "11", "skin": "12", "musculoskeletal": "13", "genitourinary": "14",
    "pregnancy_childbirth": "15", "perinatal": "16", "congenital": "17", "symptoms_signs": "18",
    "injury_poisoning": "19", "external_causes": "20", "health_status_factors": "21", "special_purposes": "22",
}


# ----------------------------------------------------------------------------- files
def guard_output(path):
    """Exit if path is inside the raw data folders: outputs must never land there."""
    p = Path(path).expanduser().resolve()
    for src in (ROOT / "data" / "raw", DATA, UU_DATA):
        src = src.expanduser().resolve()
        if p == src or src in p.parents:
            sys.exit(f"refusing to write to {path}: it is inside the raw data folder {src}")


@contextmanager
def atomic_write(dst):
    """Yield a temporary path next to dst; it gets dst's name only when the block finishes.

    A crashed run leaves no half-written file under the final name, so reruns can skip finished
    files. On an error the temporary file is removed.

        with atomic_write(dst) as tmp, pq.ParquetWriter(tmp, schema) as writer: ...
    """
    dst = Path(dst)
    tmp = dst.with_suffix(".tmp")
    try:
        yield tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.rename(dst)


def read_subset(subset_dir, prefix, table, columns):
    """One subset table: <subset_dir>/<prefix>_<table>.parquet, e.g. prefix '500K_SUB' or '100K_UU_SUB'."""
    return pd.read_parquet(Path(subset_dir) / f"{prefix}_{table}.parquet", columns=columns)


# ----------------------------------------------------------------------------- tables
def size_label(n):
    """100000 -> '100K', 500 -> '500', 1500 -> '1500'. Exact, so two sizes never share a label."""
    return f"{n // 1000}K" if n % 1000 == 0 else str(n)


def train_clean_path(arg=None, default_source="UU", train_dir=TRAIN):
    """A train_clean file, as a string, from a path or a label.

      path                 used as given
      '100K'               <train_dir>/100K_uu_train_clean.parquet with default_source UU
      'swed:500K'          <train_dir>/500K_train_clean.parquet ('uu:100K' picks UU)
      None or 'swed:'      the only file of that source in train_dir; exits if there are 0 or several
    """
    if arg and (arg.endswith(".parquet") or Path(arg).exists()):
        return str(arg)
    src, _, label = (arg or "").rpartition(":")
    src = (src or default_source).upper()
    if src not in TRAIN_CLEAN_SUFFIX:
        sys.exit(f"unknown source '{src}' in '{arg}': use uu:<label> or swed:<label>")
    suffix, train_dir = TRAIN_CLEAN_SUFFIX[src], Path(train_dir)
    if label:
        path = train_dir / f"{label}{suffix}"
        if not path.exists():
            sys.exit(f"no table {path} for '{arg}'; give a path, or set SWED_TRAIN to the train_clean folder")
        return str(path)
    found = sorted(p for p in train_dir.glob(f"*{suffix}")
                   if src == "UU" or not p.name.endswith(TRAIN_CLEAN_SUFFIX["UU"]))
    if len(found) != 1:
        names = ", ".join(p.name for p in found) or "none"
        sys.exit(f"{src}: found {len(found)} train_clean files in {train_dir} ({names}); name one with a label")
    return str(found[0])


def train_clean_label(path):
    """'.../100K_uu_train_clean.parquet' -> '100K' (the UU suffix is tried first)."""
    name = Path(path).name
    for suffix in TRAIN_CLEAN_SUFFIX.values():
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return Path(path).stem


def split_file(split, source, side, train_dir=TRAIN):
    """A file written by train_test_split.py, as a string.

    split is '<seed>/<ratio>', e.g. '42/80_20' (or '42/80/20'), source UU or SWED, side train or test:
      '42/80_20', 'UU', 'test'   <train_dir>/42_train_test_split/UU/80_20_uu_test.parquet
    """
    seed, _, ratio = str(split).partition("/")
    if not seed.isdigit() or not ratio:
        sys.exit(f"bad split '{split}': give <seed>/<ratio>, e.g. 42/80_20")
    train_pct, test_pct = parse_ratio(ratio)
    src = source.upper()
    path = Path(train_dir) / f"{seed}_train_test_split" / src / f"{train_pct}_{test_pct}_{src.lower()}_{side}.parquet"
    if not path.exists():
        sys.exit(f"no split file {path}; make it with: sbatch src/batch/split.sbatch --seed {seed} --ratio {train_pct}/{test_pct}")
    return str(path)


# ----------------------------------------------------------------------------- outputs
def run_id():
    """The Slurm job id, or the time when not run by Slurm: makes output names unique."""
    return os.environ.get("SLURM_JOB_ID") or datetime.now().strftime("%Y%m%d-%H%M%S")


def output_path(folder, name):
    """<folder>/<name>, creating the folder."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    return Path(folder) / name


def posterior_outputs(target, out, stem, models_dir=MODELS):
    """{'death': path, 'diag': path} for --target death | diag | both: <models_dir>/<stem>_<kind>_<job id>.npz.
    --out names the file instead, so it goes with one target only."""
    kinds = ["death", "diag"] if target == "both" else [target]
    if out and len(kinds) > 1:
        sys.exit("--out names one file: with --target both, leave it out")
    return {k: Path(out) if out else output_path(models_dir, f"{stem}_{k}_{run_id()}.npz") for k in kinds}


def posterior_paths(arg, models_dir=MODELS):
    """The posterior .npz files to score: a path, or every <models_dir>/*_<id>.npz of a training job id
    (a job with --target both made a death and a diag posterior)."""
    if not str(arg).isdigit():
        if not Path(arg).exists():
            sys.exit(f"no posterior {arg}")
        return [str(arg)]
    found = sorted(Path(models_dir).glob(f"*_{arg}.npz"))
    if not found:
        sys.exit(f"job {arg}: no posterior *_{arg}.npz in {models_dir}; give the path instead")
    return [str(p) for p in found]


def source_of(columns):
    """("SWED", "lopnr_swed") or ("UU", "PersonId"), from a table's columns."""
    return ("SWED", PATIENT_ID["SWED"]) if PATIENT_ID["SWED"] in columns else ("UU", PATIENT_ID["UU"])


# ----------------------------------------------------------------------------- patients
def sample_patients(ids, n, seed):
    """n of the patient IDs, drawn without replacement with the seed, sorted. Exits if n is too many."""
    ids = np.asarray(ids)
    if n > len(ids):
        sys.exit(f"asked for {n} patients but only {len(ids)} exist")
    return np.sort(np.random.default_rng(seed).choice(ids, size=n, replace=False))


def split_by_hash(patients, source, salt, test_frac):
    """'train' / 'test' per row, from a hash of (salt, source, patient ID).

    Depends on nothing else, so a patient is on the same side in every file and sample size.
    Used by the models (shared.models.SPLIT)."""
    ids = pd.Series(patients).reset_index(drop=True)
    ids = ids.astype("int64").astype(str) if pd.api.types.is_float_dtype(ids) else ids.astype(str)
    uniq = pd.unique(ids)
    u = np.array([int.from_bytes(hashlib.sha256(f"{salt}|{source}|{i}".encode()).digest()[:8], "big")
                  for i in uniq], dtype=float) / 2.0 ** 64
    side = pd.Series(np.where(u < test_frac, "test", "train"), index=uniq)
    return ids.map(side).to_numpy()


def split_by_shuffle(ids, test_pct, seed):
    """The test patients: the sorted unique IDs shuffled with the seed, the first test_pct percent.

    Depends on which patients are in the file. Used by train_test_split.py."""
    ids = np.sort(pd.unique(np.asarray(ids)))
    n_test = int(round(len(ids) * test_pct / 100))
    return np.sort(np.random.default_rng(seed).permutation(ids)[:n_test])


def parse_ratio(text):
    """'80/20', '80:20', '80-20', '80' or '0.8' -> (train %, test %), whole percents."""
    nums = [float(x) for x in re.split(r"[/:\-_ ]+", text.strip()) if x]
    if len(nums) == 1:
        train = nums[0] * 100 if nums[0] < 1 else nums[0]
        nums = [train, 100 - train]
    if len(nums) != 2 or abs(sum(nums) - 100) > 1e-9 or not 0 < nums[1] < 100:
        sys.exit(f"bad ratio '{text}': give train/test in percent summing to 100, e.g. 80/20")
    if any(n != int(n) for n in nums):
        sys.exit(f"bad ratio '{text}': use whole percents, e.g. 75/25")
    return int(nums[0]), int(nums[1])


# ----------------------------------------------------------------------------- build
def icd10_chapter(code):
    """'I219' -> 'circulatory'. Block ranges like 'C15-C26' use their start code."""
    head = code.split("-")[0].strip().upper()[:3]
    if len(head) == 3 and head[0].isalpha() and head[1:].isdigit():
        for start, end, name in ICD10_CHAPTERS:
            if start <= head <= end:
                return name
    return "unknown"


def complaint_codes(raw):
    """'x [123]+y [456]' -> ['123', '456']: the first [sctid] in each '+'-separated part."""
    return [m.group(1) for part in raw.split("+") if (m := re.search(r"\[(\d+)\]", part))]


def first_vitals(visits, meas, key, arrival, minutes):
    """Add vital_* columns: per visit and vital, the first reading in [arrival - 60 min, arrival + minutes].

    visits: ed_visit_id, key, arrival, minutes. meas: key, datetime_analysis, vital, value_num.
    """
    j = visits[["ed_visit_id", key, arrival, minutes]].merge(meas, on=key)
    start = j[arrival] - pd.Timedelta(minutes=60)
    end = j[arrival] + pd.to_timedelta(j[minutes], unit="m")
    j = j[(j["datetime_analysis"] >= start) & (j["datetime_analysis"] <= end)]
    first = j.sort_values("datetime_analysis").drop_duplicates(["ed_visit_id", "vital"])
    vitals = first.pivot(index="ed_visit_id", columns="vital", values="value_num").reindex(columns=VITALS)
    visits = visits.join(vitals.add_prefix("vital_"), on="ed_visit_id")
    for v in VITALS:
        log(f"  vital_{v}: {visits[f'vital_{v}'].notna().mean():.1%} of visits")
    return visits


def complaint_rows(visits, raw_col, min_count):
    """One row per complaint, plus one-hot complaint_bucket_* columns.

    raw_col holds "text [sctid]" or "a [x]+b [y]". A visit with two complaints becomes two
    rows weighted 0.5 each; a visit with none gets complaint "none". Codes rarer than
    min_count become "other_complaint" in the buckets.
    """
    raw = visits[raw_col]
    codes = {s: complaint_codes(s) for s in raw.dropna().unique()}
    sct1 = raw.map({s: c[0] for s, c in codes.items() if c})
    sct2 = raw.map({s: c[1] for s, c in codes.items() if len(c) > 1})
    two = sct2.notna()

    primary = visits.assign(complaint_sctid=sct1.fillna("none"), complaint_role="primary",
                            complaint_weight=1.0 - 0.5 * two)
    secondary = visits[two].assign(complaint_sctid=sct2[two], complaint_role="secondary", complaint_weight=0.5)
    rows = pd.concat([primary, secondary], ignore_index=True).sort_values(["ed_visit_id", "complaint_role"])
    log(f"complaint rows: {len(visits):,} visits, {int(two.sum()):,} with two complaints -> {len(rows):,} rows")

    counts = rows["complaint_sctid"].value_counts()
    vocab = set(counts.index[counts >= min_count]) | {"none"}
    bucket = rows["complaint_sctid"].where(rows["complaint_sctid"].isin(vocab), "other_complaint")
    rows = pd.concat([rows, pd.get_dummies(bucket, prefix="complaint_bucket")], axis=1)
    log(f"complaint vocabulary: {len(vocab) - 1:,} codes with >= {min_count} occurrences")
    return rows


def assign_diag_class(visits, min_count):
    """diag_class: NODIAG if no diagnosis, the Hdia code if it occurs >= min_count times,
    otherwise other_<ICD-10 chapter>. Needs diag_hdia_first / diag_hdia_any."""
    hdia_counts = visits["diag_hdia_first"].value_counts()
    own_class = hdia_counts.index[hdia_counts >= min_count]
    chapter = visits["diag_hdia_first"].map({c: icd10_chapter(c) for c in hdia_counts.index})
    diag_class = ("other_" + chapter).where(~visits["diag_hdia_first"].isin(own_class), visits["diag_hdia_first"])
    visits["diag_class"] = diag_class.where(visits["diag_hdia_any"], "NODIAG")
    log(f"diag_class: {len(own_class):,} Hdia codes with >= {min_count} visits get their own class")
    return visits


def first_within_30d(visits, registry, date_col, key="lopnr_swed"):
    """Per visit, the earliest registry row dated 0-30 days after the arrival date (day 0 included)."""
    registry = registry.dropna(subset=[date_col]).copy()
    registry[date_col] = pd.to_datetime(registry[date_col])
    j = visits[["ed_visit_id", key, "arrival_date"]].merge(registry, on=key)
    j = j[(j[date_col] >= j["arrival_date"]) & (j[date_col] <= j["arrival_date"] + pd.Timedelta(days=WINDOW_DAYS))]
    j = j.assign(days=(j[date_col] - j["arrival_date"]).dt.days)
    return j.sort_values(date_col).drop_duplicates("ed_visit_id").set_index("ed_visit_id")


def codes_within_30d(visits, registry, date_col, code_cols, key="lopnr_swed"):
    """Per visit, every distinct diagnosis code on registry rows dated 0-30 days after the arrival
    date (day 0 included), from any of code_cols: a sorted list, empty if none.

    This is the ED-Atlas outcome definition: a diagnosis belongs to a visit by time alone, any code
    position counts, and a later ED visit's window may overlap this one. Codes are kept as recorded
    (R and Z codes included; the Atlas has none, so drop them when building Atlas targets)."""
    registry = registry.dropna(subset=[date_col]).reset_index(drop=True)
    dates = pd.to_datetime(registry[date_col])
    j = visits[["ed_visit_id", key, "arrival_date"]].merge(
        pd.DataFrame({key: registry[key], "date": dates, "row": registry.index}), on=key)
    j = j[(j["date"] >= j["arrival_date"]) & (j["date"] <= j["arrival_date"] + pd.Timedelta(days=WINDOW_DAYS))]
    # melt only the rows inside some window, so the 30 code columns are never joined to every visit
    rows = registry.loc[j["row"].unique(), code_cols].rename_axis("row").reset_index()
    long = rows.melt(id_vars="row", value_name="code")[["row", "code"]].dropna()
    long["code"] = long["code"].str.strip()
    long = long[long["code"] != ""]
    pairs = j[["ed_visit_id", "row"]].merge(long, on="row").drop_duplicates(["ed_visit_id", "code"])
    lists = pairs.sort_values("code").groupby("ed_visit_id")["code"].agg(list)
    return visits["ed_visit_id"].map(lists).apply(lambda v: v if isinstance(v, list) else [])
