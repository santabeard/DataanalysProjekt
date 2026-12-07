#!/usr/bin/env python3
"""Patient-level subset of the UU tables copy_edvisit and copy_measurements.

Samples N patients (PersonId) from copy_edvisit and writes to data/interim:

  <label>_uu_sample_personid.csv       the sampled PersonIds, reused on rerun
  <label>_UU_SUB_edvisit.parquet        their ED visits: PersonId, ContactId, visit time and
                                        duration, age, sex, complaint, date of death, plus
                                        complaint_snomed (see below)
  <label>_UU_SUB_measurements.parquet   their vitals, one reading per row, with vitals_snomed and
                                        o2_flow (l/min, Indirekt oximetri rows only)
  <label>_UU_SUB_healthcarevisits.parquet  their care contacts (all types): PersonId,
                                        HospitalEpisodeId, AdmissionDate, MainDiagnosis, Type.
                                        The build keeps OV/SV and maps the codes to SWED's level.

complaint_snomed: ED_PresentedComplaint is plain Swedish text. It is mapped through
docs/data_info/complaints_combined.csv (exact text match) into SWED's format,
"text [sctid]" or "a [x]+b [y]" when the mapping gives two codes, so the SWED
complaint handling works unchanged. Complaints with no SNOMED code stay null and are
counted in the log.

vitals_snomed: only the names in UU_MEASUREMENT_SNOMED (core/data_pipeline/common.py) are kept, each
turned into one reading per (result column, SNOMED ID) pair. Blodtryck gives two
readings (systolic, diastolic). Same SNOMED IDs as SWED.

The label is the exact patient count (500 -> "500", 100000 -> "100K"). Finished
files are skipped on rerun (pass --overwrite to redo them).

    python3 UU_subset.py --n 100000
"""

import argparse
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# --- find src/ so shared.* and core.* can be imported (folders: shared/paths.py) ---
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from core.data_pipeline.common import UU_MEASUREMENT_SNOMED, UU_O2_FLOW, uu_raw_table  # noqa: E402
from shared.data import atomic_write, guard_output, sample_patients, size_label  # noqa: E402
from shared.paths import INTERIM, REF  # noqa: E402
from shared.report import log  # noqa: E402

EDVISIT_COLUMNS = ["PersonId", "ContactId", "ED_VisitDateTime", "ED_VisitDuration", "AgeAtED_Visit",
                   "Sex", "ED_PresentedComplaint", "DateOfDeath", "NameEDHospital"]
CARE_COLUMNS = ["PersonId", "HospitalEpisodeId", "AdmissionDate", "MainDiagnosis", "Type"]

BATCH_ROWS = 2_000_000
READ_BUFFER = 64 * 1024 * 1024


def sample_uu_patients(n, seed):
    """n patients of copy_edvisit."""
    ids = pc.unique(pq.read_table(uu_raw_table("edvisit"), columns=["PersonId"])["PersonId"].drop_null()).to_numpy()
    return sample_patients(ids, n, seed)


def complaint_phrase(sctid, text):
    """One mapped code as "text [sctid]", or None when the id is empty."""
    if pd.isna(sctid) or not sctid.strip():
        return None
    sctid = sctid.strip()
    # Some ids are stored as floats in the csv, so they arrive as "123.0".
    if sctid.endswith(".0"):
        sctid = sctid[:-2]
    label = text.strip() if pd.notna(text) else ""
    return f"{label} [{sctid}]".strip()


def complaint_map():
    """Complaint text -> "text [sctid]", or "a [x]+b [y]" when the row has two codes."""
    table = pd.read_csv(REF / "complaints_combined.csv", dtype=str)
    mapped = {}
    for _, row in table.iterrows():
        phrases = [complaint_phrase(row[f"SNOMED_ID{i}_merged"], row[f"SNOMED_ID{i}_text_merged"]) for i in (1, 2)]
        phrases = [phrase for phrase in phrases if phrase]
        complaint = row["Presented_complaint"]
        if phrases and pd.notna(complaint):
            mapped[complaint.strip()] = "+".join(phrases)
    log(f"complaint map: {len(mapped):,} complaint texts with a SNOMED code")
    return mapped


def plain_string_columns(table):
    """Dictionary-encoded columns become plain strings, so pandas gets str, not categorical."""
    for i, field in enumerate(table.schema):
        if pa.types.is_dictionary(field.type):
            table = table.set_column(i, field.name, pc.cast(table.column(i), pa.string()))
    return table


def rows_for_patients(table, ids):
    return table.filter(pc.is_in(table.column("PersonId"), value_set=ids))


def subset_edvisit(ids, dst):
    table = pq.read_table(uu_raw_table("edvisit"), columns=EDVISIT_COLUMNS)
    visits = plain_string_columns(rows_for_patients(table, ids)).to_pandas()

    complaint = visits["ED_PresentedComplaint"].str.strip()
    visits["complaint_snomed"] = complaint.map(complaint_map())
    unmapped = complaint[complaint.notna() & visits["complaint_snomed"].isna()]
    log(f"edvisit: {len(visits):,} visits; complaint mapped to SNOMED for "
        f"{visits['complaint_snomed'].notna().mean():.1%}, no complaint {complaint.isna().mean():.1%}, "
        f"text with no SNOMED code {len(unmapped) / max(len(visits), 1):.1%}")
    for text, n in unmapped.value_counts().head(15).items():
        if n >= 10:  # complaint category names, not patient data
            log(f"  unmapped complaint {text!r}: {n:,} visits")

    with atomic_write(dst) as tmp:
        visits.to_parquet(tmp, index=False)
    log(f"wrote {dst.name}")


def reading_schema(source):
    """One vital reading. o2_flow is l/min on SpO2 and null on every other measurement."""
    return pa.schema([
        ("PersonId", source.field("PersonId").type),
        ("DateTimeOfMeasurement", source.field("DateTimeOfMeasurement").type),
        ("NameOfMeasurement", pa.string()),
        ("source_column", pa.string()),
        ("value_num", pa.float64()),
        ("vitals_snomed", pa.string()),
        ("o2_flow", pa.float64()),
    ])


def oxygen_flow(rows, measurement):
    """l/min on an Indirekt oximetri row; null on every other measurement."""
    name, column = UU_O2_FLOW
    if measurement != name:
        return pa.nulls(rows.num_rows, pa.float64())
    return pc.cast(rows.column(column), pa.float64())


def reading_batch(rows, measurement, column, sctid, flow, schema):
    """One output batch: this result column, its SNOMED id, and the oxygen flow."""
    n = rows.num_rows
    by_name = {
        "PersonId": rows.column("PersonId"),
        "DateTimeOfMeasurement": rows.column("DateTimeOfMeasurement"),
        "NameOfMeasurement": pa.array([measurement] * n, pa.string()),
        "source_column": pa.array([column] * n, pa.string()),
        "value_num": pc.cast(rows.column(column), pa.float64()),
        "vitals_snomed": pa.array([sctid] * n, pa.string()),
        "o2_flow": flow,
    }
    return pa.RecordBatch.from_arrays([by_name[name] for name in schema.names], schema=schema)


def vital_readings(batch, schema):
    """Yield (measurement, result column, batch) for each vital name in this batch.

    Blodtryck yields two batches, systolic and diastolic, from the same rows.
    """
    names = pc.cast(batch.column("NameOfMeasurement"), pa.string())
    for measurement, pairs in UU_MEASUREMENT_SNOMED.items():
        rows = batch.filter(pc.equal(names, pa.scalar(measurement, pa.string())))
        if rows.num_rows == 0:
            continue
        flow = oxygen_flow(rows, measurement)
        for column, sctid in pairs:
            yield measurement, column, reading_batch(rows, measurement, column, sctid, flow, schema)


def measurement_columns():
    result_columns = {column for pairs in UU_MEASUREMENT_SNOMED.values() for column, _ in pairs}
    return ["PersonId", "NameOfMeasurement", "DateTimeOfMeasurement"] + sorted(result_columns | {UU_O2_FLOW[1]})


def subset_measurements(ids, dst):
    pf = pq.ParquetFile(uu_raw_table("measurements"), buffer_size=READ_BUFFER)
    schema = reading_schema(pf.schema_arrow)
    counts = {}
    with atomic_write(dst) as tmp, pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
        for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=measurement_columns()):
            for measurement, column, readings in vital_readings(rows_for_patients(batch, ids), schema):
                writer.write_batch(readings)
                counts[(measurement, column)] = counts.get((measurement, column), 0) + readings.num_rows
    for (measurement, column), n in counts.items():
        log(f"  {measurement} / {column}: {n:,} readings")
    log(f"wrote {dst.name} ({sum(counts.values()):,} readings)")


def schema_with_plain_strings(source, columns):
    """Dictionary and large-string columns as plain string, so batches can be appended."""
    types = []
    for name in columns:
        field_type = source.field(name).type
        if pa.types.is_dictionary(field_type) or pa.types.is_large_string(field_type):
            field_type = pa.string()
        types.append(field_type)
    return pa.schema(list(zip(columns, types)))


def subset_healthcarevisits(ids, dst):
    """Care contacts of the sampled patients, streamed (19M rows in the full table)."""
    pf = pq.ParquetFile(uu_raw_table("healthcarevisits"), buffer_size=READ_BUFFER)
    schema = schema_with_plain_strings(pf.schema_arrow, CARE_COLUMNS)
    kept = 0
    with atomic_write(dst) as tmp, pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
        for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=CARE_COLUMNS):
            batch = rows_for_patients(batch, ids)
            arrays = [pc.cast(batch.column(name), typ) for name, typ in zip(schema.names, schema.types)]
            writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=schema))
            kept += batch.num_rows
    log(f"wrote {dst.name} ({kept:,} of {pf.metadata.num_rows:,} care contacts)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=20261026)
    ap.add_argument("--out", type=Path, default=INTERIM)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    guard_output(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    label = size_label(args.n)
    ids_csv = args.out / f"{label}_uu_sample_personid.csv"
    if ids_csv.exists():
        picked = pd.read_csv(ids_csv)["PersonId"].to_numpy(dtype="int64")
        log(f"reusing {len(picked):,} patients from {ids_csv}")
    else:
        picked = sample_uu_patients(args.n, args.seed)
        pd.DataFrame({"PersonId": picked}).to_csv(ids_csv, index=False)
        log(f"sampled {len(picked):,} patients (seed {args.seed}) -> {ids_csv.name}")
    ids = pa.array(picked, type=pa.int64())

    for name, subset in [("edvisit", subset_edvisit), ("measurements", subset_measurements),
                         ("healthcarevisits", subset_healthcarevisits)]:
        dst = args.out / f"{label}_UU_SUB_{name}.parquet"
        if dst.exists() and not args.overwrite:
            log(f"skip {name}: {dst.name} already exists")
        else:
            subset(ids, dst)


if __name__ == "__main__":
    main()
