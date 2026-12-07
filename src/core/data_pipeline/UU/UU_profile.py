#!/usr/bin/env python3
"""Aggregate-only profile of the uu_data tables, printed to stdout (the Slurm log).

    sbatch src/batch/uu_profile.sbatch                   # from the repo root; log in logs/
    UU_DIR=... SWED_CORE=... python3 src/core/data_pipeline/UU/UU_profile.py

Reads every parquet in UU_DIR (default shared.paths.UU_DATA) and links its IDs to SWED's ed_core
at SWED_CORE (default <SWED data>/copy_swed_ed_core.parquet).

Privacy rules (the log is meant to be exported):
  - ID-like columns (lopnr, *id, pnr, ...): no values, only counts and overlap rates.
  - Category values only if >= 10 rows share them; values longer than 40 chars,
    with 6+ digits in a row, or in free-text/staff columns are never printed.
  - Formats are shown as shapes (letters -> A/a, digits -> 9), never content.
  - Numbers/dates: percentiles p1..p99 only, never min/max.
  - Every count is rounded to the nearest 5.
Read the log yourself before exporting it.
"""
import itertools
import os
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# --- find src/ so shared.* can be imported (folders: shared/paths.py) ---
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from shared.paths import DATA, UU_DATA  # noqa: E402

MIN_ROWS = 10       # minimum rows sharing a value before it is printed
ROUND_TO = 5        # every count rounded to this
TOP = 40            # max values printed per column
MAX_VALUE_LEN = 40
ID_RE = re.compile(r"(lopnr|pnr|personn|personid|id$|^id_|idnr|lpnr)", re.I)  # id$ also catches CamelCase PersonId, ContactId
PATIENT_ID_RE = re.compile(r"(lopnr|lpnr|pnr|personn|personid)", re.I)
FREE_TEXT_RE = re.compile(r"(kommentar|comment|fritext|free_?text|anteckning|note|namn$|signatur|personal|staff|"
                          r"nurse|doctor|physician|clinician|lakare|läkare|sjukskot|sjuksköt|ssk|user|anvandare|"
                          r"användare|adress|address|epost|email|telefon|phone|registered_?by|author|sign)", re.I)
LONG_DIGITS_RE = re.compile(r"\d{6,}")  # personnummer-like; bracketed codes like "[29857009]" are allowed
PERSON_NAME_RE = re.compile(r"^[A-ZÅÄÖÉ][a-zåäöé]+(?:[ -][A-ZÅÄÖÉ][a-zåäöé]+)+$")  # "Anna Svensson", "Bo Ek"

UU_DIR = Path(os.environ.get("UU_DIR", UU_DATA))
SWED_CORE = Path(os.environ.get("SWED_CORE", DATA / "copy_swed_ed_core.parquet"))

SECONDS_PER_DAY = {"s": 86400, "ms": 86400_000, "us": 86400_000_000, "ns": 86400_000_000_000, "D": 1}


def round_count(n):
    return int(round(n / ROUND_TO)) * ROUND_TO


def percent(part, whole):
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


def say(line=""):
    print(line, flush=True)


def shape(value):
    """Letters become A/a and digits become 9, so a format can be shown without the value."""
    text = re.sub(r"[A-ZÅÄÖÉ]", "A", value)
    text = re.sub(r"[a-zåäöé]+", "a", text)
    return re.sub(r"\d", "9", text)


def printable_value(column, value):
    """The value if it is safe to put in an exported log, else None."""
    text = str(value)
    hidden = (FREE_TEXT_RE.search(column) or len(text) > MAX_VALUE_LEN or PERSON_NAME_RE.match(text.strip())
              or LONG_DIGITS_RE.search(re.sub(r"\[\d+\]", "", text)))
    return None if hidden else text


def value_counts(column):
    """(values, counts) of a ChunkedArray, most common first, nulls excluded."""
    counts = pc.value_counts(column.drop_null()) if column.null_count < len(column) else None
    if counts is None or len(counts) == 0:
        return [], np.array([], dtype=np.int64)
    values = counts.field("values").to_pylist()
    n = np.asarray(counts.field("counts").to_numpy(), dtype=np.int64)
    order = np.argsort(-n, kind="stable")
    return [values[i] for i in order], n[order]


def print_top(name, values, counts, total):
    shown = 0
    for value, count in zip(values, counts):
        if count < MIN_ROWS or shown >= TOP:
            break
        safe = printable_value(name, value)
        if safe is None:
            continue
        say(f"      {safe!r}: {round_count(count):,} ({percent(count, total)})")
        shown += 1
    rest = len(values) - shown
    if rest > 0:
        say(f"      ... {rest:,} other distinct values not shown (rare, long, or unsafe)")


def print_shapes(values, counts, total, cap=2_000_000):
    totals = {}
    for value, count in zip(values[:cap], counts[:cap]):
        key = shape(str(value))
        totals[key] = totals.get(key, 0) + int(count)
    items = sorted(totals.items(), key=lambda item: -item[1])
    shown = [(key, count) for key, count in items if count >= MIN_ROWS and len(key) <= 60][:15]
    say("    formats (A=upper, a=lower-case word, 9=digit):")
    for key, count in shown:
        say(f"      {key!r}: {round_count(count):,} ({percent(count, total)})")


def percentiles(values):
    return np.percentile(values, [1, 5, 25, 50, 75, 95, 99])


def profile_id(column):
    values, counts = value_counts(column)
    say(f"    ID-like column: values never printed. distinct: {len(values):,}")
    if len(counts):
        p = percentiles(counts)
        say(f"    rows per distinct value p5/p50/p95/p99: {p[1]:.0f} / {p[3]:.0f} / {p[5]:.0f} / {p[6]:.0f}")


def profile_bool(column):
    present = column.drop_null()
    n_true = pc.sum(pc.cast(present, pa.int64())).as_py() or 0
    say(f"    true: {percent(n_true, len(present))}")


def profile_time(column, kind):
    present = column.drop_null()
    if len(present) < MIN_ROWS:
        say("    (too few values)")
        return
    unit = kind.unit if pa.types.is_timestamp(kind) else "D"
    # date32 -> int64 needs int32 first on pyarrow 7
    values = pc.cast(present, pa.int32()) if pa.types.is_date32(kind) else present
    ints = np.asarray(pc.cast(values, pa.int64()).to_numpy(), dtype=np.int64)
    per_day = SECONDS_PER_DAY[unit]
    p = percentiles(ints)
    month = lambda value: np.datetime64(int(value), unit).astype("datetime64[M]")
    say(f"    timezone: {getattr(kind, 'tz', None)}")
    say(f"    month p1 / p50 / p99: {month(p[0])} / {month(p[3])} / {month(p[6])}")
    if unit != "D":
        midnight = int((ints % per_day == 0).sum())
        say(f"    exactly 00:00:00 UTC (date only?): {percent(midnight, len(ints))}")
        hours = (ints % per_day) // (per_day // 24)
        share = np.bincount(hours.astype(np.int64), minlength=24)
        say("    share per UTC hour 0..23: " + " ".join(f"{100 * x / len(ints):.0f}" for x in share))


def profile_number(name, column, n_rows):
    present = column.drop_null()
    values, counts = value_counts(column) if len(present) else ([], [])
    say(f"    distinct: {len(values):,}")
    if 0 < len(values) <= 30:
        say("    values (code-like column):")
        print_top(name, values, counts, n_rows)
    elif len(present) >= MIN_ROWS:
        p = percentiles(np.asarray(present.to_numpy(), dtype=np.float64))
        say("    p1 / p5 / p25 / p50 / p75 / p95 / p99: " + " / ".join(f"{x:.4g}" for x in p))


def profile_text(name, column, n_rows):
    if pa.types.is_dictionary(column.type):
        column = pc.cast(column, pa.string())
    values, counts = value_counts(column)
    say(f"    distinct: {len(values):,}")
    if FREE_TEXT_RE.search(name):
        say("    free-text/staff column: values never printed")
    else:
        say("    most common values:")
        print_top(name, values, counts, n_rows)
    print_shapes(values, counts, n_rows)


def profile_column(table, name):
    column = table.column(name)
    n_rows = len(column)
    kind = column.type
    say(f"  - {name}  [{kind}]")
    say(f"    null: {percent(column.null_count, n_rows)}")
    try:
        if ID_RE.search(name):
            profile_id(column)
        elif pa.types.is_boolean(kind):
            profile_bool(column)
        elif pa.types.is_timestamp(kind) or pa.types.is_date(kind):
            profile_time(column, kind)
        elif pa.types.is_integer(kind) or pa.types.is_floating(kind):
            profile_number(name, column, n_rows)
        elif pa.types.is_string(kind) or pa.types.is_large_string(kind) or pa.types.is_dictionary(kind):
            profile_text(name, column, n_rows)
        else:
            say("    (type not profiled)")
    except Exception as error:  # keep going; the error message itself contains no data values
        say(f"    could not profile: {type(error).__name__}")


def text_columns(schema):
    return [field.name for field in schema
            if (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)
                or pa.types.is_dictionary(field.type))
            and not ID_RE.search(field.name) and not FREE_TEXT_RE.search(field.name)]


def number_columns(schema):
    return [field.name for field in schema
            if (pa.types.is_integer(field.type) or pa.types.is_floating(field.type))
            and not ID_RE.search(field.name)]


def as_string(table, name):
    if pa.types.is_dictionary(table.column(name).type):
        index = table.schema.get_field_index(name)
        return table.set_column(index, name, pc.cast(table.column(name), pa.string()))
    return table


def print_number_fill(part, column):
    present = part.column(column).drop_null()
    if len(present) >= MIN_ROWS:
        p = percentiles(np.asarray(present.to_numpy(), dtype=np.float64))
        say(f"      {column}: filled {percent(len(present), len(part))}, p5/p50/p95 {p[1]:.4g} / {p[3]:.4g} / {p[5]:.4g}")
    else:
        say(f"      {column}: filled {percent(len(present), len(part))}")


def print_text_fill(part, column):
    values_column = part.column(column)
    if pa.types.is_dictionary(values_column.type):
        values_column = pc.cast(values_column, pa.string())
    values, counts = value_counts(values_column)
    if not values:
        return
    if len(values) <= 50:
        shown = [f"{printable_value(column, value)!r}: {round_count(count):,}"
                 for value, count in zip(values, counts)
                 if count >= MIN_ROWS and printable_value(column, value) is not None][:6]
        say(f"      {column}: {', '.join(shown) if shown else '(no common safe values)'}")
    else:
        filled = len(values_column) - values_column.null_count
        say(f"      {column}: {len(values):,} distinct (filled {percent(filled, len(part))})")


def profile_measurements(path, schema):
    """Which measurement names exist, and for each common name which value columns are filled."""
    say("MEASUREMENT BREAKDOWN (per common value of each name-like column):")
    labels = text_columns(schema)
    numbers = number_columns(schema)
    for key in labels:
        key_column = pq.read_table(path, columns=[key]).column(key)
        if pa.types.is_dictionary(key_column.type):
            key_column = pc.cast(key_column, pa.string())
        values, counts = value_counts(key_column)
        if not (2 <= len(values) <= 2000):
            continue
        say(f"  by {key}:")
        others = [column for column in labels if column != key]
        table = as_string(pq.read_table(path, columns=[key] + numbers + others), key)
        for value, count in list(zip(values, counts))[:TOP]:
            safe = printable_value(key, value)
            if count < MIN_ROWS or safe is None:
                continue
            part = table.filter(pc.equal(table.column(key), pa.scalar(value, pa.string())))
            say(f"    {safe!r} ({round_count(count):,} rows)")
            for column in numbers:
                print_number_fill(part, column)
            for column in others:
                print_text_fill(part, column)


def id_set(path, name):
    column = pq.read_table(path, columns=[name]).column(name).drop_null()
    try:
        column = pc.cast(column, pa.float64())
    except Exception:
        column = pc.cast(column, pa.string())
    return set(pc.unique(column).to_pylist())


def print_id_overlap(id_columns):
    """Share of distinct IDs in A that also occur in B. No ID values are printed."""
    say("=" * 78)
    say("ID LINKING (share of distinct IDs in A that also occur in B; no ID values printed)")
    sets = {}
    for path, names in id_columns.items():
        for name in names:
            try:
                sets[(path.name, name)] = id_set(path, name)
            except Exception as error:
                say(f"  could not read {path.name}.{name}: {type(error).__name__}")
    if SWED_CORE.exists():
        try:
            sets[("SWED " + SWED_CORE.name, "lopnr_swed")] = id_set(SWED_CORE, "lopnr_swed")
        except Exception as error:
            say(f"  could not read SWED lopnr_swed: {type(error).__name__}")
    else:
        say(f"  SWED ed_core not found at {SWED_CORE}; skipping SWED overlap")
    for left, right in itertools.permutations(sets, 2):
        same_name = left[1] == right[1] and left[0] != right[0]
        both_patient = PATIENT_ID_RE.search(left[1]) and PATIENT_ID_RE.search(right[1]) and left[0] != right[0]
        if not (same_name or both_patient) or not sets[left]:
            continue
        shared = len(sets[left] & sets[right])
        say(f"  {left[0]}.{left[1]} -> {right[0]}.{right[1]}: {percent(shared, len(sets[left]))} of {round_count(len(sets[left])):,} distinct")
    say()
    say("done")


def profile_file(path):
    metadata = pq.read_metadata(path)
    schema = pq.read_schema(path)
    say("=" * 78)
    say(f"FILE {path.name}: {round_count(metadata.num_rows):,} rows, {metadata.num_columns} columns, "
        f"{metadata.num_row_groups} row group(s), {path.stat().st_size / 1e6:.0f} MB")
    say("SCHEMA:")
    for field in schema:
        say(f"  {field.name}: {field.type}")
    say("COLUMNS:")
    id_names = []
    for name in schema.names:
        table = pq.read_table(path, columns=[name])
        profile_column(table, name)
        if ID_RE.search(name):
            id_names.append(name)
    if "meas" in path.name.lower():
        profile_measurements(path, schema)
    say()
    return id_names


def main():
    say(f"python {sys.version.split()[0]} | pyarrow {pa.__version__} | numpy {np.__version__}")
    files = sorted(UU_DIR.glob("*.parquet"))
    say(f"uu_data folder: {len(files)} file(s): {[f.name for f in files]}")
    say()

    id_columns = {}
    for path in files:
        names = profile_file(path)
        if names:
            id_columns[path] = names
    print_id_overlap(id_columns)


if __name__ == "__main__":
    main()
