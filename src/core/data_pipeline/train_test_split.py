#!/usr/bin/env python3
"""Split the SWED and UU train_clean tables into train and test files, by patient.

Every visit (and complaint row) of a patient goes to the same side, so no patient is in both.
Each source is split on its own: patients are sorted, shuffled with the seed, and the first
test-share of them become test (shared.data.split_by_shuffle). The same inputs, ratio and seed
always give the same files.

    data/train/<seed>_train_test_split/
        UU/<ratio>_uu_train.parquet      UU/<ratio>_uu_test.parquet
        SWED/<ratio>_swed_train.parquet  SWED/<ratio>_swed_test.parquet
        <ratio>_split_info.json          inputs, ratio, seed and counts per side

<ratio> is train_test in percent, e.g. 80_20. The inputs are found in data/train/ ($SWED_TRAIN):
<label>_uu_train_clean.parquet and <label>_train_clean.parquet. With exactly one of each there,
no label is needed; otherwise name them with --data uu:<label>,swed:<label>.
Train and score on the result with --split <seed>/<ratio>, e.g. --split 42/80_20.

    sbatch src/batch/split.sbatch --data uu:200K,swed:1000K --seed 42 --ratio 80/20   # from the repo root
    python3 src/core/data_pipeline/train_test_split.py                            # 80/20, seed 20261026
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# --- find src/ so shared.* and core.* can be imported (folders: shared/paths.py) ---
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from shared.data import (PATIENT_ID, atomic_write, guard_output, parse_ratio, split_by_shuffle,  # noqa: E402
                         train_clean_label, train_clean_path)
from shared.paths import TRAIN  # noqa: E402
from shared.report import log  # noqa: E402

DEFAULT_SEED = 20261026  # the subset scripts' seed
OUTCOME = "died_30d"


def split_file(path, pid, test_ids, dst_train, dst_test):
    """Stream the table once, writing each batch's rows to the train or the test file."""
    pf = pq.ParquetFile(path)
    counts = {side: {"rows": 0, "patients": set(), "visits": set(), "events": set()} for side in ("train", "test")}
    has_visit = "ed_visit_id" in pf.schema_arrow.names
    has_outcome = OUTCOME in pf.schema_arrow.names
    with atomic_write(dst_train) as tmp_train, atomic_write(dst_test) as tmp_test, \
            pq.ParquetWriter(tmp_train, pf.schema_arrow, compression="zstd") as w_train, \
            pq.ParquetWriter(tmp_test, pf.schema_arrow, compression="zstd") as w_test:
        writers = {"train": w_train, "test": w_test}
        for batch in pf.iter_batches(batch_size=1_000_000):
            in_test = pc.is_in(batch.column(pid), value_set=test_ids)
            for side, mask in (("test", in_test), ("train", pc.invert(in_test))):
                part = batch.filter(mask)
                if not part.num_rows:
                    continue
                writers[side].write_batch(part)
                c = counts[side]
                c["rows"] += part.num_rows
                c["patients"].update(pc.unique(part.column(pid)).to_pylist())
                if has_visit and has_outcome:  # sets, so a visit whose rows span two batches counts once
                    v = pd.DataFrame({"v": part.column("ed_visit_id").to_pandas(),
                                      "o": part.column(OUTCOME).to_pandas().fillna(False).astype(bool)})
                    c["visits"].update(v["v"].tolist())
                    c["events"].update(v.loc[v["o"], "v"].tolist())
    for c in counts.values():
        for k in ("patients", "visits", "events"):
            c[k] = len(c[k])
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", default="80/20", help="train/test in percent, e.g. 80/20 (default) or 70/30")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="shuffle seed; also names the output folder")
    ap.add_argument("--data", default="",
                    help="the inputs, e.g. uu:200K,swed:1000K (<label>_uu_train_clean / <label>_train_clean); "
                         "a source left out is found automatically if it has only one table")
    ap.add_argument("--train-dir", type=Path, default=TRAIN, help="where the train_clean files are")
    ap.add_argument("--only", choices=list(PATIENT_ID), default=None, help="split just one source")
    ap.add_argument("--overwrite", action="store_true", help="replace existing split files")
    args = ap.parse_args()

    labels = {}
    for item in filter(None, args.data.split(",")):
        src, _, label = item.strip().rpartition(":")
        if src.upper() not in PATIENT_ID or not label:
            ap.error(f"bad --data entry '{item}': use uu:<label> or swed:<label>")
        labels[src.upper()] = label
    train_pct, test_pct = parse_ratio(args.ratio)
    ratio = f"{train_pct}_{test_pct}"
    out = args.train_dir / f"{args.seed}_train_test_split"
    guard_output(out)
    log(f"ratio {train_pct}/{test_pct}, seed {args.seed} -> {out}")

    info = {"seed": args.seed, "ratio": [train_pct, test_pct], "unit": "patient", "created": date.today().isoformat(),
            "sources": {}}
    for source in [args.only] if args.only else ["UU", "SWED"]:
        src = Path(train_clean_path(labels.get(source), source, args.train_dir))
        pid, short = PATIENT_ID[source], source.lower()
        dst_dir = out / source
        dst_train, dst_test = dst_dir / f"{ratio}_{short}_train.parquet", dst_dir / f"{ratio}_{short}_test.parquet"
        if (dst_train.exists() or dst_test.exists()) and not args.overwrite:
            sys.exit(f"{dst_dir} already has {ratio} files; pass --overwrite to replace them")
        dst_dir.mkdir(parents=True, exist_ok=True)

        ids = pc.unique(pq.read_table(src, columns=[pid])[pid].drop_null()).to_numpy(zero_copy_only=False)
        test_ids = split_by_shuffle(ids, test_pct, args.seed)
        log(f"{source} {src.name}: {len(ids):,} patients -> {len(test_ids):,} test")
        counts = split_file(src, pid, pa.array(test_ids), dst_train, dst_test)
        for side in ("train", "test"):
            c = counts[side]
            log(f"  {side:5s} {c['patients']:>9,} patients {c['visits']:>10,} visits {c['rows']:>11,} rows "
                f"{c['events']:>8,} deaths ({c['events'] / max(c['visits'], 1):.2%})")
        log(f"  wrote {dst_train.name}, {dst_test.name}")
        info["sources"][source] = {"input": src.name, "input_label": train_clean_label(src), "patient_column": pid,
                                   "train_file": str(dst_train.relative_to(out)), "test_file": str(dst_test.relative_to(out)),
                                   **{side: counts[side] for side in ("train", "test")}}

    info_path = out / f"{ratio}_split_info.json"
    if args.only and info_path.exists():  # keep the other source's entry
        info["sources"] = {**json.loads(info_path.read_text())["sources"], **info["sources"]}
    info_path.write_text(json.dumps(info, indent=2))
    log(f"wrote {info_path}")


if __name__ == "__main__":
    main()
