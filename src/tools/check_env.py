"""Check that Python, the packages and the input folders the pipeline uses work here. Takes a few seconds.

    python3 src/tools/check_env.py
"""
import sys
import tempfile
from functools import partial
from pathlib import Path

# --- find src/ so shared.* can be imported (folders: shared/paths.py) ---
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from shared.paths import DATA as data, REF as ref, WORK as work  # noqa: E402
from shared.report import check  # noqa: E402

failed = []
check = partial(check, failed=failed)

print("Python", sys.version.split()[0])
check("python >= 3.9", lambda: None if sys.version_info >= (3, 9) else 1 / 0)
for mod in ["argparse", "csv", "re", "time", "collections"]:
    check(f"import {mod}", lambda m=mod: __import__(m) and None)
check("import numpy", lambda: __import__("numpy").__version__)
check("import pandas", lambda: __import__("pandas").__version__)
check("import pyarrow", lambda: __import__("pyarrow").__version__)
for mod in ["pyarrow.compute", "pyarrow.dataset", "pyarrow.parquet"]:
    check(f"import {mod}", lambda m=mod: __import__(m) and None)


def features():
    import numpy as np, pandas as pd, pyarrow as pa, pyarrow.compute as pc, pyarrow.dataset as ds, pyarrow.parquet as pq
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "t.parquet"
        t = pa.table({"lopnr_swed": [1.0, 2.0, 3.0], "x": ["a", "b", None],
                      "t": pa.array([0, 60_000_000, 120_000_000], pa.timestamp("us", tz="UTC"))})
        with pq.ParquetWriter(f, t.schema, compression="zstd") as w:          # 01: zstd writer
            w.write_table(t)
        pf = pq.ParquetFile(f, buffer_size=1 << 20, pre_buffer=False)        # 01: buffered streaming read
        b = next(pf.iter_batches(batch_size=2))
        assert b.filter(pc.is_in(b.column("lopnr_swed"), value_set=pa.array([2.0]))).num_rows == 1
        n = sum(x.num_rows for x in ds.dataset(f).to_batches(filter=ds.field("lopnr_swed").isin([1.0, 3.0])))
        assert n == 2                                                       # 02: dataset filter
        df = pq.read_table(f).to_pandas()
        w = pd.DataFrame({"lopnr_swed": [1], "win_start": df["t"].iloc[:1]})
        m = pd.merge_asof(df.astype({"lopnr_swed": "int64"}).sort_values("t"), w, left_on="t", right_on="win_start", by="lopnr_swed")
        assert len(m) == 3                                                  # 02: visit linking
        assert df["x"].astype("string").str.contains("a", regex=True).sum() == 1
        assert pd.Series([1, None], dtype="Int64").isna().sum() == 1
        assert df["t"].dt.tz_convert("Europe/Stockholm").dt.day_of_week.notna().all()
        assert "ehr_x".removeprefix("ehr_") == "x"
        pa.Table.from_pandas(df, preserve_index=False)
    return "zstd, streaming read, dataset filter, merge_asof, string/Int64 dtypes, time zones"


check("features used by the scripts", features)

def need(path, what):
    def f():
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} not found ({what})")
    return f

def data_files():
    n = len(list(data.glob("*.parquet")))
    if n == 0:
        raise FileNotFoundError(f"no .parquet files in {data}")
    return f"{n} parquet files"

check(f"data folder ({data})", data_files)
check(f"data_info ({ref})", need(ref / "swed_lab_meas_to_snomed.csv", "set SWED_REF to the data_info folder"))
check("out/exclude_lopnr.csv", need(work / "out" / "exclude_lopnr.csv", "run Tolvan's cell in swed_tasks.ipynb; scripts still run without it"))

print("\nALL OK" if not failed else "\nSOMETHING FAILED: see FAIL lines above")
