#!/usr/bin/env python3
"""Dry run: can the ED Atlas mortality model be scored on a train_clean table?

Phase 1 (always) reads the table and reports, as aggregates only:
  - rows / visits / patients, and the cohort attrition table
  - died_30d count and rate: the statistical budget for every later metric
  - ed_age dtype, range, and how many visits fall outside the Atlas's 18-109
  - is_male dtype and null count (the SWED build does NOT filter on sex,
    unlike the UU build, so nulls are possible here)
  - complaint_sctid coverage against the Atlas's symptom vocabulary
  - two-complaint visit count

Phase 2 (--atlas, needs atlas_mortality_posterior.npz) smoke-tests prediction
on a small sample: builds the 20-dim design vector by hand (numpy only, no
polars, so EdAtlas and the 264MB diagnosis posterior are not needed), then
checks that the two routes to a two-complaint prediction agree.

Nothing patient-level is printed. Code listings are suppressed below a count
threshold so the log stays exportable.

    python3 atlas/atlas_mortality_dryrun.py /path/to/15K_train_clean.parquet          # from src/evaluation/
    python3 atlas/atlas_mortality_dryrun.py 15K_train_clean.parquet --atlas /path/to/atlas_mortality_posterior.npz
"""

import argparse
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# --- find src/ so shared.* can be imported (folders: shared/paths.py) ---
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from shared.models import AGE_MAX, AGE_MIN, OTHER_SCTID, MortalityPosterior  # noqa: E402
from shared.stats import sigmoid  # noqa: E402

MIN_PRINT = 10                      # never list a code seen fewer times than this

WANT = ["ed_visit_id", "lopnr_swed", "PersonId", "ed_age", "is_male",
        "complaint_sctid", "complaint_role", "complaint_weight", "died_30d"]


def rule(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def pct(n, d):
    return "n/a" if not d else "{:.2%}".format(n / float(d))


# ---------------------------------------------------------------- phase 1

def describe(path):
    schema = pq.ParquetFile(path).schema_arrow
    present = [c for c in WANT if c in schema.names]
    missing = [c for c in WANT if c not in schema.names]
    buckets = [c for c in schema.names if c.startswith("complaint_bucket_")]
    vitals = [c for c in schema.names if c.startswith("vital_")]

    rule("FILE")
    print("path                  " + str(path))
    print("columns in file       {}".format(len(schema.names)))
    print("  complaint_bucket_*  {}".format(len(buckets)))
    print("  vital_*             {}".format(len(vitals)))
    print("columns read          " + ", ".join(present))
    if missing:
        print("columns NOT in file   " + ", ".join(missing))

    df = pd.read_parquet(path, columns=present)
    pid = "lopnr_swed" if "lopnr_swed" in df.columns else "PersonId"

    print("rows                  {:,}".format(len(df)))
    print("distinct ed_visit_id  {:,}".format(df["ed_visit_id"].nunique()))
    print("distinct {:<13s} {:,}".format(pid, df[pid].nunique()))

    # one row per visit: visit-level columns are repeated across complaint rows
    v = df.drop_duplicates("ed_visit_id").copy()

    rule("COMPLAINT STRUCTURE (rows)")
    print(df["complaint_role"].value_counts().to_string())
    shapes = df.groupby("ed_visit_id")["complaint_role"].size()
    two = int((shapes == 2).sum())
    print("visits with 1 row     {:,}".format(int((shapes == 1).sum())))
    print("visits with 2 rows    {:,}  ({})".format(two, pct(two, len(shapes))))
    odd = int((shapes > 2).sum())
    if odd:
        print("!! visits with >2 rows {:,}  <-- violates the design rule".format(odd))
    wsum = df.groupby("ed_visit_id")["complaint_weight"].sum()
    print("weight sums to 1      {}  (max abs dev {:.2e})".format(
        bool((wsum - 1).abs().max() < 1e-9), float((wsum - 1).abs().max())))

    rule("OUTCOME: died_30d  (visit level)")
    d = v["died_30d"]
    print("dtype                 " + str(d.dtype))
    print("nulls                 {:,}".format(int(d.isna().sum())))
    ev = int(d.fillna(False).astype(bool).sum())
    print("deaths within 30d     {:,}  of {:,} visits  ({})".format(ev, len(v), pct(ev, len(v))))

    rule("ed_age  (visit level)")
    a = v["ed_age"]
    print("dtype                 " + str(a.dtype))
    print("nulls                 {:,}".format(int(a.isna().sum())))
    if a.notna().any():
        print("min / max             {} / {}".format(a.min(), a.max()))
        qs = a.dropna().quantile([0.01, 0.25, 0.5, 0.75, 0.99])
        print("quantiles 1/25/50/75/99  " + " ".join("{:g}".format(x) for x in qs.values))
        print("below {}              {:,}".format(AGE_MIN, int((a < AGE_MIN).sum())))
        print("above {}             {:,}".format(AGE_MAX, int((a > AGE_MAX).sum())))
        print("above 88 (spline is linear past here)  {:,}  ({})".format(
            int((a > 88).sum()), pct(int((a > 88).sum()), len(v))))
        frac = a.dropna() % 1
        print("non-integer ages      {:,}".format(int((frac != 0).sum())))

    rule("is_male  (visit level)")
    m = v["is_male"]
    print("dtype                 " + str(m.dtype))
    print("nulls                 {:,}   <-- the SWED build does not filter sex".format(int(m.isna().sum())))
    print(m.value_counts(dropna=False).to_string())

    return df, v, pid


def coverage(df, v, atlas_sctids):
    rule("COMPLAINT COVERAGE vs ATLAS VOCABULARY")
    s = df["complaint_sctid"].astype(str)
    distinct = sorted(s.unique())
    print("distinct complaint_sctid in file   {:,}".format(len(distinct)))

    if atlas_sctids is None:
        print("(no --atlas given: cannot check coverage)")
        return None
    voc = set(atlas_sctids)
    print("symptoms in Atlas mortality model  {:,}  (incl. {})".format(len(voc), OTHER_SCTID))
    print("{} present in Atlas        {}".format(OTHER_SCTID, OTHER_SCTID in voc))

    n_none = int((s == "none").sum())
    known = s.isin(voc)
    unknown = (~known) & (s != "none")

    print("")
    print("rows with sctid in Atlas           {:,}  ({})".format(int(known.sum()), pct(int(known.sum()), len(s))))
    print('rows with sctid "none"             {:,}  ({})'.format(n_none, pct(n_none, len(s))))
    print("rows with sctid NOT in Atlas       {:,}  ({})".format(int(unknown.sum()), pct(int(unknown.sum()), len(s))))

    uv = df.loc[unknown, "ed_visit_id"].nunique()
    nv = df.loc[s == "none", "ed_visit_id"].nunique()
    print("visits touched by an unknown code  {:,}  ({})".format(uv, pct(uv, len(v))))
    print('visits whose only complaint is "none"  {:,}'.format(nv))

    codes = sorted(set(s[unknown].unique()))
    print("distinct unknown codes             {:,}".format(len(codes)))
    if codes:
        vc = s[unknown].value_counts()
        shown = [(c, int(n)) for c, n in vc.items() if n >= MIN_PRINT][:15]
        print("most common unknown codes (count >= {}):".format(MIN_PRINT))
        for c, n in shown:
            print("    {:<18s} {:,}".format(c, n))
        hidden = int((vc < MIN_PRINT).sum())
        if hidden:
            print("    ({:,} further codes below the print threshold)".format(hidden))
    return voc


def attrition(v, voc, df, pid):
    rule("COHORT ATTRITION  (visit level, provisional rules)")
    print("rule: none -> {} ; unknown sctid -> {} ; age must be {}-{} ; sex must be known"
          .format(OTHER_SCTID, OTHER_SCTID, AGE_MIN, AGE_MAX))
    print("")
    n0 = len(v)
    step = [("visits in file", n0)]

    keep = v["ed_age"].notna() & (v["ed_age"] >= AGE_MIN) & (v["ed_age"] <= AGE_MAX)
    step.append(("age in [{},{}]".format(AGE_MIN, AGE_MAX), int(keep.sum())))
    keep = keep & v["is_male"].notna()
    step.append(("sex known", int(keep.sum())))
    keep = keep & v["died_30d"].notna()
    step.append(("died_30d not null", int(keep.sum())))
    step.append(("complaint (remapped)", int(keep.sum())))

    prev = n0
    for label, n in step:
        print("  {:<28s} {:>8,}   (-{:,})".format(label, n, prev - n))
        prev = n

    coh = v[keep]
    ev = int(coh["died_30d"].fillna(False).astype(bool).sum())
    print("")
    print("FINAL COHORT          {:,} visits".format(len(coh)))
    print("EVENTS (deaths)       {:,}  ({})".format(ev, pct(ev, len(coh))))
    print("patients              {:,}".format(coh[pid].nunique()))
    print("visits per patient    {:.2f}  <-- bootstrap by patient, not visit"
          .format(len(coh) / float(max(coh[pid].nunique(), 1))))

    # what the stricter alternative rule would cost, so the choice is informed
    if voc is not None:
        s = df["complaint_sctid"].astype(str)
        bad = df.loc[(~s.isin(voc)) & (s != "none"), "ed_visit_id"].unique()
        inc = coh["ed_visit_id"].isin(bad)
        ev_lost = int(coh.loc[inc, "died_30d"].fillna(False).astype(bool).sum())
        print("")
        print("alternative rule 'drop unknown sctid instead of remapping' would cost")
        print("  {:,} more visits and {:,} more events, leaving {:,} visits / {:,} events".format(
            int(inc.sum()), ev_lost, len(coh) - int(inc.sum()), ev - ev_lost))

    rule("WHAT THIS EVENT COUNT SUPPORTS")
    verdicts = [
        ("pooled AUROC + bootstrap CI", ev >= 100),
        ("average precision / PR-AUC", ev >= 100),
        ("Brier + Brier skill score", ev >= 50),
        ("calibration intercept + slope", ev >= 100),
        ("flexible calibration curve", ev >= 200),
        ("decision curve at low thresholds", ev >= 200),
        ("3-5 age bands x sex strata", ev >= 400),
        ("per-complaint metrics (437 cells)", ev >= 4370),
    ]
    for label, ok in verdicts:
        print("  [{}] {}".format("yes" if ok else "NO ", label))
    return coh


# ---------------------------------------------------------------- phase 2

def smoke(df, coh, post, n_sample):
    rule("PHASE 2: PREDICTION SMOKE TEST")
    ids = coh["ed_visit_id"].values
    if len(ids) > n_sample:
        ids = np.random.default_rng(20261026).choice(ids, size=n_sample, replace=False)
    rows = df[df["ed_visit_id"].isin(ids)].copy()
    print("sampled visits        {:,}   rows {:,}".format(len(ids), len(rows)))

    s = rows["complaint_sctid"].astype(str)
    mapped = s.where(s.isin(post.index.keys()), OTHER_SCTID)
    n_remapped = int((mapped != s).sum())
    print("rows remapped to {}  {:,}".format(OTHER_SCTID, n_remapped))

    try:
        si = mapped.map(post.index).values.astype(np.int64)
    except Exception as exc:                                  # pragma: no cover
        sys.exit("sctid -> index failed: {}".format(exc))

    age = rows["ed_age"].values.astype(np.int64)
    male = rows["is_male"].values.astype(bool).astype(np.int64)
    mu, sigma = post.mu_sigma(age, male, si)
    rows["p"] = sigmoid(mu)
    rows["sigma"] = sigma

    # route 1: weight the per-row probabilities and sum within the visit
    r1 = rows.groupby("ed_visit_id").apply(lambda g: float((g["p"] * g["complaint_weight"]).sum()))
    # route 2: plain mean of the rows of a visit (equals route 1 because the
    # weights are exactly 1.0, or 0.5 and 0.5) -- this is what EdAtlas does
    r2 = rows.groupby("ed_visit_id")["p"].mean()
    dev = float((r1 - r2).abs().max())
    print("mixing routes agree   {}  (max abs dev {:.3e})".format(bool(dev < 1e-9), dev))

    obs = coh.set_index("ed_visit_id").loc[r1.index, "died_30d"].fillna(False).astype(bool)
    print("")
    print("predicted p_death     min {:.5f}  median {:.5f}  mean {:.5f}  max {:.5f}".format(
        r1.min(), r1.median(), r1.mean(), r1.max()))
    print("observed death rate   {:.5f}   ({:,} of {:,})".format(
        obs.mean(), int(obs.sum()), len(obs)))
    print("mean predicted / observed  {:.3f}".format(r1.mean() / obs.mean() if obs.mean() else float("nan")))
    print("sigma                 min {:.3f}  median {:.3f}  max {:.3f}".format(
        rows["sigma"].min(), rows["sigma"].median(), rows["sigma"].max()))
    print("")
    print("NOTE: on SWED these numbers are apparent performance -- the Atlas was")
    print("      trained on SwED. Treat as a pipeline-alignment check, not a result.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("table", help="path to a *_train_clean.parquet")
    ap.add_argument("--atlas", default=None, help="path to atlas_mortality_posterior.npz")
    ap.add_argument("--sample", type=int, default=200, help="visits for the phase-2 smoke test")
    args = ap.parse_args()

    df, v, pid = describe(args.table)

    sctids = None
    post = None
    if args.atlas:
        post = MortalityPosterior(args.atlas)
        sctids = post.sctids
        print("\natlas posterior       {} symptoms, beta dims {}, ages {}-{}".format(
            len(sctids), post.beta_mean.shape[0], AGE_MIN, AGE_MAX))

    voc = coverage(df, v, sctids)
    coh = attrition(v, voc, df, pid)

    if post is not None and len(coh):
        smoke(df, coh, post, args.sample)

    rule("DONE")
    print("Nothing patient-level was printed; this log is safe to read before export.")


if __name__ == "__main__":
    main()
