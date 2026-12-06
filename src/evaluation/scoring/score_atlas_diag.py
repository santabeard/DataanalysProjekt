#!/usr/bin/env python3
"""Score the ED Atlas 30-day diagnosis model on a train_clean table.

Same cohort and the same TEST rows as atlas_mortality_score.py and score_model.py
(shared.models.load_rows), so the diagnosis and mortality scores cover exactly the same visits:
  --split <seed>/<ratio>   every row of that split's test file (--source picks UU or SWED)
  --data <table>           the hash-test rows of a train_clean table (--all-rows: every cohort visit)

The Atlas has one logistic model per target: 3-character ICD-10 codes ('I21'), blocks ('I20-I25'),
chapters ('09') and NODIAG, 930 in all; --codes scores a few of them. Each complaint row is
predicted from age, sex and complaint (unknown complaints -> nosct:other), and a visit's p is the
complaint-weighted sum of its rows', as EdAtlas mixes complaints. The truth comes from the visit's
diag_codes_30d (shared.models.atlas_diag_labels): R and Z codes dropped, a code counts for its
3-character code, the blocks holding it and its chapter.

Metrics come from shared.stats.evaluate, per target, plus an outcome "summary": auroc_micro (every
visit-target pair pooled), auroc_macro and the mean of each other metric over the targets with at
least --min-events events and non-events. Bootstrapping 930 targets is slow, so --n-boot defaults
to 100. Only aggregates are printed; the table goes to data/scores/atlas_diag_on_<table>_<job id>.csv.

On SWED this is apparent performance: the Atlas was trained on SwED.

    sbatch src/batch/score_atlas.sbatch --target diag --split 42/80_20     # from the repo root
    python3 src/evaluation/scoring/score_atlas_diag.py --split 42/80_20 --codes I21,I63,09,NODIAG
"""
import argparse

import numpy as np

# --- find src/ so shared.* can be imported (folders: shared/paths.py) ---
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from pathlib import Path  # noqa: E402

from shared.data import output_path, run_id, split_file, train_clean_path  # noqa: E402
from shared.models import (OTHER_SCTID, OUTCOME, DiagnosisPosterior, atlas_complaint_index,  # noqa: E402
                           load_rows, score_diag_visits)
from shared.paths import ATLAS_DIAG, SCORES  # noqa: E402
from shared.report import log  # noqa: E402
from shared.stats import mean_probability, sigmoid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="train_clean: a label (100K = UU, swed:500K = SWED) or a path")
    ap.add_argument("--split", default=None, help="a train_test_split.py split, <seed>/<ratio> e.g. 42/80_20: its test file")
    ap.add_argument("--source", default="UU", type=str.upper, choices=["UU", "SWED"],
                    help="with --split: which source's test file (default UU)")
    ap.add_argument("--atlas-diag", default=ATLAS_DIAG,
                    help="atlas_diagnosis_posterior.npz (default: the repo's, or $ATLAS_DIAG)")
    ap.add_argument("--codes", default=None, help="comma-separated Atlas targets to score, e.g. I21,I20-I25,09,NODIAG "
                                                  "(default: all 930)")
    ap.add_argument("--groups", default=None, help="column to split the metrics by, e.g. ed_hospital or is_male")
    ap.add_argument("--n-boot", type=int, default=100, help="bootstrap resamples (0 = no CIs; slow with many targets)")
    ap.add_argument("--min-events", type=int, default=10, help="events and non-events a target needs for the summary")
    ap.add_argument("--mean-prob", action="store_true", help="use E[sigmoid(z)] instead of sigmoid(mu)")
    ap.add_argument("--all-rows", action="store_true", help="with --data: score every cohort visit, not only the hash-test rows")
    ap.add_argument("--out", default=None,
                    help="the long result table CSV (default data/scores/atlas_diag_on_<table>_<job id>.csv)")
    args = ap.parse_args()

    if bool(args.data) == bool(args.split):
        ap.error("give --data or --split")
    if args.split and args.all_rows:
        ap.error("--all-rows goes with --data; --split already scores its whole test file")
    if args.split:
        table = split_file(args.split, args.source, "test")
        df = load_rows(table, OUTCOME, side="test")
    else:
        table = train_clean_path(args.data, "UU")
        df = load_rows(table, OUTCOME)
        if not args.all_rows:
            df = df[df["split"] == "test"].reset_index(drop=True)
    out = args.out or output_path(SCORES, f"atlas_diag_on_{Path(table).stem}_{run_id()}.csv")

    codes = [c.strip() for c in args.codes.split(",") if c.strip()] if args.codes else None
    post = DiagnosisPosterior(args.atlas_diag, codes)
    log(f"Atlas diagnosis posterior: {len(post.codes)} targets, {len(post.sctids)} complaints")

    si = atlas_complaint_index(df, post.index)
    log(f"{(si == post.index[OTHER_SCTID]).mean():.1%} of complaint rows have a complaint the Atlas does not know "
        "(scored as nosct:other)")
    mu, sd = post.mu_sigma(df["ed_age"].to_numpy(np.int64), df["is_male"].astype(bool).to_numpy(np.int64), si,
                           with_sigma=args.mean_prob)
    p_rows = mean_probability(mu, sd) if args.mean_prob else sigmoid(mu)
    del mu, sd
    score_diag_visits(df, p_rows, table, post.codes, groups=args.groups, n_boot=args.n_boot,
                      min_events=args.min_events, out=out, what="cohort" if args.all_rows else "test")

if __name__ == "__main__":
    main()
