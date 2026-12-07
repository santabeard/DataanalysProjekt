#!/usr/bin/env python3
"""Score the ED Atlas 30-day mortality model on a train_clean table.

Same cohort and the same TEST rows as score_model.py (shared.models.load_rows), so the Atlas and
the update models 3.1 / 3.2 / 3.6 are scored on exactly the same visits:
  --split <seed>/<ratio>   every row of that split's test file (--source picks UU or SWED)
  --data <table>           the hash-test rows of a train_clean table
--all-rows scores every cohort visit of --data instead (fine for the Atlas alone, which saw none of
this data on UU; not comparable with the update models).

Per visit: the Atlas predicts each complaint row from age, sex and complaint (unknown complaints
-> nosct:other), and the rows are mixed by complaint_weight, as EdAtlas does. p is sigmoid(mu) by
default; --mean-prob uses E[sigmoid(z)], z ~ N(mu, sigma^2), via the probit approximation.
Predictions are scored with shared.stats.evaluate (via shared.models.score_visits), bootstrapping patients. Only aggregates are printed.

On SWED this is apparent performance: the Atlas was trained on SwED.

The metric table goes to data/scores/atlas_on_<table>_<job id>.csv unless --out says otherwise.

    sbatch src/batch/score_atlas.sbatch --split 42/80_20             # from the repo root
    python3 src/evaluation/scoring/atlas_mortality_score.py --data 100K   # UU data/train/100K_uu_train_clean
    python3 src/evaluation/scoring/atlas_mortality_score.py --data swed:500K --groups ed_hospital --n-boot 200
"""
import argparse

# --- find src/ so shared.* can be imported (folders: shared/paths.py) ---
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from pathlib import Path  # noqa: E402

from shared.data import output_path, run_id, split_file, train_clean_path  # noqa: E402
from shared.models import OUTCOME, atlas_mu_sigma, load_rows, score_visits  # noqa: E402
from shared.paths import ATLAS, SCORES  # noqa: E402
from shared.stats import mean_probability, sigmoid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="train_clean: a label (100K = UU, swed:500K = SWED) or a path")
    ap.add_argument("--split", default=None, help="a train_test_split.py split, <seed>/<ratio> e.g. 42/80_20: its test file")
    ap.add_argument("--source", default="UU", type=str.upper, choices=["UU", "SWED"],
                    help="with --split: which source's test file (default UU)")
    ap.add_argument("--atlas", default=ATLAS, help="atlas_mortality_posterior.npz (default: the repo's, or $ATLAS)")
    ap.add_argument("--groups", default=None, help="column to split the metrics by, e.g. ed_hospital or is_male")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples (0 = no CIs)")
    ap.add_argument("--mean-prob", action="store_true", help="use E[sigmoid(z)] instead of sigmoid(mu)")
    ap.add_argument("--all-rows", action="store_true", help="with --data: score every cohort visit, not only the hash-test rows")
    ap.add_argument("--out", default=None, help="the long result table CSV (default data/scores/atlas_on_<table>_<job id>.csv)")
    ap.add_argument("--predictions", default=None,
                    help="also write one row per scored visit (ed_visit_id, patient, y, p) to this parquet; "
                         "patient-level data, do not export")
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
    out = args.out or output_path(SCORES, f"atlas_on_{Path(table).stem}_{run_id()}.csv")
    mu, sigma = atlas_mu_sigma(df, args.atlas)
    df["p"] = mean_probability(mu, sigma) if args.mean_prob else sigmoid(mu)
    score_visits(df, table, OUTCOME, groups=args.groups, n_boot=args.n_boot, out=out,
                 predictions=args.predictions, what="cohort" if args.all_rows else "test")


if __name__ == "__main__":
    main()
