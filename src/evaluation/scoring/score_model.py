#!/usr/bin/env python3
"""Score a posterior from src/core/training/train_model_31_fixed / 32_recal / 36_hier on its TEST rows.

The posterior file says which split it was trained with, and it is scored on the same one, so no
row the model was fitted on is ever scored (shared.models.test_rows):
  --split training   every row of that split's test file (--data is refused)
  --data training    the hash-test rows of --data, by default the table it was trained on
Prediction per row: eta ~ N(o + x.mean, x' cov x) from the saved Laplace posterior; the row's p is
sigmoid(mean eta), or with --mean-prob E[sigmoid(eta)]; a visit's p is the complaint-weighted sum.
Metrics come from shared.stats.evaluate (via shared.models.score_visits), bootstrapping patients. Only aggregates are printed.
The metric table goes to data/scores/<posterior>_on_<table>_<job id>.csv unless --out says otherwise.

    sbatch src/batch/score.sbatch --posterior 123456                 # from the repo root; 123456 = the training job id
    python3 src/evaluation/scoring/score_model.py --posterior data/models/32_recal_123456.npz
    python3 src/evaluation/scoring/score_model.py --posterior 123456 --groups ed_hospital --n-boot 200
"""
import argparse
import sys

import numpy as np

# --- find src/ so shared.* can be imported (folders: shared/paths.py) ---
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from pathlib import Path  # noqa: E402

from shared.data import output_path, posterior_path, run_id  # noqa: E402
from shared.models import build_design, load_posterior, score_visits, test_rows  # noqa: E402
from shared.paths import ATLAS, SCORES  # noqa: E402
from shared.report import log  # noqa: E402
from shared.stats import mean_probability, sigmoid  # noqa: E402


def predict_rows(X, offset, mean, cov, mean_prob, chunk=50_000):
    """P(outcome) per row from the Gaussian posterior over the coefficients."""
    p = np.empty(X.shape[0])
    for s in range(0, X.shape[0], chunk):
        Xc = X[s:s + chunk].toarray()
        eta = Xc @ mean + offset[s:s + chunk]
        if mean_prob:  # E[sigmoid(eta)], eta ~ N(mean, x' cov x)
            p[s:s + chunk] = mean_probability(eta, np.sqrt(np.maximum(((Xc @ cov) * Xc).sum(axis=1), 0)))
        else:
            p[s:s + chunk] = sigmoid(eta)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posterior", required=True,
                    help="a posterior .npz, or the training job id (finds data/models/*_<id>.npz)")
    ap.add_argument("--data", default=None,
                    help="only for a posterior trained with --data: the train_clean to score (its hash-test rows), "
                         "a label (100K = UU, swed:500K = SWED) or a path; default the table it was trained on")
    ap.add_argument("--atlas", default=ATLAS, help="atlas_mortality_posterior.npz for 3.1 / 3.2 (default: the repo's, or $ATLAS)")
    ap.add_argument("--groups", default=None, help="column to split the metrics by, e.g. ed_hospital")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--mean-prob", action="store_true", help="average sigmoid over the posterior of eta")
    ap.add_argument("--out", default=None, help="the long result table CSV (default data/scores/<posterior>_on_<table>_<job id>.csv)")
    ap.add_argument("--predictions", default=None,
                    help="also write one row per test visit (ed_visit_id, patient, y, p) to this parquet; "
                         "patient-level data, do not export")
    args = ap.parse_args()

    args.posterior = posterior_path(args.posterior)
    post = load_posterior(args.posterior)
    info = post["info"]
    log(f"model {post['model']} ({info['description']}), outcome {info['outcome']}, trained {info['created']} on "
        + ", ".join(f"{s}: {d['patients']:,} patients" for s, d in info["trained_on"].items()))

    test, table = test_rows(post, args.data, info["outcome"])
    out = args.out or output_path(SCORES, f"{Path(args.posterior).stem}_on_{Path(table).stem}_{run_id()}.csv")
    X, offset, names = build_design(post["model"], test, post["spec"], args.atlas)
    if names != post["names"]:
        sys.exit("the features built for this table do not match the posterior's coefficients")

    test["p"] = predict_rows(X, offset, post["mean"], post["cov"], args.mean_prob)
    score_visits(test, table, info["outcome"], groups=args.groups, n_boot=args.n_boot,
                 out=out, predictions=args.predictions)


if __name__ == "__main__":
    main()
