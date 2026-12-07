#!/usr/bin/env python3
"""Score posteriors from src/core/training/train_model_31_fixed / 32_recal / 36_hier on their TEST rows.

--posterior is a file, or a training job id: every posterior that job made is scored, a death one
(<model>_death_<id>.npz) and / or a diag one (<model>_diag_<id>.npz), one CSV each.

The posterior file says which split it was trained with, and it is scored on the same one, so no
row the model was fitted on is ever scored (shared.models.test_rows):
  --split training   every row of that split's test file (--data is refused)
  --data training    the hash-test rows of --data, by default the table it was trained on
Prediction per row: eta ~ N(o + x.mean, x' cov x) from the saved Laplace posterior; the row's p is
sigmoid(mean eta), or with --mean-prob E[sigmoid(eta)]; a visit's p is the complaint-weighted sum.
death: scored like the Atlas mortality model (shared.models.score_visits).
diag:  each of the 930 targets predicted from its own coefficients (3.1 / 3.2 on that target's Atlas
       log-odds) and scored like score_atlas_diag.py (shared.models.score_diag_visits), so the two
       compare target by target. Bootstrapping 930 targets is slow: --n-boot defaults to 100 for diag.
Metrics come from shared.stats.evaluate, bootstrapping patients. Only aggregates are printed.
Each metric table goes to data/scores/<posterior>_on_<table>_<job id>.csv unless --out says otherwise.

    sbatch src/batch/score.sbatch --posterior 123456                 # from the repo root; 123456 = the training job id
    python3 src/evaluation/scoring/score_model.py --posterior data/models/32_recal_death_123456.npz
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

from shared.data import output_path, posterior_paths, run_id  # noqa: E402
from shared.models import (OUTCOME, DiagnosisPosterior, atlas_complaint_index, atlas_design,  # noqa: E402
                           build_design, load_posterior, score_diag_visits, score_visits, test_rows)
from shared.paths import ATLAS, ATLAS_DIAG, SCORES  # noqa: E402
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


def score_death(post, test, table, out, args):
    X, offset, names = build_design(post["model"], test, post["spec"], args.atlas)
    if names != post["names"]:
        sys.exit("the features built for this table do not match the posterior's coefficients")
    test["p"] = predict_rows(X, offset, post["mean"], post["cov"], args.mean_prob)
    score_visits(test, table, post["info"]["outcome"], groups=args.groups,
                 n_boot=1000 if args.n_boot is None else args.n_boot, out=out, predictions=args.predictions)


def score_diag(post, test, table, out, args):
    codes, model = post["codes"], post["model"]
    p_rows = np.empty((len(test), len(codes)))
    if model == "3.6":  # the same features for every target
        X, offset, names = build_design(model, test, post["spec"])
    else:               # each target on its own Atlas log-odds
        atlas = DiagnosisPosterior(args.atlas_diag, codes)
        x = atlas_design(atlas.cr_basis, test["ed_age"].to_numpy(), test["is_male"].astype(bool).to_numpy(int))
        si = atlas_complaint_index(test, atlas.index)
    for j in range(len(codes)):
        if model != "3.6":
            X, offset, names = build_design(model, test, post["spec"], atlas_mu=atlas.mu_target(j, x, si))
        if j == 0 and names != post["names"]:
            sys.exit("the features built for this table do not match the posterior's coefficients")
        p_rows[:, j] = predict_rows(X, offset, post["means"][j], post["covs"][j].astype(np.float64), args.mean_prob)
    score_diag_visits(test, p_rows, table, codes, groups=args.groups,
                      n_boot=100 if args.n_boot is None else args.n_boot, out=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posterior", required=True,
                    help="a posterior .npz, or the training job id (scores every data/models/*_<id>.npz)")
    ap.add_argument("--data", default=None,
                    help="only for a posterior trained with --data: the train_clean to score (its hash-test rows), "
                         "a label (100K = UU, swed:500K = SWED) or a path; default the table it was trained on")
    ap.add_argument("--atlas", default=ATLAS, help="atlas_mortality_posterior.npz for 3.1 / 3.2 death (default: the repo's, or $ATLAS)")
    ap.add_argument("--atlas-diag", default=ATLAS_DIAG,
                    help="atlas_diagnosis_posterior.npz for 3.1 / 3.2 diag (default: the repo's, or $ATLAS_DIAG)")
    ap.add_argument("--groups", default=None, help="column to split the metrics by, e.g. ed_hospital")
    ap.add_argument("--n-boot", type=int, default=None, help="bootstrap resamples (default 1000 for death, 100 for diag)")
    ap.add_argument("--mean-prob", action="store_true", help="average sigmoid over the posterior of eta")
    ap.add_argument("--out", default=None, help="the long result table CSV (default data/scores/<posterior>_on_<table>_<job id>.csv); "
                                                "only when one posterior is scored")
    ap.add_argument("--predictions", default=None,
                    help="death only: also write one row per test visit (ed_visit_id, patient, y, p) to this parquet; "
                         "patient-level data, do not export")
    args = ap.parse_args()

    paths = posterior_paths(args.posterior)
    if args.out and len(paths) > 1:
        ap.error(f"--out names one file, but {len(paths)} posteriors are scored: {paths}")
    for path in paths:
        post = load_posterior(path)
        info = post["info"]
        log(f"{path}: model {post['model']} ({info['description']}), {post['kind']} ({info['outcome']}), "
            f"trained {info['created']} on " + ", ".join(f"{s}: {d['patients']:,} patients" for s, d in info["trained_on"].items()))
        cohort = info["outcome"] if post["kind"] == "death" else info.get("cohort_outcome", OUTCOME)
        test, table = test_rows(post, args.data, cohort)
        out = args.out or output_path(SCORES, f"{Path(path).stem}_on_{Path(table).stem}_{run_id()}.csv")
        (score_death if post["kind"] == "death" else score_diag)(post, test, table, out, args)

if __name__ == "__main__":
    main()
