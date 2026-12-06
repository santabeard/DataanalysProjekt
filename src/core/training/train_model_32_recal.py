#!/usr/bin/env python3
"""Model 3.2, recalibrated Atlas + vitals (demo_model_update.ipynb section 3.2), on real data.

A new intercept and slope for the Atlas mortality log-odds s_i, plus the vital coefficients:

    logit p_i = a + b s_i + v_i' gamma,    a ~ N(0, 1),  b ~ N(1, 1),  gamma_k ~ N(0, 1)

v_i: per vital, the standardised value (0 when missing) and a missing flag (shared/models.py).
Fitted by Laplace on the TRAIN rows (--split's train file, or --data's hash-train rows); the posterior N(mean, cov) over (a, b, gamma) is
saved for score_model.py, which scores the TEST split.

    sbatch src/batch/train.sbatch --model 3.2 --split 42/80_20     # from the repo root
    python3 src/core/training/train_model_32_recal.py --split 42/80_20
    python3 src/core/training/train_model_32_recal.py --data 100K   # data/train/100K_uu_train_clean.parquet
"""
import argparse

import numpy as np

# --- find src/ so shared.* can be imported (folders: shared/paths.py) ---
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from shared.data import output_path, run_id  # noqa: E402
from shared.models import (OUTCOME, build_design, coef_table, fit_vital_spec, save_posterior,  # noqa: E402
                           train_info, training_rows)
from shared.paths import ATLAS, MODELS  # noqa: E402
from shared.report import log  # noqa: E402
from shared.stats import logistic_laplace  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", "--train", dest="data", default=None,
                    help="train_clean with vitals: a label (100K = UU, swed:500K = SWED) or a path; its hash-train rows")
    ap.add_argument("--split", default=None,
                    help="a train_test_split.py split, <seed>/<ratio> e.g. 42/80_20: every row of its train file")
    ap.add_argument("--source", default="UU", type=str.upper, choices=["UU", "SWED"],
                    help="with --split: which source's train file (default UU)")
    ap.add_argument("--atlas", default=ATLAS, help="atlas_mortality_posterior.npz (default: the repo's, or $ATLAS)")
    ap.add_argument("--out", default=None, help="default data/models/32_recal_<job id>.npz")
    ap.add_argument("--outcome", default=OUTCOME)
    args = ap.parse_args()

    tr, table, split = training_rows(args.data, args.split, args.source, args.outcome)
    out = args.out or output_path(MODELS, f"32_recal_{run_id()}.npz")
    spec = {"vitals": fit_vital_spec(tr)}
    X, offset, names = build_design("3.2", tr, spec, args.atlas)
    prior_mean = np.r_[0.0, 1.0, np.zeros(len(names) - 2)]   # the slope on the Atlas score is centred on 1
    log(f"fitting 3.2 on {len(tr):,} rows, {len(names)} coefficients")
    mean, cov = logistic_laplace(X, tr["w"].to_numpy() * tr["y"].to_numpy(), tr["w"].to_numpy(),
                                 prior_mean=prior_mean, prior_sd=1.0, offset=offset)
    coef_table(names, mean, cov)
    save_posterior(out, "3.2", mean, cov, names, spec,
                   {"outcome": args.outcome, "tables": [table], **train_info(tr)}, split=split)


if __name__ == "__main__":
    main()
