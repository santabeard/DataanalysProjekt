#!/usr/bin/env python3
"""Model 3.2, recalibrated Atlas + vitals (demo_model_update.ipynb section 3.2), on real data.

A new intercept and slope for the Atlas mortality log-odds s_i, plus the vital coefficients:

    logit p_i = a + b s_i + v_i' gamma,    a ~ N(0, 1),  b ~ N(1, 1),  gamma_k ~ N(0, 1)

v_i: per vital, the standardised value (0 when missing) and a missing flag (shared/models.py).
Fitted by Laplace on the TRAIN split of --train; the posterior N(mean, cov) over (a, b, gamma) is
saved for score_model.py, which scores the TEST split.

    python3 train_model_32_recal.py --train 100K          # data/train/100K_uu_train_clean.parquet
"""
import argparse

import numpy as np

# --- find src/ so shared.* can be imported (folders: shared/paths.py) ---
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from shared.data import train_clean_path  # noqa: E402
from shared.models import (OUTCOME, build_design, coef_table, fit_vital_spec, load_rows,  # noqa: E402
                           save_posterior, train_info)
from shared.paths import ATLAS  # noqa: E402
from shared.report import log  # noqa: E402
from shared.stats import logistic_laplace  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True,
                    help="train_clean with vitals: a label (100K = UU, swed:500K = SWED) or a path; its train split is used")
    ap.add_argument("--atlas", default=ATLAS, help="atlas_mortality_posterior.npz (default: the repo's, or $ATLAS)")
    ap.add_argument("--out", default="posterior_32_recal.npz")
    ap.add_argument("--outcome", default=OUTCOME)
    args = ap.parse_args()

    args.train = train_clean_path(args.train, "UU")
    df = load_rows(args.train, args.outcome)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    spec = {"vitals": fit_vital_spec(tr)}
    X, offset, names = build_design("3.2", tr, spec, args.atlas)
    prior_mean = np.r_[0.0, 1.0, np.zeros(len(names) - 2)]   # the slope on the Atlas score is centred on 1
    log(f"fitting 3.2 on {len(tr):,} rows, {len(names)} coefficients")
    mean, cov = logistic_laplace(X, tr["w"].to_numpy() * tr["y"].to_numpy(), tr["w"].to_numpy(),
                                 prior_mean=prior_mean, prior_sd=1.0, offset=offset)
    coef_table(names, mean, cov)
    save_posterior(args.out, "3.2", mean, cov, names, spec,
                   {"outcome": args.outcome, "tables": [args.train], **train_info(tr)})


if __name__ == "__main__":
    main()
