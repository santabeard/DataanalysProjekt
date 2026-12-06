#!/usr/bin/env python3
"""Model 3.2, recalibrated Atlas + vitals (demo_model_update.ipynb section 3.2), on real data.

A new intercept and slope for the Atlas mortality log-odds s_i, plus the vital coefficients:

    logit p_i = a + b s_i + v_i' gamma,    a ~ N(0, 1),  b ~ N(1, 1),  gamma_k ~ N(0, 1)

v_i: per vital, the standardised value (0 when missing) and a missing flag (shared/models.py).
Fitted by Laplace on the TRAIN rows (--split's train file, or --data's hash-train rows); each
posterior N(mean, cov) over (a, b, gamma) is saved for score_model.py, which scores the TEST rows.

--target picks what is fitted, like the ED Atlas's two posteriors:
  death  one model on died_30d, on the Atlas mortality log-odds -> <model>_death_<job id>.npz
  diag   one model per Atlas diagnosis target (930: 3-character codes, blocks, chapters, NODIAG), each on
         that target's Atlas log-odds, stacked like atlas_diagnosis_posterior.npz -> <model>_diag_<job id>.npz
  both   the two. The truth of a diag target is shared.models.atlas_diag_labels of diag_codes_30d.

    sbatch src/batch/train.sbatch --model 3.2 --split 42/80_20 --target both   # from the repo root
    python3 src/core/training/train_model_32_recal.py --split 42/80_20
    python3 src/core/training/train_model_32_recal.py --data 100K   # data/train/100K_uu_train_clean.parquet
"""
import argparse

import numpy as np

# --- find src/ so shared.* can be imported (folders: shared/paths.py) ---
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from shared.data import posterior_outputs  # noqa: E402
from shared.models import (OUTCOME, DiagnosisPosterior, atlas_complaint_index, atlas_design,  # noqa: E402
                           build_design, coef_table, diag_row_labels, fit_each_target, fit_vital_spec,
                           save_diag_posterior, save_posterior, train_info, training_rows)
from shared.paths import ATLAS, ATLAS_DIAG  # noqa: E402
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
    ap.add_argument("--target", default="death", choices=["death", "diag", "both"],
                    help="death: one posterior on died_30d; diag: one stacked posterior over the Atlas's 930 diagnosis "
                         "targets; both: the two (default death)")
    ap.add_argument("--atlas", default=ATLAS, help="atlas_mortality_posterior.npz, the base of death (default: the repo's, or $ATLAS)")
    ap.add_argument("--atlas-diag", default=ATLAS_DIAG,
                    help="atlas_diagnosis_posterior.npz, the base of the diag targets (default: the repo's, or $ATLAS_DIAG)")
    ap.add_argument("--out", default=None, help="default data/models/32_recal_<death|diag>_<job id>.npz (one target only)")
    ap.add_argument("--outcome", default=OUTCOME, help="the death outcome column (default died_30d)")
    args = ap.parse_args()

    outs = posterior_outputs(args.target, args.out, "32_recal")
    tr, table, split = training_rows(args.data, args.split, args.source, args.outcome)
    spec = {"vitals": fit_vital_spec(tr)}
    info = {"outcome": args.outcome, "tables": [table], **train_info(tr)}
    e_w, n_w = tr["w"].to_numpy() * tr["y"].to_numpy(), tr["w"].to_numpy()

    if "death" in outs:
        X, offset, names = build_design("3.2", tr, spec, args.atlas)
        log(f"fitting 3.2 on died: {len(tr):,} rows, {len(names)} coefficients")
        prior_mean = np.r_[0.0, 1.0, np.zeros(len(names) - 2)]   # the slope on the Atlas score is centred on 1
        mean, cov = logistic_laplace(X, e_w, n_w, prior_mean=prior_mean, prior_sd=1.0, offset=offset)
        coef_table(names, mean, cov)
        save_posterior(outs["death"], "3.2", mean, cov, names, spec, dict(info), split=split)

    if "diag" in outs:
        atlas = DiagnosisPosterior(args.atlas_diag)
        Y = diag_row_labels(tr, table, atlas.codes)
        x = atlas_design(atlas.cr_basis, tr["ed_age"].to_numpy(), tr["is_male"].astype(bool).to_numpy(int))
        si = atlas_complaint_index(tr, atlas.index)
        log(f"fitting 3.2 on {len(atlas.codes)} diagnosis targets, {len(tr):,} rows each")

        def fit(j):
            X, offset, names = build_design("3.2", tr, spec, atlas_mu=atlas.mu_target(j, x, si))
            e_w = n_w * Y[:, j]
            prior_mean = np.r_[0.0, 1.0, np.zeros(len(names) - 2)]
            mean, cov = logistic_laplace(X, e_w, n_w, prior_mean=prior_mean, prior_sd=1.0, offset=offset)
            return mean, cov, {}

        means, covs, _ = fit_each_target(atlas.codes, fit)
        names = build_design("3.2", tr, spec, atlas_mu=atlas.mu_target(0, x, si))[2]
        save_diag_posterior(outs["diag"], "3.2", atlas.codes, means, covs, names, spec, dict(info), split=split)


if __name__ == "__main__":
    main()
