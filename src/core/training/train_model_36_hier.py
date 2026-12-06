#!/usr/bin/env python3
"""Model 3.6, hierarchical joint model (demo_model_update.ipynb section 3.6), on real data.

Old data: SWED with base features only (its vitals are ignored). New data: a table with vitals.
Each gets its own logistic model, fitted jointly; theta's intercept and base coefficients are
centred on beta's, and tau learns how far apart they are:

    logit p_i(old) = x_i' beta              x = (1, age, male, complaint one-hots)
    logit p_j(new) = w_j' theta             w = (x_j, v_j), v = vitals + missing flags
    beta ~ N(0, I),  theta_base ~ N(beta, tau^2 I),  theta_vitals ~ N(0, I),  tau ~ Half-Normal(1)

Fitted by Laplace on the TRAIN rows of both tables (--split's train files, or the hash-train rows), in the non-centred form theta_base = beta +
tau * delta, delta ~ N(0, I) (the same model; its mode exists, unlike the centred one's as tau -> 0).
The saved posterior is the Gaussian N(mean, cov) of theta, the model for new patients, by the
delta method at the mode, for score_model.py.

--target picks what is fitted, like the ED Atlas's two posteriors: death (died_30d) ->
36_hier_death_<job id>.npz; diag, the same joint model once per Atlas diagnosis target (930, the
truth shared.models.atlas_diag_labels of diag_codes_30d on both tables), stacked with float32
covariances -> 36_hier_diag_<job id>.npz; or both. diag is 930 joint fits: give it time.
Old rows with the same (age, sex, complaint) are summed first, so the SWED side stays small.

    sbatch src/batch/train.sbatch --model 3.6 --split 42/80_20 --target both   # from the repo root; SWED = old, UU = new
    python3 src/core/training/train_model_36_hier.py --split 42/80_20
    python3 src/core/training/train_model_36_hier.py --old 500K --new 100K   # SWED 500K_train_clean, UU 100K_uu_train_clean
"""
import argparse

import numpy as np
import pandas as pd

# --- find src/ so shared.* can be imported (folders: shared/paths.py) ---
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "shared" / "paths.py").is_file())))
from shared.data import posterior_outputs  # noqa: E402
from shared.models import (OUTCOME, base_features, build_design, coef_table, collapse_base,  # noqa: E402
                           diag_row_labels, fit_base_spec, fit_each_target, fit_vital_spec,
                           save_diag_posterior, save_posterior, train_info, training_rows)
from shared.paths import ATLAS_DIAG  # noqa: E402
from shared.report import log  # noqa: E402
from shared.stats import binomial, laplace_cov, logistic_laplace, newton_map  # noqa: E402


def fit_hier(Xo, eo, no, Xn, en, nn, pb, pv):
    """The joint Laplace fit. Returns theta's mean and covariance (the model for new patients), the
    mode of all parameters, their covariance, and the slices of beta and log tau in them."""
    pt = pb + pv
    # non-centred: theta_base = beta + tau * delta, delta ~ N(0, I). The same model as
    # theta_base ~ N(beta, tau^2 I), but its density stays bounded as tau -> 0, so the mode exists.
    ib, idl, iv, iu = slice(0, pb), slice(pb, 2 * pb), slice(2 * pb, 2 * pb + pv), 2 * pb + pv
    nphi = iu + 1

    def theta_of(phi):
        tau = np.exp(phi[iu])
        return np.r_[phi[ib] + tau * phi[idl], phi[iv]], tau

    def logpost(phi):
        beta, delta, tv, u = phi[ib], phi[idl], phi[iv], phi[iu]
        theta, tau = theta_of(phi)
        llo, go, Ho = binomial(Xo, eo, no, beta)
        lln, gn, Hn = binomial(Xn, en, nn, theta)
        gb, gv = gn[:pb], gn[pb:]
        Hbb, Hbv, Hvv = Hn[:pb, :pb], Hn[:pb, pb:], Hn[pb:, pb:]
        Hbb_d = Hbb @ delta
        # priors: beta, delta, theta_vitals ~ N(0, I); tau ~ Half-Normal(1) on u = log tau (Jacobian + u)
        f = llo + lln - 0.5 * (beta @ beta + delta @ delta + tv @ tv) - 0.5 * tau ** 2 + u
        g = np.empty(nphi)
        g[ib] = go + gb - beta
        g[idl] = tau * gb - delta
        g[iv] = gv - tv
        g[iu] = tau * delta @ gb - tau ** 2 + 1
        H = np.zeros((nphi, nphi))
        I_b = np.eye(pb)
        H[ib, ib] = Ho + Hbb - I_b
        H[ib, idl] = H[idl, ib] = tau * Hbb
        H[ib, iv] = Hbv
        H[iv, ib] = Hbv.T
        H[ib, iu] = H[iu, ib] = tau * Hbb_d
        H[idl, idl] = tau ** 2 * Hbb - I_b
        H[idl, iv] = tau * Hbv
        H[iv, idl] = tau * Hbv.T
        H[idl, iu] = H[iu, idl] = tau * gb + tau ** 2 * Hbb_d
        H[iv, iv] = Hvv - np.eye(pv)
        H[iv, iu] = H[iu, iv] = tau * (Hbv.T @ delta)
        H[iu, iu] = tau * delta @ gb + tau ** 2 * delta @ Hbb_d - 2 * tau ** 2
        return f, g, H

    beta0, _ = logistic_laplace(Xo, eo, no, prior_mean=0.0, prior_sd=1.0)
    phi0 = np.r_[beta0, np.zeros(pb), np.zeros(pv), np.log(0.5)]
    mode, H = newton_map(logpost, phi0)
    cov = laplace_cov(H)

    # theta = (beta + tau delta, vitals): its Gaussian approximation by the delta method at the mode
    theta, tau = theta_of(mode)
    J = np.zeros((pt, nphi))
    J[:pb, ib] = np.eye(pb)
    J[:pb, idl] = tau * np.eye(pb)
    J[:pb, iu] = tau * mode[idl]
    J[pb:, iv] = np.eye(pv)
    cov_theta = J @ cov @ J.T

    return theta, cov_theta, mode, cov, ib, iu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default=None,
                    help="old data, base features only: a label (500K = SWED, uu:100K = UU) or a path; its hash-train rows")
    ap.add_argument("--new", default=None,
                    help="new data with vitals: a label (100K = UU, swed:500K = SWED) or a path; its hash-train rows")
    ap.add_argument("--split", default=None,
                    help="a train_test_split.py split, <seed>/<ratio> e.g. 42/80_20: its SWED train file is the old "
                         "data, its UU train file the new; replaces --old and --new")
    ap.add_argument("--target", default="death", choices=["death", "diag", "both"],
                    help="death: one posterior on died_30d; diag: one stacked posterior over the Atlas's 930 diagnosis "
                         "targets; both: the two (default death)")
    ap.add_argument("--atlas-diag", default=ATLAS_DIAG,
                    help="atlas_diagnosis_posterior.npz: only its list of diagnosis targets is used (default: the repo's)")
    ap.add_argument("--out", default=None, help="default data/models/36_hier_<death|diag>_<job id>.npz (one target only)")
    ap.add_argument("--outcome", default=OUTCOME, help="the death outcome column (default died_30d)")
    ap.add_argument("--complaint-min-count", type=int, default=30)
    args = ap.parse_args()

    if not args.split and not (args.old and args.new):
        ap.error("give --split, or both --old and --new")
    outs = posterior_outputs(args.target, args.out, "36_hier")
    old, old_table, _ = training_rows(args.old, args.split, "SWED", args.outcome)
    new, new_table, split = training_rows(args.new, args.split, "UU", args.outcome)
    spec = {"vitals": fit_vital_spec(new),
            "base": fit_base_spec(pd.concat([old, new], ignore_index=True)[["ed_age", "complaint_sctid", "w"]],
                                  args.complaint_min_count)}
    log(f"complaint vocabulary: {len(spec['base']['complaints'])} codes with >= {args.complaint_min_count} rows")
    info = {"outcome": args.outcome, "tables": [old_table, new_table], **train_info(old, new)}

    oc = collapse_base(old)
    Xo, bnames = base_features(oc, spec["base"])
    no = oc["n"].to_numpy()
    Xn, _, tnames = build_design("3.6", new, spec)
    nn = new["w"].to_numpy()
    pb, pt = Xo.shape[1], Xn.shape[1]
    pv = pt - pb
    assert tnames[:pb] == bnames
    log(f"old: {len(old):,} rows -> {len(oc):,} cells; new: {len(new):,} rows; "
        f"beta {pb} + delta {pb} + vitals {pv} coefficients + log tau")

    if "death" in outs:
        log("fitting 3.6 on died: start from the old data alone, then the joint fit")
        theta, cov_theta, mode, cov, ib, iu = fit_hier(Xo, oc["e"].to_numpy(), no, Xn, nn * new["y"].to_numpy(), nn, pb, pv)
        u_sd = np.sqrt(cov[iu, iu])
        log(f"tau = {np.exp(mode[iu]):.3f}  (95% {np.exp(mode[iu] - 1.96 * u_sd):.3f} - {np.exp(mode[iu] + 1.96 * u_sd):.3f}); "
            "small tau = the new data's base coefficients stay close to the old ones")
        coef_table(tnames, theta, cov_theta)
        save_posterior(outs["death"], "3.6", theta, cov_theta, tnames, spec, dict(info), split=split,
                       extra={"beta_mean": mode[ib], "beta_names": np.array(bnames),
                              "log_tau_mean": mode[iu], "log_tau_sd": u_sd})

    if "diag" in outs:
        codes = [str(c) for c in np.load(args.atlas_diag)["icd_codes"]]
        Yo, Yn = diag_row_labels(old, old_table, codes), diag_row_labels(new, new_table, codes)
        cells = old.groupby(["ed_age", "is_male", "complaint_sctid"]).ngroup()   # the rows of oc, in its order
        ok = (cells.notna() & (cells >= 0)).to_numpy()
        cells, w_old = cells[ok].to_numpy(int), old["w"].to_numpy()[ok]
        log(f"fitting 3.6 on {len(codes)} diagnosis targets")

        def fit(j):
            eo = np.bincount(cells, weights=w_old * Yo[ok, j], minlength=len(oc))
            theta, cov_theta, mode, cov, ib, iu = fit_hier(Xo, eo, no, Xn, nn * Yn[:, j], nn, pb, pv)
            return theta, cov_theta.astype(np.float32), {"log_tau_mean": mode[iu], "log_tau_sd": np.sqrt(cov[iu, iu])}

        means, covs, extra = fit_each_target(codes, fit)
        save_diag_posterior(outs["diag"], "3.6", codes, means, covs.astype(np.float32), tnames, spec, dict(info),
                            split=split, extra={"beta_names": np.array(bnames), **extra})


if __name__ == "__main__":
    main()
