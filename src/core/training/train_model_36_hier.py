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
Old rows with the same (age, sex, complaint) are summed first, so the SWED side stays small.

    sbatch src/batch/train.sbatch --model 3.6 --split 42/80_20     # from the repo root; SWED train = old, UU train = new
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
from shared.data import output_path, run_id  # noqa: E402
from shared.models import (OUTCOME, base_features, build_design, coef_table, collapse_base,  # noqa: E402
                           fit_base_spec, fit_vital_spec, save_posterior, train_info, training_rows)
from shared.paths import MODELS  # noqa: E402
from shared.report import log  # noqa: E402
from shared.stats import binomial, laplace_cov, logistic_laplace, newton_map  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default=None,
                    help="old data, base features only: a label (500K = SWED, uu:100K = UU) or a path; its hash-train rows")
    ap.add_argument("--new", default=None,
                    help="new data with vitals: a label (100K = UU, swed:500K = SWED) or a path; its hash-train rows")
    ap.add_argument("--split", default=None,
                    help="a train_test_split.py split, <seed>/<ratio> e.g. 42/80_20: its SWED train file is the old "
                         "data, its UU train file the new; replaces --old and --new")
    ap.add_argument("--out", default=None, help="default data/models/36_hier_<job id>.npz")
    ap.add_argument("--outcome", default=OUTCOME)
    ap.add_argument("--complaint-min-count", type=int, default=30)
    args = ap.parse_args()

    if not args.split and not (args.old and args.new):
        ap.error("give --split, or both --old and --new")
    old, old_table, _ = training_rows(args.old, args.split, "SWED", args.outcome)
    new, new_table, split = training_rows(args.new, args.split, "UU", args.outcome)
    out = args.out or output_path(MODELS, f"36_hier_{run_id()}.npz")
    spec = {"vitals": fit_vital_spec(new),
            "base": fit_base_spec(pd.concat([old, new], ignore_index=True)[["ed_age", "complaint_sctid", "w"]],
                                  args.complaint_min_count)}
    log(f"complaint vocabulary: {len(spec['base']['complaints'])} codes with >= {args.complaint_min_count} rows")

    oc = collapse_base(old)
    Xo, bnames = base_features(oc, spec["base"])
    eo, no = oc["e"].to_numpy(), oc["n"].to_numpy()
    Xn, _, tnames = build_design("3.6", new, spec)
    en, nn = new["w"].to_numpy() * new["y"].to_numpy(), new["w"].to_numpy()
    pb, pt = Xo.shape[1], Xn.shape[1]
    pv = pt - pb
    assert tnames[:pb] == bnames
    log(f"old: {len(old):,} rows -> {len(oc):,} cells; new: {len(new):,} rows; "
        f"beta {pb} + delta {pb} + vitals {pv} coefficients + log tau")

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

    log("start: beta from the old data alone")
    beta0, _ = logistic_laplace(Xo, eo, no, prior_mean=0.0, prior_sd=1.0)
    phi0 = np.r_[beta0, np.zeros(pb), np.zeros(pv), np.log(0.5)]
    log("joint fit")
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

    u_sd = np.sqrt(cov[iu, iu])
    log(f"tau = {tau:.3f}  (95% {np.exp(mode[iu] - 1.96 * u_sd):.3f} - {np.exp(mode[iu] + 1.96 * u_sd):.3f}); "
        "small tau = the new data's base coefficients stay close to the old ones")
    coef_table(tnames, theta, cov_theta)
    save_posterior(out, "3.6", theta, cov_theta, tnames, spec,
                   {"outcome": args.outcome, "tables": [old_table, new_table], **train_info(old, new)}, split=split,
                   extra={"beta_mean": mode[ib], "beta_names": np.array(bnames),
                          "log_tau_mean": mode[iu], "log_tau_sd": u_sd})

if __name__ == "__main__":
    main()
