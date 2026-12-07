"""The maths: the logistic link, logistic fits (plain and Bayesian), and scoring predictions.

    from shared.stats import sigmoid, logistic_laplace, evaluate, as_table

Sections:
  link         sigmoid, mean_probability
  fits         fit_logistic (plain maximum likelihood), binomial / newton_map / laplace_cov /
               logistic_laplace (Bayesian, Laplace approximation)
  metrics      auroc, log_loss, calibration, binary_metrics, evaluate, as_table

evaluate(y, p, groups) is the one scoring function for every model in the project. Metrics follow
Docs/evaluation/METRICS.md:

  n, events, prevalence    how much there is to score
  auroc                    discrimination; ties count 1/2
  oe                       observed / expected events (ideal 1)
  cal_intercept, cal_slope alpha and beta of logit P(y=1) = alpha + beta * logit(p), fitted jointly
                           as METRICS.md defines them (ideal 0 and 1)
  log_loss                 mean negative log-likelihood
  brier, bss               Brier score; skill score against predicting the prevalence for everyone
  nagelkerke               Nagelkerke R^2 against the same prevalence-only null model

Every metric gets a percentile bootstrap CI. Pass `cluster` (patient IDs) to resample patients
instead of rows, so a patient's visits stay together.

Shapes:
  y, p  (n,) for one outcome (e.g. died_30d), or (n, K) for K outcomes (e.g. one column per
        diagnosis panel code). NaN in p means "not predicted": that cell is left out.
  groups optional (n,) labels (hospital, sex, age band...). Metrics are computed for all rows
        (group "all") and separately within each group.

With K > 1 outcomes, outcome "summary" holds auroc_micro (all patient-code pairs pooled),
auroc_macro (mean AUROC over codes with >= min_events events and non-events) and the mean of
every other metric over the same codes.

Rows are scored as given: train_clean has one row per complaint, so pass one row per visit.

    res = evaluate(y, p, groups=hospital, cluster=patient_id, outcomes=panel_codes)
    as_table(res)                       # one row per (group, outcome), metric columns
"""
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from scipy.stats import rankdata

from shared.report import log

EPS = 1e-12
METRICS = ["n", "events", "prevalence", "auroc", "oe", "cal_intercept", "cal_slope",
           "log_loss", "brier", "bss", "nagelkerke"]
COUNTS = {"n", "events"}  # reported without a CI


# ----------------------------------------------------------------------------- link
def sigmoid(z):
    """1 / (1 + exp(-z)), without overflow warnings."""
    return expit(z)


def mean_probability(mu, sigma):
    """E[sigmoid(z)] for z ~ N(mu, sigma^2), by the probit approximation."""
    return sigmoid(np.asarray(mu) / np.sqrt(1 + np.pi * np.asarray(sigma) ** 2 / 8))


# ----------------------------------------------------------------------------- fits
def fit_logistic(D, y, *, b0=None, max_iter=100, ridge=1e-8, tol=1e-8):
    """Maximum-likelihood logistic regression of y on the dense design D, by Newton-Raphson.

    Returns (coefficients, covariance = inverse information, converged). ridge is added to the
    information's diagonal so a near-singular step still solves."""
    b = np.zeros(D.shape[1]) if b0 is None else np.array(b0, dtype=float)
    H = np.eye(D.shape[1])
    for _ in range(max_iter):
        pr = sigmoid(D @ b)
        H = (D * (pr * (1 - pr))[:, None]).T @ D + ridge * np.eye(D.shape[1])
        step = np.linalg.solve(H, D.T @ (y - pr))
        b += step
        if np.abs(step).max() < tol:
            return b, np.linalg.inv(H), True
    return b, np.linalg.inv(H), False


def binomial(X, e, n, beta, offset=0.0):
    """log-likelihood, gradient and Hessian of sum_r [e_r eta_r - n_r log(1 + exp eta_r)], eta = X beta + offset."""
    eta = X @ beta + offset
    mu = sigmoid(eta)
    ll = float((e * eta - n * np.logaddexp(0.0, eta)).sum())
    g = X.T @ (e - n * mu)
    W = n * mu * (1 - mu)
    H = -(X.T @ sparse.csr_matrix(X.multiply(W[:, None]))).toarray()
    return ll, np.asarray(g).ravel(), H


def newton_map(logpost, x0, max_iter=200, tol=1e-7):
    """Maximise logpost (returns value, gradient, Hessian) by damped Newton; returns (mode, Hessian)."""
    x = np.asarray(x0, dtype=float).copy()
    f, g, H = logpost(x)
    I = np.eye(len(x))
    for it in range(max_iter):
        lam = 0.0
        while True:  # make -H positive definite before solving
            try:
                L = np.linalg.cholesky(-H + lam * I)
                break
            except np.linalg.LinAlgError:
                lam = max(2 * lam, 1e-6)
        step = np.linalg.solve(L.T, np.linalg.solve(L, g))
        t = 1.0
        while True:  # backtrack until the log posterior does not drop
            fn, gn, Hn = logpost(x + t * step)
            if np.isfinite(fn) and fn >= f - 1e-9 * abs(f):
                break
            t /= 2
            if t < 1e-12:
                raise RuntimeError("Newton line search failed")
        x, f, g, H = x + t * step, fn, gn, Hn
        if np.abs(t * step).max() < tol:
            log(f"  Newton converged in {it + 1} steps, log posterior {f:.3f}")
            return x, H
    raise RuntimeError(f"Newton did not converge in {max_iter} steps")


def laplace_cov(H):
    """Posterior covariance (-H)^-1; fails loudly if the mode is not a maximum."""
    try:
        L = np.linalg.cholesky(-H)
    except np.linalg.LinAlgError:
        sys.exit("the Hessian at the mode is not negative definite: no Laplace approximation")
    Linv = np.linalg.inv(L)
    return Linv.T @ Linv


def logistic_laplace(X, e, n, prior_mean, prior_sd, offset=0.0):
    """Laplace posterior N(mode, cov) of a binomial logistic regression with independent normal priors.

    X sparse (rows x coefficients), e events and n trials per row (weights allowed)."""
    p = X.shape[1]
    m = np.broadcast_to(np.asarray(prior_mean, float), (p,))
    s2 = np.broadcast_to(np.asarray(prior_sd, float), (p,)) ** 2

    def logpost(b):
        ll, g, H = binomial(X, e, n, b, offset)
        return ll - 0.5 * ((b - m) ** 2 / s2).sum(), g - (b - m) / s2, H - np.diag(1 / s2)

    mode, H = newton_map(logpost, m)
    return mode, laplace_cov(H)


# ----------------------------------------------------------------------------- metrics, one outcome
def auroc(y, p):
    """Mann-Whitney AUROC (ties count 1/2); NaN without events or non-events.

    y, p of shape (n,) give a number; (n, K) give one AUROC per column."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    n1 = y.sum(axis=0)
    n0 = len(y) - n1
    with np.errstate(divide="ignore", invalid="ignore"):
        a = ((rankdata(p, axis=0) * y).sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)
    a = np.where((n1 == 0) | (n0 == 0), np.nan, a)
    return float(a) if a.ndim == 0 else a


def log_loss(y, p, eps=EPS):
    """Mean negative log-likelihood, with p clipped to [eps, 1 - eps]."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def calibration(y, p, *, max_iter=50, ridge=1e-10):
    """(intercept, slope) of the logistic regression of y on logit(p).

    NaN when the fit is undefined: no events, no non-events, or no convergence."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.min() == y.max():
        return np.nan, np.nan
    x = np.log(p / (1 - p))
    b, _, converged = fit_logistic(np.column_stack([np.ones_like(x), x]), y, b0=[0.0, 1.0],
                                   max_iter=max_iter, ridge=ridge)
    return (b[0], b[1]) if converged else (np.nan, np.nan)


def binary_metrics(y, p):
    """All METRICS for one outcome. y in {0, 1}, p in (0, 1), same length, no NaN."""
    n = len(y)
    events = y.sum()
    out = dict.fromkeys(METRICS, np.nan)
    out.update(n=n, events=events)
    if n == 0:
        return out
    q = events / n
    p = np.clip(p, EPS, 1 - EPS)
    ll = -log_loss(y, p) * n
    out.update(prevalence=q, log_loss=-ll / n, brier=((p - y) ** 2).mean(), oe=events / p.sum(),
               auroc=auroc(y, p))
    out["cal_intercept"], out["cal_slope"] = calibration(y, p)
    if 0 < q < 1:
        out["bss"] = 1 - out["brier"] / (q * (1 - q))
        ll0 = events * np.log(q) + (n - events) * np.log(1 - q)
        cox_snell = 1 - np.exp(2 * (ll0 - ll) / n)
        out["nagelkerke"] = cox_snell / (1 - np.exp(2 * ll0 / n))
    return out


# ----------------------------------------------------------------------------- metrics, many outcomes
def _outcome_metrics(y, p):
    """binary_metrics for one outcome, skipping cells with no prediction (NaN in p)."""
    known = ~np.isnan(p)
    return binary_metrics(y[known], p[known])


def _summary_metrics(per_outcome, Y, P, min_events):
    """Pooled and mean metrics over outcomes with enough events and non-events."""
    known = ~np.isnan(P)
    eligible = [m for m in per_outcome if m["events"] >= min_events and m["n"] - m["events"] >= min_events]
    summary = {
        ("summary", "auroc_micro"): auroc(Y[known], P[known]),
        ("summary", "n_codes"): len(eligible),
    }
    for key in METRICS:
        if key in COUNTS:
            continue
        vals = np.array([m[key] for m in eligible], dtype=float)
        metric = "auroc_macro" if key == "auroc" else key
        summary[("summary", metric)] = np.nanmean(vals) if np.isfinite(vals).any() else np.nan
    return summary


def _point(Y, P, names, min_events):
    """{(outcome, metric): value} for every outcome, plus "summary" when there are several."""
    res, per_outcome = {}, []
    for k, name in enumerate(names):
        metrics = _outcome_metrics(Y[:, k], P[:, k])
        res.update({(name, key): value for key, value in metrics.items()})
        per_outcome.append(metrics)
    if len(names) > 1:
        res.update(_summary_metrics(per_outcome, Y, P, min_events))
    return res


def _cluster_layout(cluster, n_rows):
    """Rows grouped by cluster: the order that puts a cluster together, where it starts, how long it is.

    No cluster means each row is its own group, so the bootstrap resamples rows."""
    if cluster is None:
        codes = np.arange(n_rows)
    else:
        codes = np.unique(cluster, return_inverse=True)[1]
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return order, starts, counts


def _boot_index(rng, order, starts, counts):
    """Row indices of one bootstrap sample: whole clusters drawn with replacement."""
    drawn = rng.integers(0, len(counts), len(counts))
    sizes = counts[drawn]
    start_in_sample = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    source_row = np.repeat(starts[drawn], sizes)
    within_cluster = np.arange(sizes.sum()) - np.repeat(start_in_sample, sizes)
    return order[source_row + within_cluster]


def _score(Y, P, cluster, names, n_boot, alpha, min_events, rng):
    point = _point(Y, P, names, min_events)
    if n_boot == 0:
        return {key: (value, np.nan, np.nan) for key, value in point.items()}
    order, starts, counts = _cluster_layout(cluster, len(Y))
    draws = {key: np.empty(n_boot) for key in point}
    for b in range(n_boot):
        rows = _boot_index(rng, order, starts, counts)
        resampled = _point(Y[rows], P[rows], names, min_events)
        for key in draws:
            draws[key][b] = resampled.get(key, np.nan)
    out = {}
    for key, value in point.items():
        if key[1] in COUNTS or key[1] == "n_codes" or np.isnan(draws[key]).all():
            out[key] = (value, np.nan, np.nan)
        else:
            lo, hi = np.nanquantile(draws[key], [alpha / 2, 1 - alpha / 2])
            out[key] = (value, lo, hi)
    return out


def evaluate(y, p, groups=None, *, outcomes=None, cluster=None, n_boot=1000, ci=0.95,
             min_events=10, seed=0):
    """Score predictions p against labels y; see the module docstring.

    Returns a long DataFrame: group, outcome, metric, estimate, ci_low, ci_high.
    """
    Y = np.asarray(y, dtype=float)
    P = np.asarray(p, dtype=float)
    if Y.ndim == 1:
        Y, P = Y[:, None], P[:, None]
    if Y.shape != P.shape:
        raise ValueError(f"y has shape {Y.shape} but p has {P.shape}")
    if np.isnan(Y).any() or not np.isin(Y, [0, 1]).all():
        raise ValueError("y must be 0/1 with no missing values")
    finite = P[~np.isnan(P)]
    if ((finite < 0) | (finite > 1)).any():
        raise ValueError("p must lie in [0, 1] (NaN allowed for 'not predicted')")
    names = list(outcomes) if outcomes is not None else (["y"] if Y.shape[1] == 1 else list(range(Y.shape[1])))
    if len(names) != Y.shape[1]:
        raise ValueError(f"{len(names)} outcome names for {Y.shape[1]} outcomes")
    cluster = None if cluster is None else np.asarray(cluster)

    rng = np.random.default_rng(seed)
    subsets = [("all", np.ones(len(Y), dtype=bool))]
    if groups is not None:
        g = pd.Series(np.asarray(groups))
        subsets += [(val, (g == val).to_numpy()) for val in g.dropna().unique()]

    rows = []
    for gname, mask in subsets:
        res = _score(Y[mask], P[mask], None if cluster is None else cluster[mask],
                     names, n_boot, 1 - ci, min_events, rng)
        rows += [(gname, o, m, *v) for (o, m), v in res.items()]
    return pd.DataFrame(rows, columns=["group", "outcome", "metric", "estimate", "ci_low", "ci_high"])


def as_table(res, ci=True, digits=3):
    """Wide view: one row per (group, outcome), one column per metric, "est [lo, hi]" when ci."""
    def cell(r):
        if not ci or np.isnan(r.ci_low):
            return f"{r.estimate:,.0f}" if r.metric in COUNTS | {"n_codes"} else f"{r.estimate:.{digits}f}"
        return f"{r.estimate:.{digits}f} [{r.ci_low:.{digits}f}, {r.ci_high:.{digits}f}]"
    shown = res.assign(cell=[cell(r) for r in res.itertuples()])
    # set_index/unstack instead of pivot_table(sort=False): works on old pandas (Bianca); first-seen order kept
    wide = shown.set_index(["group", "outcome", "metric"])["cell"].unstack("metric")
    rows = pd.MultiIndex.from_frame(shown[["group", "outcome"]].drop_duplicates())
    return wide.reindex(index=rows, columns=list(dict.fromkeys(shown["metric"])))
