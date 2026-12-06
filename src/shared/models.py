"""The prediction models: the ED-Atlas mortality predictor and the Atlas-update models 3.1, 3.2
and 3.6 (Docs/notebooks/bayesianUpdating/demo_model_update): cohort, split, features, posterior
file and visit scoring. Used by the trainers in src/core/training/ and the scorers in
src/evaluation/scoring/. The Laplace fit itself is in shared.stats.

    from shared.models import load_rows, build_design, save_posterior, score_visits

Atlas
  MortalityPosterior reads atlas_mortality_posterior.npz (the 20-dim structured posterior) with
  numpy only, no polars and no EdAtlas; atlas_mu_sigma gives each row's log-odds mean and sd.

Train/test split, two kinds; the posterior file stores which one it was trained with
  file   --split <seed>/<ratio>: the files of src/core/data_pipeline/train_test_split.py. Every row
         of the train file is trained on and every row of the test file is scored. Stored as
         {"files": "<seed>/<ratio>", "source": UU|SWED}, the source of the scored table.
  hash   --data <table>: a patient's side is shared.data.split_by_hash(salt, source, patient ID)
         with SPLIT. It depends on nothing else, so the same patient is on the same side in every
         file, sample size and script. Trainers fit on its "train" rows, scorers score its "test" rows.
  score_model.py scores a posterior on its own kind of split and refuses anything else.

Cohort (every model and the Atlas scorer)
  Ages 18-109 (the Atlas's grid), sex known, patient ID and outcome present.

Features
  vitals  per vital_* column: (clip(v) - mean) / sd, 0 when missing, plus a 0/1 <vital>_missing
          column. Clip bounds (0.5 / 99.5 percentiles), mean and sd come from the training rows.
  base    (3.6) age standardised, male, one column per complaint code with >= min_count training
          rows (rarer codes are the reference). Mirrors the notebook's base features.
  atlas   (3.1, 3.2) the Atlas mortality log-odds mu of the row: the notebook's base score s_i.

Rows are train_clean's complaint rows: a two-complaint visit is two rows of weight 0.5. The
likelihood weights each row by complaint_weight, and a visit's prediction is the weighted sum of
its rows' probabilities, as EdAtlas mixes complaints.

Posterior file (.npz): the Laplace approximation N(mean, cov) over the coefficients `names`,
plus the feature spec, the split and what it was trained on. Prediction for a row with feature
vector x (and offset o for 3.1): eta ~ N(o + x.mean, x' cov x).
"""
import json
import sys
from datetime import date

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

from shared.data import source_of, split_by_hash, split_file, train_clean_path
from shared.report import log
from shared.stats import as_table, evaluate

SPLIT = {"salt": "pda-split-v1", "test_frac": 0.2}
OUTCOME = "died_30d"
MODELS = {"3.1": "fixed atlas + vitals", "3.2": "recalibrated atlas + vitals", "3.6": "hierarchical joint"}
SHOWN = ["n", "events", "prevalence", "auroc", "log_loss", "brier", "bss", "oe", "cal_intercept", "cal_slope"]

AGE_MIN, AGE_MAX = 18, 109          # the Atlas's age grid (EdAtlas._validate_age raises outside it)
OTHER_SCTID = "nosct:other"         # the Atlas's catch-all symptom cell


# ----------------------------------------------------------------------------- Atlas
class MortalityPosterior(object):
    """The 20-dim structured posterior, numpy only (no polars, no EdAtlas)."""

    def __init__(self, path):
        d = np.load(path)
        self.beta_mean = d["beta_mean"].astype(np.float64)
        self.base_cov = d["base_cov"].astype(np.float64)
        self.sym_covs = d["sym_covs"].astype(np.float64)
        self.cross_covs = d["cross_covs"].astype(np.float64)
        self.sctids = d["sctids"].tolist()
        self.cr_basis = d["cr_basis"].astype(np.float64)
        self.index = {s: i for i, s in enumerate(self.sctids)}
        S = len(self.sctids)
        si = np.arange(S)
        self.sym_dims = np.column_stack(
            [10 + si, 10 + S + si]
            + [10 + 2 * S + 4 * si + j for j in range(4)]
            + [10 + 6 * S + 4 * si + j for j in range(4)]
        )                                                    # (S, 10)

    def design(self, age, is_male):
        cr = self.cr_basis[np.asarray(age, dtype=np.int64) - AGE_MIN]   # (n, 4)
        sx = np.asarray(is_male, dtype=np.float64).reshape(-1, 1)
        one = np.ones_like(sx)
        return np.hstack([one, sx, cr, sx * cr])                        # (n, 10)

    def mu_sigma(self, age, is_male, si):
        x = self.design(age, is_male)
        si = np.asarray(si, dtype=np.int64)
        beta_sym = self.beta_mean[self.sym_dims[si]]                    # (n, 10)
        mu = x.dot(self.beta_mean[:10]) + (x * beta_sym).sum(axis=1)
        var = ((x.dot(self.base_cov)) * x).sum(axis=1)
        var = var + np.einsum("ni,nij,nj->n", x, self.sym_covs[si], x)
        var = var + 2.0 * np.einsum("ni,nij,nj->n", x, self.cross_covs[si], x)
        return mu, np.sqrt(np.maximum(var, 0.0))


# ----------------------------------------------------------------------------- data and split
def load_rows(path, outcome=OUTCOME, side=None):
    """train_clean rows of the cohort, with columns patient, source, split, y (and the vitals).

    side None: split is the hash split. side 'train' / 'test': the file is one side of a file
    split (train_test_split.py), so every row gets that side."""
    names = pq.read_schema(path).names
    source, pid = source_of(names)
    want = ["ed_visit_id", pid, "ed_age", "is_male", "complaint_sctid", "complaint_weight", outcome]
    missing = [c for c in want if c not in names]
    if missing:
        sys.exit(f"{path} lacks columns {missing}")
    df = pd.read_parquet(path, columns=want + [c for c in names if c.startswith("vital_")])
    df = df.rename(columns={pid: "patient"})
    n_visits = df["ed_visit_id"].nunique()
    df = df[df["ed_age"].between(AGE_MIN, AGE_MAX) & df["is_male"].notna()
            & df["patient"].notna() & df[outcome].notna()].reset_index(drop=True)
    df["y"] = df[outcome].astype(bool).astype(float)
    df["w"] = df["complaint_weight"].astype(float)
    df["source"] = source
    df["split"] = side if side else split_by_hash(df["patient"], source, **SPLIT)
    v = df.drop_duplicates("ed_visit_id")
    log(f"{source} {path}: {v['ed_visit_id'].nunique():,} of {n_visits:,} visits in the cohort; "
        f"train {int((v['split'] == 'train').sum()):,} / test {int((v['split'] == 'test').sum()):,} visits; "
        f"patients train {v.loc[v['split'] == 'train', 'patient'].nunique():,} / "
        f"test {v.loc[v['split'] == 'test', 'patient'].nunique():,}")
    return df


def training_rows(data, split, source, outcome=OUTCOME):
    """The rows a trainer fits on, the table they come from and the split to store with the posterior.

    split '<seed>/<ratio>': every row of that split's train file of `source`.
    data (a label or a path, see train_clean_path; a bare label is `source`): the hash-train rows."""
    if bool(data) == bool(split):
        sys.exit("give a table (--data / --old / --new) or --split, not both and not neither")
    if split:
        table = split_file(split, source, "train")
        df = load_rows(table, outcome, side="train")
        return df, table, {"files": split, "source": df["source"].iloc[0]}
    table = train_clean_path(data, source)
    df = load_rows(table, outcome)
    return df[df["split"] == "train"].reset_index(drop=True), table, dict(SPLIT)


def test_rows(post, data=None, outcome=OUTCOME):
    """The rows to score a posterior on, and their table, on the split it was trained with.

    File split: every row of that split's test file; data is refused, since another table could hold
    trained-on patients. Hash split: the hash-test rows of data, by default the table it was trained
    on (for 3.6 the new data)."""
    split = post["split"]
    if "files" in split:
        if data:
            sys.exit(f"this posterior was trained on split {split['files']}: it is scored on that split's "
                     "test file, so leave out --data")
        table = split_file(split["files"], split["source"], "test")
        return load_rows(table, outcome, side="test"), table
    if split != SPLIT:
        sys.exit(f"the posterior was trained with split {split}, this code uses {SPLIT}: "
                 "its test set would not be held out")
    table = train_clean_path(data, "UU") if data else post["info"]["tables"][-1]
    df = load_rows(table, outcome)
    return df[df["split"] == "test"].reset_index(drop=True), table


# ----------------------------------------------------------------------------- features
def fit_vital_spec(df):
    spec = {}
    for c in sorted(col for col in df.columns if col.startswith("vital_")):
        v = df[c].dropna().to_numpy(float)
        if len(v) < 10:
            log(f"  {c}: fewer than 10 readings in training, left out")
            continue
        lo, hi = np.percentile(v, [0.5, 99.5])
        vc = np.clip(v, lo, hi)
        spec[c] = {"lo": float(lo), "hi": float(hi), "mean": float(vc.mean()), "sd": float(vc.std() or 1.0),
                   "share_present": float(len(v) / len(df))}
    return spec


def vital_features(df, spec):
    cols, names = [], []
    for c, s in spec.items():
        if c not in df.columns:
            sys.exit(f"the table has no {c}, which the model was trained with")
        v = df[c].to_numpy(float)
        miss = np.isnan(v)
        cols += [np.where(miss, 0.0, (np.clip(v, s["lo"], s["hi"]) - s["mean"]) / s["sd"]), miss.astype(float)]
        names += [c, f"{c}_missing"]
    return np.column_stack(cols), names


def fit_base_spec(df, min_count=30):
    counts = df.groupby(df["complaint_sctid"].astype(str))["w"].sum()
    vocab = sorted(c for c, n in counts.items() if n >= min_count and c != OTHER_SCTID)
    age = df["ed_age"].to_numpy(float)
    return {"age_mean": float(age.mean()), "age_sd": float(age.std()), "complaints": vocab, "min_count": min_count}


def base_features(df, spec, intercept=True):
    """Sparse [1,] age_z, male, complaint one-hots; complaints outside the vocabulary are the reference."""
    n = len(df)
    dense = [(df["ed_age"].to_numpy(float) - spec["age_mean"]) / spec["age_sd"], df["is_male"].astype(float).to_numpy()]
    names = ["age", "male"]
    if intercept:
        dense, names = [np.ones(n)] + dense, ["intercept"] + names
    D = sparse.csr_matrix(np.column_stack(dense))
    col = pd.Series(range(len(spec["complaints"])), index=spec["complaints"])
    j = df["complaint_sctid"].astype(str).map(col).to_numpy()
    ok = ~np.isnan(j)
    C = sparse.csr_matrix((np.ones(ok.sum()), (np.flatnonzero(ok), j[ok].astype(int))), shape=(n, len(col)))
    return sparse.hstack([D, C]).tocsr(), names + [f"complaint_{c}" for c in spec["complaints"]]


def atlas_mu_sigma(df, atlas_path):
    """The Atlas mortality log-odds (mean, sd) per row; unknown complaints -> nosct:other."""
    post = MortalityPosterior(atlas_path)
    s = df["complaint_sctid"].astype(str)
    si = s.where(s.isin(post.index.keys()), OTHER_SCTID).map(post.index).to_numpy(np.int64)
    return post.mu_sigma(df["ed_age"].to_numpy(np.int64), df["is_male"].astype(bool).to_numpy(np.int64), si)


def build_design(model, df, spec, atlas_path=None):
    """(X sparse, offset, names) for a model; the trainers and score_model.py both use this."""
    V, vnames = vital_features(df, spec["vitals"])
    if model in ("3.1", "3.2"):
        if atlas_path is None:
            sys.exit(f"model {model} needs --atlas (the Atlas mortality posterior)")
        mu = atlas_mu_sigma(df, atlas_path)[0]
        if model == "3.1":
            return sparse.csr_matrix(V), mu, vnames
        X = np.column_stack([np.ones(len(df)), mu, V])
        return sparse.csr_matrix(X), np.zeros(len(df)), ["intercept", "atlas_mu"] + vnames
    if model == "3.6":
        B, bnames = base_features(df, spec["base"])
        return sparse.hstack([B, sparse.csr_matrix(V)]).tocsr(), np.zeros(len(df)), bnames + vnames
    sys.exit(f"unknown model {model}")


def collapse_base(df):
    """Old data for 3.6: rows with the same (age, sex, complaint) share a likelihood, so sum them."""
    g = df.assign(e=df["w"] * df["y"]).groupby(["ed_age", "is_male", "complaint_sctid"], as_index=False)[["w", "e"]].sum()
    return g.rename(columns={"w": "n"})


# ----------------------------------------------------------------------------- posterior file
def save_posterior(path, model, mean, cov, names, spec, trained_on, extra=None, split=None):
    info = {"model": model, "description": MODELS[model], "outcome": trained_on.pop("outcome", OUTCOME),
            "created": date.today().isoformat(), **trained_on}
    np.savez(path, model=model, mean=mean, cov=cov, names=np.array(names), spec=json.dumps(spec),
             split=json.dumps(split or SPLIT), info=json.dumps(info), **(extra or {}))
    log(f"wrote {path}")


def load_posterior(path):
    d = np.load(path, allow_pickle=False)
    post = {k: d[k] for k in d.files}
    post["model"] = str(post["model"])
    post["names"] = [str(x) for x in post["names"]]
    for k in ("spec", "split", "info"):
        post[k] = json.loads(str(post[k]))
    return post


def train_info(*frames):
    """What the model saw, for the posterior file: sources, rows, visits, patients (train split only)."""
    out = {}
    for df in frames:
        src = df["source"].iloc[0]
        out[src] = {"rows": int(len(df)), "visits": int(df["ed_visit_id"].nunique()),
                    "patients": int(df["patient"].nunique())}
    return {"trained_on": out}


def coef_table(names, mean, cov):
    sd = np.sqrt(np.diag(cov))
    t = pd.DataFrame({"mean": mean, "sd": sd, "lo95": mean - 1.96 * sd, "hi95": mean + 1.96 * sd}, index=names)
    keep = [n for n in names if not n.startswith("complaint_")]
    shown = t.loc[keep]
    with pd.option_context("display.width", 200):
        log(shown.round(3).to_string())
    if len(keep) < len(names):
        log(f"  (+ {len(names) - len(keep)} complaint coefficients, in the posterior file)")


# ----------------------------------------------------------------------------- scoring visits
def score_visits(rows, table, outcome, *, groups=None, n_boot=1000, out=None, predictions=None, what="test"):
    """Mix complaint rows into visits, score them with evaluate() and print the metric table.

    rows: one per complaint row, with ed_visit_id, patient, y, w (complaint weight) and p. A visit's
    p is the weight-sum of its rows' p, as EdAtlas mixes complaints. groups: a column of `table` to
    split the metrics by. out: CSV of the long result table, written before anything is shown.
    predictions: parquet of one row per visit (patient-level data, never to be exported)."""
    rows = rows.assign(wp=rows["w"] * rows["p"])
    if groups:
        extra = pd.read_parquet(table, columns=["ed_visit_id", groups]).drop_duplicates("ed_visit_id")
        rows = rows.merge(extra, on="ed_visit_id", how="left")
    v = rows.groupby("ed_visit_id").agg(p=("wp", "sum"), y=("y", "first"), patient=("patient", "first"),
                                        **({"g": (groups, "first")} if groups else {}))
    log(f"scoring {len(v):,} {what} visits of {v['patient'].nunique():,} patients")

    if predictions:
        v.reset_index().rename(columns={"g": groups} if groups else {}).to_parquet(predictions, index=False)
        log(f"wrote {predictions} ({len(v):,} visits)")

    res = evaluate(v["y"].astype(int), v["p"], groups=v["g"] if groups else None,
                   outcomes=[outcome], cluster=v["patient"], n_boot=n_boot)
    if out:  # written first, so a display problem never loses a finished bootstrap
        res.to_csv(out, index=False)
        log(f"wrote {out}")
    res = res[res["metric"].isin(SHOWN)]
    table_ = as_table(res).reindex(columns=[m for m in SHOWN if m in set(res["metric"])])
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(table_.T.to_string())
    return res
