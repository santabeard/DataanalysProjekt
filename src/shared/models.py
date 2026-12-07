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

from shared.data import (ICD10_CHAPTER_NUMBER, icd10_chapter, source_of, split_by_hash, split_file,
                         train_clean_path)
from shared.report import log
from shared.stats import as_table, evaluate

SPLIT = {"salt": "pda-split-v1", "test_frac": 0.2}
OUTCOME = "died_30d"
DIAG_CODES = "diag_codes_30d"     # the diagnosis truth: SWED-level ICD-10 codes 0-30 days after arrival
TARGETS = ("death", "diag")
MODELS = {"3.1": "fixed atlas + vitals", "3.2": "recalibrated atlas + vitals", "3.6": "hierarchical joint"}
SHOWN = ["n", "events", "prevalence", "auroc", "log_loss", "brier", "bss", "oe", "cal_intercept", "cal_slope"]

AGE_MIN, AGE_MAX = 18, 109          # the Atlas's age grid (EdAtlas._validate_age raises outside it)
OTHER_SCTID = "nosct:other"         # the Atlas's catch-all symptom cell
BASE_DIMS = 10                      # atlas_design: intercept, male, age spline (4), male x age spline (4)
SPLINE_DIMS = 4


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
        self.sym_dims = atlas_sym_dims(len(self.sctids))                # (complaints, BASE_DIMS)

    def design(self, age, is_male):
        return atlas_design(self.cr_basis, age, is_male)

    def mu_sigma(self, age, is_male, si):
        x = self.design(age, is_male)
        si = np.asarray(si, dtype=np.int64)
        symptom_beta = self.beta_mean[self.sym_dims[si]]                # (n, BASE_DIMS)
        mu = x.dot(self.beta_mean[:BASE_DIMS]) + (x * symptom_beta).sum(axis=1)
        base_var = ((x.dot(self.base_cov)) * x).sum(axis=1)
        symptom_var = np.einsum("ni,nij,nj->n", x, self.sym_covs[si], x)
        cross_var = np.einsum("ni,nij,nj->n", x, self.cross_covs[si], x)
        var = base_var + symptom_var + 2.0 * cross_var
        return mu, np.sqrt(np.maximum(var, 0.0))


def atlas_design(cr_basis, age, is_male):
    """The Atlas's 10 design columns per row: 1, male, cr(age) (4), male * cr(age) (4)."""
    cr = cr_basis[np.asarray(age, dtype=np.int64) - AGE_MIN]           # (n, 4)
    sx = np.asarray(is_male, dtype=np.float64).reshape(-1, 1)
    return np.hstack([np.ones_like(sx), sx, cr, sx * cr])               # (n, 10)


def atlas_sym_dims(n_symptoms):
    """(n_symptoms, BASE_DIMS) beta columns of each complaint, in the Atlas patsy order.

    The first BASE_DIMS columns are the shared design. After those, each complaint has an
    intercept, a male term, four age-spline terms and four male-by-spline terms.
    """
    symptom = np.arange(n_symptoms)
    intercept = BASE_DIMS + symptom
    male = BASE_DIMS + n_symptoms + symptom
    age_spline = [BASE_DIMS + 2 * n_symptoms + SPLINE_DIMS * symptom + j for j in range(SPLINE_DIMS)]
    male_spline = [BASE_DIMS + 6 * n_symptoms + SPLINE_DIMS * symptom + j for j in range(SPLINE_DIMS)]
    return np.column_stack([intercept, male, *age_spline, *male_spline])


def atlas_complaint_index(df, index):
    """Each row's complaint as a position in an Atlas posterior; unknown complaints -> nosct:other."""
    s = df["complaint_sctid"].astype(str)
    return s.where(s.isin(index.keys()), OTHER_SCTID).map(index).to_numpy(np.int64)


class DiagnosisPosterior(object):
    """The Atlas diagnosis posterior, numpy only: one structured logistic model per ICD-10 target,
    each laid out like MortalityPosterior's, stacked over icd_codes (930 targets: 3-character codes
    'I21', blocks 'I20-I25', chapters '09', and NODIAG). codes picks a subset of the targets."""

    def __init__(self, path, codes=None):
        self.path = path
        d = np.load(path)
        all_codes = d["icd_codes"].tolist()
        if codes:
            unknown = [c for c in codes if c not in all_codes]
            if unknown:
                sys.exit(f"not Atlas diagnosis targets: {unknown} (targets are 3-character codes, blocks "
                         "like I20-I25, chapters 01-20 and NODIAG)")
            self.k = np.array([all_codes.index(c) for c in codes])
        else:
            self.k = np.arange(len(all_codes))
        self.codes = [all_codes[i] for i in self.k]
        self.beta = d["beta_means"][self.k].astype(np.float64)              # (K, D)
        self.sctids = d["sctids"].tolist()
        self.cr_basis = d["cr_basis"].astype(np.float64)
        self.index = {s: i for i, s in enumerate(self.sctids)}
        self.sym_dims = atlas_sym_dims(len(self.sctids))

    def mu_target(self, j, x, si):
        """(n,) log-odds mean of target j (a position in self.codes) per row; x = atlas_design rows."""
        beta = self.beta[j]
        symptom_beta = beta[self.sym_dims[np.asarray(si, dtype=np.int64)]]
        return x.dot(beta[:BASE_DIMS]) + (x * symptom_beta).sum(axis=1)

    def covariance_blocks(self):
        """(base, symptom, cross) covariances for the selected targets. Read only when an sd is needed."""
        stored = np.load(self.path)
        base = stored["base_covs"][self.k].astype(np.float64)                 # (targets, BASE_DIMS, BASE_DIMS)
        return base, stored["sym_covs"][self.k], stored["cross_covs"][self.k]

    def mu_sigma(self, age, is_male, si, with_sigma=False):
        """(n, K) log-odds mean per row and target, and its sd if with_sigma (else None).

        Rows are handled one complaint at a time: each complaint uses its own BASE_DIMS of beta."""
        x = atlas_design(self.cr_basis, age, is_male)
        si = np.asarray(si, dtype=np.int64)
        mu = x.dot(self.beta[:, :BASE_DIMS].T)                                # (n, targets), the base part
        var = sym_covs = cross_covs = None
        if with_sigma:
            base_cov, sym_covs, cross_covs = self.covariance_blocks()
            var = np.einsum("ni,kij,nj->nk", x, base_cov, x)
        for symptom in np.unique(si):
            rows = si == symptom
            x_rows = x[rows]
            mu[rows] += x_rows.dot(self.beta[:, self.sym_dims[symptom]].T)
            if with_sigma:
                symptom_var = np.einsum("ni,kij,nj->nk", x_rows, sym_covs[:, symptom].astype(np.float64), x_rows)
                cross_var = np.einsum("ni,kij,nj->nk", x_rows, cross_covs[:, symptom].astype(np.float64), x_rows)
                var[rows] += symptom_var + 2.0 * cross_var
        sd = np.sqrt(np.maximum(var, 0.0)) if with_sigma else None
        return mu, sd


def target_positions(code, index, blocks):
    """Positions in `index` that this code counts for: its 3-character code, containing blocks, chapter.

    A block code ('C15-C26') has no single 3-character target. R and Z are not passed in."""
    start, _, end = code.partition("-")
    start, end = start[:3], (end or start)[:3]
    positions = [j for block_start, block_end, j in blocks if block_start <= start and end <= block_end]
    if start == end and start in index:
        positions.append(index[start])
    chapter = ICD10_CHAPTER_NUMBER.get(icd10_chapter(start))
    if chapter in index:
        positions.append(index[chapter])
    return positions


def atlas_diag_labels(code_lists, targets):
    """(n, K) 0/1: did visit i get Atlas diagnosis target k, from its diag_codes_30d (SWED-level codes).

    A code counts for the 3-character target with its first three characters ('I219' -> 'I21'), every
    block target containing it ('I20-I25') and its chapter target ('09'). R and Z codes are dropped
    first, as the Atlas has none; NODIAG is a visit with no code left. A SWED block code ('C15-C26')
    counts for the blocks containing it and its chapter, but no 3-character target: which code it
    was is not known."""
    index = {target: j for j, target in enumerate(targets)}
    blocks = [(target.split("-")[0], target.split("-")[1], j) for target, j in index.items() if "-" in target]
    cache = {}

    def positions(code):
        if code not in cache:
            cache[code] = target_positions(code, index, blocks)
        return cache[code]

    labels = np.zeros((len(code_lists), len(targets)), dtype=np.int8)
    nodiag = index.get("NODIAG")
    for i, codes in enumerate(code_lists):
        kept = [str(c).strip().upper() for c in (codes if codes is not None else [])]
        kept = [c for c in kept if c and c[0] not in "RZ"]
        for code in kept:
            labels[i, positions(code)] = 1
        if nodiag is not None and not kept:
            labels[i, nodiag] = 1
    return labels


def diag_row_labels(df, table, codes):
    """(len(df), K) 0/1 Atlas diagnosis labels for the rows of df (atlas_diag_labels per visit),
    from the table's diag_codes_30d."""
    v = pd.read_parquet(table, columns=["ed_visit_id", DIAG_CODES]).drop_duplicates("ed_visit_id")
    Y = atlas_diag_labels(v[DIAG_CODES].tolist(), codes)
    return Y[pd.Index(v["ed_visit_id"]).get_indexer(df["ed_visit_id"])]


def fit_each_target(codes, fit):
    """Stack fit(j) -> (mean, cov, extras) over the diagnosis targets, logging progress.

    A target whose fit fails gets NaN coefficients, so it is left out when scored (NaN = not predicted)."""
    results, failed = [], []
    for j, code in enumerate(codes):
        try:
            results.append(fit(j))
        except (RuntimeError, np.linalg.LinAlgError, SystemExit) as e:  # laplace_cov exits on a bad Hessian
            results.append(None)
            failed.append(code)
            log(f"  {code}: fit failed ({e}); left out")
        if (j + 1) % 50 == 0 or j + 1 == len(codes):
            log(f"fitted {j + 1}/{len(codes)} diagnosis targets")
    first = next((r for r in results if r is not None), None)
    if first is None:
        sys.exit("every diagnosis target failed to fit")
    nan = (np.full_like(first[0], np.nan), np.full_like(first[1], np.nan), {k: np.full_like(np.asarray(v, float), np.nan)
                                                                            for k, v in first[2].items()})
    results = [r if r is not None else nan for r in results]
    means, covs = np.stack([r[0] for r in results]), np.stack([r[1] for r in results])
    extras = {k: np.stack([np.asarray(r[2][k], float) for r in results]) for k in first[2]}
    if failed:
        log(f"{len(failed)} of {len(codes)} targets failed to fit: {failed}")
    return means, covs, extras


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
    si = atlas_complaint_index(df, post.index)
    return post.mu_sigma(df["ed_age"].to_numpy(np.int64), df["is_male"].astype(bool).to_numpy(np.int64), si)


def build_design(model, df, spec, atlas_path=None, atlas_mu=None):
    """(X sparse, offset, names) for a model; the trainers and score_model.py both use this.

    3.1 and 3.2 build on the Atlas log-odds per row: atlas_mu if given (a diagnosis target's),
    else the mortality log-odds from atlas_path."""
    V, vnames = vital_features(df, spec["vitals"])
    if model in ("3.1", "3.2"):
        if atlas_mu is None and atlas_path is None:
            sys.exit(f"model {model} needs --atlas (the Atlas mortality posterior)")
        mu = atlas_mu if atlas_mu is not None else atlas_mu_sigma(df, atlas_path)[0]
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
    """A death posterior: N(mean, cov) over the coefficients `names`."""
    info = {"model": model, "description": MODELS[model], "outcome": trained_on.pop("outcome", OUTCOME),
            "created": date.today().isoformat(), **trained_on}
    np.savez(path, model=model, kind="death", mean=mean, cov=cov, names=np.array(names), spec=json.dumps(spec),
             split=json.dumps(split or SPLIT), info=json.dumps(info), **(extra or {}))
    log(f"wrote {path}")


def save_diag_posterior(path, model, codes, means, covs, names, spec, trained_on, extra=None, split=None):
    """A diagnosis posterior, stacked like the Atlas's: means (K, p) and covs (K, p, p) over the same
    coefficients `names`, one row per target in icd_codes (NaN where the fit failed)."""
    info = {"model": model, "description": MODELS[model], "created": date.today().isoformat(),
            **{k: v for k, v in trained_on.items() if k != "outcome"}, "outcome": DIAG_CODES,
            "cohort_outcome": trained_on.get("outcome", OUTCOME)}   # the column whose presence defines the cohort
    np.savez(path, model=model, kind="diag", icd_codes=np.array(codes), means=means, covs=covs,
             names=np.array(names), spec=json.dumps(spec), split=json.dumps(split or SPLIT),
             info=json.dumps(info), **(extra or {}))
    log(f"wrote {path} ({len(codes)} targets)")


def load_posterior(path):
    """Either kind; post["kind"] is 'death' (mean, cov) or 'diag' (codes, means, covs)."""
    d = np.load(path, allow_pickle=False)
    post = {k: d[k] for k in d.files}
    post["model"] = str(post["model"])
    post["kind"] = str(post["kind"]) if "kind" in post else "death"   # files from before the diag posteriors
    post["names"] = [str(x) for x in post["names"]]
    if post["kind"] == "diag":
        post["codes"] = [str(x) for x in post["icd_codes"]]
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


DIAG_SUMMARY = ["n_codes", "auroc_micro", "auroc_macro", "log_loss", "brier", "bss", "oe", "cal_intercept", "cal_slope"]
MAX_SHOWN_CODES = 40  # more targets than this: only the summary is printed, every target is in the CSV


def score_diag_visits(rows, p_rows, table, codes, *, groups=None, n_boot=100, min_events=10, out=None, what="test"):
    """score_visits for the diagnosis targets: p_rows (len(rows), K) per complaint row and target.

    Rows are mixed into visits by complaint weight, the truth is atlas_diag_labels of the visit's
    diag_codes_30d, and evaluate() scores every target plus the "summary" over targets with
    >= min_events events and non-events. out: CSV of the long result table, written first."""
    visit_idx, visits = pd.factorize(rows["ed_visit_id"])
    mix = sparse.csr_matrix((rows["w"].to_numpy(np.float64), (visit_idx, np.arange(len(rows)))),
                            shape=(len(visits), len(rows)))
    P = np.asarray(mix.dot(np.nan_to_num(p_rows, nan=0.0)))
    P[:, np.isnan(p_rows).any(axis=0)] = np.nan  # a target that was not fitted is not predicted
    cols = ["ed_visit_id", DIAG_CODES] + ([groups] if groups else [])
    v = pd.DataFrame({"ed_visit_id": visits}).merge(
        pd.read_parquet(table, columns=cols).drop_duplicates("ed_visit_id"), on="ed_visit_id", how="left")
    patient = rows.groupby(visit_idx)["patient"].first().to_numpy()
    Y = atlas_diag_labels(v[DIAG_CODES].tolist(), codes)
    log(f"scoring {len(v):,} {what} visits of {len(set(patient)):,} patients on {len(codes)} targets; "
        f"{(Y.sum(axis=0) >= min_events).sum()} targets have >= {min_events} events")

    res = evaluate(Y, P, groups=v[groups].to_numpy() if groups else None, outcomes=list(codes),
                   cluster=patient, n_boot=n_boot, min_events=min_events)
    if out:
        res.to_csv(out, index=False)
        log(f"wrote {out}")
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", None):
        summary = res[(res["outcome"] == "summary") & res["metric"].isin(DIAG_SUMMARY)]
        if len(summary):
            print(as_table(summary).reindex(columns=[m for m in DIAG_SUMMARY if m in set(summary["metric"])]).to_string())
        if len(codes) <= MAX_SHOWN_CODES:
            per = res[(res["outcome"] != "summary") & res["metric"].isin(SHOWN)]
            print(as_table(per).reindex(columns=[m for m in SHOWN if m in set(per["metric"])]).to_string())
        elif out:
            log(f"per-target metrics for all {len(codes)} targets are in {out}")
    return res
