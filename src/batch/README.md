# Slurm jobs

Every job is a script in this folder, submitted **from the repo root**. Logs go to `logs/<job name>_<job id>.log`.

```bash
cd <repo>
sbatch src/batch/<script>.sbatch [options]
bash src/batch/<script>.sbatch -h          # print a script's usage, without submitting it
```

If you submit from any other folder the job stops at once, and because Slurm writes the log relative to that folder, you may not even get a log.

| Script | Does | Main options | Output |
|---|---|---|---|
| `swed_subset.sbatch` | draws a SWED patient subset | `--n 500000` `--seed` `--out` `--tables` `--overwrite` | `data/interim/<label>_SUB_*` |
| `swed_build.sbatch` | builds and checks a SWED train_clean | `--label 500K` | `data/train/<label>_train_clean.parquet` |
| `uu_pipeline.sbatch` | UU subset, then train_clean, then checks | `--n 100000` | `data/train/<label>_uu_train_clean.parquet` |
| `uu_profile.sbatch` | privacy-safe profile of the UU tables | (none) | log only |
| `split.sbatch` | train/test files by patient | `--data uu:200K,swed:1000K` `--seed 42` `--ratio 80/20` | `data/train/<seed>_train_test_split/` |
| `train.sbatch` | trains model 3.1, 3.2 or 3.6 | `--model 3.1` `--split 42/80_20` (or `--data`) | `data/models/<model>_<job id>.npz` |
| `score.sbatch` | scores a trained model on its test rows | `--posterior <job id>` | log + `data/scores/*.csv` |
| `score_atlas.sbatch` | scores the ED Atlas on the same test rows | `--split 42/80_20` (or `--data`) | log + `data/scores/atlas_on_*.csv` |

## The same flags everywhere

| Flag | Means |
|---|---|
| `--data uu:200K` / `swed:1000K` | a train_clean table in `data/train/` (a path works too) |
| `--split 42/80_20` | the files `split.sbatch` wrote with seed 42 and ratio 80/20 |
| `--model 3.1` / `3.2` / `3.6` | which model to train |
| `--posterior 123456` | the training job id (or the path of the `.npz`) |
| `--n`, `--seed`, `--ratio`, `--label` | sizes and split settings |

## The whole route

```bash
sbatch src/batch/uu_pipeline.sbatch --n 200000
sbatch src/batch/swed_subset.sbatch --n 1000000
sbatch src/batch/swed_build.sbatch --label 1000K                    # after the subset has finished
sbatch src/batch/split.sbatch --data uu:200K,swed:1000K --seed 42 --ratio 80/20
sbatch src/batch/train.sbatch --model 3.1 --split 42/80_20          # say it gets job id 123456
sbatch src/batch/score.sbatch --posterior 123456
sbatch src/batch/score_atlas.sbatch --split 42/80_20                # the baseline, on the same patients
```

## Two kinds of train/test split

- **`--split 42/80_20`**: training uses every row of the split's train file, and scoring uses every row of its test file. Use this one.
- **`--data uu:200K`**: training uses the hash-train rows of the whole table (a fixed 80/20 split by patient ID, `shared.models.SPLIT`), and scoring uses its hash-test rows.

The posterior records which kind it was trained with, so `score.sbatch` needs only `--posterior` and picks the matching test rows. It refuses a combination that would score patients the model was trained on.

Posteriors trained before this change were all hash-split and still score with `--posterior <path>` (they lie in `src/core/training/posteriors/`).

## Overriding folders

Folders come from `src/shared/paths.py`, and each one can be overridden with an environment variable, for example `SWED_TRAIN`, `MODELS`, `SCORES` or `ATLAS`: `MODELS=/proj/.../models sbatch src/batch/train.sbatch ...`.
