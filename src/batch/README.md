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
| `train.sbatch` | trains model 3.1, 3.2 or 3.6: a death and / or a diagnosis posterior | `--model 3.1` `--target death\|diag\|both` `--split 42/80_20` (or `--data`) | `data/models/<model>_{death,diag}_<job id>.npz` |
| `score.sbatch` | scores every posterior a training job made, on its test rows | `--posterior <job id>` | log + `data/scores/*.csv` |
| `score_atlas.sbatch` | scores the ED Atlas (30-day death and/or diagnosis) on the same test rows | `--target death\|diag\|both` `--split 42/80_20` (or `--data`) `--codes I21,09` | log + `data/scores/atlas_on_*.csv`, `atlas_diag_on_*.csv` |

## The same flags everywhere

| Flag | Means |
|---|---|
| `--data uu:200K` / `swed:1000K` | a train_clean table in `data/train/` (a path works too) |
| `--split 42/80_20` | the files `split.sbatch` wrote with seed 42 and ratio 80/20 |
| `--model 3.1` / `3.2` / `3.6` | which model to train |
| `--target death` / `diag` / `both` | death (died_30d), the Atlas's 930 diagnosis targets, or the two |
| `--posterior 123456` | the training job id (or the path of the `.npz`) |
| `--n`, `--seed`, `--ratio`, `--label` | sizes and split settings |

## The whole route

```bash
sbatch src/batch/uu_pipeline.sbatch --n 200000
sbatch src/batch/swed_subset.sbatch --n 1000000
sbatch src/batch/swed_build.sbatch --label 1000K                    # after the subset has finished
sbatch src/batch/split.sbatch --data uu:200K,swed:1000K --seed 42 --ratio 80/20
sbatch src/batch/train.sbatch --model 3.1 --split 42/80_20 --target both   # say it gets job id 123456
sbatch src/batch/score.sbatch --posterior 123456   # scores its death and diag posteriors
sbatch src/batch/score_atlas.sbatch --split 42/80_20                # the baseline, on the same patients
sbatch src/batch/score_atlas.sbatch --target diag --split 42/80_20  # the Atlas's 930 diagnosis targets
```

## Death and diagnosis posteriors

Like the ED Atlas, each model can have a death posterior and a diagnosis posterior. `train.sbatch --target` chooses which ones to make (the default is `death`):

- **death:** one model on `died_30d`, saved as `<model>_death_<job id>.npz`.
- **diag:** the same model fitted once for each of the Atlas's 930 diagnosis targets, saved as `<model>_diag_<job id>.npz` and stacked like `atlas_diagnosis_posterior.npz`. 3.1 and 3.2 build each target on that target's Atlas log-odds. 3.6 runs its joint SWED and UU fit once per target and stores float32 covariances. A target whose fit fails is stored as NaN and isn't scored.
- **both:** the two.

`score.sbatch --posterior <job id>` scores everything that job made. A diagnosis posterior is scored the same way as `score_atlas.sbatch --target diag`, so the model and the Atlas can be compared target by target on the same visits.

3.6 with `--target diag` is 930 joint fits, which takes far more than the default 4 hours. Ask for more time on the command line: `sbatch -t 3-00:00:00 src/batch/train.sbatch --model 3.6 --target diag ...`.

## Atlas diagnosis scoring

`--target diag` scores the Atlas's diagnosis model (`src/evaluation/scoring/score_atlas_diag.py`). It has 930 targets: 3-character ICD-10 codes (`I21`), blocks (`I20-I25`), chapters (`09`) and `NODIAG`. The truth for each visit comes from `diag_codes_30d`:

- R and Z codes are dropped first, because the Atlas has none.
- Every remaining code counts for its 3-character code, every block that contains it, and its chapter.
- `NODIAG` means the visit has no codes left.
- A code that SWED stores as a range (`C15-C26`) counts for the blocks and the chapter, but not for any single 3-character code.

The log prints a summary across targets: micro and macro AUROC, plus the mean of the other metrics over targets with at least `--min-events` events. All per-target metrics are in the CSV. `--codes` restricts the run to a few targets, and their per-target table is printed too. Bootstrapping 930 targets is slow, so `--n-boot` defaults to 100 for diagnosis.

## Two kinds of train/test split

- **`--split 42/80_20`**: training uses every row of the split's train file, and scoring uses every row of its test file. Use this one.
- **`--data uu:200K`**: training uses the hash-train rows of the whole table (a fixed 80/20 split by patient ID, `shared.models.SPLIT`), and scoring uses its hash-test rows.

The posterior records which kind it was trained with, so `score.sbatch` needs only `--posterior` and picks the matching test rows. It refuses a combination that would score patients the model was trained on.

Posteriors trained before this change were all hash-split and still score with `--posterior <path>` (they lie in `src/core/training/posteriors/`).

## Overriding folders

Folders come from `src/shared/paths.py`, and each one can be overridden with an environment variable, for example `SWED_TRAIN`, `MODELS`, `SCORES` or `ATLAS`: `MODELS=/proj/.../models sbatch src/batch/train.sbatch ...`.
