# synth_subset_50k

> **Legacy fixture (pre-refactor).** This synthetic subset was made by the old
> `synth_subset_50k.py` generator and was intended for the removed `02_build.py` pipeline. The
> current generator is `src/core/data_pipeline/synthetic/generate_data.py`, which calls
> `generate_raw.py` and joins vitals directly into one CSV. It does not produce or consume this
> folder.

Synthetic version of the old SWED `subset/` output for **50,000 made-up patients** (same generator
as the 5k set, seed 20261104). No real rows: use it to test code, not findings.

## Files

Same file names, columns, and types as the old real subset (checked against
`Docs/data_info/swed_profile.txt`).

| File | Rows |
|---|---|
| `swed_ed_core.parquet` | 177,281 ED visits |
| `swed_ed_core_birthdate.parquet` | 50,000 |
| `ehr_karolinska_meas.parquet` | 238,172 (vitals) |
| `ehr_danderyd_lab_meas.parquet` | 604,696 (vitals + labs) |
| `ehr_karolinska_lab.parquet` | 189,767 |
| `ehr_sahlgrenska_lab.parquet` | 156,059 |
| `ehr_sa_vgr_lab.parquet` | 37,268 |
| `sos_patreg_diag_long.parquet` | 3,359,821 |
| `sos_deathreg_wide.parquet` | 5,388 deaths |
| `sos_deathreg_diag_long.parquet` | 22,748 |
| `out/vitals_snomed_map.csv` | old mapping from synthetic vital names to concepts |

## Made-up names

| Real thing | Here |
|---|---|
| Vital signs | `V1`–`V7` (V1 systolic BP, V2 diastolic BP, V3 SpO2, V4 resp. rate, V5 temperature, V6 pulse, V7 consciousness) |
| Lab tests | `L1`–`L12` |
| Diagnoses and causes of death | `D1`–`D40` |
| Presenting complaints | `C1 [1]`–`C30 [30]` (ed_atlas maps these to its "other" category) |

## What is realistic and what is not

- **From the profile:** rows per patient, share of visits per hospital, date ranges, age and waiting-time quantiles, null rates.
- **Made up:** value distributions; death depends only on age; vitals shift in the 30 days before a death (lower BP, higher pulse, ...) so models have a signal to find.
- **Differs from the real data:** fewer lab rows (one panel per visit), ~11% deaths instead of ~13%, no real correlations.

## Current status

- The retained legacy build output is
  `Results/data_pipeline/built_synth_subset_50k/`; it was produced by the removed pre-refactor
  pipeline.
- The current pipeline starts from `raw/swed_data/copy_*.parquet` and writes its own
  `<label>_SUB_*` files under `SWED_INTERIM`; it does not read this fixture folder.
- The current synthetic generator writes `Data/synth/<size>_<seed>_<date>.csv`; see
  [`Docs/data_pipeline/README.md`](../data_pipeline/README.md).
- See [`Docs/architecture/README.md`](../architecture/README.md) and
  [`Docs/data_pipeline/README.md`](../data_pipeline/README.md) for the current pipeline.
