# Accuracy Is a Poor Alarm for Subgroup Recall under Test-Time Feature Missingness: An Audit and a Label-Free Estimate

This branch (`soic-4965-revision`, tag `soic-4965-revision-v1`) holds the revised pipeline (`fmg-v2`). It produced every number, table and figure in the revised manuscript and its supplement.

> **Original submission.** Branch `fmg-submission-release-v21-2026-12-03` holds the pipeline used for the original submission. It is left unchanged. `analysis/soic_revision/reconcile_original_vs_revised.py` compares the two pipelines.

## Contents

| Path | What it is |
|---|---|
| `src/fmg/` | Pipeline package: data loading/preprocessing, masking mechanisms, models, audit metrics (FMG and its decomposition), label-free estimator, frozen final policy, statistics |
| `configs/` | Experiment configurations (`audit.yaml`, `recovery.yaml`, `lgb_encoding.yaml`) |
| `scripts/` | Dataset download/prep (`build_cache.py`), grid runners (`run_full.py`, `run_full.sh`, `run_unit.py`, `run_audit.py`, `run_recovery.py`, `run_lgb_encoding.py`), progress (`progress.py`), figures (`make_figures_fullgrid.py`, `make_report.py`), G1 recheck (`g1_recheck.py`) |
| `tests/` | `pytest` unit tests (`test_core.py`, `test_full.py`) |
| `results/full/` | Per-unit, per-seed result CSVs of the full grid (1,900 units): `audit`, `estimator`, `estimator_mnar`, `recovery`, `sensitivity`, `stress`, `guard`, `guard_g1perm`, `heldout`, `heldout2`, `lgb`, plus the block-column cache `blockcols` |
| `results/{audit,recovery,lgb_encoding}/` | Earlier pilot grid (seeds 0–4), kept for reference |
| `figures/fullgrid/` | Figures as rendered from `results/full` (see `figures/fullgrid/README.md`) |
| `analysis/soic_revision/` | Analyses added in the revision (see below) |
| `FROZEN_POLICY.md` | The frozen estimator policy and its hash |

Raw data are **not** included. `scripts/build_cache.py` downloads them from the public sources (UCI Adult, ProPublica COMPAS, OpenML German credit, UCI Taiwan default of credit card clients, US Census ACS PUMS via `folktables`) into `data_cache/`.

Frozen-code check, run in `src/fmg`:

```bash
cat final_policy.py guards.py replay_mnar.py | sha256sum   # starts with 22b234dedbe6ac27
sha256sum final_policy_v2.py                               # starts with e7b68c9fcfec85ad
```

## Install

Python 3.11. The versions are pinned in `requirements.txt` and `pyproject.toml`.

```bash
git clone -b soic-4965-revision https://github.com/MVamsiKrishna2501050195/FMG-research.git
cd FMG-research
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # optional; the scripts also add src/ to sys.path themselves
pytest -q tests           # unit tests (no downloads needed)
```

## Reproduction map

All the analysis scripts read the saved CSVs in `results/` and `analysis/soic_revision/*/` and write to an `out/` folder next to themselves. So every table and figure can be regenerated **without retraining**. Run them from the repository root, e.g. `python analysis/soic_revision/variance_decomposition.py`.

Recommended order:
1. `stats_pack/stats_pack.py` (other scripts read its `out/stats_pack_rows.csv`);
2. `reanalysis/*.py`;
3. the rest.

| Manuscript item | Script | Output / source data |
|---|---|---|
| **Table 1** (datasets, groups, prevalence) | `scripts/build_cache.py <dataset>` (prints shape, prevalence, group share); definitions in `src/fmg/data.py` | `data_cache/` (downloaded) |
| **Table 2** (clean performance) | `analysis/soic_revision/reanalysis/reanalysis_audit.py` | `reanalysis/out/B2_baseline.csv`, `B2_clean_by_model.csv` |
| **Table 3** (missingness mechanisms) | Definitions in `src/fmg/masking.py`, `src/fmg/replay_mnar.py`; settings in `configs/audit.yaml` | — |
| **Table 4** (FMG audit, corrected tests) | `analysis/soic_revision/stats_pack/stats_pack.py` (+ `render.py`); `reanalysis/reanalysis_audit.py` | `stats_pack/out/stats_pack_rows.csv`; `reanalysis/out/B1_*.csv`; input `results/full/audit` |
| **Table 5** (accuracy as an alarm) | `reanalysis/reanalysis_audit.py`; `analysis/soic_revision/stable_accuracy_alarm.py` | `reanalysis/out/B7_alarm.csv`; `out/stable_accuracy_alarm.csv` |
| **Table 6** (native missing-value handling) | `analysis/soic_revision/diagnostics/native_by_model.py`, `native_nan_diag.py` | `diagnostics/out/native_by_model.csv`, `native_nan_diag.csv` |
| **Fig. 1** (FMG decomposition) | `scripts/make_figures_fullgrid.py` | `figures/fullgrid/fig1_decomposition_fullgrid.*` |
| **Fig. 2** (FMG vs masking rate) | `scripts/make_figures_fullgrid.py` | `figures/fullgrid/fig2_fmg_vs_rate_fullgrid.*` |
| **Fig. 3** (label-free estimator) | `scripts/make_figures_fullgrid.py` | `figures/fullgrid/fig4_estimator_fullgrid.*` |
| Masks-vs-splits variance decomposition | `analysis/soic_revision/variance_decomposition.py` | `out/variance_decomposition.csv` (also reads `rate005/audit`) |
| Stable-accuracy failure rates | `analysis/soic_revision/stable_accuracy_alarm.py` | `out/stable_accuracy_alarm.csv` |
| Taiwan per-1,000-clients figures | `analysis/soic_revision/taiwan_per_1000.py` | `out/taiwan_per_1000*.csv` (125 g0 positives per 1,000; ≈45 flagged; drops of 0.05/0.07/0.10 → ≈6/9/13 fewer) |
| Original-vs-revised reconciliation | `analysis/soic_revision/reconcile_original_vs_revised.py` | `out/reconciliation_*.csv`; original per-seed archive in `data/original_masking_gap_per_seed.csv` |
| Supplement S1 (clean baseline) | `reanalysis/reanalysis_audit.py` | `B2_*.csv` |
| Supplement S2 (MNAR replay) | `reanalysis/supp_stats.py` | `S2_p2b_dev.csv`; input `results/full/estimator_mnar` |
| Supplement S3 (stress tests) | `reanalysis/supp_stats.py`, `reanalysis/reanalysis_estimator.py` | `S3_*.csv`, `B5_latent_stress.csv`; input `results/full/stress` |
| Supplement S4 (shift guards, locked policy) | `reanalysis/supp_stats.py`; `scripts/g1_recheck.py` | `S4_*.csv`; input `results/full/guard*` |
| Supplement S5 (held-out datasets) | `reanalysis/supp_stats.py` | `S3_latent_heldout.csv`, `S4_heldout_flags.csv`; input `results/full/heldout*` |
| Supplement S6 (female recall on ACSIncome-3S) | `reanalysis/reanalysis_audit.py` | `B4_acs_*.csv` |
| Supplement S7 (batch size, calibration) | `reanalysis/reanalysis_estimator.py` | `B6_*.csv` |
| Supplement S8 (capped ACSIncome units) | `figures/fullgrid/capped_units.txt`; `diagnostics/p4_coverage.py` | `diagnostics/out/timings_*.csv` |
| Supplement S8.1 and Table S4 rows at rate 0.05 | `analysis/soic_revision/rate005/run_all.sh` (runs `run_unit005.py`), then `rate005_analysis/analyse.py` | `rate005/audit*`, `rate005_analysis/*.csv` |
| Supplement S10 (alternative group definition) | `altgroup/run_altgroup.py`, then `altgroup/analyse_altgroup.py` | `altgroup/results/`, `altgroup/out/table_S3_altgroup.csv` |
| Supplement S11 (corrected tests, Tables S4/S5) | `diagnostics/corrected_tests.py`, `diagnostics/p4_coverage.py` | `diagnostics/out/corrected_tests.csv`, `p4_by_mech_rate.csv`, `p1_p4_coverage.csv` |
| Supplement S12 (categorical encoding, LightGBM) | `scripts/run_lgb_encoding.py` | `results/full/lgb`, `results/lgb_encoding` |
| Supplementary figures S1, S2 | `scripts/make_figures_fullgrid.py` | `figures/fullgrid/fig2s_fmg_vs_rate_by_dataset_fullgrid.*`, `fig3_recovery_pareto_fullgrid.*` |

`diagnostics/p4_coverage.py` also summarises per-unit timing files (`results/full/_timings/`). These are not shipped; the summaries are in `diagnostics/out/timings_*.csv`.

## Re-running the experiments (optional)

```bash
bash scripts/run_full.sh 4      # tests -> dataset cache -> full grid (resumable) -> progress report
```

- The grid has 1,900 units: 5 datasets × 6 models (LR, RF, HGB, LGB, XGB, MLP) × 10 seeds × experiments.
- Each unit writes one CSV under `results/full/`. Re-running skips the finished units.

## Hardware and runtime notes

- Everything runs on CPU; no GPU is needed.
- The full grid took about **27.5 CPU-hours** in total, summed over the 1,900 units. Per unit:
  - Adult, COMPAS, German and Taiwan: typically 1–15 s;
  - ACSIncome-3S: up to a few minutes.
- Peak memory per unit is about 160–700 MB.
- On small machines (≈1 GB RAM), 18 ACSIncome-3S units were trained on a 20,000-row training cap. They are listed in `figures/fullgrid/capped_units.txt`, and their effect is quantified in `figures/fullgrid/README.md`.
- `run_full.py` has `--rss-limit-mb`/`--as-limit-mb` guards and `--workers` for parallelism. About 4 workers fit an 8-core / 16 GB laptop.
- Regenerating every table and figure from the saved CSVs takes a few minutes on 2 CPUs.

## License

The code is released under the MIT License; see [LICENSE](LICENSE).
