# Full-grid figures (results/full, 1,900 units)

Drawn by `scripts/make_figures_fullgrid.py`. The panels are the same as the pilot figures in `figures/` (`scripts/make_report.py`). The pilot figures are left unchanged.

**How the two sets differ.**
- The pilot used `results/{audit,recovery}` with seeds 0–4, rates 0.2 and 0.4, 1,600-row test splits and ACSIncome-OR.
- The full-grid figures use seeds 0–9, rates 0.1–0.4, full-size splits and ACSIncome-3S.
- **Error bars:** 95% t-intervals across the 10 seeds (`fmg.stats.t_ci`, n = 10, df = 9). Draws, models and, where stated, datasets are averaged within each seed first. The pilot fig1, fig3 and fig4 had no error bars. The pilot fig2 used ±1.96 SEM over dataset × seed points.

**Capped units.** All 18 units trained on the 20,000-row cap are included; they are listed in `capped_units.txt`. All are ACSIncome-3S:
- P1 audit, HGB seed 1. It feeds fig1 and fig2.
- 17 P3 recovery units: MLP seeds 0–9, LR seeds 3, 6, 8, 9, LGB seeds 5, 7, and XGB seed 4. They feed fig3.

Leaving them out moves the fig3 points by at most 0.001 (dA) and 0.002 (dR(g0)), and the fig1 FMG ticks by at most 0.0005. That is invisible at plot scale, so they are not marked in the plots.

## fig1_decomposition_fullgrid
- **What it shows.** FMG and its two parts (prevalence term, subgroup excess) at masking rate 0.4, one panel per mechanism and one bar group per dataset.
- **Input.** P1 audit, type-aware arm: 300 units (5 datasets × 6 models × seeds 0–9), including 1 capped unit.
- **Compared with the pilot:** mostly the same. The prevalence term dominates, the sign depends on the dataset, Taiwan is positive, ACSIncome and German are negative, and the subgroup excess is small.
- **One panel tells a different story: Adult under MCAR and MAR.**
  - Pilot: clearly positive FMG (+0.076 MCAR, +0.044 MAR) driven by a +0.10 prevalence term.
  - Full grid: ≈ 0 (+0.022 MCAR, +0.001 MAR), with intervals spanning 0. Per-seed FMG ranges from −0.04 to +0.08.
  - Only Adult MNAR (+0.20) stays large.
  - The pilot's 1,600-row test splits and seeds 0–4 overstated Adult's FMG under MCAR and MAR.

## fig2_fmg_vs_rate_fullgrid (and supplement fig2s_…_by_dataset)
- **What it shows.** FMG against masking rate, one line per mechanism. Left panel: legacy arm. Right panel: type-aware arm. The value is the mean over 5 datasets and 6 models within each seed.
- **Input.** P1 (type-aware) and P4 (legacy) audit: 600 units, including 1 capped unit (type-aware).
- **Compared with the pilot: same message, with tighter intervals.**
  - Legacy FMG is positive and rises with the rate (MNAR highest, reaching 0.14 at rate 0.4).
  - Type-aware FMG is ≈ 0, slightly negative, under MCAR, MAR and BLOCK.
  - Type-aware MNAR stays at about +0.035–0.045. In the pilot its interval crossed 0; here it excludes 0.
- **Supplement (fig2s).** Shows the same per dataset, because the pooled mean averages datasets with opposite signs: ACSIncome-3S and German fall with the rate, Taiwan rises, and Adult rises only under MNAR.

## fig3_recovery_pareto_fullgrid
- **What it shows.** For each recovery method: accuracy loss dA against g0 recall loss dR(g0), pooled over 5 datasets, 6 models, 4 mechanisms and 4 rates, with 95% CIs in both directions. native_nan only covers HGB, XGB and LGB (as in the pilot).
- **Input.** P3 recovery: 300 units, including 17 capped units.
- **Compared with the pilot: the same ordering.**
  - FARS+T and the constrained threshold are the only methods with negative dR(g0) (a recall gain).
  - The g0-specific threshold sits at about 0.
  - Augmentation and the selectors trade lower dA for higher dR(g0).
  - native_nan is worst on both axes.
- **Differences.** All losses are smaller than in the pilot (dA about 0.02–0.06 vs 0.03–0.08). kNN and iterative now overlap the simple baseline, where in the pilot they were slightly better on recall.

## fig4_estimator_fullgrid
- **What it shows.** Estimated vs true dR(g0) for realistic replay (estimator b), one panel per mechanism, coloured by dataset, with the panel MAE in the title. Each point is one dataset × model × mechanism × rate × seed, with draws averaged. Scatter only; no interval applies.
- **Input.** P2 estimator, type-aware: 300 units. No capped units.
- **Compared with the pilot: same message.** Points lie on the diagonal under MCAR, MAR and BLOCK (MAE 0.011–0.018). Under MNAR they lie above it, so the drop is under-estimated (MAE 0.059). The dataset colours show this comes from Adult and COMPAS, with Taiwan in between.
