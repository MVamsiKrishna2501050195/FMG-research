# Frozen final policy (chosen on COMPAS seeds 0–9)

Frozen at 2026-12-07 08:44 UTC, **before** any P2e (held-out) unit was run.
The source is `src/fmg/final_policy.py` (`final_policy`). SHA-256 prefix of final_policy.py + guards.py + replay_mnar.py at freeze time: `22b234dedbe6ac27`.
The design was chosen after inspecting P2b, P2c and P2d results on COMPAS (seeds 0–9). Nothing is tuned on P2e.

## Configuration

1. **Plain replay** (`EmpiricalPattern`):
   * always-observed numeric columns are used;
   * a weighted logistic model is fit on per-row missing counts;
   * calibration rows are binned into propensity quintiles;
   * each calibration row receives a whole test mask row from its bin;
   * output: `dR_replay = R_g0(clean cal) − R_g0(masked cal)`, with threshold 0.5.
2. **MNAR detector and replay-MNAR** (`ReplayMNAR`):
   * density-ratio classifier: observed test rows vs calibration, on binned x_j (8 quantile bins; categorical levels below 1% pooled) plus standardised always-observed numeric columns;
   * class-prior correction;
   * `p_j` is clipped to [0, 0.99] and renormalised so its calibration mean equals r_j;
   * features with fewer than 20 missing or observed cells are skipped;
   * detector: per-feature LRT (driver-only vs driver + x_j), Holm at α = 0.05;
   * if it fires, the core estimate is replay-MNAR: cell-wise Bernoulli, flagged features use p_j(x_j, z) and the others p_j(z). Otherwise the core estimate is plain replay.
3. **G1** (`guards.g1_perm_test`):
   * test: 2-fold cross-fitted logistic AUC, calibration vs the full test batch;
   * columns: fully observed in the batch, numeric standardised, categorical one-hot with levels below 1% pooled;
   * null: 100 label permutations with the fold split held fixed;
   * fires if p < 0.05.
4. **G2** (`guards.g2_falsify`), evaluated only if the detector fired:
   * for each flagged j, choose the k with the largest predicted between-bin spread of mean_cal(p_j | bin x_k);
   * among test rows with x_k observed, run a logistic regression of R_j on logit(predicted);
   * one-sided Wald test of H0: slope ≥ 0.5, Holm at 0.05.
5. **ATC** is adapted to g0 recall: τ_R on clean-calibration g0, and masked recall = P(s > τ_R)/π_g0.
6. **Output:**
   * if G1 or G2 fires: `dR = max(dR_replay, dR_ATC)`, with the flag "population shift / self-masking falsified; estimates unreliable";
   * otherwise: `dR = core`, with no flag;
   * alarm iff `dR ≥ 0.05`.

## Diagnostic note (2026-12-07 09:25 UTC): no deviation found

The question: on Taiwan, the MNAR detector fired on MCAR/MAR/BLOCK draws in P2e (seed 10: 33%/17%/50%), whereas the P2b Taiwan rate had been reported as 0%.

**Same code and configuration.** The frozen policy calls the same `ReplayMNAR().fit(Xcal, Xm, M, numeric)` as P2b:
* units.py:358 vs final_policy.py:50;
* same class, binning (8 bins, 1% level pooling), LRT, Holm at α = 0.05, `MIN_MISSING = 20`;
* same always-observed columns (`age` only, except under BLOCK);
* same calibration/test sizes (6,000/6,000);
* `replay_mnar.py` was last modified at 06:31 UTC, before the first Taiwan P2b unit (06:45 UTC).

The remaining differences cannot explain the firing:
* RNG streams;
* rates: P2e uses 0.2/0.4, P2b used 0.1–0.4;
* models: P2e uses LR and XGB. Under MCAR/MAR the masks don't depend on the model, so LR and XGB give identical detector decisions.

**The earlier "0%" was wrong.** It came from a preliminary 9-unit subset (seeds 0–1). The full P2b Taiwan rates are MCAR 2.0%, MAR 4.5%, BLOCK 10.4%.

**The false alarms cluster by seed**, i.e. by calibration/test split:
* seed 9: BLOCK 82%, MAR 40%, MCAR 20%;
* seed 8: BLOCK 15%;
* seeds 0–7: 0–5%.

**Seed 10 is borderline on both mask paths.** Re-running its detector with the P2b mask RNG gives a smallest p of 0.006–0.05, near the first Holm step (about 0.05/22 ≈ 0.0023). Draw 0 of P2e's MAR at rate 0.4 fires on `pay_0`, as stored.

**Explanation.** Every draw within a seed reuses the same calibration and test samples. A split-level sampling difference in a feature's distribution conditional on `age` therefore pushes all of that seed's draws towards rejection. The per-draw false-positive rate is not a per-seed rate.

The frozen policy is unchanged.

## P2f pre-registration (2026-12-07 10:59 UTC): held-out evaluation on Adult

Registered **before** any P2f unit was run. The frozen policy is unchanged: the SHA-256 prefix of final_policy.py + guards.py + replay_mnar.py was re-checked at 2026-12-07 10:59 UTC and is still `22b234dedbe6ac27`. Adult was never used to design or tune the policy.

* **Block:** P2f, experiment `heldout` (`fmg.heldout.run_heldout`, identical to P2e), dataset Adult (type-aware arm), models LR + XGB, seeds 10–19 (20 units). Results go to `results/full/heldout/Adult/`.
* **Scenarios (9):** MCAR, MAR, BLOCK, logistic MNAR, hard censoring, U-shaped, hidden (label-driven) driver, covariate shift + MCAR, covariate shift + logistic MNAR. Rates 0.2 and 0.4; 3 draws each (54 test batches per unit). RNG streams are the same as P2e.
* **Covariate shift:** `stress.shift_indices` with the same target as P2e (both column means shifted by about 0.5 SD on average). The always-observed column is `age` (Adult's only always-observed column). The maskable numeric column is `hours-per-week`, chosen as the continuous maskable column with the least mass at a single value (`capital-gain` and `capital-loss` are mostly zero, and `fnlwgt` is a sampling weight).
* **Truth:** the masking effect dR_g0 relative to the same clean batch. Alert threshold 0.05.
* **Reported metrics** (same as P2e): for each of frozen policy, plain replay, guarded replay-MNAR, ATC and DoC, the MAE, Spearman ρ, alert P/R/F1, and flag, detector and G1/G2 firing rates per scenario; per-seed false-alarm table for MCAR/MAR/BLOCK.
* **Seeds** are run in order (10, 11, …). If the sandbox budget runs out, the report states how many seeds were completed. No result-dependent changes are allowed.

## Policy v2 pre-registration (2026-12-07 11:29 UTC)

Registered **before** any v2 evaluation unit was run. v2 is a new file, `src/fmg/final_policy_v2.py`; v1 is not edited. Hashes at registration:
* v1 (final_policy.py + guards.py + replay_mnar.py): `22b234dedbe6ac27`, unchanged;
* v2 file `final_policy_v2.py`: SHA-256 prefix `e7b68c9fcfec85ad`.

**Rule.** v2 is identical to v1 (same replay, detector, G1 and G2, ATC, DoC, threshold 0.5, alarm at dR ≥ 0.05), except for the reported estimate:
1. if G1 or G2 fires, report the v1 number, max(plain replay, ATC), and mark it flagged (as in v1);
2. else, if the MNAR detector fires, report **DoC** (adapted to g0 recall) instead of replay-MNAR;
3. otherwise, report plain replay (as in v1).

**Motivation, and what it means for evaluation.** v2 was motivated by the P2b, P2c, P2e and P2f results on COMPAS, Taiwan, German and Adult. Under detected MNAR, DoC had lower error than replay-MNAR. Those four datasets are therefore **not** held out for v2, and any v2 numbers on them are in-sample. The **only held-out test of v2 is ACSIncome-3S (P2g)**.

## P2g pre-registration (2026-12-07 11:29 UTC): held-out evaluation of v1 and v2 on ACSIncome-3S

Registered **before** any P2g unit was run.

* **Block:** P2g, experiment `heldout2`. It runs `fmg.heldout.run_heldout` exactly as in P2e/P2f and additionally stores v2's estimate, computed with `final_policy_v2.from_v1` on the same v1 output.
* **Data:** ACSIncome-3S (2018 ACS, OR + WA + GA, at most 15,000 rows per state), type-aware arm.
* **Models and seeds:** LR + XGB, seeds 10–19 (20 units).
* **Scenarios (9):** the same nine scenarios, rates (0.2/0.4), draws (3) and RNG streams as P2e/P2f.
* **Covariate shift:** `stress.shift_indices` with the same ~0.5 SD average target. The always-observed numeric column is `AGEP` (the driver). The maskable numeric column is `WKHP` (usual hours worked per week); it is the only other numeric column.
* **Memory:** units run one at a time under the usual RSS cap. If a unit runs out of memory, it is retried once with training rows capped at 20,000. If it still fails, it is logged and skipped.
* **Seeds** run in order within the sandbox budget, and the number completed is reported.
* **Metrics:** the same as P2e/P2f, plus v2 alongside v1.

## Outcome (2026-12-07 12:48 UTC): v2's held-out test did not beat v1; v1 remains the reported method

P2g (ACSIncome-3S, 10 seeds 10–19, LR + XGB, all 20 units) is complete and was run as pre-registered. Hashes were re-checked and are unchanged: v1 `22b234dedbe6ac27`, v2 `e7b68c9fcfec85ad`.

* **v2 did not improve on v1** in its only held-out test. Paired by seed, MAE v1 → v2:
  * MNAR: .0111 → .0124 (v2 better in 4/10 seeds);
  * hard censoring: .0146 → .0208 (v2 better in 1/10; Wilcoxon p = .020, Holm-adjusted .080);
  * U-shaped: .0105 → .0119 (3/10);
  * hidden driver: .0685 → .0616 (7/10; p = .055, Holm-adjusted .165).

  No difference is significant after the Holm correction. Where there is a direction, it favours v1 on three of the four MNAR-type scenarios.
* **Under MCAR, MAR, BLOCK and both shift scenarios**, v2 and v1 were identical or within 0.001.
* **Decision:** v1 (`final_policy.py`) remains the reported method. v2 (`final_policy_v2.py`) stays in the repository, unchanged, as a documented negative result. Its in-sample advantage on Adult and German (P2f, P2e) did not carry over to held-out data.
* **Alerting was not tested on ACSIncome-3S.** No P2g unit, in any scenario, had a true g0 recall drop of 0.05 or more. Alert P/R/F1 there are therefore uninformative; only MAE and Spearman ρ are. No v1 or v2 false alarms occurred under MCAR/MAR/BLOCK.
* **MNAR-detector false-fire rate on ACSIncome-3S** (fraction of each seed's 12 draws, seeds 10 to 19):

  | Mechanism | Seeds 10–19 | All seeds |
  |---|---|---|
  | MCAR | 0 0 .33 .50 0 .17 0 0 0 0 | .10 |
  | MAR | 0 .17 .17 .33 0 0 .33 0 0 0 | .10 |
  | BLOCK | 0 0 .50 0 0 0 0 0 .17 0 | .067 |

  The false fires again cluster by seed, i.e. by calibration/test split, as on Taiwan. Under these mechanisms, v1's flag rate (G1 or G2) was .117 for MCAR, .10 for MAR and .033 for BLOCK. These flags caused no false alarms because the estimated drops were small.
