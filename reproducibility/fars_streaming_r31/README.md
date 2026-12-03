# FARS streaming multi-mask validation (R31)

This package contains the compact outputs and streaming runner for the revised
50-mask FARS selective-recovery evaluation.

## Design

- Datasets: Adult Income, COMPAS, and Taiwan Credit.
- Models: Random Forest and MLP.
- Seeds: 10 fixed seeds; five calibration and five held-out evaluation seeds.
- Masks: 50 independent 20% MCAR realizations per dataset–model–seed cell.
- Candidate methods: median imputation and a compact masked autoencoder.
- Routing workloads: 5%, 10%, and 20% of records.
- Baselines: no routing, random routing, and all-record recovery.

The runner processes one dataset–model–seed–mask group at a time and does not
load the multi-gigabyte row exports into memory. The full row exports are not
included in this repository package; they are retained separately because of
their size. The compact outputs are sufficient to inspect the reported routing
metrics and seed-aggregated comparisons.

## Interpretation boundary

This is bounded algorithmic evidence for selective routing under the evaluated
20% MCAR protocol. It is not a deployment study, a fairness guarantee, or a
universal recovery-method superiority claim. The comparison contains two
candidate recovery methods; broader candidate comparisons remain future work.

## Files

- `fars_streaming_runner.py`: streaming analysis runner.
- `fars_streaming_per_cell_method.csv`: per-cell candidate-method metrics.
- `fars_streaming_selected_methods.csv`: calibration-selected methods.
- `fars_streaming_routing_per_cell.csv`: held-out routing results.
- `fars_streaming_routing_summary.csv`: routing summaries.
- `fars_streaming_paired_statistics.csv`: mask-level paired tests.
- `fars_streaming_seed_aggregated_statistics.csv`: tests after averaging the 50
  masks within each dataset–model–seed unit.
- `fars_streaming_manifest.json`: execution design and provenance.
