"""Taiwan Credit: subgroup recall drops expressed per 1,000 clients (P1 type-aware audit units, read-only).

g0 positives per 1,000 test clients = 1000 * g0_pos_test / n_test; flagged = that * clean_rec_g0;
fewer flagged after a recall drop d = that * d. Reports the clean baseline, the effect of illustrative drops
(0.05, 0.07, 0.10) and the observed mean dR_g0 by mechanism x rate. Writes out/taiwan_per_1000*.csv.
"""
import glob
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
A = pd.concat(pd.read_csv(f) for f in glob.glob(str(ROOT / "results/full/audit/Taiwan/typeaware__*__seed*.csv")))
pos = 1000 * (A.g0_pos_test / A.n_test).mean(); rec = A.clean_rec_g0.mean()
base = pd.DataFrame([dict(g0_positives_per_1000=pos, clean_recall_g0=rec, flagged_per_1000=pos * rec,
                          **{f"fewer_flagged_drop_{d:.2f}": pos * d for d in (0.05, 0.07, 0.10)})])
obs = A.groupby(["mechanism", "rate"]).dR_g0.mean().rename("mean_dR_g0").reset_index()
obs["fewer_flagged_per_1000"] = pos * obs.mean_dR_g0
base.to_csv(OUT / "taiwan_per_1000.csv", index=False, float_format="%.4f")
obs.to_csv(OUT / "taiwan_per_1000_by_mech_rate.csv", index=False, float_format="%.4f")
print(base.round(2).T); print(obs.round(3).to_string(index=False))
