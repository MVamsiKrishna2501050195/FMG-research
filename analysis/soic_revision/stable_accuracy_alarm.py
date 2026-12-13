"""Stable-accuracy alarm failure rates from the P1 (type-aware) per-unit audit results, rates 0.1-0.4.

For each dataset: share of draws with accuracy drop dA < 0.05, and for recall-drop thresholds t the number of
draws with dR_g0 >= t and the share of those that accuracy misses (dA < t). Writes out/stable_accuracy_alarm.csv.
"""
import glob
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
A = pd.concat(pd.read_csv(f) for f in glob.glob(str(ROOT / "results/full/audit/*/typeaware__*__seed*.csv")))
A = A[A.rate.round(2).isin([0.1, 0.2, 0.3, 0.4])]
out = []
for ds, d in A.groupby("dataset"):
    r = dict(dataset=ds, draws=len(d), share_dA_lt_005=(d.dA < 0.05).mean(), max_unit_mean_dA=d.groupby(["model", "seed", "mechanism", "rate"]).dA.mean().max(),
             g0_pos_min=int(d.g0_pos_test.min()), g0_pos_max=int(d.g0_pos_test.max()))
    for t in (0.01, 0.025, 0.05, 0.10):
        big = d.dR_g0 >= t
        r[f"n_dR_ge_{t}"] = int(big.sum()); r[f"missed_by_acc_{t}"] = int((big & (d.dA < t)).sum())
        r[f"missed_share_{t}"] = (big & (d.dA < t)).sum() / big.sum() if big.sum() else float("nan")
    out.append(r)
T = pd.DataFrame(out); T.to_csv(OUT / "stable_accuracy_alarm.csv", index=False)
pd.set_option("display.width", 250); print(T.round(3).T)
