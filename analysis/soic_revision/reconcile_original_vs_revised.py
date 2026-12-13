"""Original Table 3 (20% MCAR) vs fmg-v2 legacy / type-aware arms (MCAR, rate 0.2, seeds 0-9, mean of 5 draws)."""
import pandas as pd, numpy as np, glob, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
AUD = ROOT / "results/full/audit"
DS = {"Adult": "Adult", "COMPAS": "COMPAS", "Taiwan": "Taiwan Credit"}
MODELS = ["LGB", "MLP", "RF", "XGB"]
# original Table 3 (PDF p.?; transcribed from pdftotext -layout), FMG mean, acc loss, g0 loss, g1 loss, pos splits
orig = {
 ("Adult","LGB"):(0.0977,0.0256,0.1234,0.1443,10),("Adult","MLP"):(0.0616,0.0180,0.0797,0.1108,10),
 ("Adult","RF"):(0.0865,0.0214,0.1079,0.1403,10),("Adult","XGB"):(0.0890,0.0237,0.1127,0.1359,10),
 ("COMPAS","LGB"):(0.0010,0.0266,0.0276,-0.0083,4),("COMPAS","MLP"):(0.0293,0.0221,0.0514,0.0108,10),
 ("COMPAS","RF"):(0.0047,0.0242,0.0289,0.0092,5),("COMPAS","XGB"):(-0.0060,0.0275,0.0215,-0.0053,3),
 ("Taiwan","LGB"):(0.0728,0.0075,0.0803,0.0878,10),("Taiwan","MLP"):(0.0701,0.0075,0.0776,0.0896,10),
 ("Taiwan","RF"):(0.0812,0.0042,0.0854,0.0898,10),("Taiwan","XGB"):(0.0658,0.0068,0.0726,0.0810,10)}
# cross-check against the original per-seed archive
ms = pd.read_csv(ROOT / "analysis/soic_revision/data/original_masking_gap_per_seed.csv")
chk = ms[ms.model.isin(MODELS) & ms.dataset.isin(DS.values())].groupby(["dataset","model"]).masking_gap.mean()
rows = []
for (ds, mdl), (f, a, r0, r1, pos) in orig.items():
    row = dict(dataset=ds, model=mdl, orig_FMG=f, orig_dA=a, orig_dR_g0=r0, orig_dR_g1=r1, orig_pos_splits=pos,
               orig_archive_FMG=round(chk.get((DS[ds], mdl), np.nan), 4))
    for arm in ["legacy", "typeaware"]:
        fs = sorted(glob.glob(str(AUD/ds/f"{arm}__{mdl}__seed*.csv")))
        d = pd.concat(pd.read_csv(p) for p in fs)
        d = d[(d.mechanism == "MCAR") & np.isclose(d.rate, 0.2)]
        assert d.seed.nunique() == 10 and d.draw.nunique() == 5, (ds, mdl, arm)
        s = d.groupby("seed")[["FMG", "dA", "dR_g0", "dR_g1"]].mean()
        for q in ["FMG", "dA", "dR_g0", "dR_g1"]:
            row[f"{arm}_{q}"] = s[q].mean()
        row[f"{arm}_pos_splits"] = int((s.FMG > 0).sum())
        row[f"{arm}_n_test"] = int(d.n_test.iloc[0])
    rows.append(row)
T = pd.DataFrame(rows)
for p in ["orig", "legacy", "typeaware"]:
    T[f"{p}_g0_gt_g1"] = T[f"{p}_dR_g0"] > T[f"{p}_dR_g1"]
T.round(4).to_csv(OUT/"reconciliation_table.csv", index=False)
summ = {p: dict(mean_FMG=T[f"{p}_FMG"].mean(), n_FMG_gt_001=int((T[f"{p}_FMG"] > 0.01).sum()),
                n_g0_gt_g1=int(T[f"{p}_g0_gt_g1"].sum()), mean_dA=T[f"{p}_dA"].mean()) for p in ["orig", "legacy", "typeaware"]}
S = pd.DataFrame(summ).T; S.to_csv(OUT/"reconciliation_summary.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
print(T[["dataset","model","orig_FMG","orig_archive_FMG","legacy_FMG","typeaware_FMG","orig_dA","legacy_dA","typeaware_dA","orig_dR_g0","legacy_dR_g0","typeaware_dR_g0","orig_dR_g1","legacy_dR_g1","typeaware_dR_g1","legacy_pos_splits","typeaware_pos_splits","legacy_n_test"]].round(4).to_string())
print(S.round(4))
for ds in DS:
    print(ds, {p: round(T[T.dataset==ds][f"{p}_FMG"].mean(),4) for p in ["orig","legacy","typeaware"]})
