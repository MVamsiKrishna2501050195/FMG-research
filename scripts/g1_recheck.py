"""Side analysis: G1 false-alarm rate with the permutation null on the P2d MCAR/BLOCK cells (COMPAS),
plus covshift for power. Rebuilds the exact P2d test masks (same RNG streams, cached block columns), so
no model is fitted. G1 does not depend on the model except through BLOCK's block columns.
Writes results/full/guard_g1perm/COMPAS.csv atomically (resumable per seed).

python scripts/g1_recheck.py [--seeds 0 1 ...] [--n-perm 200]
"""
import argparse, json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
from fmg import masking
from fmg.grid import MODELS
from fmg.guards import RATES, DRAWS, _obs_design, _rng, g1_perm_test, g1_shift_test
from fmg.stress import shift_indices
from fmg.units import FULL, Ctx

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
ap.add_argument("--n-perm", type=int, default=200)
a = ap.parse_args()
out = FULL / "guard_g1perm"; out.mkdir(parents=True, exist_ok=True)
for seed in a.seeds:
    f = out / f"COMPAS__seed{seed}.csv"
    if f.exists():
        continue
    c = Ctx("COMPAS", seed)
    rows = []
    for scen in ("MCAR", "BLOCK", "covshift"):
        for model in (MODELS if scen == "BLOCK" else ("any",)):
            block = json.loads((FULL / "blockcols" / f"COMPAS__{model}__seed{seed}.json").read_text()) if scen == "BLOCK" else None
            for rate in RATES:
                for d in range(DRAWS):
                    R = lambda st: _rng(seed, scen, rate, d, st)
                    Xb = c.Xte
                    if scen == "covshift":
                        idx, _ = shift_indices(c.Xte, len(c.yte), R(5)); Xb = c.Xte.iloc[idx].reset_index(drop=True)
                        M = masking.mask_mcar(Xb, c.spec, rate, R(0))
                    else:
                        M = masking.make_mask(scen, Xb, c.spec, rate, R(0), block)
                    Xm = masking.apply_mask(Xb, M)
                    _, Fc, Ft = _obs_design(c.Xcal, Xm, M, c.ds.numeric)
                    auc, p_norm = g1_shift_test(Fc, Ft, seed)
                    _, p_perm = g1_perm_test(Fc, Ft, seed, a.n_perm)
                    rows.append({"scenario": scen, "model": model, "seed": seed, "rate": rate, "draw": d,
                                 "n_obs_cols": Fc.shape[1], "g1_auc": auc, "g1_p_normal": p_norm, "g1_p_perm": p_perm})
    tmp = f.with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.replace(f)
    print("done seed", seed, flush=True)
