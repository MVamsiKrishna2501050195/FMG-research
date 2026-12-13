"""Policy v2 (final_policy_v2.py) recomputed POST HOC from stored unit CSVs (no re-running), beside v1.
P2c/P2e/P2f are IN-SAMPLE for v2 (they motivated it). P2g (ACSIncome-3S) stores v2 directly (held out).
P2c has no guard columns, so there v1 = gated replay-MNAR core and v2 = DoC if detector fired else replay.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .heldout import SCENARIOS


def add_v2(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "v2_dR_g0" not in df:
        df["v2_dR_g0"] = np.where(df.flagged > 0, df.final_dR_g0,
                                  np.where(df.detector > 0, df.DoC_dR_g0, df.replay_dR_g0))
    return df


def compare(df: pd.DataFrame, pairs, by="scenario"):
    from .p2b import THR, _f1
    E = df.groupby([by, "model", "rate", "seed"], as_index=False).mean(numeric_only=True)
    order = {s: i for i, s in enumerate(SCENARIOS)}
    rows = []
    for scen, x in sorted(E.groupby(by), key=lambda t: order.get(t[0], 99)):
        truth = x.dR_g0 >= THR
        for col, name in pairs:
            e = x[col]; P, R, F = _f1(e, truth)
            rows.append({by: scen, "policy": name, "MAE": round((e - x.dR_g0).abs().mean(), 3),
                         "Spearman": round(x.dR_g0.corr(e, method="spearman"), 3), "alert P": round(P, 3),
                         "alert R": round(R, 3), "alert F1": round(F, 3), "n true alerts": int(truth.sum())})
    return pd.DataFrame(rows)


V12 = (("final_dR_g0", "v1"), ("v2_dR_g0", "v2"))


def insample_tables(full: Path):
    """[(label, table)] for P2e German/Taiwan, P2f Adult, P2c COMPAS (all in-sample for v2)."""
    out = []
    for ds, blk in (("German", "P2e"), ("Taiwan", "P2e"), ("Adult", "P2f")):
        fs = sorted((full / "heldout" / ds).glob("*.csv"))
        if fs:
            H = pd.concat([pd.read_csv(f) for f in fs])
            both = H.groupby("seed").model.nunique(); H = H[H.seed.isin(both[both == 2].index)]
            out.append((f"{blk} {ds} ({H.seed.nunique()} seeds, LR+XGB)", compare(add_v2(H), V12)))
    fs = sorted((full / "stress" / "COMPAS").glob("*.csv"))
    if fs:
        S = pd.concat([pd.read_csv(f) for f in fs]); S = S[S.side == "test"].copy()
        S["v2_dR_g0"] = np.where(S.det_fired > 0, S.DoC_dR_g0, S.est_dR_g0)
        out.append((f"P2c COMPAS stress ({S.seed.nunique()} seeds, 6 models; no guards stored: v1 = gated replay-MNAR)",
                    compare(S, (("mnar_dR_g0", "v1 (gated replay-MNAR, no guards)"), ("v2_dR_g0", "v2 (DoC if detector, no guards)")))))
    return out


ALL = (("final_dR_g0", "v1 (frozen)"), ("v2_dR_g0", "v2"), ("replay_dR_g0", "plain replay"),
       ("guarded_dR_g0", "guarded replay-MNAR"), ("ATC_dR_g0", "ATC"), ("DoC_dR_g0", "DoC"))
MNAR_TYPE = ("MNAR", "censor", "ushape", "latent")


def _paired_seeds(H):
    both = H.groupby("seed").model.nunique()
    return H[H.seed.isin(both[both == 2].index)]


def p2g_tables(H: pd.DataFrame):
    """Full P2g table (v1, v2, baselines), firing rates, and paired per-seed v1-vs-v2 MAE on MNAR-type scenarios."""
    from scipy import stats
    tab = compare(H, ALL)
    fire = (H.groupby("scenario").agg(flag=("flagged", "mean"), detector=("detector", "mean"))
            .round(3).reindex([s for s in SCENARIOS if s in set(H.scenario)]).reset_index())
    E = H.groupby(["scenario", "model", "rate", "seed"], as_index=False).mean(numeric_only=True)
    rows = []
    for scen in MNAR_TYPE:
        x = E[E.scenario == scen]
        if not len(x):
            continue
        s = x.assign(e1=(x.final_dR_g0 - x.dR_g0).abs(), e2=(x.v2_dR_g0 - x.dR_g0).abs()).groupby("seed")[["e1", "e2"]].mean()
        d = s.e2 - s.e1; n = int((d != 0).sum()); k = int((d < 0).sum())
        sign_p = stats.binomtest(k, n).pvalue if n else np.nan
        wil_p = stats.wilcoxon(s.e2, s.e1).pvalue if n >= 2 else np.nan
        rows.append({"scenario": scen, "seeds": len(s), "v1 MAE (mean of seed means)": round(s.e1.mean(), 4),
                     "v2 MAE": round(s.e2.mean(), 4), "seeds v2 < v1": f"{k}/{len(s)}",
                     "sign test p": round(sign_p, 3), "Wilcoxon p": round(float(wil_p), 3)})
    pair = pd.DataFrame(rows)
    if len(pair):  # Holm across the MNAR-type scenarios, on the Wilcoxon p
        w = pair["Wilcoxon p"].fillna(1).to_numpy(); m = len(w); order = np.argsort(w)
        adj = np.empty(m); run = 0.0
        for r, i in enumerate(order):
            run = max(run, min(1.0, (m - r) * w[i])); adj[i] = run
        pair["Wilcoxon p (Holm)"] = adj.round(3)
    return tab, fire, pair


def detector_per_seed(H: pd.DataFrame) -> pd.DataFrame:
    """MNAR-detector false-fire rate per seed under MCAR/MAR/BLOCK (fraction of a seed's draws)."""
    F = H[H.scenario.isin(["MCAR", "MAR", "BLOCK"])]
    T = F.groupby(["scenario", "seed"]).detector.mean().unstack().round(2)
    T["all seeds"] = F.groupby("scenario").detector.mean().round(3)
    return T.reset_index()


def heldout_summary(full: Path) -> pd.DataFrame:
    """MAE on HELD-OUT data only: v1 on P2e German/Taiwan, P2f Adult, P2g ACS; v2 only on P2g ACS."""
    out = []
    for ds, sub, blk in (("German", "heldout", "P2e"), ("Taiwan", "heldout", "P2e"), ("Adult", "heldout", "P2f"),
                         ("ACSIncome-3S", "heldout2", "P2g")):
        fs = sorted((full / sub / ds).glob("*.csv"))
        if not fs:
            continue
        H = _paired_seeds(pd.concat([pd.read_csv(f) for f in fs]))
        E = H.groupby(["scenario", "model", "rate", "seed"], as_index=False).mean(numeric_only=True)
        for scen in SCENARIOS:
            x = E[E.scenario == scen]
            mae = lambda c: round((x[c] - x.dR_g0).abs().mean(), 3)
            out.append({"dataset": f"{ds} ({blk}, {H.seed.nunique()} seeds)", "scenario": scen,
                        "true alerts": f"{int((x.dR_g0 >= 0.05).sum())}/{len(x)}", "v1": mae("final_dR_g0"),
                        "plain replay": mae("replay_dR_g0"), "ATC": mae("ATC_dR_g0"), "DoC": mae("DoC_dR_g0"),
                        "v2 (held out only)": mae("v2_dR_g0") if "v2_dR_g0" in x else "in-sample"})
    return pd.DataFrame(out)
