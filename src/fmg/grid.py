"""Full-grid enumeration in priority order, unit paths and timing bookkeeping."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "results" / "full"
DATASETS = ("German", "COMPAS", "Taiwan", "Adult", "ACSIncome-3S")  # cheapest first
MODELS = ("LR", "RF", "HGB", "XGB", "LGB", "MLP")
SEEDS = tuple(range(10))
BLOCK_SEEDS = {"P2e": tuple(range(10, 20)), "P2f": tuple(range(10, 20)), "P2g": tuple(range(10, 20))}  # held-out seeds for the frozen policy
# (priority, block label, experiment, arms, datasets, models)
BLOCKS = (
    ("P1", "audit primary (type-aware)", "audit", ("typeaware",), DATASETS, MODELS),
    ("P2d", "shift guards G1/G2/G3 for replay-MNAR (COMPAS)", "guard", ("typeaware",), ("COMPAS",), MODELS),
    # P2b is listed before P2 so it runs first (user priority); label kept as P2b
    ("P2e", "held-out eval of FROZEN final policy (German, Taiwan; LR, XGB; seeds 10-19)", "heldout",
     ("typeaware",), ("German", "Taiwan"), ("LR", "XGB")),
    ("P2f", "held-out eval of FROZEN final policy on Adult (LR, XGB; seeds 10-19; pre-registered)", "heldout",
     ("typeaware",), ("Adult",), ("LR", "XGB")),
    ("P2g", "held-out eval of FROZEN v1 + pre-registered v2 on ACSIncome-3S (LR, XGB; seeds 10-19)", "heldout2",
     ("typeaware",), ("ACSIncome-3S",), ("LR", "XGB")),
    ("P2b", "estimator replay-MNAR (gated) + calsim", "estimator_mnar", ("typeaware",),
     ("COMPAS", "Taiwan", "German"), MODELS),
    ("P2c", "stress: misspecified MNAR + covariate shift (COMPAS)", "stress", ("typeaware",), ("COMPAS",), MODELS),
    ("P2", "estimator (a)(b)(c), type-aware", "estimator", ("typeaware",), DATASETS, MODELS),
    ("P3", "recovery / FARS", "recovery", ("typeaware",), DATASETS, MODELS),
    ("P4", "audit legacy arm", "audit", ("legacy",), DATASETS, MODELS),
    ("P5", "estimator sensitivity (d)", "sensitivity", ("typeaware",), DATASETS, MODELS),
    # T6 also reuses the Adult/LGB type-aware (one-hot) and legacy audit units from P1/P4
    ("P6", "LightGBM encoding extension", "lgb", ("ordinal", "native_categorical"), ("Adult",), ("LGB",)),
)


@dataclass(frozen=True)
class Unit:
    priority: str
    exp: str
    dataset: str
    arm: str
    model: str
    seed: int

    @property
    def uid(self) -> str:
        return f"{self.exp}__{self.dataset}__{self.arm}__{self.model}__seed{self.seed}"

    @property
    def path(self) -> Path:
        return FULL / self.exp / self.dataset / f"{self.arm}__{self.model}__seed{self.seed}.csv"

    @property
    def done(self) -> bool:
        return self.path.exists()

    def argv(self):
        return ["--exp", self.exp, "--dataset", self.dataset, "--arm", self.arm,
                "--model", self.model, "--seed", str(self.seed)]


def units(priorities=None):
    out = []
    for pr, _, exp, arms, dsets, mods in BLOCKS:
        if priorities and pr not in priorities:
            continue
        for ds in dsets:                # dataset-major: whole (block, dataset) cells complete early
            for seed in BLOCK_SEEDS.get(pr, SEEDS):
                for m in mods:
                    for arm in arms:
                        out.append(Unit(pr, exp, ds, arm, m, seed))
    return out


def timings():
    """All recorded unit timings (one JSON per completed or failed unit)."""
    recs = []
    for f in sorted((FULL / "_timings").glob("*.json")):
        try:
            recs.append(json.loads(f.read_text()))
        except Exception:
            pass
    return recs


def estimate_seconds(unit: Unit, recs, default=120.0) -> float:
    """Median measured time for the same (exp, dataset, model). Otherwise: the audit time of the
    same dataset x model times the measured median ratio exp/audit (over dataset x model pairs
    where both exist), else experiment-level median, else a default."""
    import numpy as np
    ok = [r for r in recs if r.get("status") == "ok"]
    key = lambda r: (r["dataset"], r["model"])
    same = [r["seconds"] for r in ok if r["exp"] == unit.exp and key(r) == (unit.dataset, unit.model)]
    if same:
        return float(np.median(same))
    aud = {}
    for r in ok:
        if r["exp"] == "audit" and r["arm"] == "typeaware":
            aud.setdefault(key(r), []).append(r["seconds"])
    aud = {k: float(np.median(v)) for k, v in aud.items()}
    base_exp = "audit" if unit.exp == "lgb" else unit.exp
    ratios = [r["seconds"] / aud[key(r)] for r in ok if r["exp"] == base_exp and key(r) in aud and aud[key(r)] > 0]
    ratio = float(np.median(ratios)) if ratios else {"audit": 1.0, "estimator": 3.0, "estimator_mnar": 5.0, "stress": 1.5, "guard": 10.0, "heldout": 3.0, "heldout2": 3.0, "sensitivity": 6.0,
                                                      "recovery": 8.0}[base_exp]
    if (unit.dataset, unit.model) in aud:
        return aud[(unit.dataset, unit.model)] * ratio
    exp_level = [r["seconds"] for r in ok if r["exp"] == unit.exp]
    return float(np.median(exp_level)) if exp_level else default * ratio
